use std::collections::HashMap;
use std::ffi::OsStr;
use std::hash::Hash;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::UNIX_EPOCH;

use tract_onnx::prelude::*;
use tract_onnx::tract_hir::infer::Factoid;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NeuralModelKind {
    Height,
    Normal,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NeuralModelStatus {
    Ready(PathBuf),
    MissingWeights(Vec<PathBuf>),
    LoadError(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NeuralInferenceConfig {
    /// Downsample inputs whose `max(W, H)` exceeds this cap before inference.
    /// Default: `512`. Set to `0` to run full-resolution tiled inference.
    pub max_inference_dim: u32,
    /// Maximum tile dimension before overlapping tiled inference is used. Default: `512`.
    pub tile_size: u32,
    /// Overlap in pixels between adjacent tiles for raised-cosine feathering. Default: `32`.
    pub tile_overlap: u32,
    /// Circular border padding (pixels) when `seamless == true`. Default: `16`.
    pub seamless_pad: u32,
}

impl Default for NeuralInferenceConfig {
    fn default() -> Self {
        Self {
            max_inference_dim: 512,
            tile_size: 512,
            tile_overlap: 32,
            seamless_pad: 16,
        }
    }
}

const HEIGHT_MODEL_CANDIDATES: &[&str] = &[
    "height.onnx",
    "1x-PBRify_Height.onnx",
    "depth_anything_v2_vits.onnx",
    "depth-anything-v2-small.onnx",
    "midas_v21_small_256.onnx",
];

const NORMAL_MODEL_CANDIDATES: &[&str] = &["normal.onnx", "1x-PBRify_NormalV3.onnx"];

const MAX_CACHE_ENTRIES: usize = 4;

fn push_unique_dir(out: &mut Vec<PathBuf>, dir: PathBuf) {
    if !dir.as_os_str().is_empty() && !out.iter().any(|existing| existing == &dir) {
        out.push(dir);
    }
}

/// Resolve ordered, deduplicated model search directories without external crate dependencies.
pub fn resolve_model_search_dirs(
    custom_dir: Option<&Path>,
    appdata: Option<&OsStr>,
    xdg_config: Option<&OsStr>,
    home: Option<&OsStr>,
    exe_dir: Option<&Path>,
) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(c) = custom_dir {
        if !c.as_os_str().is_empty() {
            push_unique_dir(&mut dirs, c.to_path_buf());
        }
    }
    if let Some(ed) = exe_dir {
        if !ed.as_os_str().is_empty() {
            push_unique_dir(&mut dirs, ed.join("models"));
        }
    }
    if let Some(ad) = appdata.filter(|s| !s.is_empty()) {
        let base = PathBuf::from(ad);
        push_unique_dir(&mut dirs, base.join("pbrbuddy").join("models"));
        push_unique_dir(&mut dirs, base.join("PBRBuddy").join("models"));
    } else if let Some(xdg) = xdg_config.filter(|s| !s.is_empty()) {
        let base = PathBuf::from(xdg);
        push_unique_dir(&mut dirs, base.join("pbrbuddy").join("models"));
        push_unique_dir(&mut dirs, base.join("PBRBuddy").join("models"));
    } else if let Some(h) = home.filter(|s| !s.is_empty()) {
        let base = PathBuf::from(h).join(".config");
        push_unique_dir(&mut dirs, base.join("pbrbuddy").join("models"));
        push_unique_dir(&mut dirs, base.join("PBRBuddy").join("models"));
    }
    dirs
}

/// Resolve default model search directories from process environment and executable location.
pub fn default_model_search_dirs() -> Vec<PathBuf> {
    let appdata = std::env::var_os("APPDATA");
    let xdg_config = std::env::var_os("XDG_CONFIG_HOME");
    let home = std::env::var_os("HOME");
    let exe_path = std::env::current_exe().ok();
    let exe_dir = exe_path.as_deref().and_then(Path::parent);
    resolve_model_search_dirs(
        None,
        appdata.as_deref(),
        xdg_config.as_deref(),
        home.as_deref(),
        exe_dir,
    )
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct NeuralCacheKey {
    input_hash: u64,
    kind: NeuralModelKind,
    model_path: PathBuf,
    model_len: u64,
    model_mtime_nanos: u128,
    width: u32,
    height: u32,
    seamless: bool,
    max_inference_dim: u32,
    tile_size: u32,
    tile_overlap: u32,
    seamless_pad: u32,
}

#[derive(Debug, Clone)]
struct CachedNeuralEntry {
    height: Option<Vec<f32>>,
    normal: Option<Vec<[f32; 3]>>,
    status: NeuralModelStatus,
    last_used: u64,
}

#[derive(Debug, Default)]
pub struct NeuralMapCache {
    entries: HashMap<NeuralCacheKey, CachedNeuralEntry>,
    use_counter: u64,
    hits: u64,
    misses: u64,
}

impl NeuralMapCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }

    pub fn hits(&self) -> u64 {
        self.hits
    }

    pub fn misses(&self) -> u64 {
        self.misses
    }

    fn get(&mut self, key: &NeuralCacheKey) -> Option<CachedNeuralEntry> {
        if let Some(entry) = self.entries.get_mut(key) {
            self.use_counter = self.use_counter.wrapping_add(1);
            entry.last_used = self.use_counter;
            self.hits = self.hits.wrapping_add(1);
            Some(entry.clone())
        } else {
            self.misses = self.misses.wrapping_add(1);
            None
        }
    }

    fn insert(&mut self, key: NeuralCacheKey, entry: CachedNeuralEntry) {
        if self.entries.len() >= MAX_CACHE_ENTRIES && !self.entries.contains_key(&key) {
            if let Some(oldest_key) = self
                .entries
                .iter()
                .min_by_key(|(_, v)| v.last_used)
                .map(|(k, _)| k.clone())
            {
                self.entries.remove(&oldest_key);
            }
        }
        self.use_counter = self.use_counter.wrapping_add(1);
        let mut e = entry;
        e.last_used = self.use_counter;
        self.entries.insert(key, e);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TensorLayout {
    Nchw,
    Nhwc,
}

struct LoadedOnnxSession {
    path: PathBuf,
    file_len: u64,
    mtime_nanos: u128,
    inf_model: InferenceModel,
    layout: TensorLayout,
    fixed_hw: Option<(u32, u32)>,
    symbolic_plan: Option<Arc<TypedRunnableModel>>,
    specialized_plans: HashMap<(u32, u32), Arc<TypedRunnableModel>>,
}

impl LoadedOnnxSession {
    fn load(path: &Path, file_len: u64, mtime_nanos: u128) -> Result<Self, String> {
        let inf_model = tract_onnx::onnx()
            .model_for_path(path)
            .map_err(|e| format!("Failed to parse ONNX model {}: {e}", path.display()))?;

        let (layout, fixed_hw) = {
            let in_fact = inf_model
                .input_fact(0)
                .map_err(|e| format!("Missing ONNX input fact 0: {e}"))?;
            let rank = in_fact.shape.rank().concretize();
            if let Some(r) = rank {
                if r != 4 {
                    return Err(format!(
                        "Unsupported ONNX input rank {r} (expected 4D image tensor)"
                    ));
                }
            }
            let dims: Vec<Option<i64>> = in_fact
                .shape
                .dims()
                .map(|d| d.concretize().and_then(|td| td.as_i64()))
                .collect();

            if dims.len() == 4 {
                let c_nchw = dims[1];
                let c_nhwc = dims[3];
                let layout = if c_nhwc == Some(3) && c_nchw != Some(3) {
                    TensorLayout::Nhwc
                } else {
                    if let Some(c) = c_nchw {
                        if c != 3 && c_nhwc != Some(3) {
                            return Err(format!(
                                "Unsupported ONNX input channel count {c} (expected 3 RGB)"
                            ));
                        }
                    }
                    TensorLayout::Nchw
                };
                let (h_opt, w_opt) = match layout {
                    TensorLayout::Nchw => (dims[2], dims[3]),
                    TensorLayout::Nhwc => (dims[1], dims[2]),
                };
                let fixed_hw = match (h_opt, w_opt) {
                    (Some(fh), Some(fw)) if fh > 0 && fw > 0 => Some((fh as u32, fw as u32)),
                    _ => None,
                };
                (layout, fixed_hw)
            } else {
                (TensorLayout::Nchw, None)
            }
        };

        let mut symbolic_plan: Option<Arc<TypedRunnableModel>> = None;
        let mut specialized_plans = HashMap::new();

        if let Some((fh, fw)) = fixed_hw {
            let plan = compile_specialized_plan(&inf_model, layout, fh, fw)?;
            specialized_plans.insert((fh, fw), plan);
        } else {
            if let Ok(typed) = inf_model.clone().into_typed() {
                if let Ok(opt) = typed.into_optimized() {
                    if let Ok(runnable) = opt.into_runnable() {
                        symbolic_plan = Some(runnable);
                    }
                }
            }
        }

        Ok(Self {
            path: path.to_path_buf(),
            file_len,
            mtime_nanos,
            inf_model,
            layout,
            fixed_hw,
            symbolic_plan,
            specialized_plans,
        })
    }

    fn plan_for(&mut self, run_h: u32, run_w: u32) -> Result<Arc<TypedRunnableModel>, String> {
        if let Some(ref sym) = self.symbolic_plan {
            return Ok(Arc::clone(sym));
        }
        if let Some(plan) = self.specialized_plans.get(&(run_h, run_w)) {
            return Ok(Arc::clone(plan));
        }
        let plan = compile_specialized_plan(&self.inf_model, self.layout, run_h, run_w)?;
        self.specialized_plans.insert((run_h, run_w), Arc::clone(&plan));
        Ok(plan)
    }

    fn run_tile(
        &mut self,
        rgb: &[f32],
        tile_w: u32,
        tile_h: u32,
        expected_channels: usize,
    ) -> Result<Vec<f32>, String> {
        let (run_h, run_w, input_rgb) = if let Some((fh, fw)) = self.fixed_hw {
            if fh != tile_h || fw != tile_w {
                (
                    fh,
                    fw,
                    resample_rgb_bilinear(rgb, tile_w, tile_h, fw, fh, false),
                )
            } else {
                (tile_h, tile_w, rgb.to_vec())
            }
        } else {
            (tile_h, tile_w, rgb.to_vec())
        };

        let rw = run_w as usize;
        let rh = run_h as usize;
        let tensor = match self.layout {
            TensorLayout::Nchw => {
                let mut planar = vec![0.0f32; 3 * rh * rw];
                let plane_sz = rh * rw;
                for i in 0..plane_sz {
                    planar[i] = input_rgb[i * 3];
                    planar[plane_sz + i] = input_rgb[i * 3 + 1];
                    planar[2 * plane_sz + i] = input_rgb[i * 3 + 2];
                }
                Tensor::from_shape(&[1, 3, rh, rw], &planar)
                    .map_err(|e| format!("Failed to construct NCHW tensor: {e}"))?
            }
            TensorLayout::Nhwc => Tensor::from_shape(&[1, rh, rw, 3], &input_rgb)
                .map_err(|e| format!("Failed to construct NHWC tensor: {e}"))?,
        };

        let plan = self.plan_for(run_h, run_w)?;
        let result = plan
            .run(tvec!(tensor.into()))
            .map_err(|e| format!("ONNX inference execution failed: {e}"))?;
        let first = result
            .first()
            .ok_or_else(|| "ONNX model produced zero outputs".to_string())?;
        let view = first
            .to_plain_array_view::<f32>()
            .map_err(|e| format!("ONNX output is not f32 tensor: {e}"))?;

        let shape = view.shape();
        let data: Vec<f32> = view.iter().copied().collect();
        let (oh, ow, out_interleaved) = extract_output_channels(&data, shape, expected_channels)?;

        if ow != tile_w || oh != tile_h {
            Ok(resample_channels_bilinear(
                &out_interleaved,
                ow,
                oh,
                tile_w,
                tile_h,
                expected_channels,
                false,
            ))
        } else {
            Ok(out_interleaved)
        }
    }
}

fn compile_specialized_plan(
    inf_model: &InferenceModel,
    layout: TensorLayout,
    run_h: u32,
    run_w: u32,
) -> Result<Arc<TypedRunnableModel>, String> {
    let mut inf = inf_model.clone();
    let dims: [usize; 4] = match layout {
        TensorLayout::Nchw => [1, 3, run_h as usize, run_w as usize],
        TensorLayout::Nhwc => [1, run_h as usize, run_w as usize, 3],
    };
    inf.set_input_fact(0, InferenceFact::dt_shape(f32::datum_type(), dims))
        .map_err(|e| format!("Failed to specialize ONNX input shape: {e}"))?;
    let typed = inf
        .into_typed()
        .map_err(|e| format!("ONNX type inference failed: {e}"))?;
    let opt = typed
        .into_optimized()
        .map_err(|e| format!("ONNX optimization failed: {e}"))?;
    opt.into_runnable()
        .map_err(|e| format!("ONNX runnable compilation failed: {e}"))
}

fn extract_output_channels(
    data: &[f32],
    shape: &[usize],
    expected_channels: usize,
) -> Result<(u32, u32, Vec<f32>), String> {
    let sanitize_val = |v: f32| if v.is_finite() { v } else { 0.0 };
    match expected_channels {
        1 => match shape {
            [_, 1, h, w] | [_, h, w, 1] | [_, h, w] | [h, w] => {
                let n = h * w;
                if data.len() < n {
                    return Err(format!("ONNX output buffer truncated ({} < {n})", data.len()));
                }
                let out = data[..n].iter().map(|&v| sanitize_val(v)).collect();
                Ok((*h as u32, *w as u32, out))
            }
            [_, 3, h, w] => {
                let plane = h * w;
                if data.len() < plane * 3 {
                    return Err("ONNX 3-ch height output truncated".to_string());
                }
                let mut out = vec![0.0f32; plane];
                for i in 0..plane {
                    let s = sanitize_val(data[i])
                        + sanitize_val(data[plane + i])
                        + sanitize_val(data[2 * plane + i]);
                    out[i] = s / 3.0;
                }
                Ok((*h as u32, *w as u32, out))
            }
            [_, h, w, 3] => {
                let n = h * w;
                if data.len() < n * 3 {
                    return Err("ONNX NHWC 3-ch height output truncated".to_string());
                }
                let mut out = vec![0.0f32; n];
                for i in 0..n {
                    let s = sanitize_val(data[i * 3])
                        + sanitize_val(data[i * 3 + 1])
                        + sanitize_val(data[i * 3 + 2]);
                    out[i] = s / 3.0;
                }
                Ok((*h as u32, *w as u32, out))
            }
            _ => Err(format!("Unsupported ONNX height output shape: {shape:?}")),
        },
        3 => match shape {
            [_, 3, h, w] => {
                let plane = h * w;
                if data.len() < plane * 3 {
                    return Err("ONNX NCHW normal output truncated".to_string());
                }
                let mut out = vec![0.0f32; plane * 3];
                for i in 0..plane {
                    out[i * 3] = sanitize_val(data[i]);
                    out[i * 3 + 1] = sanitize_val(data[plane + i]);
                    out[i * 3 + 2] = sanitize_val(data[2 * plane + i]);
                }
                Ok((*h as u32, *w as u32, out))
            }
            [_, h, w, 3] | [h, w, 3] => {
                let n = h * w * 3;
                if data.len() < n {
                    return Err("ONNX NHWC normal output truncated".to_string());
                }
                let out = data[..n].iter().map(|&v| sanitize_val(v)).collect();
                Ok((*h as u32, *w as u32, out))
            }
            _ => Err(format!("Unsupported ONNX normal output shape: {shape:?}")),
        },
        _ => Err(format!(
            "Unsupported expected channel count: {expected_channels}"
        )),
    }
}

pub struct NeuralRuntime {
    search_dirs: Vec<PathBuf>,
    custom_height_model: Option<PathBuf>,
    custom_normal_model: Option<PathBuf>,
    config: NeuralInferenceConfig,
    height_session: Option<LoadedOnnxSession>,
    normal_session: Option<LoadedOnnxSession>,
    last_height_status: NeuralModelStatus,
    last_normal_status: NeuralModelStatus,
    cache: NeuralMapCache,
    inference_runs: u64,
}

impl Default for NeuralRuntime {
    fn default() -> Self {
        Self::new()
    }
}

impl NeuralRuntime {
    pub fn new() -> Self {
        Self::with_search_dirs_only(default_model_search_dirs())
    }

    /// Create an isolated `NeuralRuntime` scanning only `dirs` (never touches host config dirs).
    pub fn with_search_dirs_only(dirs: Vec<PathBuf>) -> Self {
        Self {
            search_dirs: dirs.clone(),
            custom_height_model: None,
            custom_normal_model: None,
            config: NeuralInferenceConfig::default(),
            height_session: None,
            normal_session: None,
            last_height_status: NeuralModelStatus::MissingWeights(dirs.clone()),
            last_normal_status: NeuralModelStatus::MissingWeights(dirs),
            cache: NeuralMapCache::new(),
            inference_runs: 0,
        }
    }

    pub fn set_custom_model_path(&mut self, kind: NeuralModelKind, path: Option<PathBuf>) {
        match kind {
            NeuralModelKind::Height => {
                self.custom_height_model = path;
                self.height_session = None;
            }
            NeuralModelKind::Normal => {
                self.custom_normal_model = path;
                self.normal_session = None;
            }
        }
    }

    pub fn set_config(&mut self, config: NeuralInferenceConfig) {
        self.config = config;
    }

    pub fn config(&self) -> NeuralInferenceConfig {
        self.config
    }

    pub fn last_status(&self, kind: NeuralModelKind) -> &NeuralModelStatus {
        match kind {
            NeuralModelKind::Height => &self.last_height_status,
            NeuralModelKind::Normal => &self.last_normal_status,
        }
    }

    pub fn cache_hits(&self) -> u64 {
        self.cache.hits()
    }

    pub fn cache_misses(&self) -> u64 {
        self.cache.misses()
    }

    pub fn inference_runs(&self) -> u64 {
        self.inference_runs
    }

    pub fn clear_cache(&mut self) {
        self.cache.clear();
    }

    fn discover_model_path(&self, kind: NeuralModelKind) -> Result<PathBuf, NeuralModelStatus> {
        let custom = match kind {
            NeuralModelKind::Height => self.custom_height_model.as_ref(),
            NeuralModelKind::Normal => self.custom_normal_model.as_ref(),
        };
        if let Some(p) = custom {
            if p.is_file() {
                return Ok(p.clone());
            }
            return Err(NeuralModelStatus::MissingWeights(vec![p.clone()]));
        }

        let candidates = match kind {
            NeuralModelKind::Height => HEIGHT_MODEL_CANDIDATES,
            NeuralModelKind::Normal => NORMAL_MODEL_CANDIDATES,
        };
        let mut checked = Vec::new();
        for dir in &self.search_dirs {
            for name in candidates {
                let candidate = dir.join(name);
                if candidate.is_file() {
                    return Ok(candidate);
                }
                checked.push(candidate);
            }
        }
        if checked.is_empty() {
            checked = self.search_dirs.clone();
        }
        Err(NeuralModelStatus::MissingWeights(checked))
    }

    fn ensure_session(
        &mut self,
        kind: NeuralModelKind,
    ) -> Result<(PathBuf, u64, u128), NeuralModelStatus> {
        let path = self.discover_model_path(kind)?;
        let meta = std::fs::metadata(&path)
            .map_err(|e| NeuralModelStatus::LoadError(format!("Metadata error for {}: {e}", path.display())))?;
        let file_len = meta.len();
        let mtime_nanos = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_nanos())
            .unwrap_or(0);

        let slot = match kind {
            NeuralModelKind::Height => &mut self.height_session,
            NeuralModelKind::Normal => &mut self.normal_session,
        };
        let needs_reload = match slot {
            Some(s) => s.path != path || s.file_len != file_len || s.mtime_nanos != mtime_nanos,
            None => true,
        };
        if needs_reload {
            match LoadedOnnxSession::load(&path, file_len, mtime_nanos) {
                Ok(session) => {
                    *slot = Some(session);
                }
                Err(err) => {
                    *slot = None;
                    return Err(NeuralModelStatus::LoadError(err));
                }
            }
        }
        Ok((path, file_len, mtime_nanos))
    }
}

fn fnv1a_input_hash(diffuse_rgba: &[u8], width: u32, height: u32) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in width.to_le_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    for b in height.to_le_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    for &b in diffuse_rgba {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn rgba_to_unit_rgb_f32(diffuse_rgba: &[u8], width: u32, height: u32) -> Vec<f32> {
    let count = (width as usize).saturating_mul(height as usize);
    let mut rgb = vec![0.0f32; count * 3];
    for i in 0..count {
        let p = i * 4;
        if p + 2 < diffuse_rgba.len() {
            rgb[i * 3] = diffuse_rgba[p] as f32 / 255.0;
            rgb[i * 3 + 1] = diffuse_rgba[p + 1] as f32 / 255.0;
            rgb[i * 3 + 2] = diffuse_rgba[p + 2] as f32 / 255.0;
        }
    }
    rgb
}

fn downsample_rgb_box(
    rgb: &[f32],
    width: u32,
    height: u32,
    max_dim: u32,
) -> (Vec<f32>, u32, u32) {
    if max_dim == 0 || (width <= max_dim && height <= max_dim) {
        return (rgb.to_vec(), width, height);
    }
    let (dst_w, dst_h) = if width >= height {
        let dw = max_dim.max(1);
        let dh = ((height as u64 * dw as u64) / width as u64).max(1) as u32;
        (dw, dh)
    } else {
        let dh = max_dim.max(1);
        let dw = ((width as u64 * dh as u64) / height as u64).max(1) as u32;
        (dw, dh)
    };
    let sw = width as usize;
    let sh = height as usize;
    let dw = dst_w as usize;
    let dh = dst_h as usize;
    let mut out = vec![0.0f32; dw * dh * 3];
    for dy in 0..dh {
        let y0 = (dy * sh) / dh;
        let y1 = (((dy + 1) * sh) / dh).max(y0 + 1).min(sh);
        for dx in 0..dw {
            let x0 = (dx * sw) / dw;
            let x1 = (((dx + 1) * sw) / dw).max(x0 + 1).min(sw);
            let mut sr = 0.0f32;
            let mut sg = 0.0f32;
            let mut sb = 0.0f32;
            let mut cnt = 0u32;
            for sy in y0..y1 {
                for sx in x0..x1 {
                    let p = (sy * sw + sx) * 3;
                    sr += rgb[p];
                    sg += rgb[p + 1];
                    sb += rgb[p + 2];
                    cnt += 1;
                }
            }
            let c = cnt.max(1) as f32;
            let d = (dy * dw + dx) * 3;
            out[d] = sr / c;
            out[d + 1] = sg / c;
            out[d + 2] = sb / c;
        }
    }
    (out, dst_w, dst_h)
}

#[inline]
fn wrap_or_clamp(idx: isize, len: usize, seamless: bool) -> usize {
    if seamless {
        idx.rem_euclid(len as isize) as usize
    } else {
        idx.clamp(0, len as isize - 1) as usize
    }
}

fn resample_channels_bilinear(
    src: &[f32],
    sw: u32,
    sh: u32,
    dw: u32,
    dh: u32,
    channels: usize,
    seamless: bool,
) -> Vec<f32> {
    if sw == dw && sh == dh {
        return src.to_vec();
    }
    let sw_u = sw as usize;
    let sh_u = sh as usize;
    let dw_u = dw as usize;
    let dh_u = dh as usize;
    let mut out = vec![0.0f32; dw_u * dh_u * channels];
    if sw_u == 0 || sh_u == 0 || dw_u == 0 || dh_u == 0 {
        return out;
    }

    for dy in 0..dh_u {
        let fy = if seamless {
            ((dy as f32 + 0.5) * sh as f32 / dh as f32) - 0.5
        } else if dh_u > 1 && sh_u > 1 {
            (dy as f32) * ((sh_u - 1) as f32) / ((dh_u - 1) as f32)
        } else {
            0.0
        };
        let y0_i = fy.floor() as isize;
        let ty = fy - y0_i as f32;
        let y0 = wrap_or_clamp(y0_i, sh_u, seamless);
        let y1 = wrap_or_clamp(y0_i + 1, sh_u, seamless);

        for dx in 0..dw_u {
            let fx = if seamless {
                ((dx as f32 + 0.5) * sw as f32 / dw as f32) - 0.5
            } else if dw_u > 1 && sw_u > 1 {
                (dx as f32) * ((sw_u - 1) as f32) / ((dw_u - 1) as f32)
            } else {
                0.0
            };
            let x0_i = fx.floor() as isize;
            let tx = fx - x0_i as f32;
            let x0 = wrap_or_clamp(x0_i, sw_u, seamless);
            let x1 = wrap_or_clamp(x0_i + 1, sw_u, seamless);

            let i00 = (y0 * sw_u + x0) * channels;
            let i10 = (y0 * sw_u + x1) * channels;
            let i01 = (y1 * sw_u + x0) * channels;
            let i11 = (y1 * sw_u + x1) * channels;
            let d = (dy * dw_u + dx) * channels;

            for c in 0..channels {
                let top = src[i00 + c] * (1.0 - tx) + src[i10 + c] * tx;
                let bot = src[i01 + c] * (1.0 - tx) + src[i11 + c] * tx;
                out[d + c] = top * (1.0 - ty) + bot * ty;
            }
        }
    }
    out
}

fn resample_rgb_bilinear(
    src: &[f32],
    sw: u32,
    sh: u32,
    dw: u32,
    dh: u32,
    seamless: bool,
) -> Vec<f32> {
    resample_channels_bilinear(src, sw, sh, dw, dh, 3, seamless)
}

fn extract_padded_rgb_patch(
    src: &[f32],
    pw: u32,
    ph: u32,
    x0: isize,
    y0: isize,
    patch_w: u32,
    patch_h: u32,
    seamless: bool,
) -> Vec<f32> {
    let pw_u = pw as usize;
    let ph_u = ph as usize;
    let tw = patch_w as usize;
    let th = patch_h as usize;
    let mut out = vec![0.0f32; tw * th * 3];
    for ly in 0..th {
        let sy = wrap_or_clamp(y0 + ly as isize, ph_u, seamless);
        for lx in 0..tw {
            let sx = wrap_or_clamp(x0 + lx as isize, pw_u, seamless);
            let s_idx = (sy * pw_u + sx) * 3;
            let d_idx = (ly * tw + lx) * 3;
            out[d_idx] = src[s_idx];
            out[d_idx + 1] = src[s_idx + 1];
            out[d_idx + 2] = src[s_idx + 2];
        }
    }
    out
}

fn axis_tiles(len: usize, tile_size: usize, overlap: usize, seamless: bool) -> (usize, Vec<usize>) {
    if len <= tile_size {
        return (len, vec![0]);
    }
    let stride = tile_size.saturating_sub(overlap).max(1);
    let mut starts = Vec::new();
    if seamless {
        let mut s = 0usize;
        while s < len {
            starts.push(s);
            s += stride;
        }
    } else {
        let mut s = 0usize;
        loop {
            if s + tile_size >= len {
                starts.push(len - tile_size);
                break;
            }
            starts.push(s);
            s += stride;
        }
    }
    (tile_size, starts)
}

#[inline]
fn raised_cosine_weight_1d(
    local: usize,
    tile_dim: usize,
    overlap: usize,
    tile_idx: usize,
    num_tiles: usize,
    seamless: bool,
) -> f32 {
    if num_tiles <= 1 || overlap == 0 {
        return 1.0;
    }
    let ramp_left = seamless || tile_idx > 0;
    let ramp_right = seamless || tile_idx + 1 < num_tiles;
    let eff_ov = overlap.min(tile_dim / 2);
    if eff_ov == 0 {
        return 1.0;
    }
    let mut w = 1.0f32;
    if ramp_left && local < eff_ov {
        let t = (local as f32 + 0.5) / eff_ov as f32;
        w = w.min(0.5 * (1.0 - (std::f32::consts::PI * t).cos()));
    }
    if ramp_right && local >= tile_dim - eff_ov {
        let dist = tile_dim - 1 - local;
        let t = (dist as f32 + 0.5) / eff_ov as f32;
        w = w.min(0.5 * (1.0 - (std::f32::consts::PI * t).cos()));
    }
    w.max(1e-4)
}

fn execute_tiled_inference(
    session: &mut LoadedOnnxSession,
    rgb: &[f32],
    width: u32,
    height: u32,
    seamless: bool,
    config: NeuralInferenceConfig,
    expected_channels: usize,
) -> Result<Vec<f32>, String> {
    let (proc_rgb, pw, ph) = downsample_rgb_box(rgb, width, height, config.max_inference_dim);
    let tile_cap = config.tile_size.max(8) as usize;
    let overlap = (config.tile_overlap as usize).min(tile_cap / 2);
    let pw_u = pw as usize;
    let ph_u = ph as usize;

    let pad = if seamless {
        (config.seamless_pad as usize).min(pw_u).min(ph_u)
    } else {
        0
    };

    let stitched = if pw_u <= tile_cap && ph_u <= tile_cap {
        if pad > 0 {
            let patch_w = pw + 2 * pad as u32;
            let patch_h = ph + 2 * pad as u32;
            let padded_in = extract_padded_rgb_patch(
                &proc_rgb,
                pw,
                ph,
                -(pad as isize),
                -(pad as isize),
                patch_w,
                patch_h,
                true,
            );
            let padded_out = session.run_tile(&padded_in, patch_w, patch_h, expected_channels)?;
            let mut cropped = vec![0.0f32; pw_u * ph_u * expected_channels];
            let pwu = patch_w as usize;
            for y in 0..ph_u {
                for x in 0..pw_u {
                    let s = ((y + pad) * pwu + (x + pad)) * expected_channels;
                    let d = (y * pw_u + x) * expected_channels;
                    cropped[d..d + expected_channels]
                        .copy_from_slice(&padded_out[s..s + expected_channels]);
                }
            }
            cropped
        } else {
            session.run_tile(&proc_rgb, pw, ph, expected_channels)?
        }
    } else {
        let (tw, x_starts) = axis_tiles(pw_u, tile_cap, overlap, seamless);
        let (th, y_starts) = axis_tiles(ph_u, tile_cap, overlap, seamless);
        let pad_x = if seamless { pad } else { 0 };
        let pad_y = if seamless { pad } else { 0 };

        let mut accum = vec![0.0f32; pw_u * ph_u * expected_channels];
        let mut w_sum = vec![0.0f32; pw_u * ph_u];

        for (yi, &y0) in y_starts.iter().enumerate() {
            for (xi, &x0) in x_starts.iter().enumerate() {
                let patch_w = (tw + 2 * pad_x) as u32;
                let patch_h = (th + 2 * pad_y) as u32;
                let patch_in = extract_padded_rgb_patch(
                    &proc_rgb,
                    pw,
                    ph,
                    x0 as isize - pad_x as isize,
                    y0 as isize - pad_y as isize,
                    patch_w,
                    patch_h,
                    seamless,
                );
                let patch_out =
                    session.run_tile(&patch_in, patch_w, patch_h, expected_channels)?;
                let pwu = patch_w as usize;

                for ly in 0..th {
                    let wy = raised_cosine_weight_1d(ly, th, overlap, yi, y_starts.len(), seamless);
                    let dst_y = if seamless {
                        (y0 + ly) % ph_u
                    } else {
                        y0 + ly
                    };
                    for lx in 0..tw {
                        let wx =
                            raised_cosine_weight_1d(lx, tw, overlap, xi, x_starts.len(), seamless);
                        let w = wx * wy;
                        let dst_x = if seamless {
                            (x0 + lx) % pw_u
                        } else {
                            x0 + lx
                        };
                        let s_idx = ((ly + pad_y) * pwu + (lx + pad_x)) * expected_channels;
                        let d_px = dst_y * pw_u + dst_x;
                        let d_idx = d_px * expected_channels;
                        w_sum[d_px] += w;
                        for c in 0..expected_channels {
                            accum[d_idx + c] += patch_out[s_idx + c] * w;
                        }
                    }
                }
            }
        }

        for px in 0..(pw_u * ph_u) {
            let inv = 1.0 / w_sum[px].max(1e-6);
            let d = px * expected_channels;
            for c in 0..expected_channels {
                accum[d + c] *= inv;
            }
        }
        accum
    };

    if pw != width || ph != height {
        Ok(resample_channels_bilinear(
            &stitched,
            pw,
            ph,
            width,
            height,
            expected_channels,
            seamless,
        ))
    } else {
        Ok(stitched)
    }
}

fn normalize_height_output(raw: &[f32]) -> Vec<f32> {
    if raw.is_empty() {
        return Vec::new();
    }
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    for &v in raw {
        if v.is_finite() {
            min_v = min_v.min(v);
            max_v = max_v.max(v);
        }
    }
    if !min_v.is_finite() || !max_v.is_finite() {
        return vec![0.5; raw.len()];
    }
    if min_v >= -0.05 && max_v <= 1.05 {
        return raw.iter().map(|&v| if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.5 }).collect();
    }
    let span = max_v - min_v;
    if span <= 1e-6 {
        vec![0.5; raw.len()]
    } else {
        raw.iter()
            .map(|&v| {
                if v.is_finite() {
                    ((v - min_v) / span).clamp(0.0, 1.0)
                } else {
                    0.5
                }
            })
            .collect()
    }
}

fn decode_normal_output(raw: &[f32]) -> Vec<[f32; 3]> {
    let count = raw.len() / 3;
    if count == 0 {
        return Vec::new();
    }
    let mut min_comp = f32::INFINITY;
    let mut sum_r = 0.0f64;
    let mut sum_g = 0.0f64;
    let mut sum_b = 0.0f64;
    let mut err_signed = 0.0f64;
    let mut err_01 = 0.0f64;

    for px in raw.chunks_exact(3) {
        let r = if px[0].is_finite() { px[0] } else { 0.0 };
        let g = if px[1].is_finite() { px[1] } else { 0.0 };
        let b = if px[2].is_finite() { px[2] } else { 1.0 };
        min_comp = min_comp.min(r).min(g).min(b);
        sum_r += r as f64;
        sum_g += g as f64;
        sum_b += b as f64;

        let len_s = ((r * r + g * g + b * b) as f64).sqrt();
        err_signed += (len_s - 1.0).abs();

        let r01 = r * 2.0 - 1.0;
        let g01 = g * 2.0 - 1.0;
        let b01 = b * 2.0 - 1.0;
        let len_01 = ((r01 * r01 + g01 * g01 + b01 * b01) as f64).sqrt();
        err_01 += (len_01 - 1.0).abs();
    }

    let n = count as f64;
    let mean_r = sum_r / n;
    let mean_g = sum_g / n;
    let mean_b = sum_b / n;

    let is_signed = min_comp < -0.05
        || (mean_r < 0.25 && mean_g < 0.25 && mean_b > 0.75 && err_signed < err_01);

    let mut out = Vec::with_capacity(count);
    for px in raw.chunks_exact(3) {
        let (mut nx, mut ny, mut nz) = if is_signed {
            (px[0], px[1], px[2])
        } else {
            (px[0] * 2.0 - 1.0, px[1] * 2.0 - 1.0, px[2] * 2.0 - 1.0)
        };
        if !nx.is_finite() || !ny.is_finite() || !nz.is_finite() {
            out.push([0.0, 0.0, 1.0]);
            continue;
        }
        nz = nz.max(1e-4);
        let len = (nx * nx + ny * ny + nz * nz).sqrt();
        if len > 1e-8 && len.is_finite() {
            nx /= len;
            ny /= len;
            nz /= len;
            out.push([nx, ny, nz]);
        } else {
            out.push([0.0, 0.0, 1.0]);
        }
    }
    out
}

fn infer_single_kind(
    runtime: &mut NeuralRuntime,
    kind: NeuralModelKind,
    input_hash: u64,
    rgb_opt: Option<&[f32]>,
    diffuse_rgba: &[u8],
    width: u32,
    height: u32,
    seamless: bool,
) -> (Option<Vec<f32>>, Option<Vec<[f32; 3]>>, NeuralModelStatus) {
    let (model_path, model_len, model_mtime_nanos) = match runtime.ensure_session(kind) {
        Ok(meta) => meta,
        Err(status) => {
            match kind {
                NeuralModelKind::Height => runtime.last_height_status = status.clone(),
                NeuralModelKind::Normal => runtime.last_normal_status = status.clone(),
            }
            return (None, None, status);
        }
    };

    let cfg = runtime.config;
    let key = NeuralCacheKey {
        input_hash,
        kind,
        model_path: model_path.clone(),
        model_len,
        model_mtime_nanos,
        width,
        height,
        seamless,
        max_inference_dim: cfg.max_inference_dim,
        tile_size: cfg.tile_size,
        tile_overlap: cfg.tile_overlap,
        seamless_pad: cfg.seamless_pad,
    };

    if let Some(cached) = runtime.cache.get(&key) {
        match kind {
            NeuralModelKind::Height => runtime.last_height_status = cached.status.clone(),
            NeuralModelKind::Normal => runtime.last_normal_status = cached.status.clone(),
        }
        return (cached.height, cached.normal, cached.status);
    }

    let owned_rgb;
    let rgb = match rgb_opt {
        Some(r) => r,
        None => {
            owned_rgb = rgba_to_unit_rgb_f32(diffuse_rgba, width, height);
            &owned_rgb
        }
    };

    let expected_channels = match kind {
        NeuralModelKind::Height => 1,
        NeuralModelKind::Normal => 3,
    };

    let session_opt = match kind {
        NeuralModelKind::Height => runtime.height_session.as_mut(),
        NeuralModelKind::Normal => runtime.normal_session.as_mut(),
    };
    let Some(session) = session_opt else {
        let st = NeuralModelStatus::LoadError("ONNX session unexpectedly missing".to_string());
        return (None, None, st);
    };

    runtime.inference_runs = runtime.inference_runs.wrapping_add(1);
    match execute_tiled_inference(
        session,
        rgb,
        width,
        height,
        seamless,
        cfg,
        expected_channels,
    ) {
        Ok(raw) => {
            let status = NeuralModelStatus::Ready(model_path);
            let (h_out, n_out) = match kind {
                NeuralModelKind::Height => (Some(normalize_height_output(&raw)), None),
                NeuralModelKind::Normal => (None, Some(decode_normal_output(&raw))),
            };
            runtime.cache.insert(
                key,
                CachedNeuralEntry {
                    height: h_out.clone(),
                    normal: n_out.clone(),
                    status: status.clone(),
                    last_used: 0,
                },
            );
            match kind {
                NeuralModelKind::Height => runtime.last_height_status = status.clone(),
                NeuralModelKind::Normal => runtime.last_normal_status = status.clone(),
            }
            (h_out, n_out, status)
        }
        Err(err) => {
            let status = NeuralModelStatus::LoadError(err);
            match kind {
                NeuralModelKind::Height => runtime.last_height_status = status.clone(),
                NeuralModelKind::Normal => runtime.last_normal_status = status.clone(),
            }
            (None, None, status)
        }
    }
}

/// Run (or fetch from cache) neural ONNX height and/or normal inference with graceful status reporting.
pub fn infer_or_cached_height_normal(
    runtime: &mut NeuralRuntime,
    diffuse_rgba: &[u8],
    width: u32,
    height: u32,
    seamless: bool,
    want_height: bool,
    want_normal: bool,
) -> (Option<Vec<f32>>, Option<Vec<[f32; 3]>>, NeuralModelStatus) {
    if width == 0 || height == 0 || (!want_height && !want_normal) {
        return (None, None, NeuralModelStatus::MissingWeights(Vec::new()));
    }

    let input_hash = fnv1a_input_hash(diffuse_rgba, width, height);
    let rgb_shared = if want_height && want_normal {
        Some(rgba_to_unit_rgb_f32(diffuse_rgba, width, height))
    } else {
        None
    };

    let mut statuses = Vec::new();
    let height_res = if want_height {
        let (h, _, st) = infer_single_kind(
            runtime,
            NeuralModelKind::Height,
            input_hash,
            rgb_shared.as_deref(),
            diffuse_rgba,
            width,
            height,
            seamless,
        );
        statuses.push(st);
        h
    } else {
        None
    };

    let normal_res = if want_normal {
        let (_, n, st) = infer_single_kind(
            runtime,
            NeuralModelKind::Normal,
            input_hash,
            rgb_shared.as_deref(),
            diffuse_rgba,
            width,
            height,
            seamless,
        );
        statuses.push(st);
        n
    } else {
        None
    };

    let combined = combine_statuses(&statuses);
    (height_res, normal_res, combined)
}

fn combine_statuses(statuses: &[NeuralModelStatus]) -> NeuralModelStatus {
    for st in statuses {
        if let NeuralModelStatus::LoadError(_) = st {
            return st.clone();
        }
    }
    let mut missing_paths = Vec::new();
    let mut any_missing = false;
    for st in statuses {
        if let NeuralModelStatus::MissingWeights(paths) = st {
            any_missing = true;
            for p in paths {
                if !missing_paths.contains(p) {
                    missing_paths.push(p.clone());
                }
            }
        }
    }
    if any_missing {
        return NeuralModelStatus::MissingWeights(missing_paths);
    }
    for st in statuses {
        if let NeuralModelStatus::Ready(_) = st {
            return st.clone();
        }
    }
    NeuralModelStatus::MissingWeights(Vec::new())
}
