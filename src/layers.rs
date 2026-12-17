use std::collections::{HashMap, VecDeque};
use std::hash::{Hash, Hasher};

use crate::filters::{apply_retro_filters, resize_rgba};
use crate::history::{notify_layer_mutated, read_buffer_epochs};
use crate::math::{clamp, lerp};
use crate::pbr::{apply_channel_mask_neutral, derive_pbr_maps_with_rules};
use crate::types::{
    BaseChannelOverrides, BlendMode, BrushAlpha, BrushTool, ChannelId, ChannelMask, ChannelParams,
    ColorMaskRule, ColorMatchSpace, ImportedScene, Layer, LayerKind, LayerStack, NormalKernel,
    PaintMaterial, PbrGeneratorOptions, PbrMaps, ResizeFilter, RetroFilterSettings, TabletSettings,
    MAX_COLOR_MASK_RULES,
};

#[inline]
fn blend_scalar(dst: f32, src: f32, mode: BlendMode, weight: f32) -> f32 {
    let blended = match mode {
        BlendMode::Normal => src,
        BlendMode::Multiply => dst * src,
        BlendMode::Add => dst + src,
        BlendMode::Overlay => {
            if dst < 0.5 {
                2.0 * dst * src
            } else {
                1.0 - 2.0 * (1.0 - dst) * (1.0 - src)
            }
        }
        BlendMode::Screen => 1.0 - (1.0 - dst) * (1.0 - src),
        BlendMode::Darken => dst.min(src),
        BlendMode::Lighten => dst.max(src),
    };
    lerp(dst, blended, weight)
}

#[inline]
fn blend_u8(dst: u8, src: u8, mode: BlendMode, weight: f32) -> u8 {
    let d = dst as f32 / 255.0;
    let s = src as f32 / 255.0;
    let out = clamp(blend_scalar(d, s, mode, weight), 0.0, 1.0);
    (out * 255.0).round() as u8
}

#[inline]
fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len > 1e-8 && len.is_finite() {
        [v[0] / len, v[1] / len, v[2] / len]
    } else {
        [0.0, 0.0, 1.0]
    }
}

#[inline]
fn union_rect(a: Option<[u32; 4]>, b: Option<[u32; 4]>) -> Option<[u32; 4]> {
    match (a, b) {
        (None, r) | (r, None) => r,
        (Some(ra), Some(rb)) => {
            if ra[2] == 0 || ra[3] == 0 {
                return Some(rb);
            }
            if rb[2] == 0 || rb[3] == 0 {
                return Some(ra);
            }
            let x0 = ra[0].min(rb[0]);
            let y0 = ra[1].min(rb[1]);
            let x1 = ra[0].saturating_add(ra[2]).max(rb[0].saturating_add(rb[2]));
            let y1 = ra[1].saturating_add(ra[3]).max(rb[1].saturating_add(rb[3]));
            Some([x0, y0, x1 - x0, y1 - y0])
        }
    }
}

/// Computes primary + mirrored/radial symmetry paint points in canvas pixel coordinates.
pub fn symmetry_points(
    x: f32,
    y: f32,
    width: u32,
    height: u32,
    sym_x: bool,
    sym_y: bool,
    radial: u32,
) -> Vec<[f32; 2]> {
    let mut pts = vec![[x, y]];
    if width == 0 || height == 0 || !x.is_finite() || !y.is_finite() {
        return pts;
    }
    let cx = (width as f32 - 1.0) * 0.5;
    let cy = (height as f32 - 1.0) * 0.5;

    if sym_x {
        pts.push([2.0 * cx - x, y]);
    }
    if sym_y {
        pts.push([x, 2.0 * cy - y]);
    }
    if sym_x && sym_y {
        pts.push([2.0 * cx - x, 2.0 * cy - y]);
    }

    let rad_n = radial.clamp(1, 16);
    if rad_n > 1 {
        let base_count = pts.len();
        let step = std::f32::consts::TAU / rad_n as f32;
        for k in 1..rad_n {
            let ang = step * k as f32;
            let (sa, ca) = ang.sin_cos();
            for i in 0..base_count {
                let dx = pts[i][0] - cx;
                let dy = pts[i][1] - cy;
                pts.push([cx + dx * ca - dy * sa, cy + dx * sa + dy * ca]);
            }
        }
    }

    pts
}

fn hash_bytes_fnv(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn hash_channel_params(params: &ChannelParams) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    params.height_contrast.to_bits().hash(&mut hasher);
    params.height_detail.to_bits().hash(&mut hasher);
    params.height_invert.hash(&mut hasher);
    params.normal_strength.to_bits().hash(&mut hasher);
    params.normal_kernel.hash(&mut hasher);
    params.normal_flip_y.hash(&mut hasher);
    params.roughness_base.to_bits().hash(&mut hasher);
    params.roughness_contrast.to_bits().hash(&mut hasher);
    params.roughness_invert.hash(&mut hasher);
    params.metallic_threshold.to_bits().hash(&mut hasher);
    params.metallic_fuzz.to_bits().hash(&mut hasher);
    params.ao_intensity.to_bits().hash(&mut hasher);
    params.ao_bias.to_bits().hash(&mut hasher);
    params.emission_threshold.to_bits().hash(&mut hasher);
    params.emission_strength.to_bits().hash(&mut hasher);
    params.seamless.hash(&mut hasher);
    hasher.finish()
}

fn hash_pbr_options(options: &PbrGeneratorOptions) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    options.diffuse_deshadow.to_bits().hash(&mut hasher);
    options.diffuse_ao_bake.to_bits().hash(&mut hasher);
    options.diffuse_saturation.to_bits().hash(&mut hasher);
    options.diffuse_brightness.to_bits().hash(&mut hasher);
    options.diffuse_blur_radius.hash(&mut hasher);
    options.diffuse_sharpen.to_bits().hash(&mut hasher);
    options.height_black_level.to_bits().hash(&mut hasher);
    options.height_white_level.to_bits().hash(&mut hasher);
    options.height_blur_radius.hash(&mut hasher);
    options.height_sharpen.to_bits().hash(&mut hasher);
    options.height_highpass_mix.to_bits().hash(&mut hasher);
    options.normal_kernel_override.hash(&mut hasher);
    options.normal_detail_strength.to_bits().hash(&mut hasher);
    options.normal_detail_radius.hash(&mut hasher);
    options.normal_blur_radius.hash(&mut hasher);
    options.normal_sharpen.to_bits().hash(&mut hasher);
    options.roughness_slope_influence.to_bits().hash(&mut hasher);
    options.roughness_cavity_influence.to_bits().hash(&mut hasher);
    options.roughness_min.to_bits().hash(&mut hasher);
    options.roughness_max.to_bits().hash(&mut hasher);
    options.roughness_blur_radius.hash(&mut hasher);
    options.roughness_sharpen.to_bits().hash(&mut hasher);
    options.metallic_invert.hash(&mut hasher);
    options.metallic_sat_weight.to_bits().hash(&mut hasher);
    options.metallic_scale.to_bits().hash(&mut hasher);
    options.metallic_blur_radius.hash(&mut hasher);
    options.metallic_sharpen.to_bits().hash(&mut hasher);
    options.ao_radius.hash(&mut hasher);
    options.ao_power.to_bits().hash(&mut hasher);
    options.ao_blur_radius.hash(&mut hasher);
    options.ao_sharpen.to_bits().hash(&mut hasher);
    options.emission_invert.hash(&mut hasher);
    for c in options.emission_tint {
        c.to_bits().hash(&mut hasher);
    }
    options.emission_preserve_hue.hash(&mut hasher);
    options.emission_blur_radius.hash(&mut hasher);
    options.emission_sharpen.to_bits().hash(&mut hasher);
    hasher.finish()
}

pub fn hash_color_rules(rules: &[ColorMaskRule]) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    let capped = &rules[..rules.len().min(MAX_COLOR_MASK_RULES)];
    capped.len().hash(&mut hasher);
    for r in capped {
        r.enabled.hash(&mut hasher);
        let space_tag: u8 = match r.match_space {
            ColorMatchSpace::HsvRange => 0,
            ColorMatchSpace::RgbDistance => 1,
        };
        space_tag.hash(&mut hasher);
        r.target_rgb.hash(&mut hasher);
        r.tolerance.to_bits().hash(&mut hasher);
        r.feather.to_bits().hash(&mut hasher);
        r.min_saturation.to_bits().hash(&mut hasher);
        r.min_value.to_bits().hash(&mut hasher);
        r.metallic_override.map(f32::to_bits).hash(&mut hasher);
        r.roughness_override.map(f32::to_bits).hash(&mut hasher);
        r.height_override.map(f32::to_bits).hash(&mut hasher);
        r.emission_override
            .map(|e| [e[0].to_bits(), e[1].to_bits(), e[2].to_bits()])
            .hash(&mut hasher);
        r.strength.to_bits().hash(&mut hasher);
    }
    hasher.finish()
}

fn layer_cache_key_sig(layer: &Layer) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    let rgba_ptr = layer.rgba.as_ptr() as usize;
    let mask_ptr = layer.mask.as_ref().map(|m| m.as_ptr() as usize);
    let (re, me) = read_buffer_epochs(rgba_ptr, mask_ptr);
    layer.id.hash(&mut hasher);
    layer.kind.hash(&mut hasher);
    layer.visible.hash(&mut hasher);
    layer.opacity.to_bits().hash(&mut hasher);
    layer.blend_mode.hash(&mut hasher);
    layer.channels.hash(&mut hasher);
    rgba_ptr.hash(&mut hasher);
    layer.rgba.len().hash(&mut hasher);
    re.hash(&mut hasher);
    mask_ptr.hash(&mut hasher);
    layer.mask.as_ref().map(|m| m.len()).hash(&mut hasher);
    me.hash(&mut hasher);
    layer.material.color.hash(&mut hasher);
    layer.material.height.to_bits().hash(&mut hasher);
    layer.material.roughness.to_bits().hash(&mut hasher);
    layer.material.metallic.to_bits().hash(&mut hasher);
    layer.material.ao.to_bits().hash(&mut hasher);
    for e in layer.material.emission {
        e.to_bits().hash(&mut hasher);
    }
    if let Some(ov) = &layer.base_overrides {
        let mut h_buf = |b: &Option<Vec<u8>>| {
            if let Some(v) = b {
                (v.as_ptr() as usize).hash(&mut hasher);
                v.len().hash(&mut hasher);
            } else {
                0usize.hash(&mut hasher);
            }
        };
        h_buf(&ov.height);
        h_buf(&ov.normal);
        h_buf(&ov.orm);
        h_buf(&ov.emission);
    } else {
        0u8.hash(&mut hasher);
    }
    if let Some(flt) = &layer.filter {
        let s = serde_json::to_vec(flt).unwrap_or_default();
        hash_bytes_fnv(&s).hash(&mut hasher);
    }
    hasher.finish()
}

#[derive(Debug, Clone)]
struct CachedBasePbr {
    width: u32,
    height: u32,
    layer_sig: u64,
    params_hash: u64,
    options_hash: u64,
    rules_hash: u64,
    maps: PbrMaps,
}

#[derive(Debug, Clone)]
struct CachedLowerStack {
    width: u32,
    height: u32,
    selected_index: usize,
    params_hash: u64,
    options_hash: u64,
    rules_hash: u64,
    lower_sigs: Vec<u64>,
    maps: PbrMaps,
}

/// External cache for `LayerStack` compositing (caches Base layer derived PBR maps and
/// lower-stack intermediate maps so painting on upper layers avoids full-stack recomputes).
#[derive(Debug, Clone, Default)]
pub struct CompositeCache {
    base_layers: HashMap<u64, CachedBasePbr>,
    lower_stack: Option<CachedLowerStack>,
}

impl CompositeCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn invalidate(&mut self) {
        self.base_layers.clear();
        self.lower_stack = None;
    }

    pub fn invalidate_lower(&mut self) {
        self.lower_stack = None;
    }
}

fn infer_src_dims(pixel_count: usize, target_w: u32, target_h: u32) -> (u32, u32) {
    if pixel_count == 0 {
        return (1, 1);
    }
    let root = (pixel_count as f64).sqrt().round() as usize;
    if root * root == pixel_count && root > 0 {
        return (root as u32, root as u32);
    }
    let target_aspect = target_w.max(1) as f64 / target_h.max(1) as f64;
    let mut best_w = pixel_count as u32;
    let mut best_h = 1u32;
    let mut best_err = f64::INFINITY;
    let mut d = 1usize;
    while d * d <= pixel_count {
        if pixel_count % d == 0 {
            let other = pixel_count / d;
            for &(w, h) in &[(d, other), (other, d)] {
                let err = ((w as f64 / h as f64) - target_aspect).abs();
                if err < best_err {
                    best_err = err;
                    best_w = w as u32;
                    best_h = h as u32;
                }
            }
        }
        d += 1;
    }
    (best_w.max(1), best_h.max(1))
}

fn fit_rgba_to_size(rgba: Vec<u8>, target_w: u32, target_h: u32, filter: ResizeFilter) -> Vec<u8> {
    let w = target_w.max(1);
    let h = target_h.max(1);
    let expected = (w as usize).saturating_mul(h as usize).saturating_mul(4);
    if rgba.len() == expected {
        return rgba;
    }
    if rgba.len() >= 4 && rgba.len() % 4 == 0 {
        let pixels = rgba.len() / 4;
        let (sw, sh) = infer_src_dims(pixels, w, h);
        if (sw as usize) * (sh as usize) * 4 == rgba.len() {
            return resize_rgba(&rgba, sw, sh, w, h, filter, false);
        }
    }
    let mut out = vec![0u8; expected];
    let copy_len = rgba.len().min(expected);
    out[..copy_len].copy_from_slice(&rgba[..copy_len]);
    for px in out[copy_len..].chunks_exact_mut(4) {
        px[3] = 255;
    }
    out
}

fn resample_mask(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    filter: ResizeFilter,
) -> Vec<u8> {
    let dw = dst_w.max(1);
    let dh = dst_h.max(1);
    let expected_dst = (dw as usize).saturating_mul(dh as usize);
    if src_w == 0 || src_h == 0 || src.len() < (src_w as usize).saturating_mul(src_h as usize) {
        return vec![255u8; expected_dst];
    }
    if src_w == dw && src_h == dh && src.len() == expected_dst {
        return src.to_vec();
    }

    let mut out = Vec::with_capacity(expected_dst);
    match filter {
        ResizeFilter::Nearest => {
            for y in 0..dh {
                let sy = ((y as u64 * src_h as u64) / dh as u64).min(src_h as u64 - 1) as u32;
                for x in 0..dw {
                    let sx = ((x as u64 * src_w as u64) / dw as u64).min(src_w as u64 - 1) as u32;
                    out.push(src[(sy * src_w + sx) as usize]);
                }
            }
        }
        ResizeFilter::Bilinear => {
            for y in 0..dh {
                let fy = ((y as f32 + 0.5) * src_h as f32 / dh as f32 - 0.5)
                    .clamp(0.0, (src_h - 1) as f32);
                let y0 = fy.floor() as u32;
                let y1 = (y0 + 1).min(src_h - 1);
                let ty = fy - y0 as f32;
                for x in 0..dw {
                    let fx = ((x as f32 + 0.5) * src_w as f32 / dw as f32 - 0.5)
                        .clamp(0.0, (src_w - 1) as f32);
                    let x0 = fx.floor() as u32;
                    let x1 = (x0 + 1).min(src_w - 1);
                    let tx = fx - x0 as f32;

                    let v00 = src[(y0 * src_w + x0) as usize] as f32;
                    let v10 = src[(y0 * src_w + x1) as usize] as f32;
                    let v01 = src[(y1 * src_w + x0) as usize] as f32;
                    let v11 = src[(y1 * src_w + x1) as usize] as f32;
                    let top = lerp(v00, v10, tx);
                    let bot = lerp(v01, v11, tx);
                    out.push(lerp(top, bot, ty).round().clamp(0.0, 255.0) as u8);
                }
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn dab_weight_ex(
    dx: i32,
    dy: i32,
    r_ceil: i32,
    radius: f32,
    eff_size: f32,
    tool: BrushTool,
    alpha: Option<&BrushAlpha>,
    hardness: f32,
    alpha_rotation_rad: f32,
) -> f32 {
    if tool == BrushTool::SelectRect {
        return 0.0;
    }
    let hard = if hardness.is_finite() {
        hardness.clamp(0.05, 1.0)
    } else {
        1.0
    };
    let rot = if alpha_rotation_rad.is_finite() {
        alpha_rotation_rad
    } else {
        0.0
    };

    if let Some(a) = alpha {
        if tool == BrushTool::AlphaStamp || a.id != "pixel_square" {
            let (u, v) = if r_ceil == 0 {
                (0.5, 0.5)
            } else if rot.abs() > 1e-5 {
                let (sin_a, cos_a) = rot.sin_cos();
                let fdx = dx as f32;
                let fdy = dy as f32;
                let rx = fdx * cos_a + fdy * sin_a;
                let ry = -fdx * sin_a + fdy * cos_a;
                let denom = 2.0 * r_ceil as f32;
                ((rx / denom) + 0.5, (ry / denom) + 0.5)
            } else {
                (
                    (dx as f32 / (2.0 * r_ceil as f32)) + 0.5,
                    (dy as f32 / (2.0 * r_ceil as f32)) + 0.5,
                )
            };
            if u < -1e-5 || u > 1.0 + 1e-5 || v < -1e-5 || v > 1.0 + 1e-5 {
                return 0.0;
            }
            let sampled = a.sample(u, v);
            if tool == BrushTool::Soft && r_ceil > 0 {
                let d = ((dx * dx + dy * dy) as f32).sqrt() / (radius + 0.5);
                let exp = 1.0 + 2.0 * (1.0 - hard);
                let falloff = clamp(1.0 - d, 0.0, 1.0).powf(exp);
                return sampled * falloff;
            }
            return sampled;
        }
    }

    if r_ceil == 0 {
        return 1.0;
    }

    // Distinct 2x2 footprint for brush size ~2.0 (preserving size=1 -> 1x1 and size=3 -> 3x3).
    if eff_size > 1.25 && eff_size < 2.5 {
        let in_2x2 = (dx == 0 || dx == 1) && (dy == 0 || dy == 1);
        if !in_2x2 {
            return 0.0;
        }
        return match tool {
            BrushTool::Soft => {
                let cx = dx as f32 - 0.5;
                let cy = dy as f32 - 0.5;
                let norm = (cx * cx + cy * cy).sqrt() / 1.0;
                let base = clamp(1.0 - norm * 0.5, 0.2, 1.0);
                base.powf(1.0 + 1.5 * (1.0 - hard))
            }
            BrushTool::FloodFill
            | BrushTool::Eyedropper
            | BrushTool::Gradient
            | BrushTool::SelectRect => 0.0,
            _ => 1.0,
        };
    }

    let dist = ((dx * dx + dy * dy) as f32).sqrt();
    match tool {
        BrushTool::PixelHard => {
            if dist <= radius + 0.5 {
                1.0
            } else {
                0.0
            }
        }
        BrushTool::Soft => {
            let norm = dist / (radius + 0.5);
            if norm > 1.0 {
                0.0
            } else {
                let exp = 1.0 + 2.0 * (1.0 - hard);
                let floor = 0.15 * hard;
                clamp(1.0 - norm, 0.0, 1.0).powf(exp).max(floor)
            }
        }
        BrushTool::AlphaStamp
        | BrushTool::Eraser
        | BrushTool::Mask
        | BrushTool::Line
        | BrushTool::Rect
        | BrushTool::Ellipse
        | BrushTool::Smudge
        | BrushTool::CloneStamp => {
            if dist <= radius + 0.5 {
                1.0
            } else {
                0.0
            }
        }
        BrushTool::FloodFill
        | BrushTool::Eyedropper
        | BrushTool::Gradient
        | BrushTool::SelectRect => 0.0,
    }
}

fn dab_weight(
    dx: i32,
    dy: i32,
    r_ceil: i32,
    radius: f32,
    eff_size: f32,
    tool: BrushTool,
    alpha: Option<&BrushAlpha>,
) -> f32 {
    dab_weight_ex(dx, dy, r_ceil, radius, eff_size, tool, alpha, 1.0, 0.0)
}

fn derive_base_layer_maps(
    layer: &Layer,
    w: u32,
    h: u32,
    params: &ChannelParams,
    options: &PbrGeneratorOptions,
    rules: &[ColorMaskRule],
) -> PbrMaps {
    let count = (w as usize).saturating_mul(h as usize);
    let fitted_rgba;
    let src_rgba: &[u8] = if layer.rgba.len() == count * 4 {
        &layer.rgba
    } else {
        fitted_rgba = fit_rgba_to_size(layer.rgba.clone(), w, h, ResizeFilter::Nearest);
        &fitted_rgba
    };
    let mut derived =
        derive_pbr_maps_with_rules(src_rgba, w, h, params, options, &ChannelMask::all(), rules);
    if let Some(ov) = &layer.base_overrides {
        let mut opt = options.clone();
        opt.sanitize_finite();
        if let Some(hbuf) = &ov.height {
            if hbuf.len() >= count * 4 {
                for i in 0..count {
                    let p = i * 4;
                    let luma = (0.299 * hbuf[p] as f32
                        + 0.587 * hbuf[p + 1] as f32
                        + 0.114 * hbuf[p + 2] as f32)
                        / 255.0;
                    derived.height_map[i] = clamp(luma, 0.0, 1.0);
                }
                crate::pbr::apply_scalar_blur_sharpen(
                    &mut derived.height_map,
                    w,
                    h,
                    opt.height_blur_radius,
                    opt.height_sharpen,
                    params.seamless,
                    0.0,
                    1.0,
                );
                if ov.normal.is_none() {
                    derived.normal = compute_normals_from_height(&derived.height_map, w, h, params);
                    crate::pbr::apply_normal_blur_sharpen(
                        &mut derived.normal,
                        w,
                        h,
                        opt.normal_blur_radius,
                        opt.normal_sharpen,
                        params.seamless,
                    );
                }
            }
        }
        if let Some(nbuf) = &ov.normal {
            if nbuf.len() >= count * 4 {
                for i in 0..count {
                    let p = i * 4;
                    let nx = nbuf[p] as f32 / 255.0 * 2.0 - 1.0;
                    let ny = nbuf[p + 1] as f32 / 255.0 * 2.0 - 1.0;
                    let nz = nbuf[p + 2] as f32 / 255.0 * 2.0 - 1.0;
                    derived.normal[i] = normalize3([nx, ny, nz]);
                }
                crate::pbr::apply_normal_blur_sharpen(
                    &mut derived.normal,
                    w,
                    h,
                    opt.normal_blur_radius,
                    opt.normal_sharpen,
                    params.seamless,
                );
            }
        }
        if let Some(obuf) = &ov.orm {
            if obuf.len() >= count * 4 {
                for i in 0..count {
                    let p = i * 4;
                    derived.ao[i] = clamp(obuf[p] as f32 / 255.0, 0.0, 1.0);
                    derived.roughness[i] = clamp(obuf[p + 1] as f32 / 255.0, 0.04, 1.0);
                    derived.metallic[i] = clamp(obuf[p + 2] as f32 / 255.0, 0.0, 1.0);
                }
                crate::pbr::apply_scalar_blur_sharpen(
                    &mut derived.ao,
                    w,
                    h,
                    opt.ao_blur_radius,
                    opt.ao_sharpen,
                    params.seamless,
                    0.05,
                    1.0,
                );
                crate::pbr::apply_scalar_blur_sharpen(
                    &mut derived.roughness,
                    w,
                    h,
                    opt.roughness_blur_radius,
                    opt.roughness_sharpen,
                    params.seamless,
                    opt.roughness_min,
                    opt.roughness_max,
                );
                crate::pbr::apply_scalar_blur_sharpen(
                    &mut derived.metallic,
                    w,
                    h,
                    opt.metallic_blur_radius,
                    opt.metallic_sharpen,
                    params.seamless,
                    0.0,
                    1.0,
                );
            }
        }
        if let Some(ebuf) = &ov.emission {
            if ebuf.len() >= count * 4 {
                for i in 0..count {
                    let p = i * 4;
                    derived.emission[i] = [
                        ebuf[p] as f32 / 255.0,
                        ebuf[p + 1] as f32 / 255.0,
                        ebuf[p + 2] as f32 / 255.0,
                    ];
                }
                crate::pbr::apply_rgb_blur_sharpen(
                    &mut derived.emission,
                    w,
                    h,
                    opt.emission_blur_radius,
                    opt.emission_sharpen,
                    params.seamless,
                    0.0,
                    4.0,
                );
            }
        }
    }
    derived
}

#[allow(clippy::too_many_arguments)]
fn get_or_derive_base<'a>(
    cache: &'a mut CompositeCache,
    layer: &Layer,
    w: u32,
    h: u32,
    params: &ChannelParams,
    options: &PbrGeneratorOptions,
    rules: &[ColorMaskRule],
    params_hash: u64,
    options_hash: u64,
    rules_hash: u64,
) -> &'a PbrMaps {
    let layer_sig = layer_cache_key_sig(layer);
    let hit = cache.base_layers.get(&layer.id).is_some_and(|c| {
        c.width == w
            && c.height == h
            && c.layer_sig == layer_sig
            && c.params_hash == params_hash
            && c.options_hash == options_hash
            && c.rules_hash == rules_hash
    });
    if !hit {
        let maps = derive_base_layer_maps(layer, w, h, params, options, rules);
        cache.base_layers.insert(
            layer.id,
            CachedBasePbr {
                width: w,
                height: h,
                layer_sig,
                params_hash,
                options_hash,
                rules_hash,
                maps,
            },
        );
    }
    &cache.base_layers.get(&layer.id).expect("inserted").maps
}

fn copy_pbr_maps_into(dst: &mut PbrMaps, src: &PbrMaps) {
    dst.width = src.width;
    dst.height = src.height;
    dst.diffuse.resize(src.diffuse.len(), 0);
    dst.diffuse.copy_from_slice(&src.diffuse);
    dst.height_map.resize(src.height_map.len(), 0.5);
    dst.height_map.copy_from_slice(&src.height_map);
    dst.normal.resize(src.normal.len(), [0.0, 0.0, 1.0]);
    dst.normal.copy_from_slice(&src.normal);
    dst.roughness.resize(src.roughness.len(), 0.5);
    dst.roughness.copy_from_slice(&src.roughness);
    dst.metallic.resize(src.metallic.len(), 0.0);
    dst.metallic.copy_from_slice(&src.metallic);
    dst.ao.resize(src.ao.len(), 1.0);
    dst.ao.copy_from_slice(&src.ao);
    dst.emission.resize(src.emission.len(), [0.0, 0.0, 0.0]);
    dst.emission.copy_from_slice(&src.emission);
}

fn reset_pbr_maps_neutral_into(dst: &mut PbrMaps, w: u32, h: u32) {
    let count = (w as usize).saturating_mul(h as usize);
    dst.width = w;
    dst.height = h;
    dst.diffuse.resize(count * 4, 0);
    for px in dst.diffuse.chunks_exact_mut(4) {
        px[0] = 0;
        px[1] = 0;
        px[2] = 0;
        px[3] = 255;
    }
    dst.height_map.resize(count, 0.5);
    dst.height_map.fill(0.5);
    dst.normal.resize(count, [0.0, 0.0, 1.0]);
    dst.normal.fill([0.0, 0.0, 1.0]);
    dst.roughness.resize(count, 0.5);
    dst.roughness.fill(0.5);
    dst.metallic.resize(count, 0.0);
    dst.metallic.fill(0.0);
    dst.ao.resize(count, 1.0);
    dst.ao.fill(1.0);
    dst.emission.resize(count, [0.0, 0.0, 0.0]);
    dst.emission.fill([0.0, 0.0, 0.0]);
}

#[inline]
fn apply_paint_fill_pixel(
    out: &mut PbrMaps,
    layer: &Layer,
    i: usize,
    base_op: f32,
    mat_h: f32,
    mat_r: f32,
    mat_m: f32,
    mat_a: f32,
    mat_e: [f32; 3],
) {
    let p = i * 4;
    let mask_w = layer
        .mask
        .as_ref()
        .and_then(|m| m.get(i).copied())
        .map(|v| v as f32 / 255.0)
        .unwrap_or(1.0);

    let src_rgba = if layer.kind == LayerKind::Fill {
        layer.material.color
    } else if p + 3 < layer.rgba.len() {
        [
            layer.rgba[p],
            layer.rgba[p + 1],
            layer.rgba[p + 2],
            layer.rgba[p + 3],
        ]
    } else {
        [0, 0, 0, 0]
    };

    let w_eff = base_op * mask_w * (src_rgba[3] as f32 / 255.0);
    if w_eff <= 0.0 {
        return;
    }

    if layer.channels.diffuse {
        out.diffuse[p] = blend_u8(out.diffuse[p], src_rgba[0], layer.blend_mode, w_eff);
        out.diffuse[p + 1] = blend_u8(out.diffuse[p + 1], src_rgba[1], layer.blend_mode, w_eff);
        out.diffuse[p + 2] = blend_u8(out.diffuse[p + 2], src_rgba[2], layer.blend_mode, w_eff);
        out.diffuse[p + 3] = 255;
    }
    if layer.channels.height {
        out.height_map[i] = clamp(
            blend_scalar(out.height_map[i], mat_h, layer.blend_mode, w_eff),
            0.0,
            1.0,
        );
    }
    if layer.channels.roughness {
        out.roughness[i] = clamp(
            blend_scalar(out.roughness[i], mat_r, layer.blend_mode, w_eff),
            0.04,
            1.0,
        );
    }
    if layer.channels.metallic {
        out.metallic[i] = clamp(
            blend_scalar(out.metallic[i], mat_m, layer.blend_mode, w_eff),
            0.0,
            1.0,
        );
    }
    if layer.channels.ao {
        out.ao[i] = clamp(
            blend_scalar(out.ao[i], mat_a, layer.blend_mode, w_eff),
            0.0,
            1.0,
        );
    }
    if layer.channels.emission {
        for c in 0..3 {
            out.emission[i][c] =
                blend_scalar(out.emission[i][c], mat_e[c], layer.blend_mode, w_eff).max(0.0);
        }
    }
}

impl LayerStack {
    pub fn new_with_base(
        width: u32,
        height: u32,
        name: impl Into<String>,
        rgba: Vec<u8>,
    ) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let fitted = fit_rgba_to_size(rgba, w, h, ResizeFilter::Nearest);
        let base = Layer {
            id: 1,
            name: name.into(),
            kind: LayerKind::Base,
            visible: true,
            opacity: 1.0,
            blend_mode: BlendMode::Normal,
            channels: ChannelMask::all(),
            rgba: fitted,
            material: PaintMaterial::default(),
            filter: None,
            mask: None,
            base_overrides: None,
        };
        Self {
            width: w,
            height: h,
            layers: vec![base],
            selected_index: 0,
            next_id: 2,
        }
    }

    pub fn selected_layer(&self) -> Option<&Layer> {
        self.layers.get(self.selected_index)
    }

    pub fn selected_layer_mut(&mut self) -> Option<&mut Layer> {
        self.layers.get_mut(self.selected_index)
    }

    fn alloc_id(&mut self) -> u64 {
        let id = self.next_id.max(1);
        self.next_id = id + 1;
        id
    }

    pub fn add_base_layer(
        &mut self,
        name: impl Into<String>,
        rgba: Vec<u8>,
        channels: ChannelMask,
    ) -> usize {
        let fitted = fit_rgba_to_size(rgba, self.width, self.height, ResizeFilter::Nearest);
        let id = self.alloc_id();
        self.layers.push(Layer {
            id,
            name: name.into(),
            kind: LayerKind::Base,
            visible: true,
            opacity: 1.0,
            blend_mode: BlendMode::Normal,
            channels,
            rgba: fitted,
            material: PaintMaterial::default(),
            filter: None,
            mask: None,
            base_overrides: None,
        });
        let idx = self.layers.len() - 1;
        self.selected_index = idx;
        idx
    }

    pub fn apply_imported_textures(&mut self, scene: &ImportedScene) {
        let has_any = scene.diffuse_texture.is_some()
            || scene.normal_texture.is_some()
            || scene.orm_texture.is_some()
            || scene.emission_texture.is_some();
        if !has_any {
            return;
        }

        let w = self.width.max(1);
        let h = self.height.max(1);
        self.width = w;
        self.height = h;

        let base_idx = match self.layers.iter().rposition(|l| l.kind == LayerKind::Base) {
            Some(idx) => idx,
            None => {
                let id = self.alloc_id();
                let count = (w as usize).saturating_mul(h as usize).saturating_mul(4);
                let mut blank = vec![0u8; count];
                for px in blank.chunks_exact_mut(4) {
                    px[3] = 255;
                }
                self.layers.insert(
                    0,
                    Layer {
                        id,
                        name: "Imported Base".to_string(),
                        kind: LayerKind::Base,
                        visible: true,
                        opacity: 1.0,
                        blend_mode: BlendMode::Normal,
                        channels: ChannelMask::all(),
                        rgba: blank,
                        material: PaintMaterial::default(),
                        filter: None,
                        mask: None,
                        base_overrides: None,
                    },
                );
                0
            }
        };

        let mut overrides = self.layers[base_idx]
            .base_overrides
            .clone()
            .unwrap_or_default();

        if let Some(diff) = &scene.diffuse_texture {
            let resampled = resize_rgba(
                &diff.rgba,
                diff.width,
                diff.height,
                w,
                h,
                ResizeFilter::Nearest,
                true,
            );
            self.layers[base_idx].rgba = resampled;
            if !diff.name.trim().is_empty() {
                self.layers[base_idx].name = diff.name.clone();
            }
        }
        if let Some(nrm) = &scene.normal_texture {
            overrides.normal = Some(resize_rgba(
                &nrm.rgba,
                nrm.width,
                nrm.height,
                w,
                h,
                ResizeFilter::Nearest,
                true,
            ));
        }
        if let Some(orm) = &scene.orm_texture {
            overrides.orm = Some(resize_rgba(
                &orm.rgba,
                orm.width,
                orm.height,
                w,
                h,
                ResizeFilter::Nearest,
                true,
            ));
        }
        if let Some(emi) = &scene.emission_texture {
            overrides.emission = Some(resize_rgba(
                &emi.rgba,
                emi.width,
                emi.height,
                w,
                h,
                ResizeFilter::Nearest,
                true,
            ));
        }

        if overrides.height.is_some()
            || overrides.normal.is_some()
            || overrides.orm.is_some()
            || overrides.emission.is_some()
        {
            self.layers[base_idx].base_overrides = Some(overrides);
        }
        notify_layer_mutated(&self.layers[base_idx]);
        self.selected_index = base_idx;
    }

    pub fn add_paint_layer(&mut self, name: impl Into<String>, channels: ChannelMask) -> usize {
        let count = (self.width.max(1) as usize)
            .saturating_mul(self.height.max(1) as usize)
            .saturating_mul(4);
        let id = self.alloc_id();
        self.layers.push(Layer {
            id,
            name: name.into(),
            kind: LayerKind::Paint,
            visible: true,
            opacity: 1.0,
            blend_mode: BlendMode::Normal,
            channels,
            rgba: vec![0u8; count],
            material: PaintMaterial::default(),
            filter: None,
            mask: None,
            base_overrides: None,
        });
        let idx = self.layers.len() - 1;
        self.selected_index = idx;
        idx
    }

    pub fn add_fill_layer(
        &mut self,
        name: impl Into<String>,
        mut material: PaintMaterial,
        channels: ChannelMask,
    ) -> usize {
        material.sanitize_finite();
        let pixels = (self.width.max(1) as usize).saturating_mul(self.height.max(1) as usize);
        let mut rgba = Vec::with_capacity(pixels * 4);
        for _ in 0..pixels {
            rgba.extend_from_slice(&material.color);
        }
        let id = self.alloc_id();
        self.layers.push(Layer {
            id,
            name: name.into(),
            kind: LayerKind::Fill,
            visible: true,
            opacity: 1.0,
            blend_mode: BlendMode::Normal,
            channels,
            rgba,
            material,
            filter: None,
            mask: None,
            base_overrides: None,
        });
        let idx = self.layers.len() - 1;
        self.selected_index = idx;
        idx
    }

    pub fn add_filter_layer(
        &mut self,
        name: impl Into<String>,
        mut filter: RetroFilterSettings,
        channels: ChannelMask,
    ) -> usize {
        filter.sanitize_finite();
        let id = self.alloc_id();
        self.layers.push(Layer {
            id,
            name: name.into(),
            kind: LayerKind::Filter,
            visible: true,
            opacity: 1.0,
            blend_mode: BlendMode::Normal,
            channels,
            rgba: Vec::new(),
            material: PaintMaterial::default(),
            filter: Some(filter),
            mask: None,
            base_overrides: None,
        });
        let idx = self.layers.len() - 1;
        self.selected_index = idx;
        idx
    }

    pub fn remove_layer(&mut self, index: usize) -> bool {
        if self.layers.len() <= 1 || index >= self.layers.len() {
            return false;
        }
        self.layers.remove(index);
        if self.selected_index >= self.layers.len() {
            self.selected_index = self.layers.len() - 1;
        } else if self.selected_index > index {
            self.selected_index -= 1;
        }
        true
    }

    pub fn move_layer(&mut self, from: usize, to: usize) -> bool {
        if from >= self.layers.len() || to >= self.layers.len() {
            return false;
        }
        if from == to {
            return true;
        }
        let layer = self.layers.remove(from);
        self.layers.insert(to, layer);
        if self.selected_index == from {
            self.selected_index = to;
        } else if from < self.selected_index && self.selected_index <= to {
            self.selected_index -= 1;
        } else if to <= self.selected_index && self.selected_index < from {
            self.selected_index += 1;
        }
        true
    }

    pub fn set_visibility(&mut self, index: usize, visible: bool) -> bool {
        if let Some(layer) = self.layers.get_mut(index) {
            layer.visible = visible;
            true
        } else {
            false
        }
    }

    pub fn solo_layer(&mut self, index: usize) -> bool {
        if index >= self.layers.len() {
            return false;
        }
        for (i, layer) in self.layers.iter_mut().enumerate() {
            layer.visible = i == index;
        }
        self.selected_index = index;
        true
    }

    pub fn show_all_layers(&mut self) {
        for layer in &mut self.layers {
            layer.visible = true;
        }
    }

    pub fn toggle_channel(&mut self, index: usize, ch: ChannelId) -> bool {
        if let Some(layer) = self.layers.get_mut(index) {
            let cur = layer.channels.is_enabled(ch);
            layer.channels.set(ch, !cur);
            true
        } else {
            false
        }
    }

    pub fn set_channel(&mut self, index: usize, ch: ChannelId, enabled: bool) -> bool {
        if let Some(layer) = self.layers.get_mut(index) {
            layer.channels.set(ch, enabled);
            true
        } else {
            false
        }
    }

    pub fn set_opacity(&mut self, index: usize, opacity: f32) -> bool {
        if let Some(layer) = self.layers.get_mut(index) {
            layer.opacity = clamp(opacity, 0.0, 1.0);
            true
        } else {
            false
        }
    }

    pub fn set_blend_mode(&mut self, index: usize, mode: BlendMode) -> bool {
        if let Some(layer) = self.layers.get_mut(index) {
            layer.blend_mode = mode;
            true
        } else {
            false
        }
    }

    pub fn add_mask(&mut self, index: usize, initial_value: u8) -> bool {
        let count = (self.width.max(1) as usize).saturating_mul(self.height.max(1) as usize);
        if let Some(layer) = self.layers.get_mut(index) {
            layer.mask = Some(vec![initial_value; count]);
            notify_layer_mutated(layer);
            true
        } else {
            false
        }
    }

    pub fn remove_mask(&mut self, index: usize) -> bool {
        if let Some(layer) = self.layers.get_mut(index) {
            layer.mask.take().is_some()
        } else {
            false
        }
    }

    pub fn invert_mask(&mut self, index: usize) -> bool {
        let Some(layer) = self.layers.get_mut(index) else {
            return false;
        };
        let Some(mask) = layer.mask.as_mut() else {
            return false;
        };
        for m in mask.iter_mut() {
            *m = 255 - *m;
        }
        notify_layer_mutated(layer);
        true
    }

    pub fn clear_mask(&mut self, index: usize, value: u8) -> bool {
        let Some(layer) = self.layers.get_mut(index) else {
            return false;
        };
        let Some(mask) = layer.mask.as_mut() else {
            return false;
        };
        mask.fill(value);
        notify_layer_mutated(layer);
        true
    }

    pub fn fill_mask_from_luma(&mut self, index: usize) -> bool {
        let count = (self.width.max(1) as usize).saturating_mul(self.height.max(1) as usize);
        let Some(layer) = self.layers.get_mut(index) else {
            return false;
        };
        let mut mask = vec![255u8; count];
        for (i, m) in mask.iter_mut().enumerate() {
            let p = i * 4;
            if p + 3 < layer.rgba.len() {
                let luma = 0.299 * layer.rgba[p] as f32
                    + 0.587 * layer.rgba[p + 1] as f32
                    + 0.114 * layer.rgba[p + 2] as f32;
                let a = layer.rgba[p + 3] as f32 / 255.0;
                *m = (luma * a).round().clamp(0.0, 255.0) as u8;
            }
        }
        layer.mask = Some(mask);
        notify_layer_mutated(layer);
        true
    }

    pub fn rename_layer(&mut self, index: usize, name: impl Into<String>) -> bool {
        let Some(layer) = self.layers.get_mut(index) else {
            return false;
        };
        let raw = name.into();
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return false;
        }
        layer.name = trimmed.to_string();
        true
    }

    pub fn duplicate_layer(&mut self, index: usize) -> Option<usize> {
        let mut dup = self.layers.get(index)?.clone();
        dup.id = self.alloc_id();
        dup.name = format!("{} Copy", dup.name);
        let insert_at = index + 1;
        self.layers.insert(insert_at, dup);
        self.selected_index = insert_at;
        Some(insert_at)
    }

    pub fn clear_paint_layer(&mut self, index: usize) -> bool {
        let Some(layer) = self.layers.get_mut(index) else {
            return false;
        };
        if layer.kind != LayerKind::Paint {
            return false;
        }
        let expected = (self.width.max(1) as usize)
            .saturating_mul(self.height.max(1) as usize)
            .saturating_mul(4);
        layer.rgba.resize(expected, 0);
        layer.rgba.fill(0);
        notify_layer_mutated(layer);
        true
    }

    pub fn apply_filter_to_layer(&mut self, index: usize, settings: &RetroFilterSettings) -> bool {
        let Some(layer) = self.layers.get_mut(index) else {
            return false;
        };
        if !matches!(layer.kind, LayerKind::Base | LayerKind::Paint) {
            return false;
        }
        let w = self.width.max(1);
        let h = self.height.max(1);
        let mut s = settings.clone();
        s.sanitize_finite();
        s.target_size = None;
        let (filtered, fw, fh) = apply_retro_filters(&layer.rgba, w, h, &s);
        layer.rgba = if fw == w && fh == h {
            filtered
        } else {
            resize_rgba(&filtered, fw, fh, w, h, s.resize_filter, s.seamless_wrap)
        };
        notify_layer_mutated(layer);
        true
    }

    pub fn flatten_visible(&mut self, params: &ChannelParams) -> bool {
        if self.layers.is_empty() || !self.layers.iter().any(|l| l.visible) {
            return false;
        }
        let w = self.width.max(1);
        let h = self.height.max(1);
        let count = (w as usize).saturating_mul(h as usize);
        let maps = self.composite(params);

        let mut h_buf = vec![0u8; count * 4];
        let mut n_buf = vec![0u8; count * 4];
        let mut orm_buf = vec![0u8; count * 4];
        let mut e_buf = vec![0u8; count * 4];
        for i in 0..count {
            let p = i * 4;
            let hv = (maps.height_map[i].clamp(0.0, 1.0) * 255.0).round() as u8;
            h_buf[p..p + 4].copy_from_slice(&[hv, hv, hv, 255]);

            let n = maps.normal[i];
            n_buf[p] = ((n[0] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
            n_buf[p + 1] = ((n[1] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
            n_buf[p + 2] = ((n[2] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
            n_buf[p + 3] = 255;

            orm_buf[p] = (maps.ao[i].clamp(0.0, 1.0) * 255.0).round() as u8;
            orm_buf[p + 1] = (maps.roughness[i].clamp(0.0, 1.0) * 255.0).round() as u8;
            orm_buf[p + 2] = (maps.metallic[i].clamp(0.0, 1.0) * 255.0).round() as u8;
            orm_buf[p + 3] = 255;

            let e = maps.emission[i];
            e_buf[p] = (e[0].clamp(0.0, 1.0) * 255.0).round() as u8;
            e_buf[p + 1] = (e[1].clamp(0.0, 1.0) * 255.0).round() as u8;
            e_buf[p + 2] = (e[2].clamp(0.0, 1.0) * 255.0).round() as u8;
            e_buf[p + 3] = 255;
        }

        let id = self.alloc_id();
        self.layers = vec![Layer {
            id,
            name: "Flattened".to_string(),
            kind: LayerKind::Base,
            visible: true,
            opacity: 1.0,
            blend_mode: BlendMode::Normal,
            channels: ChannelMask::all(),
            rgba: maps.diffuse,
            material: PaintMaterial::default(),
            filter: None,
            mask: None,
            base_overrides: Some(BaseChannelOverrides {
                height: Some(h_buf),
                normal: Some(n_buf),
                orm: Some(orm_buf),
                emission: Some(e_buf),
            }),
        }];
        self.selected_index = 0;
        true
    }

    pub fn merge_down(&mut self, index: usize) -> bool {
        if index == 0 || index >= self.layers.len() {
            return false;
        }
        let upper_kind = self.layers[index].kind;
        let lower_kind = self.layers[index - 1].kind;
        if !matches!(upper_kind, LayerKind::Paint | LayerKind::Fill)
            || !matches!(lower_kind, LayerKind::Paint | LayerKind::Base)
        {
            return false;
        }

        let w = self.width.max(1);
        let h = self.height.max(1);
        let count = (w as usize).saturating_mul(h as usize);
        let expected_rgba = count.saturating_mul(4);

        let upper = self.layers[index].clone();
        let upper_op = clamp(upper.opacity, 0.0, 1.0);
        let upper_active = upper.visible && upper_op > 0.0 && upper.channels.diffuse;

        if upper_active {
            let lower = &mut self.layers[index - 1];
            if lower.rgba.len() != expected_rgba {
                lower.rgba = fit_rgba_to_size(
                    std::mem::take(&mut lower.rgba),
                    w,
                    h,
                    ResizeFilter::Nearest,
                );
            }

            let lower_op = clamp(lower.opacity, 0.0, 1.0);
            let lower_needs_bake = !lower.visible
                || !lower.channels.diffuse
                || lower_op < 1.0
                || lower.mask.is_some();

            if lower_needs_bake {
                let lower_vis = if lower.visible && lower.channels.diffuse {
                    lower_op
                } else {
                    0.0
                };
                for i in 0..count {
                    let p = i * 4;
                    let mask_w = lower
                        .mask
                        .as_ref()
                        .and_then(|m| m.get(i).copied())
                        .map(|v| v as f32 / 255.0)
                        .unwrap_or(1.0);
                    let eff_a = (lower.rgba[p + 3] as f32 / 255.0) * lower_vis * mask_w;
                    lower.rgba[p + 3] = (clamp(eff_a, 0.0, 1.0) * 255.0).round() as u8;
                }
                lower.visible = true;
                lower.opacity = 1.0;
                lower.mask = None;
                lower.channels.diffuse = true;
            }

            for i in 0..count {
                let p = i * 4;
                let mask_w = upper
                    .mask
                    .as_ref()
                    .and_then(|m| m.get(i).copied())
                    .map(|v| v as f32 / 255.0)
                    .unwrap_or(1.0);
                let src = if upper.kind == LayerKind::Fill {
                    upper.material.color
                } else if p + 3 < upper.rgba.len() {
                    [
                        upper.rgba[p],
                        upper.rgba[p + 1],
                        upper.rgba[p + 2],
                        upper.rgba[p + 3],
                    ]
                } else {
                    [0, 0, 0, 0]
                };
                let w_eff = upper_op * mask_w * (src[3] as f32 / 255.0);
                if w_eff <= 0.0 {
                    continue;
                }

                let dst_a = lower.rgba[p + 3] as f32 / 255.0;
                let out_a = w_eff + dst_a * (1.0 - w_eff);
                if out_a > 1e-6 {
                    for c in 0..3 {
                        let d = lower.rgba[p + c] as f32 / 255.0;
                        let s = src[c] as f32 / 255.0;
                        let blended = blend_scalar(d, s, upper.blend_mode, 1.0);
                        let out_c = (d * dst_a * (1.0 - w_eff)
                            + s * (1.0 - dst_a) * w_eff
                            + blended * dst_a * w_eff)
                            / out_a;
                        lower.rgba[p + c] = (clamp(out_c, 0.0, 1.0) * 255.0).round() as u8;
                    }
                    lower.rgba[p + 3] = (clamp(out_a, 0.0, 1.0) * 255.0).round() as u8;
                }
            }
            notify_layer_mutated(lower);
        }

        self.layers.remove(index);
        self.selected_index = index - 1;
        true
    }

    pub fn resize(&mut self, dst_w: u32, dst_h: u32, filter: ResizeFilter) {
        let src_w = self.width.max(1);
        let src_h = self.height.max(1);
        let dw = dst_w.max(1);
        let dh = dst_h.max(1);
        if src_w == dw && src_h == dh {
            return;
        }

        let expected_rgba = (src_w as usize).saturating_mul(src_h as usize).saturating_mul(4);
        for layer in &mut self.layers {
            if !layer.rgba.is_empty() {
                if layer.rgba.len() == expected_rgba {
                    layer.rgba = resize_rgba(&layer.rgba, src_w, src_h, dw, dh, filter, true);
                } else {
                    layer.rgba = fit_rgba_to_size(std::mem::take(&mut layer.rgba), dw, dh, filter);
                }
            }
            if let Some(mask) = &mut layer.mask {
                *mask = resample_mask(mask, src_w, src_h, dw, dh, filter);
            }
            if let Some(ov) = &mut layer.base_overrides {
                if let Some(buf) = &mut ov.height {
                    *buf = resize_rgba(buf, src_w, src_h, dw, dh, filter, true);
                }
                if let Some(buf) = &mut ov.normal {
                    *buf = resize_rgba(buf, src_w, src_h, dw, dh, filter, true);
                }
                if let Some(buf) = &mut ov.orm {
                    *buf = resize_rgba(buf, src_w, src_h, dw, dh, filter, true);
                }
                if let Some(buf) = &mut ov.emission {
                    *buf = resize_rgba(buf, src_w, src_h, dw, dh, filter, true);
                }
            }
            notify_layer_mutated(layer);
        }

        self.width = dw;
        self.height = dh;
    }

    fn can_mutate_selected(&self, edit_mask: bool, tool: BrushTool) -> bool {
        let Some(layer) = self.layers.get(self.selected_index) else {
            return false;
        };
        if tool == BrushTool::Eyedropper || tool == BrushTool::SelectRect {
            return false;
        }
        if edit_mask || tool == BrushTool::Mask {
            layer.mask.is_some()
        } else if tool == BrushTool::CloneStamp {
            matches!(layer.kind, LayerKind::Base | LayerKind::Paint)
        } else {
            layer.kind == LayerKind::Paint
        }
    }

    pub fn offset_canvas(&mut self, dx: i32, dy: i32) -> bool {
        if self.width == 0 || self.height == 0 || self.layers.is_empty() {
            return false;
        }
        let w = self.width;
        let h = self.height;
        let count = (w as usize).saturating_mul(h as usize);
        let expected_rgba = count.saturating_mul(4);
        let eff_dx = (dx as i64).rem_euclid(w as i64);
        let eff_dy = (dy as i64).rem_euclid(h as i64);
        if eff_dx == 0 && eff_dy == 0 {
            return false;
        }

        let mut any_mutated = false;
        for layer in &mut self.layers {
            let mut layer_mutated = false;
            if matches!(layer.kind, LayerKind::Base | LayerKind::Paint) {
                if layer.rgba.len() != expected_rgba {
                    layer.rgba = fit_rgba_to_size(
                        std::mem::take(&mut layer.rgba),
                        w,
                        h,
                        ResizeFilter::Nearest,
                    );
                }
                if layer.rgba.len() == expected_rgba {
                    layer.rgba = shift_pixel_buffer(&layer.rgba, w, h, 4, dx, dy);
                    layer_mutated = true;
                }
            }
            if let Some(mask) = &mut layer.mask {
                if mask.len() == count {
                    *mask = shift_pixel_buffer(mask, w, h, 1, dx, dy);
                    layer_mutated = true;
                }
            }
            if let Some(ov) = &mut layer.base_overrides {
                if let Some(buf) = &mut ov.height {
                    if buf.len() == expected_rgba {
                        *buf = shift_pixel_buffer(buf, w, h, 4, dx, dy);
                        layer_mutated = true;
                    }
                }
                if let Some(buf) = &mut ov.normal {
                    if buf.len() == expected_rgba {
                        *buf = shift_pixel_buffer(buf, w, h, 4, dx, dy);
                        layer_mutated = true;
                    }
                }
                if let Some(buf) = &mut ov.orm {
                    if buf.len() == expected_rgba {
                        *buf = shift_pixel_buffer(buf, w, h, 4, dx, dy);
                        layer_mutated = true;
                    }
                }
                if let Some(buf) = &mut ov.emission {
                    if buf.len() == expected_rgba {
                        *buf = shift_pixel_buffer(buf, w, h, 4, dx, dy);
                        layer_mutated = true;
                    }
                }
            }
            if layer_mutated {
                notify_layer_mutated(layer);
                any_mutated = true;
            }
        }
        any_mutated
    }

    pub fn offset_half_canvas(&mut self) -> bool {
        self.offset_canvas((self.width / 2) as i32, (self.height / 2) as i32)
    }

    pub fn unoffset_half_canvas(&mut self) -> bool {
        self.offset_canvas(-((self.width / 2) as i32), -((self.height / 2) as i32))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn clone_stamp_dab(
        &mut self,
        src_snapshot: &[u8],
        dst_x: f32,
        dst_y: f32,
        src_x: f32,
        src_y: f32,
        size: f32,
        hardness: f32,
        opacity: f32,
        seamless: bool,
        edit_mask: bool,
        lock_alpha: bool,
    ) -> Option<[u32; 4]> {
        if !self.can_mutate_selected(edit_mask, BrushTool::CloneStamp) {
            return None;
        }
        if self.width == 0
            || self.height == 0
            || !dst_x.is_finite()
            || !dst_y.is_finite()
            || !src_x.is_finite()
            || !src_y.is_finite()
            || !size.is_finite()
            || !opacity.is_finite()
        {
            return None;
        }
        let eff_opacity = opacity.clamp(0.0, 1.0);
        if eff_opacity <= 0.0 {
            return None;
        }
        let eff_size = size.clamp(1.0, 512.0);
        let hard = if hardness.is_finite() {
            hardness.clamp(0.05, 1.0)
        } else {
            1.0
        };
        let shape_tool = if hard >= 0.999 {
            BrushTool::CloneStamp
        } else {
            BrushTool::Soft
        };

        let w = self.width as i64;
        let h = self.height as i64;
        let w_u = self.width as usize;
        let expected_mask = w_u.saturating_mul(self.height as usize);
        let expected_rgba = expected_mask.saturating_mul(4);

        let radius = ((eff_size - 1.0) * 0.5).max(0.0);
        let r_ceil = radius.ceil() as i32;
        let dst_cx = dst_x.round() as i64;
        let dst_cy = dst_y.round() as i64;
        let src_cx = src_x.round() as i64;
        let src_cy = src_y.round() as i64;

        let layer = &mut self.layers[self.selected_index];
        let mut min_x = u32::MAX;
        let mut min_y = u32::MAX;
        let mut max_x = 0u32;
        let mut max_y = 0u32;
        let mut mutated = false;

        if edit_mask {
            let src_is_rgba = src_snapshot.len() >= expected_rgba;
            let src_is_mask = src_snapshot.len() >= expected_mask;
            if !src_is_rgba && !src_is_mask {
                return None;
            }
            let mask = layer.mask.as_mut()?;
            if mask.len() < expected_mask {
                mask.resize(expected_mask, 255);
            }
            for dy in -r_ceil..=r_ceil {
                for dx in -r_ceil..=r_ceil {
                    let shape_w =
                        dab_weight_ex(dx, dy, r_ceil, radius, eff_size, shape_tool, None, hard, 0.0);
                    if shape_w <= 0.0 {
                        continue;
                    }
                    let (dpx, dpy) = if seamless {
                        (
                            (dst_cx + dx as i64).rem_euclid(w) as usize,
                            (dst_cy + dy as i64).rem_euclid(h) as usize,
                        )
                    } else {
                        let tx = dst_cx + dx as i64;
                        let ty = dst_cy + dy as i64;
                        if tx < 0 || tx >= w || ty < 0 || ty >= h {
                            continue;
                        }
                        (tx as usize, ty as usize)
                    };
                    let (spx, spy) = if seamless {
                        (
                            (src_cx + dx as i64).rem_euclid(w) as usize,
                            (src_cy + dy as i64).rem_euclid(h) as usize,
                        )
                    } else {
                        let tx = src_cx + dx as i64;
                        let ty = src_cy + dy as i64;
                        if tx < 0 || tx >= w || ty < 0 || ty >= h {
                            continue;
                        }
                        (tx as usize, ty as usize)
                    };

                    let target = if src_is_rgba {
                        let sp = (spy * w_u + spx) * 4;
                        let luma = 0.299 * src_snapshot[sp] as f32
                            + 0.587 * src_snapshot[sp + 1] as f32
                            + 0.114 * src_snapshot[sp + 2] as f32;
                        luma * (src_snapshot[sp + 3] as f32 / 255.0)
                    } else {
                        src_snapshot[spy * w_u + spx] as f32
                    };
                    let idx = dpy * w_u + dpx;
                    let a = clamp(eff_opacity * shape_w, 0.0, 1.0);
                    mask[idx] = clamp(lerp(mask[idx] as f32, target, a), 0.0, 255.0).round() as u8;
                    min_x = min_x.min(dpx as u32);
                    min_y = min_y.min(dpy as u32);
                    max_x = max_x.max(dpx as u32);
                    max_y = max_y.max(dpy as u32);
                    mutated = true;
                }
            }
            if mutated {
                notify_layer_mutated(layer);
                return Some([min_x, min_y, max_x - min_x + 1, max_y - min_y + 1]);
            }
            return None;
        }

        if src_snapshot.len() < expected_rgba {
            return None;
        }
        if layer.rgba.len() < expected_rgba {
            layer.rgba.resize(expected_rgba, 0);
        }

        for dy in -r_ceil..=r_ceil {
            for dx in -r_ceil..=r_ceil {
                let shape_w =
                    dab_weight_ex(dx, dy, r_ceil, radius, eff_size, shape_tool, None, hard, 0.0);
                if shape_w <= 0.0 {
                    continue;
                }
                let (dpx, dpy) = if seamless {
                    (
                        (dst_cx + dx as i64).rem_euclid(w) as usize,
                        (dst_cy + dy as i64).rem_euclid(h) as usize,
                    )
                } else {
                    let tx = dst_cx + dx as i64;
                    let ty = dst_cy + dy as i64;
                    if tx < 0 || tx >= w || ty < 0 || ty >= h {
                        continue;
                    }
                    (tx as usize, ty as usize)
                };
                let (spx, spy) = if seamless {
                    (
                        (src_cx + dx as i64).rem_euclid(w) as usize,
                        (src_cy + dy as i64).rem_euclid(h) as usize,
                    )
                } else {
                    let tx = src_cx + dx as i64;
                    let ty = src_cy + dy as i64;
                    if tx < 0 || tx >= w || ty < 0 || ty >= h {
                        continue;
                    }
                    (tx as usize, ty as usize)
                };

                let sp = (spy * w_u + spx) * 4;
                let src_r = src_snapshot[sp] as f32 / 255.0;
                let src_g = src_snapshot[sp + 1] as f32 / 255.0;
                let src_b = src_snapshot[sp + 2] as f32 / 255.0;
                let src_a = clamp(
                    (src_snapshot[sp + 3] as f32 / 255.0) * eff_opacity * shape_w,
                    0.0,
                    1.0,
                );
                if src_a <= 0.0 {
                    continue;
                }

                let p = (dpy * w_u + dpx) * 4;
                if lock_alpha {
                    if layer.rgba[p + 3] == 0 {
                        continue;
                    }
                    let dst_r = layer.rgba[p] as f32 / 255.0;
                    let dst_g = layer.rgba[p + 1] as f32 / 255.0;
                    let dst_b = layer.rgba[p + 2] as f32 / 255.0;
                    layer.rgba[p] = (clamp(lerp(dst_r, src_r, src_a), 0.0, 1.0) * 255.0).round() as u8;
                    layer.rgba[p + 1] =
                        (clamp(lerp(dst_g, src_g, src_a), 0.0, 1.0) * 255.0).round() as u8;
                    layer.rgba[p + 2] =
                        (clamp(lerp(dst_b, src_b, src_a), 0.0, 1.0) * 255.0).round() as u8;
                } else {
                    let dst_a = layer.rgba[p + 3] as f32 / 255.0;
                    let out_a = src_a + dst_a * (1.0 - src_a);
                    if out_a > 1e-6 {
                        let dst_r = layer.rgba[p] as f32 / 255.0;
                        let dst_g = layer.rgba[p + 1] as f32 / 255.0;
                        let dst_b = layer.rgba[p + 2] as f32 / 255.0;
                        let inv = 1.0 - src_a;
                        let out_r = (src_r * src_a + dst_r * dst_a * inv) / out_a;
                        let out_g = (src_g * src_a + dst_g * dst_a * inv) / out_a;
                        let out_b = (src_b * src_a + dst_b * dst_a * inv) / out_a;
                        layer.rgba[p] = (clamp(out_r, 0.0, 1.0) * 255.0).round() as u8;
                        layer.rgba[p + 1] = (clamp(out_g, 0.0, 1.0) * 255.0).round() as u8;
                        layer.rgba[p + 2] = (clamp(out_b, 0.0, 1.0) * 255.0).round() as u8;
                        layer.rgba[p + 3] = (clamp(out_a, 0.0, 1.0) * 255.0).round() as u8;
                    }
                }
                min_x = min_x.min(dpx as u32);
                min_y = min_y.min(dpy as u32);
                max_x = max_x.max(dpx as u32);
                max_y = max_y.max(dpy as u32);
                mutated = true;
            }
        }

        if mutated {
            notify_layer_mutated(layer);
            Some([min_x, min_y, max_x - min_x + 1, max_y - min_y + 1])
        } else {
            None
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn clone_stamp_stroke(
        &mut self,
        src_snapshot: &[u8],
        points: &[[f32; 2]],
        src_start_x: f32,
        src_start_y: f32,
        size: f32,
        hardness: f32,
        opacity: f32,
        seamless: bool,
        edit_mask: bool,
        lock_alpha: bool,
    ) -> Option<[u32; 4]> {
        if points.is_empty()
            || !self.can_mutate_selected(edit_mask, BrushTool::CloneStamp)
            || !src_start_x.is_finite()
            || !src_start_y.is_finite()
            || !size.is_finite()
            || points.iter().any(|p| !p[0].is_finite() || !p[1].is_finite())
        {
            return None;
        }
        let eff_size = size.clamp(1.0, 512.0);
        let offset_x = src_start_x - points[0][0];
        let offset_y = src_start_y - points[0][1];
        let mut dirty = self.clone_stamp_dab(
            src_snapshot,
            points[0][0],
            points[0][1],
            src_start_x,
            src_start_y,
            eff_size,
            hardness,
            opacity,
            seamless,
            edit_mask,
            lock_alpha,
        );
        let mut prev = points[0];
        let step_len = (eff_size * 0.25).clamp(0.5, 2.0);
        for &next in points.iter().skip(1) {
            let dist = ((next[0] - prev[0]).powi(2) + (next[1] - prev[1]).powi(2)).sqrt();
            if !dist.is_finite() {
                return dirty;
            }
            let steps = ((dist / step_len).ceil().max(1.0) as usize).min(16384);
            for s in 1..=steps {
                let t = s as f32 / steps as f32;
                let ix = lerp(prev[0], next[0], t);
                let iy = lerp(prev[1], next[1], t);
                let d = self.clone_stamp_dab(
                    src_snapshot,
                    ix,
                    iy,
                    ix + offset_x,
                    iy + offset_y,
                    eff_size,
                    hardness,
                    opacity,
                    seamless,
                    edit_mask,
                    lock_alpha,
                );
                dirty = union_rect(dirty, d);
            }
            prev = next;
        }
        dirty
    }

    #[allow(clippy::too_many_arguments)]
    pub fn paint_dab_ex(
        &mut self,
        x: f32,
        y: f32,
        tool: BrushTool,
        material: &PaintMaterial,
        brush_size: f32,
        opacity: f32,
        pressure: f32,
        tablet: &TabletSettings,
        alpha: Option<&BrushAlpha>,
        seamless: bool,
        edit_mask: bool,
        lock_alpha: bool,
    ) -> Option<[u32; 4]> {
        self.paint_dab_with_dynamics(
            x,
            y,
            tool,
            material,
            brush_size,
            opacity,
            pressure,
            tablet,
            alpha,
            seamless,
            edit_mask,
            lock_alpha,
            1.0,
            0.0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn paint_dab_with_dynamics(
        &mut self,
        x: f32,
        y: f32,
        tool: BrushTool,
        material: &PaintMaterial,
        brush_size: f32,
        opacity: f32,
        pressure: f32,
        tablet: &TabletSettings,
        alpha: Option<&BrushAlpha>,
        seamless: bool,
        edit_mask: bool,
        lock_alpha: bool,
        hardness: f32,
        alpha_rotation_rad: f32,
    ) -> Option<[u32; 4]> {
        if !self.can_mutate_selected(edit_mask, tool) {
            return None;
        }
        if self.width == 0 || self.height == 0 || !x.is_finite() || !y.is_finite() {
            return None;
        }

        let w = self.width as i64;
        let h = self.height as i64;
        let eff_size = tablet.effective_size(brush_size, pressure);
        let eff_opacity = tablet.effective_opacity(opacity, pressure);
        if eff_opacity <= 0.0 {
            return None;
        }

        let is_mask_edit = edit_mask || tool == BrushTool::Mask;
        let radius = ((eff_size - 1.0) * 0.5).max(0.0);
        let r_ceil = radius.ceil() as i32;
        let cx = x.round() as i64;
        let cy = y.round() as i64;
        let cx_mod = cx.rem_euclid(w);
        let cy_mod = cy.rem_euclid(h);

        let expected_mask = (self.width as usize).saturating_mul(self.height as usize);
        let expected_rgba = expected_mask.saturating_mul(4);
        let layer = &mut self.layers[self.selected_index];

        let mut min_x = u32::MAX;
        let mut min_y = u32::MAX;
        let mut max_x = 0u32;
        let mut max_y = 0u32;
        let mut mutated = false;

        if is_mask_edit {
            let mask = layer.mask.as_mut()?;
            if mask.len() < expected_mask {
                mask.resize(expected_mask, 255);
            }
            let target = if tool == BrushTool::Eraser {
                0.0
            } else {
                let luma = 0.299 * material.color[0] as f32
                    + 0.587 * material.color[1] as f32
                    + 0.114 * material.color[2] as f32;
                luma * (material.color[3] as f32 / 255.0)
            };

            for dy in -r_ceil..=r_ceil {
                for dx in -r_ceil..=r_ceil {
                    let shape_w = dab_weight_ex(
                        dx,
                        dy,
                        r_ceil,
                        radius,
                        eff_size,
                        tool,
                        alpha,
                        hardness,
                        alpha_rotation_rad,
                    );
                    if shape_w <= 0.0 {
                        continue;
                    }
                    let (px, py) = if seamless {
                        (
                            (cx_mod + dx as i64).rem_euclid(w) as usize,
                            (cy_mod + dy as i64).rem_euclid(h) as usize,
                        )
                    } else {
                        let tx = (cx as i128) + (dx as i128);
                        let ty = (cy as i128) + (dy as i128);
                        if tx < 0 || tx >= w as i128 || ty < 0 || ty >= h as i128 {
                            continue;
                        }
                        (tx as usize, ty as usize)
                    };
                    let idx = py * (self.width as usize) + px;
                    let a = clamp(eff_opacity * shape_w, 0.0, 1.0);
                    let old = mask[idx] as f32;
                    mask[idx] = clamp(lerp(old, target, a), 0.0, 255.0).round() as u8;
                    min_x = min_x.min(px as u32);
                    min_y = min_y.min(py as u32);
                    max_x = max_x.max(px as u32);
                    max_y = max_y.max(py as u32);
                    mutated = true;
                }
            }
            if mutated {
                notify_layer_mutated(layer);
                return Some([min_x, min_y, max_x - min_x + 1, max_y - min_y + 1]);
            }
            return None;
        }

        // Paint layer RGBA mutation
        if layer.rgba.len() < expected_rgba {
            layer.rgba.resize(expected_rgba, 0);
        }
        if tool != BrushTool::Eraser {
            let mut sanitized = material.clone();
            sanitized.sanitize_finite();
            layer.material = sanitized;
        }

        let src_r = material.color[0] as f32 / 255.0;
        let src_g = material.color[1] as f32 / 255.0;
        let src_b = material.color[2] as f32 / 255.0;
        let mat_a = material.color[3] as f32 / 255.0;

        for dy in -r_ceil..=r_ceil {
            for dx in -r_ceil..=r_ceil {
                let shape_w = dab_weight_ex(
                    dx,
                    dy,
                    r_ceil,
                    radius,
                    eff_size,
                    tool,
                    alpha,
                    hardness,
                    alpha_rotation_rad,
                );
                if shape_w <= 0.0 {
                    continue;
                }
                let (px, py) = if seamless {
                    (
                        (cx_mod + dx as i64).rem_euclid(w) as usize,
                        (cy_mod + dy as i64).rem_euclid(h) as usize,
                    )
                } else {
                    let tx = (cx as i128) + (dx as i128);
                    let ty = (cy as i128) + (dy as i128);
                    if tx < 0 || tx >= w as i128 || ty < 0 || ty >= h as i128 {
                        continue;
                    }
                    (tx as usize, ty as usize)
                };
                let p = (py * (self.width as usize) + px) * 4;
                if tool == BrushTool::Eraser {
                    if lock_alpha {
                        continue;
                    }
                    let erase_a = clamp(eff_opacity * shape_w, 0.0, 1.0);
                    let old_a = layer.rgba[p + 3] as f32;
                    let new_a = clamp(old_a * (1.0 - erase_a), 0.0, 255.0).round() as u8;
                    layer.rgba[p + 3] = new_a;
                    if new_a == 0 {
                        layer.rgba[p] = 0;
                        layer.rgba[p + 1] = 0;
                        layer.rgba[p + 2] = 0;
                    }
                    min_x = min_x.min(px as u32);
                    min_y = min_y.min(py as u32);
                    max_x = max_x.max(px as u32);
                    max_y = max_y.max(py as u32);
                    mutated = true;
                } else {
                    let src_a = clamp(mat_a * eff_opacity * shape_w, 0.0, 1.0);
                    if src_a <= 0.0 {
                        continue;
                    }
                    if lock_alpha {
                        if layer.rgba[p + 3] == 0 {
                            continue;
                        }
                        let dst_r = layer.rgba[p] as f32 / 255.0;
                        let dst_g = layer.rgba[p + 1] as f32 / 255.0;
                        let dst_b = layer.rgba[p + 2] as f32 / 255.0;
                        layer.rgba[p] = (clamp(lerp(dst_r, src_r, src_a), 0.0, 1.0) * 255.0).round() as u8;
                        layer.rgba[p + 1] =
                            (clamp(lerp(dst_g, src_g, src_a), 0.0, 1.0) * 255.0).round() as u8;
                        layer.rgba[p + 2] =
                            (clamp(lerp(dst_b, src_b, src_a), 0.0, 1.0) * 255.0).round() as u8;
                        min_x = min_x.min(px as u32);
                        min_y = min_y.min(py as u32);
                        max_x = max_x.max(px as u32);
                        max_y = max_y.max(py as u32);
                        mutated = true;
                        continue;
                    }
                    let dst_a = layer.rgba[p + 3] as f32 / 255.0;
                    let out_a = src_a + dst_a * (1.0 - src_a);
                    if out_a > 1e-6 {
                        let dst_r = layer.rgba[p] as f32 / 255.0;
                        let dst_g = layer.rgba[p + 1] as f32 / 255.0;
                        let dst_b = layer.rgba[p + 2] as f32 / 255.0;
                        let inv = 1.0 - src_a;
                        let out_r = (src_r * src_a + dst_r * dst_a * inv) / out_a;
                        let out_g = (src_g * src_a + dst_g * dst_a * inv) / out_a;
                        let out_b = (src_b * src_a + dst_b * dst_a * inv) / out_a;
                        layer.rgba[p] = (clamp(out_r, 0.0, 1.0) * 255.0).round() as u8;
                        layer.rgba[p + 1] = (clamp(out_g, 0.0, 1.0) * 255.0).round() as u8;
                        layer.rgba[p + 2] = (clamp(out_b, 0.0, 1.0) * 255.0).round() as u8;
                        layer.rgba[p + 3] = (clamp(out_a, 0.0, 1.0) * 255.0).round() as u8;
                    }
                    min_x = min_x.min(px as u32);
                    min_y = min_y.min(py as u32);
                    max_x = max_x.max(px as u32);
                    max_y = max_y.max(py as u32);
                    mutated = true;
                }
            }
        }
        if mutated {
            notify_layer_mutated(layer);
            Some([min_x, min_y, max_x - min_x + 1, max_y - min_y + 1])
        } else {
            None
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn paint_dab(
        &mut self,
        x: f32,
        y: f32,
        tool: BrushTool,
        material: &PaintMaterial,
        brush_size: f32,
        opacity: f32,
        pressure: f32,
        tablet: &TabletSettings,
        alpha: Option<&BrushAlpha>,
        seamless: bool,
        edit_mask: bool,
    ) -> bool {
        self.paint_dab_ex(
            x,
            y,
            tool,
            material,
            brush_size,
            opacity,
            pressure,
            tablet,
            alpha,
            seamless,
            edit_mask,
            false,
        )
        .is_some()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn paint_stroke(
        &mut self,
        points: &[[f32; 2]],
        pressures: &[f32],
        tool: BrushTool,
        material: &PaintMaterial,
        brush_size: f32,
        opacity: f32,
        tablet: &TabletSettings,
        alpha: Option<&BrushAlpha>,
        seamless: bool,
        edit_mask: bool,
    ) -> bool {
        if points.is_empty()
            || !self.can_mutate_selected(edit_mask, tool)
            || points.iter().any(|p| !p[0].is_finite() || !p[1].is_finite())
        {
            return false;
        }
        let mut any = false;
        let p0 = pressures.first().copied().unwrap_or(1.0);
        let mut prev = points[0];
        if self.paint_dab(
            prev[0], prev[1], tool, material, brush_size, opacity, p0, tablet, alpha, seamless,
            edit_mask,
        ) {
            any = true;
        }

        let mut prev_p = p0;
        for (i, &raw_pt) in points.iter().enumerate().skip(1) {
            let next_p = pressures.get(i).copied().unwrap_or(prev_p);
            let next = tablet.smooth_point(prev, raw_pt);
            if !next[0].is_finite() || !next[1].is_finite() {
                continue;
            }
            let dist = ((next[0] - prev[0]).powi(2) + (next[1] - prev[1]).powi(2)).sqrt();
            if !dist.is_finite() {
                return any;
            }
            let eff_size = tablet.effective_size(brush_size, next_p);
            let step_len = (eff_size * 0.25).clamp(0.5, 2.0);
            let steps = ((dist / step_len).ceil().max(1.0) as usize).min(16384);
            for s in 1..=steps {
                let t = s as f32 / steps as f32;
                let ix = lerp(prev[0], next[0], t);
                let iy = lerp(prev[1], next[1], t);
                let ip = lerp(prev_p, next_p, t);
                if self.paint_dab(
                    ix, iy, tool, material, brush_size, opacity, ip, tablet, alpha, seamless,
                    edit_mask,
                ) {
                    any = true;
                }
            }
            prev = next;
            prev_p = next_p;
        }
        any
    }

    #[allow(clippy::too_many_arguments)]
    pub fn paint_line_ex(
        &mut self,
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
        tool: BrushTool,
        material: &PaintMaterial,
        brush_size: f32,
        opacity: f32,
        pressure: f32,
        tablet: &TabletSettings,
        alpha: Option<&BrushAlpha>,
        seamless: bool,
        edit_mask: bool,
        lock_alpha: bool,
    ) -> Option<[u32; 4]> {
        self.paint_line_with_dynamics(
            x0, y0, x1, y1, tool, material, brush_size, opacity, pressure, tablet, alpha, seamless,
            edit_mask, lock_alpha, 1.0, 0.0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn paint_line_with_dynamics(
        &mut self,
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
        tool: BrushTool,
        material: &PaintMaterial,
        brush_size: f32,
        opacity: f32,
        pressure: f32,
        tablet: &TabletSettings,
        alpha: Option<&BrushAlpha>,
        seamless: bool,
        edit_mask: bool,
        lock_alpha: bool,
        hardness: f32,
        alpha_rotation_rad: f32,
    ) -> Option<[u32; 4]> {
        if !self.can_mutate_selected(edit_mask, tool)
            || !x0.is_finite()
            || !y0.is_finite()
            || !x1.is_finite()
            || !y1.is_finite()
        {
            return None;
        }
        let dist = ((x1 - x0).powi(2) + (y1 - y0).powi(2)).sqrt();
        if !dist.is_finite() {
            return None;
        }
        let steps = (dist.ceil().max(1.0) as usize).min(16384);
        let mut dirty = None;
        for s in 0..=steps {
            let t = s as f32 / steps as f32;
            let ix = lerp(x0, x1, t);
            let iy = lerp(y0, y1, t);
            let d = self.paint_dab_with_dynamics(
                ix,
                iy,
                tool,
                material,
                brush_size,
                opacity,
                pressure,
                tablet,
                alpha,
                seamless,
                edit_mask,
                lock_alpha,
                hardness,
                alpha_rotation_rad,
            );
            dirty = union_rect(dirty, d);
        }
        dirty
    }

    #[allow(clippy::too_many_arguments)]
    pub fn paint_line(
        &mut self,
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
        tool: BrushTool,
        material: &PaintMaterial,
        brush_size: f32,
        opacity: f32,
        pressure: f32,
        tablet: &TabletSettings,
        alpha: Option<&BrushAlpha>,
        seamless: bool,
        edit_mask: bool,
    ) -> bool {
        self.paint_line_ex(
            x0, y0, x1, y1, tool, material, brush_size, opacity, pressure, tablet, alpha, seamless,
            edit_mask, false,
        )
        .is_some()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn paint_rect_ex(
        &mut self,
        x0: i32,
        y0: i32,
        x1: i32,
        y1: i32,
        filled: bool,
        tool: BrushTool,
        material: &PaintMaterial,
        brush_size: f32,
        opacity: f32,
        pressure: f32,
        tablet: &TabletSettings,
        alpha: Option<&BrushAlpha>,
        seamless: bool,
        edit_mask: bool,
        lock_alpha: bool,
    ) -> Option<[u32; 4]> {
        self.paint_rect_with_dynamics(
            x0, y0, x1, y1, filled, tool, material, brush_size, opacity, pressure, tablet, alpha,
            seamless, edit_mask, lock_alpha, 1.0, 0.0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn paint_rect_with_dynamics(
        &mut self,
        x0: i32,
        y0: i32,
        x1: i32,
        y1: i32,
        filled: bool,
        tool: BrushTool,
        material: &PaintMaterial,
        brush_size: f32,
        opacity: f32,
        pressure: f32,
        tablet: &TabletSettings,
        alpha: Option<&BrushAlpha>,
        seamless: bool,
        edit_mask: bool,
        lock_alpha: bool,
        hardness: f32,
        alpha_rotation_rad: f32,
    ) -> Option<[u32; 4]> {
        if !self.can_mutate_selected(edit_mask, tool) {
            return None;
        }
        let min_x = x0.min(x1) as i64;
        let max_x = x0.max(x1) as i64;
        let min_y = y0.min(y1) as i64;
        let max_y = y0.max(y1) as i64;

        let w = self.width as i64;
        let h = self.height as i64;
        if w <= 0 || h <= 0 {
            return None;
        }

        if !filled {
            let (cx0, cx1, cy0, cy1) = if seamless {
                (
                    min_x,
                    if max_x - min_x >= w { min_x + w - 1 } else { max_x },
                    min_y,
                    if max_y - min_y >= h { min_y + h - 1 } else { max_y },
                )
            } else {
                if max_x < 0 || min_x >= w || max_y < 0 || min_y >= h {
                    return None;
                }
                (
                    min_x.clamp(-1, w),
                    max_x.clamp(-1, w),
                    min_y.clamp(-1, h),
                    max_y.clamp(-1, h),
                )
            };
            let mut dirty = None;
            for (ax, ay, bx, by) in [
                (cx0 as f32, cy0 as f32, cx1 as f32, cy0 as f32),
                (cx1 as f32, cy0 as f32, cx1 as f32, cy1 as f32),
                (cx1 as f32, cy1 as f32, cx0 as f32, cy1 as f32),
                (cx0 as f32, cy1 as f32, cx0 as f32, cy0 as f32),
            ] {
                let d = self.paint_line_with_dynamics(
                    ax,
                    ay,
                    bx,
                    by,
                    tool,
                    material,
                    brush_size,
                    opacity,
                    pressure,
                    tablet,
                    alpha,
                    seamless,
                    edit_mask,
                    lock_alpha,
                    hardness,
                    alpha_rotation_rad,
                );
                dirty = union_rect(dirty, d);
            }
            return dirty;
        }

        let eff_opacity = tablet.effective_opacity(opacity, pressure);
        if eff_opacity <= 0.0 {
            return None;
        }
        let is_mask_edit = edit_mask || tool == BrushTool::Mask;
        let expected_mask = (w as usize) * (h as usize);
        let expected_rgba = expected_mask * 4;
        let layer = &mut self.layers[self.selected_index];
        let mut d_min_x = u32::MAX;
        let mut d_min_y = u32::MAX;
        let mut d_max_x = 0u32;
        let mut d_max_y = 0u32;
        let mut mutated = false;

        let (x_start, x_end, y_start, y_end) = if seamless {
            (
                min_x,
                if max_x - min_x >= w { min_x + w - 1 } else { max_x },
                min_y,
                if max_y - min_y >= h { min_y + h - 1 } else { max_y },
            )
        } else {
            if max_x < 0 || min_x >= w || max_y < 0 || min_y >= h {
                return None;
            }
            (
                min_x.max(0),
                max_x.min(w - 1),
                min_y.max(0),
                max_y.min(h - 1),
            )
        };

        if is_mask_edit {
            let mask = layer.mask.as_mut()?;
            if mask.len() < expected_mask {
                mask.resize(expected_mask, 255);
            }
            let target = if tool == BrushTool::Eraser {
                0.0
            } else {
                (0.299 * material.color[0] as f32
                    + 0.587 * material.color[1] as f32
                    + 0.114 * material.color[2] as f32)
                    * (material.color[3] as f32 / 255.0)
            };
            for py_raw in y_start..=y_end {
                let py = py_raw.rem_euclid(h) as usize;
                for px_raw in x_start..=x_end {
                    let px = px_raw.rem_euclid(w) as usize;
                    let idx = py * (w as usize) + px;
                    mask[idx] = clamp(lerp(mask[idx] as f32, target, eff_opacity), 0.0, 255.0)
                        .round() as u8;
                    d_min_x = d_min_x.min(px as u32);
                    d_min_y = d_min_y.min(py as u32);
                    d_max_x = d_max_x.max(px as u32);
                    d_max_y = d_max_y.max(py as u32);
                    mutated = true;
                }
            }
            if mutated {
                notify_layer_mutated(layer);
                return Some([d_min_x, d_min_y, d_max_x - d_min_x + 1, d_max_y - d_min_y + 1]);
            }
            return None;
        }

        if layer.rgba.len() < expected_rgba {
            layer.rgba.resize(expected_rgba, 0);
        }
        if tool != BrushTool::Eraser {
            let mut sanitized = material.clone();
            sanitized.sanitize_finite();
            layer.material = sanitized;
        }
        let src_r = material.color[0] as f32 / 255.0;
        let src_g = material.color[1] as f32 / 255.0;
        let src_b = material.color[2] as f32 / 255.0;
        let src_a = clamp((material.color[3] as f32 / 255.0) * eff_opacity, 0.0, 1.0);

        for py_raw in y_start..=y_end {
            let py = py_raw.rem_euclid(h) as usize;
            for px_raw in x_start..=x_end {
                let px = px_raw.rem_euclid(w) as usize;
                let p = (py * (w as usize) + px) * 4;
                if tool == BrushTool::Eraser {
                    if lock_alpha {
                        continue;
                    }
                    let old_a = layer.rgba[p + 3] as f32;
                    let new_a = clamp(old_a * (1.0 - eff_opacity), 0.0, 255.0).round() as u8;
                    layer.rgba[p + 3] = new_a;
                    if new_a == 0 {
                        layer.rgba[p] = 0;
                        layer.rgba[p + 1] = 0;
                        layer.rgba[p + 2] = 0;
                    }
                    d_min_x = d_min_x.min(px as u32);
                    d_min_y = d_min_y.min(py as u32);
                    d_max_x = d_max_x.max(px as u32);
                    d_max_y = d_max_y.max(py as u32);
                    mutated = true;
                } else if src_a > 0.0 {
                    if lock_alpha {
                        if layer.rgba[p + 3] == 0 {
                            continue;
                        }
                        let dr = layer.rgba[p] as f32 / 255.0;
                        let dg = layer.rgba[p + 1] as f32 / 255.0;
                        let db = layer.rgba[p + 2] as f32 / 255.0;
                        layer.rgba[p] = (clamp(lerp(dr, src_r, src_a), 0.0, 1.0) * 255.0).round() as u8;
                        layer.rgba[p + 1] =
                            (clamp(lerp(dg, src_g, src_a), 0.0, 1.0) * 255.0).round() as u8;
                        layer.rgba[p + 2] =
                            (clamp(lerp(db, src_b, src_a), 0.0, 1.0) * 255.0).round() as u8;
                        d_min_x = d_min_x.min(px as u32);
                        d_min_y = d_min_y.min(py as u32);
                        d_max_x = d_max_x.max(px as u32);
                        d_max_y = d_max_y.max(py as u32);
                        mutated = true;
                        continue;
                    }
                    let dst_a = layer.rgba[p + 3] as f32 / 255.0;
                    let out_a = src_a + dst_a * (1.0 - src_a);
                    if out_a > 1e-6 {
                        let inv = 1.0 - src_a;
                        let out_r =
                            ((layer.rgba[p] as f32 / 255.0) * dst_a * inv + src_r * src_a) / out_a;
                        let out_g = ((layer.rgba[p + 1] as f32 / 255.0) * dst_a * inv
                            + src_g * src_a)
                            / out_a;
                        let out_b = ((layer.rgba[p + 2] as f32 / 255.0) * dst_a * inv
                            + src_b * src_a)
                            / out_a;
                        layer.rgba[p] = (clamp(out_r, 0.0, 1.0) * 255.0).round() as u8;
                        layer.rgba[p + 1] = (clamp(out_g, 0.0, 1.0) * 255.0).round() as u8;
                        layer.rgba[p + 2] = (clamp(out_b, 0.0, 1.0) * 255.0).round() as u8;
                        layer.rgba[p + 3] = (clamp(out_a, 0.0, 1.0) * 255.0).round() as u8;
                    }
                    d_min_x = d_min_x.min(px as u32);
                    d_min_y = d_min_y.min(py as u32);
                    d_max_x = d_max_x.max(px as u32);
                    d_max_y = d_max_y.max(py as u32);
                    mutated = true;
                }
            }
        }
        if mutated {
            notify_layer_mutated(layer);
            Some([d_min_x, d_min_y, d_max_x - d_min_x + 1, d_max_y - d_min_y + 1])
        } else {
            None
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn paint_rect(
        &mut self,
        x0: i32,
        y0: i32,
        x1: i32,
        y1: i32,
        filled: bool,
        tool: BrushTool,
        material: &PaintMaterial,
        brush_size: f32,
        opacity: f32,
        pressure: f32,
        tablet: &TabletSettings,
        alpha: Option<&BrushAlpha>,
        seamless: bool,
        edit_mask: bool,
    ) -> bool {
        self.paint_rect_ex(
            x0, y0, x1, y1, filled, tool, material, brush_size, opacity, pressure, tablet, alpha,
            seamless, edit_mask, false,
        )
        .is_some()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn paint_ellipse(
        &mut self,
        x0: i32,
        y0: i32,
        x1: i32,
        y1: i32,
        filled: bool,
        tool: BrushTool,
        material: &PaintMaterial,
        brush_size: f32,
        opacity: f32,
        pressure: f32,
        tablet: &TabletSettings,
        alpha: Option<&BrushAlpha>,
        seamless: bool,
        edit_mask: bool,
        lock_alpha: bool,
    ) -> Option<[u32; 4]> {
        self.paint_ellipse_with_dynamics(
            x0, y0, x1, y1, filled, tool, material, brush_size, opacity, pressure, tablet, alpha,
            seamless, edit_mask, lock_alpha, 1.0, 0.0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn paint_ellipse_with_dynamics(
        &mut self,
        x0: i32,
        y0: i32,
        x1: i32,
        y1: i32,
        filled: bool,
        tool: BrushTool,
        material: &PaintMaterial,
        brush_size: f32,
        opacity: f32,
        pressure: f32,
        tablet: &TabletSettings,
        alpha: Option<&BrushAlpha>,
        seamless: bool,
        edit_mask: bool,
        lock_alpha: bool,
        hardness: f32,
        alpha_rotation_rad: f32,
    ) -> Option<[u32; 4]> {
        if !self.can_mutate_selected(edit_mask, tool) || self.width == 0 || self.height == 0 {
            return None;
        }
        let min_x = x0.min(x1) as i64;
        let max_x = x0.max(x1) as i64;
        let min_y = y0.min(y1) as i64;
        let max_y = y0.max(y1) as i64;
        let w = self.width as i64;
        let h = self.height as i64;

        let cx = (min_x + max_x) as f32 * 0.5;
        let cy = (min_y + max_y) as f32 * 0.5;
        let rx = ((max_x - min_x) as f32 * 0.5).max(0.5);
        let ry = ((max_y - min_y) as f32 * 0.5).max(0.5);

        if !filled {
            let perim = std::f32::consts::TAU * rx.max(ry);
            let steps = (perim.ceil() as usize).clamp(16, 4096);
            let mut dirty = None;
            for i in 0..steps {
                let ang = std::f32::consts::TAU * (i as f32 / steps as f32);
                let px = cx + rx * ang.cos();
                let py = cy + ry * ang.sin();
                let d = self.paint_dab_with_dynamics(
                    px,
                    py,
                    tool,
                    material,
                    brush_size,
                    opacity,
                    pressure,
                    tablet,
                    alpha,
                    seamless,
                    edit_mask,
                    lock_alpha,
                    hardness,
                    alpha_rotation_rad,
                );
                dirty = union_rect(dirty, d);
            }
            return dirty;
        }

        let eff_opacity = tablet.effective_opacity(opacity, pressure);
        if eff_opacity <= 0.0 {
            return None;
        }
        let is_mask_edit = edit_mask || tool == BrushTool::Mask;
        let expected_mask = (w as usize) * (h as usize);
        let expected_rgba = expected_mask * 4;
        let layer = &mut self.layers[self.selected_index];

        let (x_start, x_end, y_start, y_end) = if seamless {
            (
                min_x,
                if max_x - min_x >= w { min_x + w - 1 } else { max_x },
                min_y,
                if max_y - min_y >= h { min_y + h - 1 } else { max_y },
            )
        } else {
            if max_x < 0 || min_x >= w || max_y < 0 || min_y >= h {
                return None;
            }
            (
                min_x.max(0),
                max_x.min(w - 1),
                min_y.max(0),
                max_y.min(h - 1),
            )
        };

        let mut d_min_x = u32::MAX;
        let mut d_min_y = u32::MAX;
        let mut d_max_x = 0u32;
        let mut d_max_y = 0u32;
        let mut mutated = false;

        if is_mask_edit {
            let mask = layer.mask.as_mut()?;
            if mask.len() < expected_mask {
                mask.resize(expected_mask, 255);
            }
            let target = if tool == BrushTool::Eraser {
                0.0
            } else {
                (0.299 * material.color[0] as f32
                    + 0.587 * material.color[1] as f32
                    + 0.114 * material.color[2] as f32)
                    * (material.color[3] as f32 / 255.0)
            };
            for py_raw in y_start..=y_end {
                let ny = (py_raw as f32 - cy) / ry;
                let py = py_raw.rem_euclid(h) as usize;
                for px_raw in x_start..=x_end {
                    let nx = (px_raw as f32 - cx) / rx;
                    if nx * nx + ny * ny > 1.0 + 1e-4 {
                        continue;
                    }
                    let px = px_raw.rem_euclid(w) as usize;
                    let idx = py * (w as usize) + px;
                    mask[idx] = clamp(lerp(mask[idx] as f32, target, eff_opacity), 0.0, 255.0)
                        .round() as u8;
                    d_min_x = d_min_x.min(px as u32);
                    d_min_y = d_min_y.min(py as u32);
                    d_max_x = d_max_x.max(px as u32);
                    d_max_y = d_max_y.max(py as u32);
                    mutated = true;
                }
            }
            if mutated {
                notify_layer_mutated(layer);
                return Some([d_min_x, d_min_y, d_max_x - d_min_x + 1, d_max_y - d_min_y + 1]);
            }
            return None;
        }

        if layer.rgba.len() < expected_rgba {
            layer.rgba.resize(expected_rgba, 0);
        }
        let mut sanitized = material.clone();
        sanitized.sanitize_finite();
        layer.material = sanitized;

        let src_r = material.color[0] as f32 / 255.0;
        let src_g = material.color[1] as f32 / 255.0;
        let src_b = material.color[2] as f32 / 255.0;
        let src_a = clamp((material.color[3] as f32 / 255.0) * eff_opacity, 0.0, 1.0);
        if src_a <= 0.0 {
            return None;
        }

        for py_raw in y_start..=y_end {
            let ny = (py_raw as f32 - cy) / ry;
            let py = py_raw.rem_euclid(h) as usize;
            for px_raw in x_start..=x_end {
                let nx = (px_raw as f32 - cx) / rx;
                if nx * nx + ny * ny > 1.0 + 1e-4 {
                    continue;
                }
                let px = px_raw.rem_euclid(w) as usize;
                let p = (py * (w as usize) + px) * 4;
                if lock_alpha {
                    if layer.rgba[p + 3] == 0 {
                        continue;
                    }
                    let dr = layer.rgba[p] as f32 / 255.0;
                    let dg = layer.rgba[p + 1] as f32 / 255.0;
                    let db = layer.rgba[p + 2] as f32 / 255.0;
                    layer.rgba[p] = (clamp(lerp(dr, src_r, src_a), 0.0, 1.0) * 255.0).round() as u8;
                    layer.rgba[p + 1] =
                        (clamp(lerp(dg, src_g, src_a), 0.0, 1.0) * 255.0).round() as u8;
                    layer.rgba[p + 2] =
                        (clamp(lerp(db, src_b, src_a), 0.0, 1.0) * 255.0).round() as u8;
                } else {
                    let dst_a = layer.rgba[p + 3] as f32 / 255.0;
                    let out_a = src_a + dst_a * (1.0 - src_a);
                    if out_a > 1e-6 {
                        let inv = 1.0 - src_a;
                        let out_r =
                            ((layer.rgba[p] as f32 / 255.0) * dst_a * inv + src_r * src_a) / out_a;
                        let out_g = ((layer.rgba[p + 1] as f32 / 255.0) * dst_a * inv
                            + src_g * src_a)
                            / out_a;
                        let out_b = ((layer.rgba[p + 2] as f32 / 255.0) * dst_a * inv
                            + src_b * src_a)
                            / out_a;
                        layer.rgba[p] = (clamp(out_r, 0.0, 1.0) * 255.0).round() as u8;
                        layer.rgba[p + 1] = (clamp(out_g, 0.0, 1.0) * 255.0).round() as u8;
                        layer.rgba[p + 2] = (clamp(out_b, 0.0, 1.0) * 255.0).round() as u8;
                        layer.rgba[p + 3] = (clamp(out_a, 0.0, 1.0) * 255.0).round() as u8;
                    }
                }
                d_min_x = d_min_x.min(px as u32);
                d_min_y = d_min_y.min(py as u32);
                d_max_x = d_max_x.max(px as u32);
                d_max_y = d_max_y.max(py as u32);
                mutated = true;
            }
        }

        if mutated {
            notify_layer_mutated(layer);
            Some([d_min_x, d_min_y, d_max_x - d_min_x + 1, d_max_y - d_min_y + 1])
        } else {
            None
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn paint_gradient(
        &mut self,
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
        color_start: [u8; 4],
        color_end: [u8; 4],
        opacity: f32,
        seamless: bool,
        edit_mask: bool,
        lock_alpha: bool,
    ) -> Option<[u32; 4]> {
        if !self.can_mutate_selected(edit_mask, BrushTool::Gradient)
            || self.width == 0
            || self.height == 0
            || !x0.is_finite()
            || !y0.is_finite()
            || !x1.is_finite()
            || !y1.is_finite()
        {
            return None;
        }
        let op = clamp(opacity, 0.0, 1.0);
        if op <= 0.0 {
            return None;
        }
        let w = self.width;
        let h = self.height;
        let count = (w as usize).saturating_mul(h as usize);
        let dx = x1 - x0;
        let dy = y1 - y0;
        let len_sq = dx * dx + dy * dy;
        let wf = w as f32;
        let hf = h as f32;
        let mx = x0 + 0.5 * dx;
        let my = y0 + 0.5 * dy;
        let grad_t = |px: u32, py: u32| -> f32 {
            if !len_sq.is_finite() || len_sq <= 1e-6 {
                return 0.0;
            }
            let (rx, ry) = if seamless {
                (
                    ((px as f32 - mx) + 0.5 * wf).rem_euclid(wf) - 0.5 * wf + 0.5 * dx,
                    ((py as f32 - my) + 0.5 * hf).rem_euclid(hf) - 0.5 * hf + 0.5 * dy,
                )
            } else {
                (px as f32 - x0, py as f32 - y0)
            };
            clamp((rx * dx + ry * dy) / len_sq, 0.0, 1.0)
        };

        let layer = &mut self.layers[self.selected_index];
        if edit_mask {
            let mask = layer.mask.as_mut()?;
            if mask.len() < count {
                mask.resize(count, 255);
            }
            let l0 = 0.299 * color_start[0] as f32
                + 0.587 * color_start[1] as f32
                + 0.114 * color_start[2] as f32;
            let l1 = 0.299 * color_end[0] as f32
                + 0.587 * color_end[1] as f32
                + 0.114 * color_end[2] as f32;
            for py in 0..h {
                for px in 0..w {
                    let t = grad_t(px, py);
                    let idx = (py as usize) * (w as usize) + (px as usize);
                    let target = lerp(l0, l1, t);
                    mask[idx] = clamp(lerp(mask[idx] as f32, target, op), 0.0, 255.0).round() as u8;
                }
            }
            notify_layer_mutated(layer);
            return Some([0, 0, w, h]);
        }

        if layer.rgba.len() < count * 4 {
            layer.rgba.resize(count * 4, 0);
        }

        for py in 0..h {
            for px in 0..w {
                let t = grad_t(px, py);
                let sr = lerp(color_start[0] as f32, color_end[0] as f32, t) / 255.0;
                let sg = lerp(color_start[1] as f32, color_end[1] as f32, t) / 255.0;
                let sb = lerp(color_start[2] as f32, color_end[2] as f32, t) / 255.0;
                let sa = (lerp(color_start[3] as f32, color_end[3] as f32, t) / 255.0) * op;
                if sa <= 0.0 {
                    continue;
                }
                let p = ((py as usize) * (w as usize) + (px as usize)) * 4;
                if lock_alpha {
                    if layer.rgba[p + 3] == 0 {
                        continue;
                    }
                    let dr = layer.rgba[p] as f32 / 255.0;
                    let dg = layer.rgba[p + 1] as f32 / 255.0;
                    let db = layer.rgba[p + 2] as f32 / 255.0;
                    layer.rgba[p] = (clamp(lerp(dr, sr, sa), 0.0, 1.0) * 255.0).round() as u8;
                    layer.rgba[p + 1] = (clamp(lerp(dg, sg, sa), 0.0, 1.0) * 255.0).round() as u8;
                    layer.rgba[p + 2] = (clamp(lerp(db, sb, sa), 0.0, 1.0) * 255.0).round() as u8;
                } else {
                    let dst_a = layer.rgba[p + 3] as f32 / 255.0;
                    let out_a = sa + dst_a * (1.0 - sa);
                    if out_a > 1e-6 {
                        let inv = 1.0 - sa;
                        let out_r = ((layer.rgba[p] as f32 / 255.0) * dst_a * inv + sr * sa) / out_a;
                        let out_g =
                            ((layer.rgba[p + 1] as f32 / 255.0) * dst_a * inv + sg * sa) / out_a;
                        let out_b =
                            ((layer.rgba[p + 2] as f32 / 255.0) * dst_a * inv + sb * sa) / out_a;
                        layer.rgba[p] = (clamp(out_r, 0.0, 1.0) * 255.0).round() as u8;
                        layer.rgba[p + 1] = (clamp(out_g, 0.0, 1.0) * 255.0).round() as u8;
                        layer.rgba[p + 2] = (clamp(out_b, 0.0, 1.0) * 255.0).round() as u8;
                        layer.rgba[p + 3] = (clamp(out_a, 0.0, 1.0) * 255.0).round() as u8;
                    }
                }
            }
        }
        notify_layer_mutated(layer);
        Some([0, 0, w, h])
    }

    #[allow(clippy::too_many_arguments)]
    pub fn paint_smudge(
        &mut self,
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
        brush_size: f32,
        strength: f32,
        pressure: f32,
        tablet: &TabletSettings,
        seamless: bool,
        lock_alpha: bool,
    ) -> Option<[u32; 4]> {
        if !self.can_mutate_selected(false, BrushTool::Smudge)
            || self.width == 0
            || self.height == 0
            || !x0.is_finite()
            || !y0.is_finite()
            || !x1.is_finite()
            || !y1.is_finite()
        {
            return None;
        }
        let w = self.width as i64;
        let h = self.height as i64;
        let count = (w as usize).saturating_mul(h as usize);
        let eff_size = tablet.effective_size(brush_size, pressure);
        let eff_str = clamp(tablet.effective_opacity(strength, pressure), 0.05, 0.98);
        let radius = ((eff_size - 1.0) * 0.5).max(0.0);
        let r_ceil = radius.ceil() as i32;

        let layer = &mut self.layers[self.selected_index];
        if layer.rgba.len() < count * 4 {
            layer.rgba.resize(count * 4, 0);
        }

        let sample_px = |rgba: &[u8], sx: i64, sy: i64| -> [f32; 4] {
            let (px, py) = if seamless {
                (sx.rem_euclid(w) as usize, sy.rem_euclid(h) as usize)
            } else {
                (sx.clamp(0, w - 1) as usize, sy.clamp(0, h - 1) as usize)
            };
            let p = (py * (w as usize) + px) * 4;
            [
                rgba[p] as f32 / 255.0,
                rgba[p + 1] as f32 / 255.0,
                rgba[p + 2] as f32 / 255.0,
                rgba[p + 3] as f32 / 255.0,
            ]
        };

        let mut carry = sample_px(&layer.rgba, x0.round() as i64, y0.round() as i64);
        let dist = ((x1 - x0).powi(2) + (y1 - y0).powi(2)).sqrt();
        if !dist.is_finite() {
            return None;
        }
        let step_len = (eff_size * 0.25).clamp(0.5, 2.0);
        let steps = ((dist / step_len).ceil().max(1.0) as usize).min(8192);

        let mut d_min_x = u32::MAX;
        let mut d_min_y = u32::MAX;
        let mut d_max_x = 0u32;
        let mut d_max_y = 0u32;
        let mut mutated = false;

        for s in 1..=steps {
            let t = s as f32 / steps as f32;
            let cx = lerp(x0, x1, t).round() as i64;
            let cy = lerp(y0, y1, t).round() as i64;

            let under = sample_px(&layer.rgba, cx, cy);
            for dy in -r_ceil..=r_ceil {
                for dx in -r_ceil..=r_ceil {
                    let wt = dab_weight(dx, dy, r_ceil, radius, eff_size, BrushTool::Smudge, None);
                    if wt <= 0.0 {
                        continue;
                    }
                    let (px, py) = if seamless {
                        (
                            (cx + dx as i64).rem_euclid(w) as usize,
                            (cy + dy as i64).rem_euclid(h) as usize,
                        )
                    } else {
                        let tx = cx + dx as i64;
                        let ty = cy + dy as i64;
                        if tx < 0 || tx >= w || ty < 0 || ty >= h {
                            continue;
                        }
                        (tx as usize, ty as usize)
                    };
                    let p = (py * (w as usize) + px) * 4;
                    if lock_alpha && layer.rgba[p + 3] == 0 {
                        continue;
                    }
                    let mix_w = eff_str * wt;
                    for c in 0..3 {
                        let dst = layer.rgba[p + c] as f32 / 255.0;
                        layer.rgba[p + c] =
                            (clamp(lerp(dst, carry[c], mix_w), 0.0, 1.0) * 255.0).round() as u8;
                    }
                    if !lock_alpha {
                        let dst_a = layer.rgba[p + 3] as f32 / 255.0;
                        layer.rgba[p + 3] =
                            (clamp(lerp(dst_a, carry[3], mix_w), 0.0, 1.0) * 255.0).round() as u8;
                    }
                    d_min_x = d_min_x.min(px as u32);
                    d_min_y = d_min_y.min(py as u32);
                    d_max_x = d_max_x.max(px as u32);
                    d_max_y = d_max_y.max(py as u32);
                    mutated = true;
                }
            }
            for c in 0..4 {
                carry[c] = lerp(carry[c], under[c], 0.35);
            }
        }

        if mutated {
            notify_layer_mutated(layer);
            Some([d_min_x, d_min_y, d_max_x - d_min_x + 1, d_max_y - d_min_y + 1])
        } else {
            None
        }
    }

    /// Scanline + bitset flood fill returning the dirty bounding rectangle if any pixels changed.
    pub fn flood_fill_ex(
        &mut self,
        x: i32,
        y: i32,
        color: [u8; 4],
        tolerance: u8,
        seamless: bool,
    ) -> Option<[u32; 4]> {
        self.flood_fill_impl(x, y, color, tolerance, seamless, |_, _, _, _, _| {})
    }

    /// Scanline + bitset flood fill that invokes `on_dirty_span(x0, y0, x1, y1)` with inclusive
    /// pixel bounds immediately before mutating each contiguous span.
    pub fn flood_fill_with_tile_capture<F: FnMut(u32, u32, u32, u32)>(
        &mut self,
        x: i32,
        y: i32,
        color: [u8; 4],
        tolerance: u8,
        seamless: bool,
        mut on_dirty_span: F,
    ) -> Option<[u32; 4]> {
        self.flood_fill_impl(x, y, color, tolerance, seamless, |_, x0, y0, x1, y1| {
            on_dirty_span(x0, y0, x1, y1);
        })
    }

    /// Scanline + bitset flood fill that invokes `on_dirty_span(&layer, x0, y0, x1, y1)` with
    /// inclusive pixel bounds immediately before mutating each contiguous span, allowing callers
    /// to read untouched layer bytes into tile-patch undo buffers without copying the full layer.
    pub fn flood_fill_with_layer_capture<F: FnMut(&Layer, u32, u32, u32, u32)>(
        &mut self,
        x: i32,
        y: i32,
        color: [u8; 4],
        tolerance: u8,
        seamless: bool,
        on_dirty_span: F,
    ) -> Option<[u32; 4]> {
        self.flood_fill_impl(x, y, color, tolerance, seamless, on_dirty_span)
    }

    fn flood_fill_impl<F: FnMut(&Layer, u32, u32, u32, u32)>(
        &mut self,
        x: i32,
        y: i32,
        color: [u8; 4],
        tolerance: u8,
        seamless: bool,
        mut on_dirty_span: F,
    ) -> Option<[u32; 4]> {
        let layer = self.layers.get_mut(self.selected_index)?;
        if layer.kind != LayerKind::Paint || self.width == 0 || self.height == 0 {
            return None;
        }

        let w = self.width as i64;
        let h = self.height as i64;
        let w_u = self.width as usize;
        let (sx, sy) = if seamless {
            ((x as i64).rem_euclid(w), (y as i64).rem_euclid(h))
        } else {
            let xi = x as i64;
            let yi = y as i64;
            if xi < 0 || xi >= w || yi < 0 || yi >= h {
                return None;
            }
            (xi, yi)
        };

        let pixel_count = w_u.saturating_mul(h as usize);
        if layer.rgba.len() < pixel_count * 4 {
            layer.rgba.resize(pixel_count * 4, 0);
        }

        let start_idx = (sy as usize) * w_u + (sx as usize);
        let start_p = start_idx * 4;
        let sr = layer.rgba[start_p];
        let sg = layer.rgba[start_p + 1];
        let sb = layer.rgba[start_p + 2];
        let sa = layer.rgba[start_p + 3];

        if [sr, sg, sb, sa] == color {
            return None;
        }

        let tol = tolerance as u16;
        let matches = |rgba: &[u8], idx: usize| -> bool {
            let p = idx * 4;
            let dr = (rgba[p] as i16 - sr as i16).unsigned_abs();
            let dg = (rgba[p + 1] as i16 - sg as i16).unsigned_abs();
            let db = (rgba[p + 2] as i16 - sb as i16).unsigned_abs();
            let da = (rgba[p + 3] as i16 - sa as i16).unsigned_abs();
            dr.max(dg).max(db).max(da) <= tol
        };

        let mut visited = vec![0u64; pixel_count.div_ceil(64)];
        #[inline]
        fn is_vis(bits: &[u64], idx: usize) -> bool {
            (bits[idx >> 6] & (1u64 << (idx & 63))) != 0
        }
        #[inline]
        fn set_vis(bits: &mut [u64], idx: usize) {
            bits[idx >> 6] |= 1u64 << (idx & 63);
        }

        let mut queue = VecDeque::<u32>::new();
        set_vis(&mut visited, start_idx);
        queue.push_back(start_idx as u32);

        let mut min_x = u32::MAX;
        let mut min_y = u32::MAX;
        let mut max_x = 0u32;
        let mut max_y = 0u32;
        let mut filled_any = false;
        let mut span_x = Vec::<usize>::new();

        while let Some(seed) = queue.pop_front() {
            let seed_idx = seed as usize;
            let cy = (seed_idx / w_u) as i64;
            let cx = (seed_idx % w_u) as i64;
            if !matches(&layer.rgba, seed_idx) {
                continue;
            }

            span_x.clear();
            span_x.push(cx as usize);

            // Walk left along row cy
            let mut lx = cx;
            let mut wrapped_left = false;
            while span_x.len() < w_u {
                let nx = if seamless {
                    if lx == 0 {
                        wrapped_left = true;
                        w - 1
                    } else {
                        lx - 1
                    }
                } else {
                    if lx <= 0 {
                        break;
                    }
                    lx - 1
                };
                let nidx = (cy as usize) * w_u + (nx as usize);
                if is_vis(&visited, nidx) || !matches(&layer.rgba, nidx) {
                    if seamless && lx == 0 {
                        wrapped_left = false;
                    }
                    break;
                }
                set_vis(&mut visited, nidx);
                span_x.push(nx as usize);
                lx = nx;
            }

            // Walk right along row cy
            let mut rx = cx;
            let mut wrapped_right = false;
            while span_x.len() < w_u {
                let nx = if seamless {
                    if rx + 1 >= w {
                        wrapped_right = true;
                        0
                    } else {
                        rx + 1
                    }
                } else {
                    if rx + 1 >= w {
                        break;
                    }
                    rx + 1
                };
                let nidx = (cy as usize) * w_u + (nx as usize);
                if is_vis(&visited, nidx) || !matches(&layer.rgba, nidx) {
                    if seamless && rx + 1 >= w {
                        wrapped_right = false;
                    }
                    break;
                }
                set_vis(&mut visited, nidx);
                span_x.push(nx as usize);
                rx = nx;
            }

            let y_u = cy as usize;
            let y_u32 = cy as u32;
            let mut spans_buf = [(0u32, 0u32); 2];
            let spans_len = if span_x.len() >= w_u {
                spans_buf[0] = (0, (w_u - 1) as u32);
                1
            } else if wrapped_left || wrapped_right {
                spans_buf[0] = (0, rx as u32);
                spans_buf[1] = (lx as u32, (w_u - 1) as u32);
                2
            } else {
                spans_buf[0] = (lx as u32, rx as u32);
                1
            };

            for &(sx0, sx1) in &spans_buf[..spans_len] {
                on_dirty_span(layer, sx0, y_u32, sx1, y_u32);
            }

            for &x_u in &span_x {
                let p = (y_u * w_u + x_u) * 4;
                layer.rgba[p..p + 4].copy_from_slice(&color);
                min_x = min_x.min(x_u as u32);
                min_y = min_y.min(y_u32);
                max_x = max_x.max(x_u as u32);
                max_y = max_y.max(y_u32);
                filled_any = true;
            }

            // Enqueue vertical neighbors (scanning in contiguous sub-segments)
            for ny_raw in [cy - 1, cy + 1] {
                let ny = if seamless {
                    ny_raw.rem_euclid(h)
                } else if ny_raw < 0 || ny_raw >= h {
                    continue;
                } else {
                    ny_raw
                };
                let ny_u = ny as usize;
                for &(sx0, sx1) in &spans_buf[..spans_len] {
                    let mut in_run = false;
                    for x_u in (sx0 as usize)..=(sx1 as usize) {
                        let nidx = ny_u * w_u + x_u;
                        if !is_vis(&visited, nidx) && matches(&layer.rgba, nidx) {
                            if !in_run {
                                set_vis(&mut visited, nidx);
                                queue.push_back(nidx as u32);
                                in_run = true;
                            }
                        } else {
                            in_run = false;
                        }
                    }
                }
            }
        }

        if filled_any {
            layer.material.color = color;
            notify_layer_mutated(layer);
            Some([min_x, min_y, max_x - min_x + 1, max_y - min_y + 1])
        } else {
            None
        }
    }

    pub fn flood_fill(
        &mut self,
        x: i32,
        y: i32,
        color: [u8; 4],
        tolerance: u8,
        seamless: bool,
    ) -> bool {
        self.flood_fill_ex(x, y, color, tolerance, seamless).is_some()
    }

    pub fn pick_color(&self, x: i32, y: i32, seamless: bool) -> [u8; 4] {
        if self.width == 0 || self.height == 0 {
            return [0, 0, 0, 255];
        }
        let w = self.width as i64;
        let h = self.height as i64;
        let (px, py) = if seamless {
            (
                (x as i64).rem_euclid(w) as usize,
                (y as i64).rem_euclid(h) as usize,
            )
        } else {
            (
                (x as i64).clamp(0, w - 1) as usize,
                (y as i64).clamp(0, h - 1) as usize,
            )
        };
        let idx = py * (self.width as usize) + px;
        let p = idx * 4;

        let mut out = [0u8, 0u8, 0u8, 255u8];
        for layer in &self.layers {
            if !layer.visible || !layer.channels.diffuse || layer.opacity <= 0.0 {
                continue;
            }
            if layer.kind == LayerKind::Filter {
                continue;
            }
            let mask_w = layer
                .mask
                .as_ref()
                .and_then(|m| m.get(idx).copied())
                .map(|v| v as f32 / 255.0)
                .unwrap_or(1.0);
            let src = match layer.kind {
                LayerKind::Fill => layer.material.color,
                LayerKind::Base | LayerKind::Paint => {
                    if p + 3 < layer.rgba.len() {
                        [
                            layer.rgba[p],
                            layer.rgba[p + 1],
                            layer.rgba[p + 2],
                            layer.rgba[p + 3],
                        ]
                    } else {
                        continue;
                    }
                }
                LayerKind::Filter => continue,
            };
            let w_eff = clamp(layer.opacity, 0.0, 1.0) * mask_w * (src[3] as f32 / 255.0);
            if w_eff <= 0.0 {
                continue;
            }
            out[0] = blend_u8(out[0], src[0], layer.blend_mode, w_eff);
            out[1] = blend_u8(out[1], src[1], layer.blend_mode, w_eff);
            out[2] = blend_u8(out[2], src[2], layer.blend_mode, w_eff);
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_layer_range_full(
        &self,
        start_idx: usize,
        end_idx: usize,
        params: &ChannelParams,
        options: &PbrGeneratorOptions,
        rules: &[ColorMaskRule],
        rules_hash: u64,
        cache: &mut CompositeCache,
        out: &mut PbrMaps,
    ) {
        let w = self.width;
        let h = self.height;
        let count = (w as usize).saturating_mul(h as usize);
        let params_hash = hash_channel_params(params);
        let options_hash = hash_pbr_options(options);

        for layer in &self.layers[start_idx..end_idx] {
            if !layer.visible {
                continue;
            }
            let base_op = clamp(layer.opacity, 0.0, 1.0);
            if base_op <= 0.0 {
                continue;
            }

            match layer.kind {
                LayerKind::Base => {
                    let derived = get_or_derive_base(
                        cache,
                        layer,
                        w,
                        h,
                        params,
                        options,
                        rules,
                        params_hash,
                        options_hash,
                        rules_hash,
                    );
                    let src_alpha = &layer.rgba;
                    let has_matching_rgba = src_alpha.len() == count * 4;
                    for i in 0..count {
                        let p = i * 4;
                        let mask_w = layer
                            .mask
                            .as_ref()
                            .and_then(|m| m.get(i).copied())
                            .map(|v| v as f32 / 255.0)
                            .unwrap_or(1.0);
                        let alpha_b = if has_matching_rgba {
                            src_alpha[p + 3] as f32 / 255.0
                        } else {
                            derived.diffuse[p + 3] as f32 / 255.0
                        };
                        let w_eff = base_op * mask_w * alpha_b;
                        if w_eff <= 0.0 {
                            continue;
                        }
                        blend_pbr_pixel(
                            out,
                            derived,
                            i,
                            &layer.channels,
                            layer.blend_mode,
                            w_eff,
                        );
                    }
                }
                LayerKind::Fill | LayerKind::Paint => {
                    let prev_height = if layer.channels.height && layer.channels.normal {
                        Some(out.height_map.clone())
                    } else {
                        None
                    };

                    let mat_h = clamp(layer.material.height, 0.0, 1.0);
                    let mat_r = clamp(layer.material.roughness, 0.04, 1.0);
                    let mat_m = clamp(layer.material.metallic, 0.0, 1.0);
                    let mat_a = clamp(layer.material.ao, 0.0, 1.0);
                    let mat_e = [
                        layer.material.emission[0].max(0.0),
                        layer.material.emission[1].max(0.0),
                        layer.material.emission[2].max(0.0),
                    ];

                    for i in 0..count {
                        apply_paint_fill_pixel(
                            out, layer, i, base_op, mat_h, mat_r, mat_m, mat_a, mat_e,
                        );
                    }

                    if let Some(prev_h) = prev_height {
                        let mut delta_h = vec![0.0f32; count];
                        for i in 0..count {
                            delta_h[i] = out.height_map[i] - prev_h[i];
                        }
                        let (k_side, k_center, div) = match params.normal_kernel {
                            NormalKernel::Sobel => (1.0f32, 2.0f32, 4.0f32),
                            NormalKernel::Scharr => (3.0f32, 10.0f32, 16.0f32),
                        };
                        let flip_y = if params.normal_flip_y { -1.0f32 } else { 1.0f32 };
                        let strength = params.normal_strength;
                        let sample_d = |sx: i32, sy: i32| -> f32 {
                            let (wx, wy) = if params.seamless {
                                (sx.rem_euclid(w as i32), sy.rem_euclid(h as i32))
                            } else {
                                (sx.clamp(0, w as i32 - 1), sy.clamp(0, h as i32 - 1))
                            };
                            delta_h[(wy as usize) * (w as usize) + (wx as usize)]
                        };
                        for y in 0..h as i32 {
                            for x in 0..w as i32 {
                                let tl = sample_d(x - 1, y - 1);
                                let t = sample_d(x, y - 1);
                                let tr = sample_d(x + 1, y - 1);
                                let l = sample_d(x - 1, y);
                                let r = sample_d(x + 1, y);
                                let bl = sample_d(x - 1, y + 1);
                                let b = sample_d(x, y + 1);
                                let br = sample_d(x + 1, y + 1);

                                let dx = ((tr * k_side + r * k_center + br * k_side)
                                    - (tl * k_side + l * k_center + bl * k_side))
                                    / div;
                                let dy = ((bl * k_side + b * k_center + br * k_side)
                                    - (tl * k_side + t * k_center + tr * k_side))
                                    / div;

                                if dx.abs() > 1e-6 || dy.abs() > 1e-6 {
                                    let idx = (y as usize) * (w as usize) + (x as usize);
                                    let cur = out.normal[idx];
                                    out.normal[idx] = normalize3([
                                        cur[0] - dx * strength,
                                        cur[1] - dy * strength * flip_y,
                                        cur[2],
                                    ]);
                                }
                            }
                        }
                    }
                }
                LayerKind::Filter => {
                    let mut settings = layer.filter.clone().unwrap_or_default();
                    settings.sanitize_finite();
                    settings.target_size = None;
                    let (filtered_diffuse, fw, fh) =
                        apply_retro_filters(&out.diffuse, w, h, &settings);
                    let fitted_diffuse =
                        if fw == w && fh == h && filtered_diffuse.len() == count * 4 {
                            filtered_diffuse
                        } else {
                            resize_rgba(&filtered_diffuse, fw, fh, w, h, settings.resize_filter, true)
                        };
                    let derived = derive_pbr_maps_with_rules(
                        &fitted_diffuse,
                        w,
                        h,
                        params,
                        options,
                        &ChannelMask::all(),
                        rules,
                    );
                    for i in 0..count {
                        let mask_w = layer
                            .mask
                            .as_ref()
                            .and_then(|m| m.get(i).copied())
                            .map(|v| v as f32 / 255.0)
                            .unwrap_or(1.0);
                        let w_eff = base_op * mask_w;
                        if w_eff <= 0.0 {
                            continue;
                        }
                        blend_pbr_pixel(
                            out,
                            &derived,
                            i,
                            &layer.channels,
                            layer.blend_mode,
                            w_eff,
                        );
                    }
                }
            }
        }
    }

    /// Full stack composite using `CompositeCache` (reuses Base PBR maps and populates `lower_stack`).
    pub fn composite_with_cache_into(
        &self,
        params: &ChannelParams,
        options: &PbrGeneratorOptions,
        material_mask: &ChannelMask,
        cache: &mut CompositeCache,
        out: &mut PbrMaps,
    ) {
        self.composite_with_cache_with_rules_into(
            params,
            options,
            material_mask,
            &[],
            cache,
            out,
        );
    }

    /// Full stack composite with `ColorMaskRule` overrides using `CompositeCache`.
    pub fn composite_with_cache_with_rules_into(
        &self,
        params: &ChannelParams,
        options: &PbrGeneratorOptions,
        material_mask: &ChannelMask,
        rules: &[ColorMaskRule],
        cache: &mut CompositeCache,
        out: &mut PbrMaps,
    ) {
        let w = self.width;
        let h = self.height;
        if w == 0 || h == 0 {
            out.width = 0;
            out.height = 0;
            out.diffuse.clear();
            out.height_map.clear();
            out.normal.clear();
            out.roughness.clear();
            out.metallic.clear();
            out.ao.clear();
            out.emission.clear();
            return;
        }

        reset_pbr_maps_neutral_into(out, w, h);

        let split_idx = self.selected_index.min(self.layers.len());
        let params_hash = hash_channel_params(params);
        let options_hash = hash_pbr_options(options);
        let rules_hash = hash_color_rules(rules);
        let lower_sigs: Vec<u64> = self.layers[..split_idx]
            .iter()
            .map(layer_cache_key_sig)
            .collect();

        let lower_hit = cache.lower_stack.as_ref().is_some_and(|c| {
            c.width == w
                && c.height == h
                && c.selected_index == split_idx
                && c.params_hash == params_hash
                && c.options_hash == options_hash
                && c.rules_hash == rules_hash
                && c.lower_sigs == lower_sigs
        });

        if lower_hit {
            if let Some(ref c) = cache.lower_stack {
                copy_pbr_maps_into(out, &c.maps);
            }
        } else {
            self.apply_layer_range_full(
                0,
                split_idx,
                params,
                options,
                rules,
                rules_hash,
                cache,
                out,
            );
            let mut lower_maps = cache
                .lower_stack
                .take()
                .map(|c| c.maps)
                .unwrap_or_else(|| PbrMaps::neutral(0, 0));
            copy_pbr_maps_into(&mut lower_maps, out);
            cache.lower_stack = Some(CachedLowerStack {
                width: w,
                height: h,
                selected_index: split_idx,
                params_hash,
                options_hash,
                rules_hash,
                lower_sigs,
                maps: lower_maps,
            });
        }

        self.apply_layer_range_full(
            split_idx,
            self.layers.len(),
            params,
            options,
            rules,
            rules_hash,
            cache,
            out,
        );
        apply_channel_mask_neutral(out, material_mask);
    }

    /// Dirty-rect incremental composite into `out` using `CompositeCache`.
    ///
    /// Expands the output region by 1px and samples a 2px height halo (respecting `params.seamless`)
    /// so Sobel/Scharr normals are bit-exact with full `composite()`. Falls back to full composite
    /// when a visible `Filter` layer sits at or above `selected_index`, when `lower_stack` cache
    /// misses, or when `dirty_rect` + halo spans the canvas dimensions.
    pub fn composite_rect_into(
        &self,
        params: &ChannelParams,
        options: &PbrGeneratorOptions,
        material_mask: &ChannelMask,
        dirty_rect: [u32; 4],
        cache: &mut CompositeCache,
        out: &mut PbrMaps,
    ) -> [u32; 4] {
        self.composite_rect_with_rules_into(
            params,
            options,
            material_mask,
            &[],
            dirty_rect,
            cache,
            out,
        )
    }

    /// Dirty-rect incremental composite with `ColorMaskRule` overrides using `CompositeCache`.
    #[allow(clippy::too_many_arguments)]
    pub fn composite_rect_with_rules_into(
        &self,
        params: &ChannelParams,
        options: &PbrGeneratorOptions,
        material_mask: &ChannelMask,
        rules: &[ColorMaskRule],
        dirty_rect: [u32; 4],
        cache: &mut CompositeCache,
        out: &mut PbrMaps,
    ) -> [u32; 4] {
        let w = self.width;
        let h = self.height;
        if w == 0 || h == 0 {
            self.composite_with_cache_with_rules_into(
                params,
                options,
                material_mask,
                rules,
                cache,
                out,
            );
            return [0, 0, 0, 0];
        }
        let count = (w as usize).saturating_mul(h as usize);

        let split_idx = self.selected_index.min(self.layers.len());
        let has_upper_filter = self.layers[split_idx..]
            .iter()
            .any(|l| l.visible && l.kind == LayerKind::Filter);

        let out_valid = out.width == w
            && out.height == h
            && out.diffuse.len() == count * 4
            && out.height_map.len() == count
            && out.normal.len() == count
            && out.roughness.len() == count
            && out.metallic.len() == count
            && out.ao.len() == count
            && out.emission.len() == count;

        let params_hash = hash_channel_params(params);
        let options_hash = hash_pbr_options(options);
        let rules_hash = hash_color_rules(rules);
        let lower_sigs: Vec<u64> = self.layers[..split_idx]
            .iter()
            .map(layer_cache_key_sig)
            .collect();

        let lower_hit = cache.lower_stack.as_ref().is_some_and(|c| {
            c.width == w
                && c.height == h
                && c.selected_index == split_idx
                && c.params_hash == params_hash
                && c.options_hash == options_hash
                && c.rules_hash == rules_hash
                && c.lower_sigs == lower_sigs
        });

        let rx = dirty_rect[0].min(w - 1);
        let ry = dirty_rect[1].min(h - 1);
        let rw = dirty_rect[2].min(w - rx);
        let rh = dirty_rect[3].min(h - ry);
        if rw == 0 || rh == 0 {
            if !out_valid || !lower_hit {
                self.composite_with_cache_with_rules_into(
                    params,
                    options,
                    material_mask,
                    rules,
                    cache,
                    out,
                );
                return [0, 0, w, h];
            }
            return [0, 0, 0, 0];
        }

        if has_upper_filter || !out_valid || !lower_hit || rw + 4 >= w || rh + 4 >= h {
            self.composite_with_cache_with_rules_into(
                params,
                options,
                material_mask,
                rules,
                cache,
                out,
            );
            return [0, 0, w, h];
        }

        // Ensure Base caches for any visible Base layers in split_idx..len() are warm before borrowing `lower_stack`.
        for layer in &self.layers[split_idx..] {
            if layer.visible && layer.kind == LayerKind::Base {
                let _ = get_or_derive_base(
                    cache,
                    layer,
                    w,
                    h,
                    params,
                    options,
                    rules,
                    params_hash,
                    options_hash,
                    rules_hash,
                );
            }
        }

        let lower_maps = &cache
            .lower_stack
            .as_ref()
            .expect("lower_hit verified")
            .maps;

        let w_i = w as i64;
        let h_i = h as i64;
        let w_u = w as usize;
        let x_base = rx as i64 - 2;
        let y_base = ry as i64 - 2;
        let r2_w = (rw + 4) as usize;
        let r2_h = (rh + 4) as usize;

        // Reset R2 pixels in `out` from `lower_maps`, EXCEPT `out.normal` which is only reset/updated
        // on R1 (1px-expanded region) so the 2px halo ring R2\R1 keeps its existing normals.
        for ly in 0..r2_h {
            let gy = y_base + ly as i64;
            if !params.seamless && (gy < 0 || gy >= h_i) {
                continue;
            }
            let py = gy.rem_euclid(h_i) as usize;
            let in_r1_y = ly >= 1 && ly + 1 < r2_h;
            for lx in 0..r2_w {
                let gx = x_base + lx as i64;
                if !params.seamless && (gx < 0 || gx >= w_i) {
                    continue;
                }
                let px = gx.rem_euclid(w_i) as usize;
                let idx = py * w_u + px;
                let p4 = idx * 4;
                out.diffuse[p4..p4 + 4].copy_from_slice(&lower_maps.diffuse[p4..p4 + 4]);
                out.height_map[idx] = lower_maps.height_map[idx];
                if in_r1_y && lx >= 1 && lx + 1 < r2_w {
                    out.normal[idx] = lower_maps.normal[idx];
                }
                out.roughness[idx] = lower_maps.roughness[idx];
                out.metallic[idx] = lower_maps.metallic[idx];
                out.ao[idx] = lower_maps.ao[idx];
                out.emission[idx] = lower_maps.emission[idx];
            }
        }

        let mut prev_h_local = vec![0.0f32; r2_w * r2_h];
        let mut delta_h_local = vec![0.0f32; r2_w * r2_h];

        let (k_side, k_center, div) = match params.normal_kernel {
            NormalKernel::Sobel => (1.0f32, 2.0f32, 4.0f32),
            NormalKernel::Scharr => (3.0f32, 10.0f32, 16.0f32),
        };
        let flip_y = if params.normal_flip_y { -1.0f32 } else { 1.0f32 };
        let strength = params.normal_strength;

        for layer in &self.layers[split_idx..] {
            if !layer.visible {
                continue;
            }
            let base_op = clamp(layer.opacity, 0.0, 1.0);
            if base_op <= 0.0 {
                continue;
            }

            match layer.kind {
                LayerKind::Base => {
                    let derived = &cache
                        .base_layers
                        .get(&layer.id)
                        .expect("warmed above")
                        .maps;
                    let has_matching_rgba = layer.rgba.len() == count * 4;
                    for ly in 0..r2_h {
                        let gy = y_base + ly as i64;
                        if !params.seamless && (gy < 0 || gy >= h_i) {
                            continue;
                        }
                        let py = gy.rem_euclid(h_i) as usize;
                        let in_r1_y = ly >= 1 && ly + 1 < r2_h;
                        for lx in 0..r2_w {
                            let gx = x_base + lx as i64;
                            if !params.seamless && (gx < 0 || gx >= w_i) {
                                continue;
                            }
                            let px = gx.rem_euclid(w_i) as usize;
                            let idx = py * w_u + px;
                            let p = idx * 4;
                            let mask_w = layer
                                .mask
                                .as_ref()
                                .and_then(|m| m.get(idx).copied())
                                .map(|v| v as f32 / 255.0)
                                .unwrap_or(1.0);
                            let alpha_b = if has_matching_rgba {
                                layer.rgba[p + 3] as f32 / 255.0
                            } else {
                                derived.diffuse[p + 3] as f32 / 255.0
                            };
                            let w_eff = base_op * mask_w * alpha_b;
                            if w_eff <= 0.0 {
                                continue;
                            }
                            let mut ch = layer.channels;
                            if !(in_r1_y && lx >= 1 && lx + 1 < r2_w) {
                                ch.normal = false;
                            }
                            blend_pbr_pixel(
                                out,
                                derived,
                                idx,
                                &ch,
                                layer.blend_mode,
                                w_eff,
                            );
                        }
                    }
                }
                LayerKind::Fill | LayerKind::Paint => {
                    let need_normal_delta = layer.channels.height && layer.channels.normal;
                    if need_normal_delta {
                        for ly in 0..r2_h {
                            let gy = y_base + ly as i64;
                            let py = if params.seamless {
                                gy.rem_euclid(h_i) as usize
                            } else {
                                gy.clamp(0, h_i - 1) as usize
                            };
                            for lx in 0..r2_w {
                                let gx = x_base + lx as i64;
                                let px = if params.seamless {
                                    gx.rem_euclid(w_i) as usize
                                } else {
                                    gx.clamp(0, w_i - 1) as usize
                                };
                                prev_h_local[ly * r2_w + lx] = out.height_map[py * w_u + px];
                            }
                        }
                    }

                    let mat_h = clamp(layer.material.height, 0.0, 1.0);
                    let mat_r = clamp(layer.material.roughness, 0.04, 1.0);
                    let mat_m = clamp(layer.material.metallic, 0.0, 1.0);
                    let mat_a = clamp(layer.material.ao, 0.0, 1.0);
                    let mat_e = [
                        layer.material.emission[0].max(0.0),
                        layer.material.emission[1].max(0.0),
                        layer.material.emission[2].max(0.0),
                    ];

                    for ly in 0..r2_h {
                        let gy = y_base + ly as i64;
                        if !params.seamless && (gy < 0 || gy >= h_i) {
                            continue;
                        }
                        let py = gy.rem_euclid(h_i) as usize;
                        for lx in 0..r2_w {
                            let gx = x_base + lx as i64;
                            if !params.seamless && (gx < 0 || gx >= w_i) {
                                continue;
                            }
                            let px = gx.rem_euclid(w_i) as usize;
                            let idx = py * w_u + px;
                            apply_paint_fill_pixel(
                                out, layer, idx, base_op, mat_h, mat_r, mat_m, mat_a, mat_e,
                            );
                        }
                    }

                    if need_normal_delta {
                        for ly in 0..r2_h {
                            let gy = y_base + ly as i64;
                            let py = if params.seamless {
                                gy.rem_euclid(h_i) as usize
                            } else {
                                gy.clamp(0, h_i - 1) as usize
                            };
                            for lx in 0..r2_w {
                                let gx = x_base + lx as i64;
                                let px = if params.seamless {
                                    gx.rem_euclid(w_i) as usize
                                } else {
                                    gx.clamp(0, w_i - 1) as usize
                                };
                                delta_h_local[ly * r2_w + lx] =
                                    out.height_map[py * w_u + px] - prev_h_local[ly * r2_w + lx];
                            }
                        }

                        // 1px expanded region R1 inside 2px halo R2
                        for ly in 1..(r2_h - 1) {
                            let gy = y_base + ly as i64;
                            if !params.seamless && (gy < 0 || gy >= h_i) {
                                continue;
                            }
                            let py = gy.rem_euclid(h_i) as usize;
                            for lx in 1..(r2_w - 1) {
                                let gx = x_base + lx as i64;
                                if !params.seamless && (gx < 0 || gx >= w_i) {
                                    continue;
                                }
                                let px = gx.rem_euclid(w_i) as usize;
                                let tl = delta_h_local[(ly - 1) * r2_w + (lx - 1)];
                                let t = delta_h_local[(ly - 1) * r2_w + lx];
                                let tr = delta_h_local[(ly - 1) * r2_w + (lx + 1)];
                                let l = delta_h_local[ly * r2_w + (lx - 1)];
                                let r = delta_h_local[ly * r2_w + (lx + 1)];
                                let bl = delta_h_local[(ly + 1) * r2_w + (lx - 1)];
                                let b = delta_h_local[(ly + 1) * r2_w + lx];
                                let br = delta_h_local[(ly + 1) * r2_w + (lx + 1)];

                                let dx = ((tr * k_side + r * k_center + br * k_side)
                                    - (tl * k_side + l * k_center + bl * k_side))
                                    / div;
                                let dy = ((bl * k_side + b * k_center + br * k_side)
                                    - (tl * k_side + t * k_center + tr * k_side))
                                    / div;

                                if dx.abs() > 1e-6 || dy.abs() > 1e-6 {
                                    let idx = py * w_u + px;
                                    let cur = out.normal[idx];
                                    out.normal[idx] = normalize3([
                                        cur[0] - dx * strength,
                                        cur[1] - dy * strength * flip_y,
                                        cur[2],
                                    ]);
                                }
                            }
                        }
                    }
                }
                LayerKind::Filter => {}
            }
        }

        // Apply material_mask neutral overrides on updated R2 pixels
        if *material_mask != ChannelMask::all() {
            for ly in 0..r2_h {
                let gy = y_base + ly as i64;
                if !params.seamless && (gy < 0 || gy >= h_i) {
                    continue;
                }
                let py = gy.rem_euclid(h_i) as usize;
                for lx in 0..r2_w {
                    let gx = x_base + lx as i64;
                    if !params.seamless && (gx < 0 || gx >= w_i) {
                        continue;
                    }
                    let px = gx.rem_euclid(w_i) as usize;
                    let idx = py * w_u + px;
                    let p4 = idx * 4;
                    if !material_mask.diffuse {
                        out.diffuse[p4..p4 + 4].copy_from_slice(&[128, 128, 128, 255]);
                    }
                    if !material_mask.height {
                        out.height_map[idx] = 0.5;
                    }
                    if !material_mask.normal {
                        out.normal[idx] = [0.0, 0.0, 1.0];
                    }
                    if !material_mask.roughness {
                        out.roughness[idx] = 0.5;
                    }
                    if !material_mask.metallic {
                        out.metallic[idx] = 0.0;
                    }
                    if !material_mask.ao {
                        out.ao[idx] = 1.0;
                    }
                    if !material_mask.emission {
                        out.emission[idx] = [0.0, 0.0, 0.0];
                    }
                }
            }
        }

        // Return axis-aligned bounding dirty rect (covering wrapped edges if seamless crossed borders)
        let exp_x0 = rx as i64 - 1;
        let exp_y0 = ry as i64 - 1;
        let exp_x1 = (rx + rw) as i64 + 1;
        let exp_y1 = (ry + rh) as i64 + 1;
        let (out_x, out_w) = if params.seamless && (exp_x0 < 0 || exp_x1 > w_i) {
            (0u32, w)
        } else {
            let cx0 = exp_x0.clamp(0, w_i - 1) as u32;
            let cx1 = exp_x1.clamp(1, w_i) as u32;
            (cx0, cx1.saturating_sub(cx0))
        };
        let (out_y, out_h) = if params.seamless && (exp_y0 < 0 || exp_y1 > h_i) {
            (0u32, h)
        } else {
            let cy0 = exp_y0.clamp(0, h_i - 1) as u32;
            let cy1 = exp_y1.clamp(1, h_i) as u32;
            (cy0, cy1.saturating_sub(cy0))
        };
        [out_x, out_y, out_w, out_h]
    }

    pub fn composite_ex(
        &self,
        params: &ChannelParams,
        options: &PbrGeneratorOptions,
        material_mask: &ChannelMask,
    ) -> PbrMaps {
        let mut cache = CompositeCache::new();
        let mut out = PbrMaps::neutral(0, 0);
        self.composite_with_cache_into(params, options, material_mask, &mut cache, &mut out);
        out
    }

    pub fn composite(&self, params: &ChannelParams) -> PbrMaps {
        let w = self.width;
        let h = self.height;
        if w == 0 || h == 0 {
            return PbrMaps::neutral(0, 0);
        }
        let mut cache = CompositeCache::new();
        let mut out = PbrMaps::neutral(w, h);
        self.apply_layer_range_full(
            0,
            self.layers.len(),
            params,
            &PbrGeneratorOptions::default(),
            &[],
            hash_color_rules(&[]),
            &mut cache,
            &mut out,
        );
        out
    }
}

fn shift_pixel_buffer(src: &[u8], w: u32, h: u32, bpp: usize, dx: i32, dy: i32) -> Vec<u8> {
    let wu = w as usize;
    let hu = h as usize;
    let wi = w as i64;
    let hi = h as i64;
    let row_bytes = wu * bpp;
    let mut out = vec![0u8; hu * row_bytes];
    let sx0 = (-(dx as i64)).rem_euclid(wi) as usize;
    let split_px = wu - sx0;
    let split_bytes = split_px * bpp;
    let sx0_bytes = sx0 * bpp;

    for y in 0..hu {
        let sy = (y as i64 - dy as i64).rem_euclid(hi) as usize;
        let src_row = &src[sy * row_bytes..(sy + 1) * row_bytes];
        let dst_row = &mut out[y * row_bytes..(y + 1) * row_bytes];
        if split_bytes > 0 {
            dst_row[..split_bytes].copy_from_slice(&src_row[sx0_bytes..]);
        }
        if sx0_bytes > 0 {
            dst_row[split_bytes..].copy_from_slice(&src_row[..sx0_bytes]);
        }
    }
    out
}

fn compute_normals_from_height(
    height_map: &[f32],
    w: u32,
    h: u32,
    params: &ChannelParams,
) -> Vec<[f32; 3]> {
    let count = (w as usize).saturating_mul(h as usize);
    let mut normals = vec![[0.0, 0.0, 1.0]; count];
    let (k_side, k_center, div) = match params.normal_kernel {
        NormalKernel::Sobel => (1.0f32, 2.0f32, 4.0f32),
        NormalKernel::Scharr => (3.0f32, 10.0f32, 16.0f32),
    };
    let flip_y = if params.normal_flip_y { -1.0f32 } else { 1.0f32 };
    let strength = params.normal_strength;
    let sample = |sx: i32, sy: i32| -> f32 {
        let (wx, wy) = if params.seamless {
            (sx.rem_euclid(w as i32), sy.rem_euclid(h as i32))
        } else {
            (sx.clamp(0, w as i32 - 1), sy.clamp(0, h as i32 - 1))
        };
        height_map[(wy as usize) * (w as usize) + (wx as usize)]
    };

    for y in 0..h as i32 {
        for x in 0..w as i32 {
            let tl = sample(x - 1, y - 1);
            let t = sample(x, y - 1);
            let tr = sample(x + 1, y - 1);
            let l = sample(x - 1, y);
            let r = sample(x + 1, y);
            let bl = sample(x - 1, y + 1);
            let b = sample(x, y + 1);
            let br = sample(x + 1, y + 1);

            let dx = ((tr * k_side + r * k_center + br * k_side)
                - (tl * k_side + l * k_center + bl * k_side))
                / div;
            let dy = ((bl * k_side + b * k_center + br * k_side)
                - (tl * k_side + t * k_center + tr * k_side))
                / div;

            let idx = (y as usize) * (w as usize) + (x as usize);
            normals[idx] = normalize3([-dx * strength, -dy * strength * flip_y, 1.0]);
        }
    }
    normals
}

fn blend_pbr_pixel(
    out: &mut PbrMaps,
    src: &PbrMaps,
    i: usize,
    channels: &ChannelMask,
    mode: BlendMode,
    w_eff: f32,
) {
    let p = i * 4;
    if channels.diffuse {
        out.diffuse[p] = blend_u8(out.diffuse[p], src.diffuse[p], mode, w_eff);
        out.diffuse[p + 1] = blend_u8(out.diffuse[p + 1], src.diffuse[p + 1], mode, w_eff);
        out.diffuse[p + 2] = blend_u8(out.diffuse[p + 2], src.diffuse[p + 2], mode, w_eff);
        out.diffuse[p + 3] = 255;
    }
    if channels.height {
        out.height_map[i] = clamp(
            blend_scalar(out.height_map[i], src.height_map[i], mode, w_eff),
            0.0,
            1.0,
        );
    }
    if channels.normal {
        let dst_n = out.normal[i];
        let src_n = src.normal[i];
        out.normal[i] = normalize3([
            lerp(dst_n[0], src_n[0], w_eff),
            lerp(dst_n[1], src_n[1], w_eff),
            lerp(dst_n[2], src_n[2], w_eff),
        ]);
    }
    if channels.roughness {
        out.roughness[i] = clamp(
            blend_scalar(out.roughness[i], src.roughness[i], mode, w_eff),
            0.04,
            1.0,
        );
    }
    if channels.metallic {
        out.metallic[i] = clamp(
            blend_scalar(out.metallic[i], src.metallic[i], mode, w_eff),
            0.0,
            1.0,
        );
    }
    if channels.ao {
        out.ao[i] = clamp(blend_scalar(out.ao[i], src.ao[i], mode, w_eff), 0.0, 1.0);
    }
    if channels.emission {
        for c in 0..3 {
            out.emission[i][c] =
                blend_scalar(out.emission[i][c], src.emission[i][c], mode, w_eff).max(0.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brushes::bundled_alphas;
    use crate::types::{DitherMode, ImportedTexture, PalettePreset};

    #[test]
    fn non_paint_layer_guard_and_mask_painting() {
        let base_rgba = vec![80u8; 16 * 16 * 4];
        let mut stack = LayerStack::new_with_base(16, 16, "Base", base_rgba);
        let mat = PaintMaterial::default();
        let tablet = TabletSettings::default();

        // Base layer is selected (index 0): painting without edit_mask must return false and not mutate.
        let snapshot = stack.layers[0].rgba.clone();
        assert!(!stack.paint_dab(
            8.0,
            8.0,
            BrushTool::PixelHard,
            &mat,
            3.0,
            1.0,
            1.0,
            &tablet,
            None,
            true,
            false
        ));
        assert!(!stack.flood_fill(8, 8, [255, 0, 0, 255], 10, true));
        assert_eq!(stack.layers[0].rgba, snapshot);

        // Mask painting on layer without mask returns false.
        assert!(!stack.paint_dab(
            8.0,
            8.0,
            BrushTool::Mask,
            &mat,
            3.0,
            1.0,
            1.0,
            &tablet,
            None,
            true,
            false
        ));

        // Add mask -> Mask painting succeeds even on Base layer!
        assert!(stack.add_mask(0, 255));
        let black_mat = PaintMaterial {
            color: [0, 0, 0, 255],
            ..PaintMaterial::default()
        };
        assert!(stack.paint_dab(
            8.0,
            8.0,
            BrushTool::Mask,
            &black_mat,
            3.0,
            1.0,
            1.0,
            &tablet,
            None,
            true,
            true
        ));
        assert_eq!(stack.layers[0].mask.as_ref().unwrap()[8 * 16 + 8], 0);
        assert!(stack.remove_mask(0));
        assert!(!stack.remove_mask(0));
    }

    #[test]
    fn paint_seamless_wrap_and_alpha_and_flood_fill() {
        let base = vec![40u8; 16 * 16 * 4];
        let mut stack = LayerStack::new_with_base(16, 16, "Base", base);
        let p_idx = stack.add_paint_layer("Paint", ChannelMask::all());
        assert_eq!(p_idx, 1);

        let alphas = bundled_alphas();
        let splatter = alphas.iter().find(|a| a.id == "splatter").unwrap();
        let tablet = TabletSettings::default();
        let mat = PaintMaterial {
            color: [220, 120, 40, 255],
            height: 0.9,
            roughness: 0.25,
            metallic: 0.8,
            ao: 1.0,
            emission: [0.0, 0.0, 0.0],
        };

        // Paint at x=0 with size=5 and seamless=true -> wraps to x=15
        assert!(stack.paint_dab(
            0.0,
            8.0,
            BrushTool::AlphaStamp,
            &mat,
            5.0,
            1.0,
            1.0,
            &tablet,
            Some(splatter),
            true,
            false
        ));
        let right_edge = (8 * 16 + 15) * 4;
        assert!(stack.layers[p_idx].rgba[right_edge + 3] > 0);

        // Hard dab at x=0 wraps full color to x=15; pick_color reads it.
        assert!(stack.paint_dab(
            0.0,
            8.0,
            BrushTool::PixelHard,
            &mat,
            3.0,
            1.0,
            1.0,
            &tablet,
            None,
            true,
            false
        ));
        let picked = stack.pick_color(15, 8, true);
        assert_eq!(picked, [220, 120, 40, 255]);

        // Flood fill on Paint layer
        let p2 = stack.add_paint_layer("FillArea", ChannelMask::diffuse_only());
        assert!(stack.flood_fill(2, 2, [10, 200, 30, 255], 0, true));
        assert_eq!(&stack.layers[p2].rgba[0..4], &[10, 200, 30, 255]);
    }

    #[test]
    fn composite_multi_base_filter_and_resize() {
        let mut stack = LayerStack::new_with_base(8, 8, "Base1", vec![120u8; 8 * 8 * 4]);
        let mut scene = ImportedScene::default();
        scene.diffuse_texture = Some(ImportedTexture {
            name: "Imported".to_string(),
            width: 4,
            height: 4,
            rgba: [200u8, 200, 200, 255].repeat(4 * 4),
        });
        scene.orm_texture = Some(ImportedTexture {
            name: "ORM".to_string(),
            width: 4,
            height: 4,
            rgba: [128, 64, 255, 255].repeat(4 * 4),
        });
        stack.apply_imported_textures(&scene);

        // Filter layer with target_size set must still output stack dimensions (8x8) mid-stack.
        let filter = RetroFilterSettings {
            pixelizer_enabled: true,
            pixel_size: 4,
            target_size: Some((32, 32)),
            dither_enabled: true,
            palette: PalettePreset::GameBoy,
            dither_mode: DitherMode::Bayer4x4,
            dither_strength: 0.7,
            ..RetroFilterSettings::default()
        };
        stack.add_filter_layer("Retro", filter, ChannelMask::diffuse_only());

        let maps = stack.composite(&ChannelParams::default());
        assert_eq!(maps.width, 8);
        assert_eq!(maps.height, 8);
        assert_eq!(maps.diffuse.len(), 8 * 8 * 4);
        // Metallic from ORM (B=255 -> 1.0) preserved since filter only enabled diffuse.
        assert!((maps.metallic[0] - 1.0).abs() < 1e-4);

        stack.resize(16, 16, ResizeFilter::Nearest);
        assert_eq!(stack.width, 16);
        assert_eq!(stack.height, 16);
        assert_eq!(stack.layers[0].rgba.len(), 16 * 16 * 4);
    }

    #[test]
    fn non_finite_and_extreme_coords_are_safe_no_panic() {
        let mut stack = LayerStack::new_with_base(8, 8, "Base", vec![100u8; 8 * 8 * 4]);
        let p_idx = stack.add_paint_layer("Paint", ChannelMask::all());
        assert!(stack.add_mask(p_idx, 255));
        let mat = PaintMaterial::default();
        let tablet = TabletSettings::default();

        for &seamless in &[true, false] {
            for &edit_mask in &[false, true] {
                for &(x, y) in &[
                    (f32::INFINITY, 2.0),
                    (2.0, f32::NEG_INFINITY),
                    (f32::NAN, f32::NAN),
                    (f32::INFINITY, f32::NEG_INFINITY),
                ] {
                    assert!(!stack.paint_dab(
                        x,
                        y,
                        BrushTool::PixelHard,
                        &mat,
                        4.0,
                        1.0,
                        1.0,
                        &tablet,
                        None,
                        seamless,
                        edit_mask,
                    ));
                    assert!(!stack.paint_stroke(
                        &[[0.0, 0.0], [x, y]],
                        &[1.0, 1.0],
                        BrushTool::PixelHard,
                        &mat,
                        4.0,
                        1.0,
                        &tablet,
                        None,
                        seamless,
                        edit_mask,
                    ));
                    assert!(!stack.paint_line(
                        0.0,
                        0.0,
                        x,
                        y,
                        BrushTool::Line,
                        &mat,
                        4.0,
                        1.0,
                        1.0,
                        &tablet,
                        None,
                        seamless,
                        edit_mask,
                    ));
                }
            }
        }

        // Extreme integer coordinates must never overflow or hang.
        let _ = stack.pick_color(i32::MAX, i32::MIN, true);
        let _ = stack.pick_color(i32::MIN, i32::MAX, false);
        assert!(!stack.flood_fill(i32::MAX, i32::MIN, [255, 0, 0, 255], 0, false));
        assert!(stack.flood_fill(i32::MAX, i32::MIN, [255, 0, 0, 255], 0, true));
        assert!(!stack.paint_rect(
            i32::MIN,
            i32::MIN,
            i32::MIN + 2,
            i32::MIN + 2,
            true,
            BrushTool::Rect,
            &mat,
            1.0,
            1.0,
            1.0,
            &tablet,
            None,
            false,
            false,
        ));
        assert!(stack.paint_rect(
            i32::MIN,
            i32::MIN,
            i32::MAX,
            i32::MAX,
            false,
            BrushTool::Rect,
            &mat,
            1.0,
            1.0,
            1.0,
            &tablet,
            None,
            true,
            false,
        ));
    }

    #[test]
    fn layer_rename_duplicate_clear_and_merge_down() {
        let base_px = [100u8, 120, 140, 255].repeat(4 * 4);
        let mut stack = LayerStack::new_with_base(4, 4, "Base", base_px);

        // Rename rejects empty/whitespace and out-of-bounds, trims valid names
        assert!(!stack.rename_layer(0, "   "));
        assert!(!stack.rename_layer(99, "Valid"));
        assert!(stack.rename_layer(0, "  Crate Base  "));
        assert_eq!(stack.layers[0].name, "Crate Base");

        // Paint & clear_paint_layer
        let p_idx = stack.add_paint_layer("Decal", ChannelMask::all());
        assert!(!stack.clear_paint_layer(0)); // Base cannot be cleared
        assert!(!stack.clear_paint_layer(99));
        let tablet = TabletSettings::default();
        let red = PaintMaterial {
            color: [240, 40, 20, 255],
            ..PaintMaterial::default()
        };
        assert!(stack.paint_dab(
            1.0,
            1.0,
            BrushTool::PixelHard,
            &red,
            1.0,
            1.0,
            1.0,
            &tablet,
            None,
            false,
            false
        ));
        assert_eq!(stack.layers[p_idx].rgba[(4 + 1) * 4 + 3], 255);
        assert!(stack.clear_paint_layer(p_idx));
        assert!(stack.layers[p_idx].rgba.iter().all(|&b| b == 0));

        // Duplicate selects cloned copy at index + 1
        assert!(stack.duplicate_layer(99).is_none());
        let dup_idx = stack.duplicate_layer(p_idx).expect("duplicate paint");
        assert_eq!(dup_idx, p_idx + 1);
        assert_eq!(stack.selected_index, dup_idx);
        assert_eq!(stack.layers[dup_idx].name, "Decal Copy");
        assert_ne!(stack.layers[dup_idx].id, stack.layers[p_idx].id);

        // Paint on dup_idx with opacity, Normal blend mode, and mask, then merge_down into Paint
        assert!(stack.paint_dab(
            2.0,
            2.0,
            BrushTool::PixelHard,
            &red,
            3.0,
            0.6,
            1.0,
            &tablet,
            None,
            false,
            false
        ));
        stack.set_opacity(dup_idx, 0.75);
        stack.set_blend_mode(dup_idx, BlendMode::Normal);
        stack.add_mask(dup_idx, 200);
        // Also paint on lower paint layer so both transparent & overlapping pixels are tested
        stack.selected_index = p_idx;
        let blue = PaintMaterial {
            color: [20, 80, 220, 255],
            ..PaintMaterial::default()
        };
        assert!(stack.paint_dab(
            1.0,
            1.0,
            BrushTool::PixelHard,
            &blue,
            2.0,
            1.0,
            1.0,
            &tablet,
            None,
            false,
            false
        ));

        let params = ChannelParams::default();
        let before_merge = stack.composite(&params);
        assert!(!stack.merge_down(0)); // cannot merge index 0
        assert!(!stack.merge_down(99));
        assert!(stack.merge_down(dup_idx));
        assert_eq!(stack.selected_index, p_idx);
        let after_merge = stack.composite(&params);
        for (a, b) in before_merge.diffuse.iter().zip(after_merge.diffuse.iter()) {
            assert!((*a as i16 - *b as i16).abs() <= 2);
        }

        // Paint with Overlay blend mode merged down into Base matches composite
        stack.set_blend_mode(p_idx, BlendMode::Overlay);
        let before_overlay = stack.composite(&params);
        assert!(stack.merge_down(p_idx));
        assert_eq!(stack.selected_index, 0);
        let after_overlay = stack.composite(&params);
        for (a, b) in before_overlay.diffuse.iter().zip(after_overlay.diffuse.iter()) {
            assert!((*a as i16 - *b as i16).abs() <= 2);
        }

        // Fill layer merge down into Base
        let fill_idx = stack.add_fill_layer(
            "Tint",
            PaintMaterial {
                color: [50, 200, 100, 128],
                ..PaintMaterial::default()
            },
            ChannelMask::all(),
        );
        stack.set_blend_mode(fill_idx, BlendMode::Multiply);
        stack.set_opacity(fill_idx, 0.8);
        stack.add_mask(fill_idx, 180);
        let before_fill_merge = stack.composite(&params);
        assert!(stack.merge_down(fill_idx));
        assert_eq!(stack.layers.len(), 1);
        let after_fill_merge = stack.composite(&params);
        for (a, b) in before_fill_merge
            .diffuse
            .iter()
            .zip(after_fill_merge.diffuse.iter())
        {
            assert!((*a as i16 - *b as i16).abs() <= 2);
        }

        // Filter layer cannot be merged down
        let flt_idx = stack.add_filter_layer(
            "Flt",
            RetroFilterSettings::default(),
            ChannelMask::diffuse_only(),
        );
        assert!(!stack.merge_down(flt_idx));
    }

    #[test]
    fn paint_smudge_extreme_finite_coords_guard() {
        let mut stack = LayerStack::new_with_base(8, 8, "Base", vec![100u8; 8 * 8 * 4]);
        let p_idx = stack.add_paint_layer("Paint", ChannelMask::all());
        stack.layers[p_idx].rgba.fill(200);
        let tablet = TabletSettings::default();

        // Extreme finite coordinates where (x1 - x0)^2 overflows f32 to INFINITY must return None immediately.
        assert_eq!(
            stack.paint_smudge(-1e30, 0.0, 1e30, 0.0, 4.0, 0.8, 1.0, &tablet, false, false),
            None
        );
        assert_eq!(
            stack.paint_smudge(0.0, -1e30, 0.0, 1e30, 4.0, 0.8, 1.0, &tablet, true, false),
            None
        );
        // Large finite distance where dist is finite must be capped to <= 8192 steps and finish fast without hanging.
        let _ = stack.paint_smudge(0.0, 0.0, 1e12, 1e12, 4.0, 0.8, 1.0, &tablet, false, false);
    }

    #[test]
    fn paint_gradient_seamless_wraps_across_seam() {
        let mut stack = LayerStack::new_with_base(16, 16, "Base", vec![0u8; 16 * 16 * 4]);
        let p_idx = stack.add_paint_layer("Paint", ChannelMask::all());
        assert!(stack.add_mask(p_idx, 0));

        // Drag from x0=14 to x1=18 (crosses seam x=16->0); midpoint is x=16 (wrapped 0) -> t=0.5!
        let dirty = stack.paint_gradient(
            14.0,
            8.0,
            18.0,
            8.0,
            [0, 0, 0, 255],
            [200, 100, 40, 255],
            1.0,
            true,
            false,
            false,
        );
        assert_eq!(dirty, Some([0, 0, 16, 16]));
        let rgba = &stack.layers[p_idx].rgba;
        let px_14 = &rgba[(8 * 16 + 14) * 4..(8 * 16 + 14) * 4 + 4];
        let px_0 = &rgba[(8 * 16 + 0) * 4..(8 * 16 + 0) * 4 + 4];
        let px_2 = &rgba[(8 * 16 + 2) * 4..(8 * 16 + 2) * 4 + 4];
        assert_eq!(px_14, &[0, 0, 0, 255]);
        assert!((px_0[0] as i16 - 100).abs() <= 1, "expected t=0.5 at x=0, got {px_0:?}");
        assert_eq!(px_2, &[200, 100, 40, 255]);

        // Also check edit_mask=true wraps cleanly across seam
        let mask_dirty = stack.paint_gradient(
            14.0,
            8.0,
            18.0,
            8.0,
            [0, 0, 0, 255],
            [255, 255, 255, 255],
            1.0,
            true,
            true,
            false,
        );
        assert_eq!(mask_dirty, Some([0, 0, 16, 16]));
        let mask = stack.layers[p_idx].mask.as_ref().unwrap();
        assert_eq!(mask[8 * 16 + 14], 0);
        assert!((mask[8 * 16 + 0] as i16 - 128).abs() <= 2);
        assert_eq!(mask[8 * 16 + 2], 255);
    }

    #[test]
    fn brush_dynamics_soft_hardness_and_alpha_rotation() {
        let mut stack = LayerStack::new_with_base(32, 32, "Base", vec![0u8; 32 * 32 * 4]);
        let p_soft_hard = stack.add_paint_layer("SoftHard", ChannelMask::all());
        let p_soft_low = stack.add_paint_layer("SoftLow", ChannelMask::all());
        let tablet = TabletSettings::default();
        let mat = PaintMaterial {
            color: [255, 255, 255, 255],
            ..PaintMaterial::default()
        };

        // Soft hardness: hardness=1.0 produces higher edge alpha than hardness=0.05
        stack.selected_index = p_soft_hard;
        assert!(stack
            .paint_dab_with_dynamics(
                16.0, 16.0, BrushTool::Soft, &mat, 11.0, 1.0, 1.0, &tablet, None, false, false,
                false, 1.0, 0.0,
            )
            .is_some());
        stack.selected_index = p_soft_low;
        assert!(stack
            .paint_dab_with_dynamics(
                16.0, 16.0, BrushTool::Soft, &mat, 11.0, 1.0, 1.0, &tablet, None, false, false,
                false, 0.05, 0.0,
            )
            .is_some());
        let edge_idx = (16 * 32 + 19) * 4 + 3;
        assert!(
            stack.layers[p_soft_hard].rgba[edge_idx] > stack.layers[p_soft_low].rgba[edge_idx],
            "hardness=1.0 ({}) should have higher outer alpha than hardness=0.05 ({})",
            stack.layers[p_soft_hard].rgba[edge_idx],
            stack.layers[p_soft_low].rgba[edge_idx]
        );

        // AlphaStamp rotation: horizontal bar alpha rotated 90 degrees paints vertically
        let mut bar_mask = vec![0.0f32; 16 * 16];
        for x in 1..15 {
            bar_mask[7 * 16 + x] = 1.0;
            bar_mask[8 * 16 + x] = 1.0;
        }
        let bar_alpha = BrushAlpha {
            id: "horiz_bar".to_string(),
            name: "Horiz Bar".to_string(),
            width: 16,
            height: 16,
            mask: bar_mask,
            attribution: "test".to_string(),
        };

        let p_rot = stack.add_paint_layer("RotatedAlpha", ChannelMask::all());
        stack.selected_index = p_rot;
        assert!(stack
            .paint_dab_with_dynamics(
                16.0,
                16.0,
                BrushTool::AlphaStamp,
                &mat,
                13.0,
                1.0,
                1.0,
                &tablet,
                Some(&bar_alpha),
                false,
                false,
                false,
                1.0,
                std::f32::consts::FRAC_PI_2,
            )
            .is_some());
        let rgba = &stack.layers[p_rot].rgba;
        // Rotated +90 deg: vertical axis (x=16, y=16+4) is painted, horizontal axis (x=16+4, y=16) is empty
        assert!(rgba[(20 * 32 + 16) * 4 + 3] > 200);
        assert_eq!(rgba[(16 * 32 + 20) * 4 + 3], 0);
    }

    #[test]
    fn flood_fill_with_tile_capture_emits_pre_mutation_spans_including_seam_wrap() {
        let mut stack = LayerStack::new_with_base(16, 16, "Base", vec![0u8; 16 * 16 * 4]);
        let p_idx = stack.add_paint_layer("Paint", ChannelMask::all());
        // Build a wall across x=4..=11 so seamless fill wraps from x=2 across x=0..15..12 without touching x=4..=11
        for y in 0..16 {
            for x in 4..=11 {
                let p = (y * 16 + x) * 4;
                stack.layers[p_idx].rgba[p..p + 4].copy_from_slice(&[255, 0, 0, 255]);
            }
        }

        let mut spans = Vec::new();
        let mut saw_unmutated_before_write = true;
        let dirty = stack.flood_fill_with_layer_capture(
            2,
            8,
            [10, 220, 40, 255],
            0,
            true,
            |layer, x0, y0, x1, y1| {
                spans.push((x0, y0, x1, y1));
                for y in y0..=y1 {
                    for x in x0..=x1 {
                        let p = (y as usize * 16 + x as usize) * 4;
                        if &layer.rgba[p..p + 4] != &[0, 0, 0, 0] {
                            saw_unmutated_before_write = false;
                        }
                    }
                }
            },
        );
        assert!(dirty.is_some());
        assert!(saw_unmutated_before_write);
        // Must have emitted [0..=3] and [12..=15] per row, never touching the wall [4..=11]
        assert!(spans.iter().all(|&(x0, _, x1, _)| x1 <= 3 || x0 >= 12));
        assert!(spans.iter().any(|&(x0, y0, x1, _)| x0 == 0 && x1 == 3 && y0 == 8));
        assert!(spans.iter().any(|&(x0, y0, x1, _)| x0 == 12 && x1 == 15 && y0 == 8));

        // Also exercise flood_fill_with_tile_capture 4-arg helper
        let mut simple_spans = Vec::new();
        let dirty2 = stack.flood_fill_with_tile_capture(
            5,
            5,
            [50, 60, 70, 255],
            0,
            false,
            |x0, y0, x1, y1| simple_spans.push((x0, y0, x1, y1)),
        );
        assert_eq!(dirty2, Some([4, 0, 8, 16]));
        assert_eq!(simple_spans.len(), 16);
        assert!(simple_spans.iter().all(|&(x0, _, x1, _)| x0 == 4 && x1 == 11));
    }

    #[test]
    fn hash_pbr_options_tracks_all_blur_and_sharpen_fields() {
        let base = PbrGeneratorOptions::default();
        let h0 = hash_pbr_options(&base);

        let mut o = base.clone();
        o.diffuse_blur_radius = 2;
        assert_ne!(hash_pbr_options(&o), h0);

        o = base.clone();
        o.diffuse_sharpen = 0.5;
        assert_ne!(hash_pbr_options(&o), h0);

        o = base.clone();
        o.height_sharpen = 0.5;
        assert_ne!(hash_pbr_options(&o), h0);

        o = base.clone();
        o.normal_blur_radius = 2;
        assert_ne!(hash_pbr_options(&o), h0);

        o = base.clone();
        o.normal_sharpen = 0.5;
        assert_ne!(hash_pbr_options(&o), h0);

        o = base.clone();
        o.roughness_blur_radius = 2;
        assert_ne!(hash_pbr_options(&o), h0);

        o = base.clone();
        o.roughness_sharpen = 0.5;
        assert_ne!(hash_pbr_options(&o), h0);

        o = base.clone();
        o.metallic_blur_radius = 2;
        assert_ne!(hash_pbr_options(&o), h0);

        o = base.clone();
        o.metallic_sharpen = 0.5;
        assert_ne!(hash_pbr_options(&o), h0);

        o = base.clone();
        o.ao_blur_radius = 2;
        assert_ne!(hash_pbr_options(&o), h0);

        o = base.clone();
        o.ao_sharpen = 0.5;
        assert_ne!(hash_pbr_options(&o), h0);

        o = base.clone();
        o.emission_blur_radius = 2;
        assert_ne!(hash_pbr_options(&o), h0);

        o = base.clone();
        o.emission_sharpen = 0.5;
        assert_ne!(hash_pbr_options(&o), h0);
    }
}
