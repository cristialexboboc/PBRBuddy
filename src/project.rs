use std::collections::BTreeSet;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;
use flate2::Compression;
use serde::{Deserialize, Serialize};

use crate::math::sanitize_f32;
use crate::palette::PaletteLibrary;
use crate::types::{
    ChannelMask, ChannelParams, ColorMaskRule, ControlBindings, ExportOptions, ExportTargetKind,
    ExtendedFilterOptions, LayerStack, PbrGeneratorOptions, RetroFilterSettings, TabletSettings,
    ThemeId, Viewport3DState, MAX_COLOR_MASK_RULES,
};

pub const PBRB_MAGIC: &[u8; 8] = b"PBRB0001";
pub const PBRB_FORMAT_VERSION: u32 = 1;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PbrProject {
    pub format_version: u32,
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub layers: LayerStack,
    pub channel_params: ChannelParams,
    pub retro_filters: RetroFilterSettings,
    pub viewport: Viewport3DState,
    pub tablet: TabletSettings,
    pub controls: ControlBindings,
    pub theme: ThemeId,
    pub neutral_surround: bool,
    #[serde(default)]
    pub palette_library: PaletteLibrary,
    #[serde(default)]
    pub pbr_options: PbrGeneratorOptions,
    #[serde(default)]
    pub material_channels: ChannelMask,
    #[serde(default)]
    pub extended_filters: ExtendedFilterOptions,
    #[serde(default)]
    pub export_options: ExportOptions,
    #[serde(default)]
    pub locked_alpha_layer_ids: BTreeSet<u64>,
    #[serde(default)]
    pub color_mask_rules: Vec<ColorMaskRule>,
    #[serde(default)]
    pub last_export_dir: Option<PathBuf>,
    #[serde(default)]
    pub last_export_target: Option<ExportTargetKind>,
    #[serde(default)]
    pub watched_base_image: Option<PathBuf>,
    #[serde(default)]
    pub watch_base_image_enabled: bool,
}

impl Default for PbrProject {
    fn default() -> Self {
        Self {
            format_version: PBRB_FORMAT_VERSION,
            name: "untitled".to_string(),
            width: 128,
            height: 128,
            layers: LayerStack::default(),
            channel_params: ChannelParams::default(),
            retro_filters: RetroFilterSettings::default(),
            viewport: Viewport3DState::default(),
            tablet: TabletSettings::default(),
            controls: ControlBindings::default(),
            theme: ThemeId::default(),
            neutral_surround: false,
            palette_library: PaletteLibrary::default(),
            pbr_options: PbrGeneratorOptions::default(),
            material_channels: ChannelMask::all(),
            extended_filters: ExtendedFilterOptions::default(),
            export_options: ExportOptions::default(),
            locked_alpha_layer_ids: BTreeSet::new(),
            color_mask_rules: Vec::new(),
            last_export_dir: None,
            last_export_target: None,
            watched_base_image: None,
            watch_base_image_enabled: false,
        }
    }
}

impl PbrProject {
    /// Creates a new project with default settings around the given `LayerStack`.
    pub fn new(name: impl Into<String>, width: u32, height: u32, layers: LayerStack) -> Self {
        Self {
            format_version: PBRB_FORMAT_VERSION,
            name: name.into(),
            width: width.max(1),
            height: height.max(1),
            layers,
            ..Self::default()
        }
    }

    /// Replaces any non-finite (`NaN`/`Inf`) floats with safe defaults across all parameters,
    /// viewport state, tablet settings, and layers.
    pub fn sanitize_finite(&mut self) {
        self.width = self.width.max(1);
        self.height = self.height.max(1);
        self.channel_params.sanitize_finite();
        self.retro_filters.sanitize_finite();
        self.viewport.sanitize_finite();
        self.tablet.sanitize_finite();
        self.controls.fill_missing_defaults();
        self.layers.width = self.layers.width.max(1);
        self.layers.height = self.layers.height.max(1);
        if self.layers.layers.is_empty() {
            self.layers.selected_index = 0;
        } else {
            self.layers.selected_index = self
                .layers
                .selected_index
                .min(self.layers.layers.len() - 1);
        }
        for layer in &mut self.layers.layers {
            layer.opacity = sanitize_f32(layer.opacity, 1.0, 0.0, 1.0);
            layer.material.sanitize_finite();
            if let Some(ref mut flt) = layer.filter {
                flt.sanitize_finite();
            }
            if let Some(ref mut ext) = layer.extended_filters {
                ext.sanitize_finite();
            }
        }
        self.palette_library.sanitize();
        self.pbr_options.sanitize_finite();
        self.extended_filters.sanitize_finite();
        self.export_options.sanitize_finite();
        let valid_ids: BTreeSet<u64> = self.layers.layers.iter().map(|l| l.id).collect();
        self.locked_alpha_layer_ids
            .retain(|id| valid_ids.contains(id));
        if self.color_mask_rules.len() > MAX_COLOR_MASK_RULES {
            self.color_mask_rules.truncate(MAX_COLOR_MASK_RULES);
        }
        for rule in &mut self.color_mask_rules {
            rule.sanitize_finite();
        }
    }
}

/// Saves `project` to `path` in `.pbrb` format (`b"PBRB0001"` magic + zlib-compressed JSON).
pub fn save_project(path: &Path, project: &PbrProject) -> Result<(), String> {
    let mut clean = project.clone();
    clean.format_version = PBRB_FORMAT_VERSION;
    clean.sanitize_finite();

    let json_bytes = serde_json::to_vec(&clean)
        .map_err(|e| format!("Failed to serialize project JSON: {e}"))?;

    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::new(3));
    encoder
        .write_all(&json_bytes)
        .map_err(|e| format!("Failed to compress project data: {e}"))?;
    let compressed = encoder
        .finish()
        .map_err(|e| format!("Failed to finish zlib stream: {e}"))?;

    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| {
                format!(
                    "Failed to create project directory '{}': {e}",
                    parent.display()
                )
            })?;
        }
    }

    let mut out = Vec::with_capacity(PBRB_MAGIC.len() + compressed.len());
    out.extend_from_slice(PBRB_MAGIC);
    out.extend_from_slice(&compressed);

    let file_stem = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("project.pbrb");
    let tmp_path = path.with_file_name(format!("{file_stem}.tmp"));
    if let Err(e) = std::fs::write(&tmp_path, &out) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(format!("Failed to write temp project '{}': {e}", tmp_path.display()));
    }
    if let Err(e) = std::fs::rename(&tmp_path, path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(format!("Failed to finalize project '{}': {e}", path.display()));
    }
    Ok(())
}

/// Loads a `.pbrb` project from `path`, validating magic header and sanitizing floats.
pub fn load_project(path: &Path) -> Result<PbrProject, String> {
    let bytes = std::fs::read(path)
        .map_err(|e| format!("Failed to read project '{}': {e}", path.display()))?;
    if bytes.len() < PBRB_MAGIC.len() || &bytes[..PBRB_MAGIC.len()] != PBRB_MAGIC {
        return Err(format!(
            "Invalid .pbrb header in '{}' (expected PBRB0001)",
            path.display()
        ));
    }

    let mut decoder = ZlibDecoder::new(&bytes[PBRB_MAGIC.len()..]);
    let mut json_bytes = Vec::new();
    decoder
        .read_to_end(&mut json_bytes)
        .map_err(|e| format!("Failed to decompress .pbrb '{}': {e}", path.display()))?;

    let mut project: PbrProject = serde_json::from_slice(&json_bytes)
        .map_err(|e| format!("Failed to parse project JSON '{}': {e}", path.display()))?;
    project.sanitize_finite();
    Ok(project)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{
        BaseChannelOverrides, BlendMode, ChannelMask, KeyBinding, KeyCode, Layer, LayerKind,
        PaintMaterial, ProjectionMode,
    };

    #[test]
    fn pbrb_save_and_load_round_trip_with_nan_sanitization() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("crate_project.pbrb");

        let layer = Layer {
            id: 1,
            name: "Base".to_string(),
            kind: LayerKind::Base,
            visible: true,
            opacity: f32::NAN,
            blend_mode: BlendMode::Normal,
            channels: ChannelMask::all(),
            rgba: vec![128, 64, 32, 255, 200, 100, 50, 255],
            material: PaintMaterial::default(),
            filter: None,
            mask: Some(vec![255, 128]),
            base_overrides: Some(BaseChannelOverrides {
                height: Some(vec![10, 10, 10, 255, 20, 20, 20, 255]),
                normal: None,
                orm: None,
                emission: None,
            }),
            locked: false,
            extended_filters: None,
        };

        let mut project = PbrProject::new(
            "rust_crate",
            2,
            1,
            LayerStack {
                width: 2,
                height: 1,
                layers: vec![layer],
                selected_index: 0,
                next_id: 2,
            },
        );
        project.channel_params.normal_strength = f32::INFINITY;
        project.viewport.camera.projection = ProjectionMode::Orthographic;
        project.viewport.camera.fov_deg = 70.0;
        project.controls.rebind(
            crate::types::ControlAction::ResetCamera,
            KeyBinding::new(KeyCode::F2),
        );
        project.theme = ThemeId::HalflifeAmber;
        project.neutral_surround = true;

        save_project(&path, &project).expect("save .pbrb");
        let raw = std::fs::read(&path).expect("read raw");
        assert_eq!(&raw[..8], PBRB_MAGIC);

        let loaded = load_project(&path).expect("load .pbrb");
        assert_eq!(loaded.name, "rust_crate");
        assert!(loaded.layers.layers[0].opacity.is_finite());
        assert!(loaded.channel_params.normal_strength.is_finite());
        assert_eq!(loaded.layers.layers[0].rgba, project.layers.layers[0].rgba);
        assert_eq!(loaded.layers.layers[0].mask, project.layers.layers[0].mask);
        assert_eq!(
            loaded.layers.layers[0].base_overrides,
            project.layers.layers[0].base_overrides
        );
        assert_eq!(
            loaded.viewport.camera.projection,
            ProjectionMode::Orthographic
        );
        assert_eq!(loaded.viewport.camera.fov_deg, 70.0);
        assert_eq!(loaded.controls, project.controls);
        assert_eq!(loaded.theme, ThemeId::HalflifeAmber);
        assert!(loaded.neutral_surround);
    }

    #[test]
    fn load_rejects_bad_magic() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("bad.pbrb");
        std::fs::write(&path, b"NOT_PBRB_DATA").unwrap();
        assert!(load_project(&path).is_err());
    }

    #[test]
    fn sanitize_finite_clamps_selected_index_and_save_is_atomic() {
        let mut empty_proj = PbrProject::default();
        empty_proj.layers.layers.clear();
        empty_proj.layers.selected_index = 42;
        empty_proj.sanitize_finite();
        assert_eq!(empty_proj.layers.selected_index, 0);

        let stack = LayerStack::new_with_base(2, 2, "Base", vec![255; 2 * 2 * 4]);
        let mut proj = PbrProject::new("clamped", 2, 2, stack);
        proj.layers.selected_index = 999;
        proj.sanitize_finite();
        assert_eq!(proj.layers.selected_index, 0);

        // Save atomically, overwrite existing file, and ensure no leftover .tmp file
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("atomic.pbrb");
        proj.layers.selected_index = 123;
        save_project(&path, &proj).expect("first save");
        proj.name = "clamped_v2".to_string();
        save_project(&path, &proj).expect("overwrite save");
        assert!(!dir.path().join("atomic.pbrb.tmp").exists());

        let loaded = load_project(&path).expect("reload");
        assert_eq!(loaded.name, "clamped_v2");
        assert_eq!(loaded.layers.selected_index, 0);
        assert!(loaded.layers.selected_layer().is_some());
    }

    #[test]
    fn pbr_project_new_fields_truncate_sanitize_and_preserve_legacy_json() {
        let mut proj = PbrProject::default();
        assert!(proj.color_mask_rules.is_empty());
        assert!(proj.last_export_dir.is_none());
        assert!(proj.last_export_target.is_none());
        assert!(proj.watched_base_image.is_none());
        assert!(!proj.watch_base_image_enabled);

        // Legacy JSON missing new fields deserializes cleanly
        let mut val = serde_json::to_value(&proj).expect("to_value");
        let obj = val.as_object_mut().expect("object");
        obj.remove("color_mask_rules");
        obj.remove("last_export_dir");
        obj.remove("last_export_target");
        obj.remove("watched_base_image");
        obj.remove("watch_base_image_enabled");
        let legacy_loaded: PbrProject = serde_json::from_value(val).expect("legacy deserialize");
        assert!(legacy_loaded.color_mask_rules.is_empty());
        assert!(!legacy_loaded.watch_base_image_enabled);

        // Truncates > MAX_COLOR_MASK_RULES and sanitizes rule floats
        for i in 0..6 {
            let mut r = ColorMaskRule::default();
            r.name = format!("Rule {i}");
            r.emission_override = Some([42.0, 1.0, 0.0]);
            proj.color_mask_rules.push(r);
        }
        proj.last_export_dir = Some(PathBuf::from("exports"));
        proj.last_export_target = Some(ExportTargetKind::GodotTres);
        proj.watched_base_image = Some(PathBuf::from("base.png"));
        proj.watch_base_image_enabled = true;
        proj.viewport.env_preset = crate::types::EnvironmentPreset::DarkDungeon;
        proj.viewport.parallax_enabled = true;
        proj.export_options.pack_template = Some(crate::types::ChannelPackTemplate::default());

        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("upgraded.pbrb");
        save_project(&path, &proj).expect("save upgraded");
        let loaded = load_project(&path).expect("load upgraded");
        assert_eq!(loaded.color_mask_rules.len(), MAX_COLOR_MASK_RULES);
        assert_eq!(
            loaded.color_mask_rules[0].emission_override,
            Some([10.0, 1.0, 0.0])
        );
        assert_eq!(loaded.last_export_dir, Some(PathBuf::from("exports")));
        assert_eq!(
            loaded.last_export_target,
            Some(ExportTargetKind::GodotTres)
        );
        assert_eq!(loaded.watched_base_image, Some(PathBuf::from("base.png")));
        assert!(loaded.watch_base_image_enabled);
        assert_eq!(
            loaded.viewport.env_preset,
            crate::types::EnvironmentPreset::DarkDungeon
        );
        assert!(loaded.viewport.parallax_enabled);
        assert!(loaded.export_options.pack_template.is_some());
    }
}
