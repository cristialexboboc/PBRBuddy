use std::ffi::OsStr;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::math::sanitize_f32;
use crate::types::{
    default_inspector_dock_mode, ControlBindings, ExportFormat, LightPreset, PanelDockMode,
    ProjectionMode, ResizeFilter, TabletSettings, ThemeId, UiScaleMode, WorkspaceLayoutMode,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum PreferencesSection {
    #[default]
    General,
    UiScalingTheme,
    Viewport3D,
    PaintingTabletUndo,
    ControlsShortcuts,
    ExportDefaults,
}

impl PreferencesSection {
    pub const ALL: [PreferencesSection; 6] = [
        PreferencesSection::General,
        PreferencesSection::UiScalingTheme,
        PreferencesSection::Viewport3D,
        PreferencesSection::PaintingTabletUndo,
        PreferencesSection::ControlsShortcuts,
        PreferencesSection::ExportDefaults,
    ];

    pub fn all() -> &'static [PreferencesSection] {
        &Self::ALL
    }

    pub fn label(self) -> &'static str {
        match self {
            PreferencesSection::General => "General / Workflow",
            PreferencesSection::UiScalingTheme => "UI Scaling & Theme",
            PreferencesSection::Viewport3D => "3D Viewport & Hardware Acceleration",
            PreferencesSection::PaintingTabletUndo => "Painting / Tablet / Undo",
            PreferencesSection::ControlsShortcuts => "Controls / Shortcuts",
            PreferencesSection::ExportDefaults => "Export Defaults",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            PreferencesSection::General => "General",
            PreferencesSection::UiScalingTheme => "UI & Theme",
            PreferencesSection::Viewport3D => "3D Viewport",
            PreferencesSection::PaintingTabletUndo => "Painting",
            PreferencesSection::ControlsShortcuts => "Controls",
            PreferencesSection::ExportDefaults => "Export",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GeneralPreferences {
    pub default_canvas_size: (u32, u32),
    pub default_seamless: bool,
    pub auto_recompute_pbr: bool,
    pub remember_layout: bool,
    pub default_split_ratio: f32,
    pub left_dock_width: f32,
    pub right_dock_width: f32,
    pub layout_mode: WorkspaceLayoutMode,
    #[serde(default)]
    pub tools_panel_dock: PanelDockMode,
    #[serde(default = "default_inspector_dock_mode")]
    pub inspector_panel_dock: PanelDockMode,
    pub recent_projects: Vec<PathBuf>,
    pub autosave_interval_secs: u32,
    pub proxy_preview_threshold: u32,
    /// Set once the first-launch guided tour has been shown.
    pub tour_seen: bool,
    /// Optional user-selected local `.onnx` model for Height derivation.
    pub custom_height_onnx_path: Option<PathBuf>,
    /// Optional user-selected local `.onnx` model for Normal derivation.
    pub custom_normal_onnx_path: Option<PathBuf>,
}

impl Default for GeneralPreferences {
    fn default() -> Self {
        Self {
            default_canvas_size: (128, 128),
            default_seamless: true,
            auto_recompute_pbr: true,
            remember_layout: true,
            default_split_ratio: 0.52,
            left_dock_width: 220.0,
            right_dock_width: 336.0,
            layout_mode: WorkspaceLayoutMode::SplitHorizontal,
            tools_panel_dock: PanelDockMode::DockLeft,
            inspector_panel_dock: PanelDockMode::DockRight,
            recent_projects: Vec::new(),
            autosave_interval_secs: 120,
            proxy_preview_threshold: 1024,
            tour_seen: false,
            custom_height_onnx_path: None,
            custom_normal_onnx_path: None,
        }
    }
}

impl GeneralPreferences {
    pub fn push_recent_project(&mut self, path: PathBuf) {
        if path.as_os_str().is_empty() {
            return;
        }
        self.recent_projects.retain(|p| p != &path);
        self.recent_projects.insert(0, path);
        self.recent_projects.truncate(10);
    }

    pub fn sanitize_finite(&mut self) {
        let d = Self::default();
        self.default_canvas_size = (
            self.default_canvas_size.0.clamp(1, 4096),
            self.default_canvas_size.1.clamp(1, 4096),
        );
        self.default_split_ratio =
            sanitize_f32(self.default_split_ratio, d.default_split_ratio, 0.20, 0.80);
        self.left_dock_width = sanitize_f32(self.left_dock_width, d.left_dock_width, 150.0, 480.0);
        self.right_dock_width =
            sanitize_f32(self.right_dock_width, d.right_dock_width, 220.0, 560.0);
        self.autosave_interval_secs = self.autosave_interval_secs.min(3600);
        self.proxy_preview_threshold = self.proxy_preview_threshold.clamp(256, 4096);

        let mut deduped = Vec::with_capacity(self.recent_projects.len().min(10));
        for p in self.recent_projects.drain(..) {
            if !p.as_os_str().is_empty() && !deduped.contains(&p) {
                deduped.push(p);
                if deduped.len() == 10 {
                    break;
                }
            }
        }
        self.recent_projects = deduped;
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct UiPreferences {
    pub theme: ThemeId,
    pub neutral_surround: bool,
    pub scale_mode: UiScaleMode,
    pub manual_scale: f32,
    pub text_scale: f32,
    pub show_viewport_hud: bool,
    pub compact_mode: bool,
}

impl Default for UiPreferences {
    fn default() -> Self {
        Self {
            theme: ThemeId::VguiClassic,
            neutral_surround: false,
            scale_mode: UiScaleMode::Auto,
            manual_scale: 1.0,
            text_scale: 1.15,
            show_viewport_hud: true,
            compact_mode: false,
        }
    }
}

impl UiPreferences {
    pub fn sanitize_finite(&mut self) {
        let d = Self::default();
        self.manual_scale = sanitize_f32(self.manual_scale, d.manual_scale, 0.75, 2.0);
        self.text_scale = sanitize_f32(self.text_scale, d.text_scale, 0.85, 1.60);
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ViewportPreferences {
    pub hardware_acceleration: bool,
    pub render_scale: f32,
    pub default_nearest_filter: bool,
    pub default_projection: ProjectionMode,
    pub default_fov_deg: f32,
    pub default_light_preset: LightPreset,
    pub default_wireframe: bool,
    pub default_fly_speed: f32,
}

impl Default for ViewportPreferences {
    fn default() -> Self {
        Self {
            hardware_acceleration: true,
            render_scale: 1.0,
            default_nearest_filter: true,
            default_projection: ProjectionMode::Perspective,
            default_fov_deg: 45.0,
            default_light_preset: LightPreset::Studio,
            default_wireframe: false,
            default_fly_speed: 4.5,
        }
    }
}

impl ViewportPreferences {
    pub fn sanitize_finite(&mut self) {
        let d = Self::default();
        self.render_scale = sanitize_f32(self.render_scale, d.render_scale, 0.5, 2.0);
        self.default_fov_deg = sanitize_f32(self.default_fov_deg, d.default_fov_deg, 20.0, 110.0);
        self.default_fly_speed = sanitize_f32(self.default_fly_speed, d.default_fly_speed, 0.5, 25.0);
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PaintingPreferences {
    pub tablet: TabletSettings,
    pub default_brush_size: f32,
    pub default_brush_opacity: f32,
    pub flood_tolerance: u8,
    pub undo_max_steps: usize,
    pub show_grid_2d: bool,
}

impl Default for PaintingPreferences {
    fn default() -> Self {
        Self {
            tablet: TabletSettings::default(),
            default_brush_size: 4.0,
            default_brush_opacity: 1.0,
            flood_tolerance: 32,
            undo_max_steps: 30,
            show_grid_2d: true,
        }
    }
}

impl PaintingPreferences {
    pub fn sanitize_finite(&mut self) {
        let d = Self::default();
        self.tablet.sanitize_finite();
        self.default_brush_size =
            sanitize_f32(self.default_brush_size, d.default_brush_size, 1.0, 64.0);
        self.default_brush_opacity =
            sanitize_f32(self.default_brush_opacity, d.default_brush_opacity, 0.05, 1.0);
        self.undo_max_steps = self.undo_max_steps.clamp(5, 200);
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ExportPreferences {
    pub default_format: ExportFormat,
    pub default_godot_prefix: String,
    pub default_asset_name: String,
    pub include_pbrb_in_pack: bool,
    pub default_resize_filter: ResizeFilter,
    pub last_export_dir: Option<PathBuf>,
}

impl Default for ExportPreferences {
    fn default() -> Self {
        Self {
            default_format: ExportFormat::Png,
            default_godot_prefix: "res://textures".to_string(),
            default_asset_name: "rust_crate_retro".to_string(),
            include_pbrb_in_pack: true,
            default_resize_filter: ResizeFilter::Nearest,
            last_export_dir: None,
        }
    }
}

impl ExportPreferences {
    pub fn sanitize_finite(&mut self) {
        let d = Self::default();
        let trimmed_prefix = self.default_godot_prefix.trim();
        if trimmed_prefix.is_empty() {
            self.default_godot_prefix = d.default_godot_prefix;
        } else if trimmed_prefix.len() != self.default_godot_prefix.len() {
            self.default_godot_prefix = trimmed_prefix.to_string();
        }
        let trimmed_asset = self.default_asset_name.trim();
        if trimmed_asset.is_empty() {
            self.default_asset_name = d.default_asset_name;
        } else if trimmed_asset.len() != self.default_asset_name.len() {
            self.default_asset_name = trimmed_asset.to_string();
        }
        if self
            .last_export_dir
            .as_ref()
            .is_some_and(|p| p.as_os_str().is_empty())
        {
            self.last_export_dir = None;
        }
    }
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Preferences {
    pub general: GeneralPreferences,
    pub ui: UiPreferences,
    pub viewport: ViewportPreferences,
    pub painting: PaintingPreferences,
    pub controls: ControlBindings,
    pub export: ExportPreferences,
}

impl Preferences {
    /// Records a project path at the front of `general.recent_projects`, deduplicated and capped at 10.
    pub fn push_recent_project(&mut self, path: PathBuf) {
        self.general.push_recent_project(path);
    }

    /// Resolves the config path given optional OS environment variables and executable directory.
    pub fn resolve_config_path(
        appdata: Option<&OsStr>,
        xdg_config: Option<&OsStr>,
        home: Option<&OsStr>,
        exe_dir: Option<&Path>,
    ) -> PathBuf {
        if let Some(appdata) = appdata.filter(|s| !s.is_empty()) {
            return PathBuf::from(appdata).join("PBRBuddy").join("preferences.json");
        }
        if let Some(xdg) = xdg_config.filter(|s| !s.is_empty()) {
            return PathBuf::from(xdg).join("PBRBuddy").join("preferences.json");
        }
        if let Some(home) = home.filter(|s| !s.is_empty()) {
            return PathBuf::from(home)
                .join(".config")
                .join("PBRBuddy")
                .join("preferences.json");
        }
        if let Some(dir) = exe_dir.filter(|p| !p.as_os_str().is_empty()) {
            return dir.join("preferences.json");
        }
        PathBuf::from("preferences.json")
    }

    /// Returns the default OS config path (`%APPDATA%\PBRBuddy\preferences.json` on Windows,
    /// `$XDG_CONFIG_HOME/PBRBuddy/preferences.json` or `$HOME/.config/PBRBuddy/preferences.json`
    /// on Unix, or executable directory fallback).
    pub fn default_config_path() -> PathBuf {
        let exe = std::env::current_exe().ok();
        let exe_dir = exe.as_deref().and_then(|p| p.parent());
        Self::resolve_config_path(
            std::env::var_os("APPDATA").as_deref(),
            std::env::var_os("XDG_CONFIG_HOME").as_deref(),
            std::env::var_os("HOME").as_deref(),
            exe_dir,
        )
    }

    /// Clamps all numeric settings into valid finite ranges, replaces `NaN`/`Inf` with defaults,
    /// restores non-empty fallback strings, and fills any missing control bindings.
    pub fn sanitize_finite(&mut self) {
        self.general.sanitize_finite();
        self.ui.sanitize_finite();
        self.viewport.sanitize_finite();
        self.painting.sanitize_finite();

        let default_controls = ControlBindings::default();
        for (action, binding) in default_controls.bindings {
            self.controls.bindings.entry(action).or_insert(binding);
        }

        self.export.sanitize_finite();
    }

    /// Resets all preferences across all six sections to factory defaults.
    pub fn reset_to_defaults(&mut self) {
        *self = Self::default();
    }

    /// Resets only the specified preferences section to factory defaults.
    pub fn reset_section(&mut self, section: PreferencesSection) {
        match section {
            PreferencesSection::General => self.general = GeneralPreferences::default(),
            PreferencesSection::UiScalingTheme => self.ui = UiPreferences::default(),
            PreferencesSection::Viewport3D => self.viewport = ViewportPreferences::default(),
            PreferencesSection::PaintingTabletUndo => {
                self.painting = PaintingPreferences::default()
            }
            PreferencesSection::ControlsShortcuts => self.controls = ControlBindings::default(),
            PreferencesSection::ExportDefaults => self.export = ExportPreferences::default(),
        }
    }

    /// Saves preferences as pretty JSON atomically to `path` via a sibling `.tmp` file + rename.
    pub fn save_to_file(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|e| {
                    format!(
                        "Failed to create preferences directory '{}': {e}",
                        parent.display()
                    )
                })?;
            }
        }

        let mut clean = self.clone();
        clean.sanitize_finite();
        let json = serde_json::to_string_pretty(&clean)
            .map_err(|e| format!("Failed to serialize preferences: {e}"))?;

        let tmp_path = sibling_temp_path(path);
        {
            use std::io::Write;
            let mut file = std::fs::File::create(&tmp_path).map_err(|e| {
                format!(
                    "Failed to create temp preferences file '{}': {e}",
                    tmp_path.display()
                )
            })?;
            if let Err(e) = file.write_all(json.as_bytes()).and_then(|()| file.flush()) {
                let _ = std::fs::remove_file(&tmp_path);
                return Err(format!(
                    "Failed to write temp preferences file '{}': {e}",
                    tmp_path.display()
                ));
            }
        }
        if let Err(e) = std::fs::rename(&tmp_path, path) {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(format!(
                "Failed to save preferences '{}': {e}",
                path.display()
            ));
        }
        Ok(())
    }

    /// Loads preferences from JSON at `path`, filling missing sections/fields via `#[serde(default)]`
    /// and sanitizing all numeric and string values.
    pub fn load_from_file(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("Failed to read preferences '{}': {e}", path.display()))?;
        let mut loaded: Self = serde_json::from_str(&text)
            .map_err(|e| format!("Failed to parse preferences '{}': {e}", path.display()))?;
        loaded.sanitize_finite();
        Ok(loaded)
    }

    /// Loads `pref_path` if present and valid; otherwise starts from defaults and imports
    /// `legacy_controls_path` via `ControlBindings::load_from_file` if present.
    pub fn load_or_default_migrating(pref_path: &Path, legacy_controls_path: &Path) -> Self {
        if pref_path.exists() {
            if let Ok(prefs) = Self::load_from_file(pref_path) {
                return prefs;
            }
        }

        let mut prefs = Self::default();
        if legacy_controls_path.exists() {
            if let Ok(controls) = ControlBindings::load_from_file(legacy_controls_path) {
                prefs.controls = controls;
            }
        }
        prefs.sanitize_finite();
        prefs
    }
}

fn sibling_temp_path(path: &Path) -> PathBuf {
    static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let pid = std::process::id();
    let base_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("preferences");
    let tmp_name = format!(".{base_name}.{pid}.{seq}.tmp");
    match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(tmp_name),
        _ => PathBuf::from(tmp_name),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{ControlAction, KeyBinding, KeyCode};

    #[test]
    fn defaults_and_section_enumeration_are_valid() {
        assert_eq!(PreferencesSection::all().len(), 6);
        for sec in PreferencesSection::all() {
            assert!(!sec.label().is_empty());
            assert!(!sec.short_label().is_empty());
        }

        let prefs = Preferences::default();
        assert_eq!(prefs.general.default_canvas_size, (128, 128));
        assert!(prefs.general.default_seamless);
        assert!(prefs.general.auto_recompute_pbr);
        assert!(prefs.general.remember_layout);
        assert!((prefs.general.default_split_ratio - 0.52).abs() < 1e-6);
        assert!((prefs.general.left_dock_width - 220.0).abs() < 1e-6);
        assert!((prefs.general.right_dock_width - 336.0).abs() < 1e-6);
        assert_eq!(prefs.general.layout_mode, WorkspaceLayoutMode::SplitHorizontal);

        assert_eq!(prefs.ui.theme, ThemeId::VguiClassic);
        assert!(!prefs.ui.neutral_surround);
        assert_eq!(prefs.ui.scale_mode, UiScaleMode::Auto);
        assert!((prefs.ui.manual_scale - 1.0).abs() < 1e-6);
        assert!(prefs.ui.show_viewport_hud);
        assert!(!prefs.ui.compact_mode);

        assert!(prefs.viewport.hardware_acceleration);
        assert!((prefs.viewport.render_scale - 1.0).abs() < 1e-6);
        assert!(prefs.viewport.default_nearest_filter);
        assert_eq!(prefs.viewport.default_projection, ProjectionMode::Perspective);
        assert!((prefs.viewport.default_fov_deg - 45.0).abs() < 1e-6);
        assert_eq!(prefs.viewport.default_light_preset, LightPreset::Studio);
        assert!(!prefs.viewport.default_wireframe);
        assert!((prefs.viewport.default_fly_speed - 4.5).abs() < 1e-6);

        assert!((prefs.painting.default_brush_size - 4.0).abs() < 1e-6);
        assert!((prefs.painting.default_brush_opacity - 1.0).abs() < 1e-6);
        assert_eq!(prefs.painting.flood_tolerance, 32);
        assert_eq!(prefs.painting.undo_max_steps, 30);
        assert!(prefs.painting.show_grid_2d);

        assert_eq!(prefs.export.default_format, ExportFormat::Png);
        assert_eq!(prefs.export.default_godot_prefix, "res://textures");
        assert_eq!(prefs.export.default_asset_name, "rust_crate_retro");
        assert!(prefs.export.include_pbrb_in_pack);
        assert_eq!(prefs.export.default_resize_filter, ResizeFilter::Nearest);
    }

    #[test]
    fn default_config_path_ends_with_preferences_json() {
        let p = Preferences::default_config_path();
        assert_eq!(
            p.file_name().and_then(|s| s.to_str()),
            Some("preferences.json")
        );
    }

    #[test]
    fn six_section_round_trip_save_and_load() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("cfg").join("preferences.json");

        let mut prefs = Preferences::default();
        prefs.general.default_canvas_size = (256, 512);
        prefs.general.default_seamless = false;
        prefs.general.auto_recompute_pbr = false;
        prefs.general.remember_layout = false;
        prefs.general.default_split_ratio = 0.65;
        prefs.general.left_dock_width = 260.0;
        prefs.general.right_dock_width = 390.0;
        prefs.general.layout_mode = WorkspaceLayoutMode::SplitVertical;

        prefs.ui.theme = ThemeId::CobaltSlate;
        prefs.ui.neutral_surround = true;
        prefs.ui.scale_mode = UiScaleMode::Manual;
        prefs.ui.manual_scale = 1.35;
        prefs.ui.show_viewport_hud = false;
        prefs.ui.compact_mode = true;

        prefs.viewport.hardware_acceleration = false;
        prefs.viewport.render_scale = 1.5;
        prefs.viewport.default_nearest_filter = false;
        prefs.viewport.default_projection = ProjectionMode::Orthographic;
        prefs.viewport.default_fov_deg = 60.0;
        prefs.viewport.default_light_preset = LightPreset::IndustrialCool;
        prefs.viewport.default_wireframe = true;
        prefs.viewport.default_fly_speed = 9.0;

        prefs.painting.tablet.pressure_to_size = false;
        prefs.painting.tablet.smoothing = 0.6;
        prefs.painting.default_brush_size = 12.0;
        prefs.painting.default_brush_opacity = 0.75;
        prefs.painting.flood_tolerance = 48;
        prefs.painting.undo_max_steps = 80;
        prefs.painting.show_grid_2d = false;

        prefs.controls.rebind(
            ControlAction::Undo,
            KeyBinding::with_mods(KeyCode::U, true, false, false),
        );

        prefs.export.default_format = ExportFormat::Bmp;
        prefs.export.default_godot_prefix = "res://art/retro".to_string();
        prefs.export.default_asset_name = "metal_crate".to_string();
        prefs.export.include_pbrb_in_pack = false;
        prefs.export.default_resize_filter = ResizeFilter::Bilinear;

        prefs.save_to_file(&path).expect("save preferences");
        let loaded = Preferences::load_from_file(&path).expect("load preferences");
        assert_eq!(loaded, prefs);
    }

    #[test]
    fn partial_legacy_json_migrates_cleanly_with_defaults() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("partial_preferences.json");

        let partial_json = r#"{
            "ui": {
                "theme": "HalflifeAmber",
                "manual_scale": 1.25
            },
            "export": {
                "default_format": "Jpg"
            }
        }"#;
        std::fs::write(&path, partial_json).expect("write partial json");

        let loaded = Preferences::load_from_file(&path).expect("load partial json");
        assert_eq!(loaded.ui.theme, ThemeId::HalflifeAmber);
        assert!((loaded.ui.manual_scale - 1.25).abs() < 1e-6);
        assert_eq!(loaded.ui.scale_mode, UiScaleMode::Auto);
        assert!(loaded.ui.show_viewport_hud);
        assert_eq!(loaded.export.default_format, ExportFormat::Jpg);
        assert_eq!(loaded.export.default_godot_prefix, "res://textures");
        assert_eq!(loaded.general, GeneralPreferences::default());
        assert_eq!(loaded.viewport, ViewportPreferences::default());
        assert_eq!(loaded.painting, PaintingPreferences::default());
        assert_eq!(loaded.controls, ControlBindings::default());
    }

    #[test]
    fn load_or_default_migrating_imports_legacy_controls_when_prefs_missing() {
        let dir = tempfile::tempdir().expect("tempdir");
        let pref_path = dir.path().join("preferences.json");
        let controls_path = dir.path().join("controls.json");

        let mut legacy = ControlBindings::default();
        let custom_key = KeyBinding::new(KeyCode::F9);
        legacy.rebind(ControlAction::ResetCamera, custom_key);
        legacy.save_to_file(&controls_path).expect("save legacy controls");

        let migrated = Preferences::load_or_default_migrating(&pref_path, &controls_path);
        assert_eq!(migrated.controls.binding_for(ControlAction::ResetCamera), custom_key);
        assert_eq!(migrated.general, GeneralPreferences::default());

        // Once preferences.json exists, it takes precedence over legacy controls.json.
        let mut saved_prefs = Preferences::default();
        saved_prefs
            .controls
            .rebind(ControlAction::ResetCamera, KeyBinding::new(KeyCode::F10));
        saved_prefs.save_to_file(&pref_path).expect("save prefs");

        let loaded_prefs = Preferences::load_or_default_migrating(&pref_path, &controls_path);
        assert_eq!(
            loaded_prefs.controls.binding_for(ControlAction::ResetCamera),
            KeyBinding::new(KeyCode::F10)
        );
    }

    #[test]
    fn sanitize_finite_clamps_ranges_and_replaces_nan_inf() {
        let mut prefs = Preferences::default();
        prefs.general.default_canvas_size = (0, 99999);
        prefs.general.default_split_ratio = f32::NAN;
        prefs.general.left_dock_width = f32::INFINITY;
        prefs.general.right_dock_width = -50.0;

        prefs.ui.manual_scale = f32::NEG_INFINITY;

        prefs.viewport.render_scale = f32::NAN;
        prefs.viewport.default_fov_deg = 500.0;
        prefs.viewport.default_fly_speed = 0.0;

        prefs.painting.tablet.smoothing = f32::NAN;
        prefs.painting.tablet.curve_gamma = f32::INFINITY;
        prefs.painting.default_brush_size = 999.0;
        prefs.painting.default_brush_opacity = f32::NAN;
        prefs.painting.undo_max_steps = 1;

        prefs.export.default_godot_prefix = "   ".to_string();
        prefs.export.default_asset_name = "".to_string();

        prefs.controls.bindings.remove(&ControlAction::Undo);

        prefs.sanitize_finite();

        let d = Preferences::default();
        assert_eq!(prefs.general.default_canvas_size, (1, 4096));
        assert!((prefs.general.default_split_ratio - d.general.default_split_ratio).abs() < 1e-6);
        assert!((prefs.general.left_dock_width - d.general.left_dock_width).abs() < 1e-6);
        assert!((prefs.general.right_dock_width - 220.0).abs() < 1e-6);

        assert!((prefs.ui.manual_scale - d.ui.manual_scale).abs() < 1e-6);

        assert!((prefs.viewport.render_scale - d.viewport.render_scale).abs() < 1e-6);
        assert!((prefs.viewport.default_fov_deg - 110.0).abs() < 1e-6);
        assert!((prefs.viewport.default_fly_speed - 0.5).abs() < 1e-6);

        assert!((prefs.painting.tablet.smoothing - d.painting.tablet.smoothing).abs() < 1e-6);
        assert!((prefs.painting.tablet.curve_gamma - d.painting.tablet.curve_gamma).abs() < 1e-6);
        assert!((prefs.painting.default_brush_size - 64.0).abs() < 1e-6);
        assert!((prefs.painting.default_brush_opacity - d.painting.default_brush_opacity).abs() < 1e-6);
        assert_eq!(prefs.painting.undo_max_steps, 5);

        assert_eq!(prefs.export.default_godot_prefix, "res://textures");
        assert_eq!(prefs.export.default_asset_name, "rust_crate_retro");
        assert!(prefs.controls.bindings.contains_key(&ControlAction::Undo));
    }

    #[test]
    fn reset_section_and_reset_to_defaults_work_selectively() {
        let mut prefs = Preferences::default();
        prefs.general.default_canvas_size = (512, 512);
        prefs.ui.theme = ThemeId::NeutralDark;
        prefs.viewport.default_fov_deg = 70.0;
        prefs.painting.undo_max_steps = 120;
        prefs.controls.rebind(ControlAction::Redo, KeyBinding::new(KeyCode::F8));
        prefs.export.default_format = ExportFormat::Jpg;

        prefs.reset_section(PreferencesSection::UiScalingTheme);
        assert_eq!(prefs.ui, UiPreferences::default());
        assert_eq!(prefs.general.default_canvas_size, (512, 512));
        assert!((prefs.viewport.default_fov_deg - 70.0).abs() < 1e-6);

        prefs.reset_section(PreferencesSection::Viewport3D);
        assert_eq!(prefs.viewport, ViewportPreferences::default());
        assert_eq!(prefs.painting.undo_max_steps, 120);

        prefs.reset_to_defaults();
        assert_eq!(prefs, Preferences::default());
    }

    #[test]
    fn atomic_save_leaves_no_stray_tmp_files_and_cleans_up_on_error() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("preferences.json");

        let mut prefs = Preferences::default();
        prefs.save_to_file(&path).expect("initial save");
        prefs.ui.compact_mode = true;
        prefs.save_to_file(&path).expect("overwrite save");

        let entries: Vec<_> = std::fs::read_dir(dir.path())
            .expect("read_dir")
            .filter_map(|e| e.ok())
            .collect();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].file_name(), "preferences.json");

        // Saving onto an existing directory must fail cleanly and clean up its temp file.
        let bad_target = dir.path().join("target_dir");
        std::fs::create_dir_all(&bad_target).expect("mkdir");
        let err = prefs.save_to_file(&bad_target);
        assert!(err.is_err());

        let entries_after: Vec<_> = std::fs::read_dir(dir.path())
            .expect("read_dir")
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        assert!(!entries_after.iter().any(|name| name.ends_with(".tmp")));
    }

    #[test]
    fn resolve_config_path_follows_appdata_xdg_and_linux_home_order() {
        let exe = Path::new("/usr/bin");
        assert_eq!(
            Preferences::resolve_config_path(
                Some(OsStr::new("C:\\Users\\A\\AppData\\Roaming")),
                Some(OsStr::new("/xdg")),
                Some(OsStr::new("/home/a")),
                Some(exe),
            ),
            PathBuf::from("C:\\Users\\A\\AppData\\Roaming")
                .join("PBRBuddy")
                .join("preferences.json")
        );
        assert_eq!(
            Preferences::resolve_config_path(
                None,
                Some(OsStr::new("/custom-xdg")),
                Some(OsStr::new("/home/a")),
                Some(exe),
            ),
            PathBuf::from("/custom-xdg")
                .join("PBRBuddy")
                .join("preferences.json")
        );
        assert_eq!(
            Preferences::resolve_config_path(None, None, Some(OsStr::new("/home/a")), Some(exe)),
            PathBuf::from("/home/a")
                .join(".config")
                .join("PBRBuddy")
                .join("preferences.json")
        );
        assert_eq!(
            Preferences::resolve_config_path(None, None, None, Some(exe)),
            PathBuf::from("/usr/bin").join("preferences.json")
        );
    }
}
