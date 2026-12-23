use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

use crate::export::{
    export_godot_tres_with_options, export_texture_set_with_options, resolve_godot_export_prefix,
    sanitize_asset_name, ImageExportFormat,
};
use crate::export_templates::sanitize_template_suffix;
use crate::filters::{apply_extended_filters, apply_retro_filters};
use crate::pbr::derive_pbr_maps_with_rules_into;
use crate::preferences::Preferences;
use crate::types::{
    ChannelMask, ChannelParams, ColorMaskRule, ColorMatchSpace, ExportOptions,
    ExtendedFilterOptions, PbrGeneratorOptions, PbrMaps, ResizeFilter, RetroFilterSettings,
    MAX_COLOR_MASK_RULES,
};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MaterialPreset {
    pub name: String,
    pub description: String,
    pub category: String,
    pub builtin: bool,
    pub channel_params: ChannelParams,
    pub pbr_options: PbrGeneratorOptions,
    pub retro_filters: RetroFilterSettings,
    pub extended_filters: ExtendedFilterOptions,
    pub color_mask_rules: Vec<ColorMaskRule>,
    pub channel_mask: ChannelMask,
}

impl Default for MaterialPreset {
    fn default() -> Self {
        Self {
            name: "Custom Preset".to_string(),
            description: String::new(),
            category: "Custom".to_string(),
            builtin: false,
            channel_params: ChannelParams::default(),
            pbr_options: PbrGeneratorOptions::default(),
            retro_filters: RetroFilterSettings::default(),
            extended_filters: ExtendedFilterOptions::default(),
            color_mask_rules: Vec::new(),
            channel_mask: ChannelMask::all(),
        }
    }
}

impl MaterialPreset {
    pub fn sanitize_finite(&mut self) {
        let trimmed_name = self.name.trim();
        if trimmed_name.is_empty() {
            self.name = "Custom Preset".to_string();
        } else if trimmed_name.len() != self.name.len() {
            self.name = trimmed_name.to_string();
        }
        let trimmed_cat = self.category.trim();
        if trimmed_cat.is_empty() {
            self.category = "Custom".to_string();
        } else if trimmed_cat.len() != self.category.len() {
            self.category = trimmed_cat.to_string();
        }

        self.channel_params.sanitize_finite();
        self.pbr_options.sanitize_finite();
        self.retro_filters.sanitize_finite();
        self.extended_filters.sanitize_finite();

        if self.color_mask_rules.len() > MAX_COLOR_MASK_RULES {
            self.color_mask_rules.truncate(MAX_COLOR_MASK_RULES);
        }
        for rule in &mut self.color_mask_rules {
            rule.sanitize_finite();
        }
    }
}

/// Returns the 12 built-in PBR material presets.
pub fn builtin_material_presets() -> Vec<MaterialPreset> {
    let rusted_metal = MaterialPreset {
        name: "Rusted Metal".to_string(),
        description: "Brushed metallic base with rough orange/brown rust override.".to_string(),
        category: "Metal".to_string(),
        builtin: true,
        channel_params: ChannelParams {
            metallic_threshold: 0.42,
            metallic_fuzz: 0.14,
            roughness_base: 0.38,
            normal_strength: 2.30,
            ..ChannelParams::default()
        },
        pbr_options: PbrGeneratorOptions {
            metallic_scale: 1.0,
            metallic_sat_weight: 0.45,
            ..PbrGeneratorOptions::default()
        },
        retro_filters: RetroFilterSettings::default(),
        extended_filters: ExtendedFilterOptions::default(),
        color_mask_rules: vec![ColorMaskRule {
            name: "Rust Override".to_string(),
            enabled: true,
            match_space: ColorMatchSpace::HsvRange,
            target_rgb: [168, 78, 36],
            tolerance: 26.0,
            feather: 0.30,
            min_saturation: 0.20,
            min_value: 0.10,
            metallic_override: Some(0.08),
            roughness_override: Some(0.88),
            height_override: None,
            emission_override: None,
            strength: 1.0,
        }],
        channel_mask: ChannelMask::all(),
    };

    let wood_planks = MaterialPreset {
        name: "Wood Planks".to_string(),
        description: "Organic matte wood grain with balanced height contrast.".to_string(),
        category: "Organic".to_string(),
        builtin: true,
        channel_params: ChannelParams {
            metallic_threshold: 1.0,
            roughness_base: 0.68,
            height_contrast: 1.25,
            normal_strength: 2.00,
            ao_intensity: 0.95,
            ..ChannelParams::default()
        },
        pbr_options: PbrGeneratorOptions {
            metallic_scale: 0.0,
            ..PbrGeneratorOptions::default()
        },
        retro_filters: RetroFilterSettings::default(),
        extended_filters: ExtendedFilterOptions::default(),
        color_mask_rules: Vec::new(),
        channel_mask: ChannelMask::all(),
    };

    let brick = MaterialPreset {
        name: "Brick".to_string(),
        description: "Crisp mortar cavity ambient occlusion and matte masonry roughness."
            .to_string(),
        category: "Masonry".to_string(),
        builtin: true,
        channel_params: ChannelParams {
            ao_intensity: 1.35,
            ao_bias: 0.30,
            normal_strength: 2.20,
            roughness_base: 0.82,
            height_contrast: 1.30,
            ..ChannelParams::default()
        },
        pbr_options: PbrGeneratorOptions {
            // Clamped to PbrGeneratorOptions::sanitize_finite max (8) for wide cavity AO.
            ao_radius: 8,
            ao_power: 1.2,
            metallic_scale: 0.0,
            ..PbrGeneratorOptions::default()
        },
        retro_filters: RetroFilterSettings::default(),
        extended_filters: ExtendedFilterOptions::default(),
        color_mask_rules: Vec::new(),
        channel_mask: ChannelMask::all(),
    };

    let concrete = MaterialPreset {
        name: "Concrete".to_string(),
        description: "High-frequency mineral grain with slope/cavity roughness variation."
            .to_string(),
        category: "Stone".to_string(),
        builtin: true,
        channel_params: ChannelParams {
            height_contrast: 1.15,
            roughness_base: 0.85,
            normal_strength: 1.85,
            ..ChannelParams::default()
        },
        pbr_options: PbrGeneratorOptions {
            roughness_slope_influence: 0.25,
            roughness_cavity_influence: 0.20,
            metallic_scale: 0.0,
            height_highpass_mix: 0.35,
            ..PbrGeneratorOptions::default()
        },
        retro_filters: RetroFilterSettings::default(),
        extended_filters: ExtendedFilterOptions::default(),
        color_mask_rules: Vec::new(),
        channel_mask: ChannelMask::all(),
    };

    let ps1_matte = MaterialPreset {
        name: "PS1 Matte".to_string(),
        description: "Crisp nearest-neighbor pixelized retro surface with strong normals."
            .to_string(),
        category: "Retro".to_string(),
        builtin: true,
        channel_params: ChannelParams {
            roughness_base: 0.86,
            normal_strength: 2.40,
            ..ChannelParams::default()
        },
        pbr_options: PbrGeneratorOptions {
            metallic_scale: 0.0,
            ..PbrGeneratorOptions::default()
        },
        retro_filters: RetroFilterSettings {
            pixelizer_enabled: true,
            pixel_size: 64,
            resize_filter: ResizeFilter::Nearest,
            ..RetroFilterSettings::default()
        },
        extended_filters: ExtendedFilterOptions::default(),
        color_mask_rules: Vec::new(),
        channel_mask: ChannelMask::all(),
    };

    let scifi_emissive = MaterialPreset {
        name: "Sci-Fi Emissive".to_string(),
        description: "Dark metallic hull panels with cyan/neon emissive accent rule."
            .to_string(),
        category: "Sci-Fi".to_string(),
        builtin: true,
        channel_params: ChannelParams {
            metallic_threshold: 0.35,
            metallic_fuzz: 0.15,
            roughness_base: 0.32,
            normal_strength: 2.10,
            ..ChannelParams::default()
        },
        pbr_options: PbrGeneratorOptions {
            metallic_scale: 1.0,
            ..PbrGeneratorOptions::default()
        },
        retro_filters: RetroFilterSettings::default(),
        extended_filters: ExtendedFilterOptions::default(),
        color_mask_rules: vec![ColorMaskRule {
            name: "Neon Emissive".to_string(),
            enabled: true,
            match_space: ColorMatchSpace::HsvRange,
            target_rgb: [0, 225, 255],
            tolerance: 28.0,
            feather: 0.25,
            min_saturation: 0.35,
            min_value: 0.20,
            metallic_override: Some(0.0),
            roughness_override: Some(0.18),
            height_override: None,
            emission_override: Some([0.35, 0.95, 1.0]),
            strength: 1.0,
        }],
        channel_mask: ChannelMask::all(),
    };

    let brushed_steel = MaterialPreset {
        name: "Brushed Steel".to_string(),
        description: "High-metallic machined steel with crisp micro-normal detail and tight specular response.".to_string(),
        category: "Metal".to_string(),
        builtin: true,
        channel_params: ChannelParams {
            height_contrast: 0.90,
            normal_strength: 1.50,
            roughness_base: 0.24,
            roughness_contrast: 1.15,
            metallic_threshold: 0.15,
            metallic_fuzz: 0.10,
            ao_intensity: 0.55,
            ..ChannelParams::default()
        },
        pbr_options: PbrGeneratorOptions {
            metallic_scale: 0.95,
            roughness_min: 0.12,
            roughness_max: 0.48,
            normal_detail_strength: 0.35,
            ..PbrGeneratorOptions::default()
        },
        retro_filters: RetroFilterSettings::default(),
        extended_filters: ExtendedFilterOptions::default(),
        color_mask_rules: Vec::new(),
        channel_mask: ChannelMask::all(),
    };

    let mossy_stone = MaterialPreset {
        name: "Mossy Stone".to_string(),
        description: "Rough masonry stone with deep crevice AO and matte moss overrides on green patches.".to_string(),
        category: "Masonry".to_string(),
        builtin: true,
        channel_params: ChannelParams {
            height_contrast: 1.40,
            normal_strength: 2.75,
            roughness_base: 0.78,
            roughness_contrast: 1.20,
            ao_intensity: 1.35,
            ..ChannelParams::default()
        },
        pbr_options: PbrGeneratorOptions {
            metallic_scale: 0.0,
            roughness_min: 0.50,
            roughness_max: 1.0,
            ao_radius: 4,
            curvature_strength: 1.15,
            curvature_roughness_influence: -0.15,
            ..PbrGeneratorOptions::default()
        },
        retro_filters: RetroFilterSettings::default(),
        extended_filters: ExtendedFilterOptions::default(),
        color_mask_rules: vec![ColorMaskRule {
            name: "Moss Override".to_string(),
            enabled: true,
            match_space: ColorMatchSpace::HsvRange,
            target_rgb: [65, 115, 52],
            tolerance: 26.0,
            feather: 0.30,
            min_saturation: 0.20,
            min_value: 0.10,
            metallic_override: Some(0.0),
            roughness_override: Some(0.96),
            height_override: Some(0.62),
            emission_override: None,
            strength: 0.9,
        }],
        channel_mask: ChannelMask::all(),
    };

    let polished_ceramic = MaterialPreset {
        name: "Polished Ceramic".to_string(),
        description: "Glazed tile or porcelain with smooth low-roughness faces and sharp grout normal grooves.".to_string(),
        category: "Surface".to_string(),
        builtin: true,
        channel_params: ChannelParams {
            height_contrast: 1.20,
            normal_strength: 1.90,
            roughness_base: 0.16,
            roughness_contrast: 1.35,
            roughness_invert: true,
            ao_intensity: 0.75,
            ..ChannelParams::default()
        },
        pbr_options: PbrGeneratorOptions {
            metallic_scale: 0.0,
            roughness_min: 0.06,
            roughness_max: 0.75,
            ..PbrGeneratorOptions::default()
        },
        retro_filters: RetroFilterSettings::default(),
        extended_filters: ExtendedFilterOptions::default(),
        color_mask_rules: Vec::new(),
        channel_mask: ChannelMask::all(),
    };

    let worn_leather = MaterialPreset {
        name: "Worn Leather".to_string(),
        description: "Organic grain with subtle sheen on raised edges and soft crease AO.".to_string(),
        category: "Organic".to_string(),
        builtin: true,
        channel_params: ChannelParams {
            height_contrast: 1.05,
            normal_strength: 1.85,
            roughness_base: 0.56,
            roughness_contrast: 1.15,
            ao_intensity: 0.90,
            ..ChannelParams::default()
        },
        pbr_options: PbrGeneratorOptions {
            metallic_scale: 0.0,
            roughness_min: 0.30,
            roughness_max: 0.88,
            curvature_strength: 1.0,
            curvature_roughness_influence: -0.22,
            ..PbrGeneratorOptions::default()
        },
        retro_filters: RetroFilterSettings::default(),
        extended_filters: ExtendedFilterOptions::default(),
        color_mask_rules: Vec::new(),
        channel_mask: ChannelMask::all(),
    };

    let copper_patina = MaterialPreset {
        name: "Copper Patina".to_string(),
        description: "Oxidized copper with bare metallic warmth and chalky verdigris green patina overrides.".to_string(),
        category: "Metal".to_string(),
        builtin: true,
        channel_params: ChannelParams {
            height_contrast: 1.15,
            normal_strength: 2.00,
            roughness_base: 0.34,
            roughness_contrast: 1.20,
            metallic_threshold: 0.25,
            metallic_fuzz: 0.14,
            ao_intensity: 0.95,
            ..ChannelParams::default()
        },
        pbr_options: PbrGeneratorOptions {
            metallic_scale: 0.90,
            roughness_min: 0.18,
            roughness_max: 0.92,
            ..PbrGeneratorOptions::default()
        },
        retro_filters: RetroFilterSettings::default(),
        extended_filters: ExtendedFilterOptions::default(),
        color_mask_rules: vec![ColorMaskRule {
            name: "Verdigris Patina".to_string(),
            enabled: true,
            match_space: ColorMatchSpace::HsvRange,
            target_rgb: [74, 152, 132],
            tolerance: 25.0,
            feather: 0.30,
            min_saturation: 0.20,
            min_value: 0.15,
            metallic_override: Some(0.05),
            roughness_override: Some(0.88),
            height_override: None,
            emission_override: None,
            strength: 1.0,
        }],
        channel_mask: ChannelMask::all(),
    };

    let asphalt_road = MaterialPreset {
        name: "Asphalt Road".to_string(),
        description: "High-frequency aggregate grit with strong micro-normal detail and matte tarmac roughness.".to_string(),
        category: "Masonry".to_string(),
        builtin: true,
        channel_params: ChannelParams {
            height_contrast: 1.35,
            height_detail: 0.85,
            normal_strength: 2.40,
            roughness_base: 0.82,
            roughness_contrast: 1.10,
            ao_intensity: 1.05,
            ..ChannelParams::default()
        },
        pbr_options: PbrGeneratorOptions {
            metallic_scale: 0.0,
            roughness_min: 0.58,
            roughness_max: 0.98,
            normal_detail_strength: 0.45,
            ..PbrGeneratorOptions::default()
        },
        retro_filters: RetroFilterSettings::default(),
        extended_filters: ExtendedFilterOptions::default(),
        color_mask_rules: Vec::new(),
        channel_mask: ChannelMask::all(),
    };

    vec![
        rusted_metal,
        wood_planks,
        brick,
        concrete,
        ps1_matte,
        scifi_emissive,
        brushed_steel,
        mossy_stone,
        polished_ceramic,
        worn_leather,
        copper_patina,
        asphalt_road,
    ]
}

/// Default directory for user-saved material preset JSON files (beside `preferences.json`).
pub fn presets_dir() -> PathBuf {
    let pref_path = Preferences::default_config_path();
    match pref_path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join("presets"),
        _ => PathBuf::from("presets"),
    }
}

fn sibling_temp_path(path: &Path) -> PathBuf {
    static NEXT_ID: AtomicU64 = AtomicU64::new(0);
    let seq = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let base_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("preset");
    let tmp_name = format!(".{base_name}.{pid}.{seq}.tmp");
    match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(tmp_name),
        _ => PathBuf::from(tmp_name),
    }
}

/// Save a `MaterialPreset` as pretty JSON atomically to `path`.
pub fn save_material_preset_to_path(preset: &MaterialPreset, path: &Path) -> Result<(), String> {
    if path.as_os_str().is_empty() {
        return Err("Preset path cannot be empty".to_string());
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| {
                format!(
                    "Failed to create preset directory '{}': {e}",
                    parent.display()
                )
            })?;
        }
    }

    let mut clean = preset.clone();
    clean.sanitize_finite();
    let json = serde_json::to_string_pretty(&clean)
        .map_err(|e| format!("Failed to serialize material preset: {e}"))?;

    let tmp_path = sibling_temp_path(path);
    {
        use std::io::Write;
        let mut file = fs::File::create(&tmp_path).map_err(|e| {
            format!(
                "Failed to create temp preset file '{}': {e}",
                tmp_path.display()
            )
        })?;
        if let Err(e) = file.write_all(json.as_bytes()).and_then(|()| file.flush()) {
            let _ = fs::remove_file(&tmp_path);
            return Err(format!(
                "Failed to write temp preset file '{}': {e}",
                tmp_path.display()
            ));
        }
    }
    if let Err(e) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!(
            "Failed to finalize preset '{}': {e}",
            path.display()
        ));
    }
    Ok(())
}

/// Load a `MaterialPreset` from a JSON file, applying `#[serde(default)]` and `sanitize_finite`.
pub fn load_material_preset_from_path(path: &Path) -> Result<MaterialPreset, String> {
    let text = fs::read_to_string(path)
        .map_err(|e| format!("Failed to read preset '{}': {e}", path.display()))?;
    let mut preset: MaterialPreset = serde_json::from_str(&text)
        .map_err(|e| format!("Failed to parse preset '{}': {e}", path.display()))?;
    preset.sanitize_finite();
    Ok(preset)
}

/// Load all valid `.json` presets from `dir` in deterministic lexicographical path order.
pub fn load_user_presets_from_dir(dir: &Path) -> Vec<MaterialPreset> {
    if !dir.is_dir() {
        return Vec::new();
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut paths: Vec<PathBuf> = entries
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|ext| ext.to_str())
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
        })
        .collect();
    paths.sort();

    let mut out = Vec::new();
    for path in paths {
        if let Ok(preset) = load_material_preset_from_path(&path) {
            out.push(preset);
        }
    }
    out
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct BatchConvertConfig {
    pub input_dir: PathBuf,
    pub output_dir: PathBuf,
    pub preset: MaterialPreset,
    pub apply_retro_filters: bool,
    pub export_format: ImageExportFormat,
    pub export_options: ExportOptions,
    pub export_godot_tres: bool,
    pub godot_res_prefix: Option<String>,
}

impl Default for BatchConvertConfig {
    fn default() -> Self {
        Self {
            input_dir: PathBuf::new(),
            output_dir: PathBuf::new(),
            preset: MaterialPreset::default(),
            apply_retro_filters: false,
            export_format: ImageExportFormat::Png,
            export_options: ExportOptions::default(),
            export_godot_tres: false,
            godot_res_prefix: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct BatchConvertReport {
    pub processed: usize,
    pub skipped: usize,
    pub failed: Vec<(PathBuf, String)>,
    pub exported_files: Vec<PathBuf>,
}

fn is_supported_batch_image(path: &Path) -> bool {
    if !path.is_file() {
        return false;
    }
    let Some(ext) = path.extension().and_then(|s| s.to_str()) else {
        return false;
    };
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "png" | "jpg" | "jpeg" | "bmp"
    )
}

fn sanitize_suffix_local(raw: &str, fallback: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for c in raw.chars() {
        if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
            out.push(c);
        }
    }
    if out.is_empty() {
        fallback.to_string()
    } else {
        out
    }
}

fn is_generated_channel_output(stem: &str, options: &ExportOptions) -> bool {
    let stem_lower = stem.to_ascii_lowercase();
    const STANDARD_SUFFIXES: [&str; 12] = [
        "_diffuse",
        "_normal",
        "_orm",
        "_maskmap",
        "_aorm",
        "_rma",
        "_roughness",
        "_metallic",
        "_ao",
        "_height",
        "_emission",
        "_packed",
    ];
    if STANDARD_SUFFIXES
        .iter()
        .any(|suf| stem_lower.ends_with(suf))
    {
        return true;
    }

    let suf = &options.suffixes;
    let custom_suffixes = [
        sanitize_suffix_local(&suf.diffuse, "_diffuse"),
        sanitize_suffix_local(&suf.orm, "_orm"),
        sanitize_suffix_local(&suf.normal, "_normal"),
        sanitize_suffix_local(&suf.height, "_height"),
        sanitize_suffix_local(&suf.roughness, "_roughness"),
        sanitize_suffix_local(&suf.metallic, "_metallic"),
        sanitize_suffix_local(&suf.ao, "_ao"),
        sanitize_suffix_local(&suf.emission, "_emission"),
    ];
    if custom_suffixes
        .iter()
        .any(|s| !s.is_empty() && stem_lower.ends_with(&s.to_ascii_lowercase()))
    {
        return true;
    }

    if let Some(ref tpl) = options.pack_template {
        let tpl_suf = sanitize_template_suffix(&tpl.suffix).to_ascii_lowercase();
        if !tpl_suf.is_empty() && stem_lower.ends_with(&tpl_suf) {
            return true;
        }
    }

    false
}

fn process_single_batch_file(
    path: &Path,
    config: &BatchConvertConfig,
    preset: &MaterialPreset,
    export_opts: &ExportOptions,
    tex_res_prefix: &str,
    maps: &mut PbrMaps,
) -> Result<Vec<PathBuf>, String> {
    let img = image::open(path)
        .map_err(|e| format!("Failed to decode image '{}': {e}", path.display()))?;
    let rgba_img = img.to_rgba8();
    let (mut w, mut h) = rgba_img.dimensions();
    if w == 0 || h == 0 {
        return Err(format!("Image '{}' has zero dimensions", path.display()));
    }
    let mut rgba = rgba_img.into_raw();

    if config.apply_retro_filters {
        let (filtered, fw, fh) = apply_retro_filters(&rgba, w, h, &preset.retro_filters);
        rgba = apply_extended_filters(
            &filtered,
            fw,
            fh,
            &preset.extended_filters,
            preset.channel_params.seamless,
        );
        w = fw;
        h = fh;
    }

    derive_pbr_maps_with_rules_into(
        &rgba,
        w,
        h,
        &preset.channel_params,
        &preset.pbr_options,
        &preset.channel_mask,
        &preset.color_mask_rules,
        maps,
    );

    let raw_stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("texture");
    let asset_stem = sanitize_asset_name(raw_stem);

    let mut written = Vec::new();
    let tex_report = export_texture_set_with_options(
        &config.output_dir,
        &asset_stem,
        maps,
        config.export_format,
        &preset.channel_mask,
        export_opts,
    )?;
    written.extend(tex_report.written_files);

    if config.export_godot_tres {
        let nearest_filter = preset.retro_filters.resize_filter == ResizeFilter::Nearest;
        let tres_path = config.output_dir.join(format!("{asset_stem}.tres"));
        let tres_report = export_godot_tres_with_options(
            &tres_path,
            &asset_stem,
            &preset.channel_params,
            config.export_format,
            nearest_filter,
            tex_res_prefix,
            &preset.channel_mask,
            export_opts,
        )?;
        written.extend(tres_report.written_files);
    }

    Ok(written)
}

/// Convert all `.png`/`.jpg`/`.jpeg`/`.bmp` source textures in `config.input_dir` using
/// `config.preset`, exporting PBR texture sets (and optional Godot `.tres`) into `config.output_dir`.
///
/// Generated channel outputs (such as `*_diffuse`, `*_normal`, `*_orm`, `*_maskmap`, etc.) are
/// skipped so re-running in-place is safe. Per-file errors are recorded in `report.failed`
/// without aborting remaining files.
pub fn batch_convert_folder(config: &BatchConvertConfig) -> Result<BatchConvertReport, String> {
    if config.input_dir.as_os_str().is_empty() || !config.input_dir.exists() {
        return Err(format!(
            "Input directory '{}' does not exist",
            config.input_dir.display()
        ));
    }
    if !config.input_dir.is_dir() {
        return Err(format!(
            "Input path '{}' is not a directory",
            config.input_dir.display()
        ));
    }
    if config.output_dir.as_os_str().is_empty() {
        return Err("Output directory cannot be empty".to_string());
    }
    if config.output_dir.exists() && !config.output_dir.is_dir() {
        return Err(format!(
            "Output path '{}' exists and is not a directory",
            config.output_dir.display()
        ));
    }
    fs::create_dir_all(&config.output_dir).map_err(|e| {
        format!(
            "Failed to create output directory '{}': {e}",
            config.output_dir.display()
        )
    })?;

    let mut image_paths: Vec<PathBuf> = fs::read_dir(&config.input_dir)
        .map_err(|e| {
            format!(
                "Failed to read input directory '{}': {e}",
                config.input_dir.display()
            )
        })?
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|p| is_supported_batch_image(p))
        .collect();
    image_paths.sort();

    let mut preset = config.preset.clone();
    preset.sanitize_finite();

    let mut export_opts = config.export_options.clone();
    export_opts.sanitize_finite();

    let (manual_prefix, auto_detect) = match config.godot_res_prefix.as_deref() {
        Some(p) if !p.trim().is_empty() => (p, false),
        _ => ("", export_opts.godot.auto_detect_paths),
    };
    let tex_res_prefix =
        resolve_godot_export_prefix(&config.output_dir, manual_prefix, auto_detect);

    let mut report = BatchConvertReport::default();
    let mut maps = PbrMaps::neutral(1, 1);

    for path in image_paths {
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or_default();
        if is_generated_channel_output(stem, &export_opts) {
            report.skipped += 1;
            continue;
        }

        match process_single_batch_file(
            &path,
            config,
            &preset,
            &export_opts,
            &tex_res_prefix,
            &mut maps,
        ) {
            Ok(files) => {
                report.processed += 1;
                report.exported_files.extend(files);
            }
            Err(err) => {
                report.failed.push((path, err));
            }
        }
    }

    Ok(report)
}
