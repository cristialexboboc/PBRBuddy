use std::collections::HashSet;
use std::fs;
use std::path::Path;

use image::{ImageBuffer, Rgb, Rgba};
use pbrbuddy::export::{
    export_godot_tres_with_options, export_texture_set_with_options, ImageExportFormat,
};
use pbrbuddy::export_templates::{builtin_channel_pack_templates, pack_channels_with_template};
use pbrbuddy::pbr::{derive_pbr_maps, generate_sample_crate_texture};
use pbrbuddy::presets::{
    batch_convert_folder, builtin_material_presets, load_material_preset_from_path,
    load_user_presets_from_dir, presets_dir, save_material_preset_to_path, BatchConvertConfig,
    MaterialPreset,
};
use pbrbuddy::types::{
    ChannelMask, ChannelPackSource, ChannelPackTemplate, ChannelParams, ChannelSlotSpec,
    ColorMaskRule, ExportOptions, ResizeFilter, MAX_COLOR_MASK_RULES,
};

fn write_solid_or_pattern_image(path: &Path, w: u32, h: u32, seed: u8) {
    let is_jpeg = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("jpg") || e.eq_ignore_ascii_case("jpeg"));
    if is_jpeg {
        let mut img = ImageBuffer::<Rgb<u8>, Vec<u8>>::new(w, h);
        for (x, y, px) in img.enumerate_pixels_mut() {
            let r = seed.wrapping_add((x * 3) as u8);
            let g = seed.wrapping_add((y * 5) as u8);
            let b = seed.wrapping_add(((x ^ y) * 7) as u8);
            *px = Rgb([r, g, b]);
        }
        img.save(path).expect("save test input jpeg");
    } else {
        let mut img = ImageBuffer::<Rgba<u8>, Vec<u8>>::new(w, h);
        for (x, y, px) in img.enumerate_pixels_mut() {
            let r = seed.wrapping_add((x * 3) as u8);
            let g = seed.wrapping_add((y * 5) as u8);
            let b = seed.wrapping_add(((x ^ y) * 7) as u8);
            *px = Rgba([r, g, b, 255]);
        }
        img.save(path).expect("save test input image");
    }
}

#[test]
fn builtin_material_presets_are_distinct_valid_and_sanitized() {
    let presets = builtin_material_presets();
    assert_eq!(presets.len(), 6);

    let expected_names = [
        "Rusted Metal",
        "Wood Planks",
        "Brick",
        "Concrete",
        "PS1 Matte",
        "Sci-Fi Emissive",
    ];
    let mut seen_names = HashSet::new();
    for preset in &presets {
        assert!(preset.builtin);
        assert!(!preset.name.trim().is_empty());
        assert!(!preset.description.trim().is_empty());
        assert!(!preset.category.trim().is_empty());
        assert!(
            seen_names.insert(preset.name.clone()),
            "Duplicate preset name: {}",
            preset.name
        );

        let mut sanitized = preset.clone();
        sanitized.sanitize_finite();
        assert_eq!(
            sanitized, *preset,
            "Built-in preset '{}' must already be sanitized",
            preset.name
        );
        assert!(preset.color_mask_rules.len() <= MAX_COLOR_MASK_RULES);
    }
    for name in expected_names {
        assert!(seen_names.contains(name), "Missing built-in preset: {name}");
    }

    let by_name = |name: &str| -> MaterialPreset {
        presets
            .iter()
            .find(|p| p.name == name)
            .cloned()
            .unwrap_or_else(|| panic!("Missing preset {name}"))
    };

    let rusted = by_name("Rusted Metal");
    assert!((rusted.channel_params.metallic_threshold - 0.42).abs() < 1e-6);
    assert!((rusted.pbr_options.metallic_scale - 1.0).abs() < 1e-6);
    assert!((rusted.pbr_options.metallic_sat_weight - 0.45).abs() < 1e-6);
    assert_eq!(rusted.color_mask_rules.len(), 1);
    assert_eq!(rusted.color_mask_rules[0].roughness_override, Some(0.88));
    assert_eq!(rusted.color_mask_rules[0].metallic_override, Some(0.08));

    let wood = by_name("Wood Planks");
    assert!((wood.channel_params.metallic_threshold - 1.0).abs() < 1e-6);
    assert!((wood.pbr_options.metallic_scale - 0.0).abs() < 1e-6);
    assert!((wood.channel_params.roughness_base - 0.68).abs() < 1e-6);
    assert!((wood.channel_params.height_contrast - 1.25).abs() < 1e-6);

    let brick = by_name("Brick");
    assert!((brick.channel_params.ao_intensity - 1.35).abs() < 1e-6);
    assert!((brick.channel_params.ao_bias - 0.30).abs() < 1e-6);
    assert!(brick.pbr_options.ao_radius >= 8);
    assert!((brick.pbr_options.ao_power - 1.2).abs() < 1e-6);
    assert!((brick.channel_params.normal_strength - 2.2).abs() < 1e-6);
    assert!((brick.channel_params.roughness_base - 0.82).abs() < 1e-6);
    assert!((brick.pbr_options.metallic_scale - 0.0).abs() < 1e-6);

    let concrete = by_name("Concrete");
    assert!((concrete.channel_params.height_contrast - 1.15).abs() < 1e-6);
    assert!((concrete.channel_params.roughness_base - 0.85).abs() < 1e-6);
    assert!((concrete.pbr_options.roughness_slope_influence - 0.25).abs() < 1e-6);
    assert!((concrete.pbr_options.roughness_cavity_influence - 0.20).abs() < 1e-6);
    assert!((concrete.pbr_options.metallic_scale - 0.0).abs() < 1e-6);

    let ps1 = by_name("PS1 Matte");
    assert!(ps1.retro_filters.pixelizer_enabled);
    assert_eq!(ps1.retro_filters.pixel_size, 64);
    assert_eq!(ps1.retro_filters.resize_filter, ResizeFilter::Nearest);
    assert!((ps1.channel_params.roughness_base - 0.86).abs() < 1e-6);
    assert!((ps1.pbr_options.metallic_scale - 0.0).abs() < 1e-6);
    assert!((ps1.channel_params.normal_strength - 2.4).abs() < 1e-6);

    let scifi = by_name("Sci-Fi Emissive");
    assert!((scifi.channel_params.metallic_threshold - 0.35).abs() < 1e-6);
    assert!((scifi.channel_params.metallic_fuzz - 0.15).abs() < 1e-6);
    assert!((scifi.pbr_options.metallic_scale - 1.0).abs() < 1e-6);
    assert!((scifi.channel_params.roughness_base - 0.32).abs() < 1e-6);
    assert_eq!(scifi.color_mask_rules.len(), 1);
    assert_eq!(
        scifi.color_mask_rules[0].emission_override,
        Some([0.35, 0.95, 1.0])
    );
}

#[test]
fn preset_json_roundtrip_dir_loading_and_partial_legacy_defaults() {
    let pdir = presets_dir();
    assert_eq!(
        pdir.file_name().and_then(|s| s.to_str()),
        Some("presets")
    );

    let tmp = tempfile::tempdir().expect("tempdir");
    let preset_a_path = tmp.path().join("nested").join("alpha_metal.json");
    let preset_b_path = tmp.path().join("nested").join("beta_retro.json");
    let corrupt_path = tmp.path().join("nested").join("broken.json");
    let ignored_txt = tmp.path().join("nested").join("readme.txt");

    let mut custom = builtin_material_presets()
        .into_iter()
        .find(|p| p.name == "Rusted Metal")
        .unwrap();
    custom.name = "Custom Weathered Steel".to_string();
    custom.builtin = false;
    custom.extended_filters.noise_enabled = true;
    custom.extended_filters.noise_amount = 0.18;
    custom.channel_mask.emission = false;

    save_material_preset_to_path(&custom, &preset_a_path).expect("save preset A");
    let loaded_a = load_material_preset_from_path(&preset_a_path).expect("load preset A");
    assert_eq!(loaded_a, custom);

    let mut custom_b = MaterialPreset::default();
    custom_b.name = "Zero Noise".to_string();
    custom_b.color_mask_rules = vec![ColorMaskRule::default(); MAX_COLOR_MASK_RULES + 3];
    custom_b.channel_params.normal_strength = f32::NAN;
    save_material_preset_to_path(&custom_b, &preset_b_path).expect("save preset B");

    fs::write(&corrupt_path, "{ not valid json").expect("write corrupt");
    fs::write(&ignored_txt, "ignored").expect("write ignored");

    let dir_presets = load_user_presets_from_dir(&tmp.path().join("nested"));
    assert_eq!(dir_presets.len(), 2);
    assert_eq!(dir_presets[0].name, "Custom Weathered Steel");
    assert_eq!(dir_presets[1].name, "Zero Noise");
    assert_eq!(dir_presets[1].color_mask_rules.len(), MAX_COLOR_MASK_RULES);
    assert!(dir_presets[1].channel_params.normal_strength.is_finite());

    // Partial legacy JSON deserializes cleanly via #[serde(default)]
    let partial_path = tmp.path().join("legacy_partial.json");
    fs::write(
        &partial_path,
        r#"{
            "name": "Legacy Stone",
            "channel_params": {
                "height_contrast": 1.4,
                "height_detail": 0.7,
                "height_invert": false,
                "normal_strength": 2.5,
                "normal_kernel": "Scharr",
                "normal_flip_y": false,
                "roughness_base": 0.88,
                "roughness_contrast": 1.0,
                "roughness_invert": true,
                "metallic_threshold": 0.58,
                "metallic_fuzz": 0.12,
                "ao_intensity": 1.1,
                "ao_bias": 0.25,
                "emission_threshold": 0.82,
                "emission_strength": 1.0,
                "seamless": true
            }
        }"#,
    )
    .expect("write partial json");

    let legacy = load_material_preset_from_path(&partial_path).expect("load partial preset");
    assert_eq!(legacy.name, "Legacy Stone");
    assert!(!legacy.builtin);
    assert!((legacy.channel_params.roughness_base - 0.88).abs() < 1e-6);
    assert_eq!(legacy.channel_mask, ChannelMask::all());
    assert!(legacy.color_mask_rules.is_empty());
}

#[test]
fn export_texture_set_with_options_respects_pack_template_and_godot_keeps_orm() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let tex = generate_sample_crate_texture(16, 16);
    let maps = derive_pbr_maps(&tex, 16, 16, &ChannelParams::default());
    let mask = ChannelMask::all();

    // 1. Unity URP Mask Map template writes _maskmap.png and omits _orm.png
    let unity_tpl = builtin_channel_pack_templates()
        .into_iter()
        .find(|t| t.name == "Unity URP Mask Map")
        .expect("Unity URP Mask Map template");
    let mut unity_opts = ExportOptions::default();
    unity_opts.pack_template = Some(unity_tpl.clone());

    let unity_dir = tmp.path().join("unity");
    let unity_rep = export_texture_set_with_options(
        &unity_dir,
        "crate",
        &maps,
        ImageExportFormat::Png,
        &mask,
        &unity_opts,
    )
    .expect("export with Unity template");

    let maskmap_path = unity_dir.join("crate_maskmap.png");
    assert!(maskmap_path.exists(), "expected crate_maskmap.png");
    assert!(
        !unity_dir.join("crate_orm.png").exists(),
        "must not write _orm.png when Unity URP Mask Map template is active"
    );
    assert!(unity_rep.written_files.contains(&maskmap_path));

    let decoded_maskmap = image::open(&maskmap_path).unwrap().to_rgba8();
    let expected_maskmap = pack_channels_with_template(&maps, &mask, &unity_tpl);
    assert_eq!(decoded_maskmap.as_raw(), &expected_maskmap);

    // Godot .tres continues emitting standard _orm.png when use_packed_orm is enabled
    let tres_path = unity_dir.join("crate.tres");
    export_godot_tres_with_options(
        &tres_path,
        "crate",
        &ChannelParams::default(),
        ImageExportFormat::Png,
        true,
        "res://mats",
        &mask,
        &unity_opts,
    )
    .expect("export godot tres");
    let tres_txt = fs::read_to_string(&tres_path).expect("read tres");
    assert!(tres_txt.contains("res://mats/crate_orm.png"));
    assert!(!tres_txt.contains("_maskmap"));

    // 2. pack_template = None preserves legacy _orm.png
    let legacy_dir = tmp.path().join("legacy");
    let legacy_opts = ExportOptions::default();
    assert!(legacy_opts.pack_template.is_none());
    export_texture_set_with_options(
        &legacy_dir,
        "crate",
        &maps,
        ImageExportFormat::Png,
        &mask,
        &legacy_opts,
    )
    .expect("export without pack_template");
    assert!(legacy_dir.join("crate_orm.png").exists());
    assert!(!legacy_dir.join("crate_maskmap.png").exists());
}

#[test]
fn batch_convert_folder_converts_filters_skips_generated_and_tolerates_corrupt_files() {
    let tmp = tempfile::tempdir().expect("tempdir");

    // Validation failures
    let mut bad_cfg = BatchConvertConfig::default();
    bad_cfg.input_dir = tmp.path().join("does_not_exist");
    bad_cfg.output_dir = tmp.path().join("out");
    assert!(batch_convert_folder(&bad_cfg).is_err());

    let empty_out_dir = tmp.path().join("in_valid");
    fs::create_dir_all(&empty_out_dir).unwrap();
    bad_cfg.input_dir = empty_out_dir.clone();
    bad_cfg.output_dir = std::path::PathBuf::new();
    assert!(batch_convert_folder(&bad_cfg).is_err());

    // Set up a Godot project tree for in-place batch conversion
    let godot_root = tmp.path().join("godot_project");
    let tex_dir = godot_root.join("assets").join("textures");
    fs::create_dir_all(&tex_dir).unwrap();
    fs::write(godot_root.join("project.godot"), "[application]\n").unwrap();

    write_solid_or_pattern_image(&tex_dir.join("brick_wall.png"), 64, 64, 30);
    write_solid_or_pattern_image(&tex_dir.join("moss_floor.jpg"), 32, 32, 80);
    write_solid_or_pattern_image(&tex_dir.join("rust_panel.bmp"), 16, 16, 140);
    // Corrupted .png that must be recorded in `failed` without aborting siblings
    let corrupt_png = tex_dir.join("broken_input.png");
    fs::write(&corrupt_png, b"not a valid png file").unwrap();
    // Non-image file ignored
    fs::write(tex_dir.join("notes.txt"), b"ignore me").unwrap();

    let ps1_preset = builtin_material_presets()
        .into_iter()
        .find(|p| p.name == "PS1 Matte")
        .unwrap();

    let custom_tpl = ChannelPackTemplate {
        name: "Custom Pack".to_string(),
        suffix: "_custompack".to_string(),
        slots: [
            ChannelSlotSpec {
                source: ChannelPackSource::Ao,
                invert: false,
            },
            ChannelSlotSpec {
                source: ChannelPackSource::Smoothness,
                invert: false,
            },
            ChannelSlotSpec {
                source: ChannelPackSource::Metallic,
                invert: false,
            },
            ChannelSlotSpec {
                source: ChannelPackSource::One,
                invert: false,
            },
        ],
        use_alpha: false,
    };

    let mut export_opts = ExportOptions::default();
    export_opts.pack_template = Some(custom_tpl);

    let cfg = BatchConvertConfig {
        input_dir: tex_dir.clone(),
        output_dir: tex_dir.clone(),
        preset: ps1_preset,
        apply_retro_filters: true,
        export_format: ImageExportFormat::Png,
        export_options: export_opts,
        export_godot_tres: true,
        godot_res_prefix: None,
    };

    let report1 = batch_convert_folder(&cfg).expect("batch convert run 1");
    assert_eq!(report1.processed, 3);
    assert_eq!(report1.skipped, 0);
    assert_eq!(report1.failed.len(), 1);
    assert_eq!(report1.failed[0].0, corrupt_png);
    // 3 assets * (8 texture files + 1 .tres) = 27 exported files
    assert_eq!(report1.exported_files.len(), 27);

    for stem in ["brick_wall", "moss_floor", "rust_panel"] {
        assert!(tex_dir.join(format!("{stem}_diffuse.png")).exists());
        assert!(tex_dir.join(format!("{stem}_normal.png")).exists());
        assert!(tex_dir.join(format!("{stem}_custompack.png")).exists());
        assert!(tex_dir.join(format!("{stem}.tres")).exists());
    }

    let tres_content = fs::read_to_string(tex_dir.join("brick_wall.tres")).unwrap();
    assert!(tres_content.contains("res://assets/textures/brick_wall_diffuse.png"));
    assert!(tres_content.contains("res://assets/textures/brick_wall_orm.png"));
    assert!(tres_content.contains("texture_filter = 0\n"));

    // Remove the corrupt file and re-run in-place: all 24 generated PNGs must be skipped
    fs::remove_file(&corrupt_png).unwrap();
    let report2 = batch_convert_folder(&cfg).expect("batch convert in-place re-run");
    assert_eq!(report2.processed, 3);
    assert_eq!(report2.skipped, 24);
    assert!(report2.failed.is_empty());
}
