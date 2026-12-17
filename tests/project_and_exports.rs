use std::process::Command;

use image::{ColorType, GenericImageView};
use pbrbuddy::app::PbrBuddyApp;
use pbrbuddy::export::{
    build_packed_orm, export_blender_py, export_glb, export_godot_tres, export_texture_set,
    generate_blender_py, generate_godot_tres, ImageExportFormat,
};
use pbrbuddy::mesh::create_primitive;
use pbrbuddy::pbr::{derive_pbr_maps, generate_sample_crate_texture};
use pbrbuddy::project::{load_project, save_project, PbrProject, PBRB_MAGIC};
use pbrbuddy::theme::{all_themes, apply_vgui_style, viewport_surround_color, ThemePalette};
use pbrbuddy::types::{
    BaseChannelOverrides, ChannelMask, ChannelParams, KeyBinding, KeyCode, LayerStack,
    MeshPrimitive, ProjectionMode, RetroFilterSettings, ThemeId,
};

fn sample_maps() -> pbrbuddy::types::PbrMaps {
    let tex = generate_sample_crate_texture(32, 32);
    derive_pbr_maps(&tex, 32, 32, &ChannelParams::default())
}

#[test]
fn pbrb_project_round_trip_and_non_finite_sanitization() {
    let dir = tempfile::tempdir().unwrap();
    let proj_path = dir.path().join("crate.pbrb");

    let tex = generate_sample_crate_texture(16, 16);
    let mut stack = LayerStack::new_with_base(16, 16, "CrateBase", tex);
    stack.layers[0].opacity = f32::NAN;
    stack.layers[0].base_overrides = Some(BaseChannelOverrides {
        height: Some(vec![90u8; 16 * 16 * 4]),
        normal: None,
        orm: None,
        emission: None,
    });
    let p_idx = stack.add_paint_layer("Wear", ChannelMask::all());
    stack.add_mask(p_idx, 180);

    let mut project = PbrProject::new("crate_proj", 16, 16, stack);
    project.channel_params.normal_strength = f32::INFINITY;
    project.channel_params.height_invert = true;
    project.retro_filters = RetroFilterSettings {
        pixelizer_enabled: true,
        pixel_size: 8,
        dither_strength: f32::NEG_INFINITY,
        ..RetroFilterSettings::default()
    };
    project.viewport.camera.projection = ProjectionMode::Orthographic;
    project.viewport.camera.fov_deg = 62.0;
    project.viewport.rotate_light(0.5, -0.2);
    project.tablet.curve_gamma = 1.8;
    project.controls.rebind(
        pbrbuddy::types::ControlAction::ResetCamera,
        KeyBinding::new(KeyCode::F4),
    );
    project.theme = ThemeId::VguiClassic;
    project.neutral_surround = true;

    save_project(&proj_path, &project).unwrap();
    let raw = std::fs::read(&proj_path).unwrap();
    assert_eq!(&raw[..8], PBRB_MAGIC);

    let loaded = load_project(&proj_path).unwrap();
    assert_eq!(loaded.name, "crate_proj");
    assert_eq!((loaded.width, loaded.height), (16, 16));
    assert_eq!(loaded.layers.layers.len(), 2);
    assert_eq!(loaded.layers.layers[0].rgba, project.layers.layers[0].rgba);
    assert_eq!(
        loaded.layers.layers[0].base_overrides,
        project.layers.layers[0].base_overrides
    );
    assert_eq!(loaded.layers.layers[1].mask, project.layers.layers[1].mask);
    assert!(loaded.layers.layers[0].opacity.is_finite());
    assert!(loaded.channel_params.normal_strength.is_finite());
    assert!(loaded.retro_filters.dither_strength.is_finite());
    assert!(loaded.channel_params.height_invert);
    assert_eq!(
        loaded.viewport.camera.projection,
        ProjectionMode::Orthographic
    );
    assert_eq!(loaded.viewport.camera.fov_deg, 62.0);
    assert_eq!(loaded.tablet.curve_gamma, 1.8);
    assert_eq!(loaded.controls, project.controls);
    assert_eq!(loaded.theme, ThemeId::VguiClassic);
    assert!(loaded.neutral_surround);
}

#[test]
fn export_png_jpg_bmp_and_packed_orm_decode_accurately() {
    let dir = tempfile::tempdir().unwrap();
    let maps = sample_maps();

    // Exact packed ORM channel order: R=AO, G=Roughness, B=Metallic, A=255
    let orm = build_packed_orm(&maps);
    for i in 0..8 {
        assert_eq!(orm[i * 4], (maps.ao[i].clamp(0.0, 1.0) * 255.0).round() as u8);
        assert_eq!(
            orm[i * 4 + 1],
            (maps.roughness[i].clamp(0.0, 1.0) * 255.0).round() as u8
        );
        assert_eq!(
            orm[i * 4 + 2],
            (maps.metallic[i].clamp(0.0, 1.0) * 255.0).round() as u8
        );
        assert_eq!(orm[i * 4 + 3], 255);
    }

    for fmt in [
        ImageExportFormat::Png,
        ImageExportFormat::Jpg,
        ImageExportFormat::Bmp,
    ] {
        let out_dir = dir.path().join(fmt.extension());
        let paths = export_texture_set(&out_dir, "crate", &maps, fmt).unwrap();

        for path in [
            &paths.diffuse,
            &paths.orm,
            &paths.normal,
            &paths.height,
            &paths.roughness,
            &paths.metallic,
            &paths.ao,
            &paths.emission,
        ] {
            let img = image::open(path).unwrap();
            assert_eq!(img.dimensions(), (32, 32));
        }

        // Lossless PNG checks: exact ORM pixel equality & 16-bit height PNG
        if fmt == ImageExportFormat::Png {
            let decoded_orm = image::open(&paths.orm).unwrap().to_rgba8();
            assert_eq!(decoded_orm.as_raw(), &orm);

            let decoded_diff = image::open(&paths.diffuse).unwrap().to_rgba8();
            assert_eq!(decoded_diff.as_raw(), &maps.diffuse);

            let decoded_height = image::open(&paths.height).unwrap();
            assert_eq!(decoded_height.color(), ColorType::L16);
        }
    }
}

#[test]
fn godot_tres_matches_godot_4_4_to_4_8_strict_syntax() {
    let dir = tempfile::tempdir().unwrap();
    let maps = sample_maps();
    let params = ChannelParams::default();

    let tres_nearest = generate_godot_tres(
        "crate",
        &maps,
        &params,
        ImageExportFormat::Png,
        true,
        "res://assets/crate",
    );
    assert!(tres_nearest.contains("[gd_resource type=\"StandardMaterial3D\" load_steps=5 format=3]"));
    assert!(!tres_nearest.contains(';'), "Godot .tres must not contain inline ';' comments");
    assert!(tres_nearest.contains("texture_filter = 0\n"));
    assert!(tres_nearest.contains("res://assets/crate/crate_diffuse.png"));
    assert!(tres_nearest.contains("res://assets/crate/crate_orm.png"));
    assert!(tres_nearest.contains("res://assets/crate/crate_normal.png"));
    assert!(tres_nearest.contains("res://assets/crate/crate_emission.png"));
    assert!(tres_nearest.contains("metallic_texture_channel = 2"));
    assert!(tres_nearest.contains("roughness_texture_channel = 1"));
    assert!(tres_nearest.contains("ao_texture_channel = 0"));

    let out_path = dir.path().join("crate.tres");
    export_godot_tres(
        &out_path,
        "crate",
        &maps,
        &params,
        ImageExportFormat::Png,
        false,
        "res://assets/crate/",
    )
    .unwrap();
    let disk = std::fs::read_to_string(&out_path).unwrap();
    assert!(disk.contains("texture_filter = 1\n"));
}

#[test]
fn blender_py_matches_blender_4_4_to_4_8_and_valid_python_syntax() {
    let dir = tempfile::tempdir().unwrap();
    let params = ChannelParams::default();

    let py_nearest = generate_blender_py("crate", &params, ImageExportFormat::Png, true);
    assert!(py_nearest.contains("os.path.dirname(os.path.abspath(__file__))"));
    assert!(py_nearest.contains("check_existing=True"));
    assert!(py_nearest.contains("Principled BSDF"));
    assert!(py_nearest.contains("ShaderNodeTexImage"));
    assert!(py_nearest.contains("ShaderNodeSeparateColor"));
    assert!(py_nearest.contains("ShaderNodeNormalMap"));
    assert!(py_nearest.contains("node.interpolation = \"Closest\""));
    assert!(py_nearest.contains("\"Base Color\""));
    assert!(py_nearest.contains("\"Roughness\""));
    assert!(py_nearest.contains("\"Metallic\""));
    assert!(py_nearest.contains("\"Normal\""));
    assert!(py_nearest.contains("\"Emission Color\""));
    assert!(py_nearest.contains("\"Emission Strength\""));

    let py_path = dir.path().join("crate_material.py");
    export_blender_py(&py_path, "crate", &params, ImageExportFormat::Jpg, false).unwrap();
    let disk = std::fs::read_to_string(&py_path).unwrap();
    assert!(disk.contains("node.interpolation = \"Linear\""));
    assert!(disk.contains("crate_diffuse.jpg"));

    // Optional ast.parse validation when python is installed in the environment
    if let Ok(output) = Command::new("python")
        .arg("-c")
        .arg("import ast, sys; ast.parse(open(sys.argv[1], 'r', encoding='utf-8').read())")
        .arg(&py_path)
        .output()
    {
        assert!(
            output.status.success(),
            "Python ast.parse failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

#[test]
fn glb_binary_chunks_invariants_and_round_trip_parse() {
    let dir = tempfile::tempdir().unwrap();
    let maps = sample_maps();
    let meshes = vec![
        create_primitive(MeshPrimitive::Cube),
        create_primitive(MeshPrimitive::Sphere),
    ];
    let glb_path = dir.path().join("crate.glb");
    export_glb(&glb_path, &meshes, &maps, true).unwrap();

    let bytes = std::fs::read(&glb_path).unwrap();
    assert!(bytes.len() >= 28);
    assert_eq!(&bytes[0..4], b"glTF");
    assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), 2);
    let total_len = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    assert_eq!(total_len, bytes.len());
    assert_eq!(total_len % 4, 0);

    let json_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    assert_eq!(json_len % 4, 0);
    assert_eq!(&bytes[16..20], b"JSON");

    let bin_header_off = 20 + json_len;
    let bin_len = u32::from_le_bytes(bytes[bin_header_off..bin_header_off + 4].try_into().unwrap())
        as usize;
    assert_eq!(bin_len % 4, 0);
    assert_eq!(&bytes[bin_header_off + 4..bin_header_off + 8], b"BIN\0");
    assert_eq!(bin_header_off + 8 + bin_len, bytes.len());

    let (doc, buffers, images) = gltf::import_slice(&bytes).unwrap();
    assert_eq!(doc.meshes().count(), 2);
    assert_eq!(buffers.len(), 1);
    assert_eq!(images.len(), 4);

    let mat = doc.materials().next().unwrap();
    assert_eq!(mat.emissive_factor(), [1.0, 1.0, 1.0]);
    assert!(mat.pbr_metallic_roughness().base_color_texture().is_some());
    assert!(mat
        .pbr_metallic_roughness()
        .metallic_roughness_texture()
        .is_some());
    assert!(mat.normal_texture().is_some());
    assert!(mat.occlusion_texture().is_some());
    assert!(mat.emissive_texture().is_some());

    for mesh in doc.meshes() {
        let prim = mesh.primitives().next().unwrap();
        let pos = prim.get(&gltf::Semantic::Positions).unwrap();
        assert!(pos.min().is_some());
        assert!(pos.max().is_some());
    }
}

#[test]
fn app_startup_themes_and_color_neutrality_mode() {
    let mut app = PbrBuddyApp::new_for_test();
    assert_eq!(app.layers.width, 128);
    assert_eq!(app.layers.height, 128);
    assert_eq!(app.layers.layers.len(), 2);
    assert_eq!(app.meshes.len(), 1);
    assert_eq!(app.theme, ThemeId::VguiClassic);
    assert!(!app.neutral_surround);

    // Switch across Light, Dark, Colored VGUI, and additional themes + Color Neutrality mode
    let ctx = egui::Context::default();
    let themes = all_themes();
    assert_eq!(themes.len(), 5);
    assert!(themes.contains(&ThemeId::NeutralLight));
    assert!(themes.contains(&ThemeId::NeutralDark));
    assert!(themes.contains(&ThemeId::VguiClassic));

    for theme in themes {
        app.set_theme(theme);
        assert_eq!(app.theme, theme);
        apply_vgui_style(&ctx, app.theme);
        let style = ctx.style();
        assert_eq!(style.visuals.window_rounding, egui::Rounding::ZERO);
        assert_eq!(style.visuals.panel_fill, ThemePalette::for_theme(theme).bg_panel);

        app.neutral_surround = true;
        assert_eq!(
            viewport_surround_color(app.theme, app.neutral_surround),
            egui::Color32::from_rgb(0x50, 0x50, 0x50)
        );
        app.neutral_surround = false;
        assert_eq!(
            viewport_surround_color(app.theme, app.neutral_surround),
            ThemePalette::for_theme(theme).bg_deep
        );
    }
}

