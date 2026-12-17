use std::process::Command;

use pbrbuddy::app::PbrBuddyApp;
use pbrbuddy::brushes::bundled_alphas;
use pbrbuddy::export::{
    build_packed_orm, export_glb, export_texture_set, generate_blender_py, generate_godot_tres,
    ImageExportFormat,
};
use pbrbuddy::filters::{
    apply_palette_dither, apply_pixelizer, apply_retro_filters, apply_uv_dilation, palette_colors,
    resize_rgba,
};
use pbrbuddy::mesh::{compute_tangents, create_primitive, load_glb_bytes, load_obj_from_memory};
use pbrbuddy::pbr::{
    derive_pbr_maps, generate_sample_crate_texture, height_to_r16, solo_channel_rgba,
};
use pbrbuddy::project::{load_project, save_project, PbrProject, PBRB_MAGIC};
use pbrbuddy::renderer3d::render_scene_rgba;
use pbrbuddy::theme::{all_themes, apply_vgui_style, viewport_surround_color};
use pbrbuddy::types::{
    BrushAlpha, BrushTool, ChannelId, ChannelMask, ChannelParams, DitherMode, LayerStack,
    MeshData, MeshPrimitive, PaintMaterial, PalettePreset, PbrMaps, ProjectionMode, ResizeFilter,
    RetroFilterSettings, TabletSettings, Vertex, Viewport3DState,
};

// ============================================================================
// 1. Reference-Differential (docs/mockup.js vs pbrbuddy::pbr)
// ============================================================================

#[test]
fn reference_differential_mockup_js_vs_pbr() {
    let crate_tex = generate_sample_crate_texture(128, 128);
    assert_eq!(crate_tex.len(), 128 * 128 * 4);

    // Structural & color invariants matching docs/mockup.js generateSampleCrateTexture()
    // Lamp center (102, 24) = [110, 255, 158, 255]
    let lamp_p = (24 * 128 + 102) * 4;
    assert_eq!(&crate_tex[lamp_p..lamp_p + 4], &[110, 255, 158, 255]);
    // Corner rivet (7, 7) = [212, 218, 214, 255]
    let rivet_p = (7 * 128 + 7) * 4;
    assert_eq!(&crate_tex[rivet_p..rivet_p + 4], &[212, 218, 214, 255]);
    // Plank seam (64, 20) = [58, 37, 22, 255]
    let seam_p = (20 * 128 + 64) * 4;
    assert_eq!(&crate_tex[seam_p..seam_p + 4], &[58, 37, 22, 255]);

    let params = ChannelParams::default();
    let maps = derive_pbr_maps(&crate_tex, 128, 128, &params);

    // No NaNs, unit normals, roughness >= 0.04, AO >= 0.12
    assert!(maps
        .height_map
        .iter()
        .all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
    assert!(maps
        .roughness
        .iter()
        .all(|v| v.is_finite() && *v >= 0.04 && *v <= 1.0));
    assert!(maps
        .metallic
        .iter()
        .all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
    assert!(maps
        .ao
        .iter()
        .all(|v| v.is_finite() && *v >= 0.12 && *v <= 1.0));
    for n in &maps.normal {
        assert!(n.iter().all(|c| c.is_finite()));
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        assert!((len - 1.0).abs() < 1e-4);
    }

    // Steel rim at (7, 64) has higher metallic than wood plank at (64, 50)
    let steel_idx = 64 * 128 + 7;
    let wood_idx = 50 * 128 + 64;
    assert!(
        maps.metallic[steel_idx] > maps.metallic[wood_idx],
        "steel metallic ({}) should exceed wood metallic ({})",
        maps.metallic[steel_idx],
        maps.metallic[wood_idx]
    );

    // Emissive lamp at (102, 24) > 0; wood plank == 0
    let lamp_idx = 24 * 128 + 102;
    assert!(maps.emission[lamp_idx][1] > 0.2);
    assert_eq!(maps.emission[wood_idx], [0.0, 0.0, 0.0]);

    // Palette dither outputs valid palette colors for all modes
    let pal = palette_colors(&PalettePreset::Hl1);
    for mode in [
        DitherMode::None,
        DitherMode::Bayer2x2,
        DitherMode::Bayer4x4,
        DitherMode::Bayer8x8,
        DitherMode::FloydSteinberg,
        DitherMode::Atkinson,
        DitherMode::BlueNoiseOrdered,
    ] {
        let dithered = apply_palette_dither(&crate_tex, 128, 128, &pal, mode, 0.65);
        assert_eq!(dithered.len(), 128 * 128 * 4);
        assert!(dithered
            .chunks_exact(4)
            .all(|px| pal.contains(&[px[0], px[1], px[2]]) && px[3] == 255));
    }
}

// ============================================================================
// 2. Boundary & Degenerate Inputs (0x0, 1x1, odd dims, NaN/Inf, corrupt files)
// ============================================================================

#[test]
fn boundary_zero_one_and_odd_texture_sizes_never_panic() {
    let params = ChannelParams::default();

    // 0x0
    assert!(generate_sample_crate_texture(0, 0).is_empty());
    let m0 = derive_pbr_maps(&[], 0, 0, &params);
    assert_eq!((m0.width, m0.height), (0, 0));
    assert!(solo_channel_rgba(&m0, ChannelId::Normal).is_empty());
    assert!(height_to_r16(&m0).is_empty());
    assert!(resize_rgba(&[], 0, 0, 0, 0, ResizeFilter::Bilinear, true).is_empty());
    assert_eq!(
        resize_rgba(&[], 0, 0, 3, 3, ResizeFilter::Bilinear, false).len(),
        3 * 3 * 4
    );
    assert!(resize_rgba(&[1, 2, 3, 4], 1, 1, 0, 0, ResizeFilter::Nearest, true).is_empty());
    assert!(apply_pixelizer(&[], 0, 0, 0).is_empty());
    assert!(
        apply_palette_dither(&[], 0, 0, &[[0, 0, 0]], DitherMode::FloydSteinberg, 1.0).is_empty()
    );
    assert!(apply_uv_dilation(&[], 0, 0, 4, true).is_empty());
    let (rf0, rw0, rh0) = apply_retro_filters(&[], 0, 0, &RetroFilterSettings::default());
    assert!(rf0.is_empty());
    assert_eq!((rw0, rh0), (0, 0));

    // 1x1 + short byte slice
    let m1 = derive_pbr_maps(&[200, 100], 1, 1, &params);
    assert_eq!((m1.width, m1.height), (1, 1));
    assert_eq!(m1.normal[0], [0.0, 0.0, 1.0]);
    assert!(m1.roughness[0] >= 0.04);

    let px1 = [120, 80, 40, 255];
    assert_eq!(apply_pixelizer(&px1, 1, 1, 0), px1);
    assert_eq!(apply_pixelizer(&px1, 1, 1, u32::MAX), px1);
    let pal = palette_colors(&PalettePreset::GameBoy);
    for mode in [
        DitherMode::None,
        DitherMode::Bayer2x2,
        DitherMode::Bayer4x4,
        DitherMode::Bayer8x8,
        DitherMode::FloydSteinberg,
        DitherMode::Atkinson,
        DitherMode::BlueNoiseOrdered,
    ] {
        let d1 = apply_palette_dither(&px1, 1, 1, &pal, mode, f32::NAN);
        assert_eq!(d1.len(), 4);
        assert!(pal.contains(&[d1[0], d1[1], d1[2]]));
    }
    assert_eq!(apply_uv_dilation(&px1, 1, 1, 5, true), px1);
    assert_eq!(apply_uv_dilation(&[0, 0, 0, 0], 1, 1, 5, true), [0, 0, 0, 0]);

    // Odd non-power-of-two 5x7
    let odd = generate_sample_crate_texture(5, 7);
    let m_odd = derive_pbr_maps(&odd, 5, 7, &params);
    assert_eq!(m_odd.normal.len(), 35);
    let r_odd = resize_rgba(&odd, 5, 7, 3, 11, ResizeFilter::Bilinear, true);
    assert_eq!(r_odd.len(), 3 * 11 * 4);

    // LayerStack with 0x0 requested clamps safely to 1x1 and handles 0x0 manually constructed
    let mut stack1 = LayerStack::new_with_base(0, 0, "ZeroBase", vec![]);
    assert_eq!((stack1.width, stack1.height), (1, 1));
    let p_idx = stack1.add_paint_layer("P", ChannelMask::all());
    assert_eq!(p_idx, 1);
    let mat = PaintMaterial::default();
    let tab = TabletSettings::default();
    assert!(stack1.paint_dab(
        0.0,
        0.0,
        BrushTool::PixelHard,
        &mat,
        1.0,
        1.0,
        1.0,
        &tab,
        None,
        true,
        false
    ));
    stack1.resize(0, 0, ResizeFilter::Bilinear);
    assert_eq!((stack1.width, stack1.height), (1, 1));

    let empty_stack = LayerStack::default();
    assert_eq!(empty_stack.composite(&params).width, 0);
    assert_eq!(empty_stack.pick_color(0, 0, false), [0, 0, 0, 255]);

    // render_scene_rgba with 0x0 viewport, 1x1 viewport, empty meshes, 0x0 maps
    let cube = create_primitive(MeshPrimitive::Cube);
    assert!(
        render_scene_rgba(&[cube.clone()], &m1, &Viewport3DState::default(), 0, 0, [0, 0, 0])
            .is_empty()
    );
    let r1x1 = render_scene_rgba(&[cube], &m0, &Viewport3DState::default(), 1, 1, [10, 20, 30]);
    assert_eq!(r1x1.len(), 4);
    let r_empty = render_scene_rgba(&[], &m1, &Viewport3DState::default(), 16, 16, [10, 20, 30]);
    assert_eq!(r_empty.len(), 16 * 16 * 4);
}

#[test]
fn corrupt_and_truncated_inputs_return_clean_errors_without_panicking() {
    let dir = tempfile::tempdir().unwrap();

    // 1. Corrupt / truncated .pbrb
    for (name, bytes) in [
        ("empty.pbrb", b"".as_slice()),
        ("short.pbrb", b"PBRB".as_slice()),
        ("bad_magic.pbrb", b"NOTPBRB!12345678".as_slice()),
        ("bad_zlib.pbrb", b"PBRB0001not_zlib_data".as_slice()),
    ] {
        let p = dir.path().join(name);
        std::fs::write(&p, bytes).unwrap();
        assert!(load_project(&p).is_err(), "{name} should fail cleanly");
    }

    // Valid PBRB magic + zlib of invalid JSON
    {
        use flate2::write::ZlibEncoder;
        use flate2::Compression;
        use std::io::Write;
        let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
        enc.write_all(b"{not valid json").unwrap();
        let mut raw = PBRB_MAGIC.to_vec();
        raw.extend_from_slice(&enc.finish().unwrap());
        let p = dir.path().join("bad_json.pbrb");
        std::fs::write(&p, raw).unwrap();
        assert!(load_project(&p).is_err());
    }

    // 2. Corrupt / truncated .glb
    for (name, bytes) in [
        ("empty", b"".as_slice()),
        ("short", b"glTF\x02\x00\x00\x00".as_slice()),
        (
            "bad_len",
            b"glTF\x02\x00\x00\x00\xFF\xFF\xFF\x7F\x04\x00\x00\x00JSON{}".as_slice(),
        ),
        ("garbage", &[0xFFu8; 64]),
    ] {
        assert!(
            load_glb_bytes(bytes).is_err(),
            "GLB case {name} should return Err"
        );
    }

    // 3. Out-of-bounds / invalid OBJ
    for (name, bytes) in [
        ("oob_face", b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 999\n".as_slice()),
        ("garbage_utf8", &[0xFF, 0xFE, 0x00, 0x80]),
    ] {
        assert!(
            load_obj_from_memory(bytes, None, None).is_err(),
            "OBJ case {name} should return Err"
        );
    }

    // 4. Corrupt / truncated PNG brush alpha
    for (name, bytes) in [
        ("empty", b"".as_slice()),
        ("not_png", b"JFIF_NOT_PNG_BYTES".as_slice()),
        (
            "truncated_png",
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00".as_slice(),
        ),
    ] {
        assert!(
            BrushAlpha::from_png_bytes(name, bytes, "test").is_err(),
            "PNG alpha {name} should return Err"
        );
    }
}

#[test]
fn empty_or_faceless_obj_returns_error_instead_of_zero_vertex_mesh() {
    for (name, bytes) in [
        ("empty", b"".as_slice()),
        ("comment_only", b"# just a comment\no Empty\n".as_slice()),
        ("verts_no_faces", b"v 0 0 0\nv 1 0 0\nv 0 1 0\n".as_slice()),
    ] {
        let res = load_obj_from_memory(bytes, None, None);
        assert!(
            res.is_err(),
            "OBJ case '{name}' should return Err rather than an empty 0-vertex MeshData, got: {:?}",
            res.map(|s| s.meshes.len())
        );
    }
}

#[test]
fn non_finite_parameters_and_degenerate_obj_never_produce_nans_or_panics() {
    let mut cparams = ChannelParams {
        height_contrast: f32::NAN,
        height_detail: f32::INFINITY,
        height_invert: false,
        normal_strength: f32::NEG_INFINITY,
        normal_kernel: pbrbuddy::types::NormalKernel::Scharr,
        normal_flip_y: false,
        roughness_base: f32::NAN,
        roughness_contrast: f32::INFINITY,
        roughness_invert: true,
        metallic_threshold: f32::NAN,
        metallic_fuzz: f32::NEG_INFINITY,
        ao_intensity: f32::NAN,
        ao_bias: f32::INFINITY,
        emission_threshold: f32::NAN,
        emission_strength: f32::INFINITY,
        seamless: true,
    };
    let tex = generate_sample_crate_texture(16, 16);
    let maps = derive_pbr_maps(&tex, 16, 16, &cparams);
    assert!(maps.height_map.iter().all(|v| v.is_finite()));
    assert!(maps.roughness.iter().all(|v| v.is_finite() && *v >= 0.04));
    assert!(maps.metallic.iter().all(|v| v.is_finite()));
    assert!(maps.ao.iter().all(|v| v.is_finite()));
    assert!(maps.normal.iter().all(|n| n.iter().all(|c| c.is_finite())));
    assert!(maps.emission.iter().all(|e| e.iter().all(|c| c.is_finite())));

    let flt = RetroFilterSettings {
        pixelizer_enabled: true,
        pixel_size: 0,
        target_size: Some((0, 0)),
        dither_enabled: true,
        dither_strength: f32::NAN,
        ..RetroFilterSettings::default()
    };
    let (filtered, fw, fh) = apply_retro_filters(&tex, 16, 16, &flt);
    assert_eq!((fw, fh), (1, 1));
    assert_eq!(filtered.len(), 4);

    let mut vp = Viewport3DState::default();
    vp.camera.fov_deg = f32::NAN;
    vp.camera.ortho_scale = f32::INFINITY;
    vp.camera.orbit_yaw = f32::NAN;
    vp.camera.orbit_pitch = f32::NEG_INFINITY;
    vp.camera.orbit_distance = f32::NAN;
    vp.light_azimuth = f32::NAN;
    vp.light_elevation = f32::INFINITY;
    vp.light_intensity = f32::NAN;
    vp.tiling = f32::NAN;
    vp.camera.orbit_drag(f32::NAN, f32::INFINITY);
    vp.camera.pan_drag(f32::NAN, 1.0);
    vp.camera.zoom_scroll(f32::NAN);
    vp.camera.fly_step(f32::NAN, 0.0, 0.0, f32::INFINITY);
    vp.rotate_light(f32::NAN, f32::INFINITY);
    vp.sanitize_finite();

    let cube = create_primitive(MeshPrimitive::Cube);
    let rendered = render_scene_rgba(&[cube], &maps, &vp, 32, 32, [0, 0, 0]);
    assert_eq!(rendered.len(), 32 * 32 * 4);

    let mut tab = TabletSettings {
        min_size_scale: f32::NAN,
        min_opacity_scale: f32::INFINITY,
        smoothing: f32::NEG_INFINITY,
        curve_gamma: f32::NAN,
        manual_pressure_override: Some(f32::NAN),
        ..TabletSettings::default()
    };
    assert!(tab.effective_pressure(f32::NAN).is_finite());
    assert!(tab.effective_size(f32::NAN, f32::NAN).is_finite());
    assert!(tab.effective_opacity(f32::NAN, f32::NAN).is_finite());
    let sp = tab.smooth_point([f32::NAN, 1.0], [2.0, f32::INFINITY]);
    assert!(sp[0].is_finite() && sp[1].is_finite());
    tab.sanitize_finite();
    cparams.sanitize_finite();

    let dir = tempfile::tempdir().unwrap();
    let proj_path = dir.path().join("nan.pbrb");
    let mut proj = PbrProject::default();
    proj.channel_params.normal_strength = f32::NAN;
    proj.viewport.camera.fov_deg = f32::INFINITY;
    proj.tablet.curve_gamma = f32::NAN;
    save_project(&proj_path, &proj).unwrap();
    let loaded = load_project(&proj_path).unwrap();
    assert!(loaded.channel_params.normal_strength.is_finite());
    assert!(loaded.viewport.camera.fov_deg.is_finite());
    assert!(loaded.tablet.curve_gamma.is_finite());

    // Degenerate OBJ: zero-area & collinear triangles, missing UVs, missing normals
    let degen_obj = b"\
v 0 0 0
v 0 0 0
v 0 0 0
v 1 0 0
v 2 0 0
f 1 2 3
f 1 4 5
";
    let scene = load_obj_from_memory(degen_obj, None, None).unwrap();
    for v in &scene.meshes[0].vertices {
        assert!(v.normal.iter().all(|c| c.is_finite()));
        assert!(v.tangent.iter().all(|c| c.is_finite()));
        assert!(v.uv.iter().all(|c| c.is_finite()));
    }
    let r_degen =
        render_scene_rgba(&scene.meshes, &maps, &Viewport3DState::default(), 32, 32, [0, 0, 0]);
    assert_eq!(r_degen.len(), 32 * 32 * 4);

    // Out-of-range vertex indices in manual MeshData must not panic
    let mut oob_mesh = MeshData {
        name: "OOB".to_string(),
        vertices: vec![
            Vertex {
                position: [0.0, 0.0, 0.0],
                normal: [0.0, 1.0, 0.0],
                uv: [0.0, 0.0],
                tangent: [1.0, 0.0, 0.0, 1.0],
            },
            Vertex {
                position: [1.0, 0.0, 0.0],
                normal: [0.0, 1.0, 0.0],
                uv: [1.0, 0.0],
                tangent: [1.0, 0.0, 0.0, 1.0],
            },
            Vertex {
                position: [0.0, 1.0, 0.0],
                normal: [0.0, 1.0, 0.0],
                uv: [0.0, 1.0],
                tangent: [1.0, 0.0, 0.0, 1.0],
            },
        ],
        indices: vec![0, 1, 999, 0, 1, 2],
    };
    compute_tangents(&mut oob_mesh.vertices, &oob_mesh.indices);
    let r_oob =
        render_scene_rgba(&[oob_mesh], &maps, &Viewport3DState::default(), 32, 32, [0, 0, 0]);
    assert_eq!(r_oob.len(), 32 * 32 * 4);
}

// ============================================================================
// 3. Format & Export Conformance (GLB, Godot .tres, Blender .py, 1x1 images)
// ============================================================================

#[test]
fn export_conformance_multi_mesh_glb_tres_blender_and_1x1() {
    let dir = tempfile::tempdir().unwrap();
    let tex = generate_sample_crate_texture(32, 32);
    let params = ChannelParams::default();
    let maps = derive_pbr_maps(&tex, 32, 32, &params);

    // Multi-mesh GLB conformance
    let meshes = vec![
        create_primitive(MeshPrimitive::Cube),
        create_primitive(MeshPrimitive::Sphere),
    ];
    let glb_path = dir.path().join("multi.glb");
    export_glb(&glb_path, &meshes, &maps, false).unwrap();
    let bytes = std::fs::read(&glb_path).unwrap();
    assert_eq!(bytes.len() % 4, 0);
    let json_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    assert_eq!(json_len % 4, 0);
    let bin_off = 20 + json_len;
    let bin_len = u32::from_le_bytes(bytes[bin_off..bin_off + 4].try_into().unwrap()) as usize;
    assert_eq!(bin_len % 4, 0);

    let (doc, _, _) = gltf::import_slice(&bytes).unwrap();
    assert_eq!(doc.meshes().count(), 2);
    let mat = doc.materials().next().unwrap();
    assert_eq!(mat.emissive_factor(), [1.0, 1.0, 1.0]);
    for (idx, gmesh) in doc.meshes().enumerate() {
        let prim = gmesh.primitives().next().unwrap();
        let pos = prim.get(&gltf::Semantic::Positions).unwrap();
        let min_v = pos.min().unwrap();
        let max_v = pos.max().unwrap();
        let mut exp_min = [f32::INFINITY; 3];
        let mut exp_max = [f32::NEG_INFINITY; 3];
        for v in &meshes[idx].vertices {
            for a in 0..3 {
                exp_min[a] = exp_min[a].min(v.position[a]);
                exp_max[a] = exp_max[a].max(v.position[a]);
            }
        }
        assert_eq!(min_v, serde_json::json!(exp_min));
        assert_eq!(max_v, serde_json::json!(exp_max));
    }

    // Zero-sized and empty-mesh error handling + 1x1 export
    let zero = PbrMaps::neutral(0, 0);
    assert!(
        export_texture_set(&dir.path().join("z"), "zero", &zero, ImageExportFormat::Png).is_err()
    );
    assert!(export_glb(
        &dir.path().join("z.glb"),
        &[create_primitive(MeshPrimitive::Cube)],
        &zero,
        true
    )
    .is_err());
    assert!(export_glb(&dir.path().join("empty.glb"), &[], &PbrMaps::neutral(2, 2), true).is_err());

    let one = derive_pbr_maps(&[180, 120, 60, 255], 1, 1, &params);
    assert_eq!(build_packed_orm(&one).len(), 4);
    for fmt in [
        ImageExportFormat::Png,
        ImageExportFormat::Jpg,
        ImageExportFormat::Bmp,
    ] {
        let sub = dir.path().join(format!("one_{}", fmt.extension()));
        let paths = export_texture_set(&sub, "one", &one, fmt).unwrap();
        assert!(paths.diffuse.exists());
        assert!(paths.height.exists());
    }
}

#[test]
fn export_sanitizes_unsafe_asset_names_against_syntax_and_path_traversal() {
    let dir = tempfile::tempdir().unwrap();
    let tex = generate_sample_crate_texture(8, 8);
    let params = ChannelParams::default();
    let maps = derive_pbr_maps(&tex, 8, 8, &params);

    for (idx, special) in [
        "my \"quoted\" crate",
        "crate\nimport os",
        "../escape",
        "a:b*c?",
        "   ",
    ]
    .iter()
    .enumerate()
    {
        // 1. Blender .py must remain valid Python syntax (no unescaped quotes or newline injection)
        let py = generate_blender_py(special, &params, ImageExportFormat::Png, true);
        let py_path = dir.path().join(format!("test_special_{idx}.py"));
        std::fs::write(&py_path, &py).unwrap();
        let out = Command::new("python")
            .arg("-c")
            .arg("import ast, sys; ast.parse(open(sys.argv[1], 'r', encoding='utf-8').read())")
            .arg(&py_path)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "Blender .py failed ast.parse for asset_name={special:?}: {}\n{}",
            String::from_utf8_lossy(&out.stderr),
            py
        );

        // 2. Godot .tres must have zero ';' and well-formed single-line quoted properties
        let tres = generate_godot_tres(
            special,
            &maps,
            &params,
            ImageExportFormat::Png,
            true,
            "res://textures",
        );
        assert!(!tres.contains(';'));
        assert!(tres.contains("[gd_resource type=\"StandardMaterial3D\" load_steps=5 format=3]"));
        for line in tres.lines() {
            if line.starts_with("[ext_resource") || line.starts_with("resource_name") {
                assert_eq!(
                    line.matches('"').count() % 2,
                    0,
                    "Malformed quotes on .tres line for {special:?}: {line}"
                );
            }
        }

        // 3. export_texture_set must succeed and keep files strictly inside tex_dir (no ../ traversal)
        let tex_dir = dir.path().join(format!("tex_special_{idx}"));
        let paths = export_texture_set(&tex_dir, special, &maps, ImageExportFormat::Png)
            .unwrap_or_else(|e| panic!("export_texture_set failed for {special:?}: {e}"));
        assert_eq!(
            paths.diffuse.parent(),
            Some(tex_dir.as_path()),
            "Exported file escaped target directory for {special:?}: {:?}",
            paths.diffuse
        );
    }
}

// ============================================================================
// 4. Desktop App, Theme, Preview & Stress
// ============================================================================

#[test]
fn app_theme_preview_paint_undo_resize_stress() {
    let mut app = PbrBuddyApp::new_for_test();
    let ctx = egui::Context::default();

    for theme in all_themes() {
        app.set_theme(theme);
        apply_vgui_style(&ctx, theme);
        for neutral in [false, true] {
            app.neutral_surround = neutral;
            let surround = viewport_surround_color(app.theme, app.neutral_surround);
            let bg = [surround.r(), surround.g(), surround.b()];

            for proj in [ProjectionMode::Perspective, ProjectionMode::Orthographic] {
                app.viewport.camera.projection = proj;
                for solo in [
                    ChannelId::Final,
                    ChannelId::Diffuse,
                    ChannelId::Height,
                    ChannelId::Normal,
                    ChannelId::Roughness,
                    ChannelId::Metallic,
                    ChannelId::Ao,
                    ChannelId::Emission,
                ] {
                    app.set_solo(solo);
                    let img3d =
                        render_scene_rgba(&app.meshes, &app.cached_maps, &app.viewport, 64, 48, bg);
                    assert_eq!(img3d.len(), 64 * 48 * 4);
                    let img2d = solo_channel_rgba(&app.cached_maps, solo);
                    assert_eq!(
                        img2d.len(),
                        (app.cached_maps.width * app.cached_maps.height * 4) as usize
                    );
                }
            }
        }
    }

    // 50 paint strokes -> bounded UndoHistory (max_steps = 30) -> undo/redo -> resize 128->256->64->128
    let alphas = bundled_alphas();
    let mat = PaintMaterial {
        color: [240, 180, 60, 255],
        ..PaintMaterial::default()
    };
    for i in 0..50 {
        app.history.push_snapshot(&app.layers);
        let x = (i * 7 % 128) as f32;
        let y = (i * 11 % 128) as f32;
        assert!(app.layers.paint_stroke(
            &[[x, y], [x + 4.0, y + 3.0]],
            &[0.4, 0.9],
            BrushTool::AlphaStamp,
            &mat,
            6.0,
            0.9,
            &app.tablet,
            Some(&alphas[i % alphas.len()]),
            true,
            false,
        ));
    }
    assert_eq!(app.history.undo_stack.len(), 30);

    let mut undos = 0;
    while app.history.undo(&mut app.layers) {
        undos += 1;
    }
    assert_eq!(undos, 30);
    assert_eq!(app.history.redo_stack.len(), 30);

    let mut redos = 0;
    while app.history.redo(&mut app.layers) {
        redos += 1;
    }
    assert_eq!(redos, 30);

    for (w, h, filt) in [
        (256, 256, ResizeFilter::Bilinear),
        (64, 64, ResizeFilter::Nearest),
        (128, 128, ResizeFilter::Nearest),
    ] {
        app.layers.resize(w, h, filt);
        app.cached_maps = app.layers.composite(&app.channel_params);
        assert_eq!((app.cached_maps.width, app.cached_maps.height), (w, h));
        let preview = render_scene_rgba(
            &app.meshes,
            &app.cached_maps,
            &app.viewport,
            160,
            140,
            [80, 80, 80],
        );
        assert_eq!(preview.len(), 160 * 140 * 4);
    }
}

// ============================================================================
// 5. Gate 2 Empirical Challenger Regressions
// ============================================================================

#[test]
fn regression_r1_proj_matrix_sanitizes_nan_fov_and_ortho_scale() {
    use pbrbuddy::types::Camera3D;

    let mut cam = Camera3D::default();
    let expected_persp = cam.proj_matrix(1.5);
    cam.fov_deg = f32::NAN;
    let nan_persp = cam.proj_matrix(1.5);
    assert!(
        nan_persp.to_cols_array().iter().all(|v| v.is_finite()),
        "Perspective proj_matrix with NaN fov_deg produced non-finite values: {nan_persp:?}"
    );
    assert_eq!(
        nan_persp, expected_persp,
        "Perspective proj_matrix with NaN fov_deg should fall back to default 45 deg FOV, got {nan_persp:?}"
    );

    cam.projection = ProjectionMode::Orthographic;
    let expected_ortho = cam.proj_matrix(1.5);
    cam.ortho_scale = f32::NAN;
    let nan_ortho = cam.proj_matrix(1.5);
    assert!(
        nan_ortho.to_cols_array().iter().all(|v| v.is_finite()),
        "Orthographic proj_matrix with NaN ortho_scale produced NaNs: {nan_ortho:?}"
    );
    assert_eq!(
        nan_ortho, expected_ortho,
        "Orthographic proj_matrix with NaN ortho_scale should fall back to default ortho_scale"
    );
}

#[test]
fn regression_r2_docks_contained_within_min_window_size_and_narrow_windows() {
    use egui::{Pos2, RawInput, Rect, Vec2};
    use pbrbuddy::types::WorkspaceLayoutMode;

    for (w, h) in [(520.0, 380.0), (380.0, 1400.0)] {
        let mut app = PbrBuddyApp::new_for_test();
        app.layout_mode = WorkspaceLayoutMode::SplitHorizontal;
        let ctx = egui::Context::default();

        for _ in 0..3 {
            let mut raw = RawInput::default();
            raw.screen_rect = Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(w, h)));
            raw.focused = true;
            raw.time = Some(0.016);
            let _ = app.render_frame_with_input_for_test(&ctx, raw);
        }

        let rep = app.last_layout_report();
        let eps = 0.5;
        assert!(
            rep.left_dock_rect.min.x >= rep.window_rect.min.x - eps
                && rep.left_dock_rect.min.y >= rep.window_rect.min.y - eps
                && rep.left_dock_rect.max.x <= rep.window_rect.max.x + eps
                && rep.left_dock_rect.max.y <= rep.window_rect.max.y + eps,
            "at {w}x{h} left_dock_rect {:?} escapes window_rect {:?}",
            rep.left_dock_rect,
            rep.window_rect
        );
        assert!(
            rep.right_dock_rect.min.x >= rep.window_rect.min.x - eps
                && rep.right_dock_rect.min.y >= rep.window_rect.min.y - eps
                && rep.right_dock_rect.max.x <= rep.window_rect.max.x + eps
                && rep.right_dock_rect.max.y <= rep.window_rect.max.y + eps,
            "at {w}x{h} right_dock_rect {:?} escapes window_rect {:?}",
            rep.right_dock_rect,
            rep.window_rect
        );
    }
}

#[test]
fn regression_r4_2d_drag_does_not_stall_on_small_moves_with_high_smoothing() {
    use egui::{Event, Modifiers, PointerButton, Pos2, RawInput, Rect, Vec2};
    use pbrbuddy::types::WorkspaceLayoutMode;

    let mut app = PbrBuddyApp::new_for_test();
    let ctx = egui::Context::default();
    app.layout_mode = WorkspaceLayoutMode::Viewport2DOnly;
    app.active_tool = BrushTool::PixelHard;
    app.brush_size = 1.0;
    app.brush_opacity = 1.0;
    app.tablet.smoothing = 0.90;

    let make_raw = || {
        let mut raw = RawInput::default();
        raw.screen_rect = Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(800.0, 600.0)));
        raw.focused = true;
        raw.time = Some(0.016);
        raw
    };

    let _ = app.render_frame_with_input_for_test(&ctx, make_raw());
    let well = app.last_layout_report().well_2d_rect;
    let tex_w = app.layers.width as f32;
    let tex_h = app.layers.height as f32;
    let fit_scale = ((well.width() - 24.0) / tex_w)
        .min((well.height() - 48.0) / tex_h)
        .max(0.1);
    let disp_w = tex_w * fit_scale;
    let disp_h = tex_h * fit_scale;
    let canvas_min = Pos2::new(well.center().x - disp_w * 0.5, well.center().y - disp_h * 0.5);
    let px_pos = |tx: f32, ty: f32| {
        Pos2::new(
            canvas_min.x + (tx / tex_w) * disp_w,
            canvas_min.y + (ty / tex_h) * disp_h,
        )
    };

    let p0 = px_pos(50.5, 50.5);
    let mut r_press = make_raw();
    r_press.events.push(Event::PointerMoved(p0));
    r_press.events.push(Event::PointerButton {
        pos: p0,
        button: PointerButton::Primary,
        pressed: true,
        modifiers: Modifiers::NONE,
    });
    let _ = app.render_frame_with_input_for_test(&ctx, r_press);

    let p1 = px_pos(51.5, 50.5);
    for _ in 0..50 {
        let mut r_move = make_raw();
        r_move.events.push(Event::PointerMoved(p1));
        let _ = app.render_frame_with_input_for_test(&ctx, r_move);
    }
    let mut r_rel = make_raw();
    r_rel.events.push(Event::PointerButton {
        pos: p1,
        button: PointerButton::Primary,
        pressed: false,
        modifiers: Modifiers::NONE,
    });
    let _ = app.render_frame_with_input_for_test(&ctx, r_rel);

    let p_idx = app.layers.selected_index;
    let alpha_51_50 = app.layers.layers[p_idx].rgba[(50 * app.layers.width as usize + 51) * 4 + 3];
    assert_eq!(
        alpha_51_50, 255,
        "1px drag from (50,50) to (51,50) with smoothing=0.90 stalled and failed to paint (51,50)"
    );
}
