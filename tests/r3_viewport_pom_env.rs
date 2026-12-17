use pbrbuddy::gl_viewport::{
    build_gl_draw_params, build_gl_draw_params_ex, gl_shader_sources_for_version, GlViewportScene,
};
use pbrbuddy::mesh::create_primitive;
use pbrbuddy::renderer3d::{
    capture_software_screenshot_rgba, compute_viewport_metrics, encode_and_save_rgba,
    render_scene_rgba,
};
use pbrbuddy::types::{
    ChannelMask, EnvironmentPreset, MeshPrimitive, PbrMaps, Viewport3DState, ViewportOptions,
};

fn make_relief_maps() -> PbrMaps {
    let w = 32u32;
    let h = 32u32;
    let mut maps = PbrMaps::neutral(w, h);
    for y in 0..h {
        for x in 0..w {
            let i = (y * w + x) as usize;
            let raised = ((x / 8 + y / 8) % 2) == 0;
            maps.diffuse[i * 4] = if raised { 230 } else { 40 };
            maps.diffuse[i * 4 + 1] = if raised { 180 } else { 90 };
            maps.diffuse[i * 4 + 2] = if raised { 60 } else { 210 };
            maps.diffuse[i * 4 + 3] = 255;
            maps.height_map[i] = if raised { 0.95 } else { 0.05 };
            maps.roughness[i] = if raised { 0.35 } else { 0.75 };
            maps.metallic[i] = if raised { 0.2 } else { 0.0 };
            maps.ao[i] = if raised { 1.0 } else { 0.55 };
        }
    }
    maps
}

#[test]
fn shader_sources_across_140_330_300es_contain_pom_and_env_uniforms() {
    let required_uniforms = [
        "uniform int u_parallax_enabled;",
        "uniform float u_parallax_scale;",
        "uniform int u_parallax_steps;",
        "uniform vec3 u_sky_top;",
        "uniform vec3 u_sky_horizon;",
        "uniform vec3 u_ground_bottom;",
        "uniform vec3 u_hemi_low;",
        "uniform vec3 u_hemi_high;",
        "uniform int u_double_sided;",
    ];

    for (is_es, ver, expected_hdr) in [
        (false, 140, "#version 140\n"),
        (false, 330, "#version 330 core\n"),
        (true, 300, "#version 300 es\nprecision highp float;\n"),
    ] {
        let src = gl_shader_sources_for_version(is_es, ver);
        assert!(src.mesh_frag.starts_with(expected_hdr));
        for u in required_uniforms {
            assert!(
                src.mesh_frag.contains(u),
                "missing uniform '{u}' in profile ({is_es}, {ver})"
            );
        }
        assert!(
            src.mesh_frag.contains("textureLod(u_ormh,"),
            "missing textureLod in profile ({is_es}, {ver})"
        );
        assert!(
            src.mesh_frag.contains("max(view_ts.z, 0.15)"),
            "missing grazing-angle clamp max(view_ts.z, 0.15) in profile ({is_es}, {ver})"
        );
        assert!(
            src.mesh_frag.contains("u_double_sided"),
            "missing u_double_sided in profile ({is_es}, {ver})"
        );
        assert!(
            src.mesh_frag.contains("i < 32") && src.mesh_frag.contains("i >= u_parallax_steps"),
            "missing fixed-bound i < 32 POM loop in profile ({is_es}, {ver})"
        );
        assert!(
            src.mesh_frag.contains("vec3 sky_top = u_sky_top;"),
            "sample_godot_sky must use u_sky_top uniform in profile ({is_es}, {ver})"
        );
    }

    let cube = create_primitive(MeshPrimitive::Cube);
    let metrics = compute_viewport_metrics(640.0, 480.0, 1.0, 1.0);
    let mut vp = Viewport3DState::default();
    let default_params = build_gl_draw_params(std::slice::from_ref(&cube), &vp, metrics, [40, 44, 52]);
    assert_eq!(default_params.env_preset, EnvironmentPreset::GodotDefaultSky);
    assert!(!default_params.parallax_enabled);
    assert!((default_params.parallax_scale - 0.04).abs() < 1e-6);
    assert_eq!(default_params.parallax_steps, 16);

    vp.env_preset = EnvironmentPreset::WarmSun;
    vp.parallax_enabled = true;
    vp.parallax_scale = 0.99; // clamped to 0.15
    vp.parallax_steps = 99; // clamped to 32
    let ex_params = build_gl_draw_params_ex(
        &[cube],
        &vp,
        &ViewportOptions::default(),
        metrics,
        [64, 54, 48],
    );
    assert_eq!(ex_params.env_preset, EnvironmentPreset::WarmSun);
    assert!(ex_params.parallax_enabled);
    assert!((ex_params.parallax_scale - 0.15).abs() < 1e-6);
    assert_eq!(ex_params.parallax_steps, 32);
}

#[test]
fn environment_presets_match_baseline_and_change_sw_rendered_pixels() {
    let base_spec = EnvironmentPreset::GodotDefaultSky.spec();
    assert_eq!(base_spec.sky_top, [0.1221, 0.1746, 0.2623]);
    assert_eq!(base_spec.sky_horizon, [0.3763, 0.3864, 0.4072]);
    assert_eq!(base_spec.ground_bottom, [0.0331, 0.0242, 0.0160]);
    assert_eq!(base_spec.hemi_low, [0.115, 0.112, 0.118]);
    assert_eq!(base_spec.hemi_high, [0.210, 0.245, 0.310]);
    assert!((base_spec.default_ambient_strength - 0.24).abs() < 1e-6);

    let sphere = create_primitive(MeshPrimitive::Sphere);
    let mut maps = PbrMaps::neutral(16, 16);
    for i in 0..(16 * 16) {
        maps.diffuse[i * 4..i * 4 + 4].copy_from_slice(&[200, 200, 200, 255]);
        maps.roughness[i] = 0.2;
        maps.metallic[i] = 0.85;
    }

    let bg = [0, 0, 0];
    let mut renders = Vec::new();
    for preset in EnvironmentPreset::ALL {
        let mut st = Viewport3DState::default();
        st.env_preset = preset;
        let rgba = render_scene_rgba(std::slice::from_ref(&sphere), &maps, &st, 64, 64, bg);
        assert_eq!(rgba.len(), 64 * 64 * 4);
        renders.push((preset, rgba));
    }

    for i in 0..renders.len() {
        for j in (i + 1)..renders.len() {
            assert_ne!(
                renders[i].1, renders[j].1,
                "presets {:?} and {:?} should produce distinct SW pixels",
                renders[i].0, renders[j].0
            );
        }
    }
}

#[test]
fn pom_alters_sw_rendered_pixels_on_height_relief_mesh() {
    let cube = create_primitive(MeshPrimitive::Cube);
    let maps = make_relief_maps();
    let bg = [18, 20, 16];

    let mut st_off = Viewport3DState::default();
    st_off.camera.orbit_yaw = 0.9;
    st_off.camera.orbit_pitch = 0.55;
    st_off.parallax_enabled = false;
    let img_off = render_scene_rgba(std::slice::from_ref(&cube), &maps, &st_off, 96, 96, bg);

    let mut st_zero = st_off.clone();
    st_zero.parallax_enabled = true;
    st_zero.parallax_scale = 0.0;
    let img_zero = render_scene_rgba(std::slice::from_ref(&cube), &maps, &st_zero, 96, 96, bg);
    assert_eq!(img_off, img_zero);

    let mut st_on = st_off.clone();
    st_on.parallax_enabled = true;
    st_on.parallax_scale = 0.08;
    st_on.parallax_steps = 16;
    let img_on = render_scene_rgba(std::slice::from_ref(&cube), &maps, &st_on, 96, 96, bg);

    assert_ne!(
        img_off, img_on,
        "POM enabled with height relief should alter rendered pixels"
    );

    // Grazing angles on curved meshes remain bounded and clean
    let torus = create_primitive(MeshPrimitive::Torus);
    let img_torus = render_scene_rgba(&[torus], &maps, &st_on, 64, 64, bg);
    assert_eq!(img_torus.len(), 64 * 64 * 4);
}

#[test]
fn screenshot_encode_and_gl_state_machine() {
    let cube = create_primitive(MeshPrimitive::Cube);
    let maps = make_relief_maps();
    let mut vp = Viewport3DState::default();
    vp.env_preset = EnvironmentPreset::DarkDungeon;
    vp.parallax_enabled = true;

    let rgba = capture_software_screenshot_rgba(
        &[cube],
        &maps,
        &vp,
        &ViewportOptions::default(),
        &ChannelMask::all(),
        64,
        48,
        vp.env_preset.spec().default_bg_rgb,
    );
    assert_eq!(rgba.len(), 64 * 48 * 4);

    let dir = tempfile::tempdir().unwrap();
    for ext in ["png", "jpg", "jpeg", "bmp"] {
        let p = dir.path().join("nested").join(format!("shot.{ext}"));
        encode_and_save_rgba(&p, &rgba, 64, 48).unwrap_or_else(|e| panic!("{ext}: {e}"));
        let decoded = image::open(&p).unwrap_or_else(|e| panic!("open {ext}: {e}"));
        assert_eq!(decoded.width(), 64);
        assert_eq!(decoded.height(), 48);
    }

    // Invalid dimensions / buffer / extension errors are caught cleanly
    assert!(encode_and_save_rgba(&dir.path().join("bad.png"), &rgba, 0, 48).is_err());
    assert!(encode_and_save_rgba(&dir.path().join("bad.png"), &[0u8; 4], 64, 48).is_err());
    assert!(encode_and_save_rgba(&dir.path().join("bad.webp"), &rgba, 64, 48).is_err());

    // GlViewportScene screenshot request state machine
    let scene = GlViewportScene::new();
    assert!(!scene.is_screenshot_pending());
    assert!(scene.take_captured_screenshot().is_none());

    scene.request_screenshot();
    assert!(scene.is_screenshot_pending());
    assert!(scene.take_captured_screenshot().is_none());
}
