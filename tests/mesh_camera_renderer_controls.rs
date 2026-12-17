use pbrbuddy::export::export_glb;
use pbrbuddy::mesh::{
    compute_tangents, create_primitive, load_glb_bytes, load_gltf_file, load_obj_file,
    load_obj_from_memory,
};
use pbrbuddy::pbr::{derive_pbr_maps, generate_sample_crate_texture};
use pbrbuddy::renderer3d::render_scene_rgba;
use pbrbuddy::types::{
    ChannelId, ChannelParams, ControlAction, ControlBindings, ImportedScene, KeyBinding, KeyCode,
    LightPreset, MeshData, MeshPrimitive, NavMode, PbrMaps, ProjectionMode, Vertex,
    Viewport3DState,
};

fn count_non_bg(buf: &[u8], bg: [u8; 3]) -> usize {
    buf.chunks_exact(4)
        .filter(|px| px[0] != bg[0] || px[1] != bg[1] || px[2] != bg[2])
        .count()
}

fn sample_crate_maps() -> PbrMaps {
    let tex = generate_sample_crate_texture(32, 32);
    derive_pbr_maps(&tex, 32, 32, &ChannelParams::default())
}

#[test]
fn load_obj_with_mtl_and_external_png_textures_and_multi_mesh() {
    let dir = tempfile::tempdir().unwrap();
    image::RgbaImage::from_pixel(4, 4, image::Rgba([210, 90, 40, 255]))
        .save(dir.path().join("albedo.png"))
        .unwrap();
    image::RgbaImage::from_pixel(4, 4, image::Rgba([128, 128, 255, 255]))
        .save(dir.path().join("bump.png"))
        .unwrap();
    image::RgbaImage::from_pixel(4, 4, image::Rgba([30, 240, 120, 255]))
        .save(dir.path().join("glow.png"))
        .unwrap();

    std::fs::write(
        dir.path().join("prop.mtl"),
        "newmtl PropMat\nmap_Kd albedo.png\nmap_Bump bump.png\nmap_Ke glow.png\n",
    )
    .unwrap();

    let obj_src = "\
mtllib prop.mtl
usemtl PropMat
o MeshA
v -1 -1 0
v 1 -1 0
v 0 1 0
vt 0 0
vt 1 0
vt 0.5 1
f 1/1 2/2 3/3
o MeshB
v 0 0 1
v 1 0 1
v 0 1 1
vt 0 0
vt 1 0
vt 0 1
f 4/1 5/2 6/3
";
    let obj_path = dir.path().join("prop.obj");
    std::fs::write(&obj_path, obj_src).unwrap();

    let scene = load_obj_file(&obj_path).unwrap();
    assert_eq!(scene.meshes.len(), 2);
    assert_eq!(scene.diffuse_texture.as_ref().unwrap().width, 4);
    assert_eq!(
        &scene.diffuse_texture.as_ref().unwrap().rgba[0..4],
        &[210, 90, 40, 255]
    );
    assert!(scene.normal_texture.is_some());
    assert!(scene.emission_texture.is_some());

    let combined = scene.combined_mesh();
    assert_eq!(combined.vertices.len(), 6);
    assert_eq!(combined.indices.len(), 6);
    assert_eq!(combined.indices[3], 3);
}

#[test]
fn load_glb_with_embedded_textures_and_multi_mesh_combined() {
    let dir = tempfile::tempdir().unwrap();
    let glb_path = dir.path().join("asset.glb");
    let maps = sample_crate_maps();
    let meshes = vec![
        create_primitive(MeshPrimitive::Cube),
        create_primitive(MeshPrimitive::Plane),
    ];
    export_glb(&glb_path, &meshes, &maps, true).unwrap();

    let bytes = std::fs::read(&glb_path).unwrap();
    let scene_mem = load_glb_bytes(&bytes).unwrap();
    let scene_file = load_gltf_file(&glb_path).unwrap();
    assert_eq!(scene_mem.meshes.len(), 2);
    assert_eq!(scene_file.meshes.len(), 2);
    assert!(scene_mem.diffuse_texture.is_some());
    assert!(scene_mem.normal_texture.is_some());
    assert!(scene_mem.orm_texture.is_some());
    assert!(scene_mem.emission_texture.is_some());

    let combined = scene_mem.combined_mesh();
    assert_eq!(
        combined.vertices.len(),
        scene_mem.meshes[0].vertices.len() + scene_mem.meshes[1].vertices.len()
    );
    assert_eq!(
        combined.indices.len(),
        scene_mem.meshes[0].indices.len() + scene_mem.meshes[1].indices.len()
    );
}

#[test]
fn missing_uv_normal_and_degenerate_tangent_fallbacks_are_nan_free() {
    // OBJ with neither normals nor UVs
    let obj = b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n";
    let scene = load_obj_from_memory(obj, None, None).unwrap();
    let m = &scene.meshes[0];
    for v in &m.vertices {
        assert_eq!(v.uv, [0.0, 0.0]);
        assert!(v.normal.iter().all(|c| c.is_finite()));
        assert!(v.tangent.iter().all(|c| c.is_finite()));
    }

    // Explicit degenerate UVs -> tangent fallback must still be finite unit orthogonal to normal
    let mut verts = vec![
        Vertex {
            position: [0.0, 0.0, 0.0],
            normal: [0.0, 1.0, 0.0],
            uv: [0.5, 0.5],
            tangent: [f32::NAN; 4],
        },
        Vertex {
            position: [1.0, 0.0, 0.0],
            normal: [0.0, 1.0, 0.0],
            uv: [0.5, 0.5],
            tangent: [0.0; 4],
        },
        Vertex {
            position: [0.0, 0.0, 1.0],
            normal: [0.0, 1.0, 0.0],
            uv: [0.5, 0.5],
            tangent: [0.0; 4],
        },
    ];
    compute_tangents(&mut verts, &[0, 1, 2]);
    for v in &verts {
        assert!(v.tangent.iter().all(|c| c.is_finite()));
        let len = (v.tangent[0].powi(2) + v.tangent[1].powi(2) + v.tangent[2].powi(2)).sqrt();
        assert!((len - 1.0).abs() < 1e-4);
    }

    // Empty ImportedScene combined_mesh stays safe
    let empty_combined = ImportedScene::default().combined_mesh();
    assert!(empty_combined.vertices.is_empty());
    assert!(empty_combined.indices.is_empty());
    let _ = MeshData::default();
}

#[test]
fn perspective_fov_ortho_zoom_lighting_and_solo_change_rendered_output() {
    let maps = sample_crate_maps();
    let cube = create_primitive(MeshPrimitive::Cube);
    let bg = [12, 14, 16];

    // All 5 primitives render non-background pixels
    for prim in [
        MeshPrimitive::Cube,
        MeshPrimitive::Sphere,
        MeshPrimitive::Plane,
        MeshPrimitive::Cylinder,
        MeshPrimitive::Torus,
    ] {
        let m = create_primitive(prim);
        let img = render_scene_rgba(&[m], &maps, &Viewport3DState::default(), 64, 64, bg);
        assert!(count_non_bg(&img, bg) > 100);
    }

    // Perspective narrow FOV covers more pixels than wide FOV
    let mut s_narrow = Viewport3DState::default();
    s_narrow.camera.fov_deg = 25.0;
    let mut s_wide = Viewport3DState::default();
    s_wide.camera.fov_deg = 95.0;
    let cov_narrow = count_non_bg(
        &render_scene_rgba(std::slice::from_ref(&cube), &maps, &s_narrow, 80, 80, bg),
        bg,
    );
    let cov_wide = count_non_bg(
        &render_scene_rgba(std::slice::from_ref(&cube), &maps, &s_wide, 80, 80, bg),
        bg,
    );
    assert!(cov_narrow > cov_wide);

    // Orthographic projection & ortho_scale zoom
    let mut s_ortho_near = Viewport3DState::default();
    s_ortho_near.camera.projection = ProjectionMode::Orthographic;
    s_ortho_near.camera.ortho_scale = 1.0;
    let mut s_ortho_far = s_ortho_near.clone();
    s_ortho_far.camera.ortho_scale = 3.2;
    let cov_o_near = count_non_bg(
        &render_scene_rgba(std::slice::from_ref(&cube), &maps, &s_ortho_near, 80, 80, bg),
        bg,
    );
    let cov_o_far = count_non_bg(
        &render_scene_rgba(std::slice::from_ref(&cube), &maps, &s_ortho_far, 80, 80, bg),
        bg,
    );
    assert!(cov_o_near > cov_o_far);

    // Live lighting rotation & presets change rendered shading
    let sphere = create_primitive(MeshPrimitive::Sphere);
    let lit0 = Viewport3DState::default();
    let mut lit1 = Viewport3DState::default();
    lit1.rotate_light(1.7, -0.8);
    assert_eq!(lit1.light_preset, LightPreset::Custom);
    let img0 = render_scene_rgba(std::slice::from_ref(&sphere), &maps, &lit0, 64, 64, bg);
    let img1 = render_scene_rgba(std::slice::from_ref(&sphere), &maps, &lit1, 64, 64, bg);
    assert_ne!(img0, img1);

    // Channel soloing produces distinct channel inspection buffers
    let mut s_norm = Viewport3DState::default();
    s_norm.solo = ChannelId::Normal;
    let mut s_rough = Viewport3DState::default();
    s_rough.solo = ChannelId::Roughness;
    let img_nrm = render_scene_rgba(std::slice::from_ref(&sphere), &maps, &s_norm, 64, 64, bg);
    let img_rgh = render_scene_rgba(&[sphere], &maps, &s_rough, 64, 64, bg);
    assert_ne!(img0, img_nrm);
    assert_ne!(img_nrm, img_rgh);
}

#[test]
fn orbit_fly_nav_continuity_and_godot_like_fly_movement() {
    let mut vp = Viewport3DState::default();
    vp.camera.orbit_drag(30.0, -20.0);
    vp.camera.pan_drag(10.0, 5.0);
    let eye0 = vp.camera.eye_position();
    let dir0 = vp.camera.forward_dir();

    // Orbit -> Fly preserves eye position and look direction
    vp.camera.toggle_nav_mode();
    assert_eq!(vp.camera.nav_mode, NavMode::Fly);
    assert!((vp.camera.eye_position() - eye0).length() < 1e-4);
    assert!((vp.camera.forward_dir() - dir0).length() < 1e-4);

    // Fly speed adjustment & Godot-like movement
    vp.camera.adjust_fly_speed(3.5);
    let expected_speed = 8.0;
    assert!((vp.camera.fly_speed - expected_speed).abs() < 1e-5);
    vp.camera.fly_step(1.0, 0.0, 0.0, 0.5);
    let delta = vp.camera.eye_position() - eye0;
    assert!((delta.length() - expected_speed * 0.5).abs() < 1e-4);

    // Fly -> Orbit keeps continuity
    let eye1 = vp.camera.eye_position();
    let dir1 = vp.camera.forward_dir();
    vp.camera.toggle_nav_mode();
    assert_eq!(vp.camera.nav_mode, NavMode::Orbit);
    assert!((vp.camera.eye_position() - eye1).length() < 1e-4);
    assert!((vp.camera.forward_dir() - dir1).length() < 1e-4);

    // Ortho zoom changes ortho_scale without modifying orbit_distance
    vp.camera.projection = ProjectionMode::Orthographic;
    let d_before = vp.camera.orbit_distance;
    let s_before = vp.camera.ortho_scale;
    vp.camera.zoom_scroll(1.5);
    assert_eq!(vp.camera.orbit_distance, d_before);
    assert!(vp.camera.ortho_scale < s_before);
}

#[test]
fn control_bindings_rebind_swap_reset_and_json_persistence() {
    let mut ctrl = ControlBindings::default();
    let prev_reset = ctrl.binding_for(ControlAction::ResetCamera);
    let prev_toggle = ctrl.binding_for(ControlAction::ToggleNavMode);
    assert_ne!(prev_reset, prev_toggle);

    // Rebinding ResetCamera to ToggleNavMode's key swaps without leaving a collision
    ctrl.rebind(ControlAction::ResetCamera, prev_toggle);
    assert_eq!(ctrl.binding_for(ControlAction::ResetCamera), prev_toggle);
    assert_eq!(ctrl.binding_for(ControlAction::ToggleNavMode), prev_reset);
    assert_eq!(ctrl.actions_for_key(prev_toggle), vec![ControlAction::ResetCamera]);

    // Persist to JSON in temp dir and reload
    let dir = tempfile::tempdir().unwrap();
    let cfg_path = dir.path().join("pbrbuddy").join("controls.json");
    ctrl.save_to_file(&cfg_path).unwrap();
    let loaded = ControlBindings::load_from_file(&cfg_path).unwrap();
    assert_eq!(loaded, ctrl);

    // Reset restores factory defaults
    ctrl.rebind(ControlAction::Undo, KeyBinding::with_mods(KeyCode::U, true, false, false));
    ctrl.reset_to_defaults();
    assert_eq!(ctrl, ControlBindings::default());
}
