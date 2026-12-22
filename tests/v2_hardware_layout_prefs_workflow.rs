use std::f32::consts::PI;

use eframe::egui::{self, Event, Key, Modifiers, PointerButton, Pos2, RawInput, Rect, Shape, Vec2};
use eframe::App as _;

use pbrbuddy::app::{InspectorTab, PbrBuddyApp};
use pbrbuddy::export::{
    export_blender_py, export_glb, export_godot_tres, export_texture_set, generate_blender_py,
    generate_godot_tres, sanitize_asset_name, ImageExportFormat,
};
use pbrbuddy::gl_viewport::{
    gl_shader_sources_for_version, pack_mesh_buffers, pack_pbr_textures, pack_wireframe_edges,
};
use pbrbuddy::history::UndoHistory;
use pbrbuddy::layout::ViewportLayoutReport;
use pbrbuddy::mesh::{compute_scene_bounds, create_primitive, load_glb_bytes, load_obj_from_memory};
use pbrbuddy::pbr::generate_sample_crate_texture;
use pbrbuddy::preferences::{Preferences, PreferencesSection};
use pbrbuddy::project::{load_project, save_project, PbrProject};
use pbrbuddy::renderer3d::compute_viewport_metrics;
use pbrbuddy::theme::ThemePalette;
use pbrbuddy::types::{
    ChannelMask, ChannelParams, ControlAction, ExportFormat, KeyBinding, KeyCode, LayerKind,
    LayerStack, LightPreset, MeshData, MeshPrimitive, NavMode, PbrMaps, ProjectionMode,
    ResizeFilter, ThemeId, UiScaleMode, Vertex, Viewport3DState, WorkspaceLayoutMode,
};
use pbrbuddy::ui_preferences::render_preferences_modal;

fn make_raw_input(w: f32, h: f32, native_ppp: Option<f32>) -> RawInput {
    let mut raw = RawInput::default();
    raw.screen_rect = Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(w, h)));
    raw.focused = true;
    raw.time = Some(0.016);
    if let Some(ppp) = native_ppp {
        raw.viewports
            .entry(egui::ViewportId::ROOT)
            .or_default()
            .native_pixels_per_point = Some(ppp);
    }
    raw
}

fn step_steady_frames(
    app: &mut PbrBuddyApp,
    ctx: &egui::Context,
    w: f32,
    h: f32,
    native_ppp: Option<f32>,
    count: usize,
) -> Vec<Shape> {
    let mut shapes = Vec::new();
    for _ in 0..count {
        shapes = app.render_frame_with_input_for_test(ctx, make_raw_input(w, h, native_ppp));
    }
    shapes
}

fn assert_rect_finite_non_neg(r: Rect, label: &str) {
    assert!(
        r.min.x.is_finite()
            && r.min.y.is_finite()
            && r.max.x.is_finite()
            && r.max.y.is_finite(),
        "{label} has non-finite coords: {r:?}"
    );
    assert!(
        r.width() >= -1e-4 && r.height() >= -1e-4,
        "{label} has negative size: {r:?}"
    );
}

fn assert_rect_contained(outer: Rect, inner: Rect, label: &str) {
    let eps = 0.5;
    assert!(
        inner.min.x >= outer.min.x - eps
            && inner.min.y >= outer.min.y - eps
            && inner.max.x <= outer.max.x + eps
            && inner.max.y <= outer.max.y + eps,
        "{label} ({inner:?}) escapes outer ({outer:?})"
    );
}

fn assert_no_positive_overlap(a: Rect, b: Rect, label: &str) {
    let inter = a.intersect(b);
    assert!(
        inter.width() <= 0.5 || inter.height() <= 0.5,
        "{label} overlap: a={a:?}, b={b:?}, inter={inter:?}"
    );
}

fn assert_valid_layout_report(rep: &ViewportLayoutReport, mode: WorkspaceLayoutMode) {
    assert_rect_finite_non_neg(rep.window_rect, "window_rect");
    assert_rect_finite_non_neg(rep.left_dock_rect, "left_dock_rect");
    assert_rect_finite_non_neg(rep.right_dock_rect, "right_dock_rect");
    assert_rect_finite_non_neg(rep.center_rect, "center_rect");
    assert_rect_finite_non_neg(rep.pane_3d_rect, "pane_3d_rect");
    assert_rect_finite_non_neg(rep.well_3d_rect, "well_3d_rect");
    assert_rect_finite_non_neg(rep.pane_2d_rect, "pane_2d_rect");
    assert_rect_finite_non_neg(rep.well_2d_rect, "well_2d_rect");

    assert_rect_contained(rep.window_rect, rep.left_dock_rect, "left_dock");
    assert_rect_contained(rep.window_rect, rep.right_dock_rect, "right_dock");
    assert_rect_contained(rep.window_rect, rep.center_rect, "center");

    assert_no_positive_overlap(rep.left_dock_rect, rep.right_dock_rect, "docks");
    assert_no_positive_overlap(rep.left_dock_rect, rep.center_rect, "left_dock vs center");
    assert_no_positive_overlap(rep.right_dock_rect, rep.center_rect, "right_dock vs center");

    let check_hud = |well: Rect, top: Option<Rect>, bot: Option<Rect>, tag: &str| {
        if let Some(tr) = top {
            assert_rect_finite_non_neg(tr, &format!("{tag}_hud_top"));
            assert_rect_contained(well, tr, &format!("{tag}_hud_top"));
        }
        if let Some(br) = bot {
            assert_rect_finite_non_neg(br, &format!("{tag}_hud_bot"));
            assert_rect_contained(well, br, &format!("{tag}_hud_bot"));
        }
        if let (Some(tr), Some(br)) = (top, bot) {
            assert!(
                tr.max.y <= br.min.y + 0.5,
                "{tag} HUD overlap: top={tr:?}, bot={br:?}"
            );
        }
    };

    if mode != WorkspaceLayoutMode::Viewport2DOnly {
        assert_rect_contained(rep.center_rect, rep.pane_3d_rect, "pane_3d");
        assert_rect_contained(rep.pane_3d_rect, rep.well_3d_rect, "well_3d");
        check_hud(rep.well_3d_rect, rep.hud_3d_top_rect, rep.hud_3d_bot_rect, "3d");
    }
    if mode != WorkspaceLayoutMode::Viewport3DOnly {
        assert_rect_contained(rep.center_rect, rep.pane_2d_rect, "pane_2d");
        assert_rect_contained(rep.pane_2d_rect, rep.well_2d_rect, "well_2d");
        check_hud(rep.well_2d_rect, rep.hud_2d_top_rect, rep.hud_2d_bot_rect, "2d");
    }
    if matches!(
        mode,
        WorkspaceLayoutMode::SplitHorizontal | WorkspaceLayoutMode::SplitVertical
    ) {
        assert_no_positive_overlap(rep.pane_3d_rect, rep.pane_2d_rect, "pane_3d vs pane_2d");
    }
}

fn find_text_center(shapes: &[Shape], needle: &str) -> Option<Pos2> {
    fn visit(shape: &Shape, needle: &str) -> Option<Pos2> {
        match shape {
            Shape::Text(ts) => {
                if ts.galley.text().trim() == needle {
                    let size = ts.galley.size();
                    return Some(Pos2::new(
                        ts.pos.x + size.x * 0.5,
                        ts.pos.y + size.y * 0.5,
                    ));
                }
                None
            }
            Shape::Vec(vec) => vec.iter().find_map(|s| visit(s, needle)),
            _ => None,
        }
    }
    shapes.iter().find_map(|s| visit(s, needle))
}

// ============================================================================
// R1: Hardware-Accelerated 3D Viewport, Resolution & Aspect Ratio
// ============================================================================

#[test]
fn r1_hardware_3d_viewport_zero_cpu_rasterization_and_paint_callback() {
    let mut app = PbrBuddyApp::new_for_test();
    assert!(app.uses_hardware_3d_path());
    assert_eq!(app.cpu_3d_rasterize_count(), 0);

    let ctx = egui::Context::default();
    let shapes = step_steady_frames(&mut app, &ctx, 1360.0, 840.0, Some(1.0), 2);
    let rep = app.last_layout_report().clone();
    assert!(rep.hardware_3d_active);
    assert!(rep.well_3d_rect.width() > 50.0 && rep.well_3d_rect.height() > 50.0);

    let has_cb = shapes.iter().any(|s| match s {
        Shape::Callback(cb) => {
            (cb.rect.min.x - rep.well_3d_rect.min.x).abs() < 1e-2
                && (cb.rect.min.y - rep.well_3d_rect.min.y).abs() < 1e-2
                && (cb.rect.width() - rep.well_3d_rect.width()).abs() < 1e-2
                && (cb.rect.height() - rep.well_3d_rect.height()).abs() < 1e-2
        }
        _ => false,
    });
    assert!(has_cb, "expected PaintCallback matching well_3d_rect");
    assert_eq!(app.cpu_3d_rasterize_count(), 0);

    // Camera orbit drag over well_3d_rect (mesh_version & maps_version must not bump)
    let mesh_v0 = app.mesh_version();
    let maps_v0 = app.maps_version();
    let yaw_0 = app.viewport.camera.orbit_yaw;
    let p_start = rep.well_3d_rect.center();
    let p_end = Pos2::new(p_start.x + 40.0, p_start.y - 20.0);

    let mut raw_press = make_raw_input(1360.0, 840.0, Some(1.0));
    raw_press.events.push(Event::PointerMoved(p_start));
    raw_press.events.push(Event::PointerButton {
        pos: p_start,
        button: PointerButton::Primary,
        pressed: true,
        modifiers: Modifiers::NONE,
    });
    let _ = app.render_frame_with_input_for_test(&ctx, raw_press);

    let mut raw_drag = make_raw_input(1360.0, 840.0, Some(1.0));
    raw_drag.events.push(Event::PointerMoved(p_end));
    let _ = app.render_frame_with_input_for_test(&ctx, raw_drag);

    let mut raw_rel = make_raw_input(1360.0, 840.0, Some(1.0));
    raw_rel.events.push(Event::PointerButton {
        pos: p_end,
        button: PointerButton::Primary,
        pressed: false,
        modifiers: Modifiers::NONE,
    });
    let _ = app.render_frame_with_input_for_test(&ctx, raw_rel);

    assert!(
        (app.viewport.camera.orbit_yaw - yaw_0).abs() > 1e-3,
        "orbit drag should rotate camera"
    );
    assert_eq!(app.mesh_version(), mesh_v0);
    assert_eq!(app.maps_version(), maps_v0);
    assert_eq!(app.cpu_3d_rasterize_count(), 0);

    // Fly mode + W key step
    app.viewport.camera.toggle_nav_mode();
    assert_eq!(app.viewport.camera.nav_mode, NavMode::Fly);
    let fly_pos_0 = app.viewport.camera.fly_pos;
    let mut raw_fly = make_raw_input(1360.0, 840.0, Some(1.0));
    raw_fly.events.push(Event::Key {
        key: Key::W,
        physical_key: None,
        pressed: true,
        repeat: false,
        modifiers: Modifiers::NONE,
    });
    let _ = app.render_frame_with_input_for_test(&ctx, raw_fly);
    let mut raw_fly_up = make_raw_input(1360.0, 840.0, Some(1.0));
    raw_fly_up.events.push(Event::Key {
        key: Key::W,
        physical_key: None,
        pressed: false,
        repeat: false,
        modifiers: Modifiers::NONE,
    });
    let _ = app.render_frame_with_input_for_test(&ctx, raw_fly_up);
    assert_ne!(app.viewport.camera.fly_pos, fly_pos_0);
    assert_eq!(app.cpu_3d_rasterize_count(), 0);

    // Spin + light rotation
    app.viewport.auto_rotate = true;
    let fly_yaw_0 = app.viewport.camera.fly_yaw;
    let azim_0 = app.viewport.light_azimuth;
    let mut raw_light = make_raw_input(1360.0, 840.0, Some(1.0));
    raw_light.events.push(Event::Key {
        key: Key::ArrowRight,
        physical_key: None,
        pressed: true,
        repeat: false,
        modifiers: Modifiers::NONE,
    });
    let _ = app.render_frame_with_input_for_test(&ctx, raw_light);
    assert_ne!(app.viewport.camera.fly_yaw, fly_yaw_0);
    assert_ne!(app.viewport.light_azimuth, azim_0);
    assert_eq!(app.maps_version(), maps_v0);
    assert_eq!(app.cpu_3d_rasterize_count(), 0);
    app.viewport.auto_rotate = false;

    // 2D paint stroke increments maps_version while keeping cpu_3d_rasterize_count == 0
    let c2d = rep.well_2d_rect.center();
    let mut raw_p0 = make_raw_input(1360.0, 840.0, Some(1.0));
    raw_p0.events.push(Event::PointerMoved(c2d));
    raw_p0.events.push(Event::PointerButton {
        pos: c2d,
        button: PointerButton::Primary,
        pressed: true,
        modifiers: Modifiers::NONE,
    });
    let _ = app.render_frame_with_input_for_test(&ctx, raw_p0);
    let mut raw_p1 = make_raw_input(1360.0, 840.0, Some(1.0));
    raw_p1.events.push(Event::PointerMoved(Pos2::new(c2d.x + 8.0, c2d.y)));
    let _ = app.render_frame_with_input_for_test(&ctx, raw_p1);
    let mut raw_p2 = make_raw_input(1360.0, 840.0, Some(1.0));
    raw_p2.events.push(Event::PointerButton {
        pos: Pos2::new(c2d.x + 8.0, c2d.y),
        button: PointerButton::Primary,
        pressed: false,
        modifiers: Modifiers::NONE,
    });
    let _ = app.render_frame_with_input_for_test(&ctx, raw_p2);

    assert!(app.maps_version() > maps_v0);
    assert!(app.uses_hardware_3d_path());
    assert_eq!(app.cpu_3d_rasterize_count(), 0);

    // Software fallback activates only when hardware_acceleration == false
    app.preferences.viewport.hardware_acceleration = false;
    let _ = step_steady_frames(&mut app, &ctx, 1360.0, 840.0, Some(1.0), 1);
    assert!(!app.uses_hardware_3d_path());
    assert_eq!(app.cpu_3d_rasterize_count(), 1);
}

#[test]
fn r1_viewport_resolution_aspect_ratio_and_projection_parity() {
    // Direct helper verification across wide, tall, square, PPP, and render_scale
    for (lw, lh) in [(1600.0, 400.0), (400.0, 1200.0), (800.0, 800.0)] {
        for ppp in [1.0, 1.5, 2.0] {
            for rs in [0.5, 1.0, 1.5] {
                let m = compute_viewport_metrics(lw, lh, ppp, rs);
                let exp_w = (lw * ppp * rs).round().max(1.0) as u32;
                let exp_h = (lh * ppp * rs).round().max(1.0) as u32;
                assert_eq!(m.physical_width, exp_w);
                assert_eq!(m.physical_height, exp_h);
                assert!(
                    (m.aspect_ratio - (exp_w as f32 / exp_h as f32)).abs() < 1e-6,
                    "aspect mismatch for {lw}x{lh} ppp={ppp} rs={rs}"
                );
            }
        }
    }

    // End-to-end app viewport metrics + projection matrix parity across window aspect ratios,
    // dynamic resizing, pixels_per_point, and render_scale.
    let mut app = PbrBuddyApp::new_for_test();
    let ctx = egui::Context::default();

    let viewport_cases = [
        (1600.0, 400.0, 1.0, 1.0),
        (400.0, 1200.0, 1.0, 1.0),
        (800.0, 800.0, 1.5, 1.0),
        (1280.0, 720.0, 2.0, 0.5),
        (1440.0, 600.0, 1.5, 1.5),
    ];

    for proj in [ProjectionMode::Perspective, ProjectionMode::Orthographic] {
        app.viewport.camera.projection = proj;
        for (w, h, ppp, rs) in viewport_cases {
            app.preferences.viewport.render_scale = rs;
            let _ = step_steady_frames(&mut app, &ctx, w, h, Some(ppp), 2);
            let rep = app.last_layout_report();
            let params = app.gl_draw_params();

            let exp_pw = (rep.well_3d_rect.width().max(1.0) * ppp * rs)
                .round()
                .max(1.0) as u32;
            let exp_ph = (rep.well_3d_rect.height().max(1.0) * ppp * rs)
                .round()
                .max(1.0) as u32;
            assert_eq!(rep.viewport_3d_metrics.physical_width, exp_pw);
            assert_eq!(rep.viewport_3d_metrics.physical_height, exp_ph);
            assert_eq!(params.metrics, rep.viewport_3d_metrics);
            assert!(
                (params.metrics.aspect_ratio - (exp_pw as f32 / exp_ph as f32)).abs() < 1e-6
            );

            let expected_proj = app.viewport.camera.proj_matrix(params.metrics.aspect_ratio);
            assert_eq!(
                params.proj, expected_proj,
                "{proj:?} proj mismatch at {w}x{h} ppp={ppp} rs={rs}"
            );
        }
    }
}

#[test]
fn r1_gl_buffer_packing_and_shader_sources() {
    let cube = create_primitive(MeshPrimitive::Cube);
    let plane = create_primitive(MeshPrimitive::Plane);
    let nan_mesh = MeshData {
        name: "NanTri".to_string(),
        vertices: vec![
            Vertex {
                position: [f32::NAN, 0.0, 0.0],
                normal: [0.0, f32::INFINITY, 0.0],
                uv: [f32::NEG_INFINITY, 0.5],
                tangent: [f32::NAN, 0.0, 0.0, f32::NAN],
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
        indices: vec![0, 1, 2, 99, 0, 1, 2], // out-of-bounds/trailing dropped cleanly
    };

    let packed = pack_mesh_buffers(&[cube, plane, nan_mesh]);
    assert_eq!(packed.submeshes.len(), 3);
    assert!(!packed.submeshes[0].is_double_sided);
    assert!(packed.submeshes[1].is_double_sided);
    for sm in &packed.submeshes {
        assert_eq!(sm.vertices.len(), sm.vertex_count * 12);
        assert!(sm.vertices.iter().all(|f| f.is_finite()));
        assert_eq!(sm.indices.len() % 3, 0);
        assert_eq!(sm.wire_indices.len() % 2, 0);
    }
    assert_eq!(packed.submeshes[2].indices, vec![0, 1, 2]);

    // Deduplicated undirected wireframe edges ignoring degenerate a == b
    let edges = pack_wireframe_edges(&[0, 1, 2, 2, 1, 3, 0, 0, 1]);
    assert_eq!(edges.len(), 10); // 5 unique edges: (0,1),(1,2),(0,2),(1,3),(2,3)
    for pair in edges.chunks_exact(2) {
        assert!(pair[0] < pair[1]);
    }

    // PBR texture packing (4x2 + 0x0 fallback)
    let mut maps = PbrMaps::neutral(2, 1);
    maps.diffuse = vec![200, 100, 50, 255, 10, 20, 30, 255];
    maps.ao = vec![0.5, 1.0];
    maps.roughness = vec![0.25, 0.75];
    maps.metallic = vec![1.0, 0.0];
    maps.height_map = vec![0.0, 1.0];
    maps.emission = vec![[1.0, 0.5, 0.0], [0.0, 0.0, 0.0]];

    let tex = pack_pbr_textures(&maps);
    assert_eq!((tex.width, tex.height), (2, 1));
    assert_eq!(&tex.diffuse[0..4], &[200, 100, 50, 255]);
    assert_eq!(&tex.normal[0..4], &[128, 128, 255, 255]);
    assert_eq!(&tex.ormh[0..4], &[128, 64, 255, 0]);
    assert_eq!(&tex.emission[0..4], &[255, 128, 0, 255]);

    let empty_tex = pack_pbr_textures(&PbrMaps::neutral(0, 0));
    assert_eq!((empty_tex.width, empty_tex.height), (1, 1));
    assert_eq!(empty_tex.diffuse.len(), 4);

    // Shader sources for GLSL 140, 330 core, and 300 es
    for (is_es, ver, expected_hdr) in [
        (false, 140, "#version 140"),
        (false, 330, "#version 330 core"),
        (true, 300, "#version 300 es"),
    ] {
        let src = gl_shader_sources_for_version(is_es, ver);
        assert!(src.header.starts_with(expected_hdr));
        if is_es {
            assert!(src.header.contains("precision highp float;"));
        }
        assert!(src.mesh_vert.contains("u_mvp"));
        assert!(src.mesh_frag.contains("u_diffuse"));
        assert!(src.mesh_frag.contains("u_ormh"));
        assert!(src.mesh_frag.contains("gl_FrontFacing"));
        assert!(src.wire_vert.contains("u_mvp"));
        assert!(src.blit_frag.contains("u_tex"));
    }
}

// ============================================================================
// R2: Responsive UI Scaling & Resizable Layout
// ============================================================================

#[test]
fn r2_responsive_layout_across_windows_modes_and_scales() {
    let windows = [
        (640.0, 480.0),
        (1920.0, 500.0),
        (700.0, 1200.0),
        (1360.0, 840.0),
    ];
    let modes = [
        WorkspaceLayoutMode::SplitHorizontal,
        WorkspaceLayoutMode::SplitVertical,
        WorkspaceLayoutMode::Viewport3DOnly,
        WorkspaceLayoutMode::Viewport2DOnly,
    ];
    let scales = [
        (UiScaleMode::Auto, 1.0, 1.0),
        (UiScaleMode::Auto, 1.0, 1.25),
        (UiScaleMode::Manual, 0.85, 1.0),
        (UiScaleMode::Manual, 1.25, 1.25),
        (UiScaleMode::Manual, 1.5, 1.0),
    ];

    for &(w, h) in &windows {
        for &mode in &modes {
            for &(scale_mode, manual_scale, native_ppp) in &scales {
                let mut app = PbrBuddyApp::new_for_test();
                let ctx = egui::Context::default();
                let mut prefs = app.preferences.clone();
                prefs.general.layout_mode = mode;
                prefs.ui.scale_mode = scale_mode;
                prefs.ui.manual_scale = manual_scale;
                app.native_pixels_per_point = native_ppp;
                app.apply_preferences(prefs, Some(&ctx));

                let _ = step_steady_frames(&mut app, &ctx, w, h, Some(native_ppp), 2);
                let rep = app.last_layout_report();
                assert_valid_layout_report(rep, mode);

                let expected_ppp = match scale_mode {
                    UiScaleMode::Auto => native_ppp,
                    UiScaleMode::Manual => native_ppp * manual_scale,
                };
                assert!(
                    (rep.effective_ppp - expected_ppp).abs() < 1e-3,
                    "effective_ppp mismatch at {w}x{h} {mode:?} {scale_mode:?}: got {}, exp {expected_ppp}",
                    rep.effective_ppp
                );
            }
        }
    }

    // Verify no infinite repaint / PPP oscillation at native_ppp = 1.25 in Auto and Manual
    for (mode, manual) in [(UiScaleMode::Auto, 1.0), (UiScaleMode::Manual, 1.25)] {
        let mut app = PbrBuddyApp::new_for_test();
        let ctx = egui::Context::default();
        let mut prefs = app.preferences.clone();
        prefs.ui.scale_mode = mode;
        prefs.ui.manual_scale = manual;
        app.apply_preferences(prefs, Some(&ctx));

        let mut ppps = Vec::new();
        for _ in 0..4 {
            let _ = app.render_frame_with_input_for_test(
                &ctx,
                make_raw_input(1200.0, 800.0, Some(1.25)),
            );
            ppps.push(app.last_layout_report().effective_ppp);
        }
        for p in &ppps {
            assert!((p - ppps[0]).abs() < 1e-6, "PPP oscillated: {ppps:?}");
        }
    }
}

#[test]
fn r2_narrow_window_clamping_preserves_saved_dock_widths() {
    let mut app = PbrBuddyApp::new_for_test();
    let ctx = egui::Context::default();
    let mut prefs = app.preferences.clone();
    prefs.general.left_dock_width = 250.0;
    prefs.general.right_dock_width = 380.0;
    app.apply_preferences(prefs, Some(&ctx));

    // Temporarily shrink to narrow 640x480
    let _ = step_steady_frames(&mut app, &ctx, 640.0, 480.0, Some(1.0), 2);
    {
        let rep = app.last_layout_report();
        assert_valid_layout_report(rep, WorkspaceLayoutMode::SplitHorizontal);
        assert!(rep.left_dock_rect.width() < 250.0);
        assert!(rep.right_dock_rect.width() < 380.0);
    }

    // Saved widths must NOT be overwritten by temporary narrow clamping
    assert!((app.preferences.general.left_dock_width - 250.0).abs() < 1e-3);
    assert!((app.preferences.general.right_dock_width - 380.0).abs() < 1e-3);
    assert!((app.left_dock_width - 250.0).abs() < 1e-3);
    assert!((app.right_dock_width - 380.0).abs() < 1e-3);

    // Restoring to a wide window restores full saved dock widths
    let _ = step_steady_frames(&mut app, &ctx, 1440.0, 840.0, Some(1.0), 2);
    let rep_wide = app.last_layout_report();
    assert!((rep_wide.left_dock_rect.width() - 250.0).abs() < 2.0);
    assert!((rep_wide.right_dock_rect.width() - 380.0).abs() < 2.0);
}

// ============================================================================
// R3: Comprehensive 6-Section Preferences & Disk Round-Trip
// ============================================================================

#[test]
fn r3_preferences_six_sections_live_apply_disk_roundtrip_and_migration() {
    let dir = tempfile::tempdir().expect("tempdir");
    let pref_path = dir.path().join("prefs").join("preferences.json");

    let mut prefs = Preferences::default();
    // 1. General
    prefs.general.default_canvas_size = (256, 256);
    prefs.general.default_seamless = false;
    prefs.general.auto_recompute_pbr = false;
    prefs.general.remember_layout = false;
    prefs.general.default_split_ratio = 0.62;
    prefs.general.left_dock_width = 245.0;
    prefs.general.right_dock_width = 365.0;
    prefs.general.layout_mode = WorkspaceLayoutMode::SplitVertical;
    // 2. UiScalingTheme
    prefs.ui.theme = ThemeId::HalflifeAmber;
    prefs.ui.neutral_surround = true;
    prefs.ui.scale_mode = UiScaleMode::Manual;
    prefs.ui.manual_scale = 1.25;
    prefs.ui.show_viewport_hud = false;
    prefs.ui.compact_mode = true;
    // 3. Viewport3D
    prefs.viewport.hardware_acceleration = false;
    prefs.viewport.render_scale = 1.5;
    prefs.viewport.default_nearest_filter = false;
    prefs.viewport.default_projection = ProjectionMode::Orthographic;
    prefs.viewport.default_fov_deg = 72.0;
    prefs.viewport.default_light_preset = LightPreset::IndustrialCool;
    prefs.viewport.default_wireframe = true;
    prefs.viewport.default_fly_speed = 12.0;
    // 4. PaintingTabletUndo
    prefs.painting.tablet.pressure_to_size = false;
    prefs.painting.tablet.min_size_scale = 0.4;
    prefs.painting.tablet.smoothing = 0.55;
    prefs.painting.tablet.curve_gamma = 1.6;
    prefs.painting.default_brush_size = 9.0;
    prefs.painting.default_brush_opacity = 0.65;
    prefs.painting.flood_tolerance = 50;
    prefs.painting.undo_max_steps = 48;
    prefs.painting.show_grid_2d = false;
    // 5. ControlsShortcuts
    prefs.controls.rebind(
        ControlAction::ResetCamera,
        KeyBinding::with_mods(KeyCode::F6, false, true, false),
    );
    // 6. ExportDefaults
    prefs.export.default_format = ExportFormat::Jpg;
    prefs.export.default_godot_prefix = "res://materials/retro".to_string();
    prefs.export.default_asset_name = "industrial_panel".to_string();
    prefs.export.include_pbrb_in_pack = false;
    prefs.export.default_resize_filter = ResizeFilter::Bilinear;

    let mut app = PbrBuddyApp::new_for_test();
    let ctx = egui::Context::default();
    app.apply_preferences(prefs.clone(), Some(&ctx));
    let _ = step_steady_frames(&mut app, &ctx, 1360.0, 840.0, Some(1.0), 2);

    // Live apply assertions across all 6 sections
    assert!(!app.seamless_paint);
    assert!(!app.channel_params.seamless);
    assert_eq!(app.layout_mode, WorkspaceLayoutMode::SplitVertical);
    assert!((app.split_ratio - 0.62).abs() < 1e-5);
    assert!((app.left_dock_width - 245.0).abs() < 1e-3);
    assert!((app.right_dock_width - 365.0).abs() < 1e-3);
    assert_eq!(app.theme, ThemeId::HalflifeAmber);
    assert!(app.neutral_surround);
    assert!((app.last_layout_report().effective_ppp - 1.25).abs() < 1e-3);
    assert!(!app.uses_hardware_3d_path());
    assert!(!app.viewport.nearest_filter);
    assert_eq!(app.viewport.camera.projection, ProjectionMode::Orthographic);
    assert!((app.viewport.camera.fov_deg - 72.0).abs() < 1e-5);
    assert_eq!(app.viewport.light_preset, LightPreset::IndustrialCool);
    assert!(app.viewport.show_wireframe);
    assert!((app.viewport.camera.fly_speed - 12.0).abs() < 1e-5);
    assert!(!app.tablet.pressure_to_size);
    assert!((app.tablet.smoothing - 0.55).abs() < 1e-5);
    assert!((app.brush_size - 9.0).abs() < 1e-5);
    assert!((app.brush_opacity - 0.65).abs() < 1e-5);
    assert_eq!(app.flood_tolerance, 50);
    assert_eq!(app.history.max_steps, 48);
    assert!(!app.show_grid_2d);
    assert_eq!(
        app.controls.binding_for(ControlAction::ResetCamera),
        KeyBinding::with_mods(KeyCode::F6, false, true, false)
    );
    assert_eq!(app.export_format, ImageExportFormat::Jpg);
    assert_eq!(app.godot_res_prefix, "res://materials/retro");
    assert_eq!(app.export_asset_name, "industrial_panel");
    assert_eq!(app.resize_filter, ResizeFilter::Bilinear);

    // Save & reload round-trip (atomic, no leftover .tmp)
    app.save_preferences_to(&pref_path).expect("save prefs");
    let entries: Vec<String> = std::fs::read_dir(pref_path.parent().unwrap())
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(entries, vec!["preferences.json".to_string()]);

    let mut app2 = PbrBuddyApp::new_for_test();
    app2.load_preferences_from(&pref_path, Some(&ctx))
        .expect("load prefs");
    assert_eq!(app2.preferences, prefs);
    assert_eq!(app2.theme, ThemeId::HalflifeAmber);
    assert_eq!(app2.history.max_steps, 48);
    assert_eq!(app2.export_asset_name, "industrial_panel");

    // auto_recompute_pbr == false holds manual recompute until triggered
    app2.channel_params.normal_strength = 4.2;
    let ver_before = app2.maps_version();
    app2.layers.paint_dab(
        16.0,
        16.0,
        pbrbuddy::types::BrushTool::PixelHard,
        &app2.paint_material,
        2.0,
        1.0,
        1.0,
        &app2.tablet,
        None,
        false,
        false,
    );
    let _ = step_steady_frames(&mut app2, &ctx, 1280.0, 800.0, Some(1.0), 1);
    assert_eq!(app2.maps_version(), ver_before);
    app2.recompute_maps_now();
    assert_eq!(app2.maps_version(), ver_before + 1);

    // Partial JSON migration
    let partial_path = dir.path().join("partial.json");
    std::fs::write(
        &partial_path,
        r#"{"ui":{"theme":"CobaltSlate","compact_mode":true},"export":{"default_format":"Bmp"}}"#,
    )
    .unwrap();
    let partial = Preferences::load_from_file(&partial_path).expect("partial load");
    assert_eq!(partial.ui.theme, ThemeId::CobaltSlate);
    assert!(partial.ui.compact_mode);
    assert_eq!(partial.export.default_format, ExportFormat::Bmp);
    assert_eq!(partial.general, Preferences::default().general);
    assert_eq!(partial.viewport, Preferences::default().viewport);

    // Legacy controls.json migration via load_or_default_migrating
    let missing_pref = dir.path().join("nonexistent_prefs.json");
    let legacy_controls_path = dir.path().join("controls.json");
    let mut legacy_controls = pbrbuddy::types::ControlBindings::default();
    legacy_controls.rebind(ControlAction::Undo, KeyBinding::new(KeyCode::F7));
    legacy_controls.save_to_file(&legacy_controls_path).unwrap();
    let migrated = Preferences::load_or_default_migrating(&missing_pref, &legacy_controls_path);
    assert_eq!(
        migrated.controls.binding_for(ControlAction::Undo),
        KeyBinding::new(KeyCode::F7)
    );

    // NaN/Inf sanitization + reset_section + reset_to_defaults
    let mut dirty = prefs.clone();
    dirty.general.default_split_ratio = f32::NAN;
    dirty.ui.manual_scale = f32::INFINITY;
    dirty.viewport.render_scale = f32::NEG_INFINITY;
    dirty.painting.tablet.smoothing = f32::NAN;
    dirty.painting.undo_max_steps = 1;
    dirty.export.default_asset_name = "   ".to_string();
    dirty.sanitize_finite();
    assert!(dirty.general.default_split_ratio.is_finite());
    assert!(dirty.ui.manual_scale.is_finite());
    assert!(dirty.viewport.render_scale.is_finite());
    assert!(dirty.painting.tablet.smoothing.is_finite());
    assert_eq!(dirty.painting.undo_max_steps, 5);
    assert_eq!(dirty.export.default_asset_name, "rust_crate_retro");

    dirty.reset_section(PreferencesSection::ExportDefaults);
    assert_eq!(dirty.export, Preferences::default().export);
    assert_eq!(dirty.ui.theme, ThemeId::HalflifeAmber);

    dirty.reset_to_defaults();
    assert_eq!(dirty, Preferences::default());
}

#[test]
fn r3_preferences_modal_renders_all_six_tabs_cleanly_at_640x480() {
    let ctx = egui::Context::default();
    let mut prefs = Preferences::default();
    let pal = ThemePalette::for_theme(ThemeId::VguiClassic);
    let mut capturing = None;

    for &sec in PreferencesSection::all() {
        let mut active_sec = sec;
        let mut open = true;
        let mut modal_shapes = Vec::new();
        for _ in 0..2 {
            let full = ctx.run(make_raw_input(640.0, 480.0, Some(1.0)), |ctx| {
                let _ = render_preferences_modal(
                    ctx,
                    &mut prefs,
                    &mut active_sec,
                    &mut open,
                    &mut capturing,
                    &pal,
                );
            });
            modal_shapes = full.shapes.into_iter().map(|cs| cs.shape).collect();
        }
        assert!(open);
        assert!(!modal_shapes.is_empty(), "section {sec:?} emitted no shapes");
        assert!(
            find_text_center(&modal_shapes, sec.label()).is_some(),
            "missing label '{}' for {sec:?}",
            sec.label()
        );
    }

    // Integrated inside PbrBuddyApp at 640x480 across all 6 tabs
    let mut app = PbrBuddyApp::new_for_test();
    let app_ctx = egui::Context::default();
    app.show_preferences_modal = true;
    for &sec in PreferencesSection::all() {
        app.preferences_tab = sec;
        let shapes = step_steady_frames(&mut app, &app_ctx, 640.0, 480.0, Some(1.0), 2);
        assert!(!shapes.is_empty());
        assert!(
            find_text_center(&shapes, sec.label()).is_some(),
            "missing app modal label '{}' for {sec:?}",
            sec.label()
        );
    }
}

// ============================================================================
// R4: Workflow Bug Fixes
// ============================================================================

#[test]
fn r4_workflow_fixes_camera_layers_history_mesh_export() {
    // 1. Viewport3DState::rotate_light wraps azimuth into [-PI, PI]
    let mut vp = Viewport3DState::default();
    vp.rotate_light(5.0, 0.0);
    assert!(vp.light_azimuth >= -PI && vp.light_azimuth <= PI);
    vp.rotate_light(-10.0, 0.0);
    assert!(vp.light_azimuth >= -PI && vp.light_azimuth <= PI);

    // 2. PbrProject::sanitize_finite clamps invalid selected_index + atomic save_project
    let dir = tempfile::tempdir().unwrap();
    let proj_path = dir.path().join("atomic.pbrb");
    let tex = generate_sample_crate_texture(8, 8);
    let mut stack = LayerStack::new_with_base(8, 8, "Base", tex);
    let p_idx = stack.add_paint_layer("Paint", ChannelMask::all());
    stack.selected_index = 999;

    let mut proj = PbrProject::new("test_proj", 8, 8, stack);
    proj.sanitize_finite();
    assert_eq!(proj.layers.selected_index, 1);

    let mut empty_proj = PbrProject::new("empty", 8, 8, LayerStack::default());
    empty_proj.layers.selected_index = 42;
    empty_proj.sanitize_finite();
    assert_eq!(empty_proj.layers.selected_index, 0);

    save_project(&proj_path, &proj).unwrap();
    let dir_files: Vec<String> = std::fs::read_dir(dir.path())
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    assert!(!dir_files.iter().any(|n| n.ends_with(".tmp")));
    let loaded = load_project(&proj_path).unwrap();
    assert_eq!(loaded.layers.selected_index, 1);

    // 3. LayerStack: rename_layer, duplicate_layer, clear_paint_layer, merge_down
    let mut ls = proj.layers.clone();
    assert!(!ls.rename_layer(p_idx, "   "));
    assert!(ls.rename_layer(p_idx, "  Scratch  "));
    assert_eq!(ls.layers[p_idx].name, "Scratch");

    ls.layers[p_idx].rgba[0..4].copy_from_slice(&[255, 10, 20, 255]);
    let dup_idx = ls.duplicate_layer(p_idx).expect("duplicate");
    assert_eq!(dup_idx, p_idx + 1);
    assert_eq!(ls.layers[dup_idx].name, "Scratch Copy");
    assert_ne!(ls.layers[dup_idx].id, ls.layers[p_idx].id);
    assert_eq!(ls.selected_index, dup_idx);

    assert!(!ls.clear_paint_layer(0)); // Base cannot be cleared
    assert!(ls.clear_paint_layer(dup_idx));
    assert!(ls.layers[dup_idx].rgba.iter().all(|&b| b == 0));

    ls.layers[dup_idx].rgba[0..4].copy_from_slice(&[50, 120, 200, 255]);
    assert!(ls.merge_down(dup_idx));
    assert_eq!(ls.layers.len(), 2);
    assert_eq!(&ls.layers[p_idx].rgba[0..4], &[50, 120, 200, 255]);
    assert!(!ls.merge_down(0)); // Cannot merge index 0

    // 4. UndoHistory::set_max_steps trims oldest snapshots
    let mut hist = UndoHistory::new(10);
    for i in 0..5 {
        ls.layers[0].name = format!("Step{i}");
        hist.push_snapshot(&ls);
    }
    hist.set_max_steps(2);
    assert_eq!(hist.undo_stack.len(), 2);
    assert_eq!(hist.undo_stack[0].layers[0].name, "Step3");
    assert_eq!(hist.undo_stack[1].layers[0].name, "Step4");

    // 5. mesh::compute_scene_bounds, Camera3D::frame_bounds, and OBJ NaN vertex sanitization
    let nan_obj = b"\
v NaN 0 0
v 10 0 0
v 0 20 0
vn NaN inf 1
vt NaN 0.5
vt 1 0
vt 0 1
f 1/1/1 2/2/1 3/3/1
";
    let scene = load_obj_from_memory(nan_obj, None, None).unwrap();
    for v in &scene.meshes[0].vertices {
        assert!(v.position.iter().all(|f| f.is_finite()));
        assert!(v.normal.iter().all(|f| f.is_finite()));
        assert!(v.uv.iter().all(|f| f.is_finite()));
        assert!(v.tangent.iter().all(|f| f.is_finite()));
    }
    let (bmin, bmax) = compute_scene_bounds(&scene.meshes).expect("scene bounds");
    let mut cam = pbrbuddy::types::Camera3D::default();
    cam.frame_bounds(bmin, bmax);
    let expected_center = (bmin + bmax) * 0.5;
    assert!((cam.target - expected_center).length() < 1e-4);
    assert!(cam.orbit_distance > 10.0);

    cam.nav_mode = NavMode::Fly;
    cam.frame_bounds(bmin, bmax);
    assert!((cam.target - expected_center).length() < 1e-4);

    // 6. export_glb triangle index validation
    let maps = ls.composite(&ChannelParams::default());
    let mut too_few = create_primitive(MeshPrimitive::Plane);
    too_few.indices = vec![0, 1];
    assert!(export_glb(&dir.path().join("bad.glb"), &[too_few], &maps, true).is_err());

    let mut trailing = create_primitive(MeshPrimitive::Plane);
    trailing.indices = vec![0, 1, 2, 0, 2]; // 5 indices -> truncated to 3
    let valid_glb_path = dir.path().join("trimmed.glb");
    export_glb(&valid_glb_path, &[trailing], &maps, true).unwrap();
    let glb_scene = load_glb_bytes(&std::fs::read(&valid_glb_path).unwrap()).unwrap();
    assert_eq!(glb_scene.meshes[0].indices.len(), 3);
}

#[test]
fn r4_app_workflow_retro_filters_edit_mask_reset_paint_and_export_stem() {
    // 1. Empty Paint Layer 1 does not block Retro Filter non-diffuse PBR map updates
    let mut app = PbrBuddyApp::new_for_test();
    assert_eq!(app.layers.layers[1].kind, LayerKind::Paint);
    assert!(app.layers.layers[1].rgba.iter().all(|&b| b == 0));
    let base_normal = app.cached_maps.normal.clone();
    let base_height = app.cached_maps.height_map.clone();
    app.retro_filters.pixelizer_enabled = true;
    app.retro_filters.pixel_size = 16;
    app.recompute_maps_now();
    assert_ne!(app.cached_maps.normal, base_normal);
    assert_ne!(app.cached_maps.height_map, base_height);

    // 2. edit_mask resets on Undo (Ctrl+Z) and on switching/deleting to a maskless layer
    let ctx = egui::Context::default();
    let idx = app.layers.selected_index;
    app.history.push_snapshot(&app.layers);
    app.layers.add_mask(idx, 255);
    app.edit_mask = true;

    let mut raw_undo = make_raw_input(1280.0, 800.0, Some(1.0));
    raw_undo.modifiers = Modifiers::CTRL;
    raw_undo.events.push(Event::Key {
        key: Key::Z,
        physical_key: None,
        pressed: true,
        repeat: false,
        modifiers: Modifiers::CTRL,
    });
    let _ = app.render_frame_with_input_for_test(&ctx, raw_undo);
    assert!(!app.edit_mask, "Ctrl+Z undo removing mask must reset edit_mask");

    // Re-add mask on layer 1, enable edit_mask, then switch to Base layer via Layers tab UI
    app.layers.add_mask(idx, 200);
    app.edit_mask = true;
    app.inspector_tab = InspectorTab::Layers;
    let shapes = step_steady_frames(&mut app, &ctx, 1280.0, 800.0, Some(1.0), 1);
    let base_pos = find_text_center(&shapes, "crate_base.png").expect("base layer label");
    let mut raw_click_base = make_raw_input(1280.0, 800.0, Some(1.0));
    raw_click_base.events.push(Event::PointerMoved(base_pos));
    raw_click_base.events.push(Event::PointerButton {
        pos: base_pos,
        button: PointerButton::Primary,
        pressed: true,
        modifiers: Modifiers::NONE,
    });
    let _ = app.render_frame_with_input_for_test(&ctx, raw_click_base);
    let mut raw_rel_base = make_raw_input(1280.0, 800.0, Some(1.0));
    raw_rel_base.events.push(Event::PointerButton {
        pos: base_pos,
        button: PointerButton::Primary,
        pressed: false,
        modifiers: Modifiers::NONE,
    });
    let _ = app.render_frame_with_input_for_test(&ctx, raw_rel_base);
    assert_eq!(app.layers.selected_index, 0);
    assert!(!app.edit_mask, "switching to maskless layer must reset edit_mask");

    // Select masked layer 1 and delete it via UI "Del" button -> edit_mask resets
    app.layers.selected_index = 1;
    app.edit_mask = true;
    let shapes2 = step_steady_frames(&mut app, &ctx, 1280.0, 800.0, Some(1.0), 1);
    let del_pos = find_text_center(&shapes2, "Del").expect("Del button");
    let mut raw_del = make_raw_input(1280.0, 800.0, Some(1.0));
    raw_del.events.push(Event::PointerMoved(del_pos));
    raw_del.events.push(Event::PointerButton {
        pos: del_pos,
        button: PointerButton::Primary,
        pressed: true,
        modifiers: Modifiers::NONE,
    });
    let _ = app.render_frame_with_input_for_test(&ctx, raw_del);
    let mut raw_del_rel = make_raw_input(1280.0, 800.0, Some(1.0));
    raw_del_rel.events.push(Event::PointerButton {
        pos: del_pos,
        button: PointerButton::Primary,
        pressed: false,
        modifiers: Modifiers::NONE,
    });
    let _ = app.render_frame_with_input_for_test(&ctx, raw_del_rel);
    assert_eq!(app.layers.layers.len(), 1);
    assert!(!app.edit_mask, "deleting masked layer must reset edit_mask");

    // 3. export::sanitize_asset_name matches exported file stems & Godot/Blender references
    let dir = tempfile::tempdir().unwrap();
    let raw_name = "My Crate.v1";
    let stem = sanitize_asset_name(raw_name);
    assert_eq!(stem, "My_Crate_v1");
    assert_eq!(sanitize_asset_name("../bad/name"), "bad_name");
    assert_eq!(sanitize_asset_name("   "), "texture");

    let paths = export_texture_set(dir.path(), raw_name, &app.cached_maps, ImageExportFormat::Png)
        .expect("export texture set");
    assert_eq!(
        paths.diffuse.file_name().and_then(|s| s.to_str()),
        Some("My_Crate_v1_diffuse.png")
    );
    let tres_text = generate_godot_tres(
        raw_name,
        &app.cached_maps,
        &app.channel_params,
        ImageExportFormat::Png,
        true,
        "res://textures",
    );
    assert!(tres_text.contains("res://textures/My_Crate_v1_diffuse.png"));
    let py_text = generate_blender_py(
        raw_name,
        &app.channel_params,
        ImageExportFormat::Png,
        true,
    );
    assert!(py_text.contains("My_Crate_v1_diffuse.png"));

    export_godot_tres(
        &dir.path().join(format!("{stem}.tres")),
        raw_name,
        &app.cached_maps,
        &app.channel_params,
        ImageExportFormat::Png,
        true,
        "res://textures",
    )
    .unwrap();
    export_blender_py(
        &dir.path().join(format!("{stem}_material.py")),
        raw_name,
        &app.channel_params,
        ImageExportFormat::Png,
        true,
    )
    .unwrap();
    assert!(dir.path().join("My_Crate_v1.tres").exists());
    assert!(dir.path().join("My_Crate_v1_material.py").exists());
}

#[test]
fn r4_app_2d_uv_overlay_1_0_edges_pixel_alignment_and_alpha_isolation() {
    let mut app = PbrBuddyApp::new_for_test();
    let ctx = egui::Context::default();
    app.layout_mode = WorkspaceLayoutMode::Viewport2DOnly;
    app.viewport.mesh_primitive = MeshPrimitive::Plane;
    app.meshes = vec![create_primitive(MeshPrimitive::Plane)];
    app.show_uv_2d = true;
    app.show_grid_2d = false;

    let shapes = step_steady_frames(&mut app, &ctx, 1280.0, 800.0, Some(1.0), 2);
    let well = app.last_layout_report().well_2d_rect;
    let tex_w = app.layers.width as f32;
    let tex_h = app.layers.height as f32;
    let fit_scale = ((well.width() - 24.0) / tex_w)
        .min((well.height() - 48.0) / tex_h)
        .max(0.1);
    let disp_w = tex_w * fit_scale * app.zoom_2d;
    let disp_h = tex_h * fit_scale * app.zoom_2d;
    let canvas_min = Pos2::new(well.center().x - disp_w * 0.5, well.center().y - disp_h * 0.5);
    let canvas_max = Pos2::new(canvas_min.x + disp_w, canvas_min.y + disp_h);

    // Verify Plane UV 1.0 boundary edges are preserved (not collapsed to 0.0)
    let mut reached_max_x = false;
    let mut reached_max_y = false;
    fn scan_uv_segments(shape: &Shape, cmax: Pos2, rx: &mut bool, ry: &mut bool) {
        match shape {
            Shape::LineSegment { points, .. } => {
                for p in points {
                    if (p.x - cmax.x).abs() < 1.5 {
                        *rx = true;
                    }
                    if (p.y - cmax.y).abs() < 1.5 {
                        *ry = true;
                    }
                }
            }
            Shape::Vec(v) => {
                for s in v {
                    scan_uv_segments(s, cmax, rx, ry);
                }
            }
            _ => {}
        }
    }
    for s in &shapes {
        scan_uv_segments(s, canvas_max, &mut reached_max_x, &mut reached_max_y);
    }
    assert!(reached_max_x, "UV overlay u=1.0 edge collapsed");
    assert!(reached_max_y, "UV overlay v=1.0 edge collapsed");

    // 2. Click inside pixel (10.7, 12.8) with PixelHard size 1 & non-square selected_alpha=2:
    // must paint pixel (10, 12) at full alpha 255 (no half-pixel shift, no alpha-stamp bleed)
    app.active_tool = pbrbuddy::types::BrushTool::PixelHard;
    app.brush_size = 1.0;
    app.brush_opacity = 1.0;
    app.selected_alpha = 2;
    let click_pos = Pos2::new(
        canvas_min.x + (10.7 / tex_w) * disp_w,
        canvas_min.y + (12.8 / tex_h) * disp_h,
    );

    let mut raw_press = make_raw_input(1280.0, 800.0, Some(1.0));
    raw_press.events.push(Event::PointerMoved(click_pos));
    raw_press.events.push(Event::PointerButton {
        pos: click_pos,
        button: PointerButton::Primary,
        pressed: true,
        modifiers: Modifiers::NONE,
    });
    let _ = app.render_frame_with_input_for_test(&ctx, raw_press);
    let mut raw_rel = make_raw_input(1280.0, 800.0, Some(1.0));
    raw_rel.events.push(Event::PointerButton {
        pos: click_pos,
        button: PointerButton::Primary,
        pressed: false,
        modifiers: Modifiers::NONE,
    });
    let _ = app.render_frame_with_input_for_test(&ctx, raw_rel);

    let p_idx = app.layers.selected_index;
    let w_usize = app.layers.width as usize;
    let px_10_12 = app.layers.layers[p_idx].rgba[(12 * w_usize + 10) * 4 + 3];
    let px_11_13 = app.layers.layers[p_idx].rgba[(13 * w_usize + 11) * 4 + 3];
    assert_eq!(px_10_12, 255, "PixelHard must paint floored pixel (10,12) at full opacity");
    assert_eq!(px_11_13, 0, "PixelHard must not half-pixel round to (11,13)");

    // 3. Stationary drag with low-opacity Soft brush does not double-stamp
    app.active_tool = pbrbuddy::types::BrushTool::Soft;
    app.brush_size = 5.0;
    app.brush_opacity = 0.25;
    let soft_pos = Pos2::new(
        canvas_min.x + (32.5 / tex_w) * disp_w,
        canvas_min.y + (32.5 / tex_h) * disp_h,
    );
    let mut s_press = make_raw_input(1280.0, 800.0, Some(1.0));
    s_press.events.push(Event::PointerMoved(soft_pos));
    s_press.events.push(Event::PointerButton {
        pos: soft_pos,
        button: PointerButton::Primary,
        pressed: true,
        modifiers: Modifiers::NONE,
    });
    let _ = app.render_frame_with_input_for_test(&ctx, s_press);
    let alpha_after_press = app.layers.layers[p_idx].rgba[(32 * w_usize + 32) * 4 + 3];
    assert!(alpha_after_press > 0 && alpha_after_press < 255);

    for _ in 0..2 {
        let mut s_hold = make_raw_input(1280.0, 800.0, Some(1.0));
        s_hold.events.push(Event::PointerMoved(soft_pos));
        let _ = app.render_frame_with_input_for_test(&ctx, s_hold);
    }
    let alpha_after_hold = app.layers.layers[p_idx].rgba[(32 * w_usize + 32) * 4 + 3];
    assert_eq!(
        alpha_after_press, alpha_after_hold,
        "stationary drag must not double-stamp low-opacity brush"
    );
    let mut s_rel = make_raw_input(1280.0, 800.0, Some(1.0));
    s_rel.events.push(Event::PointerButton {
        pos: soft_pos,
        button: PointerButton::Primary,
        pressed: false,
        modifiers: Modifiers::NONE,
    });
    let _ = app.render_frame_with_input_for_test(&ctx, s_rel);
}

#[test]
fn r3_preferences_auto_persist_layout_and_on_exit_respects_remember_layout() {
    let dir = tempfile::tempdir().expect("tempdir");
    let pref_path = dir.path().join("prefs_persist.json");

    let mut app = PbrBuddyApp::new_for_test();
    app.set_preferences_path_for_test(Some(pref_path.clone()));
    assert!(app.preferences.general.remember_layout);

    let ctx = egui::Context::default();
    let shapes = step_steady_frames(&mut app, &ctx, 1360.0, 840.0, Some(1.0), 2);
    let combo_h_pos = find_text_center(&shapes, "Split H").expect("Layout combo showing Split H");
    for pressed in [true, false] {
        let mut raw = make_raw_input(1360.0, 840.0, Some(1.0));
        raw.events.push(Event::PointerMoved(combo_h_pos));
        raw.events.push(Event::PointerButton {
            pos: combo_h_pos,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        });
        let _ = app.render_frame_with_input_for_test(&ctx, raw);
    }
    let shapes_v_popup = step_steady_frames(&mut app, &ctx, 1360.0, 840.0, Some(1.0), 1);
    let split_v_pos = find_text_center(&shapes_v_popup, "Split V").expect("Split V layout option");

    let mut click_v = make_raw_input(1360.0, 840.0, Some(1.0));
    click_v.events.push(Event::PointerMoved(split_v_pos));
    click_v.events.push(Event::PointerButton {
        pos: split_v_pos,
        button: PointerButton::Primary,
        pressed: true,
        modifiers: Modifiers::NONE,
    });
    let _ = app.render_frame_with_input_for_test(&ctx, click_v);
    let mut rel_v = make_raw_input(1360.0, 840.0, Some(1.0));
    rel_v.events.push(Event::PointerButton {
        pos: split_v_pos,
        button: PointerButton::Primary,
        pressed: false,
        modifiers: Modifiers::NONE,
    });
    let _ = app.render_frame_with_input_for_test(&ctx, rel_v);

    assert_eq!(app.layout_mode, WorkspaceLayoutMode::SplitVertical);
    let loaded_after_click =
        Preferences::load_from_file(&pref_path).expect("persisted prefs on layout switch");
    assert_eq!(
        loaded_after_click.general.layout_mode,
        WorkspaceLayoutMode::SplitVertical
    );

    // on_exit(None) persists live dock/split layout when remember_layout == true
    app.left_dock_width = 270.0;
    app.right_dock_width = 390.0;
    app.split_ratio = 0.61;
    app.on_exit(None);

    let loaded_on_exit = Preferences::load_from_file(&pref_path).expect("load after on_exit");
    assert_eq!(
        loaded_on_exit.general.layout_mode,
        WorkspaceLayoutMode::SplitVertical
    );
    assert!((loaded_on_exit.general.left_dock_width - 270.0).abs() < 1e-3);
    assert!((loaded_on_exit.general.right_dock_width - 390.0).abs() < 1e-3);
    assert!((loaded_on_exit.general.default_split_ratio - 0.61).abs() < 1e-3);

    // When remember_layout == false, neither switching layout nor on_exit(None) overwrites saved disk layout
    app.preferences.general.remember_layout = false;
    app.save_preferences_to(&pref_path)
        .expect("save with remember_layout=false");

    let shapes2 = step_steady_frames(&mut app, &ctx, 1360.0, 840.0, Some(1.0), 1);
    let combo_pos = find_text_center(&shapes2, "Split V").expect("Layout combo showing Split V");
    for pressed in [true, false] {
        let mut raw = make_raw_input(1360.0, 840.0, Some(1.0));
        raw.events.push(Event::PointerMoved(combo_pos));
        raw.events.push(Event::PointerButton {
            pos: combo_pos,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        });
        let _ = app.render_frame_with_input_for_test(&ctx, raw);
    }
    let shapes_popup = step_steady_frames(&mut app, &ctx, 1360.0, 840.0, Some(1.0), 1);
    let split_h_pos = find_text_center(&shapes_popup, "Split H").expect("Split H layout option");
    let mut click_h = make_raw_input(1360.0, 840.0, Some(1.0));
    click_h.events.push(Event::PointerMoved(split_h_pos));
    click_h.events.push(Event::PointerButton {
        pos: split_h_pos,
        button: PointerButton::Primary,
        pressed: true,
        modifiers: Modifiers::NONE,
    });
    let _ = app.render_frame_with_input_for_test(&ctx, click_h);
    let mut rel_h = make_raw_input(1360.0, 840.0, Some(1.0));
    rel_h.events.push(Event::PointerButton {
        pos: split_h_pos,
        button: PointerButton::Primary,
        pressed: false,
        modifiers: Modifiers::NONE,
    });
    let _ = app.render_frame_with_input_for_test(&ctx, rel_h);
    assert_eq!(app.layout_mode, WorkspaceLayoutMode::SplitHorizontal);

    app.left_dock_width = 180.0;
    app.on_exit(None);

    let loaded_preserved =
        Preferences::load_from_file(&pref_path).expect("load with remember_layout=false");
    assert_eq!(
        loaded_preserved.general.layout_mode,
        WorkspaceLayoutMode::SplitVertical
    );
    assert!((loaded_preserved.general.left_dock_width - 270.0).abs() < 1e-3);
}
