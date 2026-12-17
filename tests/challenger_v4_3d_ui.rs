use std::time::{Duration, Instant};

use eframe::egui::{self, Event, Key, Modifiers, PointerButton, Pos2, RawInput, Rect, Vec2};

use pbrbuddy::app::PbrBuddyApp;
use pbrbuddy::camera::CameraPreset;
use pbrbuddy::gl_viewport::{
    build_gl_draw_params_ex, gl_shader_sources_for_version, GlViewportScene,
};
use pbrbuddy::math::Vec3;
use pbrbuddy::mesh::create_primitive;
use pbrbuddy::raycast3d::{
    collect_3d_seam_texels, compute_hit_world_radius, mat4_inverse, ray_intersect_triangle_uv,
    raycast_scene, screen_point_to_ray, RayHit3D,
};
use pbrbuddy::renderer3d::{
    capture_software_screenshot_rgba, compute_viewport_metrics, render_scene_rgba_ex,
};
use pbrbuddy::selection::SelectionRect;
use pbrbuddy::types::{
    BrushTool, Camera3D, ChannelId, ChannelMask, DialogPurpose, DialogResult, EnvironmentPreset,
    LayerKind, LayerStack, MeshData, MeshPrimitive, PaintMaterial, PbrMaps, ProjectionMode, Vertex,
    Viewport3DState, ViewportOptions, WorkspaceLayoutMode,
};

fn make_raw_input(w: f32, h: f32) -> RawInput {
    let mut raw = RawInput::default();
    raw.screen_rect = Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(w, h)));
    raw.focused = true;
    raw.time = Some(0.016);
    raw
}

fn step_frames(
    app: &mut PbrBuddyApp,
    ctx: &egui::Context,
    w: f32,
    h: f32,
    count: usize,
) -> Vec<egui::Shape> {
    let mut shapes = Vec::new();
    for _ in 0..count {
        shapes = app.render_frame_with_input_for_test(ctx, make_raw_input(w, h));
    }
    shapes
}

fn key_press(
    app: &mut PbrBuddyApp,
    ctx: &egui::Context,
    w: f32,
    h: f32,
    key: Key,
    modifiers: Modifiers,
) {
    let mut raw = make_raw_input(w, h);
    raw.modifiers = modifiers;
    raw.events.push(Event::Key {
        key,
        physical_key: None,
        pressed: true,
        repeat: false,
        modifiers,
    });
    let _ = app.render_frame_with_input_for_test(ctx, raw);

    let mut raw_up = make_raw_input(w, h);
    raw_up.modifiers = modifiers;
    raw_up.events.push(Event::Key {
        key,
        physical_key: None,
        pressed: false,
        repeat: false,
        modifiers,
    });
    let _ = app.render_frame_with_input_for_test(ctx, raw_up);
}

fn drag_pointer(
    app: &mut PbrBuddyApp,
    ctx: &egui::Context,
    w: f32,
    h: f32,
    points: &[Pos2],
    modifiers: Modifiers,
) {
    assert!(!points.is_empty());
    let mut p_down = make_raw_input(w, h);
    p_down.modifiers = modifiers;
    p_down.events.push(Event::PointerMoved(points[0]));
    p_down.events.push(Event::PointerButton {
        pos: points[0],
        button: PointerButton::Primary,
        pressed: true,
        modifiers,
    });
    let _ = app.render_frame_with_input_for_test(ctx, p_down);

    for &pt in points.iter().skip(1) {
        let mut p_move = make_raw_input(w, h);
        p_move.modifiers = modifiers;
        p_move.events.push(Event::PointerMoved(pt));
        let _ = app.render_frame_with_input_for_test(ctx, p_move);
    }

    let last = *points.last().unwrap();
    let mut p_up = make_raw_input(w, h);
    p_up.modifiers = modifiers;
    p_up.events.push(Event::PointerButton {
        pos: last,
        button: PointerButton::Primary,
        pressed: false,
        modifiers,
    });
    let _ = app.render_frame_with_input_for_test(ctx, p_up);
}

fn click_pointer(
    app: &mut PbrBuddyApp,
    ctx: &egui::Context,
    w: f32,
    h: f32,
    pos: Pos2,
    modifiers: Modifiers,
) {
    drag_pointer(app, ctx, w, h, &[pos], modifiers);
}

fn hover_pointer(app: &mut PbrBuddyApp, ctx: &egui::Context, w: f32, h: f32, pos: Pos2) {
    let mut raw = make_raw_input(w, h);
    raw.events.push(Event::PointerMoved(pos));
    let _ = app.render_frame_with_input_for_test(ctx, raw);
}

fn canvas_pixel_to_screen_2d(app: &PbrBuddyApp, px: f32, py: f32) -> Pos2 {
    let well = app.last_layout_report().well_2d_rect;
    let tex_w = app.layers.width.max(1) as f32;
    let tex_h = app.layers.height.max(1) as f32;
    let fit_scale = ((well.width() - 24.0) / tex_w)
        .min((well.height() - 48.0) / tex_h)
        .max(0.1);
    let disp_w = (tex_w * fit_scale * app.zoom_2d).max(1.0);
    let disp_h = (tex_h * fit_scale * app.zoom_2d).max(1.0);
    let center = Pos2::new(
        well.center().x + app.pan_2d[0],
        well.center().y + app.pan_2d[1],
    );
    let canvas_min_x = center.x - disp_w * 0.5;
    let canvas_min_y = center.y - disp_h * 0.5;
    Pos2::new(
        canvas_min_x + ((px + 0.5) / tex_w) * disp_w,
        canvas_min_y + ((py + 0.5) / tex_h) * disp_h,
    )
}

fn make_relief_maps(w: u32, h: u32) -> PbrMaps {
    let mut maps = PbrMaps::neutral(w, h);
    for y in 0..h {
        for x in 0..w {
            let i = (y * w + x) as usize;
            let raised = ((x / 8 + y / 8) % 2) == 0;
            maps.diffuse[i * 4] = if raised { 235 } else { 35 };
            maps.diffuse[i * 4 + 1] = if raised { 185 } else { 85 };
            maps.diffuse[i * 4 + 2] = if raised { 65 } else { 215 };
            maps.diffuse[i * 4 + 3] = 255;
            maps.height_map[i] = if raised { 0.96 } else { 0.04 };
            maps.roughness[i] = if raised { 0.30 } else { 0.80 };
            maps.metallic[i] = if raised { 0.25 } else { 0.0 };
            maps.ao[i] = if raised { 1.0 } else { 0.5 };
        }
    }
    maps
}

// ============================================================================
// 1. 3D Raycast & Seam Painting Probes
// ============================================================================

#[test]
fn probe_3d_raycast_degenerate_meshes_and_non_invertible_viewports() {
    // Degenerate / zero-area / NaN / out-of-bounds triangles
    let degenerate_mesh = MeshData {
        name: "Degenerate".to_string(),
        vertices: vec![
            // Coincident triangle (0, 1, 2)
            Vertex {
                position: [0.0, 0.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [0.0, 0.0],
                tangent: [1.0, 0.0, 0.0, 1.0],
            },
            Vertex {
                position: [0.0, 0.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [0.5, 0.0],
                tangent: [1.0, 0.0, 0.0, 1.0],
            },
            Vertex {
                position: [0.0, 0.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [0.0, 0.5],
                tangent: [1.0, 0.0, 0.0, 1.0],
            },
            // Collinear zero-area triangle (3, 4, 5)
            Vertex {
                position: [-1.0, 0.0, 0.0],
                normal: [0.0, 0.0, 0.0],
                uv: [0.0, 0.0],
                tangent: [1.0, 0.0, 0.0, 1.0],
            },
            Vertex {
                position: [0.0, 0.0, 0.0],
                normal: [0.0, 0.0, 0.0],
                uv: [0.5, 0.0],
                tangent: [1.0, 0.0, 0.0, 1.0],
            },
            Vertex {
                position: [1.0, 0.0, 0.0],
                normal: [0.0, 0.0, 0.0],
                uv: [1.0, 0.0],
                tangent: [1.0, 0.0, 0.0, 1.0],
            },
            // Non-finite NaN/Inf triangle (6, 7, 8)
            Vertex {
                position: [f32::NAN, 0.0, 0.0],
                normal: [0.0, f32::INFINITY, 1.0],
                uv: [f32::NAN, 0.0],
                tangent: [1.0, 0.0, 0.0, 1.0],
            },
            Vertex {
                position: [1.0, 0.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [1.0, 0.0],
                tangent: [1.0, 0.0, 0.0, 1.0],
            },
            Vertex {
                position: [0.0, 1.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [0.0, 1.0],
                tangent: [1.0, 0.0, 0.0, 1.0],
            },
            // Valid triangle with zero-area UVs (9, 10, 11)
            Vertex {
                position: [-0.5, -0.5, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [0.25, 0.25],
                tangent: [1.0, 0.0, 0.0, 1.0],
            },
            Vertex {
                position: [0.5, -0.5, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [0.25, 0.25],
                tangent: [1.0, 0.0, 0.0, 1.0],
            },
            Vertex {
                position: [0.0, 0.5, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [0.25, 0.25],
                tangent: [1.0, 0.0, 0.0, 1.0],
            },
        ],
        indices: vec![
            0, 1, 2, // coincident
            3, 4, 5, // collinear
            6, 7, 8, // NaN
            9, 10, 11, // degenerate UV
            0, 1, 9999, // out-of-bounds index
        ],
    };

    // Direct triangle probes
    assert!(ray_intersect_triangle_uv(
        Vec3::new(0.0, 0.0, 2.0),
        Vec3::new(0.0, 0.0, -1.0),
        &degenerate_mesh.vertices[0],
        &degenerate_mesh.vertices[1],
        &degenerate_mesh.vertices[2],
        true,
    )
    .is_none());
    assert!(ray_intersect_triangle_uv(
        Vec3::new(0.0, 0.0, 2.0),
        Vec3::new(0.0, 0.0, -1.0),
        &degenerate_mesh.vertices[3],
        &degenerate_mesh.vertices[4],
        &degenerate_mesh.vertices[5],
        true,
    )
    .is_none());
    assert!(ray_intersect_triangle_uv(
        Vec3::new(0.0, 0.0, 2.0),
        Vec3::new(0.0, 0.0, -1.0),
        &degenerate_mesh.vertices[6],
        &degenerate_mesh.vertices[7],
        &degenerate_mesh.vertices[8],
        true,
    )
    .is_none());

    // Scene raycast against degenerate mesh + NaN/zero rays
    assert!(raycast_scene(
        Vec3::new(0.0, 0.0, 2.0),
        Vec3::ZERO,
        &[degenerate_mesh.clone()],
        1.0
    )
    .is_none());
    assert!(raycast_scene(
        Vec3::new(f32::NAN, 0.0, 2.0),
        Vec3::new(0.0, 0.0, -1.0),
        &[degenerate_mesh.clone()],
        f32::NAN
    )
    .is_none());

    if let Some(hit) = raycast_scene(
        Vec3::new(0.0, 0.0, 2.0),
        Vec3::new(0.0, 0.0, -1.0),
        &[degenerate_mesh.clone()],
        1.0,
    ) {
        assert!(hit.t.is_finite());
        assert!(hit.world_pos.is_finite());
        assert!(hit.world_normal.is_finite());
        assert!(hit.uv[0].is_finite() && hit.uv[1].is_finite());
        let r = compute_hit_world_radius(&degenerate_mesh, hit.tri_index, 8.0, 64, 64, 1.0);
        assert!(r.is_finite() && r > 0.0);
        let samples = collect_3d_seam_texels(&[degenerate_mesh.clone()], &hit, r, 64, 64, 1.0);
        for s in samples {
            assert!(s.norm_dist.is_finite() && s.px < 64 && s.py < 64);
        }
    }

    // Degenerate compute_hit_world_radius & collect_3d_seam_texels inputs
    assert!(compute_hit_world_radius(&degenerate_mesh, 999, f32::NAN, 0, 0, f32::INFINITY).is_finite());
    let bad_hit = RayHit3D {
        mesh_index: 0,
        tri_index: 0,
        t: 1.0,
        world_pos: Vec3::new(f32::NAN, 0.0, 0.0),
        world_normal: Vec3::ZERO,
        uv: [0.0, 0.0],
    };
    assert!(collect_3d_seam_texels(&[degenerate_mesh], &bad_hit, 0.5, 64, 64, 1.0).is_empty());
    let ok_hit = RayHit3D {
        mesh_index: 0,
        tri_index: 0,
        t: 1.0,
        world_pos: Vec3::ZERO,
        world_normal: Vec3::Z,
        uv: [0.5, 0.5],
    };
    assert!(collect_3d_seam_texels(&[], &ok_hit, f32::NAN, 64, 64, 1.0).is_empty());
    assert!(collect_3d_seam_texels(&[], &ok_hit, 0.5, 0, 64, 1.0).is_empty());

    // Zero-size / negative / NaN viewport_rect & singular cameras
    let cam = Camera3D::default();
    for bad_rect in [
        [0.0, 0.0, 0.0, 0.0],
        [10.0, 20.0, 0.0, 400.0],
        [10.0, 20.0, 400.0, 0.0],
        [10.0, 20.0, -100.0, 400.0],
        [f32::NAN, 0.0, 400.0, 400.0],
        [0.0, 0.0, f32::INFINITY, 400.0],
    ] {
        assert!(screen_point_to_ray([50.0, 50.0], bad_rect, &cam, 1.0).is_none());
    }
    assert!(
        screen_point_to_ray([f32::NAN, 50.0], [0.0, 0.0, 400.0, 400.0], &cam, 1.0).is_none()
    );

    let mut singular_cam = Camera3D::default();
    singular_cam.orbit_distance = 0.0; // eye == target -> singular view matrix
    assert!(screen_point_to_ray([200.0, 200.0], [0.0, 0.0, 400.0, 400.0], &singular_cam, 1.0).is_none());

    let mut zero_ortho = Camera3D::default();
    zero_ortho.projection = ProjectionMode::Orthographic;
    zero_ortho.ortho_scale = 0.0;
    assert!(screen_point_to_ray([200.0, 200.0], [0.0, 0.0, 400.0, 400.0], &zero_ortho, 1.0).is_none());

    let mut nan_cam = Camera3D::default();
    nan_cam.orbit_yaw = f32::NAN;
    assert!(screen_point_to_ray([200.0, 200.0], [0.0, 0.0, 400.0, 400.0], &nan_cam, 1.0).is_none());

    let zero_mat = pbrbuddy::math::Mat4 { cols: [[0.0; 4]; 4] };
    assert!(mat4_inverse(&zero_mat).is_none());
}

#[test]
fn probe_ortho_and_perspective_cube_raycast_tiling_and_90deg_seam() {
    let cube = create_primitive(MeshPrimitive::Cube);
    let rect = [0.0, 0.0, 800.0, 600.0];
    let aspect = rect[2] / rect[3];
    let tex_w = 64u32;
    let tex_h = 64u32;

    for proj in [ProjectionMode::Perspective, ProjectionMode::Orthographic] {
        let mut cam = Camera3D::default();
        cam.apply_preset(CameraPreset::Front);
        cam.projection = proj;
        cam.ortho_scale = 2.0;

        for tiling in [1.0f32, 2.0, 4.0] {
            // Center of +Z face: raw uv = (0.5, 0.5) -> wrapped (0.5 * tiling).rem_euclid(1.0)
            let center = [rect[0] + rect[2] * 0.5, rect[1] + rect[3] * 0.5];
            let (ro, rd) =
                screen_point_to_ray(center, rect, &cam, aspect).expect("center screen ray");
            let hit = raycast_scene(ro, rd, std::slice::from_ref(&cube), tiling)
                .expect("cube center hit");
            assert!((hit.world_pos.z - 0.85).abs() < 1e-3);
            assert!(hit.uv[0] >= 0.0 && hit.uv[0] < 1.0);
            assert!(hit.uv[1] >= 0.0 && hit.uv[1] < 1.0);

            // Offset point on +Z face at raw uv = (0.625, 0.375)
            // Find screen projection by offsetting camera target slightly or scanning near center
            let off_hit = raycast_scene(
                Vec3::new(0.85 * 0.25, 0.85 * 0.25, 3.0),
                Vec3::new(0.0, 0.0, -1.0),
                std::slice::from_ref(&cube),
                tiling,
            )
            .expect("offset cube hit");
            let expected_u = (0.625 * tiling).rem_euclid(1.0);
            let expected_v = (0.375 * tiling).rem_euclid(1.0);
            assert!(
                (off_hit.uv[0] - expected_u).abs() < 1e-3
                    && (off_hit.uv[1] - expected_v).abs() < 1e-3,
                "{proj:?} tiling={tiling}: got {:?} expected [{expected_u}, {expected_v}]",
                off_hit.uv
            );

            // 90-degree Cube seam crossing (+Z/+X corner at x=0.835, y=0.0, z=0.85)
            // Test via camera looking at the +Z/+X seam edge from Front-Right angle
            let mut seam_cam = cam.clone();
            seam_cam.orbit_yaw = 0.25;
            seam_cam.orbit_pitch = 0.0;
            // Scan horizontal line across screen center to find hit closest to +Z/+X edge (x ~ 0.85, z ~ 0.85)
            let mut best_seam_hit: Option<RayHit3D> = None;
            let mut best_edge_dist = f32::INFINITY;
            for step in -200..=200 {
                let sx = rect[2] * 0.5 + step as f32;
                let sy = rect[3] * 0.5;
                if let Some((s_ro, s_rd)) = screen_point_to_ray([sx, sy], rect, &seam_cam, aspect) {
                    if let Some(h) = raycast_scene(s_ro, s_rd, std::slice::from_ref(&cube), tiling) {
                        let edge_d = (h.world_pos.x - 0.85).hypot(h.world_pos.z - 0.85);
                        if edge_d < best_edge_dist {
                            best_edge_dist = edge_d;
                            best_seam_hit = Some(h);
                        }
                    }
                }
            }
            let seam_hit = best_seam_hit.expect("should hit near +Z/+X cube seam");
            assert!(
                best_edge_dist < 0.08,
                "{proj:?} tiling={tiling}: closest hit to 90deg edge too far ({best_edge_dist})"
            );
            let world_r = compute_hit_world_radius(
                &cube,
                seam_hit.tri_index,
                14.0,
                tex_w,
                tex_h,
                tiling,
            );
            let samples = collect_3d_seam_texels(
                std::slice::from_ref(&cube),
                &seam_hit,
                world_r,
                tex_w,
                tex_h,
                tiling,
            );
            assert!(!samples.is_empty());
            // Verify both +Z right edge (px near tex_w-1) AND +X left edge (px near 0) receive texels
            let expected_py = ((0.5 * tiling).rem_euclid(1.0) * tex_h as f32).round() as i32
                % tex_h as i32;
            let py_near_center = |py: u32| -> bool {
                let d = (py as i32 - expected_py).abs();
                let wrap_d = d.min(tex_h as i32 - d);
                wrap_d <= 6
            };
            let has_plus_z_edge = samples
                .iter()
                .any(|s| s.px >= tex_w - 3 && py_near_center(s.py));
            let has_plus_x_edge = samples
                .iter()
                .any(|s| s.px <= 2 && py_near_center(s.py));
            assert!(
                has_plus_z_edge && has_plus_x_edge,
                "{proj:?} tiling={tiling}: expected 90-deg seam samples on both faces, got {:?}",
                samples
            );
        }
    }

    // Also verify PbrBuddyApp 3D painting in Ortho & Persp at tiling 1.0, 2.0, 4.0
    for proj in [ProjectionMode::Perspective, ProjectionMode::Orthographic] {
        for tiling in [1.0f32, 2.0, 4.0] {
            let mut app = PbrBuddyApp::new_for_test();
            let mut stack = LayerStack::new_with_base(64, 64, "Base", vec![100u8; 64 * 64 * 4]);
            stack.add_paint_layer("Paint", ChannelMask::all());
            app.layers = stack;
            app.recompute_maps_now();
            app.viewport.mesh_primitive = MeshPrimitive::Cube;
            app.viewport.camera.apply_preset(CameraPreset::Front);
            app.viewport.camera.projection = proj;
            app.viewport.camera.ortho_scale = 2.0;
            app.viewport.tiling = tiling;
            app.paint_3d_enabled = true;
            app.active_tool = BrushTool::PixelHard;
            app.brush_size = 8.0;
            app.brush_opacity = 1.0;
            app.set_fg_color([255, 60, 30, 255]);

            let ctx = egui::Context::default();
            step_frames(&mut app, &ctx, 1280.0, 800.0, 2);
            let well_3d = app.last_layout_report().well_3d_rect;
            let c = well_3d.center();
            let pre = app.layers.layers[1].rgba.clone();
            let painted = app.paint_3d_stroke_screen_segment(
                [c.x - 4.0, c.y],
                [c.x + 4.0, c.y],
                [well_3d.min.x, well_3d.min.y, well_3d.width(), well_3d.height()],
                1.0,
            );
            assert!(painted.is_some(), "{proj:?} tiling={tiling} should paint cube");
            assert_ne!(app.layers.layers[1].rgba, pre);
        }
    }
}

#[test]
fn probe_app_3d_paint_fill_layer_guard_and_paint_layer_ctrl_z_undo() {
    let mut app = PbrBuddyApp::new_for_test();
    let w = 64u32;
    let h = 64u32;
    let mut stack = LayerStack::new_with_base(w, h, "Base", vec![110u8; (w * h * 4) as usize]);
    stack.add_paint_layer("Paint", ChannelMask::all());
    stack.add_fill_layer("Fill", PaintMaterial::default(), ChannelMask::all());
    assert_eq!(stack.selected_layer().unwrap().kind, LayerKind::Fill);
    app.layers = stack;
    app.recompute_maps_now();

    let ctx = egui::Context::default();
    step_frames(&mut app, &ctx, 1280.0, 800.0, 2);
    let well_3d = app.last_layout_report().well_3d_rect;
    let c = well_3d.center();

    app.paint_3d_enabled = true;
    app.edit_mask = false;
    app.active_tool = BrushTool::PixelHard;
    app.brush_size = 10.0;
    app.brush_opacity = 1.0;
    app.set_fg_color([10, 240, 120, 255]);

    let pre_base = app.layers.layers[0].rgba.clone();
    let pre_paint = app.layers.layers[1].rgba.clone();

    // 1. 3D stroke on Fill layer via pointer drag must NOT panic, must inform user, must NOT mutate layers
    drag_pointer(
        &mut app,
        &ctx,
        1280.0,
        800.0,
        &[Pos2::new(c.x - 10.0, c.y), Pos2::new(c.x + 10.0, c.y)],
        Modifiers::NONE,
    );
    assert_eq!(app.layers.layers[0].rgba, pre_base);
    assert_eq!(app.layers.layers[1].rgba, pre_paint);
    assert!(
        app.status_hint.contains("Base or Paint"),
        "expected informative guard status_hint, got: {}",
        app.status_hint
    );

    // Direct call on Fill layer also safely returns None
    assert!(app
        .paint_3d_stroke_screen_segment(
            [c.x, c.y],
            [c.x + 5.0, c.y],
            [well_3d.min.x, well_3d.min.y, well_3d.width(), well_3d.height()],
            1.0,
        )
        .is_none());

    // 2. Switch to Paint layer, paint 3D stroke, verify Ctrl+Z undoes cleanly
    app.layers.selected_index = 1;
    let maps_v_before = app.maps_version();
    drag_pointer(
        &mut app,
        &ctx,
        1280.0,
        800.0,
        &[
            Pos2::new(c.x - 18.0, c.y - 6.0),
            Pos2::new(c.x + 18.0, c.y + 6.0),
        ],
        Modifiers::NONE,
    );
    assert_ne!(app.layers.layers[1].rgba, pre_paint);
    assert!(app.maps_version() > maps_v_before);
    let after_paint = app.layers.layers[1].rgba.clone();

    // Ctrl+Z via egui keyboard event undoes entire 3D stroke in one step
    key_press(&mut app, &ctx, 1280.0, 800.0, Key::Z, Modifiers::CTRL);
    assert_eq!(
        app.layers.layers[1].rgba, pre_paint,
        "Ctrl+Z should cleanly undo 3D paint stroke"
    );

    // Ctrl+Y redoes it cleanly
    key_press(&mut app, &ctx, 1280.0, 800.0, Key::Y, Modifiers::CTRL);
    assert_eq!(app.layers.layers[1].rgba, after_paint);
}

// ============================================================================
// 2. POM Shader & Environment Preset Probes
// ============================================================================

#[test]
fn probe_pom_shaders_grazing_angles_env_preset_and_2d_only_screenshot() {
    // 1. GLSL syntax & uniform completeness across 140, 330 core, 300 es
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
    for (is_es, ver, hdr) in [
        (false, 140, "#version 140\n"),
        (false, 330, "#version 330 core\n"),
        (true, 300, "#version 300 es\nprecision highp float;\n"),
    ] {
        let src = gl_shader_sources_for_version(is_es, ver);
        assert!(src.mesh_vert.starts_with(hdr));
        assert!(src.mesh_frag.starts_with(hdr));
        for u in required_uniforms {
            assert!(
                src.mesh_frag.contains(u),
                "missing {u} in ({is_es}, {ver})"
            );
            // Exactly 1 declaration per uniform
            assert_eq!(
                src.mesh_frag.matches(u).count(),
                1,
                "duplicate uniform {u} in ({is_es}, {ver})"
            );
        }
        assert!(src.mesh_frag.contains("textureLod("));
        assert!(src.mesh_frag.contains("max(view_ts.z, 0.15)"));
        assert!(src.mesh_frag.contains("out vec4 frag_color;"));
        // Balanced braces & parentheses across vert/frag
        for code in [&src.mesh_vert, &src.mesh_frag, &src.wire_vert, &src.wire_frag, &src.blit_vert, &src.blit_frag] {
            let open_b = code.chars().filter(|&c| c == '{').count();
            let close_b = code.chars().filter(|&c| c == '}').count();
            assert_eq!(open_b, close_b, "unbalanced braces in GLSL ({is_es}, {ver})");
            let open_p = code.chars().filter(|&c| c == '(').count();
            let close_p = code.chars().filter(|&c| c == ')').count();
            assert_eq!(open_p, close_p, "unbalanced parens in GLSL ({is_es}, {ver})");
        }
    }

    // Clamping of extreme/NaN POM params in GlDrawParams
    let cube = create_primitive(MeshPrimitive::Cube);
    let sphere = create_primitive(MeshPrimitive::Sphere);
    let metrics = compute_viewport_metrics(800.0, 600.0, 1.0, 1.0);
    let mut extreme_vp = Viewport3DState::default();
    extreme_vp.parallax_enabled = true;
    extreme_vp.parallax_scale = f32::NAN;
    extreme_vp.parallax_steps = 0;
    let clamped_params = build_gl_draw_params_ex(
        std::slice::from_ref(&cube),
        &extreme_vp,
        &ViewportOptions::default(),
        metrics,
        [40, 44, 52],
    );
    assert!(clamped_params.parallax_scale.is_finite());
    assert_eq!(clamped_params.parallax_steps, 4);

    // 2. Grazing-angle camera render with POM enabled on Sphere & Cube in renderer3d
    let maps = make_relief_maps(64, 64);
    let bg = [18, 20, 16];
    for (label, mesh) in [("Cube", &cube), ("Sphere", &sphere)] {
        for (yaw, pitch) in [(1.48f32, 0.05f32), (0.85, 1.42)] {
            for nearest in [false, true] {
                let mut st_off = Viewport3DState::default();
                st_off.camera.orbit_yaw = yaw;
                st_off.camera.orbit_pitch = pitch;
                st_off.nearest_filter = nearest;
                st_off.parallax_enabled = false;

                let mut st_on = st_off.clone();
                st_on.parallax_enabled = true;
                st_on.parallax_scale = 0.14;
                st_on.parallax_steps = 32;

                let img_off = render_scene_rgba_ex(
                    std::slice::from_ref(mesh),
                    &maps,
                    &st_off,
                    &ViewportOptions::default(),
                    &ChannelMask::all(),
                    96,
                    96,
                    bg,
                );
                let img_on = render_scene_rgba_ex(
                    std::slice::from_ref(mesh),
                    &maps,
                    &st_on,
                    &ViewportOptions::default(),
                    &ChannelMask::all(),
                    96,
                    96,
                    bg,
                );
                assert_eq!(img_off.len(), 96 * 96 * 4);
                assert_eq!(img_on.len(), 96 * 96 * 4);
                assert!(img_on.chunks_exact(4).all(|px| px[3] == 255));
                let non_bg_on = img_on
                    .chunks_exact(4)
                    .filter(|px| px[0] != bg[0] || px[1] != bg[1] || px[2] != bg[2])
                    .count();
                assert!(
                    non_bg_on > 200,
                    "{label} grazing ({yaw},{pitch}) rendered only {non_bg_on} mesh pixels"
                );
                assert_ne!(
                    img_off, img_on,
                    "{label} grazing ({yaw},{pitch}) nearest={nearest}: POM enabled should differ from disabled"
                );
            }
        }
    }

    // 3. GodotDefaultSky baseline constants
    let base_spec = EnvironmentPreset::GodotDefaultSky.spec();
    assert!((base_spec.default_ambient_strength - 0.24).abs() < 1e-6);
    assert_eq!(base_spec.sky_top, [0.1221, 0.1746, 0.2623]);
    assert_eq!(base_spec.sky_horizon, [0.3763, 0.3864, 0.4072]);
    assert_eq!(base_spec.ground_bottom, [0.0331, 0.0242, 0.0160]);
    assert_eq!(base_spec.hemi_low, [0.115, 0.112, 0.118]);
    assert_eq!(base_spec.hemi_high, [0.210, 0.245, 0.310]);

    // 4. Viewport2DOnly screenshot fallback from cold start (last_3d_render_size == [0, 0])
    let dir = tempfile::tempdir().expect("tempdir");
    let mut app = PbrBuddyApp::new_for_test();
    app.layout_mode = WorkspaceLayoutMode::Viewport2DOnly;
    let ctx = egui::Context::default();
    step_frames(&mut app, &ctx, 1024.0, 768.0, 2);
    assert_eq!(app.last_layout_report().well_3d_rect.width(), 0.0);

    // F12 in Viewport2DOnly uses software fallback immediately and captures valid non-uniform image
    key_press(&mut app, &ctx, 1024.0, 768.0, Key::F12, Modifiers::NONE);
    let shot_path = dir.path().join("viewport_2d_only_shot.png");
    app.handle_dialog_result(
        DialogResult {
            purpose: DialogPurpose::SaveScreenshot3D,
            outcome: Ok(Some(shot_path.clone())),
        },
        Some(&ctx),
    );
    assert!(shot_path.is_file());
    let file_len = std::fs::metadata(&shot_path).unwrap().len();
    assert!(file_len > 500, "screenshot PNG unexpectedly tiny: {file_len}");
    let decoded = image::open(&shot_path).expect("valid screenshot PNG").to_rgba8();
    assert!(decoded.width() >= 512 && decoded.height() >= 512);
    // Ensure image is not blank solid color
    let first_px = decoded.get_pixel(0, 0).0;
    assert!(
        decoded.pixels().any(|p| p.0 != first_px),
        "Viewport2DOnly screenshot fallback produced blank solid color!"
    );

    // GlViewportScene state machine clean
    let gl_scene = GlViewportScene::new();
    assert!(!gl_scene.is_screenshot_pending());
    let sw_fallback = capture_software_screenshot_rgba(
        &[cube],
        &maps,
        &Viewport3DState::default(),
        &ViewportOptions::default(),
        &ChannelMask::all(),
        64,
        64,
        [40, 44, 52],
    );
    assert_eq!(sw_fallback.len(), 64 * 64 * 4);
}

// ============================================================================
// 3. App Interaction & Layout Edge Cases
// ============================================================================

#[test]
fn probe_arrow_nudge_does_not_rotate_light_and_clone_stamp_alt_click() {
    let mut app = PbrBuddyApp::new_for_test();
    let w = 16u32;
    let h = 16u32;
    let mut base_rgba = vec![30u8; (w * h * 4) as usize];
    for px in base_rgba.chunks_exact_mut(4) {
        px[3] = 255;
    }
    let mut stack = LayerStack::new_with_base(w, h, "Base", base_rgba);
    stack.add_paint_layer("Paint", ChannelMask::all());
    // Unique colors at (5, 5) and (6, 6)
    stack.layers[1].rgba[((5 * w + 5) * 4) as usize..((5 * w + 5) * 4 + 4) as usize]
        .copy_from_slice(&[240, 120, 40, 255]);
    stack.layers[1].rgba[((6 * w + 6) * 4) as usize..((6 * w + 6) * 4 + 4) as usize]
        .copy_from_slice(&[20, 210, 230, 255]);
    app.layers = stack;
    app.recompute_maps_now();

    let ctx = egui::Context::default();
    step_frames(&mut app, &ctx, 1280.0, 800.0, 2);

    // 1. Arrow key nudging an active selection does NOT rotate 3D light azimuth/elevation
    app.active_tool = BrushTool::SelectRect;
    app.selection_2d = Some(SelectionRect {
        x: 5,
        y: 5,
        w: 2,
        h: 2,
    });
    let azim_0 = app.viewport.light_azimuth;
    let elev_0 = app.viewport.light_elevation;

    for (key, mods) in [
        (Key::ArrowRight, Modifiers::NONE),
        (Key::ArrowDown, Modifiers::NONE),
        (Key::ArrowLeft, Modifiers::SHIFT),
        (Key::ArrowUp, Modifiers::SHIFT),
    ] {
        key_press(&mut app, &ctx, 1280.0, 800.0, key, mods);
        assert_eq!(
            app.viewport.light_azimuth, azim_0,
            "{key:?} rotated light_azimuth while nudging selection!"
        );
        assert_eq!(
            app.viewport.light_elevation, elev_0,
            "{key:?} rotated light_elevation while nudging selection!"
        );
    }

    // Also test with non-SelectRect tool while pointer hovers 2D well
    app.active_tool = BrushTool::PixelHard;
    let well_2d_center = app.last_layout_report().well_2d_rect.center();
    hover_pointer(&mut app, &ctx, 1280.0, 800.0, well_2d_center);
    key_press(&mut app, &ctx, 1280.0, 800.0, Key::ArrowRight, Modifiers::NONE);
    assert_eq!(app.viewport.light_azimuth, azim_0);
    assert_eq!(app.viewport.light_elevation, elev_0);

    // Once selection is cleared (Ctrl+D), ArrowRight DOES rotate light_azimuth
    key_press(&mut app, &ctx, 1280.0, 800.0, Key::D, Modifiers::CTRL);
    assert!(app.selection_2d.is_none());
    key_press(&mut app, &ctx, 1280.0, 800.0, Key::ArrowRight, Modifiers::NONE);
    assert_ne!(app.viewport.light_azimuth, azim_0);

    // 2. CloneStamp Alt+Click sets clone_source WITHOUT falling through to Eyedropper overwrite of primary color
    let sentinel_fg = [11, 22, 33, 255];
    app.set_fg_color(sentinel_fg);
    app.active_tool = BrushTool::CloneStamp;
    app.brush_size = 1.0;
    app.brush_opacity = 1.0;
    step_frames(&mut app, &ctx, 1280.0, 800.0, 1);

    let src_pt = canvas_pixel_to_screen_2d(&app, 6.0, 5.0);
    click_pointer(&mut app, &ctx, 1280.0, 800.0, src_pt, Modifiers::ALT);
    assert_eq!(app.clone_source, Some([6.0, 5.0]));
    assert_eq!(
        app.fg_color, sentinel_fg,
        "CloneStamp Alt+Click must NOT fall through to Eyedropper and overwrite primary fg_color!"
    );

    // Also verify in 3x3 tiled mode
    app.viewport_options.tiling_preview_2d = 3;
    app.zoom_2d = 0.35;
    step_frames(&mut app, &ctx, 1280.0, 800.0, 1);
    let tile_src_pt = canvas_pixel_to_screen_2d(&app, -10.0, 5.0); // wraps to x = 6
    assert!(app.last_layout_report().well_2d_rect.contains(tile_src_pt));
    click_pointer(&mut app, &ctx, 1280.0, 800.0, tile_src_pt, Modifiers::ALT);
    assert_eq!(app.clone_source, Some([6.0, 5.0]));
    assert_eq!(app.fg_color, sentinel_fg);
}

#[test]
fn probe_watch_base_image_transient_corrupt_and_zero_byte_recovery() {
    let dir = tempfile::tempdir().expect("tempdir");
    let watched_png = dir.path().join("watched_tile.png");

    let img_init = image::ImageBuffer::from_pixel(8, 8, image::Rgba([180u8, 50, 40, 255]));
    img_init.save(&watched_png).unwrap();

    let mut app = PbrBuddyApp::new_for_test();
    app.import_base_texture_from_path(&watched_png, false)
        .expect("initial import");
    app.watch_base_image_enabled = true;
    let init_rgba = app.layers.layers[0].rgba.clone();

    // 1. Transient 0-byte write (e.g. Photoshop/GIMP truncating file before writing)
    std::thread::sleep(Duration::from_millis(25));
    std::fs::write(&watched_png, b"").unwrap();
    assert!(app.check_watched_base_image_now().is_err());
    assert_eq!((app.layers.width, app.layers.height), (8, 8));
    assert_eq!(app.layers.layers[0].rgba, init_rgba);

    // poll_watched_base_image also survives 0-byte file cleanly without clearing canvas
    let past = Instant::now() + Duration::from_secs(1);
    assert!(!app.poll_watched_base_image(past));
    assert_eq!(app.layers.layers[0].rgba, init_rgba);

    // 2. Transient corrupt header write
    std::thread::sleep(Duration::from_millis(25));
    std::fs::write(&watched_png, b"\x89PNG\r\n\x1a\nCORRUPT_HEADER").unwrap();
    assert!(app.check_watched_base_image_now().is_err());
    assert_eq!(app.layers.layers[0].rgba, init_rgba);

    // 3. Valid 8x8 updated PNG written afterward -> reloads cleanly!
    std::thread::sleep(Duration::from_millis(25));
    let img_v2 = image::ImageBuffer::from_pixel(8, 8, image::Rgba([30u8, 210, 90, 255]));
    img_v2.save(&watched_png).unwrap();
    assert!(app
        .check_watched_base_image_now()
        .expect("reload valid 8x8 PNG after corruption"));
    assert_eq!(&app.layers.layers[0].rgba[0..4], &[30, 210, 90, 255]);
    assert_eq!(&app.cached_maps.diffuse[0..4], &[30, 210, 90, 255]);

    // 4. Another 0-byte transient write followed by resized 16x16 valid PNG -> reloads & resizes cleanly!
    std::thread::sleep(Duration::from_millis(25));
    std::fs::write(&watched_png, b"").unwrap();
    assert!(app.check_watched_base_image_now().is_err());
    assert_eq!((app.layers.width, app.layers.height), (8, 8));

    std::thread::sleep(Duration::from_millis(25));
    let img_v3 = image::ImageBuffer::from_pixel(16, 16, image::Rgba([60u8, 80, 240, 255]));
    img_v3.save(&watched_png).unwrap();
    assert!(app
        .check_watched_base_image_now()
        .expect("reload valid 16x16 PNG"));
    assert_eq!((app.layers.width, app.layers.height), (16, 16));
    assert_eq!(&app.layers.layers[0].rgba[0..4], &[60, 80, 240, 255]);
    assert_eq!(&app.cached_maps.diffuse[0..4], &[60, 80, 240, 255]);
}

#[test]
fn probe_cramped_520x380_layout_does_not_starve_wells() {
    let ctx = egui::Context::default();

    for mode in [
        WorkspaceLayoutMode::SplitHorizontal,
        WorkspaceLayoutMode::SplitVertical,
    ] {
        let mut app = PbrBuddyApp::new_for_test();
        app.layout_mode = mode;
        // Enable optional header controls that appear conditionally to stress-test header height
        app.viewport.parallax_enabled = true;
        app.viewport.auto_rotate = true;
        app.active_tool = BrushTool::CloneStamp;
        app.selection_2d = Some(SelectionRect {
            x: 0,
            y: 0,
            w: 4,
            h: 4,
        });
        app.viewport_options.compare_channel = Some(ChannelId::Normal);

        step_frames(&mut app, &ctx, 520.0, 380.0, 4);
        let rep = app.last_layout_report();
        let eps = 0.5;

        assert!(
            rep.well_3d_rect.width() >= 40.0 && rep.well_3d_rect.height() >= 40.0,
            "{mode:?} at 520x380 starved well_3d_rect: {:?}",
            rep.well_3d_rect
        );
        assert!(
            rep.well_2d_rect.width() >= 40.0 && rep.well_2d_rect.height() >= 40.0,
            "{mode:?} at 520x380 starved well_2d_rect: {:?}",
            rep.well_2d_rect
        );
        assert!(
            rep.well_3d_rect.min.x >= rep.pane_3d_rect.min.x - eps
                && rep.well_3d_rect.max.x <= rep.pane_3d_rect.max.x + eps
                && rep.well_3d_rect.min.y >= rep.pane_3d_rect.min.y - eps
                && rep.well_3d_rect.max.y <= rep.pane_3d_rect.max.y + eps,
            "{mode:?} well_3d_rect {:?} escaped pane_3d_rect {:?}",
            rep.well_3d_rect,
            rep.pane_3d_rect
        );
        assert!(
            rep.well_2d_rect.min.x >= rep.pane_2d_rect.min.x - eps
                && rep.well_2d_rect.max.x <= rep.pane_2d_rect.max.x + eps
                && rep.well_2d_rect.min.y >= rep.pane_2d_rect.min.y - eps
                && rep.well_2d_rect.max.y <= rep.pane_2d_rect.max.y + eps,
            "{mode:?} well_2d_rect {:?} escaped pane_2d_rect {:?}",
            rep.well_2d_rect,
            rep.pane_2d_rect
        );
    }
}
