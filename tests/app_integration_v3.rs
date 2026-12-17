use std::collections::BTreeSet;
use std::fs;
use std::path::PathBuf;

use eframe::egui::{self, Event, Modifiers, PointerButton, Pos2, RawInput, Rect, Shape, Vec2};

use pbrbuddy::app::{build_brush_preview_geometry, InspectorTab, PbrBuddyApp};
use pbrbuddy::camera::CameraPreset;
use pbrbuddy::export::{
    export_blender_py_with_options, export_glb_with_options, export_godot_tres_with_options,
    export_texture_set_with_options, generate_blender_py_with_mask, generate_godot_tres_with_mask,
    ImageExportFormat,
};
use pbrbuddy::filters::apply_extended_filters;
use pbrbuddy::mesh::validate_mesh_uvs;
use pbrbuddy::palette::PaletteLibrary;
use pbrbuddy::types::{
    BlendMode, BrushAlpha, BrushOptions, BrushTool, ChannelId, ChannelMask, ChannelParams,
    DialogPurpose, DialogResult, ExportOptions, ExportTargetKind, ExtendedFilterOptions,
    ImportedScene, LayerKind, LayerStack, MeshPrimitive, PaintMaterial, PalettePreset,
    PbrGeneratorOptions, ResizeFilter,
};
use pbrbuddy::ui_export::{DialogRunner, ExportUiState};

fn temp_dir(name: &str) -> PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!(
        "pbrbuddy_v3_{}_{}_{}",
        name,
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = fs::create_dir_all(&p);
    p
}

fn make_raw_input(w: f32, h: f32) -> RawInput {
    let mut raw = RawInput::default();
    raw.screen_rect = Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(w, h)));
    raw.focused = true;
    raw.time = Some(0.016);
    raw
}

fn collect_shape_texts(shapes: &[Shape]) -> Vec<(String, Rect)> {
    let mut out = Vec::new();
    fn visit(s: &Shape, out: &mut Vec<(String, Rect)>) {
        match s {
            Shape::Text(ts) => {
                out.push((ts.galley.text().to_string(), ts.visual_bounding_rect()));
            }
            Shape::Vec(v) => {
                for inner in v {
                    visit(inner, out);
                }
            }
            _ => {}
        }
    }
    for s in shapes {
        visit(s, &mut out);
    }
    out
}

fn find_text_rect(shapes: &[Shape], exact: &str) -> Option<Rect> {
    collect_shape_texts(shapes)
        .into_iter()
        .find(|(t, _)| t.trim() == exact)
        .map(|(_, r)| r)
}

fn click_pos(app: &mut PbrBuddyApp, ctx: &egui::Context, w: f32, h: f32, pos: Pos2) -> Vec<Shape> {
    let mut r1 = make_raw_input(w, h);
    r1.events.push(Event::PointerMoved(pos));
    r1.events.push(Event::PointerButton {
        pos,
        button: PointerButton::Primary,
        pressed: true,
        modifiers: Modifiers::NONE,
    });
    let _ = app.render_frame_with_input_for_test(ctx, r1);

    let mut r2 = make_raw_input(w, h);
    r2.events.push(Event::PointerMoved(pos));
    r2.events.push(Event::PointerButton {
        pos,
        button: PointerButton::Primary,
        pressed: false,
        modifiers: Modifiers::NONE,
    });
    let _ = app.render_frame_with_input_for_test(ctx, r2);
    app.render_frame_with_input_for_test(ctx, make_raw_input(w, h))
}

#[test]
fn brush_preview_geometry_covers_all_tools_symmetry_and_wrap() {
    let opts = BrushOptions::default();

    // 1. PixelHard 1px zoomed-in footprint cell
    let g_px = build_brush_preview_geometry(
        [10.7, 12.2],
        BrushTool::PixelHard,
        1.0,
        1.0,
        8.0,
        64,
        64,
        false,
        &opts,
        None,
        None,
        None,
        [255, 0, 0, 255],
        None,
        16,
        0.0,
    );
    assert_eq!(g_px.footprint_cells, vec![[10, 12]]);
    assert!(g_px.soft_inner_radius.is_none());
    assert_eq!(g_px.points.len(), 1);
    assert!(!g_px.points[0].is_mirror);

    // 2. Soft brush hardness inner ring
    let g_soft = build_brush_preview_geometry(
        [20.0, 20.0],
        BrushTool::Soft,
        10.0,
        0.4,
        2.0,
        64,
        64,
        false,
        &opts,
        None,
        None,
        None,
        [255, 255, 255, 255],
        None,
        16,
        0.0,
    );
    let inner = g_soft.soft_inner_radius.expect("Soft brush should have inner ring");
    assert!(inner > 0.0 && inner < g_soft.radius_px + 0.5);

    // 3. AlphaStamp quad & rotation (follow_stroke)
    let mut alpha_opts = BrushOptions {
        follow_stroke: true,
        alpha_rotation_deg: 45.0,
        ..Default::default()
    };
    let g_alpha = build_brush_preview_geometry(
        [32.0, 32.0],
        BrushTool::AlphaStamp,
        8.0,
        1.0,
        4.0,
        64,
        64,
        false,
        &alpha_opts,
        None,
        None,
        None,
        [10, 200, 30, 255],
        None,
        16,
        0.5,
    );
    assert!(g_alpha.alpha_quad.is_some());
    assert!((g_alpha.alpha_rotation_rad - (45.0f32.to_radians() + 0.5)).abs() < 1e-4);

    // 4. Eyedropper swatch & FloodFill tolerance badge & Smudge vector
    let g_eye = build_brush_preview_geometry(
        [5.0, 5.0],
        BrushTool::Eyedropper,
        1.0,
        1.0,
        2.0,
        64,
        64,
        false,
        &opts,
        None,
        None,
        None,
        [0, 0, 0, 255],
        Some([12, 34, 56, 255]),
        16,
        0.0,
    );
    assert_eq!(g_eye.sampled_color, Some([12, 34, 56, 255]));

    let g_fill = build_brush_preview_geometry(
        [5.0, 5.0],
        BrushTool::FloodFill,
        1.0,
        1.0,
        2.0,
        64,
        64,
        false,
        &opts,
        None,
        None,
        None,
        [0, 0, 0, 255],
        None,
        28,
        0.0,
    );
    assert_eq!(g_fill.fill_tolerance_badge, Some(28));

    let g_smudge = build_brush_preview_geometry(
        [18.0, 22.0],
        BrushTool::Smudge,
        6.0,
        1.0,
        2.0,
        64,
        64,
        false,
        &opts,
        None,
        None,
        Some([10.0, 14.0]),
        [255, 255, 255, 255],
        None,
        16,
        0.0,
    );
    assert!(g_smudge.smudge_vector.is_some());

    // 5. Live shape preview (Ellipse / Gradient / Line / Rect)
    alpha_opts.shape_filled = true;
    let g_ell = build_brush_preview_geometry(
        [40.0, 44.0],
        BrushTool::Ellipse,
        4.0,
        1.0,
        2.0,
        64,
        64,
        false,
        &alpha_opts,
        Some([10.0, 12.0]),
        Some([40.0, 44.0]),
        None,
        [255, 255, 255, 255],
        None,
        16,
        0.0,
    );
    assert_eq!(g_ell.shape_preview, Some([10.5, 12.5, 40.5, 44.5]));
    assert!(g_ell.shape_filled);

    // 6. Symmetry X + Y + Radial
    let sym_opts = BrushOptions {
        symmetry_x: true,
        symmetry_y: true,
        symmetry_radial: 4,
        ..Default::default()
    };
    let g_sym = build_brush_preview_geometry(
        [12.0, 14.0],
        BrushTool::PixelHard,
        3.0,
        1.0,
        2.0,
        64,
        64,
        false,
        &sym_opts,
        None,
        None,
        None,
        [255, 255, 255, 255],
        None,
        16,
        0.0,
    );
    assert!(g_sym.points.len() >= 4);
    assert!(!g_sym.points[0].is_mirror);
    assert!(g_sym.points[1..].iter().all(|p| p.is_mirror));

    // 7. Seamless wrap-around ghosts across canvas boundaries
    let g_wrap = build_brush_preview_geometry(
        [1.0, 1.0],
        BrushTool::Soft,
        10.0,
        1.0,
        2.0,
        64,
        64,
        true,
        &opts,
        None,
        None,
        None,
        [255, 255, 255, 255],
        None,
        16,
        0.0,
    );
    assert!(
        g_wrap.wrap_ghost_centers.len() >= 3,
        "Expected horizontal, vertical, and diagonal wrap ghosts near (1,1); got {:?}",
        g_wrap.wrap_ghost_centers
    );
}

#[test]
fn app_painting_ellipse_smudge_gradient_symmetry_lock_alpha_and_tile_undo() {
    let mut app = PbrBuddyApp::new_for_test();
    assert!(app.autosave_dir.is_none());
    assert_eq!(app.palette_library.active_palette().name, "MS Paint (Classic 28)");

    // Select Paint Layer 1
    let paint_idx = app
        .layers
        .layers
        .iter()
        .position(|l| l.kind == LayerKind::Paint)
        .unwrap();
    app.layers.selected_index = paint_idx;
    let paint_id = app.layers.layers[paint_idx].id;

    let before_rgba = app.layers.layers[paint_idx].rgba.clone();

    // 1. Ellipse stroke + tile patch undo/redo
    app.active_tool = BrushTool::Ellipse;
    app.brush_options.shape_filled = true;
    app.set_fg_color([240, 30, 40, 255]);
    app.handle_2d_press(20.0, 20.0, 1.0);
    app.handle_2d_drag(36.0, 36.0, 1.0);
    app.handle_2d_release(1.0);
    assert!(app.dirty_project);
    let after_ellipse = app.layers.layers[paint_idx].rgba.clone();
    assert_ne!(after_ellipse, before_rgba);
    assert_eq!(app.history.undo_stack.len(), 1);

    app.undo();
    assert_eq!(app.layers.layers[paint_idx].rgba, before_rgba);
    app.redo();
    assert_eq!(app.layers.layers[paint_idx].rgba, after_ellipse);

    // 2. Lock Alpha preserves transparent pixels while recoloring opaque ellipse pixels
    app.set_layer_alpha_locked(paint_id, true);
    assert!(app.is_selected_layer_alpha_locked());
    app.active_tool = BrushTool::PixelHard;
    app.brush_size = 5.0;
    app.set_fg_color([10, 220, 250, 255]);
    // Outside ellipse (2, 2) is transparent -> must remain alpha=0
    app.handle_2d_press(2.0, 2.0, 1.0);
    app.handle_2d_release(1.0);
    let p_out = (2 * app.layers.width as usize + 2) * 4;
    assert_eq!(app.layers.layers[paint_idx].rgba[p_out + 3], 0);
    // Inside ellipse (28, 28) is opaque -> recolored
    app.handle_2d_press(28.0, 28.0, 1.0);
    app.handle_2d_release(1.0);
    let p_in = (28 * app.layers.width as usize + 28) * 4;
    assert_eq!(app.layers.layers[paint_idx].rgba[p_in + 2], 250);
    app.set_layer_alpha_locked(paint_id, false);

    // 3. Symmetry X paints mirrored side and undoes both sides cleanly
    let pre_sym = app.layers.layers[paint_idx].rgba.clone();
    app.brush_options.symmetry_x = true;
    app.brush_size = 1.0;
    app.set_fg_color([255, 255, 0, 255]);
    app.handle_2d_press(8.0, 8.0, 1.0);
    app.handle_2d_release(1.0);
    let w = app.layers.width as usize;
    let left_p = (8 * w + 8) * 4;
    let right_x = w - 1 - 8;
    let right_p = (8 * w + right_x) * 4;
    assert_eq!(app.layers.layers[paint_idx].rgba[left_p + 1], 255);
    assert_eq!(app.layers.layers[paint_idx].rgba[right_p + 1], 255);
    app.undo();
    assert_eq!(app.layers.layers[paint_idx].rgba, pre_sym);
    app.brush_options.symmetry_x = false;

    // 4. Smudge drags color from painted pixel into adjacent transparent/different pixel
    app.active_tool = BrushTool::Smudge;
    app.brush_size = 6.0;
    app.brush_opacity = 0.9;
    let pre_smudge = app.layers.layers[paint_idx].rgba.clone();
    app.handle_2d_press(28.0, 28.0, 1.0);
    app.handle_2d_drag(42.0, 28.0, 1.0);
    app.handle_2d_release(1.0);
    assert_ne!(app.layers.layers[paint_idx].rgba, pre_smudge);
    app.undo();
    assert_eq!(app.layers.layers[paint_idx].rgba, pre_smudge);

    // 5. Gradient fills canvas and undoes cleanly
    app.active_tool = BrushTool::Gradient;
    app.set_fg_color([255, 0, 0, 255]);
    app.bg_color = [0, 0, 255, 255];
    app.brush_opacity = 1.0;
    app.handle_2d_press(0.0, 0.0, 1.0);
    app.handle_2d_drag((w - 1) as f32, 0.0, 1.0);
    app.handle_2d_release(1.0);
    assert_ne!(app.layers.layers[paint_idx].rgba, pre_smudge);
    assert!(app.layers.layers[paint_idx].rgba[0] > 200);
    assert!(app.layers.layers[paint_idx].rgba[(w - 1) * 4 + 2] > 200);
    app.undo();
    assert_eq!(app.layers.layers[paint_idx].rgba, pre_smudge);
}

#[test]
fn layer_operations_masks_blend_modes_and_rename_clear_bugfix() {
    let mut app = PbrBuddyApp::new_for_test();
    app.inspector_tab = InspectorTab::Layers;
    let ctx = egui::Context::default();

    // Render Layers tab, click "Rename", verify Apply/Cancel appears
    let shapes1 = app.render_frame_with_input_for_test(&ctx, make_raw_input(1280.0, 800.0));
    let rename_rect = find_text_rect(&shapes1, "Rename").expect("Rename button must exist");
    let shapes2 = click_pos(&mut app, &ctx, 1280.0, 800.0, rename_rect.center());
    assert!(
        find_text_rect(&shapes2, "Apply").is_some(),
        "Apply button should appear while renaming"
    );

    // Now click the base layer row ("crate_base.png") -> selection changes & rename mode clears!
    let base_rect = find_text_rect(&shapes2, "crate_base.png").expect("crate_base.png row must exist");
    let shapes3 = click_pos(&mut app, &ctx, 1280.0, 800.0, base_rect.center());
    assert_eq!(app.layers.selected_index, 0);
    assert!(
        find_text_rect(&shapes3, "Apply").is_none(),
        "Bugfix: renaming_layer_idx must clear when selected layer changes"
    );

    // Verify new blend modes (Screen, Darken, Lighten), solo/show_all, mask ops, flatten
    let mut base_px = Vec::with_capacity(8 * 8 * 4);
    let mut top_px = Vec::with_capacity(8 * 8 * 4);
    for _ in 0..64 {
        base_px.extend_from_slice(&[100, 100, 100, 255]);
        top_px.extend_from_slice(&[150, 150, 150, 255]);
    }
    let mut stack = LayerStack::new_with_base(8, 8, "Base", base_px);
    let idx = stack.add_paint_layer("Top", ChannelMask::all());
    stack.layers[idx].rgba = top_px;
    stack.set_blend_mode(idx, BlendMode::Screen);
    let screen_maps = stack.composite_ex(&ChannelParams::default(), &PbrGeneratorOptions::default(), &ChannelMask::all());
    assert!(screen_maps.diffuse[0] > 150);

    stack.set_blend_mode(idx, BlendMode::Darken);
    let darken_maps = stack.composite_ex(&ChannelParams::default(), &PbrGeneratorOptions::default(), &ChannelMask::all());
    assert_eq!(darken_maps.diffuse[0], 100);

    stack.set_blend_mode(idx, BlendMode::Lighten);
    let lighten_maps = stack.composite_ex(&ChannelParams::default(), &PbrGeneratorOptions::default(), &ChannelMask::all());
    assert_eq!(lighten_maps.diffuse[0], 150);

    stack.add_mask(idx, 255);
    stack.invert_mask(idx);
    assert_eq!(stack.layers[idx].mask.as_ref().unwrap()[0], 0);
    stack.clear_mask(idx, 200);
    assert_eq!(stack.layers[idx].mask.as_ref().unwrap()[0], 200);
    stack.fill_mask_from_luma(idx);
    assert_eq!(stack.layers[idx].mask.as_ref().unwrap()[0], 150);

    stack.solo_layer(0);
    assert!(stack.layers[0].visible);
    assert!(!stack.layers[1].visible);
    stack.show_all_layers();
    assert!(stack.layers[1].visible);
    assert!(stack.flatten_visible(&ChannelParams::default()));
    assert_eq!(stack.layers.len(), 1);
}

#[test]
fn extended_filters_palette_sync_project_roundtrip_recent_and_autosave() {
    let dir = temp_dir("proj_roundtrip");
    let proj_path = dir.join("crate_v3.pbrb");
    let autosave_dir = dir.join("autosave");
    fs::create_dir_all(&autosave_dir).unwrap();

    let mut app = PbrBuddyApp::new_for_test();
    app.set_autosave_dir_for_test(Some(autosave_dir.clone()));

    // Verify ExtendedFilters + Palette dither sync
    let second_pal_id = app.palette_library.palettes[1].id.clone();
    assert!(app.palette_library.select_palette(&second_pal_id)); // switch away from MS Paint 28
    app.extended_filters.use_active_palette_for_dither = true;
    app.extended_filters.hsl_enabled = true;
    app.extended_filters.hue_deg = 30.0;
    app.sync_dither_palette_from_library();
    assert!(matches!(app.retro_filters.palette, PalettePreset::Custom(_)));

    // Verify apply_extended_filters changes diffuse when active
    let mut base_app = PbrBuddyApp::new_for_test();
    base_app.recompute_maps_now();
    app.recompute_maps_now();
    assert_ne!(app.cached_maps.diffuse, base_app.cached_maps.diffuse);

    // Customize M2/M3/M4 options & lock alpha
    app.pbr_options.ao_radius = 4;
    app.material_channels.emission = false;
    app.export_options.flip_normal_y_dx = true;
    let paint_id = app.layers.layers[1].id;
    app.set_layer_alpha_locked(paint_id, true);

    // Autosave trigger (dirty + interval)
    app.preferences.general.autosave_interval_secs = 0; // disabled check
    assert!(!app.maybe_run_autosave().unwrap());
    app.preferences.general.autosave_interval_secs = 1;
    // Save project clears dirty & pushes recent projects
    app.save_project_to_path(&proj_path).unwrap();
    assert!(!app.dirty_project);
    assert_eq!(app.preferences.general.recent_projects.first(), Some(&proj_path));

    // Reload into fresh app
    let mut app2 = PbrBuddyApp::new_for_test();
    app2.load_project_from_path(&proj_path, None).unwrap();
    assert_eq!(app2.palette_library.active_palette_id, second_pal_id);
    assert_eq!(app2.pbr_options.ao_radius, 4);
    assert!(!app2.material_channels.emission);
    assert!(app2.extended_filters.hsl_enabled);
    assert!((app2.extended_filters.hue_deg - 30.0).abs() < 1e-4);
    assert!(app2.export_options.flip_normal_y_dx);
    assert_eq!(app2.locked_alpha_layer_ids, BTreeSet::from([paint_id]));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn channel_mask_disabled_hud_export_and_dialog_runner() {
    let mut app = PbrBuddyApp::new_for_test();
    app.material_channels.normal = false;
    app.set_solo(ChannelId::Normal);
    app.recompute_maps_now();

    // Disabled normal map should be neutral [0, 0, 1] across entire map
    for n in &app.cached_maps.normal {
        assert!((n[0]).abs() < 1e-4 && (n[1]).abs() < 1e-4 && (n[2] - 1.0).abs() < 1e-4);
    }

    // 2D/3D HUD shows [DISABLED] badge
    let ctx = egui::Context::default();
    let shapes = app.render_frame_with_input_for_test(&ctx, make_raw_input(1280.0, 800.0));
    let texts = collect_shape_texts(&shapes);
    assert!(
        texts.iter().any(|(t, _)| t.contains("[DISABLED]")),
        "Soloing a disabled channel should show [DISABLED] in HUD"
    );

    // Export outputs respect ChannelMask
    let dir = temp_dir("export_mask");
    let report = export_texture_set_with_options(
        &dir,
        "crate_masked",
        &app.cached_maps,
        ImageExportFormat::Png,
        &app.material_channels,
        &ExportOptions::default(),
    )
    .unwrap();
    assert!(!report.skipped_channels.is_empty());
    let tres = generate_godot_tres_with_mask(
        "crate_masked",
        &app.channel_params,
        ImageExportFormat::Png,
        true,
        "res://tex",
        &app.material_channels,
        &ExportOptions::default(),
    );
    assert!(!tres.contains("normal_enabled = true"));
    let py = generate_blender_py_with_mask(
        "crate_masked",
        &app.channel_params,
        ImageExportFormat::Png,
        true,
        &app.material_channels,
        &ExportOptions::default(),
    );
    assert!(!py.contains("_normal.png"));
    let _ = export_godot_tres_with_options(
        &dir.join("crate_masked.tres"),
        "crate_masked",
        &app.channel_params,
        ImageExportFormat::Png,
        true,
        "res://tex",
        &app.material_channels,
        &ExportOptions::default(),
    )
    .unwrap();
    let _ = export_blender_py_with_options(
        &dir.join("crate_masked.py"),
        "crate_masked",
        &app.channel_params,
        ImageExportFormat::Png,
        true,
        &app.material_channels,
        &ExportOptions::default(),
    )
    .unwrap();

    // DialogRunner idle state + PbrBuddyApp async DialogResult completion wiring
    let mut runner = DialogRunner::new();
    assert!(!runner.is_busy());
    assert!(runner.poll().is_none());
    let _ui_state = ExportUiState::new(Some(&dir));
    app.handle_dialog_result(
        DialogResult {
            purpose: DialogPurpose::SaveProjectAs,
            outcome: Ok(Some(dir.join("dialog_saved.pbrb"))),
        },
        None,
    );
    assert!(dir.join("dialog_saved.pbrb").exists());
    assert!(!app.dirty_project);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn camera_presets_turntable_mesh_uv_audit_and_all_tabs_ui_smoke() {
    let mut app = PbrBuddyApp::new_for_test();
    for preset in CameraPreset::ALL {
        app.viewport.camera.apply_preset(preset);
    }
    let yaw_before = app.viewport.camera.orbit_yaw;
    app.viewport.camera.step_turntable(0.5, app.viewport_options.auto_rotate_speed);
    assert!((app.viewport.camera.orbit_yaw - yaw_before).abs() > 0.1);

    // UV validation clean on default primitive
    let cube = pbrbuddy::mesh::create_primitive(MeshPrimitive::Cube);
    let scene = ImportedScene {
        meshes: vec![cube],
        ..Default::default()
    };
    assert!(validate_mesh_uvs(&scene).is_empty());

    // Extended filters function smoke check
    let mut ext = ExtendedFilterOptions::default();
    ext.hsl_enabled = true;
    ext.hue_deg = 25.0;
    let out = apply_extended_filters(&app.cached_maps.diffuse, app.layers.width, app.layers.height, &ext, true);
    assert_ne!(out, app.cached_maps.diffuse);
    let _ = PaletteLibrary::default();
    let _ = PaintMaterial::default();
    let _ = ResizeFilter::Nearest;

    // UI smoke across all 4 InspectorTabs at 1280x800 and 640x480
    let ctx = egui::Context::default();
    for (w, h) in [(1280.0, 800.0), (640.0, 480.0)] {
        for tab in [
            InspectorTab::PbrGen,
            InspectorTab::Layers,
            InspectorTab::RetroFilter,
            InspectorTab::Export,
        ] {
            app.inspector_tab = tab;
            for _ in 0..2 {
                let shapes = app.render_frame_with_input_for_test(&ctx, make_raw_input(w, h));
                assert!(!shapes.is_empty());
            }
            let r = app.last_layout_report();
            assert!(r.window_rect.width() >= w - 1.0);
        }
    }
}

#[test]
fn export_glb_rejects_all_disabled_channels_consistently() {
    let app = PbrBuddyApp::new_for_test();
    let dir = temp_dir("glb_all_off");
    let all_off = ChannelMask {
        diffuse: false,
        height: false,
        normal: false,
        roughness: false,
        metallic: false,
        ao: false,
        emission: false,
    };

    // Single-channel masks (e.g. Height-only, Metallic-only) must still produce valid GLB
    let only_metallic = ChannelMask {
        metallic: true,
        ..all_off
    };
    let ok_glb = dir.join("only_metallic.glb");
    export_glb_with_options(
        &ok_glb,
        &app.meshes,
        &app.cached_maps,
        false,
        &only_metallic,
        &ExportOptions::default(),
    )
    .expect("single-channel Metallic GLB should succeed");
    let bytes = fs::read(&ok_glb).unwrap();
    let parsed = gltf::Gltf::from_slice(&bytes).expect("valid GLB");
    assert_eq!(parsed.document.materials().count(), 1);

    // All 7 channels disabled must return Err consistently with TextureSet / Godot .tres / Blender .py
    let glb_path = dir.join("all_disabled.glb");
    let res = export_glb_with_options(
        &glb_path,
        &app.meshes,
        &app.cached_maps,
        false,
        &all_off,
        &ExportOptions::default(),
    );
    assert!(
        res.is_err(),
        "export_glb_with_options must reject all-disabled ChannelMask, got {res:?}"
    );
    assert!(!glb_path.exists());

    let mut ui_state = ExportUiState::new(Some(&dir));
    let ui_res = ui_state.execute_export(
        ExportTargetKind::Glb,
        &dir,
        "all_disabled_ui",
        &app.cached_maps,
        &app.channel_params,
        &app.meshes,
        ImageExportFormat::Png,
        false,
        "res://",
        &all_off,
        &ExportOptions::default(),
        None,
    );
    assert!(
        ui_res.is_err(),
        "ExportUiState::execute_export(Glb) must fail when all channels are disabled"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn flood_fill_and_gradient_noop_preserve_redo_stack() {
    let mut app = PbrBuddyApp::new_for_test();
    let paint_idx = app
        .layers
        .layers
        .iter()
        .position(|l| l.kind == LayerKind::Paint)
        .unwrap();
    app.layers.selected_index = paint_idx;

    // Seed an entry on redo_stack
    app.active_tool = BrushTool::PixelHard;
    app.set_fg_color([220, 40, 40, 255]);
    app.handle_2d_press(10.0, 10.0, 1.0);
    app.handle_2d_release(1.0);
    app.undo();
    assert_eq!(app.history.redo_stack.len(), 1);
    assert_eq!(app.history.undo_stack.len(), 0);

    // 1. FloodFill no-op: Paint layer starts [0,0,0,0]; filling with [0,0,0,0] matches target
    app.active_tool = BrushTool::FloodFill;
    app.set_fg_color([0, 0, 0, 0]);
    app.handle_2d_press(12.0, 12.0, 1.0);
    assert_eq!(app.history.undo_stack.len(), 0);
    assert_eq!(
        app.history.redo_stack.len(),
        1,
        "FloodFill no-op must preserve redo_stack"
    );

    // FloodFill no-op on Base layer must also preserve redo_stack
    app.layers.selected_index = 0;
    app.set_fg_color([255, 0, 0, 255]);
    app.handle_2d_press(12.0, 12.0, 1.0);
    assert_eq!(app.history.redo_stack.len(), 1);

    // 2. Gradient no-op (opacity = 0) preserves redo_stack
    app.layers.selected_index = paint_idx;
    app.active_tool = BrushTool::Gradient;
    let saved_op = app.brush_opacity;
    app.brush_opacity = 0.0;
    app.handle_2d_press(0.0, 0.0, 1.0);
    app.handle_2d_drag(16.0, 16.0, 1.0);
    app.handle_2d_release(1.0);
    assert_eq!(app.history.undo_stack.len(), 0);
    assert_eq!(
        app.history.redo_stack.len(),
        1,
        "Gradient no-op must preserve redo_stack"
    );
    app.brush_opacity = saved_op;

    // 3. Valid FloodFill commits TilePatch & supports undo/redo
    app.active_tool = BrushTool::FloodFill;
    app.set_fg_color([30, 180, 90, 255]);
    let pre_fill = app.layers.layers[paint_idx].rgba.clone();
    app.handle_2d_press(12.0, 12.0, 1.0);
    let post_fill = app.layers.layers[paint_idx].rgba.clone();
    assert_ne!(post_fill, pre_fill);
    assert_eq!(app.history.undo_stack.len(), 1);
    app.undo();
    assert_eq!(app.layers.layers[paint_idx].rgba, pre_fill);
    app.redo();
    assert_eq!(app.layers.layers[paint_idx].rgba, post_fill);
}

#[test]
fn brush_dynamics_alpha_rotation_and_soft_hardness_affect_painted_pixels() {
    let mut app = PbrBuddyApp::new_for_test();
    let paint_idx = app
        .layers
        .layers
        .iter()
        .position(|l| l.kind == LayerKind::Paint)
        .unwrap();
    app.layers.selected_index = paint_idx;

    // Add a strongly asymmetric horizontal bar BrushAlpha (16x16)
    let mut mask = vec![0.0f32; 16 * 16];
    for y in 6..10 {
        for x in 0..16 {
            mask[y * 16 + x] = 1.0;
        }
    }
    app.alphas.push(BrushAlpha {
        id: "bar_test".to_string(),
        name: "Bar".to_string(),
        width: 16,
        height: 16,
        mask,
        attribution: "test".to_string(),
    });
    app.selected_alpha = app.alphas.len() - 1;
    app.active_tool = BrushTool::AlphaStamp;
    app.brush_size = 16.0;
    app.brush_opacity = 1.0;
    app.set_fg_color([255, 255, 255, 255]);

    // Stamp at 0 deg vs 90 deg rotation
    app.brush_options.alpha_rotation_deg = 0.0;
    app.handle_2d_press(32.0, 32.0, 1.0);
    app.handle_2d_release(1.0);
    let rot_0 = app.layers.layers[paint_idx].rgba.clone();
    app.undo();

    app.brush_options.alpha_rotation_deg = 90.0;
    app.handle_2d_press(32.0, 32.0, 1.0);
    app.handle_2d_release(1.0);
    let rot_90 = app.layers.layers[paint_idx].rgba.clone();
    assert_ne!(
        rot_0, rot_90,
        "AlphaStamp 0deg and 90deg rotations must produce distinct pixel patterns"
    );
    app.undo();

    // Soft brush hardness: 0.1 vs 1.0 produces distinct outer falloff
    app.active_tool = BrushTool::Soft;
    app.brush_size = 16.0;
    app.brush_options.alpha_rotation_deg = 0.0;
    app.brush_options.hardness = 0.1;
    app.handle_2d_press(32.0, 32.0, 1.0);
    app.handle_2d_release(1.0);
    let soft_low = app.layers.layers[paint_idx].rgba.clone();
    app.undo();

    app.brush_options.hardness = 1.0;
    app.handle_2d_press(32.0, 32.0, 1.0);
    app.handle_2d_release(1.0);
    let soft_high = app.layers.layers[paint_idx].rgba.clone();
    assert_ne!(
        soft_low, soft_high,
        "Soft brush hardness 0.1 vs 1.0 must produce distinct painted alpha falloff"
    );
}

#[test]
fn bake_extended_filters_on_base_invalidates_composite_cache() {
    let mut app = PbrBuddyApp::new_for_test();
    app.layers.selected_index = 0; // Base layer
    app.layers.clear_paint_layer(1);
    app.recompute_maps_now();
    let original_diffuse = app.cached_maps.diffuse.clone();

    // Enable Hue shift + switch to RetroFilter tab and click "Bake Extended Filters to Layer"
    app.inspector_tab = InspectorTab::RetroFilter;
    app.extended_filters.hsl_enabled = true;
    app.extended_filters.hue_deg = 90.0;
    let ctx = egui::Context::default();
    let shapes = app.render_frame_with_input_for_test(&ctx, make_raw_input(1280.0, 800.0));
    let bake_rect =
        find_text_rect(&shapes, "Bake Extended Filters to Layer").expect("Bake button missing");
    let _ = click_pos(&mut app, &ctx, 1280.0, 800.0, bake_rect.center());

    // Disable live extended filter so only baked Base pixels remain
    app.extended_filters.hsl_enabled = false;
    app.recompute_maps_now();
    assert_ne!(
        app.cached_maps.diffuse, original_diffuse,
        "Baking extended filters on Base must invalidate CompositeCache"
    );
    assert_eq!(app.cached_maps.diffuse, app.layers.layers[0].rgba);
}

#[test]
fn move_layer_clears_renaming_layer_idx_and_full_upload_not_narrowed() {
    let mut app = PbrBuddyApp::new_for_test();
    app.inspector_tab = InspectorTab::Layers;
    let ctx = egui::Context::default();

    // Start renaming Paint Layer 1 (index 1)
    let shapes1 = app.render_frame_with_input_for_test(&ctx, make_raw_input(1280.0, 800.0));
    let rename_rect = find_text_rect(&shapes1, "Rename").expect("Rename button must exist");
    let shapes2 = click_pos(&mut app, &ctx, 1280.0, 800.0, rename_rect.center());
    assert!(find_text_rect(&shapes2, "Apply").is_some());

    // Click "Move Down" -> moves selected layer from index 1 -> 0 and clears rename mode
    let move_rect = find_text_rect(&shapes2, "Move Down").expect("Move Down button must exist");
    let shapes3 = click_pos(&mut app, &ctx, 1280.0, 800.0, move_rect.center());
    assert_eq!(app.layers.selected_index, 0);
    assert!(
        find_text_rect(&shapes3, "Apply").is_none(),
        "Move Down must clear renaming_layer_idx"
    );

    // Pending full upload (dirty_2d_rect == None) must NOT be narrowed by subsequent partial recompute
    let paint_idx = app
        .layers
        .layers
        .iter()
        .position(|l| l.kind == LayerKind::Paint)
        .unwrap();
    app.layers.selected_index = paint_idx;
    app.recompute_maps_now();
    app.mark_maps_dirty();
    app.recompute_maps_full_now();
    let (r2d, r3d) = app.dirty_upload_rects_for_test();
    assert_eq!(r2d, None);
    assert_eq!(r3d, None);

    app.active_tool = BrushTool::PixelHard;
    app.brush_size = 1.0;
    app.set_fg_color([255, 200, 10, 255]);
    app.handle_2d_press(4.0, 4.0, 1.0);
    app.handle_2d_release(1.0);
    app.recompute_maps_full_now();
    let (r2d_after, r3d_after) = app.dirty_upload_rects_for_test();
    assert_eq!(
        r2d_after, None,
        "Pending full 2D upload must remain None rather than narrowing to partial dirty rect"
    );
    assert_eq!(
        r3d_after, None,
        "Pending full 3D upload must remain None rather than narrowing to partial dirty rect"
    );
}

#[test]
fn missed_release_and_dragging_slider_debounce_guards() {
    // 1. Missed LMB release cleans up dangling stroke when frame renders with !lmb_down
    let mut app = PbrBuddyApp::new_for_test();
    let paint_idx = app
        .layers
        .layers
        .iter()
        .position(|l| l.kind == LayerKind::Paint)
        .unwrap();
    app.layers.selected_index = paint_idx;
    app.active_tool = BrushTool::Soft;
    app.handle_2d_press(16.0, 16.0, 1.0);
    let ctx = egui::Context::default();
    let _ = app.render_frame_with_input_for_test(&ctx, make_raw_input(1280.0, 800.0));
    assert_eq!(
        app.history.undo_stack.len(),
        1,
        "Missed LMB release should commit open tile patch on next !lmb_down frame"
    );

    // 2. Mid-drag slider pause >= 120ms keeps proxy preview without premature full-res stall
    let mut large_app = PbrBuddyApp::new_for_test();
    large_app.preferences.general.proxy_preview_threshold = 256;
    large_app.layers.resize(512, 512, ResizeFilter::Nearest);
    large_app.recompute_maps_now();
    large_app.inspector_tab = InspectorTab::PbrGen;

    let ctx2 = egui::Context::default();
    let shapes = large_app.render_frame_with_input_for_test(&ctx2, make_raw_input(1280.0, 800.0));
    let contrast_rect = find_text_rect(&shapes, "Contrast").expect("Contrast slider label must exist");
    let slider_pt = Pos2::new(contrast_rect.min.x - 36.0, contrast_rect.center().y);
    let drag_pt = Pos2::new(slider_pt.x + 18.0, slider_pt.y);

    let mut r_press = make_raw_input(1280.0, 800.0);
    r_press.events.push(Event::PointerMoved(slider_pt));
    r_press.events.push(Event::PointerButton {
        pos: slider_pt,
        button: PointerButton::Primary,
        pressed: true,
        modifiers: Modifiers::NONE,
    });
    let _ = large_app.render_frame_with_input_for_test(&ctx2, r_press);

    let mut r_drag = make_raw_input(1280.0, 800.0);
    r_drag.events.push(Event::PointerMoved(drag_pt));
    let _ = large_app.render_frame_with_input_for_test(&ctx2, r_drag);
    assert!(
        large_app.proxy_maps.is_some(),
        "Dragging Contrast slider on 512x512 canvas with threshold=256 must activate proxy_maps"
    );

    std::thread::sleep(std::time::Duration::from_millis(135));
    let mut r_hold = make_raw_input(1280.0, 800.0);
    r_hold.events.push(Event::PointerMoved(drag_pt));
    let _ = large_app.render_frame_with_input_for_test(&ctx2, r_hold);
    assert!(
        large_app.proxy_maps.is_some(),
        "Mid-drag >=120ms pause must NOT trigger premature full-res recompute while slider is held"
    );

    let mut r_up = make_raw_input(1280.0, 800.0);
    r_up.events.push(Event::PointerMoved(drag_pt));
    r_up.events.push(Event::PointerButton {
        pos: drag_pt,
        button: PointerButton::Primary,
        pressed: false,
        modifiers: Modifiers::NONE,
    });
    let _ = large_app.render_frame_with_input_for_test(&ctx2, r_up);
    std::thread::sleep(std::time::Duration::from_millis(135));
    let _ = large_app.render_frame_with_input_for_test(&ctx2, make_raw_input(1280.0, 800.0));
    assert!(
        large_app.proxy_maps.is_none(),
        "Released slider after 120ms debounce must recover full-resolution PBR maps"
    );
}
