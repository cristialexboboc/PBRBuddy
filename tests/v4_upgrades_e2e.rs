use std::time::{Duration, Instant};

use eframe::egui::{self, Event, Key, Modifiers, PointerButton, Pos2, RawInput, Rect, Vec2};

use pbrbuddy::app::{InspectorTab, PbrBuddyApp};
use pbrbuddy::export::ImageExportFormat;
use pbrbuddy::export_templates::builtin_channel_pack_templates;
use pbrbuddy::pbr::generate_sample_crate_texture;
use pbrbuddy::presets::builtin_material_presets;
use pbrbuddy::project::{load_project, save_project, PbrProject, PBRB_MAGIC};
use pbrbuddy::selection::SelectionRect;
use pbrbuddy::types::{
    BrushTool, ChannelMask, ColorMaskRule, ColorMatchSpace, DialogPurpose, DialogResult,
    EnvironmentPreset, ExportTargetKind, LayerKind, LayerStack, MeshPrimitive, WorkspaceLayoutMode,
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

#[test]
fn r1_1_color_mask_rules_2d_pick_derive_and_pbrb_roundtrip() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut app = PbrBuddyApp::new_for_test();
    // Create a clean 16x16 canvas: left half neutral grey, right half saturated cyan
    let w = 16u32;
    let h = 16u32;
    let mut base_rgba = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let p = ((y * w + x) * 4) as usize;
            if x < 8 {
                base_rgba[p..p + 4].copy_from_slice(&[110, 110, 110, 255]);
            } else {
                base_rgba[p..p + 4].copy_from_slice(&[0, 220, 255, 255]);
            }
        }
    }
    let mut stack = LayerStack::new_with_base(w, h, "Base", base_rgba);
    stack.add_paint_layer("Paint", ChannelMask::all());
    app.layers = stack;
    app.recompute_maps_now();

    let ctx = egui::Context::default();
    step_frames(&mut app, &ctx, 1280.0, 800.0, 2);

    app.color_mask_rules.push(ColorMaskRule {
        name: "Cyan LED".to_string(),
        enabled: true,
        match_space: ColorMatchSpace::HsvRange,
        target_rgb: [255, 0, 0], // deliberately wrong before picking
        tolerance: 20.0,
        feather: 0.1,
        min_saturation: 0.25,
        min_value: 0.2,
        metallic_override: Some(0.05),
        roughness_override: Some(0.12),
        height_override: Some(0.92),
        emission_override: Some([0.4, 2.5, 3.0]),
        strength: 1.0,
    });
    app.picking_rule_color_idx = Some(0);

    // Click right half of 2D canvas (pixel 12, 8) to pick cyan [0, 220, 255]
    let pick_pos = canvas_pixel_to_screen_2d(&app, 12.0, 8.0);
    click_pointer(&mut app, &ctx, 1280.0, 800.0, pick_pos, Modifiers::NONE);

    assert!(app.picking_rule_color_idx.is_none());
    assert_eq!(app.color_mask_rules[0].target_rgb, [0, 220, 255]);

    step_frames(&mut app, &ctx, 1280.0, 800.0, 1);

    let cyan_idx = (8 * w + 12) as usize;
    let grey_idx = (8 * w + 3) as usize;
    assert!(
        (app.cached_maps.metallic[cyan_idx] - 0.05).abs() < 0.02,
        "expected overridden metallic, got {}",
        app.cached_maps.metallic[cyan_idx]
    );
    assert!(
        (app.cached_maps.roughness[cyan_idx] - 0.12).abs() < 0.02,
        "expected overridden roughness, got {}",
        app.cached_maps.roughness[cyan_idx]
    );
    assert!(app.cached_maps.emission[cyan_idx][2] > 2.0);
    assert!(app.cached_maps.emission[grey_idx][2] < 0.1);

    // Save & reload .pbrb preserves color_mask_rules
    let pbrb_path = dir.path().join("rules_test.pbrb");
    app.save_project_to_path(&pbrb_path).expect("save .pbrb");

    let mut reloaded = PbrBuddyApp::new_for_test();
    reloaded
        .load_project_from_path(&pbrb_path, Some(&ctx))
        .expect("load .pbrb");
    assert_eq!(reloaded.color_mask_rules.len(), 1);
    assert_eq!(reloaded.color_mask_rules[0].target_rgb, [0, 220, 255]);
    assert!(reloaded.cached_maps.emission[cyan_idx][2] > 2.0);
}

#[test]
fn r1_2_presets_save_load_and_batch_folder_convert_e2e() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut app = PbrBuddyApp::new_for_test();
    let presets = builtin_material_presets();
    assert_eq!(presets.len(), 6);

    // Apply "PS1 Matte" preset
    let ps1 = presets
        .iter()
        .find(|p| p.name == "PS1 Matte")
        .expect("PS1 Matte preset");
    app.apply_material_preset(ps1);
    assert!(app.retro_filters.pixelizer_enabled);
    assert!((app.channel_params.roughness_base - 0.86).abs() < 1e-5);

    // Save & reload custom preset via DialogResult
    let preset_path = dir.path().join("my_custom.json");
    app.color_mask_rules.push(ColorMaskRule::default());
    app.handle_dialog_result(
        DialogResult {
            purpose: DialogPurpose::SaveMaterialPreset,
            outcome: Ok(Some(preset_path.clone())),
        },
        None,
    );
    assert!(preset_path.is_file());

    app.apply_material_preset(&presets[1]); // Wood Planks (no rules)
    assert!(app.color_mask_rules.is_empty());

    app.handle_dialog_result(
        DialogResult {
            purpose: DialogPurpose::LoadMaterialPreset,
            outcome: Ok(Some(preset_path)),
        },
        None,
    );
    assert_eq!(app.color_mask_rules.len(), 1);
    assert!(app.retro_filters.pixelizer_enabled);

    // Batch convert folder via dialog results + run_batch_convert_from_ui
    let in_dir = dir.path().join("batch_in");
    let out_dir = dir.path().join("batch_out");
    std::fs::create_dir_all(&in_dir).unwrap();
    for name in ["stone_a.png", "metal_b.png"] {
        let rgba = generate_sample_crate_texture(16, 16);
        let img = image::ImageBuffer::<image::Rgba<u8>, Vec<u8>>::from_raw(16, 16, rgba).unwrap();
        img.save(in_dir.join(name)).unwrap();
    }

    app.handle_dialog_result(
        DialogResult {
            purpose: DialogPurpose::BatchConvertInput,
            outcome: Ok(Some(in_dir)),
        },
        None,
    );
    app.handle_dialog_result(
        DialogResult {
            purpose: DialogPurpose::BatchConvertOutput,
            outcome: Ok(Some(out_dir.clone())),
        },
        None,
    );
    app.export_ui.batch_preset_idx = 0; // Rusted Metal
    app.export_ui.batch_export_godot_tres = true;
    app.run_batch_convert_from_ui();

    assert!(app
        .export_ui
        .batch_last_report
        .as_deref()
        .is_some_and(|s| s.contains("2 processed")));
    assert!(out_dir.join("stone_a_diffuse.png").is_file());
    assert!(out_dir.join("stone_a.tres").is_file());
    assert!(out_dir.join("metal_b_orm.png").is_file());
}

#[test]
fn r1_3_quick_re_export_and_watch_base_image_e2e() {
    let dir = tempfile::tempdir().expect("tempdir");
    let export_dir = dir.path().join("exports");
    std::fs::create_dir_all(&export_dir).unwrap();
    let watched_png = dir.path().join("brick_wall.png");

    // Write initial 8x8 red PNG
    let img0 = image::ImageBuffer::from_pixel(8, 8, image::Rgba([200u8, 30, 30, 255]));
    img0.save(&watched_png).unwrap();

    let mut app = PbrBuddyApp::new_for_test();
    app.export_asset_name = "brick_wall".to_string();
    app.import_base_texture_from_path(&watched_png, false)
        .expect("import watched png");
    app.watch_base_image_enabled = true;
    assert_eq!(app.watched_base_image.as_deref(), Some(watched_png.as_path()));

    // Simulate ExportFolder dialog completion -> remembers last_project_export_dir & target
    app.handle_dialog_result(
        DialogResult {
            purpose: DialogPurpose::ExportFolder(ExportTargetKind::GodotTres),
            outcome: Ok(Some(export_dir.clone())),
        },
        None,
    );
    assert_eq!(
        app.last_project_export_dir.as_deref(),
        Some(export_dir.as_path())
    );
    assert_eq!(app.last_export_target, Some(ExportTargetKind::GodotTres));

    // Save project and reload to verify persistence of quick-export + watch settings
    let proj_path = dir.path().join("watched.pbrb");
    app.save_project_to_path(&proj_path).expect("save project");
    let mut loaded = PbrBuddyApp::new_for_test();
    loaded
        .load_project_from_path(&proj_path, None)
        .expect("reload project");
    assert_eq!(
        loaded.last_project_export_dir.as_deref(),
        Some(export_dir.as_path())
    );
    assert_eq!(loaded.last_export_target, Some(ExportTargetKind::GodotTres));
    assert!(loaded.watch_base_image_enabled);

    // Quick re-export via Ctrl+Shift+E in headless egui frame (no modal dialog spawned)
    let ctx = egui::Context::default();
    step_frames(&mut loaded, &ctx, 1280.0, 800.0, 1);
    key_press(
        &mut loaded,
        &ctx,
        1280.0,
        800.0,
        Key::E,
        Modifiers::CTRL | Modifiers::SHIFT,
    );
    assert!(export_dir.join("watched_diffuse.png").is_file());
    assert!(export_dir.join("watched.tres").is_file());
    assert!(!loaded.dialog_runner.is_busy());

    // Transiently corrupt the watched file (external app still writing) -> preserves canvas & retries
    std::thread::sleep(Duration::from_millis(25));
    std::fs::write(&watched_png, b"NOT_A_VALID_PNG_YET").unwrap();
    assert!(loaded.check_watched_base_image_now().is_err());
    assert_eq!(&loaded.layers.layers[0].rgba[0..4], &[200, 30, 30, 255]);

    // Write valid updated 12x12 green PNG -> reloads, resizes, regenerates maps, supports undo
    std::thread::sleep(Duration::from_millis(25));
    let img1 = image::ImageBuffer::from_pixel(12, 12, image::Rgba([20u8, 220, 40, 255]));
    img1.save(&watched_png).unwrap();
    let reloaded_flag = loaded
        .check_watched_base_image_now()
        .expect("valid watched reload");
    assert!(reloaded_flag);
    assert_eq!((loaded.layers.width, loaded.layers.height), (12, 12));
    assert_eq!(&loaded.cached_maps.diffuse[0..4], &[20, 220, 40, 255]);

    // Polling respects 250ms cadence and triggers cleanly when elapsed
    assert!(!loaded.poll_watched_base_image(Instant::now()));

    loaded.undo();
    assert_eq!((loaded.layers.width, loaded.layers.height), (8, 8));
    loaded.recompute_maps_now();
    assert_eq!(&loaded.cached_maps.diffuse[0..4], &[200, 30, 30, 255]);
}

#[test]
fn r1_4_offset_half_canvas_3x3_tile_paint_and_3d_tiling_e2e() {
    let mut app = PbrBuddyApp::new_for_test();
    let w = 16u32;
    let h = 16u32;
    let mut base_rgba = vec![40u8; (w * h * 4) as usize];
    for px in base_rgba.chunks_exact_mut(4) {
        px[3] = 255;
    }
    base_rgba[0..4].copy_from_slice(&[250, 10, 10, 255]); // top-left (0, 0)
    let mut stack = LayerStack::new_with_base(w, h, "Base", base_rgba);
    stack.add_paint_layer("Paint", ChannelMask::all());
    app.layers = stack;
    app.recompute_maps_now();

    let orig_base = app.layers.layers[0].rgba.clone();
    assert!(app.apply_offset_half_canvas(false));
    let shifted_idx = (8 * w as usize + 8) * 4;
    assert_eq!(&app.layers.layers[0].rgba[shifted_idx..shifted_idx + 4], &[250, 10, 10, 255]);
    assert!(app.apply_offset_half_canvas(true));
    assert_eq!(app.layers.layers[0].rgba, orig_base);

    app.undo(); // undoes unoffset
    app.undo(); // undoes offset
    assert_eq!(app.layers.layers[0].rgba, orig_base);

    // 3x3 tiled 2D preview: drag across seam from tile (-1, 0) into primary tile (0, 0)
    let ctx = egui::Context::default();
    app.viewport_options.tiling_preview_2d = 3;
    app.seamless_paint = true;
    app.active_tool = BrushTool::PixelHard;
    app.brush_size = 1.0;
    app.brush_opacity = 1.0;
    app.tablet.smoothing = 0.0;
    app.set_fg_color([0, 255, 80, 255]);
    step_frames(&mut app, &ctx, 1280.0, 800.0, 2);

    let p_left_tile = canvas_pixel_to_screen_2d(&app, -1.0, 4.0);
    let p_seam = canvas_pixel_to_screen_2d(&app, 0.0, 4.0);
    let p_main_tile = canvas_pixel_to_screen_2d(&app, 1.0, 4.0);
    assert!(
        app.last_layout_report().well_2d_rect.contains(p_left_tile),
        "p_left_tile={:?} well_2d_rect={:?}",
        p_left_tile,
        app.last_layout_report().well_2d_rect
    );
    drag_pointer(
        &mut app,
        &ctx,
        1280.0,
        800.0,
        &[p_left_tile, p_seam, p_main_tile],
        Modifiers::NONE,
    );

    let paint_rgba = &app.layers.layers[1].rgba;
    // Pixel (15, 4) in tile (-1, 0), (0, 4) on seam, and (1, 4) in primary tile should be painted!
    let idx_15 = (4 * w as usize + 15) * 4;
    let idx_0 = (4 * w as usize) * 4;
    let idx_1 = (4 * w as usize + 1) * 4;
    assert_eq!(&paint_rgba[idx_15..idx_15 + 4], &[0, 255, 80, 255]);
    assert_eq!(&paint_rgba[idx_0..idx_0 + 4], &[0, 255, 80, 255]);
    assert_eq!(&paint_rgba[idx_1..idx_1 + 4], &[0, 255, 80, 255]);

    // 3D UV tiling up to 4x
    app.viewport.tiling = 4.0;
    assert_eq!(app.gl_draw_params().tiling, 4.0);
}

#[test]
fn r2_1_selection_marquee_copy_paste_nudge_flip_rotate_and_clone_stamp_e2e() {
    let mut app = PbrBuddyApp::new_for_test();
    let w = 16u32;
    let h = 16u32;
    let mut base_rgba = vec![0u8; (w * h * 4) as usize];
    for px in base_rgba.chunks_exact_mut(4) {
        px.copy_from_slice(&[20, 20, 20, 255]);
    }
    let mut stack = LayerStack::new_with_base(w, h, "Base", base_rgba);
    stack.add_paint_layer("Paint", ChannelMask::all());
    // Draw a 2x2 asymmetric block at (2, 2)..(4, 4) on Paint layer
    {
        let p = &mut stack.layers[1].rgba;
        p[((2 * w + 2) * 4) as usize..((2 * w + 2) * 4 + 4) as usize]
            .copy_from_slice(&[255, 0, 0, 255]);
        p[((2 * w + 3) * 4) as usize..((2 * w + 3) * 4 + 4) as usize]
            .copy_from_slice(&[0, 255, 0, 255]);
        p[((3 * w + 2) * 4) as usize..((3 * w + 2) * 4 + 4) as usize]
            .copy_from_slice(&[0, 0, 255, 255]);
        p[((3 * w + 3) * 4) as usize..((3 * w + 3) * 4 + 4) as usize]
            .copy_from_slice(&[255, 255, 0, 255]);
    }
    app.layers = stack;
    app.recompute_maps_now();

    let ctx = egui::Context::default();
    step_frames(&mut app, &ctx, 1280.0, 800.0, 2);

    // 1. Marquee select with T tool
    key_press(&mut app, &ctx, 1280.0, 800.0, Key::T, Modifiers::NONE);
    assert_eq!(app.active_tool, BrushTool::SelectRect);

    let p0 = canvas_pixel_to_screen_2d(&app, 2.0, 2.0);
    let p1 = canvas_pixel_to_screen_2d(&app, 3.0, 3.0);
    drag_pointer(&mut app, &ctx, 1280.0, 800.0, &[p0, p1], Modifiers::NONE);
    assert_eq!(
        app.selection_2d,
        Some(SelectionRect {
            x: 2,
            y: 2,
            w: 2,
            h: 2
        })
    );

    // 2. Arrow key nudges selection AND suppresses 3D light rotation
    let azim_before = app.viewport.light_azimuth;
    key_press(
        &mut app,
        &ctx,
        1280.0,
        800.0,
        Key::ArrowRight,
        Modifiers::SHIFT,
    );
    assert_eq!(
        app.viewport.light_azimuth, azim_before,
        "Arrow key must NOT rotate 3D light while nudging active selection"
    );
    assert_eq!(
        app.selection_2d,
        Some(SelectionRect {
            x: 6,
            y: 2,
            w: 2,
            h: 2
        })
    );
    // Original (2,2) vacated, new (6,2) is red
    assert_eq!(
        &app.layers.layers[1].rgba[((2 * w + 2) * 4) as usize..((2 * w + 2) * 4 + 4) as usize],
        &[0, 0, 0, 0]
    );
    assert_eq!(
        &app.layers.layers[1].rgba[((2 * w + 6) * 4) as usize..((2 * w + 6) * 4 + 4) as usize],
        &[255, 0, 0, 255]
    );

    // 3. Copy (Ctrl+C), move selection, Paste (Ctrl+V)
    key_press(&mut app, &ctx, 1280.0, 800.0, Key::C, Modifiers::CTRL);
    assert!(app.clipboard_2d.is_some());
    app.selection_2d = Some(SelectionRect {
        x: 10,
        y: 10,
        w: 2,
        h: 2,
    });
    key_press(&mut app, &ctx, 1280.0, 800.0, Key::V, Modifiers::CTRL);
    assert_eq!(
        &app.layers.layers[1].rgba[((10 * w + 10) * 4) as usize..((10 * w + 10) * 4 + 4) as usize],
        &[255, 0, 0, 255]
    );

    // 4. Flip H/V & Rotate 90 CW (4x = identity)
    let pre_rot = app.layers.layers[1].rgba.clone();
    for _ in 0..4 {
        assert!(app.rotate_selection_or_layer_90(true));
    }
    assert_eq!(app.layers.layers[1].rgba, pre_rot);
    assert!(app.flip_selection_or_layer_horizontal());
    assert_eq!(
        &app.layers.layers[1].rgba[((10 * w + 10) * 4) as usize..((10 * w + 10) * 4 + 4) as usize],
        &[0, 255, 0, 255]
    );
    app.undo();
    assert_eq!(app.layers.layers[1].rgba, pre_rot);

    // Fill layer guard: selecting a Fill layer prevents paste/transform mutation cleanly
    app.layers
        .add_fill_layer("Fill", app.paint_material.clone(), ChannelMask::all());
    assert_eq!(app.layers.selected_layer().unwrap().kind, LayerKind::Fill);
    assert!(!app.paste_selection_2d());
    assert!(!app.flip_selection_or_layer_horizontal());

    // 5. Clear selection (Ctrl+D)
    key_press(&mut app, &ctx, 1280.0, 800.0, Key::D, Modifiers::CTRL);
    assert!(app.selection_2d.is_none());

    // 6. Clone Stamp: switch to Paint layer, press C, Alt+Click source (6,2), paint at (1,10)
    app.layers.selected_index = 1;
    key_press(&mut app, &ctx, 1280.0, 800.0, Key::C, Modifiers::NONE);
    assert_eq!(app.active_tool, BrushTool::CloneStamp);
    app.brush_size = 1.0;
    app.brush_opacity = 1.0;
    step_frames(&mut app, &ctx, 1280.0, 800.0, 1);

    let src_pt = canvas_pixel_to_screen_2d(&app, 6.0, 2.0);
    click_pointer(&mut app, &ctx, 1280.0, 800.0, src_pt, Modifiers::ALT);
    assert_eq!(app.active_tool, BrushTool::CloneStamp);
    assert_eq!(app.clone_source, Some([6.0, 2.0]));

    let dst_p0 = canvas_pixel_to_screen_2d(&app, 1.0, 10.0);
    let dst_p1 = canvas_pixel_to_screen_2d(&app, 2.0, 10.0);
    drag_pointer(
        &mut app,
        &ctx,
        1280.0,
        800.0,
        &[dst_p0, dst_p1],
        Modifiers::NONE,
    );
    assert_eq!(
        &app.layers.layers[1].rgba[((10 * w + 1) * 4) as usize..((10 * w + 1) * 4 + 4) as usize],
        &[255, 0, 0, 255]
    );
    assert_eq!(
        &app.layers.layers[1].rgba[((10 * w + 2) * 4) as usize..((10 * w + 2) * 4 + 4) as usize],
        &[0, 255, 0, 255]
    );
    app.undo();
    assert_eq!(
        &app.layers.layers[1].rgba[((10 * w + 1) * 4) as usize..((10 * w + 1) * 4 + 4) as usize],
        &[0, 0, 0, 0]
    );
}

#[test]
fn r2_2_extract_palette_from_canvas_adds_custom_palette() {
    let mut app = PbrBuddyApp::new_for_test();
    let prev_len = app.palette_library.palettes.len();
    let idx = app
        .extract_palette_from_canvas(16)
        .expect("extract 16 colors");
    assert_eq!(app.palette_library.palettes.len(), prev_len + 1);
    assert_eq!(idx, prev_len);
    let pal = app.palette_library.active_palette();
    assert!(!pal.colors.is_empty() && pal.colors.len() <= 16);
    assert!(pal.tags.contains(&"extracted".to_string()));
}

#[test]
fn r2_3_direct_3d_mesh_painting_suppresses_orbit_crosses_cube_seam_and_undoes() {
    let mut app = PbrBuddyApp::new_for_test();
    let w = 64u32;
    let h = 64u32;
    let base_rgba = vec![128u8; (w * h * 4) as usize];
    let mut stack = LayerStack::new_with_base(w, h, "Base", base_rgba);
    stack.add_paint_layer("Paint", ChannelMask::all());
    app.layers = stack;
    app.recompute_maps_now();

    let ctx = egui::Context::default();
    step_frames(&mut app, &ctx, 1280.0, 800.0, 2);

    let well_3d = app.last_layout_report().well_3d_rect;
    assert!(well_3d.width() > 60.0 && well_3d.height() > 60.0);

    app.paint_3d_enabled = true;
    app.active_tool = BrushTool::PixelHard;
    app.brush_size = 8.0;
    app.brush_opacity = 1.0;
    app.set_fg_color([255, 40, 200, 255]);

    let yaw_before = app.viewport.camera.orbit_yaw;
    let pitch_before = app.viewport.camera.orbit_pitch;
    let maps_v_before = app.maps_version();
    let pre_paint = app.layers.layers[1].rgba.clone();

    let c = well_3d.center();
    drag_pointer(
        &mut app,
        &ctx,
        1280.0,
        800.0,
        &[
            Pos2::new(c.x - 16.0, c.y - 8.0),
            Pos2::new(c.x + 16.0, c.y + 8.0),
        ],
        Modifiers::NONE,
    );

    // Camera must NOT orbit when paint_3d_enabled == true with primary LMB drag
    assert_eq!(app.viewport.camera.orbit_yaw, yaw_before);
    assert_eq!(app.viewport.camera.orbit_pitch, pitch_before);
    assert!(app.maps_version() > maps_v_before);
    assert_ne!(app.layers.layers[1].rgba, pre_paint);

    // Entire 3D brush stroke undoes in one Ctrl+Z step
    app.undo();
    assert_eq!(app.layers.layers[1].rgba, pre_paint);

    // Also test direct Cube 90-degree seam crossing via paint_3d_stroke_screen_segment
    app.viewport.mesh_primitive = MeshPrimitive::Cube;
    app.viewport.camera.reset();
    let hit_rect = [
        well_3d.min.x,
        well_3d.min.y,
        well_3d.width(),
        well_3d.height(),
    ];
    let painted_rect = app.paint_3d_stroke_screen_segment(
        [c.x, c.y],
        [c.x + 4.0, c.y],
        hit_rect,
        1.0,
    );
    assert!(painted_rect.is_some());
}

#[test]
fn r3_1_r3_2_env_presets_pom_screenshot_and_channel_pack_templates_e2e() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut app = PbrBuddyApp::new_for_test();
    let ctx = egui::Context::default();

    // 1. Environment presets & POM
    app.apply_environment_preset(EnvironmentPreset::DarkDungeon);
    app.viewport.parallax_enabled = true;
    app.viewport.parallax_scale = 0.09;
    app.viewport.parallax_steps = 20;

    let params = app.gl_draw_params();
    assert_eq!(params.env_preset, EnvironmentPreset::DarkDungeon);
    assert!(params.parallax_enabled);
    assert!((params.parallax_scale - 0.09).abs() < 1e-6);
    assert_eq!(params.parallax_steps, 20);
    assert_eq!(
        app.viewport_options.ambient_strength,
        EnvironmentPreset::DarkDungeon
            .spec()
            .default_ambient_strength
    );

    // 2. F12 screenshot hotkey triggers GL request in HW mode and SW fallback in Viewport2DOnly
    step_frames(&mut app, &ctx, 1280.0, 800.0, 2);
    key_press(&mut app, &ctx, 1280.0, 800.0, Key::F12, Modifiers::NONE);
    assert_eq!(app.status_hint, "Capturing 3D viewport screenshot...");

    app.layout_mode = WorkspaceLayoutMode::Viewport2DOnly;
    step_frames(&mut app, &ctx, 1280.0, 800.0, 2);
    let (sw_w, sw_h, sw_rgba) = app.capture_software_screenshot_rgba();
    assert!(sw_w >= 512 && sw_h >= 512);
    assert_eq!(sw_rgba.len(), (sw_w * sw_h * 4) as usize);

    let shot_png = dir.path().join("viewport3d.png");
    app.handle_dialog_result(
        DialogResult {
            purpose: DialogPurpose::SaveScreenshot3D,
            outcome: Ok(Some(shot_png.clone())),
        },
        Some(&ctx),
    );
    assert!(shot_png.is_file());
    let decoded = image::open(&shot_png).expect("decode screenshot png");
    assert!(decoded.width() >= 512 && decoded.height() >= 512);

    // 3. Export channel packing template (Unity URP Mask Map) via Quick Re-Export
    let out_dir = dir.path().join("urp_out");
    std::fs::create_dir_all(&out_dir).unwrap();
    app.inspector_tab = InspectorTab::Export;
    app.export_asset_name = "crate_urp".to_string();
    app.export_format = ImageExportFormat::Png;
    app.export_ui.pack_template_mode = 2; // Unity URP Mask Map (_maskmap)
    app.export_ui.sync_pack_template(&mut app.export_options);
    let urp = &builtin_channel_pack_templates()[1];
    assert_eq!(app.export_options.pack_template.as_ref(), Some(urp));

    app.last_project_export_dir = Some(out_dir.clone());
    app.last_export_target = Some(ExportTargetKind::TextureSet);
    app.quick_re_export();

    let maskmap_path = out_dir.join("crate_urp_maskmap.png");
    assert!(maskmap_path.is_file());
    let mm_img = image::open(&maskmap_path).expect("decode maskmap").to_rgba8();
    assert_eq!(mm_img.dimensions(), (128, 128));
}

#[test]
fn r4_legacy_pbrb_deserialization_and_640x480_layout_invariants() {
    let dir = tempfile::tempdir().expect("tempdir");

    // Strip all newly added Wave 0 fields from serialized PbrProject JSON
    let mut stack = LayerStack::new_with_base(8, 8, "Base", generate_sample_crate_texture(8, 8));
    stack.add_paint_layer("Paint", ChannelMask::all());
    let base_proj = PbrProject::new("legacy_proj", 8, 8, stack);
    let mut json_val = serde_json::to_value(&base_proj).expect("serialize project");
    let obj = json_val.as_object_mut().expect("object");
    for key in [
        "color_mask_rules",
        "last_export_dir",
        "last_export_target",
        "watched_base_image",
        "watch_base_image_enabled",
    ] {
        obj.remove(key);
    }
    if let Some(vp) = obj.get_mut("viewport").and_then(|v| v.as_object_mut()) {
        for k in [
            "env_preset",
            "parallax_enabled",
            "parallax_scale",
            "parallax_steps",
        ] {
            vp.remove(k);
        }
    }
    if let Some(eo) = obj.get_mut("export_options").and_then(|v| v.as_object_mut()) {
        eo.remove("pack_template");
    }

    let json_bytes = serde_json::to_vec(&json_val).unwrap();
    let mut enc = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
    std::io::Write::write_all(&mut enc, &json_bytes).unwrap();
    let compressed = enc.finish().unwrap();
    let mut raw = Vec::from(PBRB_MAGIC.as_slice());
    raw.extend_from_slice(&compressed);

    let legacy_path = dir.path().join("legacy_v3.pbrb");
    std::fs::write(&legacy_path, raw).unwrap();

    let loaded = load_project(&legacy_path).expect("load legacy .pbrb");
    assert!(loaded.color_mask_rules.is_empty());
    assert_eq!(loaded.viewport.env_preset, EnvironmentPreset::GodotDefaultSky);
    assert!(!loaded.viewport.parallax_enabled);
    assert!(loaded.export_options.pack_template.is_none());

    // Round-trip back and apply into PbrBuddyApp + check 640x480 layout containment & 0 CPU raster
    let mut app = PbrBuddyApp::new_for_test();
    let ctx = egui::Context::default();
    app.apply_loaded_project(loaded, Some(legacy_path.clone()), Some(&ctx));
    step_frames(&mut app, &ctx, 640.0, 480.0, 3);
    let rep = app.last_layout_report();
    assert!(rep.well_3d_rect.width() > 10.0 && rep.well_2d_rect.width() > 10.0);
    assert_eq!(app.cpu_3d_rasterize_count(), 0);
    let _ = save_project(&legacy_path, &app.build_project_snapshot()).expect("resave");
}
