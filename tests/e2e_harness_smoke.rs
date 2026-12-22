mod e2e_common;

use std::path::Path;
use std::time::Duration;

use e2e_common::{CliDriver, FixtureFactory, FixtureWorkspace, HeadlessAppDriver};
use pbrbuddy::app::InspectorTab;
use pbrbuddy::project::{load_project, PBRB_MAGIC};
use pbrbuddy::types::{BrushTool, WorkspaceLayoutMode};

#[test]
fn smoke_headless_app_driver_layout_modes_and_click_text() {
    let mut driver = HeadlessAppDriver::new(1360.0, 840.0);
    let shapes = driver.last_shapes();
    assert!(!shapes.is_empty(), "initial frame must emit shapes");

    assert!(
        HeadlessAppDriver::find_text_rect(shapes, "PBR Gen").is_some(),
        "PBR Gen tab label must be visible"
    );
    assert!(
        HeadlessAppDriver::find_text_rect(shapes, "Layers").is_some(),
        "Layers tab label must be visible"
    );

    assert!(
        driver.click_text("Layers"),
        "click_text(\"Layers\") should locate and click the Layers tab"
    );
    assert_eq!(driver.app.inspector_tab, InspectorTab::Layers);

    let rep = driver.app.last_layout_report().clone();
    let left_count = HeadlessAppDriver::count_texts_in_rect(driver.last_shapes(), rep.left_dock_rect);
    let right_count =
        HeadlessAppDriver::count_texts_in_rect(driver.last_shapes(), rep.right_dock_rect);
    assert!(left_count > 0, "left dock should contain rendered text labels");
    assert!(right_count > 0, "right dock should contain rendered text labels");

    for &(w, h) in &[(1360.0_f32, 840.0_f32), (640.0_f32, 480.0_f32)] {
        driver.set_size(w, h);
        for mode in [
            WorkspaceLayoutMode::SplitHorizontal,
            WorkspaceLayoutMode::SplitVertical,
            WorkspaceLayoutMode::Viewport3DOnly,
            WorkspaceLayoutMode::Viewport2DOnly,
        ] {
            driver.app.layout_mode = mode;
            driver.step_frames(2);
            driver.assert_layout_invariants();
        }
    }
}

#[test]
fn smoke_headless_app_driver_hover_tooltip_drag_undo_and_type() {
    let mut driver = HeadlessAppDriver::new(1360.0, 840.0);

    // Click first so hover_pos proves it clears egui's 0.1s post-click tooltip suppression.
    assert!(driver.click_text("Layers"));

    let pixel_rect = HeadlessAppDriver::find_text_rect(driver.last_shapes(), "Pixel")
        .expect("Pixel tool button must be visible in left panel");
    driver.hover_pos(pixel_rect.center());
    assert!(
        HeadlessAppDriver::find_text_rect(driver.last_shapes(), "Pixel Brush (B)").is_some(),
        "hover_pos over Pixel button must render tooltip text 'Pixel Brush (B)' into shapes"
    );

    // Switch to 2D-only for generous well space, paint a stroke via drag, then undo via Ctrl+Z.
    driver.app.layout_mode = WorkspaceLayoutMode::Viewport2DOnly;
    driver.app.active_tool = BrushTool::PixelHard;
    driver.app.fg_color = [255, 40, 220, 255];
    driver.app.brush_size = 6.0;
    driver.app.brush_opacity = 1.0;
    driver.step_frames(2);

    let active_idx = driver.app.layers.selected_index;
    let before_rgba = driver.app.layers.layers[active_idx].rgba.clone();

    let from = driver
        .canvas_pixel_to_screen_2d(24.0, 24.0)
        .expect("2D canvas screen coord must exist in Viewport2DOnly");
    let to = driver
        .canvas_pixel_to_screen_2d(96.0, 96.0)
        .expect("2D canvas screen coord must exist in Viewport2DOnly");
    driver.drag(from, to, 8);

    let painted_rgba = driver.app.layers.layers[active_idx].rgba.clone();
    assert_ne!(
        before_rgba, painted_rgba,
        "dragging across 2D canvas well must modify active layer pixels"
    );

    driver.press_key(egui::Key::Z, egui::Modifiers::CTRL);
    driver.step_frame();
    let undone_rgba = &driver.app.layers.layers[active_idx].rgba;
    assert_eq!(
        &before_rgba, undone_rgba,
        "Ctrl+Z via press_key must undo the 2D drag stroke"
    );

    // Verify type_text dispatches text + Enter events cleanly without panicking.
    driver.type_text("smoke_line_1\nsmoke_line_2");
    driver.assert_layout_invariants();
}

#[test]
fn smoke_headless_app_driver_hover_tooltip_does_not_swallow_click_or_drag() {
    let mut driver = HeadlessAppDriver::new(1280.0, 800.0);
    assert_eq!(driver.app.active_tool, BrushTool::PixelHard);

    // HeadlessAppDriver::new leaves egui's default tooltip interaction settings intact.
    let init_style = driver.ctx.style();
    assert!((init_style.interaction.tooltip_delay - 0.5).abs() < 1e-6);
    assert!(init_style.interaction.show_tooltips_only_when_still);

    let pixel_rect = HeadlessAppDriver::find_text_rect(driver.last_shapes(), "Pixel")
        .expect("Pixel tool button must be visible in left panel");
    let eraser_rect = HeadlessAppDriver::find_text_rect(driver.last_shapes(), "Eraser")
        .expect("Eraser tool button must be visible in left panel");

    // 1. Hover "Pixel" -> "Pixel Brush (B)" tooltip overlaps "Eraser" below it;
    //    hover_pos must restore tooltip settings afterward, and immediately calling
    //    click_text("Eraser") must return true and switch to BrushTool::Eraser.
    driver.hover_pos(pixel_rect.center());
    assert!(
        HeadlessAppDriver::find_text_rect(driver.last_shapes(), "Pixel Brush (B)").is_some(),
        "hover_pos over Pixel button must render tooltip 'Pixel Brush (B)'"
    );
    let post_hover_style = driver.ctx.style();
    assert!((post_hover_style.interaction.tooltip_delay - 0.5).abs() < 1e-6);
    assert!(post_hover_style.interaction.show_tooltips_only_when_still);
    assert!(
        driver.click_text("Eraser"),
        "click_text(\"Eraser\") must locate and click Eraser"
    );
    assert_eq!(
        driver.app.active_tool,
        BrushTool::Eraser,
        "stale tooltip from hover_pos(Pixel) must not swallow click_text(\"Eraser\")"
    );

    // 2. Verify Eraser tooltip renders, switch back to PixelHard, re-hover Pixel,
    //    and verify direct click_pos(eraser_rect.center()) (without click_text's extra frame) also works.
    driver.hover_pos(eraser_rect.center());
    assert!(
        HeadlessAppDriver::find_text_rect(driver.last_shapes(), "Eraser (E)").is_some(),
        "hover_pos over Eraser button must render tooltip 'Eraser (E)'"
    );
    assert!(driver.click_text("Pixel"));
    assert_eq!(driver.app.active_tool, BrushTool::PixelHard);

    driver.hover_pos(pixel_rect.center());
    assert!(
        HeadlessAppDriver::find_text_rect(driver.last_shapes(), "Pixel Brush (B)").is_some(),
        "hover_pos over Pixel button must render tooltip 'Pixel Brush (B)'"
    );
    driver.click_pos(eraser_rect.center());
    assert_eq!(
        driver.app.active_tool,
        BrushTool::Eraser,
        "stale tooltip from hover_pos(Pixel) must not swallow direct click_pos(Eraser)"
    );

    // 3. Consecutive click_pos calls at the exact same position must exceed egui's 0.3s
    //    max_double_click_delay and never trigger button_double_clicked().
    let t_before = driver.ctx.input(|i| i.time);
    driver.click_pos(eraser_rect.center());
    let t_after = driver.ctx.input(|i| i.time);
    assert!(
        t_after - t_before > 0.3,
        "consecutive click_pos must advance time past 0.3s double-click window (got {:.3}s)",
        t_after - t_before
    );
    assert!(
        !driver.last_click_double_clicked(),
        "consecutive click_pos calls must not trigger double_clicked on release"
    );
    assert!(
        driver
            .ctx
            .input(|i| !i.pointer.button_double_clicked(egui::PointerButton::Primary)),
        "pointer.button_double_clicked must remain false after consecutive click_pos"
    );

    // 4. Verify drag starting directly under an active tooltip clears the tooltip cleanly
    //    (pre-press PointerMoved frame) so the 2D canvas well receives resp.hovered() and paints.
    driver.app.layout_mode = WorkspaceLayoutMode::Viewport2DOnly;
    driver.app.active_tool = BrushTool::PixelHard;
    driver.app.fg_color = [255, 40, 220, 255];
    driver.app.brush_size = 8.0;
    driver.app.brush_opacity = 1.0;
    driver.app.zoom_2d = 2.0;
    driver.step_frames(2);

    let fit_rect = HeadlessAppDriver::find_text_rect(driver.last_shapes(), "Fit")
        .expect("Fit button must be visible in 2D header");
    driver.hover_pos(fit_rect.center());
    let tip_rect =
        HeadlessAppDriver::find_text_rect(driver.last_shapes(), "Fit canvas to 2D pane (F)")
            .expect("hover_pos over Fit must render tooltip 'Fit canvas to 2D pane (F)'");

    let well_2d = driver.app.last_layout_report().well_2d_rect;
    assert!(
        well_2d.contains(tip_rect.center()),
        "Fit tooltip ({tip_rect:?}) should overlap well_2d_rect ({well_2d:?}) to exercise tooltip-occluded drag"
    );

    let active_idx = driver.app.layers.selected_index;
    let before_rgba = driver.app.layers.layers[active_idx].rgba.clone();
    driver.drag(tip_rect.center(), well_2d.center(), 8);
    let painted_rgba = &driver.app.layers.layers[active_idx].rgba;
    assert_ne!(
        &before_rgba, painted_rgba,
        "drag starting under an active tooltip must clear the tooltip and paint onto the 2D canvas"
    );
    driver.assert_layout_invariants();
}

#[test]
fn smoke_cli_driver_binary_exists_and_invalid_flag_fast_fails() {
    let bin = Path::new(CliDriver::bin_path());
    assert!(
        bin.is_file(),
        "pbrbuddy binary missing at {}",
        bin.display()
    );

    let start = std::time::Instant::now();
    let output = CliDriver::run(&["--e2e-smoke-invalid-flag"]);
    let elapsed = start.elapsed();

    assert!(
        elapsed < Duration::from_secs(5),
        "CLI invocation took too long ({elapsed:?}), possible GUI hang"
    );
    assert!(
        !output.status.success(),
        "unknown flag must fail with non-zero exit status"
    );
    assert!(
        !output.stderr.is_empty() || !output.stdout.is_empty(),
        "CLI failure must produce diagnostic stdout or stderr output"
    );
}

#[test]
fn smoke_fixture_factory_textures_wrap_continuity_and_companion_maps() {
    let (w, h) = (64u32, 64u32);
    let expected_len = (w as usize) * (h as usize) * 4;

    let checker = FixtureFactory::checkerboard_rgba(w, h, 8);
    let gradient = FixtureFactory::gradient_rgba(w, h);
    let brick = FixtureFactory::brick_rgba(w, h);
    let noisy = FixtureFactory::noisy_photo_rgba(w, h, 42);
    let island = FixtureFactory::alpha_island_rgba(w, h);
    let seamless = FixtureFactory::seamless_tile_rgba(w, h);

    for (name, buf) in [
        ("checkerboard", &checker),
        ("gradient", &gradient),
        ("brick", &brick),
        ("noisy_photo", &noisy),
        ("alpha_island", &island),
        ("seamless_tile", &seamless),
    ] {
        assert_eq!(buf.len(), expected_len, "{name} buffer length mismatch");
        FixtureFactory::assert_nontrivial_variance(buf, 32);
    }

    assert!(
        island.chunks_exact(4).any(|px| px[3] == 0)
            && island.chunks_exact(4).any(|px| px[3] == 255),
        "alpha_island_rgba must contain both fully transparent and fully opaque pixels"
    );

    FixtureFactory::assert_edge_wrap_continuity(&seamless, w, h, 14.0);
    let grad_seam_err = std::panic::catch_unwind(|| {
        FixtureFactory::assert_edge_wrap_continuity(&gradient, w, h, 14.0);
    });
    assert!(
        grad_seam_err.is_err(),
        "gradient_rgba must fail edge wrap continuity check"
    );

    let ws = FixtureWorkspace::new();
    for ext in ["png", "jpg", "bmp"] {
        let dir = ws.join(ext);
        let paths = FixtureFactory::create_companion_maps(&dir, "wall", w, h, ext)
            .expect("create companion maps");
        for map_path in [
            &paths.albedo,
            &paths.normal,
            &paths.roughness,
            &paths.height,
            &paths.ao,
        ] {
            let decoded = FixtureFactory::validate_image_auto(map_path, w, h)
                .expect("validate companion map");
            FixtureFactory::assert_nontrivial_variance(&decoded.rgba, 12);
            if ext == "png" && map_path == &paths.height {
                assert!(decoded.is_l16, "PNG height companion map must be 16-bit L16");
            }
        }
    }
}

#[test]
fn smoke_fixture_factory_tga_roundtrip_and_pbrb_patch() {
    let ws = FixtureWorkspace::new();
    let (w, h) = (32u32, 24u32);

    // Pure-Rust TGA RGBA32 write + read roundtrip
    let rgba = FixtureFactory::checkerboard_rgba(w, h, 4);
    let tga_rgba_path = ws.join("checker.tga");
    FixtureFactory::write_image_rgba(&tga_rgba_path, w, h, &rgba).expect("write RGBA TGA");
    let decoded_rgba = FixtureFactory::validate_tga(&tga_rgba_path, w, h).expect("validate RGBA TGA");
    assert_eq!(decoded_rgba.rgba, rgba, "TGA RGBA32 roundtrip must be lossless");

    // Pure-Rust TGA Gray8 write + read roundtrip
    let gray: Vec<u8> = (0..(w * h)).map(|i| ((i * 7) % 256) as u8).collect();
    let tga_gray_path = ws.join("height.tga");
    FixtureFactory::write_image_luma8(&tga_gray_path, w, h, &gray).expect("write Gray8 TGA");
    let decoded_gray = FixtureFactory::validate_tga(&tga_gray_path, w, h).expect("validate Gray8 TGA");
    for (i, &g) in gray.iter().enumerate() {
        assert_eq!(&decoded_gray.rgba[i * 4..i * 4 + 4], &[g, g, g, 255]);
    }

    // Synthetic RLE 2x2 TGA byte-stream validation (image_type = 10, 24-bit BGR)
    let rle_bytes: Vec<u8> = vec![
        0, 0, 10, 0, 0, 0, 0, 0, 0, 0, 0, 0, // header start
        2, 0, // width = 2
        2, 0, // height = 2
        24,   // 24 bpp
        0x20, // top-down
        0x81, 10, 20, 30, // RLE run of 2 pixels: RGB(30,20,10)
        0x01, 40, 50, 60, 70, 80, 90, // raw 2 pixels: RGB(60,50,40), RGB(90,80,70)
    ];
    let decoded_rle =
        FixtureFactory::validate_tga_bytes(&rle_bytes, 2, 2).expect("decode synthetic RLE TGA");
    assert_eq!(
        decoded_rle.rgba,
        vec![
            30, 20, 10, 255, 30, 20, 10, 255, 60, 50, 40, 255, 90, 80, 70, 255
        ]
    );

    // 16-bit grayscale La8 TGA decode (image_type = 3, bpp = 16, descriptor = 0x28 -> [L, L, L, A])
    let la8_tga: Vec<u8> = vec![
        0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, // uncompressed grayscale
        2, 0, // width = 2
        1, 0, // height = 1
        16,   // 16 bpp
        0x28, // top-down (0x20) + 8-bit alpha (0x08)
        15, 200, // L=15, A=200
        240, 64, // L=240, A=64
    ];
    let decoded_la8 =
        FixtureFactory::validate_tga_bytes(&la8_tga, 2, 1).expect("decode La8 16-bit grayscale TGA");
    assert_eq!(
        decoded_la8.rgba,
        vec![15, 15, 15, 200, 240, 240, 240, 64]
    );

    // Incompatible (image_type, bpp_bits) combinations must be rejected.
    let bad_color_8bpp: Vec<u8> = vec![
        0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, // true-color (2)
        1, 0, 1, 0, 8, 0x20, 128, // invalid 8 bpp for true-color
    ];
    assert!(
        FixtureFactory::validate_tga_bytes(&bad_color_8bpp, 1, 1).is_err(),
        "(image_type=2, bpp=8) must be rejected"
    );

    let bad_gray_24bpp: Vec<u8> = vec![
        0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, // grayscale (3)
        1, 0, 1, 0, 24, 0x20, 10, 20, 30, // invalid 24 bpp for grayscale
    ];
    assert!(
        FixtureFactory::validate_tga_bytes(&bad_gray_24bpp, 1, 1).is_err(),
        "(image_type=3, bpp=24) must be rejected"
    );

    // .pbrb build + opaque JSON patch + load_project roundtrip
    let pbrb_path = ws.join("smoke.pbrb");
    let tex = FixtureFactory::seamless_tile_rgba(32, 32);
    FixtureFactory::build_pbrb_project(&pbrb_path, "initial_name", 32, 32, tex)
        .expect("build .pbrb project");

    let raw_bytes = std::fs::read(&pbrb_path).expect("read .pbrb bytes");
    assert!(raw_bytes.starts_with(PBRB_MAGIC), ".pbrb must start with PBRB0001 magic");

    FixtureFactory::patch_pbrb_json(&pbrb_path, |val| {
        val["name"] = serde_json::json!("patched_name");
        val["e2e_future_compat_flag"] = serde_json::json!(true);
    })
    .expect("patch .pbrb JSON");

    let json = FixtureFactory::read_pbrb_json(&pbrb_path).expect("read patched .pbrb JSON");
    assert_eq!(json["name"], "patched_name");
    assert_eq!(json["e2e_future_compat_flag"], true);

    let loaded = load_project(&pbrb_path).expect("load_project must ignore unknown fields cleanly");
    assert_eq!(loaded.name, "patched_name");
    assert_eq!(loaded.width, 32);
    assert_eq!(loaded.height, 32);
}
