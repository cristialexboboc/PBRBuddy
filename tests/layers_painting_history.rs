use image::{ImageBuffer, ImageFormat, Rgba};
use pbrbuddy::brushes::{bundled_alphas, BUNDLED_ALPHA_ATTRIBUTION};
use pbrbuddy::history::UndoHistory;
use pbrbuddy::pbr::generate_sample_crate_texture;
use pbrbuddy::types::{
    BlendMode, BrushAlpha, BrushTool, ChannelId, ChannelMask, ChannelParams, DitherMode,
    ImportedScene, ImportedTexture, LayerKind, LayerStack, PaintMaterial, PalettePreset,
    ResizeFilter, RetroFilterSettings, TabletSettings,
};

fn solid_rgba(w: u32, h: u32, px: [u8; 4]) -> Vec<u8> {
    px.repeat((w * h) as usize)
}

#[test]
fn multi_base_imported_textures_and_channel_visibility_compositing() {
    let mut stack = LayerStack::new_with_base(8, 8, "BaseWood", solid_rgba(8, 8, [100, 60, 30, 255]));
    let base2 = stack.add_base_layer(
        "BaseMetalDiffuseOnly",
        solid_rgba(8, 8, [220, 220, 220, 255]),
        ChannelMask::diffuse_only(),
    );
    assert_eq!(base2, 1);

    let params = ChannelParams::default();
    let maps_both = stack.composite(&params);
    // Base2 overrides diffuse to [220, 220, 220], while leaving height/roughness from BaseWood
    assert_eq!(&maps_both.diffuse[0..4], &[220, 220, 220, 255]);
    let base1_only = LayerStack::new_with_base(8, 8, "Wood", solid_rgba(8, 8, [100, 60, 30, 255]))
        .composite(&params);
    assert!((maps_both.height_map[0] - base1_only.height_map[0]).abs() < 1e-5);

    // Hide Base2 -> diffuse reverts to BaseWood
    assert!(stack.set_visibility(base2, false));
    let maps_hidden = stack.composite(&params);
    assert_eq!(&maps_hidden.diffuse[0..4], &[100, 60, 30, 255]);

    // Toggle channel on Fill layer
    let fill_mat = PaintMaterial {
        color: [20, 200, 40, 255],
        height: 0.9,
        roughness: 0.2,
        metallic: 0.85,
        ao: 0.5,
        emission: [0.0, 1.0, 0.2],
    };
    let fill_idx = stack.add_fill_layer("GreenGlow", fill_mat, ChannelMask::all());
    let maps_fill = stack.composite(&params);
    assert_eq!(&maps_fill.diffuse[0..4], &[20, 200, 40, 255]);
    assert!((maps_fill.metallic[0] - 0.85).abs() < 1e-4);
    assert!((maps_fill.emission[0][1] - 1.0).abs() < 1e-4);

    assert!(stack.toggle_channel(fill_idx, ChannelId::Metallic));
    let maps_no_metal = stack.composite(&params);
    assert!((maps_no_metal.metallic[0] - base1_only.metallic[0]).abs() < 1e-4);

    // Apply imported textures with ORM / Normal / Emission overrides
    let mut scene = ImportedScene::default();
    scene.diffuse_texture = Some(ImportedTexture {
        name: "ImpDiff".to_string(),
        width: 4,
        height: 4,
        rgba: solid_rgba(4, 4, [150, 150, 160, 255]),
    });
    scene.orm_texture = Some(ImportedTexture {
        name: "ImpORM".to_string(),
        width: 4,
        height: 4,
        rgba: solid_rgba(4, 4, [51, 153, 255, 255]), // AO=0.2, Rough=0.6, Metal=1.0
    });
    scene.normal_texture = Some(ImportedTexture {
        name: "ImpNrm".to_string(),
        width: 4,
        height: 4,
        rgba: solid_rgba(4, 4, [128, 128, 255, 255]),
    });
    scene.emission_texture = Some(ImportedTexture {
        name: "ImpEmi".to_string(),
        width: 4,
        height: 4,
        rgba: solid_rgba(4, 4, [255, 0, 128, 255]),
    });

    let mut imp_stack = LayerStack::new_with_base(8, 8, "Empty", solid_rgba(8, 8, [0, 0, 0, 255]));
    imp_stack.apply_imported_textures(&scene);
    let imp_maps = imp_stack.composite(&params);
    assert!((imp_maps.ao[0] - 0.2).abs() < 0.02);
    assert!((imp_maps.roughness[0] - 0.6).abs() < 0.02);
    assert!((imp_maps.metallic[0] - 1.0).abs() < 1e-4);
    assert!((imp_maps.emission[0][0] - 1.0).abs() < 1e-4);
}

#[test]
fn non_paint_layer_guard_and_mask_painting() {
    let mut stack = LayerStack::new_with_base(16, 16, "Base", solid_rgba(16, 16, [80, 80, 80, 255]));
    let fill_idx = stack.add_fill_layer("Fill", PaintMaterial::default(), ChannelMask::all());
    let flt_idx = stack.add_filter_layer("Filter", RetroFilterSettings::default(), ChannelMask::all());
    let mat = PaintMaterial {
        color: [255, 40, 20, 255],
        ..PaintMaterial::default()
    };
    let tablet = TabletSettings::default();

    // Base, Fill, Filter must reject painting when edit_mask == false
    for idx in [0, fill_idx, flt_idx] {
        stack.selected_index = idx;
        assert_ne!(stack.layers[idx].kind, LayerKind::Paint);
        let before = stack.layers[idx].rgba.clone();
        assert!(!stack.paint_dab(8.0, 8.0, BrushTool::PixelHard, &mat, 4.0, 1.0, 1.0, &tablet, None, true, false));
        assert!(!stack.paint_stroke(&[[2.0, 2.0], [6.0, 6.0]], &[1.0, 1.0], BrushTool::Soft, &mat, 3.0, 1.0, &tablet, None, true, false));
        assert!(!stack.paint_line(1.0, 1.0, 5.0, 5.0, BrushTool::Line, &mat, 2.0, 1.0, 1.0, &tablet, None, true, false));
        assert!(!stack.paint_rect(1, 1, 6, 6, true, BrushTool::Rect, &mat, 2.0, 1.0, 1.0, &tablet, None, true, false));
        assert!(!stack.flood_fill(4, 4, [255, 0, 0, 255], 5, true));
        assert_eq!(stack.layers[idx].rgba, before);
    }

    // Add mask to Fill layer -> mask painting succeeds and attenuates Fill in composite()
    stack.selected_index = fill_idx;
    assert!(stack.add_mask(fill_idx, 0)); // start fully masked out
    let base_maps = LayerStack::new_with_base(16, 16, "Base", solid_rgba(16, 16, [80, 80, 80, 255]))
        .composite(&ChannelParams::default());
    let masked_out = stack.composite(&ChannelParams::default());
    assert_eq!(masked_out.diffuse, base_maps.diffuse);

    let white = PaintMaterial {
        color: [255, 255, 255, 255],
        ..PaintMaterial::default()
    };
    assert!(stack.paint_dab(8.0, 8.0, BrushTool::Mask, &white, 3.0, 1.0, 1.0, &tablet, None, true, true));
    assert_eq!(stack.layers[fill_idx].mask.as_ref().unwrap()[8 * 16 + 8], 255);
    let revealed = stack.composite(&ChannelParams::default());
    assert_eq!(&revealed.diffuse[(8 * 16 + 8) * 4..(8 * 16 + 8) * 4 + 4], &[196, 122, 58, 255]);
    assert_eq!(&revealed.diffuse[0..4], &[80, 80, 80, 255]);

    assert!(stack.remove_mask(fill_idx));
    assert!(!stack.remove_mask(fill_idx));
}

#[test]
fn mid_stack_filter_preserves_dimensions_and_stack_resize_converts_cleanly() {
    let tex = generate_sample_crate_texture(16, 16);
    let mut stack = LayerStack::new_with_base(16, 16, "Crate", tex);

    // Mid-stack filter specifies target_size=(64, 64), which must NOT alter stack output dims
    let filter = RetroFilterSettings {
        pixelizer_enabled: true,
        pixel_size: 8,
        target_size: Some((64, 64)),
        resize_filter: ResizeFilter::Nearest,
        dither_enabled: true,
        palette: PalettePreset::GameBoy,
        dither_mode: DitherMode::Bayer4x4,
        dither_strength: 0.75,
        dither_channels: ChannelMask::all(),
        seamless_wrap: true,
        uv_dilation_enabled: false,
        uv_dilation_px: 2,
        ..RetroFilterSettings::default()
    };
    stack.add_filter_layer("Retro", filter, ChannelMask::all());
    let paint_idx = stack.add_paint_layer("Decal", ChannelMask::all());
    stack.add_mask(paint_idx, 200);

    let maps = stack.composite(&ChannelParams::default());
    assert_eq!((maps.width, maps.height), (16, 16));
    assert_eq!(maps.diffuse.len(), 16 * 16 * 4);

    // Explicit LayerStack::resize converts stack & all layer buffers/masks cleanly
    stack.resize(32, 24, ResizeFilter::Bilinear);
    assert_eq!((stack.width, stack.height), (32, 24));
    assert_eq!(stack.layers[0].rgba.len(), 32 * 24 * 4);
    assert_eq!(stack.layers[paint_idx].rgba.len(), 32 * 24 * 4);
    assert_eq!(stack.layers[paint_idx].mask.as_ref().unwrap().len(), 32 * 24);
    let resized_maps = stack.composite(&ChannelParams::default());
    assert_eq!((resized_maps.width, resized_maps.height), (32, 24));
}

#[test]
fn painting_with_bundled_and_custom_png_alphas_seamless_fill_and_tablet_scaling() {
    // Verify 6 bundled CC0 alphas & non-empty attribution
    assert!(!BUNDLED_ALPHA_ATTRIBUTION.trim().is_empty());
    let alphas = bundled_alphas();
    assert_eq!(alphas.len(), 6);
    for a in &alphas {
        assert!(!a.attribution.trim().is_empty());
        assert_eq!(a.mask.len(), (a.width * a.height) as usize);
    }

    // Create custom PNG alpha in memory and load via BrushAlpha::from_png_bytes
    let img = ImageBuffer::from_fn(8, 8, |x, y| {
        let v = if (2..=5).contains(&x) && (2..=5).contains(&y) { 255 } else { 0 };
        Rgba([v, v, v, 255])
    });
    let mut png_bytes = Vec::new();
    image::DynamicImage::ImageRgba8(img)
        .write_to(&mut std::io::Cursor::new(&mut png_bytes), ImageFormat::Png)
        .unwrap();
    let custom_alpha = BrushAlpha::from_png_bytes("CustomBox", &png_bytes, "CC0").unwrap();
    assert!(custom_alpha.sample(0.5, 0.5) > 0.9);
    assert!(custom_alpha.sample(0.0, 0.0) < 0.1);

    // Tablet pressure scaling
    let mut tablet = TabletSettings::default();
    tablet.curve_gamma = 2.0;
    assert!(tablet.effective_size(12.0, 0.3) < tablet.effective_size(12.0, 1.0));
    assert!(tablet.effective_opacity(1.0, 0.3) < tablet.effective_opacity(1.0, 1.0));
    tablet.manual_pressure_override = Some(0.5);
    assert!((tablet.effective_pressure(0.1) - 0.25).abs() < 1e-5);
    tablet.manual_pressure_override = None;

    // Seamless painting across x=0 wraps to x=15
    let mut stack = LayerStack::new_with_base(16, 16, "Base", solid_rgba(16, 16, [30, 30, 30, 255]));
    let p_idx = stack.add_paint_layer("Paint", ChannelMask::all());
    let mat = PaintMaterial {
        color: [240, 110, 40, 255],
        ..PaintMaterial::default()
    };
    assert!(stack.paint_dab(
        0.0,
        8.0,
        BrushTool::AlphaStamp,
        &mat,
        6.0,
        1.0,
        1.0,
        &tablet,
        Some(&custom_alpha),
        true,
        false
    ));
    let wrapped_right = (8 * 16 + 15) * 4;
    assert!(stack.layers[p_idx].rgba[wrapped_right + 3] > 0);

    // Eyedropper reads composited pixel
    assert!(stack.paint_dab(0.0, 8.0, BrushTool::PixelHard, &mat, 3.0, 1.0, 1.0, &tablet, None, true, false));
    assert_eq!(stack.pick_color(15, 8, true), [240, 110, 40, 255]);

    // Flood fill & Eraser
    let p2 = stack.add_paint_layer("FillTarget", ChannelMask::diffuse_only());
    assert!(stack.flood_fill(4, 4, [15, 190, 65, 255], 0, true));
    assert_eq!(&stack.layers[p2].rgba[0..4], &[15, 190, 65, 255]);
    assert!(stack.paint_dab(4.0, 4.0, BrushTool::Eraser, &mat, 1.0, 1.0, 1.0, &tablet, None, true, false));
    assert_eq!(stack.layers[p2].rgba[(4 * 16 + 4) * 4 + 3], 0);
}

#[test]
fn bounded_undo_history_restores_exact_layer_and_pixel_state() {
    let mut stack = LayerStack::new_with_base(8, 8, "Base", solid_rgba(8, 8, [50, 50, 50, 255]));
    let paint_idx = stack.add_paint_layer("Paint", ChannelMask::all());
    stack.set_blend_mode(paint_idx, BlendMode::Normal);
    let mut history = UndoHistory::new(2);
    let tablet = TabletSettings::default();
    let mat1 = PaintMaterial {
        color: [200, 10, 10, 255],
        ..PaintMaterial::default()
    };
    let mat2 = PaintMaterial {
        color: [10, 200, 10, 255],
        ..PaintMaterial::default()
    };
    let mat3 = PaintMaterial {
        color: [10, 10, 200, 255],
        ..PaintMaterial::default()
    };

    // Push 3 snapshots into capacity=2 history -> oldest is dropped
    history.push_snapshot(&stack);
    stack.paint_dab(2.0, 2.0, BrushTool::PixelHard, &mat1, 1.0, 1.0, 1.0, &tablet, None, true, false);
    let state_after_1 = stack.clone();

    history.push_snapshot(&stack);
    stack.paint_dab(3.0, 3.0, BrushTool::PixelHard, &mat2, 1.0, 1.0, 1.0, &tablet, None, true, false);
    let state_after_2 = stack.clone();

    history.push_snapshot(&stack);
    stack.paint_dab(4.0, 4.0, BrushTool::PixelHard, &mat3, 1.0, 1.0, 1.0, &tablet, None, true, false);
    let state_after_3 = stack.clone();

    assert_eq!(history.undo_stack.len(), 2);

    assert!(history.undo(&mut stack));
    assert_eq!(stack, state_after_2);

    assert!(history.undo(&mut stack));
    assert_eq!(stack, state_after_1);

    // Capacity cap reached: cannot undo past state_after_1
    assert!(!history.undo(&mut stack));

    assert!(history.redo(&mut stack));
    assert_eq!(stack, state_after_2);

    assert!(history.redo(&mut stack));
    assert_eq!(stack, state_after_3);
    assert!(!history.can_redo());
}
