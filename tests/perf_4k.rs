use std::time::Instant;

use pbrbuddy::filters::{apply_palette_dither, apply_uv_dilation, palette_colors};
use pbrbuddy::gl_viewport::GlViewportScene;
use pbrbuddy::history::{PatchTarget, UndoHistory};
use pbrbuddy::layers::CompositeCache;
use pbrbuddy::mesh::create_primitive;
use pbrbuddy::pbr::{derive_pbr_maps_into, downsample_rgba_proxy, solo_channel_rect};
use pbrbuddy::types::{
    BrushTool, ChannelId, ChannelMask, ChannelParams, DitherMode, LayerStack, MeshPrimitive,
    PaintMaterial, PalettePreset, PbrGeneratorOptions, PbrMaps, RetroFilterSettings, TabletSettings,
    Viewport3DState, ViewportOptions,
};

#[test]
fn perf_4k_tile_undo_memory_and_speed() {
    let w = 4096u32;
    let h = 4096u32;
    let base_rgba = vec![96u8; (w as usize) * (h as usize) * 4];
    let mut stack = LayerStack::new_with_base(w, h, "Base4K", base_rgba);
    let paint_idx = stack.add_paint_layer("Paint4K", ChannelMask::all());

    let mut hist = UndoHistory::new(30);
    let tablet = TabletSettings::default();
    let mat = PaintMaterial {
        color: [220, 80, 40, 255],
        height: 0.85,
        roughness: 0.3,
        metallic: 0.5,
        ao: 0.9,
        emission: [0.0, 0.0, 0.0],
    };

    // Simulate 30 brush strokes of radius 50px (size 100px) using streaming TilePatch
    for i in 0..30u32 {
        let cx = 200.0 + (i % 10) as f32 * 350.0;
        let cy = 200.0 + (i / 10) as f32 * 1000.0;
        hist.begin_tile_patch(&stack, paint_idx, PatchTarget::Rgba);
        let x0 = (cx - 55.0).max(0.0) as u32;
        let y0 = (cy - 55.0).max(0.0) as u32;
        let x1 = (cx + 55.0).min((w - 1) as f32) as u32;
        let y1 = (cy + 55.0).min((h - 1) as f32) as u32;
        hist.capture_tile_region(&stack.layers[paint_idx], x0, y0, x1, y1);
        assert!(stack
            .paint_dab_ex(
                cx,
                cy,
                BrushTool::PixelHard,
                &mat,
                100.0,
                1.0,
                1.0,
                &tablet,
                None,
                true,
                false,
                false,
            )
            .is_some());
        assert!(hist.commit_tile_patch());
    }

    assert_eq!(hist.undo_stack.len(), 30);
    let mem = hist.approx_memory_bytes();
    assert!(
        mem < 64 * 1024 * 1024,
        "30 4K brush strokes exceeded 64 MB budget: {mem} bytes"
    );

    // Record final corner sample & verify bit-exact undo/redo within time budget
    let sample_idx = ((200usize) * (w as usize) + 200usize) * 4;
    let painted_px = stack.layers[paint_idx].rgba[sample_idx..sample_idx + 4].to_vec();
    assert_eq!(painted_px, [220, 80, 40, 255]);

    let t_undo = Instant::now();
    for _ in 0..30 {
        assert!(hist.undo(&mut stack));
    }
    let undo_ms = t_undo.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(&stack.layers[paint_idx].rgba[sample_idx..sample_idx + 4], &[0, 0, 0, 0]);
    assert!(
        undo_ms < 300.0,
        "30 4K tile undos took too long: {undo_ms:.2} ms"
    );

    let t_redo = Instant::now();
    for _ in 0..30 {
        assert!(hist.redo(&mut stack));
    }
    let redo_ms = t_redo.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(
        &stack.layers[paint_idx].rgba[sample_idx..sample_idx + 4],
        &painted_px[..]
    );
    assert!(
        redo_ms < 300.0,
        "30 4K tile redos took too long: {redo_ms:.2} ms"
    );

    // Verify structural SparseStack shares Base layer via Arc without 64 MB duplication
    hist.push_snapshot(&stack);
    let mem_after_first_sparse = hist.approx_memory_bytes();
    stack.rename_layer(paint_idx, "PaintRenamed");
    hist.push_snapshot(&stack);
    let mem_after_second_sparse = hist.approx_memory_bytes();
    // Only the modified Paint layer (64 MB) is cloned on the 2nd snapshot; Base (64 MB) is shared!
    assert!(
        mem_after_second_sparse - mem_after_first_sparse < 72 * 1024 * 1024,
        "SparseStack duplicated unchanged 4K Base layer: delta = {} bytes",
        mem_after_second_sparse - mem_after_first_sparse
    );
}

#[test]
fn perf_4k_composite_rect_bit_exact_and_fast() {
    // Bit-exactness test on a 128x128 stack including seamless edge wrap & lower/upper layers
    for seamless in [true, false] {
        let mut base_rgba = vec![0u8; 128 * 128 * 4];
        for y in 0..128 {
            for x in 0..128 {
                let p = (y * 128 + x) * 4;
                base_rgba[p] = ((x * 7 + y * 3) & 255) as u8;
                base_rgba[p + 1] = ((x * 3 + y * 11) & 255) as u8;
                base_rgba[p + 2] = ((x * 5 + y * 5) & 255) as u8;
                base_rgba[p + 3] = 255;
            }
        }
        let mut stack = LayerStack::new_with_base(128, 128, "Base", base_rgba);
        let fill_idx = stack.add_fill_layer(
            "Tint",
            PaintMaterial {
                color: [100, 120, 140, 90],
                height: 0.7,
                roughness: 0.4,
                metallic: 0.2,
                ao: 0.9,
                emission: [0.0, 0.0, 0.0],
            },
            ChannelMask::all(),
        );
        assert_eq!(fill_idx, 1);
        let p_idx = stack.add_paint_layer("Paint", ChannelMask::all());
        let upper_fill = stack.add_fill_layer(
            "UpperTint",
            PaintMaterial {
                color: [220, 200, 180, 64],
                height: 0.85,
                roughness: 0.3,
                metallic: 0.1,
                ao: 1.0,
                emission: [0.0, 0.0, 0.0],
            },
            ChannelMask::all(),
        );
        assert_eq!(upper_fill, 3);
        stack.selected_index = p_idx;

        let mut params = ChannelParams::default();
        params.seamless = seamless;
        let opts = PbrGeneratorOptions::default();
        let mask = ChannelMask::all();

        let mut cache = CompositeCache::new();
        let mut incremental = PbrMaps::neutral(0, 0);
        stack.composite_with_cache_into(&params, &opts, &mask, &mut cache, &mut incremental);

        let tablet = TabletSettings::default();
        let mat = PaintMaterial {
            color: [240, 60, 30, 255],
            height: 0.95,
            roughness: 0.2,
            metallic: 0.8,
            ao: 0.8,
            emission: [0.2, 0.8, 0.3],
        };

        // Paint interior and border-crossing dabs
        for &(cx, cy) in &[(64.0f32, 64.0f32), (0.0, 64.0), (127.0, 127.0)] {
            let dirty = stack
                .paint_dab_ex(
                    cx,
                    cy,
                    BrushTool::PixelHard,
                    &mat,
                    7.0,
                    0.85,
                    1.0,
                    &tablet,
                    None,
                    seamless,
                    false,
                    false,
                )
                .expect("painted dab");
            let updated_rect = stack.composite_rect_into(
                &params,
                &opts,
                &mask,
                dirty,
                &mut cache,
                &mut incremental,
            );
            assert!(updated_rect[2] > 0 && updated_rect[3] > 0);
            let reference = stack.composite(&params);
            assert_eq!(incremental.diffuse, reference.diffuse);
            assert_eq!(incremental.height_map, reference.height_map);
            assert_eq!(incremental.normal, reference.normal);
            assert_eq!(incremental.roughness, reference.roughness);
            assert_eq!(incremental.metallic, reference.metallic);
            assert_eq!(incremental.ao, reference.ao);
            assert_eq!(incremental.emission, reference.emission);
        }

        // Filter layer sitting above active layer triggers full fallback cleanly and matches composite()
        stack.add_filter_layer(
            "RetroTop",
            RetroFilterSettings {
                dither_enabled: true,
                palette: PalettePreset::GameBoy,
                ..RetroFilterSettings::default()
            },
            ChannelMask::diffuse_only(),
        );
        stack.selected_index = p_idx;
        let dirty2 = stack
            .paint_dab_ex(
                32.0,
                32.0,
                BrushTool::PixelHard,
                &mat,
                5.0,
                1.0,
                1.0,
                &tablet,
                None,
                seamless,
                false,
                false,
            )
            .unwrap();
        let fallback_rect = stack.composite_rect_into(
            &params,
            &opts,
            &mask,
            dirty2,
            &mut cache,
            &mut incremental,
        );
        assert_eq!(fallback_rect, [0, 0, 128, 128]);
        let ref_after_flt = stack.composite(&params);
        assert_eq!(incremental.diffuse, ref_after_flt.diffuse);
    }

    // 4096x4096 stroke + composite_rect_into timing budget
    let w = 4096u32;
    let h = 4096u32;
    let base_4k = vec![100u8; (w as usize) * (h as usize) * 4];
    let mut stack = LayerStack::new_with_base(w, h, "Base4K", base_4k);
    let p_idx = stack.add_paint_layer("Paint4K", ChannelMask::all());
    stack.selected_index = p_idx;
    let params = ChannelParams::default();
    let opts = PbrGeneratorOptions::default();
    let mask = ChannelMask::all();
    let mut cache = CompositeCache::new();
    let mut maps_4k = PbrMaps::neutral(0, 0);
    stack.composite_with_cache_into(&params, &opts, &mask, &mut cache, &mut maps_4k);

    let tablet = TabletSettings::default();
    let mat = PaintMaterial::default();
    let t_stroke = Instant::now();
    let dirty = stack
        .paint_dab_ex(
            2048.0,
            2048.0,
            BrushTool::PixelHard,
            &mat,
            32.0,
            1.0,
            1.0,
            &tablet,
            None,
            true,
            false,
            false,
        )
        .unwrap();
    let out_rect =
        stack.composite_rect_into(&params, &opts, &mask, dirty, &mut cache, &mut maps_4k);
    let solo_patch = solo_channel_rect(&maps_4k, ChannelId::Normal, out_rect);
    let stroke_ms = t_stroke.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(solo_patch.len(), (out_rect[2] * out_rect[3] * 4) as usize);
    let budget_ms = if cfg!(debug_assertions) { 100.0 } else { 25.0 };
    assert!(
        stroke_ms < budget_ms,
        "4K dab + dirty-rect composite exceeded {budget_ms} ms budget: {stroke_ms:.2} ms"
    );
}

#[test]
fn perf_4k_uv_dilation_dither_and_proxy_pbr() {
    let w = 4096u32;
    let h = 4096u32;
    let mut img = vec![0u8; (w as usize) * (h as usize) * 4];
    // Create a UV island in the center
    for y in 1024..3072u32 {
        for x in 1024..3072u32 {
            let p = ((y as usize) * (w as usize) + (x as usize)) * 4;
            img[p] = (x & 255) as u8;
            img[p + 1] = (y & 255) as u8;
            img[p + 2] = 128;
            img[p + 3] = 255;
        }
    }

    let t_dil = Instant::now();
    let dilated = apply_uv_dilation(&img, w, h, 8, false);
    let dil_ms = t_dil.elapsed().as_secs_f64() * 1000.0;
    // 8px outside island border (x=1016, y=2048) should now be opaque
    assert_eq!(dilated[(2048 * 4096 + 1016) * 4 + 3], 255);
    assert_eq!(dilated[(2048 * 4096 + 1015) * 4 + 3], 0);
    let dil_budget = if cfg!(debug_assertions) { 2000.0 } else { 250.0 };
    assert!(
        dil_ms < dil_budget,
        "4K UV dilation (r=8) took {dil_ms:.2} ms (budget {dil_budget} ms)"
    );

    let pal = palette_colors(&PalettePreset::Hl1);
    let t_dith = Instant::now();
    let dithered = apply_palette_dither(&img, w, h, &pal, DitherMode::Bayer4x4, 0.75);
    let dith_ms = t_dith.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(dithered.len(), img.len());
    let dith_budget = if cfg!(debug_assertions) { 2500.0 } else { 300.0 };
    assert!(
        dith_ms < dith_budget,
        "4K Bayer4x4 dither took {dith_ms:.2} ms (budget {dith_budget} ms)"
    );

    // Proxy downsample + derive_pbr_maps_into
    let (proxy_rgba, pw, ph) = downsample_rgba_proxy(&img, w, h, 1024);
    assert_eq!((pw, ph), (1024, 1024));
    let mut proxy_maps = PbrMaps::neutral(0, 0);
    let t_proxy = Instant::now();
    derive_pbr_maps_into(
        &proxy_rgba,
        pw,
        ph,
        &ChannelParams::default(),
        &PbrGeneratorOptions::default(),
        &ChannelMask::all(),
        &mut proxy_maps,
    );
    let proxy_ms = t_proxy.elapsed().as_secs_f64() * 1000.0;
    assert_eq!((proxy_maps.width, proxy_maps.height), (1024, 1024));
    let proxy_budget = if cfg!(debug_assertions) { 600.0 } else { 60.0 };
    assert!(
        proxy_ms < proxy_budget,
        "1024x1024 proxy PBR derive took {proxy_ms:.2} ms (budget {proxy_budget} ms)"
    );
}

#[test]
fn gl_viewport_sync_scene_partial_unions_dirty_rects_and_falls_back() {
    let scene = GlViewportScene::new();
    let cube = create_primitive(MeshPrimitive::Cube);
    let mut maps = PbrMaps::neutral(64, 64);
    let vp = Viewport3DState::default();
    let opts = ViewportOptions::default();
    let mask = ChannelMask::all();

    // Initial full sync (version 1)
    scene.sync_scene_partial(
        std::slice::from_ref(&cube),
        1,
        &maps,
        1,
        None,
        &vp,
        &opts,
        &mask,
        [18, 20, 16],
        1.0,
    );
    assert!(scene.pending_full_upload());
    assert_eq!(scene.pending_dirty_rect(), None);
    scene.mark_uploaded_for_test();

    // Contiguous updates with dirty rects union without falling back to full upload
    maps.diffuse[0] = 255;
    scene.sync_scene_partial(
        std::slice::from_ref(&cube),
        1,
        &maps,
        2,
        Some([4, 4, 8, 8]),
        &vp,
        &opts,
        &mask,
        [18, 20, 16],
        1.0,
    );
    assert!(!scene.pending_full_upload());
    assert_eq!(scene.pending_dirty_rect(), Some([4, 4, 8, 8]));

    maps.diffuse[4] = 200;
    scene.sync_scene_partial(
        std::slice::from_ref(&cube),
        1,
        &maps,
        3,
        Some([20, 12, 8, 8]),
        &vp,
        &opts,
        &mask,
        [18, 20, 16],
        1.0,
    );
    assert!(!scene.pending_full_upload());
    assert_eq!(scene.pending_dirty_rect(), Some([4, 4, 24, 16]));
    scene.mark_uploaded_for_test();

    // Version gap (3 -> 5) falls back to full upload
    scene.sync_scene_partial(
        std::slice::from_ref(&cube),
        1,
        &maps,
        5,
        Some([0, 0, 4, 4]),
        &vp,
        &opts,
        &mask,
        [18, 20, 16],
        1.0,
    );
    assert!(scene.pending_full_upload());
    scene.mark_uploaded_for_test();

    // Dimension change falls back to full upload
    maps = PbrMaps::neutral(32, 32);
    scene.sync_scene_partial(
        std::slice::from_ref(&cube),
        1,
        &maps,
        6,
        Some([0, 0, 4, 4]),
        &vp,
        &opts,
        &mask,
        [18, 20, 16],
        1.0,
    );
    assert!(scene.pending_full_upload());
}
