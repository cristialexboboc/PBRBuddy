use pbrbuddy::filters::{
    apply_emboss, apply_noise, apply_palette_dither, apply_palette_dither_ex, apply_pixelizer,
    apply_pixelizer_with_mode, apply_posterize, apply_posterize_mode, apply_retro_filters,
    palette_colors,
};
use pbrbuddy::generators::{
    generate_procedural_pbr, GeneratedPattern, ProceduralGenOptions, ProceduralPattern,
};
use pbrbuddy::history::{notify_base_overrides_mutated, notify_layer_mutated, UndoHistory};
use pbrbuddy::layers::CompositeCache;
use pbrbuddy::project::{load_project, save_project, PbrProject};
use pbrbuddy::types::{
    BaseChannelOverrides, BaseOverrideChannel, BlendMode, BrushTool, ChannelId, ChannelMask,
    ChannelParams, ColorMaskRule, ColorMatchSpace, DitherMode, ExtendedFilterOptions, Layer,
    LayerKind, LayerStack, MaskSourceChannel, NormalFilterKernel, NormalKernel, PaintMaterial,
    PalettePreset, PbrGeneratorOptions, PbrMaps, PixelizerMode, PosterizeMode, ResizeFilter,
    RetroFilterSettings, TabletSettings,
};

fn pearson_corr(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let n = a.len() as f64;
    let ma: f64 = a.iter().map(|&x| x as f64).sum::<f64>() / n;
    let mb: f64 = b.iter().map(|&x| x as f64).sum::<f64>() / n;
    let mut num = 0.0f64;
    let mut da = 0.0f64;
    let mut db = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let vx = x as f64 - ma;
        let vy = y as f64 - mb;
        num += vx * vy;
        da += vx * vx;
        db += vy * vy;
    }
    (num / (da.sqrt() * db.sqrt()).max(1e-12)) as f32
}

fn make_gradient_rgba(w: u32, h: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            let r = ((x as f32 / w.max(1) as f32) * 255.0).round() as u8;
            let g = ((y as f32 / h.max(1) as f32) * 255.0).round() as u8;
            let b = (((x + y) as f32 / (w + h).max(1) as f32) * 255.0).round() as u8;
            out.extend_from_slice(&[r, g, b, 255]);
        }
    }
    out
}

#[test]
fn f2_merge_down_into_base_preserves_non_diffuse_channels_and_overrides() {
    let w = 8u32;
    let h = 8u32;
    let count = (w * h) as usize;
    let base_rgba = vec![120, 130, 140, 255].repeat(count);
    let mut stack = LayerStack::new_with_base(w, h, "Base", base_rgba.clone());

    let paint_idx = stack.add_paint_layer(
        "Wear",
        ChannelMask {
            diffuse: false,
            height: true,
            normal: true,
            roughness: true,
            metallic: true,
            ao: true,
            emission: true,
        },
    );
    let mat = PaintMaterial {
        color: [255, 0, 0, 255],
        height: 0.90,
        roughness: 0.18,
        metallic: 0.85,
        ao: 0.65,
        emission: [0.4, 0.2, 0.8],
    };
    let tablet = TabletSettings::default();
    assert!(stack.paint_dab(
        4.0,
        4.0,
        BrushTool::PixelHard,
        &mat,
        3.0,
        1.0,
        1.0,
        &tablet,
        None,
        false,
        false,
    ));

    let params = ChannelParams {
        seamless: false,
        ..ChannelParams::default()
    };
    let opts = PbrGeneratorOptions::default();
    let before = stack.composite_ex(&params, &opts, &ChannelMask::all());

    assert!(stack.merge_down_with_options(paint_idx, &params, &opts, &[]));
    assert_eq!(stack.layers.len(), 1);
    assert!(stack.layers[0].base_overrides.is_some());

    // Because upper had diffuse == false, base diffuse must be preserved untouched
    assert_eq!(stack.layers[0].rgba, base_rgba);

    let after = stack.composite_ex(&params, &opts, &ChannelMask::all());
    assert_eq!(before.diffuse, after.diffuse);
    for i in 0..count {
        assert!(
            (before.height_map[i] - after.height_map[i]).abs() < 1e-4,
            "height mismatch at {i}: {} vs {}",
            before.height_map[i],
            after.height_map[i]
        );
        assert!(
            (before.roughness[i] - after.roughness[i]).abs() < 0.01,
            "roughness mismatch at {i}"
        );
        assert!(
            (before.metallic[i] - after.metallic[i]).abs() < 0.01,
            "metallic mismatch at {i}"
        );
        assert!(
            (before.ao[i] - after.ao[i]).abs() < 0.01,
            "ao mismatch at {i}"
        );
        for c in 0..3 {
            assert!(
                (before.normal[i][c] - after.normal[i][c]).abs() < 0.03,
                "normal[{c}] mismatch at {i}"
            );
            assert!(
                (before.emission[i][c] - after.emission[i][c]).abs() < 0.01,
                "emission[{c}] mismatch at {i}"
            );
        }
    }
}

#[test]
fn f2_merge_down_diffuse_upper_into_non_diffuse_base_preserves_black_and_pbr() {
    let w = 8u32;
    let h = 8u32;
    let count = (w * h) as usize;
    let base_grad = make_gradient_rgba(w, h);
    let params = ChannelParams {
        seamless: false,
        ..ChannelParams::default()
    };
    let opts = PbrGeneratorOptions::default();
    let tablet = TabletSettings::default();

    // Case 1: need_pbr_merge == true (Upper Paint enables diffuse + height only; Base has diffuse == false)
    {
        let mut stack = LayerStack::new_with_base(w, h, "Base", base_grad.clone());
        stack.layers[0].channels.diffuse = false;

        let paint_idx = stack.add_paint_layer(
            "Decal",
            ChannelMask {
                diffuse: true,
                height: true,
                normal: false,
                roughness: false,
                metallic: false,
                ao: false,
                emission: false,
            },
        );
        let decal_mat = PaintMaterial {
            color: [220, 40, 20, 255],
            height: 0.85,
            ..PaintMaterial::default()
        };
        assert!(stack.paint_dab(
            5.0,
            5.0,
            BrushTool::PixelHard,
            &decal_mat,
            1.0,
            1.0,
            1.0,
            &tablet,
            None,
            false,
            false,
        ));
        assert!(stack.paint_dab(
            1.0,
            1.0,
            BrushTool::PixelHard,
            &decal_mat,
            1.0,
            0.5,
            1.0,
            &tablet,
            None,
            false,
            false,
        ));

        let before = stack.composite_ex(&params, &opts, &ChannelMask::all());
        assert_eq!(&before.diffuse[0..4], &[0, 0, 0, 255]);

        assert!(stack.merge_down_with_options(paint_idx, &params, &opts, &[]));
        assert_eq!(stack.layers.len(), 1);
        assert!(stack.layers[0].channels.diffuse);

        let after = stack.composite_ex(&params, &opts, &ChannelMask::all());
        assert_eq!(after.diffuse, before.diffuse);
        for i in 0..count {
            assert!((before.height_map[i] - after.height_map[i]).abs() < 1e-4);
            assert!((before.roughness[i] - after.roughness[i]).abs() < 0.01);
            assert!((before.metallic[i] - after.metallic[i]).abs() < 0.01);
            assert!((before.ao[i] - after.ao[i]).abs() < 0.01);
            for c in 0..3 {
                assert!((before.normal[i][c] - after.normal[i][c]).abs() < 0.03);
                assert!((before.emission[i][c] - after.emission[i][c]).abs() < 0.01);
            }
        }
    }

    // Case 2: need_pbr_merge == false path (Upper is diffuse_only; Base has diffuse == false + PBR channels)
    {
        let mut stack = LayerStack::new_with_base(w, h, "Base", base_grad.clone());
        stack.layers[0].channels.diffuse = false;

        let paint_idx = stack.add_paint_layer("DiffuseOnly", ChannelMask::diffuse_only());
        let paint_mat = PaintMaterial {
            color: [30, 210, 90, 255],
            ..PaintMaterial::default()
        };
        assert!(stack.paint_dab(
            4.0,
            4.0,
            BrushTool::PixelHard,
            &paint_mat,
            2.0,
            1.0,
            1.0,
            &tablet,
            None,
            false,
            false,
        ));

        let before = stack.composite_ex(&params, &opts, &ChannelMask::all());
        assert_eq!(&before.diffuse[0..4], &[0, 0, 0, 255]);

        assert!(stack.merge_down_with_options(paint_idx, &params, &opts, &[]));
        assert_eq!(stack.layers.len(), 1);
        assert!(stack.layers[0].channels.diffuse);

        let after = stack.composite_ex(&params, &opts, &ChannelMask::all());
        assert_eq!(after.diffuse, before.diffuse);
        for i in 0..count {
            assert!((before.height_map[i] - after.height_map[i]).abs() < 1e-4);
            assert!((before.roughness[i] - after.roughness[i]).abs() < 0.01);
            assert!((before.metallic[i] - after.metallic[i]).abs() < 0.01);
            assert!((before.ao[i] - after.ao[i]).abs() < 0.01);
            for c in 0..3 {
                assert!((before.normal[i][c] - after.normal[i][c]).abs() < 0.03);
                assert!((before.emission[i][c] - after.emission[i][c]).abs() < 0.01);
            }
        }
    }

    // Case 3: Upper Fill (non-Normal BlendMode) -> Base & Upper Fill -> Paint
    {
        let mut stack = LayerStack::new_with_base(w, h, "Base", base_grad);
        let fill_mat = PaintMaterial {
            color: [180, 120, 60, 255],
            height: 0.3,
            roughness: 0.75,
            metallic: 0.4,
            ao: 0.8,
            emission: [0.2, 0.1, 0.0],
        };
        let fill_idx = stack.add_fill_layer("TintFill", fill_mat.clone(), ChannelMask::all());
        assert!(stack.set_blend_mode(fill_idx, BlendMode::Multiply));
        assert!(stack.set_opacity(fill_idx, 0.6));

        let before = stack.composite_ex(&params, &opts, &ChannelMask::all());
        assert!(stack.merge_down_with_options(fill_idx, &params, &opts, &[]));
        assert_eq!(stack.layers.len(), 1);
        let after = stack.composite_ex(&params, &opts, &ChannelMask::all());
        assert_eq!(after.diffuse, before.diffuse);
        for i in 0..count {
            assert!((before.height_map[i] - after.height_map[i]).abs() < 1e-4);
            assert!((before.roughness[i] - after.roughness[i]).abs() < 0.01);
            assert!((before.metallic[i] - after.metallic[i]).abs() < 0.01);
            assert!((before.ao[i] - after.ao[i]).abs() < 0.01);
            for c in 0..3 {
                assert!((before.emission[i][c] - after.emission[i][c]).abs() < 0.01);
            }
        }

        // Fill -> Paint
        let p_idx = stack.add_paint_layer("PaintTarget", ChannelMask::all());
        assert!(stack.paint_dab(
            4.0,
            4.0,
            BrushTool::PixelHard,
            &PaintMaterial::default(),
            3.0,
            1.0,
            1.0,
            &tablet,
            None,
            false,
            false,
        ));
        let fill_upper = stack.add_fill_layer("FillOverPaint", fill_mat, ChannelMask::all());
        assert!(stack.set_blend_mode(fill_upper, BlendMode::Normal));
        assert!(stack.set_opacity(fill_upper, 0.5));
        let before_fp = stack.composite_ex(&params, &opts, &ChannelMask::all());
        assert!(stack.merge_down_with_options(fill_upper, &params, &opts, &[]));
        assert_eq!(stack.layers.len(), 2);
        assert_eq!(stack.selected_index, p_idx);
        let after_fp = stack.composite_ex(&params, &opts, &ChannelMask::all());
        for i in 0..count {
            for c in 0..4 {
                assert!(
                    (before_fp.diffuse[i * 4 + c] as i16 - after_fp.diffuse[i * 4 + c] as i16)
                        .abs()
                        <= 2
                );
            }
            assert!((before_fp.height_map[i] - after_fp.height_map[i]).abs() < 0.01);
            assert!((before_fp.roughness[i] - after_fp.roughness[i]).abs() < 0.02);
            assert!((before_fp.metallic[i] - after_fp.metallic[i]).abs() < 0.02);
        }
    }
}

#[test]
fn f2_merge_down_paint_onto_paint_preserves_heterogeneous_materials() {
    let w = 8u32;
    let h = 8u32;
    let count = (w * h) as usize;
    let mut stack = LayerStack::new_with_base(w, h, "Base", vec![100, 100, 100, 255].repeat(count));

    let p1 = stack.add_paint_layer("Rust", ChannelMask::all());
    let tablet = TabletSettings::default();
    let rust_mat = PaintMaterial {
        color: [160, 70, 30, 255],
        height: 0.72,
        roughness: 0.88,
        metallic: 0.05,
        ao: 0.85,
        emission: [0.0, 0.0, 0.0],
    };
    assert!(stack.paint_dab(
        1.0,
        1.0,
        BrushTool::PixelHard,
        &rust_mat,
        3.0,
        1.0,
        1.0,
        &tablet,
        None,
        false,
        false,
    ));

    let p2 = stack.add_paint_layer("Chrome", ChannelMask::all());
    let chrome_mat = PaintMaterial {
        color: [220, 225, 235, 255],
        height: 0.92,
        roughness: 0.12,
        metallic: 0.96,
        ao: 1.0,
        emission: [0.1, 0.3, 0.5],
    };
    assert!(stack.paint_dab(
        6.0,
        6.0,
        BrushTool::PixelHard,
        &chrome_mat,
        3.0,
        1.0,
        1.0,
        &tablet,
        None,
        false,
        false,
    ));
    stack.set_opacity(p2, 0.8);
    stack.add_mask(p2, 200);

    let params = ChannelParams {
        seamless: false,
        ..ChannelParams::default()
    };
    let opts = PbrGeneratorOptions::default();
    let before = stack.composite_ex(&params, &opts, &ChannelMask::all());

    assert!(stack.merge_down_with_options(p2, &params, &opts, &[]));
    assert_eq!(stack.layers.len(), 2);
    assert_eq!(stack.selected_index, p1);
    assert!(stack.layers[p1].base_overrides.is_some());

    let after = stack.composite_ex(&params, &opts, &ChannelMask::all());
    for i in 0..count {
        for c in 0..4 {
            assert!(
                (before.diffuse[i * 4 + c] as i16 - after.diffuse[i * 4 + c] as i16).abs() <= 2
            );
        }
        assert!((before.height_map[i] - after.height_map[i]).abs() < 0.01);
        assert!((before.roughness[i] - after.roughness[i]).abs() < 0.02);
        assert!((before.metallic[i] - after.metallic[i]).abs() < 0.02);
        assert!((before.ao[i] - after.ao[i]).abs() < 0.03);
        for c in 0..3 {
            assert!((before.emission[i][c] - after.emission[i][c]).abs() < 0.02);
        }
    }
}

#[test]
fn f2_flatten_visible_with_options_honors_options_rules_and_r16_height_precision() {
    let w = 64u32;
    let h = 16u32;
    let count = (w * h) as usize;
    let mut diffuse = Vec::with_capacity(count * 4);
    for _y in 0..h {
        for x in 0..w {
            let v = ((x as f32 / (w - 1) as f32) * 255.0).round() as u8;
            diffuse.extend_from_slice(&[v, v, v, 255]);
        }
    }
    let mut stack = LayerStack::new_with_base(w, h, "Base", diffuse);

    // Inject smooth 16-bit ramp (> 256 levels across 1024 pixels)
    let r16_ramp: Vec<u16> = (0..count)
        .map(|i| ((i as f32 / (count - 1) as f32) * 65535.0).round() as u16)
        .collect();
    assert!(stack.set_base_override_height_r16(0, &r16_ramp, w, h, ResizeFilter::Nearest));

    let params = ChannelParams::default();
    let opts = PbrGeneratorOptions {
        roughness_min: 0.20,
        roughness_max: 0.80,
        ..PbrGeneratorOptions::default()
    };
    let mat_mask = ChannelMask {
        diffuse: true,
        height: true,
        normal: true,
        roughness: true,
        metallic: false,
        ao: true,
        emission: true,
    };
    let rules = vec![ColorMaskRule {
        enabled: true,
        match_space: ColorMatchSpace::RgbDistance,
        target_rgb: [255, 255, 255],
        tolerance: 0.25,
        feather: 0.05,
        roughness_override: Some(0.33),
        ..ColorMaskRule::default()
    }];

    let before = {
        let mut cache = CompositeCache::new();
        let mut maps = PbrMaps::neutral(0, 0);
        stack.composite_with_cache_with_rules_into(
            &params, &opts, &mat_mask, &rules, &mut cache, &mut maps,
        );
        maps
    };

    assert!(stack.flatten_visible_with_options(&params, &opts, &mat_mask, &rules));
    assert_eq!(stack.layers.len(), 1);
    assert_eq!(stack.layers[0].channels, mat_mask);

    let ov = stack.layers[0]
        .base_overrides
        .as_ref()
        .expect("flattened base_overrides");
    let h_bytes = ov.height.as_ref().expect("R16 height override");
    assert_eq!(h_bytes.len(), count * 2, "must store R16 LE (count * 2)");

    // Verify > 256 distinct 16-bit height levels (impossible with 8-bit quantization)
    let mut distinct = std::collections::HashSet::new();
    for pair in h_bytes.chunks_exact(2) {
        distinct.insert(u16::from_le_bytes([pair[0], pair[1]]));
    }
    assert!(
        distinct.len() > 512,
        "expected > 512 R16 height levels, got {}",
        distinct.len()
    );

    // Resize & offset_canvas preserve R16 LE length & precision, and .pbrb round-trips cleanly
    let mut stack_rt = stack.clone();
    stack_rt.offset_canvas(8, 2);
    assert_eq!(
        stack_rt.layers[0]
            .base_overrides
            .as_ref()
            .unwrap()
            .height
            .as_ref()
            .unwrap()
            .len(),
        count * 2
    );
    stack_rt.resize(32, 8, ResizeFilter::Bilinear);
    assert_eq!(
        stack_rt.layers[0]
            .base_overrides
            .as_ref()
            .unwrap()
            .height
            .as_ref()
            .unwrap()
            .len(),
        32 * 8 * 2
    );

    let dir = tempfile::tempdir().unwrap();
    let pbrb_path = dir.path().join("r16_flat.pbrb");
    let proj = PbrProject::new("r16_flat", w, h, stack.clone());
    save_project(&pbrb_path, &proj).unwrap();
    let loaded = load_project(&pbrb_path).unwrap();
    assert_eq!(
        loaded.layers.layers[0]
            .base_overrides
            .as_ref()
            .unwrap()
            .height
            .as_ref()
            .unwrap()
            .len(),
        count * 2
    );

    let after = stack.composite_ex(&params, &opts, &mat_mask);
    for i in 0..count {
        assert!((before.height_map[i] - after.height_map[i]).abs() < 1e-4);
        assert_eq!(after.metallic[i], 0.0);
    }
}

#[test]
fn f3_paint_fill_height_delta_normal_prewitt_detail_cavity_ao_and_rect_parity() {
    let w = 24u32;
    let h = 24u32;
    let count = (w * h) as usize;
    let base_rgba = vec![128u8; count * 4];

    let mut stack = LayerStack::new_with_base(w, h, "Base", base_rgba);
    let p_idx = stack.add_paint_layer("Carve", ChannelMask::all());
    let groove_mat = PaintMaterial {
        color: [90, 90, 90, 255],
        height: 0.05,
        roughness: 0.6,
        metallic: 0.0,
        ao: 1.0,
        emission: [0.0, 0.0, 0.0],
    };
    let tablet = TabletSettings::default();
    assert!(stack.paint_dab(
        12.0,
        12.0,
        BrushTool::PixelHard,
        &groove_mat,
        5.0,
        1.0,
        1.0,
        &tablet,
        None,
        true,
        false,
    ));

    let params_scharr = ChannelParams {
        seamless: true,
        normal_kernel: NormalKernel::Scharr,
        ao_intensity: 1.5,
        ..ChannelParams::default()
    };
    let opts_scharr = PbrGeneratorOptions::default();
    let base_stack = LayerStack::new_with_base(w, h, "Base", vec![128u8; count * 4]);
    let base_maps = base_stack.composite_ex(&params_scharr, &opts_scharr, &ChannelMask::all());
    let opts_prewitt = PbrGeneratorOptions {
        normal_kernel_override: Some(NormalFilterKernel::Prewitt),
        normal_detail_strength: 1.5,
        normal_detail_radius: 1,
        ..PbrGeneratorOptions::default()
    };
    let opts_ao_multi = PbrGeneratorOptions {
        normal_kernel_override: Some(NormalFilterKernel::Prewitt),
        normal_detail_strength: 1.2,
        normal_detail_radius: 2,
        ao_radius: 3,
        ao_power: 1.6,
        ..PbrGeneratorOptions::default()
    };

    let m_scharr = stack.composite_ex(&params_scharr, &opts_scharr, &ChannelMask::all());
    let m_prewitt = stack.composite_ex(&params_scharr, &opts_prewitt, &ChannelMask::all());
    assert_ne!(
        m_scharr.normal, m_prewitt.normal,
        "Prewitt + detail_strength must alter Paint height-delta normals"
    );
    // Cavity AO along the inner rim of the carved groove (10, 12) must darken below base_maps.ao
    let groove_rim_ao = m_scharr.ao[12 * w as usize + 10];
    assert!(
        groove_rim_ao < base_maps.ao[12 * w as usize + 10] - 0.05,
        "expected cavity AO darkening along carved groove rim, got {groove_rim_ao} vs base {}",
        base_maps.ao[12 * w as usize + 10]
    );
    // Flat corner far from the dab remains untouched relative to base_maps
    assert_eq!(m_scharr.ao[0], base_maps.ao[0]);

    // Verify 100% bit-exact parity between composite_rect_with_rules_into and composite_with_cache_with_rules_into
    for seamless in [true, false] {
        let params = ChannelParams {
            seamless,
            ao_intensity: 1.3,
            ..ChannelParams::default()
        };
        for (opts, rect) in [
            (opts_prewitt.clone(), [8, 8, 9, 9]),
            (opts_ao_multi.clone(), [8, 8, 9, 9]),
        ] {
            let mut s = LayerStack::new_with_base(w, h, "Base", vec![128u8; count * 4]);
            let pid = s.add_paint_layer("Carve", ChannelMask::all());
            assert_eq!(pid, p_idx);

            let mut cache = CompositeCache::new();
            let mut rect_out = PbrMaps::neutral(0, 0);
            s.composite_with_cache_with_rules_into(
                &params,
                &opts,
                &ChannelMask::all(),
                &[],
                &mut cache,
                &mut rect_out,
            );

            assert!(s.paint_dab(
                12.0,
                12.0,
                BrushTool::PixelHard,
                &groove_mat,
                5.0,
                1.0,
                1.0,
                &tablet,
                None,
                seamless,
                false,
            ));
            let _ = s.composite_rect_with_rules_into(
                &params,
                &opts,
                &ChannelMask::all(),
                &[],
                rect,
                &mut cache,
                &mut rect_out,
            );

            let mut full_cache = CompositeCache::new();
            let mut full_out = PbrMaps::neutral(0, 0);
            s.composite_with_cache_with_rules_into(
                &params,
                &opts,
                &ChannelMask::all(),
                &[],
                &mut full_cache,
                &mut full_out,
            );

            assert_eq!(rect_out.diffuse, full_out.diffuse);
            assert_eq!(rect_out.height_map, full_out.height_map);
            assert_eq!(rect_out.normal, full_out.normal);
            assert_eq!(rect_out.roughness, full_out.roughness);
            assert_eq!(rect_out.metallic, full_out.metallic);
            assert_eq!(rect_out.ao, full_out.ao);
            assert_eq!(rect_out.emission, full_out.emission);
        }
    }

    // LayerKind::Fill also supports Prewitt override, normal_detail_strength, and cavity AO parity
    {
        let mut fill_stack = LayerStack::new_with_base(w, h, "Base", vec![128u8; count * 4]);
        let fill_idx = fill_stack.add_fill_layer("MaskedFill", groove_mat, ChannelMask::all());
        assert!(fill_stack.add_mask(fill_idx, 0));
        // Paint a square mask region at [9..15, 9..15] so the Fill height delta creates edges
        {
            let mask = fill_stack.layers[fill_idx].mask.as_mut().unwrap();
            for y in 9..15 {
                for x in 9..15 {
                    mask[(y * w + x) as usize] = 255;
                }
            }
        }
        let f_scharr = fill_stack.composite_ex(&params_scharr, &opts_scharr, &ChannelMask::all());
        let f_prewitt = fill_stack.composite_ex(&params_scharr, &opts_prewitt, &ChannelMask::all());
        assert_ne!(
            f_scharr.normal, f_prewitt.normal,
            "Prewitt + detail_strength must alter Fill height-delta normals"
        );
        // Inner rim at (9, 12) inside masked Fill groove must exhibit strong cavity AO darkening
        let fill_rim_ao = f_scharr.ao[12 * w as usize + 9];
        assert!(
            fill_rim_ao < base_maps.ao[12 * w as usize + 9] - 0.05,
            "expected cavity AO darkening along Fill mask inner rim, got {fill_rim_ao} vs base {}",
            base_maps.ao[12 * w as usize + 9]
        );
    }
}

#[test]
fn f4_per_layer_extended_filters_emboss_angle_noise_seed_and_preserve_predicate() {
    let w = 16u32;
    let h = 16u32;
    let grad = make_gradient_rgba(w, h);

    // Continuous emboss_angle_deg: 15° != 0° and 30° != 45°
    let e0 = apply_emboss(&grad, w, h, 2.0, 0.0, true);
    let e15 = apply_emboss(&grad, w, h, 2.0, 15.0, true);
    let e30 = apply_emboss(&grad, w, h, 2.0, 30.0, true);
    let e45 = apply_emboss(&grad, w, h, 2.0, 45.0, true);
    assert_ne!(e0, e15, "emboss 15 deg must differ from 0 deg");
    assert_ne!(e30, e45, "emboss 30 deg must differ from 45 deg");

    // Noise seed hardening (including seed == 0 vs seed == 1) on mid-gray input
    let mid_gray = vec![128u8; (w * h * 4) as usize];
    let n0 = apply_noise(&mid_gray, w, h, 0.5, true, 0);
    let n1 = apply_noise(&mid_gray, w, h, 0.5, true, 1);
    let n42 = apply_noise(&mid_gray, w, h, 0.5, true, 42);
    assert_ne!(n0, n1);
    assert_ne!(n1, n42);
    // Ensure (0,0) with seed=0 is not stuck at the -1.0 zero fixed point (128 - 32 = 96)
    assert_ne!(n0[0], 96);
    // Color noise (monochrome = false) produces non-grayscale RGB deltas
    let n_color = apply_noise(&mid_gray, w, h, 0.5, false, 7);
    assert!(n_color
        .chunks_exact(4)
        .any(|px| px[0] != px[1] || px[1] != px[2]));

    // Per-layer ExtendedFilterOptions in LayerStack + channel mask + CompositeCache invalidation
    let mut stack = LayerStack::new_with_base(w, h, "Base", grad.clone());
    let params = ChannelParams {
        seamless: false,
        ..ChannelParams::default()
    };
    let opts = PbrGeneratorOptions::default();
    let base_only = stack.composite_ex(&params, &opts, &ChannelMask::all());

    let ext1 = ExtendedFilterOptions {
        hsl_enabled: true,
        hue_deg: 45.0,
        emboss_enabled: true,
        emboss_strength: 1.5,
        emboss_angle_deg: 15.0,
        noise_enabled: true,
        noise_amount: 0.3,
        noise_seed: 7,
        ..ExtendedFilterOptions::default()
    };
    let flt_idx = stack.add_filter_layer_ex(
        "ExtFilter",
        RetroFilterSettings::default(),
        Some(ext1.clone()),
        ChannelMask::diffuse_only(),
    );

    let mut cache = CompositeCache::new();
    let mut out1 = PbrMaps::neutral(0, 0);
    stack.composite_with_cache_into(&params, &opts, &ChannelMask::all(), &mut cache, &mut out1);

    // Base non-diffuse normal/height must NOT be re-derived from filtered diffuse when filter is diffuse_only
    assert_eq!(out1.normal, base_only.normal);
    assert_eq!(out1.height_map, base_only.height_map);
    assert_ne!(out1.diffuse, base_only.diffuse);

    // Mutate extended_filters -> cache invalidates and produces new output
    let mut ext2 = ext1;
    ext2.noise_seed = 99;
    ext2.emboss_angle_deg = 120.0;
    assert!(stack.set_filter_layer_extended(flt_idx, Some(ext2)));
    let mut out2 = PbrMaps::neutral(0, 0);
    stack.composite_with_cache_into(&params, &opts, &ChannelMask::all(), &mut cache, &mut out2);
    assert_ne!(out1.diffuse, out2.diffuse);

    // Predicate `should_preserve_non_diffuse_under_global_filters`
    // 1) Filter layer with diffuse_only -> true
    assert!(stack.should_preserve_non_diffuse_under_global_filters());
    // 2) Filter layer with ChannelMask::all() -> false
    assert!(stack.set_channel(flt_idx, ChannelId::Height, true));
    assert!(stack.set_channel(flt_idx, ChannelId::Normal, true));
    assert!(stack.set_channel(flt_idx, ChannelId::Roughness, true));
    assert!(stack.set_channel(flt_idx, ChannelId::Metallic, true));
    assert!(stack.set_channel(flt_idx, ChannelId::Ao, true));
    assert!(stack.set_channel(flt_idx, ChannelId::Emission, true));
    assert!(!stack.should_preserve_non_diffuse_under_global_filters());
    // 3) Empty BaseChannelOverrides -> false
    stack.layers[0].base_overrides = Some(BaseChannelOverrides::default());
    assert!(!stack.should_preserve_non_diffuse_under_global_filters());
    // 4) Non-empty BaseChannelOverrides with 0 opacity -> false; non-zero opacity -> true
    stack.layers[0].base_overrides = Some(BaseChannelOverrides {
        height: Some(vec![0u8; (w * h * 2) as usize]),
        ..BaseChannelOverrides::default()
    });
    stack.set_opacity(0, 0.0);
    assert!(!stack.should_preserve_non_diffuse_under_global_filters());
    stack.set_opacity(0, 1.0);
    assert!(stack.should_preserve_non_diffuse_under_global_filters());
    // 5) All-zero mask on Base -> false
    assert!(stack.add_mask(0, 0));
    assert!(!stack.should_preserve_non_diffuse_under_global_filters());

    // Combined ExtendedFilterOptions + RetroFilterSettings on one Filter layer + dither_channels
    let mut dither_stack = LayerStack::new_with_base(w, h, "Base", grad.clone());
    let dither_retro = RetroFilterSettings {
        posterize_levels: 8,
        dither_enabled: true,
        palette: PalettePreset::GameBoy,
        dither_mode: DitherMode::FloydSteinberg,
        dither_strength: 0.9,
        dither_channels: ChannelMask::diffuse_only(),
        ..RetroFilterSettings::default()
    };
    let d_idx = dither_stack.add_filter_layer_ex(
        "DitherDiffuseOnly",
        dither_retro.clone(),
        Some(ExtendedFilterOptions {
            hsl_enabled: true,
            hue_deg: 20.0,
            ..ExtendedFilterOptions::default()
        }),
        ChannelMask::all(),
    );
    let mut nodither_retro = dither_retro.clone();
    nodither_retro.dither_enabled = false;
    let mut nodither_stack = LayerStack::new_with_base(w, h, "Base", grad.clone());
    nodither_stack.add_filter_layer_ex(
        "NoDither",
        nodither_retro.clone(),
        Some(ExtendedFilterOptions {
            hsl_enabled: true,
            hue_deg: 20.0,
            ..ExtendedFilterOptions::default()
        }),
        ChannelMask::all(),
    );
    let m_dither_diff = dither_stack.composite_ex(&params, &opts, &ChannelMask::all());
    let m_nodither = nodither_stack.composite_ex(&params, &opts, &ChannelMask::all());
    // Diffuse differs due to dither, but height/normal match undithered because dither_channels is diffuse_only
    assert_ne!(m_dither_diff.diffuse, m_nodither.diffuse);
    assert_eq!(m_dither_diff.height_map, m_nodither.height_map);
    assert_eq!(m_dither_diff.normal, m_nodither.normal);

    // Filter layer with ChannelMask::diffuse_only and dither_channels.diffuse == false must skip diffuse dither
    dither_stack.layers[d_idx].channels = ChannelMask::diffuse_only();
    dither_stack.layers[d_idx].filter.as_mut().unwrap().dither_channels = ChannelMask {
        diffuse: false,
        ..ChannelMask::all()
    };
    let m_skip_diff = dither_stack.composite_ex(&params, &opts, &ChannelMask::all());
    assert_eq!(m_skip_diff.diffuse, m_nodither.diffuse);

    // apply_filter_to_layer also respects !dither_channels.diffuse
    let mut layer_flt_a = LayerStack::new_with_base(w, h, "Base", grad.clone());
    let mut layer_flt_b = LayerStack::new_with_base(w, h, "Base", grad);
    let mut skip_diff_settings = dither_retro;
    skip_diff_settings.dither_channels.diffuse = false;
    assert!(layer_flt_a.apply_filter_to_layer(0, &skip_diff_settings));
    assert!(layer_flt_b.apply_filter_to_layer(0, &nodither_retro));
    assert_eq!(layer_flt_a.layers[0].rgba, layer_flt_b.layers[0].rgba);
}

#[test]
fn f5_layer_lock_mask_channels_overrides_and_undo_history() {
    let w = 8u32;
    let h = 8u32;
    let count = (w * h) as usize;
    let mut stack = LayerStack::new_with_base(w, h, "Base", make_gradient_rgba(w, h));
    let p_idx = stack.add_paint_layer("Paint", ChannelMask::all());
    assert!(stack.add_mask(p_idx, 200));

    let tablet = TabletSettings::default();
    let mat = PaintMaterial::default();

    // Lock Paint layer and verify all mutating operations are blocked
    assert!(stack.set_locked(p_idx, true));
    assert!(stack.is_layer_locked(p_idx));
    assert!(!stack.paint_dab(
        4.0,
        4.0,
        BrushTool::PixelHard,
        &mat,
        2.0,
        1.0,
        1.0,
        &tablet,
        None,
        true,
        false
    ));
    assert!(!stack.flood_fill(4, 4, [255, 0, 0, 255], 0, true));
    assert!(!stack.clear_paint_layer(p_idx));
    assert!(!stack.apply_filter_to_layer(p_idx, &RetroFilterSettings::default()));
    assert!(!stack.remove_mask(p_idx));
    assert!(!stack.invert_mask(p_idx));
    assert!(!stack.clear_mask(p_idx, 128));
    assert!(!stack.fill_mask_from_luma(p_idx));
    assert!(!stack.rename_layer(p_idx, "Renamed"));
    assert!(!stack.remove_layer(p_idx));
    assert!(!stack.move_layer(p_idx, 0));
    assert!(!stack.toggle_channel(p_idx, ChannelId::Roughness));
    assert!(!stack.set_channel(p_idx, ChannelId::Roughness, false));
    assert!(!stack.set_opacity(p_idx, 0.5));
    assert!(!stack.set_blend_mode(p_idx, BlendMode::Multiply));
    assert!(!stack.merge_down(p_idx));
    assert!(!stack.flatten_visible(&ChannelParams::default()));
    assert!(!stack.offset_canvas(1, 1));

    let dummy_maps = PbrMaps::neutral(w, h);
    assert!(!stack.fill_mask_from_channel(p_idx, MaskSourceChannel::Height, &dummy_maps));

    // Non-destructive operations still work on locked layers
    assert!(stack.set_visibility(p_idx, false));
    assert!(stack.set_visibility(p_idx, true));
    assert!(stack.solo_layer(p_idx));
    stack.show_all_layers();
    let dup = stack.duplicate_layer(p_idx);
    assert!(dup.is_some());
    let dup_idx = dup.unwrap();
    assert!(stack.set_locked(dup_idx, false));
    assert!(stack.remove_layer(dup_idx));

    // Unlock and test BaseChannelOverrides helpers + cache invalidation
    assert!(stack.toggle_locked(p_idx));
    assert!(!stack.is_layer_locked(p_idx));

    // Additional Layer::locked checks: Filter layer extended_filters, Base overrides/filter, and locked lower in merge_down
    let flt_idx = stack.add_filter_layer_ex(
        "Flt",
        RetroFilterSettings::default(),
        None,
        ChannelMask::diffuse_only(),
    );
    assert!(stack.set_locked(flt_idx, true));
    assert!(!stack.set_filter_layer_extended(flt_idx, Some(ExtendedFilterOptions::default())));
    assert!(stack.set_locked(flt_idx, false));
    assert!(stack.remove_layer(flt_idx));

    assert!(stack.set_locked(0, true));
    assert!(!stack.set_base_override_rgba(
        0,
        BaseOverrideChannel::Orm,
        &[200, 50, 220, 255].repeat(count),
        w,
        h,
        ResizeFilter::Nearest,
    ));
    assert!(!stack.set_base_override_height_r16(
        0,
        &vec![1000u16; count],
        w,
        h,
        ResizeFilter::Nearest,
    ));
    assert!(!stack.apply_filter_to_layer(0, &RetroFilterSettings::default()));
    assert!(!stack.merge_down(p_idx), "merge_down must fail when lower layer is locked");
    assert!(stack.set_locked(0, false));

    let mut cache = CompositeCache::new();
    let mut m1 = PbrMaps::neutral(0, 0);
    stack.composite_with_cache_into(
        &ChannelParams::default(),
        &PbrGeneratorOptions::default(),
        &ChannelMask::all(),
        &mut cache,
        &mut m1,
    );

    assert!(stack.set_base_override_rgba(
        0,
        BaseOverrideChannel::Orm,
        &[200, 50, 220, 255].repeat(count),
        w,
        h,
        ResizeFilter::Nearest,
    ));
    let mut m2 = PbrMaps::neutral(0, 0);
    stack.composite_with_cache_into(
        &ChannelParams::default(),
        &PbrGeneratorOptions::default(),
        &ChannelMask::all(),
        &mut cache,
        &mut m2,
    );
    assert!((m2.roughness[0] - 50.0 / 255.0).abs() < 0.01);
    assert!((m2.metallic[0] - 220.0 / 255.0).abs() < 0.01);

    assert!(stack.clear_base_override(0, BaseOverrideChannel::Orm));
    assert!(stack.layers[0].base_overrides.is_none());
    assert!(!stack.clear_base_override(0, BaseOverrideChannel::Orm));
    assert!(stack.set_base_override_rgba(
        0,
        BaseOverrideChannel::Emission,
        &[255, 128, 0, 255].repeat(count),
        w,
        h,
        ResizeFilter::Nearest,
    ));
    assert!(stack.set_locked(0, true));
    assert!(!stack.clear_base_override(0, BaseOverrideChannel::Emission));
    assert!(!stack.clear_all_base_overrides(0));
    assert!(stack.set_locked(0, false));
    assert!(stack.clear_all_base_overrides(0));
    assert!(stack.layers[0].base_overrides.is_none());

    // UndoHistory tracks `locked` & `extended_filters` in LayerMetaSig
    let mut hist = UndoHistory::new(16);
    hist.push_snapshot(&stack);
    stack.set_locked(p_idx, true);
    assert!(hist.undo(&mut stack));
    assert!(!stack.layers[p_idx].locked);
    assert!(hist.redo(&mut stack));
    assert!(stack.layers[p_idx].locked);
}

#[test]
fn f5_undo_history_base_overrides_epoch_and_replacement_regression() {
    let w = 4u32;
    let h = 4u32;
    let count = (w * h) as usize;
    let mut stack = LayerStack::new_with_base(w, h, "Base", vec![128u8; count * 4]);
    stack.layers[0].base_overrides = Some(BaseChannelOverrides {
        height: Some(vec![10u8; count * 2]),
        normal: Some(vec![128u8; count * 4]),
        orm: Some([255u8, 50, 0, 255].repeat(count)),
        emission: Some([0u8, 0, 0, 255].repeat(count)),
    });

    let mut hist = UndoHistory::new(16);
    // Snapshot 0: initial overrides cached in UndoHistory::cached_arcs
    hist.push_snapshot(&stack);

    // 1. In-place mutation of all 4 base_overrides buffers notified ONLY via
    //    notify_base_overrides_mutated (rgba/mask pointers and epochs unchanged).
    //    Deterministically fails if LayerMetaSig::overrides_ptrs omits read_ptr_epoch.
    {
        let ov = stack.layers[0].base_overrides.as_mut().unwrap();
        ov.height.as_mut().unwrap()[0] = 220;
        ov.normal.as_mut().unwrap()[0] = 200;
        ov.orm.as_mut().unwrap()[1] = 210;
        ov.emission.as_mut().unwrap()[0] = 180;
        notify_base_overrides_mutated(ov);
    }
    // Snapshot 1
    hist.push_snapshot(&stack);

    // Mutate in-place again WITHOUT pushing a snapshot, then undo:
    // exercises apply_sparse_restore -> make_sparse_entry(current) for redo inverse!
    {
        let ov = stack.layers[0].base_overrides.as_mut().unwrap();
        ov.orm.as_mut().unwrap()[1] = 99;
        notify_base_overrides_mutated(ov);
    }

    // Undo back to Snapshot 1
    assert!(hist.undo(&mut stack));
    {
        let ov = stack.layers[0].base_overrides.as_ref().unwrap();
        assert_eq!(ov.height.as_ref().unwrap()[0], 220);
        assert_eq!(ov.normal.as_ref().unwrap()[0], 200);
        assert_eq!(ov.orm.as_ref().unwrap()[1], 210);
        assert_eq!(ov.emission.as_ref().unwrap()[0], 180);
    }

    // Redo back to post-Snapshot-1 in-place edit (99)
    assert!(hist.redo(&mut stack));
    assert_eq!(
        stack.layers[0]
            .base_overrides
            .as_ref()
            .unwrap()
            .orm
            .as_ref()
            .unwrap()[1],
        99
    );

    // Undo twice back to Snapshot 0, then redo to Snapshot 1
    assert!(hist.undo(&mut stack));
    assert!(hist.undo(&mut stack));
    {
        let ov = stack.layers[0].base_overrides.as_ref().unwrap();
        assert_eq!(ov.height.as_ref().unwrap()[0], 10);
        assert_eq!(ov.normal.as_ref().unwrap()[0], 128);
        assert_eq!(ov.orm.as_ref().unwrap()[1], 50);
        assert_eq!(ov.emission.as_ref().unwrap()[0], 0);
    }
    assert!(hist.redo(&mut stack));
    {
        let ov = stack.layers[0].base_overrides.as_ref().unwrap();
        assert_eq!(ov.height.as_ref().unwrap()[0], 220);
        assert_eq!(ov.normal.as_ref().unwrap()[0], 200);
        assert_eq!(ov.orm.as_ref().unwrap()[1], 210);
        assert_eq!(ov.emission.as_ref().unwrap()[0], 180);
    }

    // 2. Buffer replacements via set_base_override_rgba / set_base_override_height_r16
    //    and same-size drop+realloc replacement + notify_layer_mutated
    assert!(stack.set_base_override_rgba(
        0,
        BaseOverrideChannel::Orm,
        &[200u8, 111, 22, 255].repeat(count),
        w,
        h,
        ResizeFilter::Nearest,
    ));
    assert!(stack.set_base_override_height_r16(
        0,
        &vec![43210u16; count],
        w,
        h,
        ResizeFilter::Nearest,
    ));
    // Snapshot 2
    hist.push_snapshot(&stack);

    // Drop & reallocate same-sized buffer before notifying to cover heap address reuse
    {
        let old = stack.layers[0]
            .base_overrides
            .as_mut()
            .unwrap()
            .orm
            .take();
        drop(old);
        stack.layers[0].base_overrides.as_mut().unwrap().orm =
            Some([200u8, 77, 33, 255].repeat(count));
        notify_layer_mutated(&stack.layers[0]);
    }
    // Snapshot 3
    hist.push_snapshot(&stack);

    // Mutate again without pushing to exercise inverse redo on Snapshot 3
    {
        let ov = stack.layers[0].base_overrides.as_mut().unwrap();
        ov.orm.as_mut().unwrap()[1] = 88;
        notify_base_overrides_mutated(ov);
    }

    assert!(hist.undo(&mut stack)); // -> Snapshot 3 (orm[1] == 77)
    assert_eq!(
        stack.layers[0]
            .base_overrides
            .as_ref()
            .unwrap()
            .orm
            .as_ref()
            .unwrap()[1],
        77
    );
    assert!(hist.undo(&mut stack)); // -> Snapshot 2 (orm[1] == 111, height == 43210 LE)
    {
        let ov = stack.layers[0].base_overrides.as_ref().unwrap();
        assert_eq!(ov.orm.as_ref().unwrap()[1], 111);
        assert_eq!(
            &ov.height.as_ref().unwrap()[0..2],
            &43210u16.to_le_bytes()
        );
    }
    assert!(hist.redo(&mut stack)); // -> Snapshot 3 (orm[1] == 77)
    assert_eq!(
        stack.layers[0]
            .base_overrides
            .as_ref()
            .unwrap()
            .orm
            .as_ref()
            .unwrap()[1],
        77
    );
    assert!(hist.redo(&mut stack)); // -> post-Snapshot-3 edit (orm[1] == 88)
    assert_eq!(
        stack.layers[0]
            .base_overrides
            .as_ref()
            .unwrap()
            .orm
            .as_ref()
            .unwrap()[1],
        88
    );
}

#[test]
fn f6_hook_derive_base_layer_maps_normal_to_height_and_f7_curvature_mask() {
    let w = 32u32;
    let h = 32u32;
    let count = (w * h) as usize;

    // Build a smooth periodic sine-hill height field and its analytical normal map
    let mut gt_height = vec![0.0f32; count];
    let mut nrm_rgba = vec![0u8; count * 4];
    for y in 0..h {
        let v = y as f32 / h as f32 * std::f32::consts::TAU;
        for x in 0..w {
            let u = x as f32 / w as f32 * std::f32::consts::TAU;
            let hv = 0.5 + 0.25 * u.sin() * v.cos();
            let dh_dx = 0.25 * u.cos() * v.cos() * (std::f32::consts::TAU / w as f32);
            let dh_dy = -0.25 * u.sin() * v.sin() * (std::f32::consts::TAU / h as f32);
            let scale = 6.0f32;
            let nx = -dh_dx * scale;
            let ny = -dh_dy * scale;
            let len = (nx * nx + ny * ny + 1.0).sqrt();
            let n = [nx / len, ny / len, 1.0 / len];
            let idx = (y * w + x) as usize;
            gt_height[idx] = hv;
            nrm_rgba[idx * 4] = ((n[0] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
            nrm_rgba[idx * 4 + 1] = ((n[1] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
            nrm_rgba[idx * 4 + 2] = ((n[2] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
            nrm_rgba[idx * 4 + 3] = 255;
        }
    }

    // Flat diffuse base + normal override only (ov.height == None)
    let mut stack = LayerStack::new_with_base(w, h, "Base", vec![128, 128, 128, 255].repeat(count));
    assert!(stack.set_base_override_rgba(
        0,
        BaseOverrideChannel::Normal,
        &nrm_rgba,
        w,
        h,
        ResizeFilter::Nearest,
    ));

    let params = ChannelParams {
        height_contrast: 1.0,
        seamless: true,
        ..ChannelParams::default()
    };
    let maps = stack.composite(&params);
    let corr = pearson_corr(&maps.height_map, &gt_height);
    assert!(
        corr > 0.96,
        "F6 normal-to-height integration correlation too low: {corr}"
    );

    // F7 Curvature mask extraction + Luma / Height / Ao mask extraction
    let p_idx = stack.add_paint_layer("MaskTarget", ChannelMask::all());
    assert!(stack.fill_mask_from_channel(p_idx, MaskSourceChannel::Height, &maps));
    assert!(stack.fill_mask_from_channel(p_idx, MaskSourceChannel::Ao, &maps));
    assert!(stack.fill_mask_from_channel(p_idx, MaskSourceChannel::Luma, &maps));
    assert!(stack.fill_mask_from_channel(p_idx, MaskSourceChannel::Curvature, &maps));

    let curv_mask = stack.layers[p_idx].mask.as_ref().unwrap();
    // Peak at (w/4, 0) where u=pi/2, v=0 -> convex ridge (> 128)
    let peak_val = curv_mask[(0 * w + w / 4) as usize];
    // Trough at (3*w/4, 0) where u=3*pi/2, v=0 -> concave valley (< 128)
    let trough_val = curv_mask[(0 * w + (3 * w) / 4) as usize];
    assert!(
        peak_val > 128 && trough_val < 128,
        "expected convex peak > 128 ({peak_val}) and concave trough < 128 ({trough_val})"
    );

    // Flat normal map -> uniform 128 curvature mask
    let flat_maps = PbrMaps::neutral(w, h);
    assert!(stack.fill_mask_from_channel(p_idx, MaskSourceChannel::Curvature, &flat_maps));
    assert!(stack.layers[p_idx]
        .mask
        .as_ref()
        .unwrap()
        .iter()
        .all(|&v| v == 128));
    // Dimension mismatch returns false
    assert!(!stack.fill_mask_from_channel(
        p_idx,
        MaskSourceChannel::Curvature,
        &PbrMaps::neutral(w + 1, h),
    ));
}

#[test]
fn f9_procedural_generators_deterministic_valid_and_seamless() {
    // 0x0, 1x1, non-POT 37x29, and 64x64 across all 6 patterns
    for &pattern in &ProceduralPattern::ALL {
        let mut opts = ProceduralGenOptions {
            pattern,
            grid_divisions: 3, // odd division count must still tile seamlessly!
            scale: 5.0,
            ..ProceduralGenOptions::default()
        };
        assert!(!pattern.label().is_empty());

        let empty = generate_procedural_pbr(0, 0, &opts);
        assert!(empty.diffuse.is_empty() && empty.height.is_empty() && empty.roughness.is_empty());

        let one = generate_procedural_pbr(1, 1, &opts);
        assert_eq!(one.diffuse.len(), 4);
        assert_eq!(one.height.len(), 1);
        assert_eq!(one.roughness.len(), 1);
        assert!(one.height[0].is_finite() && (0.0..=1.0).contains(&one.height[0]));
        assert!(one.roughness[0].is_finite() && (0.04..=1.0).contains(&one.roughness[0]));

        let non_pot = generate_procedural_pbr(37, 29, &opts);
        assert_eq!(non_pot.diffuse.len(), 37 * 29 * 4);
        assert_eq!(non_pot.height.len(), 37 * 29);
        assert_eq!(non_pot.roughness.len(), 37 * 29);

        let a = generate_procedural_pbr(64, 64, &opts);
        let b = generate_procedural_pbr(64, 64, &opts);
        assert_eq!(a, b, "{pattern:?} must be deterministic");
        assert!(a.height.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
        assert!(a
            .roughness
            .iter()
            .all(|v| v.is_finite() && (0.04..=1.0).contains(v)));

        // Non-constant variation
        let h_min = a.height.iter().copied().fold(f32::INFINITY, f32::min);
        let h_max = a.height.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert!(h_max - h_min > 0.05, "{pattern:?} height is flat");

        // Mathematical seamlessness check: tile 64x64 into 2x2 (128x128), compare gradients across
        // seam x=63->64 and y=63->64 against interior max step
        let w = 64usize;
        let h = 64usize;
        let mut max_interior_dx = 0.0f32;
        let mut max_seam_dx = 0.0f32;
        for y in 0..h {
            for x in 0..w - 1 {
                let d = (a.height[y * w + x + 1] - a.height[y * w + x]).abs();
                max_interior_dx = max_interior_dx.max(d);
            }
            let seam_d = (a.height[y * w] - a.height[y * w + (w - 1)]).abs();
            max_seam_dx = max_seam_dx.max(seam_d);
        }
        let mut max_interior_dy = 0.0f32;
        let mut max_seam_dy = 0.0f32;
        for x in 0..w {
            for y in 0..h - 1 {
                let d = (a.height[(y + 1) * w + x] - a.height[y * w + x]).abs();
                max_interior_dy = max_interior_dy.max(d);
            }
            let seam_d = (a.height[x] - a.height[(h - 1) * w + x]).abs();
            max_seam_dy = max_seam_dy.max(seam_d);
        }
        assert!(
            max_seam_dx <= max_interior_dx + 0.05,
            "{pattern:?} horizontal seam discontinuity: seam={max_seam_dx}, interior={max_interior_dx}"
        );
        assert!(
            max_seam_dy <= max_interior_dy + 0.05,
            "{pattern:?} vertical seam discontinuity: seam={max_seam_dy}, interior={max_interior_dy}"
        );

        // Seed variation for stochastic patterns
        opts.seed = 99999;
        let c = generate_procedural_pbr(64, 64, &opts);
        if matches!(
            pattern,
            ProceduralPattern::BrickTile
                | ProceduralPattern::FbmNoise
                | ProceduralPattern::VoronoiStone
                | ProceduralPattern::BrushedMetal
        ) {
            assert_ne!(a.diffuse, c.diffuse);
        }
    }

    // Integration with LayerStack via to_base_overrides (height + roughness/ORM propagation + empty fallback)
    let empty_pat = GeneratedPattern {
        diffuse: Vec::new(),
        height: Vec::new(),
        roughness: Vec::new(),
    };
    assert!(empty_pat.to_base_overrides().is_empty());
    let mismatch_pat = GeneratedPattern {
        diffuse: vec![0; 16],
        height: vec![0.5; 4],
        roughness: vec![0.5; 3],
    };
    assert!(mismatch_pat.to_base_overrides().is_empty());

    let pat = generate_procedural_pbr(32, 32, &ProceduralGenOptions::default());
    let mut stack = LayerStack::new_with_base(32, 32, "Proc", pat.diffuse.clone());
    stack.layers[0].base_overrides = Some(pat.to_base_overrides());
    let maps = stack.composite(&ChannelParams::default());
    assert_eq!(maps.diffuse, pat.diffuse);
    for (a, b) in maps.height_map.iter().zip(pat.height.iter()) {
        assert!((a - b).abs() < 1e-4);
    }
    for (a, b) in maps.roughness.iter().zip(pat.roughness.iter()) {
        assert!((a - b).abs() < 0.01);
    }

    // VoronoiStone corner/edge continuity check at cells >= 3 (no 3x3 neighbor truncation jumps)
    for seed in [1u32, 7, 42, 1337] {
        let v_opts = ProceduralGenOptions {
            pattern: ProceduralPattern::VoronoiStone,
            scale: 4.0,
            mortar_width: 0.18,
            seed,
            ..ProceduralGenOptions::default()
        };
        let v = generate_procedural_pbr(256, 256, &v_opts);
        let mut max_step = 0.0f32;
        for y in 0..256usize {
            for x in 0..256usize {
                let h0 = v.height[y * 256 + x];
                let hx = v.height[y * 256 + ((x + 1) % 256)];
                let hy = v.height[((y + 1) % 256) * 256 + x];
                max_step = max_step.max((hx - h0).abs()).max((hy - h0).abs());
            }
        }
        assert!(
            max_step < 0.25,
            "VoronoiStone seed={seed} max neighbor step too large: {max_step}"
        );
    }

    // sanitize_finite guards NaNs
    let mut bad = ProceduralGenOptions {
        scale: f32::NAN,
        mortar_width: f32::INFINITY,
        roughness_base: -5.0,
        height_contrast: 100.0,
        grid_divisions: 0,
        octaves: 99,
        ..ProceduralGenOptions::default()
    };
    bad.sanitize_finite();
    assert!(bad.scale.is_finite() && bad.mortar_width.is_finite());
    assert_eq!(bad.grid_divisions, 1);
    assert_eq!(bad.octaves, 8);
    assert_eq!(bad.roughness_base, 0.04);
    assert_eq!(bad.height_contrast, 1.0);
}

#[test]
fn f10_retro_posterize_pixelizer_block_average_and_seamless_dither() {
    // 1. Posterize
    let grad = make_gradient_rgba(32, 8);
    assert_eq!(apply_posterize(&grad, 32, 8, 0), grad);
    assert_eq!(apply_posterize_mode(&grad, 32, 8, PosterizeMode::Off), grad);

    let p444 = apply_posterize_mode(&grad, 32, 8, PosterizeMode::Rgb444);
    let mut unique_r = std::collections::BTreeSet::new();
    for px in p444.chunks_exact(4) {
        unique_r.insert(px[0]);
        assert_eq!(px[0] % 17, 0, "RGB444 must quantize to multiples of 17");
        assert_eq!(px[3], 255);
    }
    assert!(unique_r.len() <= 16);

    let p555 = apply_posterize_mode(&grad, 32, 8, PosterizeMode::Rgb555);
    let unique_r_555: std::collections::BTreeSet<u8> =
        p555.chunks_exact(4).map(|px| px[0]).collect();
    assert!(unique_r_555.len() <= 32);

    let p4 = apply_posterize_mode(&grad, 32, 8, PosterizeMode::Levels(4));
    let unique_r_4: std::collections::BTreeSet<u8> = p4.chunks_exact(4).map(|px| px[0]).collect();
    assert_eq!(unique_r_4.len(), 4);

    // PosterizeMode::from_levels(1) == Off, Levels(1).levels() == 0, sanitize_finite maps 1 -> 0
    assert_eq!(PosterizeMode::from_levels(1), PosterizeMode::Off);
    assert_eq!(PosterizeMode::Levels(1).levels(), 0);
    let mut s_one = RetroFilterSettings {
        posterize_levels: 1,
        ..RetroFilterSettings::default()
    };
    s_one.sanitize_finite();
    assert_eq!(s_one.posterize_levels, 0);
    assert_eq!(s_one.posterize_mode(), PosterizeMode::Off);
    assert!(!s_one.is_active());

    // 2. PixelizerMode::TopLeft vs BlockAverage (including pixel_size > width and non-divisible dims)
    let mut blk_src = vec![0u8; 4 * 4 * 4];
    for y in 0..4 {
        for x in 0..4 {
            let idx = (y * 4 + x) * 4;
            // Top-left of each 2x2 block is 0, other 3 pixels are 100 -> BlockAverage = 75
            let v = if x % 2 == 0 && y % 2 == 0 { 0 } else { 100 };
            blk_src[idx..idx + 4].copy_from_slice(&[v, v, v, 255]);
        }
    }
    let tl = apply_pixelizer(&blk_src, 4, 4, 2);
    let avg = apply_pixelizer_with_mode(&blk_src, 4, 4, 2, PixelizerMode::BlockAverage);
    assert!(tl.chunks_exact(4).all(|px| px[0] == 0));
    assert!(avg.chunks_exact(4).all(|px| px[0] == 75));

    // Square with pixel_size > width returns source unchanged; rectangular pixel_size > width handles block_x=1 safely
    assert_eq!(
        apply_pixelizer_with_mode(&blk_src, 4, 4, 10, PixelizerMode::BlockAverage),
        blk_src
    );
    let rect_src = make_gradient_rgba(4, 16);
    let rect_avg = apply_pixelizer_with_mode(&rect_src, 4, 16, 8, PixelizerMode::BlockAverage);
    assert_eq!(rect_avg.len(), rect_src.len());
    // Non-divisible 5x5 under BlockAverage
    let nondiv_src = make_gradient_rgba(5, 5);
    let nondiv_avg = apply_pixelizer_with_mode(&nondiv_src, 5, 5, 2, PixelizerMode::BlockAverage);
    assert_eq!(nondiv_avg.len(), nondiv_src.len());

    // 3. Seamless horizontal-wrap error-diffusion dither (FloydSteinberg & Atkinson)
    let pal = palette_colors(&PalettePreset::GameBoy);
    // Tiny widths 1, 2, 3 must never panic or go OOB
    for w_tiny in [1u32, 2, 3] {
        let tiny_src = make_gradient_rgba(w_tiny, 4);
        for mode in [DitherMode::FloydSteinberg, DitherMode::Atkinson] {
            let out = apply_palette_dither_ex(&tiny_src, w_tiny, 4, &pal, mode, 0.85, true);
            assert_eq!(out.len(), (w_tiny * 4 * 4) as usize);
            assert!(out
                .chunks_exact(4)
                .all(|px| pal.contains(&[px[0], px[1], px[2]])));
        }
    }
    // Atkinson w == 1 seamless wrap must not double-count c2 onto row_err[0]
    let bw_pal = vec![[0u8, 0, 0], [255, 255, 255]];
    let w1_src = vec![96, 96, 96, 255];
    // Manually simulate 16-step warmup with 1 pixel of [96,96,96]:
    // With exact c1 carry (no double-counted c2), row_err[0] equals the steady-state warmup c1
    let w1_out = apply_palette_dither_ex(&w1_src, 1, 1, &bw_pal, DitherMode::Atkinson, 1.0, true);
    let mut c1 = [0.0f32; 3];
    let mut c2 = [0.0f32; 3];
    for _ in 0..16 {
        let old = 96.0 + c1[0];
        let nr = if (old - 0.0).abs() <= (old - 255.0).abs() {
            0.0
        } else {
            255.0
        };
        let er = old - nr;
        let wt = 1.0 / 8.0;
        c1 = [c2[0] + er * wt, 0.0, 0.0];
        c2 = [er * wt, 0.0, 0.0];
    }
    let expected_nr = if (96.0 + c1[0]).abs() <= (96.0 + c1[0] - 255.0).abs() {
        0u8
    } else {
        255u8
    };
    assert_eq!(w1_out[0], expected_nr);

    // Smooth periodic horizontal wave: shifting by w/2 before dithering vs after dithering
    // with seamless_wrap=true eliminates the column-0 reset artifact present when seamless_wrap=false
    let w = 64u32;
    let h = 16u32;
    let mut wave = Vec::with_capacity((w * h * 4) as usize);
    let mut wave_shifted = Vec::with_capacity((w * h * 4) as usize);
    for _y in 0..h {
        for x in 0..w {
            let val_at = |px: u32| -> [u8; 4] {
                let t = (px as f32 / w as f32) * std::f32::consts::TAU;
                let v = (128.0 + 70.0 * t.sin()).round().clamp(0.0, 255.0) as u8;
                [v, v, v, 255]
            };
            wave.extend_from_slice(&val_at(x));
            wave_shifted.extend_from_slice(&val_at((x + w / 2) % w));
        }
    }

    for mode in [DitherMode::FloydSteinberg, DitherMode::Atkinson] {
        let d_wrap_a = apply_palette_dither_ex(&wave, w, h, &pal, mode, 0.9, true);
        let d_wrap_b = apply_palette_dither_ex(&wave_shifted, w, h, &pal, mode, 0.9, true);
        let d_nowrap_a = apply_palette_dither(&wave, w, h, &pal, mode, 0.9);
        let d_nowrap_b = apply_palette_dither(&wave_shifted, w, h, &pal, mode, 0.9);

        // Compare column x=0 (where nowrap resets error to 0!) vs corresponding shifted column x=w/2
        let mut wrap_diff = 0u64;
        let mut nowrap_diff = 0u64;
        for y in 0..h {
            let p_a = ((y * w + 0) * 4) as usize;
            let p_b = ((y * w + (w / 2)) * 4) as usize;
            for c in 0..3 {
                wrap_diff += (d_wrap_a[p_a + c] as i32 - d_wrap_b[p_b + c] as i32).unsigned_abs() as u64;
                nowrap_diff +=
                    (d_nowrap_a[p_a + c] as i32 - d_nowrap_b[p_b + c] as i32).unsigned_abs() as u64;
            }
        }
        assert!(
            wrap_diff <= nowrap_diff,
            "{mode:?} seamless wrap should not worsen seam mismatch: wrap={wrap_diff}, nowrap={nowrap_diff}"
        );
    }

    // Full apply_retro_filters wires pixelizer_mode + posterize_levels + dither_seamless_wrap
    let retro = RetroFilterSettings {
        pixelizer_enabled: true,
        pixel_size: 2,
        pixelizer_mode: PixelizerMode::BlockAverage,
        posterize_levels: 16,
        dither_enabled: true,
        palette: PalettePreset::GameBoy,
        dither_mode: DitherMode::FloydSteinberg,
        dither_strength: 0.8,
        dither_seamless_wrap: true,
        ..RetroFilterSettings::default()
    };
    let (retro_out, rw, rh) = apply_retro_filters(&blk_src, 4, 4, &retro);
    assert_eq!((rw, rh), (4, 4));
    assert!(retro_out
        .chunks_exact(4)
        .all(|px| pal.contains(&[px[0], px[1], px[2]])));
}

#[test]
fn legacy_pbrb_json_serde_backward_compatibility() {
    let legacy_retro_json = r#"{
        "pixelizer_enabled": true,
        "pixel_size": 32,
        "target_size": null,
        "resize_filter": "Nearest",
        "dither_enabled": false,
        "palette": "Hl1",
        "dither_mode": "Bayer4x4",
        "dither_strength": 0.65,
        "seamless_wrap": true,
        "uv_dilation_enabled": false,
        "uv_dilation_px": 4
    }"#;
    let retro: RetroFilterSettings =
        serde_json::from_str(legacy_retro_json).expect("deserialize legacy RetroFilterSettings");
    assert_eq!(retro.posterize_levels, 0);
    assert_eq!(retro.pixelizer_mode, PixelizerMode::TopLeft);
    assert!(!retro.dither_seamless_wrap);
    assert_eq!(retro.dither_channels, ChannelMask::all());

    let legacy_layer_json = r#"{
        "id": 7,
        "name": "LegacyFilter",
        "kind": "Filter",
        "visible": true,
        "opacity": 1.0,
        "blend_mode": "Normal",
        "channels": {
            "diffuse": true,
            "height": false,
            "normal": false,
            "roughness": false,
            "metallic": false,
            "ao": false,
            "emission": false
        },
        "rgba": "",
        "material": {
            "color": [255, 255, 255, 255],
            "height": 0.5,
            "roughness": 0.5,
            "metallic": 0.0,
            "ao": 1.0,
            "emission": [0.0, 0.0, 0.0]
        },
        "filter": null,
        "mask": null,
        "base_overrides": null
    }"#;
    let layer: Layer = serde_json::from_str(legacy_layer_json).expect("deserialize legacy Layer");
    assert_eq!(layer.kind, LayerKind::Filter);
    assert!(!layer.locked);
    assert!(layer.extended_filters.is_none());
}

#[test]
fn f2_merge_down_base_with_alpha_zero_holes_need_pbr_merge_true_and_false() {
    let w = 8u32;
    let h = 8u32;
    let count = (w * h) as usize;
    let params = ChannelParams {
        seamless: false,
        ..ChannelParams::default()
    };
    let opts = PbrGeneratorOptions::default();
    let tablet = TabletSettings::default();

    // Base has opaque pixels on left half (x < 4) and alpha == 0 holes with non-zero RGB
    // behind alpha == 0 on right half (x >= 4), with zero 0 < alpha < 255 pixels.
    let make_holed_base = || {
        let mut rgba = Vec::with_capacity(count * 4);
        for y in 0..h {
            for x in 0..w {
                if x < 4 {
                    rgba.extend_from_slice(&[140, 110, 90, 255]);
                } else {
                    // Non-zero RGB behind alpha == 0 must never bleed into merged result
                    rgba.extend_from_slice(&[250, 20, 240, 0]);
                }
            }
            let _ = y;
        }
        rgba
    };

    let assert_maps_close = |before: &PbrMaps, after: &PbrMaps, label: &str| {
        for i in 0..count {
            for c in 0..4 {
                assert!(
                    (before.diffuse[i * 4 + c] as i16 - after.diffuse[i * 4 + c] as i16).abs()
                        <= 2,
                    "{label}: diffuse[{c}] mismatch at {i}: {} vs {}",
                    before.diffuse[i * 4 + c],
                    after.diffuse[i * 4 + c]
                );
            }
            assert!(
                (before.height_map[i] - after.height_map[i]).abs() <= 0.01,
                "{label}: height mismatch at {i}: {} vs {}",
                before.height_map[i],
                after.height_map[i]
            );
            assert!(
                (before.roughness[i] - after.roughness[i]).abs() <= 0.01,
                "{label}: roughness mismatch at {i}: {} vs {}",
                before.roughness[i],
                after.roughness[i]
            );
            assert!(
                (before.metallic[i] - after.metallic[i]).abs() <= 0.01,
                "{label}: metallic mismatch at {i}: {} vs {}",
                before.metallic[i],
                after.metallic[i]
            );
            assert!(
                (before.ao[i] - after.ao[i]).abs() <= 0.01,
                "{label}: ao mismatch at {i}: {} vs {}",
                before.ao[i],
                after.ao[i]
            );
            for c in 0..3 {
                assert!(
                    (before.normal[i][c] - after.normal[i][c]).abs() <= 0.03,
                    "{label}: normal[{c}] mismatch at {i}: {} vs {}",
                    before.normal[i][c],
                    after.normal[i][c]
                );
                assert!(
                    (before.emission[i][c] - after.emission[i][c]).abs() <= 0.01,
                    "{label}: emission[{c}] mismatch at {i}: {} vs {}",
                    before.emission[i][c],
                    after.emission[i][c]
                );
            }
        }
    };

    let paint_mat = PaintMaterial {
        color: [200, 60, 40, 255],
        height: 0.85,
        roughness: 0.22,
        metallic: 0.90,
        ao: 0.55,
        emission: [0.3, 0.1, 0.05],
    };

    // Subcase 1: need_pbr_merge == true (Base + Upper Paint, opacity=0.5, ChannelMask::all())
    {
        let mut stack = LayerStack::new_with_base(w, h, "Base", make_holed_base());
        let p_idx = stack.add_paint_layer("PaintAll", ChannelMask::all());
        assert!(stack.paint_dab(
            4.5,
            4.0,
            BrushTool::PixelHard,
            &paint_mat,
            3.0,
            1.0,
            1.0,
            &tablet,
            None,
            false,
            false,
        ));
        assert!(stack.set_opacity(p_idx, 0.5));

        let before = stack.composite_ex(&params, &opts, &ChannelMask::all());
        assert!(stack.merge_down_with_options(p_idx, &params, &opts, &[]));
        assert_eq!(stack.layers.len(), 1);
        let after = stack.composite_ex(&params, &opts, &ChannelMask::all());
        assert_maps_close(&before, &after, "holes_need_pbr_merge_true");
    }

    // Subcase 2: Base (ChannelMask::all()) + Upper (Paint, opacity=0.5, ChannelMask::diffuse_only())
    {
        let mut stack = LayerStack::new_with_base(w, h, "Base", make_holed_base());
        let p_idx = stack.add_paint_layer("PaintDiff", ChannelMask::diffuse_only());
        assert!(stack.paint_dab(
            4.5,
            4.0,
            BrushTool::PixelHard,
            &paint_mat,
            3.0,
            1.0,
            1.0,
            &tablet,
            None,
            false,
            false,
        ));
        assert!(stack.set_opacity(p_idx, 0.5));

        let before = stack.composite_ex(&params, &opts, &ChannelMask::all());
        assert!(stack.merge_down_with_options(p_idx, &params, &opts, &[]));
        assert_eq!(stack.layers.len(), 1);
        let after = stack.composite_ex(&params, &opts, &ChannelMask::all());
        assert_maps_close(&before, &after, "holes_base_all_upper_diffuse_only");
    }

    // Subcase 3: Base (ChannelMask::diffuse_only()) + Upper (Paint, opacity=0.5, ChannelMask::diffuse_only())
    {
        let mut stack = LayerStack::new_with_base(w, h, "Base", make_holed_base());
        stack.layers[0].channels = ChannelMask::diffuse_only();
        let p_idx = stack.add_paint_layer("PaintDiff", ChannelMask::diffuse_only());
        assert!(stack.paint_dab(
            4.5,
            4.0,
            BrushTool::PixelHard,
            &paint_mat,
            3.0,
            1.0,
            1.0,
            &tablet,
            None,
            false,
            false,
        ));
        assert!(stack.set_opacity(p_idx, 0.5));

        let before = stack.composite_ex(&params, &opts, &ChannelMask::all());
        assert!(stack.merge_down_with_options(p_idx, &params, &opts, &[]));
        assert_eq!(stack.layers.len(), 1);
        let after = stack.composite_ex(&params, &opts, &ChannelMask::all());
        assert_maps_close(&before, &after, "holes_base_diffuse_upper_diffuse_normal");
    }

    // Subcase 4 (m1b_explorer_r3_2): Base (diffuse_only, alpha == 0 holes) + Upper (Paint, Multiply, opacity = 0.5, diffuse_only)
    {
        let mut stack = LayerStack::new_with_base(w, h, "Base", make_holed_base());
        stack.layers[0].channels = ChannelMask::diffuse_only();
        let p_idx = stack.add_paint_layer("PaintMultiply", ChannelMask::diffuse_only());
        assert!(stack.paint_dab(
            4.5,
            4.0,
            BrushTool::PixelHard,
            &paint_mat,
            3.0,
            1.0,
            1.0,
            &tablet,
            None,
            false,
            false,
        ));
        assert!(stack.set_blend_mode(p_idx, BlendMode::Multiply));
        assert!(stack.set_opacity(p_idx, 0.5));

        let before = stack.composite_ex(&params, &opts, &ChannelMask::all());
        assert!(stack.merge_down_with_options(p_idx, &params, &opts, &[]));
        assert_eq!(stack.layers.len(), 1);
        let after = stack.composite_ex(&params, &opts, &ChannelMask::all());
        assert_maps_close(&before, &after, "holes_base_diffuse_upper_diffuse_multiply");
    }
}

#[test]
fn f2_merge_down_paint_asymmetric_normal_overrides_preserves_height_delta_normals() {
    let w = 8u32;
    let h = 8u32;
    let count = (w * h) as usize;
    let tablet = TabletSettings::default();

    let make_normal_ov_rgba = || -> Vec<u8> {
        let mut out = Vec::with_capacity(count * 4);
        for y in 0..h {
            for x in 0..w {
                let nx = ((x as f32 / (w - 1) as f32) - 0.5) * 0.6;
                let ny = ((y as f32 / (h - 1) as f32) - 0.5) * 0.6;
                let nz = (1.0 - nx * nx - ny * ny).max(0.1).sqrt();
                let len = (nx * nx + ny * ny + nz * nz).sqrt();
                out.push(((nx / len * 0.5 + 0.5) * 255.0).round() as u8);
                out.push(((ny / len * 0.5 + 0.5) * 255.0).round() as u8);
                out.push(((nz / len * 0.5 + 0.5) * 255.0).round() as u8);
                out.push(255);
            }
        }
        out
    };

    let make_partial_mask = |inner_val: u8, outer_val: u8| -> Vec<u8> {
        let mut m = vec![outer_val; count];
        for y in 2..6 {
            for x in 2..6 {
                m[(y * w + x) as usize] = inner_val;
            }
        }
        m
    };

    for seamless in [false, true] {
        for normal_flip_y in [false, true] {
            let params = ChannelParams {
                height_detail: 1.0,
                seamless,
                normal_flip_y,
                normal_strength: 2.0,
                ..ChannelParams::default()
            };
            let opts = PbrGeneratorOptions {
                normal_kernel_override: Some(NormalFilterKernel::Prewitt),
                normal_detail_strength: 0.75,
                normal_detail_radius: 1,
                ..PbrGeneratorOptions::default()
            };

            for upper_is_fill in [false, true] {
                for (l_ov, u_ov) in [(false, true), (true, false)] {
                    // Flat Base ([128,128,128,255] => normal = [0,0,1])
                    let mut stack = LayerStack::new_with_base(
                        w,
                        h,
                        "Base",
                        vec![128, 128, 128, 255].repeat(count),
                    );

                    let lower_mat = PaintMaterial {
                        color: [140, 120, 100, 255],
                        height: 0.25,
                        roughness: 0.65,
                        metallic: 0.1,
                        ao: 0.95,
                        emission: [0.0, 0.0, 0.0],
                    };
                    let lower_step_mat = PaintMaterial {
                        height: 0.85,
                        ..lower_mat.clone()
                    };
                    let p_low = stack.add_paint_layer("LowerPaint", ChannelMask::all());
                    // Full-cover base dab + central height-step dab keep out_a > 0 across
                    // every pixel bordering the height step (m1b_explorer_r3_3 refinement).
                    assert!(stack.paint_dab(
                        3.5,
                        3.5,
                        BrushTool::PixelHard,
                        &lower_mat,
                        12.0,
                        1.0,
                        1.0,
                        &tablet,
                        None,
                        seamless,
                        false,
                    ));
                    assert!(stack.paint_dab(
                        3.5,
                        3.5,
                        BrushTool::PixelHard,
                        &lower_step_mat,
                        2.2,
                        1.0,
                        1.0,
                        &tablet,
                        None,
                        seamless,
                        false,
                    ));
                    assert!(stack.set_opacity(p_low, 0.8));
                    stack.layers[p_low].mask = Some(make_partial_mask(210, 96));

                    if l_ov {
                        stack.layers[p_low].base_overrides = Some(BaseChannelOverrides {
                            normal: Some(make_normal_ov_rgba()),
                            ..BaseChannelOverrides::default()
                        });
                        notify_layer_mutated(&stack.layers[p_low]);
                    }

                    let upper_mat = PaintMaterial {
                        color: [90, 160, 200, 255],
                        height: 0.90,
                        roughness: 0.30,
                        metallic: 0.60,
                        ao: 0.85,
                        emission: [0.05, 0.1, 0.15],
                    };
                    let upper_step_mat = PaintMaterial {
                        height: 0.15,
                        ..upper_mat.clone()
                    };
                    let p_up = if upper_is_fill {
                        let idx = stack.add_fill_layer("UpperFill", upper_mat, ChannelMask::all());
                        // Partial mask >= 64 everywhere keeps out_a > 0 across height step edges
                        stack.layers[idx].mask = Some(make_partial_mask(220, 72));
                        idx
                    } else {
                        let idx = stack.add_paint_layer("UpperPaint", ChannelMask::all());
                        assert!(stack.paint_dab(
                            3.5,
                            3.5,
                            BrushTool::PixelHard,
                            &upper_mat,
                            12.0,
                            1.0,
                            1.0,
                            &tablet,
                            None,
                            seamless,
                            false,
                        ));
                        assert!(stack.paint_dab(
                            4.5,
                            4.5,
                            BrushTool::PixelHard,
                            &upper_step_mat,
                            2.0,
                            1.0,
                            1.0,
                            &tablet,
                            None,
                            seamless,
                            false,
                        ));
                        stack.layers[idx].mask = Some(make_partial_mask(200, 84));
                        idx
                    };
                    assert!(stack.set_opacity(p_up, 0.7));

                    if u_ov {
                        stack.layers[p_up].base_overrides = Some(BaseChannelOverrides {
                            normal: Some(make_normal_ov_rgba()),
                            ..BaseChannelOverrides::default()
                        });
                        notify_layer_mutated(&stack.layers[p_up]);
                    }

                    let before = stack.composite_ex(&params, &opts, &ChannelMask::all());
                    assert!(stack.merge_down_with_options(p_up, &params, &opts, &[]));
                    assert_eq!(stack.layers.len(), 2);
                    let after = stack.composite_ex(&params, &opts, &ChannelMask::all());

                    for i in 0..count {
                        for c in 0..3 {
                            assert!(
                                (before.normal[i][c] - after.normal[i][c]).abs() <= 0.03,
                                "normal[{c}] mismatch at {i} (seamless={seamless}, flip_y={normal_flip_y}, upper_is_fill={upper_is_fill}, l_ov={l_ov}, u_ov={u_ov}): {} vs {}",
                                before.normal[i][c],
                                after.normal[i][c]
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn f2_merge_down_refuses_incompatible_diffuse_mismatch_on_paint_target() {
    let w = 8u32;
    let h = 8u32;
    let count = (w * h) as usize;
    let params = ChannelParams {
        seamless: false,
        ..ChannelParams::default()
    };
    let opts = PbrGeneratorOptions::default();
    let tablet = TabletSettings::default();

    let pbr_only_mask = ChannelMask {
        diffuse: false,
        height: true,
        normal: true,
        roughness: true,
        metallic: true,
        ao: true,
        emission: true,
    };
    let mat = PaintMaterial {
        color: [210, 70, 50, 255],
        height: 0.85,
        roughness: 0.25,
        metallic: 0.8,
        ao: 0.7,
        emission: [0.2, 0.1, 0.0],
    };

    // 1. Upper(Fill, diffuse=false, PBR=true) -> Paint(diffuse=true) returns false & leaves stack untouched
    {
        let mut stack = LayerStack::new_with_base(w, h, "Base", make_gradient_rgba(w, h));
        let p_low = stack.add_paint_layer("PaintDiff", ChannelMask::all());
        assert!(stack.paint_dab(
            2.0,
            2.0,
            BrushTool::PixelHard,
            &mat,
            2.0,
            1.0,
            1.0,
            &tablet,
            None,
            false,
            false,
        ));
        let f_up = stack.add_fill_layer("FillPbrOnly", mat.clone(), pbr_only_mask);
        let before = stack.composite_ex(&params, &opts, &ChannelMask::all());
        let snap_layers = stack.layers.clone();

        assert!(!stack.merge_down_with_options(f_up, &params, &opts, &[]));
        assert_eq!(stack.layers.len(), snap_layers.len());
        assert_eq!(stack.layers[p_low].rgba, snap_layers[p_low].rgba);
        assert_eq!(stack.layers[f_up].material.color, snap_layers[f_up].material.color);
        let after = stack.composite_ex(&params, &opts, &ChannelMask::all());
        assert_eq!(before.diffuse, after.diffuse);
        assert_eq!(before.height_map, after.height_map);
        assert_eq!(before.normal, after.normal);
        assert_eq!(before.metallic, after.metallic);
    }

    // 2. Upper(Paint, diffuse=true, PBR=false) -> Paint(diffuse=false, PBR=true) returns false & leaves stack untouched
    {
        let mut stack = LayerStack::new_with_base(w, h, "Base", make_gradient_rgba(w, h));
        let p_low = stack.add_paint_layer("PaintPbrOnly", pbr_only_mask);
        assert!(stack.paint_dab(
            2.0,
            2.0,
            BrushTool::PixelHard,
            &mat,
            2.0,
            1.0,
            1.0,
            &tablet,
            None,
            false,
            false,
        ));
        let p_up = stack.add_paint_layer("PaintDiffOnly", ChannelMask::diffuse_only());
        assert!(stack.paint_dab(
            5.0,
            5.0,
            BrushTool::PixelHard,
            &mat,
            2.0,
            1.0,
            1.0,
            &tablet,
            None,
            false,
            false,
        ));
        let before = stack.composite_ex(&params, &opts, &ChannelMask::all());
        let snap_layers = stack.layers.clone();

        assert!(!stack.merge_down_with_options(p_up, &params, &opts, &[]));
        assert_eq!(stack.layers.len(), snap_layers.len());
        assert_eq!(stack.layers[p_low].rgba, snap_layers[p_low].rgba);
        assert_eq!(stack.layers[p_up].rgba, snap_layers[p_up].rgba);
        let after = stack.composite_ex(&params, &opts, &ChannelMask::all());
        assert_eq!(before.diffuse, after.diffuse);
        assert_eq!(before.height_map, after.height_map);
        assert_eq!(before.normal, after.normal);
        assert_eq!(before.metallic, after.metallic);
    }

    // 3. Upper(Fill, diffuse=false, PBR=true) -> Paint(diffuse=false, PBR=true) succeeds & matches composite_ex
    {
        let mut stack = LayerStack::new_with_base(w, h, "Base", make_gradient_rgba(w, h));
        stack.layers[0].channels = ChannelMask::diffuse_only();
        let p_low = stack.add_paint_layer("PaintPbrOnly", pbr_only_mask);
        let low_pbr_mat = PaintMaterial {
            height: 0.52,
            ..mat.clone()
        };
        assert!(stack.paint_dab(
            2.0,
            2.0,
            BrushTool::PixelHard,
            &low_pbr_mat,
            2.0,
            1.0,
            1.0,
            &tablet,
            None,
            false,
            false,
        ));
        let fill_mat = PaintMaterial {
            color: [10, 20, 30, 255],
            height: 0.54,
            roughness: 0.70,
            metallic: 0.25,
            ao: 0.90,
            emission: [0.05, 0.2, 0.1],
        };
        let f_up = stack.add_fill_layer("FillPbrOnly", fill_mat, pbr_only_mask);
        assert!(stack.set_opacity(f_up, 0.6));
        let before = stack.composite_ex(&params, &opts, &ChannelMask::all());

        assert!(stack.merge_down_with_options(f_up, &params, &opts, &[]));
        assert_eq!(stack.layers.len(), 2);
        assert!(!stack.layers[p_low].channels.diffuse);
        let after = stack.composite_ex(&params, &opts, &ChannelMask::all());
        assert_eq!(before.diffuse, after.diffuse);
        for i in 0..count {
            assert!((before.height_map[i] - after.height_map[i]).abs() <= 0.01);
            assert!((before.roughness[i] - after.roughness[i]).abs() <= 0.02);
            assert!((before.metallic[i] - after.metallic[i]).abs() <= 0.02);
            assert!((before.ao[i] - after.ao[i]).abs() <= 0.02);
            for c in 0..3 {
                assert!(
                    (before.normal[i][c] - after.normal[i][c]).abs() <= 0.03,
                    "subcase3 normal[{c}] mismatch at {i}: {} vs {}",
                    before.normal[i][c],
                    after.normal[i][c]
                );
                assert!((before.emission[i][c] - after.emission[i][c]).abs() <= 0.02);
            }
        }
    }

    // 4. Inactive Upper(Paint, visible=false, diffuse=false, PBR=true) -> Paint(diffuse=true) succeeds as no-op
    {
        let mut stack = LayerStack::new_with_base(w, h, "Base", make_gradient_rgba(w, h));
        let p_low = stack.add_paint_layer("PaintDiff", ChannelMask::all());
        assert!(stack.paint_dab(
            2.0,
            2.0,
            BrushTool::PixelHard,
            &mat,
            2.0,
            1.0,
            1.0,
            &tablet,
            None,
            false,
            false,
        ));
        let p_up = stack.add_paint_layer("HiddenPbrOnly", pbr_only_mask);
        assert!(stack.paint_dab(
            5.0,
            5.0,
            BrushTool::PixelHard,
            &mat,
            2.0,
            1.0,
            1.0,
            &tablet,
            None,
            false,
            false,
        ));
        assert!(stack.set_visibility(p_up, false));
        let before = stack.composite_ex(&params, &opts, &ChannelMask::all());

        assert!(stack.merge_down_with_options(p_up, &params, &opts, &[]));
        assert_eq!(stack.layers.len(), 2);
        assert_eq!(stack.selected_index, p_low);
        let after = stack.composite_ex(&params, &opts, &ChannelMask::all());
        assert_eq!(before.diffuse, after.diffuse);
        assert_eq!(before.height_map, after.height_map);
        assert_eq!(before.normal, after.normal);
        assert_eq!(before.metallic, after.metallic);
    }
}
