use pbrbuddy::filters::{
    adjust_hsl, apply_emboss, apply_extended_filters, apply_gaussian_blur, apply_levels,
    apply_noise, apply_sharpen, make_tileable,
};
use pbrbuddy::gl_viewport::{
    build_gl_draw_params_ex, pack_pbr_textures_rect_with_mask, pack_pbr_textures_with_mask,
    GlViewportScene,
};
use pbrbuddy::history::{PatchTarget, UndoHistory};
use pbrbuddy::mesh::create_primitive;
use pbrbuddy::pbr::{
    apply_channel_mask_neutral, derive_pbr_maps, derive_pbr_maps_ex, derive_pbr_maps_into,
    generate_sample_crate_texture,
};
use pbrbuddy::renderer3d::render_scene_rgba_ex;
use pbrbuddy::types::{
    BlendMode, BrushTool, ChannelMask, ChannelParams, ExtendedFilterOptions, LayerStack,
    MeshData, MeshPrimitive, NormalFilterKernel, PaintMaterial, PbrGeneratorOptions, PbrMaps,
    ResizeFilter, RetroFilterSettings, TabletSettings, Vertex, Viewport3DState, ViewportMetrics,
    ViewportOptions,
};

#[test]
fn derive_pbr_maps_ex_default_is_bit_exact_with_derive_pbr_maps() {
    let tex = generate_sample_crate_texture(64, 64);
    let params = ChannelParams::default();
    let baseline = derive_pbr_maps(&tex, 64, 64, &params);
    let ex = derive_pbr_maps_ex(&tex, 64, 64, &params, &PbrGeneratorOptions::default());

    assert_eq!(baseline.diffuse, ex.diffuse);
    assert_eq!(baseline.height_map, ex.height_map);
    assert_eq!(baseline.normal, ex.normal);
    assert_eq!(baseline.roughness, ex.roughness);
    assert_eq!(baseline.metallic, ex.metallic);
    assert_eq!(baseline.ao, ex.ao);
    assert_eq!(baseline.emission, ex.emission);

    let mut reused = PbrMaps::neutral(16, 16);
    derive_pbr_maps_into(
        &tex,
        64,
        64,
        &params,
        &PbrGeneratorOptions::default(),
        &ChannelMask::all(),
        &mut reused,
    );
    assert_eq!(baseline, reused);
}

#[test]
fn expanded_pbr_options_produce_distinct_deterministic_variations_across_all_7_channels() {
    let tex = generate_sample_crate_texture(64, 64);
    let params = ChannelParams::default();
    let base = derive_pbr_maps(&tex, 64, 64, &params);

    // 1. Diffuse options
    let mut o_diff = PbrGeneratorOptions::default();
    o_diff.diffuse_deshadow = 0.5;
    o_diff.diffuse_ao_bake = 0.4;
    o_diff.diffuse_saturation = 1.4;
    o_diff.diffuse_brightness = 1.15;
    let m_diff = derive_pbr_maps_ex(&tex, 64, 64, &params, &o_diff);
    assert_ne!(m_diff.diffuse, base.diffuse);

    // 2. Height options
    let mut o_h = PbrGeneratorOptions::default();
    o_h.height_black_level = 0.15;
    o_h.height_white_level = 0.85;
    o_h.height_blur_radius = 2;
    o_h.height_highpass_mix = 0.4;
    let m_h = derive_pbr_maps_ex(&tex, 64, 64, &params, &o_h);
    assert_ne!(m_h.height_map, base.height_map);

    // 3. Normal options (Prewitt + detail boost)
    let mut o_n = PbrGeneratorOptions::default();
    o_n.normal_kernel_override = Some(NormalFilterKernel::Prewitt);
    o_n.normal_detail_strength = 1.2;
    o_n.normal_detail_radius = 2;
    let m_n = derive_pbr_maps_ex(&tex, 64, 64, &params, &o_n);
    assert_ne!(m_n.normal, base.normal);
    for n in &m_n.normal {
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        assert!((len - 1.0).abs() < 1e-4);
    }

    // 4. Roughness options
    let mut o_r = PbrGeneratorOptions::default();
    o_r.roughness_slope_influence = 0.8;
    o_r.roughness_cavity_influence = 0.6;
    o_r.roughness_min = 0.15;
    o_r.roughness_max = 0.85;
    let m_r = derive_pbr_maps_ex(&tex, 64, 64, &params, &o_r);
    assert_ne!(m_r.roughness, base.roughness);
    assert!(m_r.roughness.iter().all(|&v| (0.15..=0.85).contains(&v)));

    // 5. Metallic options
    let mut o_m = PbrGeneratorOptions::default();
    o_m.metallic_invert = true;
    o_m.metallic_sat_weight = 0.3;
    o_m.metallic_scale = 1.25;
    let m_m = derive_pbr_maps_ex(&tex, 64, 64, &params, &o_m);
    assert_ne!(m_m.metallic, base.metallic);

    // 6. AO options
    let mut o_ao = PbrGeneratorOptions::default();
    o_ao.ao_radius = 4;
    o_ao.ao_power = 2.0;
    let m_ao = derive_pbr_maps_ex(&tex, 64, 64, &params, &o_ao);
    assert_ne!(m_ao.ao, base.ao);

    // 7. Emission options
    let mut o_emi = PbrGeneratorOptions::default();
    o_emi.emission_tint = [1.0, 0.3, 0.2];
    o_emi.emission_preserve_hue = false;
    let m_emi = derive_pbr_maps_ex(&tex, 64, 64, &params, &o_emi);
    assert_ne!(m_emi.emission, base.emission);
}

#[test]
fn channel_mask_exclusion_and_height_dependency_invariant() {
    let tex = generate_sample_crate_texture(32, 32);
    let params = ChannelParams::default();
    let opts = PbrGeneratorOptions::default();
    let full = derive_pbr_maps(&tex, 32, 32, &params);

    // Disabling Height while keeping Normal & AO enabled MUST still derive accurate Normal & AO!
    let mut mask_no_h = ChannelMask::all();
    mask_no_h.height = false;
    let mut derived_no_h = PbrMaps::neutral(0, 0);
    derive_pbr_maps_into(&tex, 32, 32, &params, &opts, &mask_no_h, &mut derived_no_h);

    assert!(derived_no_h.height_map.iter().all(|&h| (h - 0.5).abs() < 1e-6));
    assert_eq!(derived_no_h.normal, full.normal);
    assert_eq!(derived_no_h.ao, full.ao);

    // Disabling Diffuse resets diffuse to [128, 128, 128, 255] while keeping other channels
    let mut mask_no_diff = ChannelMask::all();
    mask_no_diff.diffuse = false;
    let mut derived_no_diff = PbrMaps::neutral(0, 0);
    derive_pbr_maps_into(&tex, 32, 32, &params, &opts, &mask_no_diff, &mut derived_no_diff);
    assert!(derived_no_diff
        .diffuse
        .chunks_exact(4)
        .all(|p| p == [128, 128, 128, 255]));
    assert_eq!(derived_no_diff.normal, full.normal);

    // apply_channel_mask_neutral neutralizes disabled channels
    let mut masked = full.clone();
    let only_diff = ChannelMask::diffuse_only();
    apply_channel_mask_neutral(&mut masked, &only_diff);
    assert_eq!(masked.diffuse, full.diffuse);
    assert!(masked.height_map.iter().all(|&h| (h - 0.5).abs() < 1e-6));
    assert!(masked.normal.iter().all(|&n| n == [0.0, 0.0, 1.0]));
    assert!(masked.roughness.iter().all(|&r| (r - 0.5).abs() < 1e-6));
    assert!(masked.metallic.iter().all(|&m| m == 0.0));
    assert!(masked.ao.iter().all(|&a| (a - 1.0).abs() < 1e-6));
    assert!(masked.emission.iter().all(|&e| e == [0.0, 0.0, 0.0]));

    // GL packing with mask packs neutral values for disabled channels
    let packed = pack_pbr_textures_with_mask(&full, &only_diff);
    assert!(packed.normal.chunks_exact(4).all(|p| p == [128, 128, 255, 255]));
    assert!(packed.ormh.chunks_exact(4).all(|p| p == [255, 128, 0, 128]));
    assert!(packed.emission.chunks_exact(4).all(|p| p == [0, 0, 0, 255]));
    let packed_rect = pack_pbr_textures_rect_with_mask(&full, [4, 4, 8, 8], &only_diff);
    assert_eq!(packed_rect.width, 8);
    assert_eq!(packed_rect.height, 8);
}

#[test]
fn brush_size_2_distinct_lock_alpha_new_tools_and_layer_ops() {
    let base = vec![80u8; 32 * 32 * 4];
    let mut stack = LayerStack::new_with_base(32, 32, "Base", base);
    let tablet = TabletSettings::default();
    let white = PaintMaterial {
        color: [255, 255, 255, 255],
        ..PaintMaterial::default()
    };

    // Sizes 1, 2, 3, 4 must produce distinct pixel counts (1, 4, 9, 13)
    let mut counts = Vec::new();
    for &sz in &[1.0f32, 2.0, 3.0, 4.0] {
        let p = stack.add_paint_layer(format!("S{sz}"), ChannelMask::all());
        stack.paint_dab(
            16.0,
            16.0,
            BrushTool::PixelHard,
            &white,
            sz,
            1.0,
            1.0,
            &tablet,
            None,
            false,
            false,
        );
        let painted = stack.layers[p]
            .rgba
            .chunks_exact(4)
            .filter(|px| px[3] > 0)
            .count();
        counts.push(painted);
    }
    assert_eq!(counts[0], 1);
    assert_eq!(counts[1], 4);
    assert_eq!(counts[2], 9);
    assert!(counts[3] > counts[2]);

    // Lock alpha preserves existing alpha (0 stays 0, 128 stays 128)
    let p_lock = stack.add_paint_layer("LockAlpha", ChannelMask::all());
    let semi = PaintMaterial {
        color: [50, 100, 150, 128],
        ..PaintMaterial::default()
    };
    stack.paint_dab_ex(
        10.0,
        10.0,
        BrushTool::PixelHard,
        &semi,
        1.0,
        1.0,
        1.0,
        &tablet,
        None,
        false,
        false,
        false,
    );
    let red = PaintMaterial {
        color: [255, 0, 0, 255],
        ..PaintMaterial::default()
    };
    stack.paint_dab_ex(
        10.0,
        10.0,
        BrushTool::PixelHard,
        &red,
        3.0,
        1.0,
        1.0,
        &tablet,
        None,
        false,
        false,
        true,
    );
    let center = (10 * 32 + 10) * 4;
    let neighbor = (10 * 32 + 11) * 4;
    assert_eq!(stack.layers[p_lock].rgba[center + 3], 128);
    assert_eq!(stack.layers[p_lock].rgba[center], 255);
    assert_eq!(stack.layers[p_lock].rgba[neighbor + 3], 0);

    // Ellipse, Gradient, Smudge
    let p_shapes = stack.add_paint_layer("Shapes", ChannelMask::all());
    assert!(stack
        .paint_ellipse(
            4, 4, 14, 12, true, BrushTool::Ellipse, &red, 1.0, 1.0, 1.0, &tablet, None, false,
            false, false
        )
        .is_some());
    assert!(stack.layers[p_shapes].rgba[(8 * 32 + 9) * 4 + 3] > 0);
    assert!(stack
        .paint_gradient(
            0.0,
            0.0,
            31.0,
            0.0,
            [0, 0, 0, 255],
            [255, 255, 255, 255],
            0.5,
            false,
            false,
            false
        )
        .is_some());
    assert!(stack
        .paint_smudge(9.0, 8.0, 20.0, 8.0, 3.0, 0.8, 1.0, &tablet, false, false)
        .is_some());

    // New BlendModes (Screen, Darken, Lighten)
    for mode in [BlendMode::Screen, BlendMode::Darken, BlendMode::Lighten] {
        stack.set_blend_mode(p_shapes, mode);
        let maps = stack.composite(&ChannelParams::default());
        assert_eq!(maps.diffuse.len(), 32 * 32 * 4);
    }

    // Mask quick actions + apply_filter_to_layer + solo_layer + flatten_visible
    assert!(stack.add_mask(p_shapes, 100));
    assert!(stack.invert_mask(p_shapes));
    assert_eq!(stack.layers[p_shapes].mask.as_ref().unwrap()[0], 155);
    assert!(stack.clear_mask(p_shapes, 42));
    assert_eq!(stack.layers[p_shapes].mask.as_ref().unwrap()[0], 42);
    assert!(stack.fill_mask_from_luma(p_shapes));
    assert!(stack.apply_filter_to_layer(
        p_shapes,
        &RetroFilterSettings {
            pixelizer_enabled: true,
            pixel_size: 8,
            ..RetroFilterSettings::default()
        }
    ));
    assert!(stack.solo_layer(p_shapes));
    assert!(stack.layers[p_shapes].visible);
    assert!(!stack.layers[0].visible);
    stack.show_all_layers();
    assert!(stack.flatten_visible(&ChannelParams::default()));
    assert_eq!(stack.layers.len(), 1);
}

#[test]
fn expanded_filters_and_3d_viewport_options() {
    let tex = generate_sample_crate_texture(32, 32);

    let tileable = make_tileable(&tex, 32, 32, 0.25);
    assert_eq!(tileable.len(), tex.len());
    // Opposite border rows/cols should blend continuously
    let hsl = adjust_hsl(&tex, 45.0, 1.2, 0.05);
    let levels = apply_levels(&tex, 0.1, 1.2, 0.9);
    let sharp = apply_sharpen(&tex, 32, 32, 1.0, true);
    let blur = apply_gaussian_blur(&tex, 32, 32, 2, true);
    let emboss = apply_emboss(&tex, 32, 32, 1.5, 45.0, true);
    let noise = apply_noise(&tex, 32, 32, 0.3, true, 42);

    for out in [&tileable, &hsl, &levels, &sharp, &blur, &emboss, &noise] {
        assert_eq!(out.len(), tex.len());
        assert_ne!(out, &tex);
    }

    let ext = apply_extended_filters(
        &tex,
        32,
        32,
        &ExtendedFilterOptions {
            hsl_enabled: true,
            hue_deg: 20.0,
            noise_enabled: true,
            noise_amount: 0.2,
            ..ExtendedFilterOptions::default()
        },
        true,
    );
    assert_ne!(ext, tex);

    // 3D renderer + GL draw params exposure / ambient / env_rotation + ChannelMask + NaN UVs
    let maps = derive_pbr_maps(&tex, 32, 32, &ChannelParams::default());
    let cube = create_primitive(MeshPrimitive::Cube);
    let vp = Viewport3DState::default();
    let opts0 = ViewportOptions::default();
    let mut opts1 = ViewportOptions::default();
    opts1.exposure = 1.8;
    opts1.ambient_strength = 0.55;
    opts1.env_rotation = 1.9;

    let r0 = render_scene_rgba_ex(
        std::slice::from_ref(&cube),
        &maps,
        &vp,
        &opts0,
        &ChannelMask::all(),
        64,
        64,
        [10, 10, 10],
    );
    let r1 = render_scene_rgba_ex(
        std::slice::from_ref(&cube),
        &maps,
        &vp,
        &opts1,
        &ChannelMask::all(),
        64,
        64,
        [10, 10, 10],
    );
    let r_no_diff = render_scene_rgba_ex(
        std::slice::from_ref(&cube),
        &maps,
        &vp,
        &opts0,
        &ChannelMask {
            diffuse: false,
            ..ChannelMask::all()
        },
        64,
        64,
        [10, 10, 10],
    );
    assert_ne!(r0, r1);
    assert_ne!(r0, r_no_diff);

    // Non-finite UV mesh must never panic
    let nan_mesh = MeshData {
        name: "NanUv".to_string(),
        vertices: vec![
            Vertex {
                position: [-1.0, -1.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [f32::NAN, f32::INFINITY],
                tangent: [1.0, 0.0, 0.0, 1.0],
            },
            Vertex {
                position: [1.0, -1.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [1.0, 0.0],
                tangent: [1.0, 0.0, 0.0, 1.0],
            },
            Vertex {
                position: [0.0, 1.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [0.5, 1.0],
                tangent: [1.0, 0.0, 0.0, 1.0],
            },
        ],
        indices: vec![0, 1, 2],
    };
    let nan_img = render_scene_rgba_ex(
        &[nan_mesh],
        &maps,
        &vp,
        &opts0,
        &ChannelMask::all(),
        48,
        48,
        [0, 0, 0],
    );
    assert_eq!(nan_img.len(), 48 * 48 * 4);

    // GL draw params carry ViewportOptions
    let metrics = ViewportMetrics {
        logical_width: 320.0,
        logical_height: 240.0,
        pixels_per_point: 1.0,
        render_scale: 1.0,
        physical_width: 320,
        physical_height: 240,
        aspect_ratio: 320.0 / 240.0,
    };
    let dp = build_gl_draw_params_ex(&[cube], &vp, &opts1, metrics, [0, 0, 0]);
    assert!((dp.exposure - 1.8).abs() < 1e-6);
    assert!((dp.ambient_strength - 0.55).abs() < 1e-6);
    assert!((dp.env_rotation - 1.9).abs() < 1e-6);

    let scene = GlViewportScene::new();
    assert!(scene.is_gl_active());
}

#[test]
fn undo_tile_patch_rejects_mismatched_dimensions_after_resize() {
    let tablet = TabletSettings::default();
    let red = PaintMaterial {
        color: [255, 0, 0, 255],
        ..PaintMaterial::default()
    };

    // Case 1: Resize smaller (16x16 -> 8x8) without an intervening snapshot must not
    // resize layer.rgba back to 16x16 bytes on an 8x8 LayerStack.
    let mut stack_shrink = LayerStack::new_with_base(16, 16, "Base", vec![100u8; 16 * 16 * 4]);
    let p_shrink = stack_shrink.add_paint_layer("Paint", ChannelMask::all());
    let mut hist_shrink = UndoHistory::new(10);
    hist_shrink.begin_tile_patch(&stack_shrink, p_shrink, PatchTarget::Rgba);
    hist_shrink.capture_tile_region(&stack_shrink.layers[p_shrink], 0, 0, 15, 15);
    assert!(stack_shrink
        .paint_dab_ex(
            4.0, 4.0, BrushTool::PixelHard, &red, 3.0, 1.0, 1.0, &tablet, None, false, false,
            false,
        )
        .is_some());
    assert!(hist_shrink.commit_tile_patch());

    stack_shrink.resize(8, 8, ResizeFilter::Nearest);
    let expected_8x8 = stack_shrink.layers[p_shrink].rgba.clone();
    assert!(!hist_shrink.undo(&mut stack_shrink));
    assert_eq!(stack_shrink.layers[p_shrink].rgba.len(), 8 * 8 * 4);
    assert_eq!(stack_shrink.layers[p_shrink].rgba, expected_8x8);

    // Case 2: Resize larger (8x8 -> 16x16) must not swap 8-wide tile rows into a 16-wide buffer.
    let mut stack_grow = LayerStack::new_with_base(8, 8, "Base", vec![100u8; 8 * 8 * 4]);
    let p_grow = stack_grow.add_paint_layer("Paint", ChannelMask::all());
    let mut hist_grow = UndoHistory::new(10);
    hist_grow.begin_tile_patch(&stack_grow, p_grow, PatchTarget::Rgba);
    hist_grow.capture_tile_region(&stack_grow.layers[p_grow], 0, 0, 7, 7);
    assert!(stack_grow
        .paint_dab_ex(
            0.0, 0.0, BrushTool::PixelHard, &red, 3.0, 1.0, 1.0, &tablet, None, false, false,
            false,
        )
        .is_some());
    assert!(hist_grow.commit_tile_patch());

    stack_grow.resize(16, 16, ResizeFilter::Nearest);
    let expected_16x16 = stack_grow.layers[p_grow].rgba.clone();
    assert!(!hist_grow.undo(&mut stack_grow));
    assert_eq!(stack_grow.layers[p_grow].rgba, expected_16x16);
}
