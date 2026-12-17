use pbrbuddy::layers::{hash_color_rules, CompositeCache};
use pbrbuddy::pbr::{
    derive_pbr_maps_into, derive_pbr_maps_with_rules, derive_pbr_maps_with_rules_into,
    evaluate_color_rule_weight, rgb_to_hsv,
};
use pbrbuddy::types::{
    BaseChannelOverrides, BrushTool, ChannelMask, ChannelParams, ColorMaskRule, ColorMatchSpace,
    LayerStack, PaintMaterial, PbrGeneratorOptions, PbrMaps, RetroFilterSettings, TabletSettings,
};

#[test]
fn rgb_to_hsv_primaries_and_achromatic() {
    let red = rgb_to_hsv([255, 0, 0]);
    assert!((red[0] - 0.0).abs() < 1e-4);
    assert!((red[1] - 1.0).abs() < 1e-4);
    assert!((red[2] - 1.0).abs() < 1e-4);

    let green = rgb_to_hsv([0, 255, 0]);
    assert!((green[0] - 120.0).abs() < 1e-4);
    assert!((green[1] - 1.0).abs() < 1e-4);

    let blue = rgb_to_hsv([0, 0, 255]);
    assert!((blue[0] - 240.0).abs() < 1e-4);
    assert!((blue[1] - 1.0).abs() < 1e-4);

    let yellow = rgb_to_hsv([255, 255, 0]);
    assert!((yellow[0] - 60.0).abs() < 1e-4);

    let cyan = rgb_to_hsv([0, 255, 255]);
    assert!((cyan[0] - 180.0).abs() < 1e-4);

    let magenta = rgb_to_hsv([255, 0, 255]);
    assert!((magenta[0] - 300.0).abs() < 1e-4);

    let black = rgb_to_hsv([0, 0, 0]);
    assert_eq!(black, [0.0, 0.0, 0.0]);

    let gray = rgb_to_hsv([128, 128, 128]);
    assert_eq!(gray[0], 0.0);
    assert_eq!(gray[1], 0.0);
    assert!((gray[2] - 128.0 / 255.0).abs() < 1e-4);

    // Near-360 red-magenta hue stays strictly in 0.0..360.0
    let near_wrap = rgb_to_hsv([255, 0, 1]);
    assert!(near_wrap[0] >= 0.0 && near_wrap[0] < 360.0);
}

#[test]
fn evaluate_color_rule_weight_hsv_wraparound_feather_and_rgb_distance() {
    let mut rule = ColorMaskRule {
        name: "RedWrap".to_string(),
        enabled: true,
        match_space: ColorMatchSpace::HsvRange,
        target_rgb: [255, 10, 0], // hue ~ 2.35 deg
        tolerance: 15.0,
        feather: 0.2, // band = 18 deg -> 15..=33 deg
        min_saturation: 0.25,
        min_value: 0.20,
        ..ColorMaskRule::default()
    };

    // Hue ~356.5 deg -> circular distance ~5.9 deg <= 15 -> full weight 1.0
    let w_wrap = evaluate_color_rule_weight([255, 0, 15], &rule);
    assert!(
        (w_wrap - 1.0).abs() < 1e-5,
        "expected wraparound weight 1.0, got {w_wrap}"
    );

    // Hue ~24 deg -> circular distance ~21.6 deg -> inside feather band (0, 1)
    let w_feather = evaluate_color_rule_weight([255, 102, 0], &rule);
    assert!(
        w_feather > 0.0 && w_feather < 1.0,
        "expected feathered weight in (0, 1), got {w_feather}"
    );

    // Pure cyan (180 deg) -> outside tolerance + feather -> 0.0
    assert_eq!(evaluate_color_rule_weight([0, 255, 255], &rule), 0.0);

    // Gray / black should be rejected by min_saturation / min_value
    assert_eq!(evaluate_color_rule_weight([180, 180, 180], &rule), 0.0);
    assert_eq!(evaluate_color_rule_weight([0, 0, 0], &rule), 0.0);

    // Disabled or zero-strength rule returns 0.0
    rule.enabled = false;
    assert_eq!(evaluate_color_rule_weight([255, 10, 0], &rule), 0.0);
    rule.enabled = true;
    rule.strength = 0.0;
    assert_eq!(evaluate_color_rule_weight([255, 10, 0], &rule), 0.0);

    // RgbDistance mode matches gray/white/black directly and ignores min_saturation/min_value
    let rgb_rule = ColorMaskRule {
        name: "GrayDist".to_string(),
        enabled: true,
        match_space: ColorMatchSpace::RgbDistance,
        target_rgb: [200, 200, 200],
        tolerance: 0.1,
        feather: 0.2, // band = 0.1 -> 0.1..=0.2
        min_saturation: 0.9,
        min_value: 0.9,
        strength: 1.0,
        ..ColorMaskRule::default()
    };
    assert_eq!(evaluate_color_rule_weight([200, 200, 200], &rgb_rule), 1.0);
    let w_mid = evaluate_color_rule_weight([162, 162, 162], &rgb_rule); // d = 38/255 ~= 0.149 in [0.1..=0.2]
    assert!(w_mid > 0.0 && w_mid < 1.0, "got {w_mid}");
    assert_eq!(evaluate_color_rule_weight([0, 0, 0], &rgb_rule), 0.0);

    // min_saturation / min_value smooth ramp in HsvRange
    let ramp_rule = ColorMaskRule {
        name: "SatRamp".to_string(),
        enabled: true,
        match_space: ColorMatchSpace::HsvRange,
        target_rgb: [255, 0, 0],
        tolerance: 20.0,
        feather: 0.0,
        min_saturation: 0.5,
        min_value: 0.5,
        strength: 1.0,
        ..ColorMaskRule::default()
    };
    assert_eq!(evaluate_color_rule_weight([255, 0, 0], &ramp_rule), 1.0);
    // Slightly below min_saturation (s = 0.45 -> [255, 140, 140]) ramps smoothly in (0, 1)
    let w_sat_ramp = evaluate_color_rule_weight([255, 140, 140], &ramp_rule);
    assert!(w_sat_ramp > 0.0 && w_sat_ramp < 1.0, "got {w_sat_ramp}");
    // Pure gray -> 0.0
    assert_eq!(evaluate_color_rule_weight([200, 200, 200], &ramp_rule), 0.0);
}

#[test]
fn zero_rules_and_disabled_rules_are_bit_exact_with_legacy_pipeline() {
    let w = 24u32;
    let h = 24u32;
    let mut rgba = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let i = ((y * w + x) * 4) as usize;
            rgba[i] = ((x * 11) % 256) as u8;
            rgba[i + 1] = ((y * 13) % 256) as u8;
            rgba[i + 2] = (((x + y) * 7) % 256) as u8;
            rgba[i + 3] = 255;
        }
    }

    let params = ChannelParams::default();
    let options = PbrGeneratorOptions {
        diffuse_deshadow: 0.3,
        diffuse_ao_bake: 0.4,
        diffuse_saturation: 1.15,
        diffuse_brightness: 0.95,
        diffuse_blur_radius: 1,
        diffuse_sharpen: 0.4,
        height_black_level: 0.08,
        height_white_level: 0.92,
        height_blur_radius: 1,
        height_sharpen: 0.3,
        height_highpass_mix: 0.35,
        normal_detail_strength: 0.5,
        normal_detail_radius: 2,
        normal_blur_radius: 1,
        normal_sharpen: 0.25,
        roughness_slope_influence: 0.3,
        roughness_cavity_influence: 0.25,
        roughness_blur_radius: 1,
        roughness_sharpen: 0.2,
        metallic_blur_radius: 1,
        metallic_sharpen: 0.2,
        ao_radius: 3,
        ao_power: 1.4,
        ao_blur_radius: 1,
        ao_sharpen: 0.2,
        emission_blur_radius: 1,
        emission_sharpen: 0.2,
        ..PbrGeneratorOptions::default()
    };

    for mask in [
        ChannelMask::all(),
        ChannelMask {
            height: false,
            ..ChannelMask::all()
        },
    ] {
        let mut legacy = PbrMaps::neutral(0, 0);
        derive_pbr_maps_into(&rgba, w, h, &params, &options, &mask, &mut legacy);

        let mut empty_rules = PbrMaps::neutral(0, 0);
        derive_pbr_maps_with_rules_into(&rgba, w, h, &params, &options, &mask, &[], &mut empty_rules);
        assert_eq!(legacy, empty_rules);

        let disabled_rules = vec![
            ColorMaskRule {
                enabled: false,
                metallic_override: Some(1.0),
                height_override: Some(0.9),
                ..ColorMaskRule::default()
            },
            ColorMaskRule {
                enabled: true,
                strength: 0.0,
                roughness_override: Some(0.1),
                ..ColorMaskRule::default()
            },
        ];
        let mut disabled_out = PbrMaps::neutral(0, 0);
        derive_pbr_maps_with_rules_into(
            &rgba,
            w,
            h,
            &params,
            &options,
            &mask,
            &disabled_rules,
            &mut disabled_out,
        );
        assert_eq!(legacy, disabled_out);
    }
}

#[test]
fn color_rules_height_override_drives_normal_and_ao_and_clamps_channels() {
    let w = 16u32;
    let h = 16u32;
    // Uniform gray background with a bright red square in the center (same luminance? no, even if luma differs,
    // test against height_override=0.95 vs height_override=0.05 on identical diffuse!)
    let mut rgba = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let i = ((y * w + x) * 4) as usize;
            if (5..=10).contains(&x) && (5..=10).contains(&y) {
                // Red patch
                rgba[i..i + 4].copy_from_slice(&[220, 40, 40, 255]);
            } else {
                // Neutral blue-green with exact same BT.601 luma (~94) so without rules height is nearly flat!
                rgba[i..i + 4].copy_from_slice(&[40, 125, 80, 255]);
            }
        }
    }

    let params = ChannelParams::default();
    let options = PbrGeneratorOptions::default();
    let rule_raise = ColorMaskRule {
        name: "RedRaise".to_string(),
        enabled: true,
        match_space: ColorMatchSpace::HsvRange,
        target_rgb: [220, 40, 40],
        tolerance: 20.0,
        feather: 0.1,
        min_saturation: 0.2,
        min_value: 0.1,
        height_override: Some(0.98),
        roughness_override: Some(0.01), // must clamp to 0.04
        metallic_override: Some(1.5),   // must clamp to 1.0
        emission_override: Some([12.0, 6.0, -1.0]), // must clamp to [10.0, 6.0, 0.0]
        strength: 1.0,
    };
    let rule_lower = ColorMaskRule {
        height_override: Some(0.02),
        ..rule_raise.clone()
    };

    let maps_hi = derive_pbr_maps_with_rules(
        &rgba,
        w,
        h,
        &params,
        &options,
        &ChannelMask::all(),
        &[rule_raise],
    );
    let maps_lo = derive_pbr_maps_with_rules(
        &rgba,
        w,
        h,
        &params,
        &options,
        &ChannelMask::all(),
        &[rule_lower],
    );

    let center = (7 * w + 7) as usize;
    let edge = (5 * w + 7) as usize; // top edge of red square
    let bg = (1 * w + 1) as usize;

    assert!((maps_hi.height_map[center] - 0.98).abs() < 1e-4);
    assert!((maps_lo.height_map[center] - 0.02).abs() < 1e-4);
    // Normal at top edge points opposite directions when raised vs lowered!
    assert!(maps_hi.normal[edge][1].abs() > 0.1);
    assert!(
        maps_hi.normal[edge][1] * maps_lo.normal[edge][1] < 0.0,
        "raised normal {:?} vs lowered normal {:?}",
        maps_hi.normal[edge],
        maps_lo.normal[edge]
    );
    // Lowered center has stronger AO darkening than raised center
    assert!(maps_lo.ao[center] < maps_hi.ao[center]);

    // Clamping checks on center pixel
    assert!((maps_hi.roughness[center] - 0.04).abs() < 1e-5);
    assert!((maps_hi.metallic[center] - 1.0).abs() < 1e-5);
    assert!((maps_hi.emission[center][0] - 10.0).abs() < 1e-4);
    assert!((maps_hi.emission[center][1] - 6.0).abs() < 1e-4);
    assert_eq!(maps_hi.emission[center][2], 0.0);

    // Background pixel was NOT matched by the red rule
    assert!(maps_hi.metallic[bg] < 0.5);
    assert_eq!(maps_hi.emission[bg], [0.0, 0.0, 0.0]);

    // Rules > 4 are ignored (5th rule must have no effect)
    let fifth_rule = ColorMaskRule {
        name: "BgIgnored".to_string(),
        enabled: true,
        match_space: ColorMatchSpace::RgbDistance,
        target_rgb: [40, 125, 80],
        tolerance: 0.2,
        metallic_override: Some(1.0),
        strength: 1.0,
        ..ColorMaskRule::default()
    };
    let inactive = ColorMaskRule {
        enabled: false,
        ..ColorMaskRule::default()
    };
    let five_rules = [
        inactive.clone(),
        inactive.clone(),
        inactive.clone(),
        inactive,
        fifth_rule,
    ];
    let maps_five = derive_pbr_maps_with_rules(
        &rgba,
        w,
        h,
        &params,
        &options,
        &ChannelMask::all(),
        &five_rules,
    );
    let maps_none = derive_pbr_maps_with_rules(
        &rgba,
        w,
        h,
        &params,
        &options,
        &ChannelMask::all(),
        &[],
    );
    assert_eq!(maps_five, maps_none);
}

#[test]
fn layer_compositor_cache_invalidates_on_rule_change_and_rect_matches_full() {
    let w = 16u32;
    let h = 16u32;
    let mut base = vec![0u8; (w * h * 4) as usize];
    for px in base.chunks_exact_mut(4) {
        px.copy_from_slice(&[230, 50, 50, 255]);
    }
    let mut stack = LayerStack::new_with_base(w, h, "Base", base);
    let paint_idx = stack.add_paint_layer("Paint", ChannelMask::all());
    stack.selected_index = paint_idx;

    let params = ChannelParams::default();
    let options = PbrGeneratorOptions::default();
    let mask = ChannelMask::all();
    let mut cache = CompositeCache::new();
    let mut out1 = PbrMaps::neutral(0, 0);
    let mut out2 = PbrMaps::neutral(0, 0);

    let rule_a = ColorMaskRule {
        name: "RedMetal".to_string(),
        enabled: true,
        match_space: ColorMatchSpace::HsvRange,
        target_rgb: [230, 50, 50],
        tolerance: 25.0,
        metallic_override: Some(0.95),
        roughness_override: Some(0.15),
        strength: 1.0,
        ..ColorMaskRule::default()
    };
    let rule_b = ColorMaskRule {
        metallic_override: Some(0.10),
        roughness_override: Some(0.85),
        ..rule_a.clone()
    };

    assert_ne!(hash_color_rules(&[rule_a.clone()]), hash_color_rules(&[rule_b.clone()]));

    // Populate Base + LowerStack cache with rule_a
    stack.composite_with_cache_with_rules_into(
        &params,
        &options,
        &mask,
        &[rule_a.clone()],
        &mut cache,
        &mut out1,
    );
    assert!((out1.metallic[0] - 0.95).abs() < 1e-4);
    assert!((out1.roughness[0] - 0.15).abs() < 1e-4);

    // Changing rule_a -> rule_b MUST invalidate both Base and LowerStack caches
    stack.composite_with_cache_with_rules_into(
        &params,
        &options,
        &mask,
        &[rule_b.clone()],
        &mut cache,
        &mut out2,
    );
    assert!((out2.metallic[0] - 0.10).abs() < 1e-4);
    assert!((out2.roughness[0] - 0.85).abs() < 1e-4);

    // Paint a small dab on upper Paint layer and test composite_rect_with_rules_into bit-exactness
    let mat = PaintMaterial {
        color: [40, 200, 80, 255],
        height: 0.9,
        roughness: 0.35,
        metallic: 0.5,
        ao: 1.0,
        emission: [0.0, 0.0, 0.0],
    };
    let dirty = stack
        .paint_dab_ex(
            8.0,
            8.0,
            BrushTool::PixelHard,
            &mat,
            3.0,
            1.0,
            1.0,
            &TabletSettings::default(),
            None,
            true,
            false,
            false,
        )
        .unwrap();

    let mut rect_out = out2.clone();
    stack.composite_rect_with_rules_into(
        &params,
        &options,
        &mask,
        &[rule_b.clone()],
        dirty,
        &mut cache,
        &mut rect_out,
    );

    let mut full_out = PbrMaps::neutral(0, 0);
    let mut fresh_cache = CompositeCache::new();
    stack.composite_with_cache_with_rules_into(
        &params,
        &options,
        &mask,
        &[rule_b],
        &mut fresh_cache,
        &mut full_out,
    );
    assert_eq!(rect_out, full_out);

    // Rule change in composite_rect_with_rules_into also invalidates lower_hit and recomputes
    let mut rect_rule_a = rect_out.clone();
    stack.composite_rect_with_rules_into(
        &params,
        &options,
        &mask,
        &[rule_a],
        dirty,
        &mut cache,
        &mut rect_rule_a,
    );
    assert!((rect_rule_a.metallic[0] - 0.95).abs() < 1e-4);
}

#[test]
fn offset_half_canvas_and_unoffset_lossless_on_even_and_odd_with_masks_and_overrides() {
    for &(w, h) in &[(16u32, 16u32), (127u32, 129u32)] {
        let count = (w * h) as usize;
        let make_rgba = |salt: u8| -> Vec<u8> {
            let mut v = vec![0u8; count * 4];
            for y in 0..h {
                for x in 0..w {
                    let i = (y * w + x) as usize * 4;
                    v[i] = ((x.wrapping_mul(3) ^ y.wrapping_mul(5)).wrapping_add(salt as u32)) as u8;
                    v[i + 1] = ((x.wrapping_add(y.wrapping_mul(7))).wrapping_add(salt as u32)) as u8;
                    v[i + 2] = ((y.wrapping_mul(11)).wrapping_add(salt as u32)) as u8;
                    v[i + 3] = if (x + y) % 5 == 0 { 180 } else { 255 };
                }
            }
            v
        };
        let make_mask = |salt: u8| -> Vec<u8> {
            (0..count)
                .map(|i| ((i as u32 * 17 + salt as u32) % 256) as u8)
                .collect()
        };

        let mut stack = LayerStack::new_with_base(w, h, "Base", make_rgba(1));
        assert!(stack.add_mask(0, 255));
        stack.layers[0].mask = Some(make_mask(10));
        stack.layers[0].base_overrides = Some(BaseChannelOverrides {
            height: Some(make_rgba(2)),
            normal: Some(make_rgba(3)),
            orm: Some(make_rgba(4)),
            emission: Some(make_rgba(5)),
        });

        let paint_idx = stack.add_paint_layer("Paint", ChannelMask::all());
        stack.layers[paint_idx].rgba = make_rgba(6);
        assert!(stack.add_mask(paint_idx, 255));
        stack.layers[paint_idx].mask = Some(make_mask(20));

        // Add Fill & Filter layers (Fill with mask, Filter without mask)
        let fill_idx = stack.add_fill_layer("Fill", PaintMaterial::default(), ChannelMask::all());
        assert!(stack.add_mask(fill_idx, 255));
        stack.layers[fill_idx].mask = Some(make_mask(30));
        let filter_idx = stack.add_filter_layer(
            "Filter",
            RetroFilterSettings::default(),
            ChannelMask::diffuse_only(),
        );

        let orig_layers = stack.layers.clone();

        assert!(stack.offset_half_canvas());

        // Pixel (0, 0) moved to (w/2, h/2) across Base, Paint, mask, and base_overrides
        let dx = (w / 2) as usize;
        let dy = (h / 2) as usize;
        let dst_p = (dy * w as usize + dx) * 4;
        assert_eq!(
            &stack.layers[0].rgba[dst_p..dst_p + 4],
            &orig_layers[0].rgba[0..4]
        );
        assert_eq!(
            &stack.layers[paint_idx].rgba[dst_p..dst_p + 4],
            &orig_layers[paint_idx].rgba[0..4]
        );
        assert_eq!(
            stack.layers[0].mask.as_ref().unwrap()[dy * w as usize + dx],
            orig_layers[0].mask.as_ref().unwrap()[0]
        );
        assert_eq!(
            stack.layers[fill_idx].mask.as_ref().unwrap()[dy * w as usize + dx],
            orig_layers[fill_idx].mask.as_ref().unwrap()[0]
        );
        let ov_orig = orig_layers[0].base_overrides.as_ref().unwrap();
        let ov_shifted = stack.layers[0].base_overrides.as_ref().unwrap();
        assert_eq!(
            &ov_shifted.height.as_ref().unwrap()[dst_p..dst_p + 4],
            &ov_orig.height.as_ref().unwrap()[0..4]
        );
        assert_eq!(
            &ov_shifted.normal.as_ref().unwrap()[dst_p..dst_p + 4],
            &ov_orig.normal.as_ref().unwrap()[0..4]
        );
        assert_eq!(
            &ov_shifted.orm.as_ref().unwrap()[dst_p..dst_p + 4],
            &ov_orig.orm.as_ref().unwrap()[0..4]
        );
        assert_eq!(
            &ov_shifted.emission.as_ref().unwrap()[dst_p..dst_p + 4],
            &ov_orig.emission.as_ref().unwrap()[0..4]
        );

        // Filter layer without mask stays untouched
        assert_eq!(stack.layers[filter_idx], orig_layers[filter_idx]);

        // Unoffset restores bit-exact state even for odd 127x129!
        assert!(stack.unoffset_half_canvas());
        assert_eq!(stack.layers, orig_layers);
    }
}

#[test]
fn clone_stamp_stroke_respects_layer_guards_seamless_and_lock_alpha() {
    let w = 16u32;
    let h = 16u32;
    let mut base = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let p = ((y * w + x) * 4) as usize;
            // Distinct checkerboard/gradient pattern near (2, 2)
            base[p] = (x * 16) as u8;
            base[p + 1] = (y * 16) as u8;
            base[p + 2] = 200;
            base[p + 3] = 255;
        }
    }

    let mut stack = LayerStack::new_with_base(w, h, "Base", base.clone());
    let fill_idx = stack.add_fill_layer("Fill", PaintMaterial::default(), ChannelMask::all());
    let filter_idx = stack.add_filter_layer(
        "Filter",
        RetroFilterSettings::default(),
        ChannelMask::diffuse_only(),
    );

    // Blocked on Fill and Filter when edit_mask == false
    stack.selected_index = fill_idx;
    assert_eq!(
        stack.clone_stamp_dab(&base, 8.0, 8.0, 2.0, 2.0, 3.0, 1.0, 1.0, true, false, false),
        None
    );
    stack.selected_index = filter_idx;
    assert_eq!(
        stack.clone_stamp_dab(&base, 8.0, 8.0, 2.0, 2.0, 3.0, 1.0, 1.0, true, false, false),
        None
    );

    // Allowed on Fill when edit_mask == true and mask exists
    assert!(stack.add_mask(fill_idx, 255));
    stack.selected_index = fill_idx;
    let mask_dirty =
        stack.clone_stamp_dab(&base, 8.0, 8.0, 1.0, 1.0, 3.0, 1.0, 1.0, false, true, false);
    assert!(mask_dirty.is_some());
    assert!(stack.layers[fill_idx].mask.as_ref().unwrap()[8 * 16 + 8] < 255);

    // Allowed on Base layer
    stack.selected_index = 0;
    let base_dirty =
        stack.clone_stamp_dab(&base, 10.0, 10.0, 2.0, 2.0, 1.0, 1.0, 1.0, false, false, false);
    assert_eq!(base_dirty, Some([10, 10, 1, 1]));
    let p_base_dst = (10 * 16 + 10) * 4;
    let p_base_src = (2 * 16 + 2) * 4;
    assert_eq!(
        &stack.layers[0].rgba[p_base_dst..p_base_dst + 4],
        &base[p_base_src..p_base_src + 4]
    );

    // Paint layer: test seamless wrap + lock_alpha + clone_stamp_stroke
    let paint_idx = stack.add_paint_layer("Paint", ChannelMask::all());
    stack.selected_index = paint_idx;

    // Seed pixel (0, 8) with opaque white, leave (15, 8) transparent
    let p_0_8 = (8 * 16 + 0) * 4;
    stack.layers[paint_idx].rgba[p_0_8..p_0_8 + 4].copy_from_slice(&[255, 255, 255, 255]);

    // With lock_alpha=true and seamless=true, stamping at (0, 8) with size=3 affects (0, 8) RGB
    // while leaving transparent (15, 8) untouched (alpha stays 0)
    let dirty_lock = stack.clone_stamp_dab(
        &base, 0.0, 8.0, 0.0, 2.0, 3.0, 1.0, 1.0, true, false, true,
    );
    assert_eq!(dirty_lock, Some([0, 8, 1, 1]));
    let p_src_0_2 = (2 * 16 + 0) * 4;
    assert_eq!(
        &stack.layers[paint_idx].rgba[p_0_8..p_0_8 + 3],
        &base[p_src_0_2..p_src_0_2 + 3]
    );
    assert_eq!(stack.layers[paint_idx].rgba[p_0_8 + 3], 255);
    let p_15_8 = (8 * 16 + 15) * 4;
    assert_eq!(stack.layers[paint_idx].rgba[p_15_8 + 3], 0);

    // Without lock_alpha and with seamless=true, stamping at (0, 8) wraps to x=15 and copies wrapped source x=15
    let dirty_seam = stack.clone_stamp_dab(
        &base, 0.0, 8.0, 0.0, 2.0, 3.0, 1.0, 1.0, true, false, false,
    );
    assert!(dirty_seam.is_some());
    let p_src_15_2 = (2 * 16 + 15) * 4;
    assert_eq!(
        &stack.layers[paint_idx].rgba[p_15_8..p_15_8 + 4],
        &base[p_src_15_2..p_src_15_2 + 4]
    );

    // Stroke from (4, 12) to (8, 12) starting from source (2, 4) copies strip (2..=6, 4)
    let stroke_dirty = stack.clone_stamp_stroke(
        &base,
        &[[4.0, 12.0], [8.0, 12.0]],
        2.0,
        4.0,
        1.0,
        1.0,
        1.0,
        false,
        false,
        false,
    );
    assert_eq!(stroke_dirty, Some([4, 12, 5, 1]));
    for dx in 0..=4usize {
        let dst = (12 * 16 + 4 + dx) * 4;
        let src = (4 * 16 + 2 + dx) * 4;
        assert_eq!(
            &stack.layers[paint_idx].rgba[dst..dst + 4],
            &base[src..src + 4]
        );
    }
}
