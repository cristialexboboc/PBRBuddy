use std::collections::HashSet;
use std::fs;
use std::io::Write;
use std::path::Path;

use flate2::write::ZlibEncoder;
use flate2::Compression;
use image::{ImageBuffer, Rgb, Rgba};
use pbrbuddy::app::PbrBuddyApp;
use pbrbuddy::export::{build_packed_orm_with_mask, ImageExportFormat};
use pbrbuddy::export_templates::{builtin_channel_pack_templates, pack_channels_with_template};
use pbrbuddy::layers::{hash_color_rules, CompositeCache};
use pbrbuddy::palette::extract_palette_median_cut;
use pbrbuddy::pbr::{
    derive_pbr_maps, derive_pbr_maps_ex, derive_pbr_maps_into, derive_pbr_maps_with_rules,
    derive_pbr_maps_with_rules_into, evaluate_color_rule_weight, generate_sample_crate_texture,
    rgb_to_hsv,
};
use pbrbuddy::presets::{batch_convert_folder, builtin_material_presets, BatchConvertConfig};
use pbrbuddy::project::{load_project, save_project, PbrProject, PBRB_MAGIC};
use pbrbuddy::selection::{
    copy_selection, flip_region_horizontal, flip_region_vertical, nudge_selection_pixels,
    paste_clipboard_into, rotate_region_90_ccw, rotate_region_90_cw, ClipboardBuffer,
    SelectionRect,
};
use pbrbuddy::types::{
    BaseChannelOverrides, ChannelMask, ChannelPackSource, ChannelPackTemplate, ChannelParams,
    ChannelSlotSpec, ColorMaskRule, ColorMatchSpace, ControlAction, DitherMode, EnvironmentPreset,
    ExportOptions, KeyBinding, KeyCode, LayerStack, NormalFilterKernel,
    PalettePreset, PbrGeneratorOptions, PbrMaps, RetroFilterSettings, MAX_COLOR_MASK_RULES,
};

fn assert_pbr_maps_bit_exact(a: &PbrMaps, b: &PbrMaps, label: &str) {
    assert_eq!(a.width, b.width, "{label}: width mismatch");
    assert_eq!(a.height, b.height, "{label}: height mismatch");
    assert_eq!(a.diffuse, b.diffuse, "{label}: diffuse mismatch");
    assert_eq!(a.height_map.len(), b.height_map.len(), "{label}: height len");
    for (i, (&x, &y)) in a.height_map.iter().zip(b.height_map.iter()).enumerate() {
        assert_eq!(x.to_bits(), y.to_bits(), "{label}: height bit diff at {i}");
    }
    assert_eq!(a.normal.len(), b.normal.len(), "{label}: normal len");
    for (i, (&x, &y)) in a.normal.iter().zip(b.normal.iter()).enumerate() {
        for c in 0..3 {
            assert_eq!(
                x[c].to_bits(),
                y[c].to_bits(),
                "{label}: normal[{c}] bit diff at {i}"
            );
        }
    }
    assert_eq!(a.roughness.len(), b.roughness.len(), "{label}: rough len");
    for (i, (&x, &y)) in a.roughness.iter().zip(b.roughness.iter()).enumerate() {
        assert_eq!(x.to_bits(), y.to_bits(), "{label}: rough bit diff at {i}");
    }
    assert_eq!(a.metallic.len(), b.metallic.len(), "{label}: metal len");
    for (i, (&x, &y)) in a.metallic.iter().zip(b.metallic.iter()).enumerate() {
        assert_eq!(x.to_bits(), y.to_bits(), "{label}: metal bit diff at {i}");
    }
    assert_eq!(a.ao.len(), b.ao.len(), "{label}: ao len");
    for (i, (&x, &y)) in a.ao.iter().zip(b.ao.iter()).enumerate() {
        assert_eq!(x.to_bits(), y.to_bits(), "{label}: ao bit diff at {i}");
    }
    assert_eq!(a.emission.len(), b.emission.len(), "{label}: emission len");
    for (i, (&x, &y)) in a.emission.iter().zip(b.emission.iter()).enumerate() {
        for c in 0..3 {
            assert_eq!(
                x[c].to_bits(),
                y[c].to_bits(),
                "{label}: emission[{c}] bit diff at {i}"
            );
        }
    }
}

fn px_rgba(buf: &[u8], w: u32, x: u32, y: u32) -> [u8; 4] {
    let p = ((y * w + x) * 4) as usize;
    [buf[p], buf[p + 1], buf[p + 2], buf[p + 3]]
}

fn set_px_rgba(buf: &mut [u8], w: u32, x: u32, y: u32, rgba: [u8; 4]) {
    let p = ((y * w + x) * 4) as usize;
    buf[p..p + 4].copy_from_slice(&rgba);
}

// ============================================================================
// 1. Differential Parity
// ============================================================================

#[test]
fn differential_parity_derive_pbr_maps_with_rules_vs_legacy_across_nontrivial_options() {
    let w = 29u32;
    let h = 23u32;
    let rgba = generate_sample_crate_texture(w, h);
    let params = ChannelParams {
        height_contrast: 1.35,
        height_detail: 0.85,
        height_invert: false,
        normal_strength: 2.6,
        normal_flip_y: true,
        roughness_base: 0.48,
        roughness_contrast: 1.25,
        roughness_invert: false,
        metallic_threshold: 0.45,
        metallic_fuzz: 0.18,
        ao_intensity: 1.15,
        ao_bias: 0.35,
        emission_threshold: 0.72,
        emission_strength: 1.4,
        seamless: false,
        ..ChannelParams::default()
    };

    // Default options: derive_pbr_maps vs derive_pbr_maps_with_rules(&[]) & disabled rules
    let legacy_def = derive_pbr_maps(&rgba, w, h, &params);
    let empty_def = derive_pbr_maps_with_rules(
        &rgba,
        w,
        h,
        &params,
        &PbrGeneratorOptions::default(),
        &ChannelMask::all(),
        &[],
    );
    assert_pbr_maps_bit_exact(&legacy_def, &empty_def, "default_opts_0_rules");

    let non_trivial_options = PbrGeneratorOptions {
        diffuse_deshadow: 0.42,
        diffuse_ao_bake: 0.37,
        diffuse_saturation: 1.28,
        diffuse_brightness: 0.91,
        diffuse_blur_radius: 2,
        diffuse_sharpen: 0.55,
        height_black_level: 0.12,
        height_white_level: 0.89,
        height_blur_radius: 2,
        height_sharpen: 0.45,
        height_highpass_mix: 0.40,
        normal_kernel_override: Some(NormalFilterKernel::Prewitt),
        normal_detail_strength: 0.65,
        normal_detail_radius: 3,
        normal_blur_radius: 1,
        normal_sharpen: 0.35,
        roughness_slope_influence: 0.45,
        roughness_cavity_influence: 0.30,
        roughness_min: 0.08,
        roughness_max: 0.92,
        roughness_blur_radius: 2,
        roughness_sharpen: 0.30,
        metallic_invert: true,
        metallic_sat_weight: 0.52,
        metallic_scale: 1.35,
        metallic_blur_radius: 1,
        metallic_sharpen: 0.25,
        ao_radius: 4,
        ao_power: 1.6,
        ao_blur_radius: 2,
        ao_sharpen: 0.25,
        emission_invert: true,
        emission_tint: [0.8, 1.2, 0.5],
        emission_preserve_hue: false,
        emission_blur_radius: 1,
        emission_sharpen: 0.3,
        ..PbrGeneratorOptions::default()
    };

    // derive_pbr_maps_ex vs derive_pbr_maps_with_rules (ChannelMask::all)
    let legacy_ex = derive_pbr_maps_ex(&rgba, w, h, &params, &non_trivial_options);
    let with_rules_0 = derive_pbr_maps_with_rules(
        &rgba,
        w,
        h,
        &params,
        &non_trivial_options,
        &ChannelMask::all(),
        &[],
    );
    assert_pbr_maps_bit_exact(&legacy_ex, &with_rules_0, "nontrivial_ex_0_rules");

    let disabled_and_zero_rules = vec![
        ColorMaskRule {
            name: "Disabled".to_string(),
            enabled: false,
            metallic_override: Some(1.0),
            roughness_override: Some(0.1),
            height_override: Some(0.95),
            emission_override: Some([5.0, 2.0, 1.0]),
            strength: 1.0,
            ..ColorMaskRule::default()
        },
        ColorMaskRule {
            name: "ZeroStrength".to_string(),
            enabled: true,
            strength: 0.0,
            metallic_override: Some(0.9),
            roughness_override: Some(0.9),
            height_override: Some(0.1),
            emission_override: Some([3.0, 3.0, 3.0]),
            ..ColorMaskRule::default()
        },
        ColorMaskRule {
            name: "NegStrength".to_string(),
            enabled: true,
            strength: -0.5,
            height_override: Some(0.0),
            ..ColorMaskRule::default()
        },
    ];

    for mask in [
        ChannelMask::all(),
        ChannelMask::diffuse_only(),
        ChannelMask {
            height: false,
            ..ChannelMask::all()
        },
        ChannelMask {
            roughness: false,
            metallic: false,
            ..ChannelMask::all()
        },
    ] {
        let mut legacy_into = PbrMaps::neutral(0, 0);
        derive_pbr_maps_into(&rgba, w, h, &params, &non_trivial_options, &mask, &mut legacy_into);

        let mut rules_zero_into = PbrMaps::neutral(0, 0);
        derive_pbr_maps_with_rules_into(
            &rgba,
            w,
            h,
            &params,
            &non_trivial_options,
            &mask,
            &[],
            &mut rules_zero_into,
        );
        assert_pbr_maps_bit_exact(&legacy_into, &rules_zero_into, "into_0_rules");

        let mut rules_dis_into = PbrMaps::neutral(0, 0);
        derive_pbr_maps_with_rules_into(
            &rgba,
            w,
            h,
            &params,
            &non_trivial_options,
            &mask,
            &disabled_and_zero_rules,
            &mut rules_dis_into,
        );
        assert_pbr_maps_bit_exact(&legacy_into, &rules_dis_into, "into_disabled_rules");
    }
}

#[test]
fn differential_parity_orm_template_vs_build_packed_orm_all_channel_mask_combinations() {
    let orm_tpl = builtin_channel_pack_templates()
        .into_iter()
        .find(|t| t.name == "ORM (AO / Rough / Metal)")
        .expect("ORM template");

    let tex = generate_sample_crate_texture(37, 29);
    let maps = derive_pbr_maps(&tex, 37, 29, &ChannelParams::default());

    for ao in [false, true] {
        for roughness in [false, true] {
            for metallic in [false, true] {
                let mask = ChannelMask {
                    ao,
                    roughness,
                    metallic,
                    ..ChannelMask::all()
                };
                let tpl_bytes = pack_channels_with_template(&maps, &mask, &orm_tpl);
                let legacy_bytes = build_packed_orm_with_mask(&maps, &mask);
                assert_eq!(
                    tpl_bytes, legacy_bytes,
                    "ORM template mismatch for ao={ao}, roughness={roughness}, metallic={metallic}"
                );
            }
        }
    }
}

// ============================================================================
// 2. ColorMaskRule Adversarial Edge Cases
// ============================================================================

#[test]
fn color_mask_rule_red_hue_wraparound_358_vs_2_degrees() {
    // [255, 0, 8] -> hue ~ 358.12 deg; [255, 8, 0] -> hue ~ 1.88 deg (circular diff ~ 3.76 deg)
    let rgb_358 = [255, 0, 8];
    let rgb_2 = [255, 8, 0];
    let hsv_358 = rgb_to_hsv(rgb_358);
    let hsv_2 = rgb_to_hsv(rgb_2);
    assert!(hsv_358[0] > 357.0 && hsv_358[0] < 360.0, "got {}", hsv_358[0]);
    assert!(hsv_2[0] > 0.0 && hsv_2[0] < 3.0, "got {}", hsv_2[0]);

    let rule_358 = ColorMaskRule {
        name: "Red358".to_string(),
        enabled: true,
        match_space: ColorMatchSpace::HsvRange,
        target_rgb: rgb_358,
        tolerance: 6.0,
        feather: 0.0,
        min_saturation: 0.2,
        min_value: 0.2,
        strength: 1.0,
        ..ColorMaskRule::default()
    };
    let w_a = evaluate_color_rule_weight(rgb_2, &rule_358);
    assert!((w_a - 1.0).abs() < 1e-6, "358->2 wrap failed: {w_a}");

    let rule_2 = ColorMaskRule {
        target_rgb: rgb_2,
        ..rule_358
    };
    let w_b = evaluate_color_rule_weight(rgb_358, &rule_2);
    assert!((w_b - 1.0).abs() < 1e-6, "2->358 wrap failed: {w_b}");

    // Hue ~ 10 deg ([255, 42, 0]) is > 6 deg away from 2 deg with 0 feather -> 0.0
    assert_eq!(evaluate_color_rule_weight([255, 42, 0], &rule_2), 0.0);
}

#[test]
fn color_mask_rule_nan_and_infinity_sanitized_and_safe_on_direct_eval() {
    for space in [ColorMatchSpace::HsvRange, ColorMatchSpace::RgbDistance] {
        let dirty_rule = ColorMaskRule {
            name: "ToxicFloats".to_string(),
            enabled: true,
            match_space: space,
            target_rgb: [220, 60, 30],
            tolerance: f32::NAN,
            feather: f32::INFINITY,
            min_saturation: f32::NEG_INFINITY,
            min_value: f32::NAN,
            metallic_override: Some(f32::NAN),
            roughness_override: Some(f32::NEG_INFINITY),
            height_override: Some(f32::INFINITY),
            emission_override: Some([f32::NAN, f32::INFINITY, f32::NEG_INFINITY]),
            strength: 1.0,
        };

        let w = evaluate_color_rule_weight([220, 60, 30], &dirty_rule);
        assert!(w.is_finite() && (0.0..=1.0).contains(&w), "weight not finite: {w}");

        let tex = vec![220, 60, 30, 255, 40, 180, 220, 255];
        let maps = derive_pbr_maps_with_rules(
            &tex,
            2,
            1,
            &ChannelParams::default(),
            &PbrGeneratorOptions::default(),
            &ChannelMask::all(),
            &[dirty_rule.clone()],
        );
        assert!(maps.height_map.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
        assert!(maps.roughness.iter().all(|v| v.is_finite() && (0.04..=1.0).contains(v)));
        assert!(maps.metallic.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
        assert!(maps.ao.iter().all(|v| v.is_finite() && (0.05..=1.0).contains(v)));
        assert!(maps.normal.iter().all(|n| n.iter().all(|c| c.is_finite())));
        assert!(maps.emission.iter().all(|e| e.iter().all(|c| c.is_finite() && *c >= 0.0)));

        // Non-finite strength is treated safely (weight 0.0 in eval, sanitized to 1.0 on sanitize_finite)
        let mut inf_strength = dirty_rule.clone();
        inf_strength.strength = f32::INFINITY;
        assert_eq!(evaluate_color_rule_weight([220, 60, 30], &inf_strength), 0.0);

        let mut nan_strength = dirty_rule;
        nan_strength.strength = f32::NAN;
        assert_eq!(evaluate_color_rule_weight([220, 60, 30], &nan_strength), 0.0);

        nan_strength.sanitize_finite();
        assert!(nan_strength.tolerance.is_finite());
        assert!(nan_strength.feather.is_finite());
        assert!(nan_strength.min_saturation.is_finite());
        assert!(nan_strength.min_value.is_finite());
        assert_eq!(nan_strength.strength, 1.0);
        assert_eq!(nan_strength.metallic_override, Some(0.0));
        assert_eq!(nan_strength.roughness_override, Some(0.5));
        assert_eq!(nan_strength.height_override, Some(0.5));
        assert_eq!(nan_strength.emission_override, Some([0.0, 0.0, 0.0]));
    }
}

#[test]
fn color_mask_rule_gt4_truncated_to_4_on_project_load() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("many_rules.pbrb");

    let stack = LayerStack::new_with_base(4, 4, "Base", vec![128u8; 4 * 4 * 4]);
    let mut proj = PbrProject::new("many_rules", 4, 4, stack);
    for i in 0..7 {
        proj.color_mask_rules.push(ColorMaskRule {
            name: format!("Rule_{i}"),
            metallic_override: Some((i as f32) * 0.1),
            ..ColorMaskRule::default()
        });
    }
    save_project(&path, &proj).expect("save project");
    let loaded = load_project(&path).expect("load project");
    assert_eq!(loaded.color_mask_rules.len(), MAX_COLOR_MASK_RULES);
    for i in 0..MAX_COLOR_MASK_RULES {
        assert_eq!(loaded.color_mask_rules[i].name, format!("Rule_{i}"));
    }
}

#[test]
fn filter_layer_plus_color_rules_invalidates_composite_and_rect_caches() {
    let w = 16u32;
    let h = 16u32;
    // Base has bright cyan pixels that match GameBoy / HL1 dithered palette differently or get overridden by color rules
    let mut base = vec![0u8; (w * h * 4) as usize];
    for px in base.chunks_exact_mut(4) {
        px.copy_from_slice(&[240, 40, 40, 255]);
    }
    let mut stack = LayerStack::new_with_base(w, h, "Base", base);
    let filter_settings = RetroFilterSettings {
        dither_enabled: true,
        palette: PalettePreset::Hl1,
        dither_mode: DitherMode::None,
        dither_strength: 1.0,
        ..RetroFilterSettings::default()
    };
    let filter_idx = stack.add_filter_layer("Dither", filter_settings, ChannelMask::all());
    let paint_idx = stack.add_paint_layer("Paint", ChannelMask::all());

    let params = ChannelParams::default();
    let options = PbrGeneratorOptions::default();
    let mask = ChannelMask::all();

    // Determine exact quantized color produced by Filter layer so our ColorMaskRule targets it
    let preview = stack.composite(&params);
    let filtered_rgb = [preview.diffuse[0], preview.diffuse[1], preview.diffuse[2]];

    let rule_a = ColorMaskRule {
        name: "FilteredRuleA".to_string(),
        enabled: true,
        match_space: ColorMatchSpace::RgbDistance,
        target_rgb: filtered_rgb,
        tolerance: 0.05,
        feather: 0.0,
        metallic_override: Some(0.95),
        roughness_override: Some(0.12),
        emission_override: Some([2.5, 0.2, 0.1]),
        strength: 1.0,
        ..ColorMaskRule::default()
    };
    let rule_b = ColorMaskRule {
        metallic_override: Some(0.05),
        roughness_override: Some(0.88),
        emission_override: Some([0.0, 0.0, 0.0]),
        ..rule_a.clone()
    };
    assert_ne!(hash_color_rules(&[rule_a.clone()]), hash_color_rules(&[rule_b.clone()]));

    // Case 1: Filter layer is selected (at/above split_idx -> upper filter path)
    stack.selected_index = filter_idx;
    let mut cache1 = CompositeCache::new();
    let mut out_a = PbrMaps::neutral(0, 0);
    let mut out_b = PbrMaps::neutral(0, 0);
    stack.composite_with_cache_with_rules_into(
        &params,
        &options,
        &mask,
        &[rule_a.clone()],
        &mut cache1,
        &mut out_a,
    );
    assert!((out_a.metallic[0] - 0.95).abs() < 1e-4);
    assert!((out_a.emission[0][0] - 2.5).abs() < 1e-4);

    stack.composite_rect_with_rules_into(
        &params,
        &options,
        &mask,
        &[rule_b.clone()],
        [2, 2, 4, 4],
        &mut cache1,
        &mut out_b,
    );
    assert!((out_b.metallic[0] - 0.05).abs() < 1e-4);
    assert!((out_b.roughness[0] - 0.88).abs() < 1e-4);
    assert_eq!(out_b.emission[0], [0.0, 0.0, 0.0]);

    // Case 2: Paint layer above Filter is selected (Filter is inside lower_stack!)
    stack.selected_index = paint_idx;
    let mut cache2 = CompositeCache::new();
    let mut lower_a = PbrMaps::neutral(0, 0);
    stack.composite_with_cache_with_rules_into(
        &params,
        &options,
        &mask,
        &[rule_a.clone()],
        &mut cache2,
        &mut lower_a,
    );
    assert!((lower_a.metallic[0] - 0.95).abs() < 1e-4);

    // Changing rule_a -> rule_b during composite_rect_with_rules_into MUST invalidate lower_stack containing Filter
    let mut lower_b = lower_a.clone();
    stack.composite_rect_with_rules_into(
        &params,
        &options,
        &mask,
        &[rule_b.clone()],
        [4, 4, 2, 2],
        &mut cache2,
        &mut lower_b,
    );
    let mut fresh_b = PbrMaps::neutral(0, 0);
    stack.composite_with_cache_with_rules_into(
        &params,
        &options,
        &mask,
        &[rule_b],
        &mut CompositeCache::new(),
        &mut fresh_b,
    );
    assert_pbr_maps_bit_exact(&lower_b, &fresh_b, "filter_in_lower_stack_rule_invalidation");
}

// ============================================================================
// 3. Offset Canvas (1x1, 2x2, 127x129, mask + base_overrides)
// ============================================================================

#[test]
fn offset_half_canvas_and_unoffset_1x1_2x2_and_odd_with_masks_and_overrides() {
    for &(w, h) in &[(1u32, 1u32), (2u32, 2u32), (1u32, 5u32), (5u32, 1u32), (127u32, 129u32)] {
        let count = (w * h) as usize;
        let make_rgba = |salt: u8| -> Vec<u8> {
            let mut v = vec![0u8; count * 4];
            for y in 0..h {
                for x in 0..w {
                    let i = (y * w + x) as usize * 4;
                    v[i] = ((x.wrapping_mul(13) ^ y.wrapping_mul(7)).wrapping_add(salt as u32)) as u8;
                    v[i + 1] = ((x.wrapping_add(y.wrapping_mul(19))).wrapping_add(salt as u32)) as u8;
                    v[i + 2] = ((y.wrapping_mul(23)).wrapping_add(salt as u32)) as u8;
                    v[i + 3] = if (x + y) % 3 == 0 { 190 } else { 255 };
                }
            }
            v
        };
        let make_mask = |salt: u8| -> Vec<u8> {
            (0..count)
                .map(|i| ((i as u32 * 29 + salt as u32) % 256) as u8)
                .collect()
        };

        let mut stack = LayerStack::new_with_base(w, h, "Base", make_rgba(1));
        assert!(stack.add_mask(0, 255));
        stack.layers[0].mask = Some(make_mask(11));
        stack.layers[0].base_overrides = Some(BaseChannelOverrides {
            height: Some(make_rgba(2)),
            normal: Some(make_rgba(3)),
            orm: Some(make_rgba(4)),
            emission: Some(make_rgba(5)),
        });
        let paint_idx = stack.add_paint_layer("Paint", ChannelMask::all());
        stack.layers[paint_idx].rgba = make_rgba(6);
        assert!(stack.add_mask(paint_idx, 255));
        stack.layers[paint_idx].mask = Some(make_mask(22));

        let orig = stack.layers.clone();
        let changed = stack.offset_half_canvas();
        if w == 1 && h == 1 {
            assert!(!changed, "1x1 half offset must be a clean no-op");
            assert_eq!(stack.layers, orig);
            assert!(!stack.unoffset_half_canvas());
            assert_eq!(stack.layers, orig);
        } else {
            assert!(changed, "expected offset_half_canvas to mutate {w}x{h}");
            assert!(stack.unoffset_half_canvas());
            assert_eq!(stack.layers, orig, "unoffset failed roundtrip on {w}x{h}");
        }
    }
}

// ============================================================================
// 4. selection.rs Boundary & Safety Probes
// ============================================================================

#[test]
fn selection_rotate_90_cw_nonsquare_near_right_and_bottom_edges() {
    // Case A: Near right edge (x=6, y=1, w=2, h=4) on 8x8 -> rotated (4, 2) clamped to x=4
    let mut buf = vec![0u8; 8 * 8 * 4];
    for sy in 0..4u32 {
        for sx in 0..2u32 {
            set_px_rgba(&mut buf, 8, 6 + sx, 1 + sy, [sx as u8 + 10, sy as u8 + 20, 99, 255]);
        }
    }
    // Neighbor outside region must remain untouched
    set_px_rgba(&mut buf, 8, 0, 0, [77, 88, 99, 255]);

    let (rot_r, dirty_r) = rotate_region_90_cw(
        &mut buf,
        8,
        8,
        SelectionRect {
            x: 6,
            y: 1,
            w: 2,
            h: 4,
        },
    );
    assert_eq!(
        rot_r,
        SelectionRect {
            x: 4,
            y: 1,
            w: 4,
            h: 2
        }
    );
    assert_eq!(dirty_r, Some([4, 1, 4, 4]));
    // Vacated source pixels at (6..8, 3..5) must be cleared to [0,0,0,0]
    for y in 3..5u32 {
        for x in 6..8u32 {
            assert_eq!(px_rgba(&buf, 8, x, y), [0, 0, 0, 0]);
        }
    }
    assert_eq!(px_rgba(&buf, 8, 0, 0), [77, 88, 99, 255]);

    // Case B: Near bottom edge (x=1, y=6, w=4, h=2) on 8x8 -> rotated (2, 4) clamped to y=4
    let mut bot_buf = vec![0u8; 8 * 8 * 4];
    for sy in 0..2u32 {
        for sx in 0..4u32 {
            set_px_rgba(&mut bot_buf, 8, 1 + sx, 6 + sy, [sx as u8 + 1, sy as u8 + 50, 123, 255]);
        }
    }
    let (rot_b, dirty_b) = rotate_region_90_cw(
        &mut bot_buf,
        8,
        8,
        SelectionRect {
            x: 1,
            y: 6,
            w: 4,
            h: 2,
        },
    );
    assert_eq!(
        rot_b,
        SelectionRect {
            x: 1,
            y: 4,
            w: 2,
            h: 4
        }
    );
    assert_eq!(dirty_b, Some([1, 4, 4, 4]));
    // Vacated right pixels at (3..5, 6..8) cleared to [0,0,0,0]
    for y in 6..8u32 {
        for x in 3..5u32 {
            assert_eq!(px_rgba(&bot_buf, 8, x, y), [0, 0, 0, 0]);
        }
    }
    // CW check: (sx=0, sy=0)=[1,50,123,255] -> dx=1, dy=0 -> (2, 4)
    assert_eq!(px_rgba(&bot_buf, 8, 2, 4), [1, 50, 123, 255]);
    // (sx=3, sy=1)=[4,51,123,255] -> dx=0, dy=3 -> (1, 7)
    assert_eq!(px_rgba(&bot_buf, 8, 1, 7), [4, 51, 123, 255]);

    // Case C: Bottom-right corner non-square (x=5, y=5, w=3, h=2) on 8x8 -> (2, 3) anchored at (5, 5)
    let mut corner_buf = vec![0u8; 8 * 8 * 4];
    for sy in 0..2u32 {
        for sx in 0..3u32 {
            set_px_rgba(&mut corner_buf, 8, 5 + sx, 5 + sy, [sx as u8 + 1, sy as u8 + 1, 200, 255]);
        }
    }
    let (rot_c, _) = rotate_region_90_cw(
        &mut corner_buf,
        8,
        8,
        SelectionRect {
            x: 5,
            y: 5,
            w: 3,
            h: 2,
        },
    );
    assert_eq!(
        rot_c,
        SelectionRect {
            x: 5,
            y: 5,
            w: 2,
            h: 3
        }
    );
    // Vacated pixel at (7, 5) and (7, 6) cleared
    assert_eq!(px_rgba(&corner_buf, 8, 7, 5), [0, 0, 0, 0]);
    assert_eq!(px_rgba(&corner_buf, 8, 7, 6), [0, 0, 0, 0]);
}

#[test]
fn selection_nudge_off_canvas_clipping_vs_seamless_wrapping() {
    // Non-seamless partial clip across top-left edge
    let mut buf_clip = vec![0u8; 4 * 4 * 4];
    set_px_rgba(&mut buf_clip, 4, 1, 1, [10, 0, 0, 255]);
    set_px_rgba(&mut buf_clip, 4, 2, 1, [20, 0, 0, 255]);
    set_px_rgba(&mut buf_clip, 4, 1, 2, [30, 0, 0, 255]);
    set_px_rgba(&mut buf_clip, 4, 2, 2, [40, 0, 0, 255]);
    let (sel_clip, dirty_clip) = nudge_selection_pixels(
        &mut buf_clip,
        4,
        4,
        SelectionRect {
            x: 1,
            y: 1,
            w: 2,
            h: 2,
        },
        -2,
        -2,
        false,
    );
    assert_eq!(
        sel_clip,
        Some(SelectionRect {
            x: 0,
            y: 0,
            w: 1,
            h: 1
        })
    );
    assert_eq!(dirty_clip, Some([0, 0, 3, 3]));
    assert_eq!(px_rgba(&buf_clip, 4, 0, 0), [40, 0, 0, 255]);
    assert_eq!(px_rgba(&buf_clip, 4, 1, 1), [0, 0, 0, 0]);
    assert_eq!(px_rgba(&buf_clip, 4, 2, 2), [0, 0, 0, 0]);

    // Seamless wrapping across top-left edge preserves all 4 pixels
    let mut buf_wrap = vec![0u8; 4 * 4 * 4];
    set_px_rgba(&mut buf_wrap, 4, 1, 1, [10, 0, 0, 255]);
    set_px_rgba(&mut buf_wrap, 4, 2, 1, [20, 0, 0, 255]);
    set_px_rgba(&mut buf_wrap, 4, 1, 2, [30, 0, 0, 255]);
    set_px_rgba(&mut buf_wrap, 4, 2, 2, [40, 0, 0, 255]);
    let (sel_wrap, _) = nudge_selection_pixels(
        &mut buf_wrap,
        4,
        4,
        SelectionRect {
            x: 1,
            y: 1,
            w: 2,
            h: 2,
        },
        -2,
        -2,
        true,
    );
    assert!(sel_wrap.is_some());
    assert_eq!(px_rgba(&buf_wrap, 4, 3, 3), [10, 0, 0, 255]);
    assert_eq!(px_rgba(&buf_wrap, 4, 0, 3), [20, 0, 0, 255]);
    assert_eq!(px_rgba(&buf_wrap, 4, 3, 0), [30, 0, 0, 255]);
    assert_eq!(px_rgba(&buf_wrap, 4, 0, 0), [40, 0, 0, 255]);
    // Original interior vacated
    assert_eq!(px_rgba(&buf_wrap, 4, 1, 1), [0, 0, 0, 0]);
    assert_eq!(px_rgba(&buf_wrap, 4, 2, 2), [0, 0, 0, 0]);
}

#[test]
fn selection_paste_lock_alpha_on_zero_alpha_pixels_and_0x0_invalid_safety() {
    // Lock alpha on all-zero-alpha canvas must do nothing and return None
    let mut zero_alpha_canvas = vec![123u8, 45, 67, 0].repeat(3 * 3);
    let clip = ClipboardBuffer {
        width: 2,
        height: 2,
        rgba: vec![255, 10, 20, 255].repeat(4),
    };
    assert_eq!(
        paste_clipboard_into(&mut zero_alpha_canvas, 3, 3, &clip, 0, 0, false, true),
        None
    );
    assert!(zero_alpha_canvas.chunks_exact(4).all(|px| px == [123, 45, 67, 0]));

    // Seamless wrap + lock_alpha: only opaque/semi-transparent destination pixels mutate
    set_px_rgba(&mut zero_alpha_canvas, 3, 0, 0, [10, 20, 30, 128]);
    let dirty = paste_clipboard_into(&mut zero_alpha_canvas, 3, 3, &clip, 2, 2, true, true);
    assert_eq!(dirty, Some([0, 0, 1, 1]));
    assert_eq!(px_rgba(&zero_alpha_canvas, 3, 0, 0), [255, 10, 20, 128]);
    assert_eq!(px_rgba(&zero_alpha_canvas, 3, 2, 2), [123, 45, 67, 0]);

    // 0x0 and invalid/overflowing buffer dimensions never panic
    let mut buf0 = Vec::new();
    let sel = SelectionRect {
        x: 0,
        y: 0,
        w: 2,
        h: 2,
    };
    assert_eq!(copy_selection(&buf0, 0, 0, sel), None);
    assert_eq!(copy_selection(&buf0, u32::MAX, 2, sel), None);
    assert_eq!(paste_clipboard_into(&mut buf0, 0, 0, &clip, 0, 0, true, false), None);
    assert_eq!(nudge_selection_pixels(&mut buf0, 0, 0, sel, 1, 1, true), (None, None));
    assert_eq!(flip_region_horizontal(&mut buf0, 0, 4, sel), None);
    assert_eq!(flip_region_vertical(&mut buf0, 4, 0, sel), None);
    assert_eq!(rotate_region_90_cw(&mut buf0, 0, 0, sel), (sel, None));
    assert_eq!(rotate_region_90_ccw(&mut buf0, 0, 0, sel), (sel, None));

    let bad_clip = ClipboardBuffer {
        width: u32::MAX,
        height: 4,
        rgba: vec![255, 255, 255, 255],
    };
    let mut ok_canvas = vec![0u8; 4 * 4 * 4];
    assert_eq!(
        paste_clipboard_into(&mut ok_canvas, 4, 4, &bad_clip, 0, 0, false, false),
        None
    );
}

// ============================================================================
// 5. palette.rs Median-Cut (>64k pixels, mixed alpha, monochrome, 8/16/32/64)
// ============================================================================

#[test]
fn palette_median_cut_gt_64k_pixels_mixed_alpha_monochrome_and_counts() {
    // 260 x 260 = 67,600 pixels (> 64k)
    let w = 260u32;
    let h = 260u32;
    let mut rgba = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            if (x + y) % 7 == 0 {
                // Transparent decoy bright magenta (alpha == 0 -> must be ignored)
                rgba.extend_from_slice(&[255, 0, 255, 0]);
            } else {
                let r = ((x * 255) / (w - 1)) as u8;
                let g = ((y * 255) / (h - 1)) as u8;
                let b = (((x ^ y) * 3) % 256) as u8;
                let a = if (x * y) % 5 == 0 { 128 } else { 255 };
                rgba.extend_from_slice(&[r, g, b, a]);
            }
        }
    }

    for target in [8usize, 16, 32, 64] {
        let pal = extract_palette_median_cut(&rgba, target);
        assert_eq!(
            pal.len(),
            target,
            "expected {target} colors on >64k diverse texture, got {}",
            pal.len()
        );
        let uniq: HashSet<[u8; 4]> = pal.iter().copied().collect();
        assert_eq!(uniq.len(), target);
        assert!(pal.iter().all(|c| c[3] == 255));
        // Transparent magenta [255, 0, 255] must not pollute extracted palette
        assert!(!pal.contains(&[255, 0, 255, 255]));
    }

    // Monochrome >64k pixels with mixed transparent holes
    let mut mono = Vec::with_capacity((w * h * 4) as usize);
    for i in 0..(w * h) {
        if i % 4 == 0 {
            mono.extend_from_slice(&[200, 10, 10, 0]);
        } else {
            mono.extend_from_slice(&[64, 128, 192, 255]);
        }
    }
    for target in [8usize, 16, 32, 64] {
        let pal = extract_palette_median_cut(&mono, target);
        assert_eq!(pal, vec![[64, 128, 192, 255]]);
    }

    // All-transparent >64k pixels
    let all_trans = vec![255, 128, 64, 0].repeat((w * h) as usize);
    assert!(extract_palette_median_cut(&all_trans, 16).is_empty());
}

// ============================================================================
// 6. presets.rs batch_convert_folder Adversarial Probes
// ============================================================================

fn write_test_png(path: &Path, w: u32, h: u32, seed: u8) {
    let mut img = ImageBuffer::<Rgba<u8>, Vec<u8>>::new(w, h);
    for (x, y, px) in img.enumerate_pixels_mut() {
        *px = Rgba([
            seed.wrapping_add((x * 11) as u8),
            seed.wrapping_add((y * 17) as u8),
            seed.wrapping_add(((x + y) * 7) as u8),
            255,
        ]);
    }
    img.save(path).expect("save png");
}

fn write_test_jpg(path: &Path, w: u32, h: u32, seed: u8) {
    let mut img = ImageBuffer::<Rgb<u8>, Vec<u8>>::new(w, h);
    for (x, y, px) in img.enumerate_pixels_mut() {
        *px = Rgb([
            seed.wrapping_add((x * 9) as u8),
            seed.wrapping_add((y * 13) as u8),
            seed.wrapping_add(((x ^ y) * 5) as u8),
        ]);
    }
    img.save(path).expect("save jpg");
}

#[test]
fn batch_convert_folder_handles_non_images_corrupt_subdirs_and_no_exponential_rerun() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let work_dir = tmp.path().join("batch");
    fs::create_dir_all(&work_dir).unwrap();

    // Valid source images (including spaces in filename -> sanitize_asset_name)
    write_test_png(&work_dir.join("wall brick.png"), 16, 16, 20);
    write_test_jpg(&work_dir.join("metal_plate.jpg"), 16, 16, 90);

    // Corrupted .png and 0-byte .png
    let corrupt_png = work_dir.join("corrupt.png");
    let empty_png = work_dir.join("empty.png");
    fs::write(&corrupt_png, b"NOT_A_PNG_AT_ALL").unwrap();
    fs::write(&empty_png, b"").unwrap();

    // Non-image files that must be ignored
    fs::write(work_dir.join("notes.txt"), b"readme").unwrap();
    fs::write(work_dir.join("meta.json"), b"{}").unwrap();

    // Subdirectories (including a trap directory named `subdir.png/`)
    fs::create_dir_all(work_dir.join("nested_subdir")).unwrap();
    write_test_png(&work_dir.join("nested_subdir").join("ignored.png"), 8, 8, 1);
    fs::create_dir_all(work_dir.join("trap_dir.png")).unwrap();

    let mut export_opts = ExportOptions::default();
    export_opts.pack_template = Some(ChannelPackTemplate {
        name: "Custom Mask".to_string(),
        suffix: "_custommask".to_string(),
        slots: [
            ChannelSlotSpec {
                source: ChannelPackSource::Metallic,
                invert: false,
            },
            ChannelSlotSpec {
                source: ChannelPackSource::Ao,
                invert: false,
            },
            ChannelSlotSpec {
                source: ChannelPackSource::Height,
                invert: false,
            },
            ChannelSlotSpec {
                source: ChannelPackSource::Smoothness,
                invert: false,
            },
        ],
        use_alpha: true,
    });

    let preset = builtin_material_presets()
        .into_iter()
        .find(|p| p.name == "Rusted Metal")
        .unwrap();

    let cfg = BatchConvertConfig {
        input_dir: work_dir.clone(),
        output_dir: work_dir.clone(),
        preset,
        apply_retro_filters: true,
        export_format: ImageExportFormat::Png,
        export_options: export_opts,
        export_godot_tres: true,
        godot_res_prefix: Some("res://batch".to_string()),
    };

    let rep1 = batch_convert_folder(&cfg).expect("batch run 1");
    assert_eq!(rep1.processed, 2);
    assert_eq!(rep1.skipped, 0);
    assert_eq!(rep1.failed.len(), 2);
    let failed_paths: HashSet<_> = rep1.failed.iter().map(|(p, _)| p.clone()).collect();
    assert!(failed_paths.contains(&corrupt_png));
    assert!(failed_paths.contains(&empty_png));

    let list_files = || -> Vec<String> {
        let mut names: Vec<String> = fs::read_dir(&work_dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.path().is_file())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    };
    let files_after_run1 = list_files();
    assert!(files_after_run1.contains(&"wall_brick_diffuse.png".to_string()));
    assert!(files_after_run1.contains(&"wall_brick_custommask.png".to_string()));
    assert!(files_after_run1.contains(&"wall_brick.tres".to_string()));

    // Re-running in the SAME output_dir must skip all generated suffixes and NOT multiply files
    let rep2 = batch_convert_folder(&cfg).expect("batch run 2");
    assert_eq!(rep2.processed, 2);
    assert_eq!(rep2.skipped, 16); // 2 assets * 8 generated PNGs
    assert_eq!(rep2.failed.len(), 2);
    let files_after_run2 = list_files();
    assert_eq!(
        files_after_run1, files_after_run2,
        "re-running in same output_dir caused file multiplication"
    );

    // Run 3 to be doubly sure no exponential growth
    let rep3 = batch_convert_folder(&cfg).expect("batch run 3");
    assert_eq!(rep3.processed, 2);
    assert_eq!(rep3.skipped, 16);
    assert_eq!(list_files(), files_after_run1);
}

// ============================================================================
// 7. Legacy .pbrb Binary Deserialization (Missing ALL new v4 fields)
// ============================================================================

#[test]
fn legacy_pbrb_binary_missing_all_v4_fields_deserializes_cleanly_with_defaults() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("legacy_v3.pbrb");

    let mut stack = LayerStack::new_with_base(8, 8, "LegacyBase", generate_sample_crate_texture(8, 8));
    stack.add_paint_layer("Paint", ChannelMask::all());
    let proj = PbrProject::new("legacy_v3", 8, 8, stack);
    let mut val = serde_json::to_value(&proj).expect("to_value");
    let obj = val.as_object_mut().expect("root object");

    // Remove ALL v4 fields on PbrProject
    for key in [
        "color_mask_rules",
        "last_export_dir",
        "last_export_target",
        "watched_base_image",
        "watch_base_image_enabled",
    ] {
        obj.remove(key);
    }
    // Remove ALL v4 fields on Viewport3DState
    if let Some(vp) = obj.get_mut("viewport").and_then(|v| v.as_object_mut()) {
        for key in [
            "env_preset",
            "parallax_enabled",
            "parallax_scale",
            "parallax_steps",
        ] {
            vp.remove(key);
        }
    }
    // Remove ALL v4 fields on ExportOptions
    if let Some(eo) = obj.get_mut("export_options").and_then(|v| v.as_object_mut()) {
        eo.remove("pack_template");
    }
    // Remove ALL v4 ControlAction entries from controls.bindings (as in a real pre-v4 .pbrb)
    if let Some(bindings) = obj
        .get_mut("controls")
        .and_then(|c| c.get_mut("bindings"))
        .and_then(|b| b.as_object_mut())
    {
        for action in [
            "ToolSelectRect",
            "ToolCloneStamp",
            "QuickReExport",
            "CopySelection",
            "PasteSelection",
            "ClearSelection",
            "CaptureScreenshot3D",
        ] {
            bindings.remove(action);
        }
    }

    let json_bytes = serde_json::to_vec(&val).unwrap();
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
    enc.write_all(&json_bytes).unwrap();
    let mut raw = PBRB_MAGIC.to_vec();
    raw.extend_from_slice(&enc.finish().unwrap());
    fs::write(&path, &raw).unwrap();

    let loaded = load_project(&path).expect("legacy .pbrb should load cleanly");
    assert_eq!(loaded.name, "legacy_v3");
    assert!(loaded.color_mask_rules.is_empty());
    assert!(loaded.last_export_dir.is_none());
    assert!(loaded.last_export_target.is_none());
    assert!(loaded.watched_base_image.is_none());
    assert!(!loaded.watch_base_image_enabled);
    assert_eq!(loaded.viewport.env_preset, EnvironmentPreset::GodotDefaultSky);
    assert!(!loaded.viewport.parallax_enabled);
    assert!((loaded.viewport.parallax_scale - 0.04).abs() < 1e-6);
    assert_eq!(loaded.viewport.parallax_steps, 16);
    assert!(loaded.export_options.pack_template.is_none());

    // Probe: after loading a legacy .pbrb into PbrBuddyApp, do v4 keybindings still resolve in actions_for_key?
    let mut app = PbrBuddyApp::new_for_test();
    app.load_project_from_path(&path, None)
        .expect("app loads legacy .pbrb");
    assert_eq!(
        app.controls.actions_for_key(KeyBinding::with_mods(KeyCode::C, true, false, false)),
        vec![ControlAction::CopySelection],
        "Legacy .pbrb missing v4 ControlAction entries broke Ctrl+C lookup in app.controls!"
    );
    assert_eq!(
        app.controls.actions_for_key(KeyBinding::with_mods(KeyCode::E, true, true, false)),
        vec![ControlAction::QuickReExport],
        "Legacy .pbrb missing v4 ControlAction entries broke Ctrl+Shift+E lookup in app.controls!"
    );
    assert_eq!(
        app.controls.actions_for_key(KeyBinding::new(KeyCode::F12)),
        vec![ControlAction::CaptureScreenshot3D],
        "Legacy .pbrb missing v4 ControlAction entries broke F12 lookup in app.controls!"
    );
}
