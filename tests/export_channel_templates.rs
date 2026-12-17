use pbrbuddy::export::build_packed_orm_with_mask;
use pbrbuddy::export_templates::{
    builtin_channel_pack_templates, pack_channels_with_template, sanitize_template_suffix,
};
use pbrbuddy::pbr::{derive_pbr_maps, generate_sample_crate_texture};
use pbrbuddy::types::{
    ChannelMask, ChannelPackSource, ChannelPackTemplate, ChannelParams, ChannelSlotSpec,
    ExportOptions, PbrMaps,
};

fn sample_custom_maps() -> PbrMaps {
    let mut maps = PbrMaps::neutral(2, 2);
    maps.diffuse = vec![
        10, 20, 30, 64, // px 0: alpha ~ 0.251
        40, 50, 60, 128, // px 1: alpha ~ 0.502
        70, 80, 90, 192, // px 2: alpha ~ 0.753
        100, 110, 120, 0, // px 3: alpha = 0.0
    ];
    maps.ao = vec![0.2, 0.4, 0.8, 1.0];
    maps.roughness = vec![0.1, 0.3, 0.7, 0.9];
    maps.metallic = vec![0.0, 0.25, 0.75, 1.0];
    maps.height_map = vec![0.0, 0.5, 0.6, 1.0];
    maps
}

#[test]
fn builtin_templates_have_expected_specs() {
    let templates = builtin_channel_pack_templates();
    assert_eq!(templates.len(), 4);

    assert_eq!(templates[0].name, "ORM (AO / Rough / Metal)");
    assert_eq!(templates[0].suffix, "_orm");
    assert!(!templates[0].use_alpha);
    assert_eq!(
        templates[0].slots.map(|s| (s.source, s.invert)),
        [
            (ChannelPackSource::Ao, false),
            (ChannelPackSource::Roughness, false),
            (ChannelPackSource::Metallic, false),
            (ChannelPackSource::One, false),
        ]
    );

    assert_eq!(templates[1].name, "Unity URP Mask Map");
    assert_eq!(templates[1].suffix, "_maskmap");
    assert!(templates[1].use_alpha);
    assert_eq!(
        templates[1].slots.map(|s| (s.source, s.invert)),
        [
            (ChannelPackSource::Metallic, false),
            (ChannelPackSource::Ao, false),
            (ChannelPackSource::Height, false),
            (ChannelPackSource::Smoothness, false),
        ]
    );

    assert_eq!(templates[2].name, "Unreal Engine (AO / R / M)");
    assert_eq!(templates[2].suffix, "_aorm");
    assert!(!templates[2].use_alpha);
    assert_eq!(
        templates[2].slots.map(|s| (s.source, s.invert)),
        [
            (ChannelPackSource::Ao, false),
            (ChannelPackSource::Roughness, false),
            (ChannelPackSource::Metallic, false),
            (ChannelPackSource::One, false),
        ]
    );

    assert_eq!(templates[3].name, "RMA (Rough / Metal / AO)");
    assert_eq!(templates[3].suffix, "_rma");
    assert!(!templates[3].use_alpha);
    assert_eq!(
        templates[3].slots.map(|s| (s.source, s.invert)),
        [
            (ChannelPackSource::Roughness, false),
            (ChannelPackSource::Metallic, false),
            (ChannelPackSource::Ao, false),
            (ChannelPackSource::One, false),
        ]
    );
}

#[test]
fn orm_template_matches_build_packed_orm_with_mask_byte_for_byte() {
    let orm_tpl = &builtin_channel_pack_templates()[0];
    let tex = generate_sample_crate_texture(32, 32);
    let maps = derive_pbr_maps(&tex, 32, 32, &ChannelParams::default());

    let masks = [
        ChannelMask::all(),
        ChannelMask::diffuse_only(),
        ChannelMask {
            ao: false,
            roughness: true,
            metallic: true,
            ..ChannelMask::all()
        },
        ChannelMask {
            ao: true,
            roughness: false,
            metallic: true,
            ..ChannelMask::all()
        },
        ChannelMask {
            ao: true,
            roughness: true,
            metallic: false,
            ..ChannelMask::all()
        },
    ];

    for mask in masks {
        let from_template = pack_channels_with_template(&maps, &mask, orm_tpl);
        let legacy = build_packed_orm_with_mask(&maps, &mask);
        assert_eq!(from_template, legacy, "ORM parity failed for mask {mask:?}");
    }
}

#[test]
fn unity_urp_mask_map_packs_m_ao_h_smoothness_with_alpha() {
    let maps = sample_custom_maps();
    let urp = &builtin_channel_pack_templates()[1];
    let packed = pack_channels_with_template(&maps, &ChannelMask::all(), urp);

    let expected = vec![
        // px 0: M=0.0(0), AO=0.2(51), H=0.0(0), Smoothness=0.9(230)
        0, 51, 0, 230,
        // px 1: M=0.25(64), AO=0.4(102), H=0.5(128), Smoothness=0.7(179)
        64, 102, 128, 179,
        // px 2: M=0.75(191), AO=0.8(204), H=0.6(153), Smoothness=0.3(77)
        191, 204, 153, 77,
        // px 3: M=1.0(255), AO=1.0(255), H=1.0(255), Smoothness=0.1(26)
        255, 255, 255, 26,
    ];
    assert_eq!(packed, expected);
}

#[test]
fn unreal_and_rma_templates_pack_expected_channels() {
    let maps = sample_custom_maps();
    let templates = builtin_channel_pack_templates();
    let unreal = &templates[2];
    let rma = &templates[3];

    let unreal_bytes = pack_channels_with_template(&maps, &ChannelMask::all(), unreal);
    let orm_bytes = pack_channels_with_template(&maps, &ChannelMask::all(), &templates[0]);
    assert_eq!(unreal_bytes, orm_bytes);

    let rma_bytes = pack_channels_with_template(&maps, &ChannelMask::all(), rma);
    let expected_rma = vec![
        // R=Roughness, G=Metallic, B=AO, A=255
        26, 0, 51, 255, // px 0: R=0.1(26), M=0.0(0), AO=0.2(51)
        77, 64, 102, 255, // px 1: R=0.3(77), M=0.25(64), AO=0.4(102)
        179, 191, 204, 255, // px 2: R=0.7(179), M=0.75(191), AO=0.8(204)
        230, 255, 255, 255, // px 3: R=0.9(230), M=1.0(255), AO=1.0(255)
    ];
    assert_eq!(rma_bytes, expected_rma);
}

#[test]
fn smoothness_invert_and_custom_slot_invert_flags() {
    let maps = sample_custom_maps();

    // Smoothness(invert: false) == Roughness(invert: true)
    let smoothness_tpl = ChannelPackTemplate {
        name: "Smooth Test".to_string(),
        suffix: "_smooth".to_string(),
        slots: [
            ChannelSlotSpec {
                source: ChannelPackSource::Smoothness,
                invert: false,
            },
            ChannelSlotSpec {
                source: ChannelPackSource::Smoothness,
                invert: true,
            },
            ChannelSlotSpec {
                source: ChannelPackSource::Roughness,
                invert: true,
            },
            ChannelSlotSpec {
                source: ChannelPackSource::DiffuseAlpha,
                invert: true,
            },
        ],
        use_alpha: true,
    };

    let packed = pack_channels_with_template(&maps, &ChannelMask::all(), &smoothness_tpl);
    for (i, px) in packed.chunks_exact(4).enumerate() {
        // R: Smoothness(false) == Roughness(true) -> B
        assert_eq!(px[0], px[2], "pixel {i}: Smoothness must match inverted Roughness");
        // G: Smoothness(true) == Roughness(false)
        let expected_rough = (maps.roughness[i] * 255.0).round() as u8;
        assert_eq!(px[1], expected_rough, "pixel {i}: inverted Smoothness must equal Roughness");
        // A: inverted DiffuseAlpha
        let expected_inv_alpha = 255 - maps.diffuse[i * 4 + 3];
        assert_eq!(px[3], expected_inv_alpha, "pixel {i}: inverted DiffuseAlpha");
    }

    // Also verify One/Zero/Height/Metallic/Ao inversion
    let constants_tpl = ChannelPackTemplate {
        name: "Constants & Invert".to_string(),
        suffix: "_const".to_string(),
        slots: [
            ChannelSlotSpec {
                source: ChannelPackSource::One,
                invert: true,
            },
            ChannelSlotSpec {
                source: ChannelPackSource::Zero,
                invert: true,
            },
            ChannelSlotSpec {
                source: ChannelPackSource::Height,
                invert: true,
            },
            ChannelSlotSpec {
                source: ChannelPackSource::Ao,
                invert: true,
            },
        ],
        use_alpha: true,
    };
    let const_packed = pack_channels_with_template(&maps, &ChannelMask::all(), &constants_tpl);
    assert_eq!(
        &const_packed[0..4],
        &[
            0,   // !1.0 -> 0
            255, // !0.0 -> 255
            255, // !0.0 -> 255 (height[0] = 0.0)
            204, // !0.2 -> 0.8 * 255 = 204
        ]
    );
}

#[test]
fn use_alpha_false_forces_alpha_255_even_if_alpha_slot_configured() {
    let maps = sample_custom_maps();
    let tpl = ChannelPackTemplate {
        name: "Opaque Alpha Override".to_string(),
        suffix: "_opaque".to_string(),
        slots: [
            ChannelSlotSpec {
                source: ChannelPackSource::Ao,
                invert: false,
            },
            ChannelSlotSpec {
                source: ChannelPackSource::Roughness,
                invert: false,
            },
            ChannelSlotSpec {
                source: ChannelPackSource::Metallic,
                invert: false,
            },
            ChannelSlotSpec {
                source: ChannelPackSource::Zero,
                invert: false,
            },
        ],
        use_alpha: false,
    };

    let packed = pack_channels_with_template(&maps, &ChannelMask::all(), &tpl);
    for (i, px) in packed.chunks_exact(4).enumerate() {
        assert_eq!(px[3], 255, "pixel {i}: alpha must be forced to 255 when use_alpha == false");
    }
}

#[test]
fn disabled_channel_mask_uses_neutral_fallbacks() {
    let maps = sample_custom_maps();
    let mask = ChannelMask {
        diffuse: false,
        height: false,
        normal: false,
        roughness: false,
        metallic: false,
        ao: false,
        emission: false,
    };

    // Pack all dynamic sources when all channels are disabled
    let tpl_a = ChannelPackTemplate {
        name: "Disabled A".to_string(),
        suffix: "_da".to_string(),
        slots: [
            ChannelSlotSpec {
                source: ChannelPackSource::Ao,
                invert: false,
            },
            ChannelSlotSpec {
                source: ChannelPackSource::Roughness,
                invert: false,
            },
            ChannelSlotSpec {
                source: ChannelPackSource::Metallic,
                invert: false,
            },
            ChannelSlotSpec {
                source: ChannelPackSource::Smoothness,
                invert: false,
            },
        ],
        use_alpha: true,
    };
    let packed_a = pack_channels_with_template(&maps, &mask, &tpl_a);
    for px in packed_a.chunks_exact(4) {
        // AO=1.0(255), Rough=0.5(128), Metal=0.0(0), Smoothness=0.5(128)
        assert_eq!(px, &[255, 128, 0, 128]);
    }

    let tpl_b = ChannelPackTemplate {
        name: "Disabled B".to_string(),
        suffix: "_db".to_string(),
        slots: [
            ChannelSlotSpec {
                source: ChannelPackSource::Height,
                invert: false,
            },
            ChannelSlotSpec {
                source: ChannelPackSource::DiffuseAlpha,
                invert: false,
            },
            ChannelSlotSpec {
                source: ChannelPackSource::Zero,
                invert: false,
            },
            ChannelSlotSpec {
                source: ChannelPackSource::One,
                invert: false,
            },
        ],
        use_alpha: true,
    };
    let packed_b = pack_channels_with_template(&maps, &mask, &tpl_b);
    for px in packed_b.chunks_exact(4) {
        // Height=0.5(128), DiffuseAlpha=1.0(255), Zero=0, One=255
        assert_eq!(px, &[128, 255, 0, 255]);
    }
}

#[test]
fn non_finite_and_out_of_range_values_clamp_and_zero_size_is_empty() {
    let mut maps = PbrMaps::neutral(2, 1);
    maps.ao = vec![f32::NAN, 2.5];
    maps.roughness = vec![f32::INFINITY, -0.5];
    maps.metallic = vec![f32::NEG_INFINITY, 1.5];
    maps.height_map = vec![f32::NAN, -1.0];

    let urp = &builtin_channel_pack_templates()[1];
    let packed = pack_channels_with_template(&maps, &ChannelMask::all(), urp);
    assert_eq!(
        packed,
        vec![
            // px 0: all NaN/Inf fall back to neutral defaults (M=0, AO=255, H=128, Smoothness=128)
            0, 255, 128, 128,
            // px 1: M=1.5->255, AO=2.5->255, H=-1.0->0, R=-0.5->0.0 => Smoothness=1.0->255
            255, 255, 0, 255,
        ]
    );

    let empty = PbrMaps::neutral(0, 0);
    assert!(pack_channels_with_template(&empty, &ChannelMask::all(), urp).is_empty());
}

#[test]
fn sanitize_template_suffix_strips_unsafe_chars_and_handles_invalid_inputs() {
    assert_eq!(sanitize_template_suffix("_orm"), "_orm");
    assert_eq!(sanitize_template_suffix("_maskmap"), "_maskmap");
    assert_eq!(sanitize_template_suffix("-rma_v2"), "-rma_v2");
    assert_eq!(sanitize_template_suffix("../evil/path"), "evilpath");
    assert_eq!(sanitize_template_suffix("..\\..\\_custom"), "_custom");
    assert_eq!(sanitize_template_suffix(""), "_packed");
    assert_eq!(sanitize_template_suffix("   "), "_packed");
    assert_eq!(sanitize_template_suffix("/\\.."), "_packed");
    assert_eq!(sanitize_template_suffix("___---"), "_packed");
}

#[test]
fn json_serialization_roundtrip_and_defaults() {
    for tpl in builtin_channel_pack_templates() {
        let json = serde_json::to_string_pretty(&tpl).expect("serialize template");
        let parsed: ChannelPackTemplate = serde_json::from_str(&json).expect("deserialize template");
        assert_eq!(parsed, tpl);
    }

    let opts = ExportOptions {
        pack_template: Some(builtin_channel_pack_templates()[1].clone()),
        ..ExportOptions::default()
    };
    let opts_json = serde_json::to_string(&opts).expect("serialize ExportOptions");
    let opts_parsed: ExportOptions =
        serde_json::from_str(&opts_json).expect("deserialize ExportOptions");
    assert_eq!(opts_parsed, opts);

    // Partial JSON uses #[serde(default)] cleanly
    let partial: ChannelPackTemplate = serde_json::from_str("{}").expect("partial template");
    assert_eq!(partial, ChannelPackTemplate::default());
}
