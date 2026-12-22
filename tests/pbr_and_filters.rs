use pbrbuddy::filters::{
    apply_palette_dither, apply_pixelizer, apply_retro_filters, apply_uv_dilation, palette_colors,
    resize_rgba,
};
use pbrbuddy::pbr::{
    derive_pbr_maps, generate_sample_crate_texture, height_to_r16, solo_channel_rgba,
};
use pbrbuddy::types::{
    ChannelId, ChannelParams, DitherMode, NormalKernel, PalettePreset, ResizeFilter,
    RetroFilterSettings,
};

fn make_gradient_rgba(w: u32, h: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            let r = ((x as f32 / (w.max(2) - 1) as f32) * 255.0).round() as u8;
            let g = ((y as f32 / (h.max(2) - 1) as f32) * 255.0).round() as u8;
            let b = (((x + y) as f32 / (w + h).max(2) as f32) * 255.0).round() as u8;
            out.extend_from_slice(&[r, g, b, 255]);
        }
    }
    out
}

fn make_step_edge_rgba(w: u32, h: u32) -> Vec<u8> {
    let mut out = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let idx = ((y * w + x) * 4) as usize;
            // Bright left edge (x=0..2), dark right edge (x=w-2..w) to create a wrap seam
            let v = if x < w / 2 { 230 } else { 30 };
            out[idx] = v;
            out[idx + 1] = v;
            out[idx + 2] = v;
            out[idx + 3] = 255;
        }
    }
    out
}

#[test]
fn deterministic_pbr_derivation_from_crate_and_synthetic_textures() {
    let crate_tex = generate_sample_crate_texture(64, 64);
    let params = ChannelParams::default();

    let m1 = derive_pbr_maps(&crate_tex, 64, 64, &params);
    let m2 = derive_pbr_maps(&crate_tex, 64, 64, &params);
    assert_eq!(m1, m2);

    assert_eq!(m1.width, 64);
    assert_eq!(m1.height, 64);
    assert_eq!(m1.diffuse, crate_tex);
    assert_eq!(m1.height_map.len(), 64 * 64);
    assert_eq!(m1.normal.len(), 64 * 64);
    assert_eq!(m1.roughness.len(), 64 * 64);
    assert_eq!(m1.metallic.len(), 64 * 64);
    assert_eq!(m1.ao.len(), 64 * 64);
    assert_eq!(m1.emission.len(), 64 * 64);

    // Every normal must be finite and unit-length
    for n in &m1.normal {
        assert!(n.iter().all(|c| c.is_finite()));
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        assert!((len - 1.0).abs() < 1e-4, "non-unit normal: {n:?}");
    }

    // Synthetic texture with bright gray metal, saturated midtone, dark cavity, and emissive pixel
    let synth = vec![
        220, 220, 220, 255, // bright low-sat -> high metal, high height, emission
        200, 40, 40, 255,   // saturated red -> low metal
        20, 20, 20, 255,    // dark -> low height, high inverted roughness
        128, 128, 128, 255, // neutral mid
    ];
    let sm = derive_pbr_maps(&synth, 2, 2, &params);
    assert!(sm.metallic[0] > sm.metallic[1]);
    assert!(sm.height_map[0] > sm.height_map[2]);
    assert!(sm.roughness[2] > sm.roughness[0]);
    assert!(sm.emission[0][0] > 0.0);
    assert_eq!(sm.emission[2], [0.0, 0.0, 0.0]);
}

#[test]
fn channel_sliders_and_toggles_produce_expected_changes() {
    let tex = generate_sample_crate_texture(64, 64);
    let base = ChannelParams::default();
    let m_base = derive_pbr_maps(&tex, 64, 64, &base);

    // 1. height_invert flips height: h + h_inv == 1.0
    let mut p = base.clone();
    p.height_invert = true;
    let m_hinv = derive_pbr_maps(&tex, 64, 64, &p);
    for (&h1, &h2) in m_base.height_map.iter().zip(m_hinv.height_map.iter()) {
        assert!((h1 + h2 - 1.0).abs() < 1e-4);
    }

    // 2. normal_kernel Sobel vs Scharr differs
    let mut p = base.clone();
    p.normal_kernel = NormalKernel::Sobel;
    let m_sobel = derive_pbr_maps(&tex, 64, 64, &p);
    assert_ne!(m_base.normal, m_sobel.normal);

    // 3. normal_flip_y flips sign of Y component only
    let mut p = base.clone();
    p.normal_flip_y = true;
    let m_flipy = derive_pbr_maps(&tex, 64, 64, &p);
    for (n1, n2) in m_base.normal.iter().zip(m_flipy.normal.iter()) {
        assert!((n1[0] - n2[0]).abs() < 1e-5);
        assert!((n1[1] + n2[1]).abs() < 1e-5);
        assert!((n1[2] - n2[2]).abs() < 1e-5);
    }

    // 4. roughness_invert & roughness_base
    let mut p = base.clone();
    p.roughness_invert = false;
    let m_rnoinv = derive_pbr_maps(&tex, 64, 64, &p);
    assert_ne!(m_base.roughness, m_rnoinv.roughness);

    let mut p_high_r = base.clone();
    p_high_r.roughness_base = 0.90;
    let m_rhigh = derive_pbr_maps(&tex, 64, 64, &p_high_r);
    let avg_r_base: f32 = m_base.roughness.iter().sum::<f32>() / m_base.roughness.len() as f32;
    let avg_r_high: f32 = m_rhigh.roughness.iter().sum::<f32>() / m_rhigh.roughness.len() as f32;
    assert!(avg_r_high > avg_r_base);

    // 5. metallic_threshold (higher threshold -> lower mean metallic)
    let mut p = base.clone();
    p.metallic_threshold = 0.85;
    let m_metal_hi = derive_pbr_maps(&tex, 64, 64, &p);
    let avg_m_base: f32 = m_base.metallic.iter().sum::<f32>() / m_base.metallic.len() as f32;
    let avg_m_hi: f32 = m_metal_hi.metallic.iter().sum::<f32>() / m_metal_hi.metallic.len() as f32;
    assert!(avg_m_hi < avg_m_base);

    // 6. ao_intensity & ao_bias (higher intensity/bias -> darker AO)
    let mut p_low_ao = base.clone();
    p_low_ao.ao_intensity = 0.0;
    p_low_ao.ao_bias = 0.0;
    let m_ao_clean = derive_pbr_maps(&tex, 64, 64, &p_low_ao);
    let mut p_hi_ao = base.clone();
    p_hi_ao.ao_intensity = 2.0;
    p_hi_ao.ao_bias = 0.8;
    let m_ao_dark = derive_pbr_maps(&tex, 64, 64, &p_hi_ao);
    let avg_ao_clean: f32 = m_ao_clean.ao.iter().sum::<f32>() / m_ao_clean.ao.len() as f32;
    let avg_ao_dark: f32 = m_ao_dark.ao.iter().sum::<f32>() / m_ao_dark.ao.len() as f32;
    assert!((avg_ao_clean - 1.0).abs() < 1e-5);
    assert!(avg_ao_dark < avg_ao_clean);

    // 7. emission_threshold & emission_strength
    let mut p_emi_low = base.clone();
    p_emi_low.emission_threshold = 0.99;
    let m_emi_none = derive_pbr_maps(&tex, 64, 64, &p_emi_low);
    let mut p_emi_strong = base.clone();
    p_emi_strong.emission_threshold = 0.50;
    p_emi_strong.emission_strength = 2.0;
    let m_emi_strong = derive_pbr_maps(&tex, 64, 64, &p_emi_strong);
    let sum_e = |m: &pbrbuddy::types::PbrMaps| -> f32 {
        m.emission.iter().map(|e| e[0] + e[1] + e[2]).sum()
    };
    assert!(sum_e(&m_emi_strong) > sum_e(&m_base));
    assert!(sum_e(&m_base) > sum_e(&m_emi_none));
}

#[test]
fn solo_channel_rgba_and_r16_match_derived_maps() {
    let tex = generate_sample_crate_texture(32, 32);
    let maps = derive_pbr_maps(&tex, 32, 32, &ChannelParams::default());
    for ch in [
        ChannelId::Final,
        ChannelId::Diffuse,
        ChannelId::Height,
        ChannelId::Normal,
        ChannelId::Roughness,
        ChannelId::Metallic,
        ChannelId::Ao,
        ChannelId::Emission,
    ] {
        let buf = solo_channel_rgba(&maps, ch);
        assert_eq!(buf.len(), 32 * 32 * 4);
    }
    assert_eq!(solo_channel_rgba(&maps, ChannelId::Diffuse), maps.diffuse);
    let r16 = height_to_r16(&maps);
    assert_eq!(r16.len(), 32 * 32);
    assert!(r16.iter().any(|&v| v > 255));
}

#[test]
fn pixelizer_quantizes_uniform_blocks() {
    let grad = make_gradient_rgba(64, 64);
    let pix = apply_pixelizer(&grad, 64, 64, 16); // 64 / 16 = 4x4 blocks
    assert_eq!(pix.len(), 64 * 64 * 4);
    assert_ne!(pix, grad);

    for by in (0..64).step_by(4) {
        for bx in (0..64).step_by(4) {
            let ref_px = &pix[(by * 64 + bx) * 4..(by * 64 + bx) * 4 + 4];
            for dy in 0..4 {
                for dx in 0..4 {
                    let i = ((by + dy) * 64 + (bx + dx)) * 4;
                    assert_eq!(&pix[i..i + 4], ref_px);
                }
            }
        }
    }
}

#[test]
fn resize_nearest_vs_bilinear_behavior() {
    let checker = vec![
        0, 0, 0, 255, 255, 255, 255, 255, //
        255, 255, 255, 255, 0, 0, 0, 255,
    ];
    let nearest = resize_rgba(&checker, 2, 2, 6, 6, ResizeFilter::Nearest, true);
    let bilinear = resize_rgba(&checker, 2, 2, 6, 6, ResizeFilter::Bilinear, true);
    assert_eq!(nearest.len(), 6 * 6 * 4);
    assert_eq!(bilinear.len(), 6 * 6 * 4);
    assert_ne!(nearest, bilinear);
    assert!(nearest.chunks_exact(4).all(|p| p[0] == 0 || p[0] == 255));
    assert!(bilinear.chunks_exact(4).any(|p| p[0] > 0 && p[0] < 255));
}

#[test]
fn palette_quantization_and_distinct_dither_modes() {
    let grad = make_gradient_rgba(48, 48);

    for preset in [
        PalettePreset::Hl1,
        PalettePreset::GameBoy,
        PalettePreset::Custom(vec![[10, 20, 30], [180, 90, 40], [240, 240, 220]]),
    ] {
        let pal = palette_colors(&preset);
        assert!(!pal.is_empty());

        let bayer = apply_palette_dither(&grad, 48, 48, &pal, DitherMode::Bayer4x4, 0.8);
        let floyd = apply_palette_dither(&grad, 48, 48, &pal, DitherMode::FloydSteinberg, 0.8);
        let atkinson = apply_palette_dither(&grad, 48, 48, &pal, DitherMode::Atkinson, 0.8);

        assert_ne!(bayer, floyd);
        assert_ne!(floyd, atkinson);
        assert_ne!(bayer, atkinson);

        for buf in [&bayer, &floyd, &atkinson] {
            for px in buf.chunks_exact(4) {
                assert!(
                    pal.contains(&[px[0], px[1], px[2]]),
                    "pixel {:?} outside palette {:?}",
                    &px[0..3],
                    preset
                );
                assert_eq!(px[3], 255);
            }
        }
    }
}

#[test]
fn seamless_wrap_around_vs_clamped_normal_continuity() {
    let w = 16u32;
    let h = 8u32;
    let step = make_step_edge_rgba(w, h);

    let mut p_seamless = ChannelParams::default();
    p_seamless.seamless = true;
    let m_seamless = derive_pbr_maps(&step, w, h, &p_seamless);

    let mut p_clamped = ChannelParams::default();
    p_clamped.seamless = false;
    let m_clamped = derive_pbr_maps(&step, w, h, &p_clamped);

    // At x=0 and x=w-1, seamless sampling sees the jump across the wrap border and tilts nx,
    // whereas clamped sampling sees identical neighbor heights at the outer edge (nx == 0).
    let n_left_seam = m_seamless.normal[(4 * w) as usize];
    let n_right_seam = m_seamless.normal[(4 * w + (w - 1)) as usize];
    let n_left_clamp = m_clamped.normal[(4 * w) as usize];
    let n_right_clamp = m_clamped.normal[(4 * w + (w - 1)) as usize];

    assert!(n_left_clamp[0].abs() < 1e-5);
    assert!(n_right_clamp[0].abs() < 1e-5);
    assert!(n_left_seam[0].abs() > 0.05);
    assert!(n_right_seam[0].abs() > 0.05);
    assert_ne!(m_seamless.normal, m_clamped.normal);
}

#[test]
fn uv_dilation_expands_transparent_border_clamped_and_seamless() {
    let mut img = vec![0u8; 8 * 8 * 4];
    // Put a single opaque pixel at (0, 4) on the left edge
    let edge_idx = (4 * 8) * 4;
    img[edge_idx..edge_idx + 4].copy_from_slice(&[180, 90, 45, 255]);

    let dilated_clamped = apply_uv_dilation(&img, 8, 8, 1, false);
    // Neighbor (1, 4) becomes opaque, while opposite edge (7, 4) stays alpha == 0
    assert_eq!(dilated_clamped[(4 * 8 + 1) * 4 + 3], 255);
    assert_eq!(dilated_clamped[(4 * 8 + 7) * 4 + 3], 0);

    let dilated_seamless = apply_uv_dilation(&img, 8, 8, 1, true);
    // With seamless wrap, (7, 4) wraps from (0, 4) and becomes opaque with dilated RGB
    let wrapped_idx = (4 * 8 + 7) * 4;
    assert_eq!(&dilated_seamless[wrapped_idx..wrapped_idx + 4], &[180, 90, 45, 255]);

    // Full retro pipeline runs resize -> pixelizer -> dither -> UV dilation
    let settings = RetroFilterSettings {
        pixelizer_enabled: true,
        pixel_size: 8,
        target_size: Some((16, 16)),
        resize_filter: ResizeFilter::Nearest,
        dither_enabled: true,
        palette: PalettePreset::GameBoy,
        dither_mode: DitherMode::Bayer4x4,
        dither_strength: 0.7,
        dither_channels: pbrbuddy::types::ChannelMask::all(),
        seamless_wrap: true,
        uv_dilation_enabled: true,
        uv_dilation_px: 1,
        ..RetroFilterSettings::default()
    };
    let (out, ow, oh) = apply_retro_filters(&img, 8, 8, &settings);
    assert_eq!((ow, oh), (16, 16));
    assert_eq!(out.len(), 16 * 16 * 4);
    assert!(out.chunks_exact(4).any(|p| p[3] == 255));
}
