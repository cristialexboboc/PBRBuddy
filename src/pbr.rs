use crate::math::{lerp, sanitize_f32};
use crate::types::{
    ChannelId, ChannelMask, ChannelParams, ColorMaskRule, ColorMatchSpace, NormalFilterKernel,
    NormalKernel, PbrGeneratorOptions, PbrMaps, MAX_COLOR_MASK_RULES,
};

fn separable_box_blur_f32(
    src: &[f32],
    width: u32,
    height: u32,
    radius: u32,
    seamless: bool,
) -> Vec<f32> {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || radius == 0 || src.len() < w.saturating_mul(h) {
        return src.to_vec();
    }
    let r = radius as isize;
    let win = (2 * r + 1) as f64;
    let w_i = w as isize;
    let h_i = h as isize;

    let mut horiz = vec![0.0f32; w * h];
    for y in 0..h {
        let row = &src[y * w..(y + 1) * w];
        let mut sum = 0.0f64;
        for dx in -r..=r {
            let sx = if seamless {
                dx.rem_euclid(w_i) as usize
            } else {
                dx.clamp(0, w_i - 1) as usize
            };
            sum += row[sx] as f64;
        }
        horiz[y * w] = (sum / win) as f32;
        for x in 1..w {
            let add_x = x as isize + r;
            let sub_x = x as isize - r - 1;
            let ax = if seamless {
                add_x.rem_euclid(w_i) as usize
            } else {
                add_x.clamp(0, w_i - 1) as usize
            };
            let sx = if seamless {
                sub_x.rem_euclid(w_i) as usize
            } else {
                sub_x.clamp(0, w_i - 1) as usize
            };
            sum += row[ax] as f64 - row[sx] as f64;
            horiz[y * w + x] = (sum / win) as f32;
        }
    }

    let mut out = vec![0.0f32; w * h];
    for x in 0..w {
        let mut sum = 0.0f64;
        for dy in -r..=r {
            let sy = if seamless {
                dy.rem_euclid(h_i) as usize
            } else {
                dy.clamp(0, h_i - 1) as usize
            };
            sum += horiz[sy * w + x] as f64;
        }
        out[x] = (sum / win) as f32;
        for y in 1..h {
            let add_y = y as isize + r;
            let sub_y = y as isize - r - 1;
            let ay = if seamless {
                add_y.rem_euclid(h_i) as usize
            } else {
                add_y.clamp(0, h_i - 1) as usize
            };
            let sy = if seamless {
                sub_y.rem_euclid(h_i) as usize
            } else {
                sub_y.clamp(0, h_i - 1) as usize
            };
            sum += horiz[ay * w + x] as f64 - horiz[sy * w + x] as f64;
            out[y * w + x] = (sum / win) as f32;
        }
    }
    out
}

fn smooth_blur_f32(
    src: &[f32],
    width: u32,
    height: u32,
    radius: u32,
    seamless: bool,
) -> Vec<f32> {
    if radius == 0 || width == 0 || height == 0 || src.len() < (width as usize).saturating_mul(height as usize) {
        return src.to_vec();
    }
    if radius == 1 {
        return separable_box_blur_f32(src, width, height, 1, seamless);
    }
    let r1 = (radius + 1) / 2;
    let r2 = radius / 2;
    let pass1 = separable_box_blur_f32(src, width, height, r1, seamless);
    separable_box_blur_f32(&pass1, width, height, r2, seamless)
}

fn sharpen_f32(
    src: &[f32],
    width: u32,
    height: u32,
    amount: f32,
    seamless: bool,
    min_val: f32,
    max_val: f32,
) -> Vec<f32> {
    let count = (width as usize).saturating_mul(height as usize);
    if !amount.is_finite() || amount <= 1e-6 || width == 0 || height == 0 || src.len() < count {
        return src.to_vec();
    }
    let amt = amount.clamp(0.0, 4.0);
    let w_i = width as i64;
    let h_i = height as i64;
    let w_u = width as usize;
    let mut out = vec![0.0f32; count];

    let sample = |x: i64, y: i64| -> f32 {
        let (wx, wy) = if seamless {
            (x.rem_euclid(w_i) as usize, y.rem_euclid(h_i) as usize)
        } else {
            (x.clamp(0, w_i - 1) as usize, y.clamp(0, h_i - 1) as usize)
        };
        src[wy * w_u + wx]
    };

    for y in 0..h_i {
        for x in 0..w_i {
            let idx = (y as usize) * w_u + (x as usize);
            let c = src[idx];
            let n = sample(x, y - 1);
            let s = sample(x, y + 1);
            let l = sample(x - 1, y);
            let r = sample(x + 1, y);
            let lap = c * 4.0 - (n + s + l + r);
            out[idx] = (c + lap * amt * 0.25).clamp(min_val, max_val);
        }
    }
    out
}

/// Apply smooth blur followed by 3x3 unsharp sharpen on a single-channel `f32` buffer.
pub(crate) fn apply_scalar_blur_sharpen(
    buf: &mut Vec<f32>,
    width: u32,
    height: u32,
    blur_radius: u32,
    sharpen: f32,
    seamless: bool,
    min_val: f32,
    max_val: f32,
) {
    let count = (width as usize).saturating_mul(height as usize);
    if width == 0 || height == 0 || buf.len() < count {
        return;
    }
    if blur_radius > 0 {
        let mut blurred = smooth_blur_f32(buf, width, height, blur_radius, seamless);
        for v in &mut blurred {
            *v = v.clamp(min_val, max_val);
        }
        *buf = blurred;
    }
    if sharpen.is_finite() && sharpen > 1e-6 {
        *buf = sharpen_f32(buf, width, height, sharpen, seamless, min_val, max_val);
    }
}

/// Apply smooth blur and/or 3x3 XY sharpen to tangent-space normals, re-normalizing to unit length.
pub(crate) fn apply_normal_blur_sharpen(
    buf: &mut Vec<[f32; 3]>,
    width: u32,
    height: u32,
    blur_radius: u32,
    sharpen: f32,
    seamless: bool,
) {
    let count = (width as usize).saturating_mul(height as usize);
    let do_blur = blur_radius > 0;
    let do_sharpen = sharpen.is_finite() && sharpen > 1e-6;
    if (!do_blur && !do_sharpen) || width == 0 || height == 0 || buf.len() < count {
        return;
    }

    if do_blur {
        let mut nx = Vec::with_capacity(count);
        let mut ny = Vec::with_capacity(count);
        let mut nz = Vec::with_capacity(count);
        for n in &buf[..count] {
            nx.push(n[0]);
            ny.push(n[1]);
            nz.push(n[2]);
        }
        let bx = smooth_blur_f32(&nx, width, height, blur_radius, seamless);
        let by = smooth_blur_f32(&ny, width, height, blur_radius, seamless);
        let bz = smooth_blur_f32(&nz, width, height, blur_radius, seamless);
        for i in 0..count {
            let vx = bx[i];
            let vy = by[i];
            let vz = bz[i].max(1e-4);
            let len = (vx * vx + vy * vy + vz * vz).sqrt();
            if len > 1e-8 && len.is_finite() {
                buf[i] = [vx / len, vy / len, vz / len];
            } else {
                buf[i] = [0.0, 0.0, 1.0];
            }
        }
    }

    if do_sharpen {
        let src = buf.clone();
        let amt = sharpen.clamp(0.0, 4.0);
        let w_i = width as i64;
        let h_i = height as i64;
        let w_u = width as usize;

        let sample = |x: i64, y: i64| -> [f32; 3] {
            let (wx, wy) = if seamless {
                (x.rem_euclid(w_i) as usize, y.rem_euclid(h_i) as usize)
            } else {
                (x.clamp(0, w_i - 1) as usize, y.clamp(0, h_i - 1) as usize)
            };
            src[wy * w_u + wx]
        };

        for y in 0..h_i {
            for x in 0..w_i {
                let idx = (y as usize) * w_u + (x as usize);
                let c = src[idx];
                let n = sample(x, y - 1);
                let s = sample(x, y + 1);
                let l = sample(x - 1, y);
                let r = sample(x + 1, y);
                let lap_x = c[0] * 4.0 - (n[0] + s[0] + l[0] + r[0]);
                let lap_y = c[1] * 4.0 - (n[1] + s[1] + l[1] + r[1]);
                let nx = (c[0] + lap_x * amt * 0.25).clamp(-4.0, 4.0);
                let ny = (c[1] + lap_y * amt * 0.25).clamp(-4.0, 4.0);
                let nz = c[2].max(0.05);
                let len = (nx * nx + ny * ny + nz * nz).sqrt();
                if len > 1e-8 && len.is_finite() {
                    buf[idx] = [nx / len, ny / len, nz / len];
                } else {
                    buf[idx] = [0.0, 0.0, 1.0];
                }
            }
        }
    }
}

/// Apply smooth blur and/or 3x3 unsharp sharpen per RGB component on linear `[f32; 3]` maps.
pub(crate) fn apply_rgb_blur_sharpen(
    buf: &mut Vec<[f32; 3]>,
    width: u32,
    height: u32,
    blur_radius: u32,
    sharpen: f32,
    seamless: bool,
    min_val: f32,
    max_val: f32,
) {
    let count = (width as usize).saturating_mul(height as usize);
    let do_blur = blur_radius > 0;
    let do_sharpen = sharpen.is_finite() && sharpen > 1e-6;
    if (!do_blur && !do_sharpen) || width == 0 || height == 0 || buf.len() < count {
        return;
    }

    let mut ch_r = Vec::with_capacity(count);
    let mut ch_g = Vec::with_capacity(count);
    let mut ch_b = Vec::with_capacity(count);
    for px in &buf[..count] {
        ch_r.push(px[0]);
        ch_g.push(px[1]);
        ch_b.push(px[2]);
    }
    apply_scalar_blur_sharpen(
        &mut ch_r,
        width,
        height,
        blur_radius,
        sharpen,
        seamless,
        min_val,
        max_val,
    );
    apply_scalar_blur_sharpen(
        &mut ch_g,
        width,
        height,
        blur_radius,
        sharpen,
        seamless,
        min_val,
        max_val,
    );
    apply_scalar_blur_sharpen(
        &mut ch_b,
        width,
        height,
        blur_radius,
        sharpen,
        seamless,
        min_val,
        max_val,
    );
    for i in 0..count {
        buf[i] = [ch_r[i], ch_g[i], ch_b[i]];
    }
}

/// Apply smooth blur and/or 3x3 unsharp sharpen to RGBA8 RGB channels, preserving alpha.
pub(crate) fn apply_rgba_blur_sharpen(
    buf: &mut Vec<u8>,
    width: u32,
    height: u32,
    blur_radius: u32,
    sharpen: f32,
    seamless: bool,
) {
    let count = (width as usize).saturating_mul(height as usize);
    let do_blur = blur_radius > 0;
    let do_sharpen = sharpen.is_finite() && sharpen > 1e-6;
    if (!do_blur && !do_sharpen) || width == 0 || height == 0 || buf.len() < count * 4 {
        return;
    }

    if do_blur {
        let mut ch_r = Vec::with_capacity(count);
        let mut ch_g = Vec::with_capacity(count);
        let mut ch_b = Vec::with_capacity(count);
        for i in 0..count {
            let p = i * 4;
            ch_r.push(buf[p] as f32);
            ch_g.push(buf[p + 1] as f32);
            ch_b.push(buf[p + 2] as f32);
        }
        let br = smooth_blur_f32(&ch_r, width, height, blur_radius, seamless);
        let bg = smooth_blur_f32(&ch_g, width, height, blur_radius, seamless);
        let bb = smooth_blur_f32(&ch_b, width, height, blur_radius, seamless);
        for i in 0..count {
            let p = i * 4;
            buf[p] = br[i].round().clamp(0.0, 255.0) as u8;
            buf[p + 1] = bg[i].round().clamp(0.0, 255.0) as u8;
            buf[p + 2] = bb[i].round().clamp(0.0, 255.0) as u8;
        }
    }

    if do_sharpen {
        *buf = crate::filters::apply_sharpen(buf, width, height, sharpen, seamless);
    }
}

/// Reset any disabled channel in `maps` to neutral PBR defaults.
pub fn apply_channel_mask_neutral(maps: &mut PbrMaps, mask: &ChannelMask) {
    let count = (maps.width as usize).saturating_mul(maps.height as usize);
    if !mask.diffuse {
        maps.diffuse.resize(count * 4, 0);
        for px in maps.diffuse.chunks_exact_mut(4) {
            px[0] = 128;
            px[1] = 128;
            px[2] = 128;
            px[3] = 255;
        }
    }
    if !mask.height {
        maps.height_map.resize(count, 0.5);
        maps.height_map.fill(0.5);
    }
    if !mask.normal {
        maps.normal.resize(count, [0.0, 0.0, 1.0]);
        maps.normal.fill([0.0, 0.0, 1.0]);
    }
    if !mask.roughness {
        maps.roughness.resize(count, 0.5);
        maps.roughness.fill(0.5);
    }
    if !mask.metallic {
        maps.metallic.resize(count, 0.0);
        maps.metallic.fill(0.0);
    }
    if !mask.ao {
        maps.ao.resize(count, 1.0);
        maps.ao.fill(1.0);
    }
    if !mask.emission {
        maps.emission.resize(count, [0.0, 0.0, 0.0]);
        maps.emission.fill([0.0, 0.0, 0.0]);
    }
}

/// Fast proxy downsampler for large textures (preserves aspect ratio so max dimension <= `max_dim`).
pub fn downsample_rgba_proxy(
    rgba: &[u8],
    width: u32,
    height: u32,
    max_dim: u32,
) -> (Vec<u8>, u32, u32) {
    if width == 0 || height == 0 {
        return (Vec::new(), 0, 0);
    }
    let expected = (width as usize).saturating_mul(height as usize) * 4;
    let copy_normalized = || {
        let mut out = vec![0u8; expected];
        let copy_len = rgba.len().min(expected);
        out[..copy_len].copy_from_slice(&rgba[..copy_len]);
        if copy_len < expected {
            for i in (copy_len / 4)..(width as usize * height as usize) {
                out[i * 4 + 3] = 255;
            }
        }
        out
    };
    if max_dim == 0 || (width <= max_dim && height <= max_dim) {
        return (copy_normalized(), width, height);
    }

    let (dst_w, dst_h) = if width >= height {
        let dw = max_dim.max(1);
        let dh = ((height as u64 * dw as u64) / width as u64).max(1) as u32;
        (dw, dh)
    } else {
        let dh = max_dim.max(1);
        let dw = ((width as u64 * dh as u64) / height as u64).max(1) as u32;
        (dw, dh)
    };

    let mut out = vec![0u8; (dst_w as usize) * (dst_h as usize) * 4];
    let sw = width as usize;
    let sh = height as usize;
    let dw = dst_w as usize;
    let dh = dst_h as usize;

    for dy in 0..dh {
        let y0 = (dy * sh) / dh;
        let y1 = (((dy + 1) * sh) / dh).max(y0 + 1).min(sh);
        for dx in 0..dw {
            let x0 = (dx * sw) / dw;
            let x1 = (((dx + 1) * sw) / dw).max(x0 + 1).min(sw);
            let mut sr = 0u32;
            let mut sg = 0u32;
            let mut sb = 0u32;
            let mut sa = 0u32;
            let mut cnt = 0u32;
            for sy in y0..y1 {
                for sx in x0..x1 {
                    let p = (sy * sw + sx) * 4;
                    if p + 3 < rgba.len() {
                        sr += rgba[p] as u32;
                        sg += rgba[p + 1] as u32;
                        sb += rgba[p + 2] as u32;
                        sa += rgba[p + 3] as u32;
                    } else {
                        sa += 255;
                    }
                    cnt += 1;
                }
            }
            let d = (dy * dw + dx) * 4;
            let c = cnt.max(1);
            out[d] = (sr / c) as u8;
            out[d + 1] = (sg / c) as u8;
            out[d + 2] = (sb / c) as u8;
            out[d + 3] = (sa / c) as u8;
        }
    }

    (out, dst_w, dst_h)
}

#[inline]
fn smoothstep_unit(edge0: f32, edge1: f32, x: f32) -> f32 {
    if edge1 <= edge0 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Convert sRGB `[r, g, b]` (`0..=255`) to HSV `[hue_deg in 0.0..360.0, sat in 0.0..=1.0, val in 0.0..=1.0]`.
pub fn rgb_to_hsv(rgb: [u8; 3]) -> [f32; 3] {
    let r = rgb[0] as f32 / 255.0;
    let g = rgb[1] as f32 / 255.0;
    let b = rgb[2] as f32 / 255.0;
    let max_c = r.max(g).max(b);
    let min_c = r.min(g).min(b);
    let delta = max_c - min_c;
    let val = max_c.clamp(0.0, 1.0);
    let sat = if max_c > 1e-6 {
        (delta / max_c).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let mut hue = if delta <= 1e-6 {
        0.0
    } else if max_c == r {
        60.0 * (((g - b) / delta).rem_euclid(6.0))
    } else if max_c == g {
        60.0 * (((b - r) / delta) + 2.0)
    } else {
        60.0 * (((r - g) / delta) + 4.0)
    };
    hue = hue.rem_euclid(360.0);
    if hue >= 360.0 {
        hue = 0.0;
    }
    [hue, sat, val]
}

/// Evaluate a `ColorMaskRule` match weight in `[0.0, 1.0]` for an sRGB `[r, g, b]` pixel.
///
/// Returns `0.0` when `!rule.enabled` or `rule.strength <= 0.0`.
pub fn evaluate_color_rule_weight(rgb: [u8; 3], rule: &ColorMaskRule) -> f32 {
    if !rule.enabled || !rule.strength.is_finite() || rule.strength <= 0.0 {
        return 0.0;
    }
    let feather = sanitize_f32(rule.feather, 0.25, 0.0, 1.0);
    match rule.match_space {
        ColorMatchSpace::HsvRange => {
            let [px_hue, px_sat, px_val] = rgb_to_hsv(rgb);
            let [target_hue, _, _] = rgb_to_hsv(rule.target_rgb);
            let tol = sanitize_f32(rule.tolerance, 24.0, 0.0, 180.0);
            let min_sat = sanitize_f32(rule.min_saturation, 0.15, 0.0, 1.0);
            let min_val = sanitize_f32(rule.min_value, 0.10, 0.0, 1.0);

            let raw_dh = (px_hue - target_hue).abs().rem_euclid(360.0);
            let dh = raw_dh.min(360.0 - raw_dh);
            let hue_w = if dh <= tol {
                1.0
            } else if feather > 1e-6 {
                let band = feather * 90.0;
                if dh >= tol + band {
                    0.0
                } else {
                    1.0 - smoothstep_unit(tol, tol + band, dh)
                }
            } else {
                0.0
            };
            if hue_w <= 0.0 {
                return 0.0;
            }

            let sat_w = if min_sat <= 0.0 || px_sat >= min_sat {
                1.0
            } else {
                let sat_low = (min_sat * 0.5).max(min_sat - 0.1).max(0.0);
                smoothstep_unit(sat_low, min_sat, px_sat)
            };
            if sat_w <= 0.0 {
                return 0.0;
            }

            let val_w = if min_val <= 0.0 || px_val >= min_val {
                1.0
            } else {
                let val_low = (min_val * 0.5).max(min_val - 0.1).max(0.0);
                smoothstep_unit(val_low, min_val, px_val)
            };

            (hue_w * sat_w * val_w).clamp(0.0, 1.0)
        }
        ColorMatchSpace::RgbDistance => {
            let tol = sanitize_f32(rule.tolerance, 0.2, 0.0, 1.0);
            let dr = rgb[0] as f32 - rule.target_rgb[0] as f32;
            let dg = rgb[1] as f32 - rule.target_rgb[1] as f32;
            let db = rgb[2] as f32 - rule.target_rgb[2] as f32;
            let max_dist = (3.0f32 * 255.0 * 255.0).sqrt();
            let d = ((dr * dr + dg * dg + db * db).sqrt() / max_dist).clamp(0.0, 1.0);
            if d <= tol {
                1.0
            } else if feather > 1e-6 {
                let band = feather * 0.5;
                if d >= tol + band {
                    0.0
                } else {
                    (1.0 - smoothstep_unit(tol, tol + band, d)).clamp(0.0, 1.0)
                }
            } else {
                0.0
            }
        }
    }
}

/// Derive all PBR texture channels into a reusable `PbrMaps` buffer, respecting `ChannelMask`,
/// `PbrGeneratorOptions`, and up to `MAX_COLOR_MASK_RULES` color-mask override rules.
///
/// Computes internal height whenever `mask.height || mask.normal || mask.ao` so disabling `Height`
/// alone still produces accurate `Normal` and `AO` maps before resetting `height_map` to `0.5`.
pub fn derive_pbr_maps_with_rules_into(
    diffuse_rgba: &[u8],
    width: u32,
    height: u32,
    params: &ChannelParams,
    options: &PbrGeneratorOptions,
    mask: &ChannelMask,
    rules: &[ColorMaskRule],
    out: &mut PbrMaps,
) {
    let mut p = params.clone();
    p.sanitize_finite();
    let mut opt = options.clone();
    opt.sanitize_finite();

    let mut active_rules: [Option<ColorMaskRule>; MAX_COLOR_MASK_RULES] = [None, None, None, None];
    let mut active_count = 0usize;
    for r in rules.iter().take(MAX_COLOR_MASK_RULES) {
        if r.enabled && r.strength.is_finite() && r.strength > 0.0 {
            let mut sanitized = r.clone();
            sanitized.sanitize_finite();
            if sanitized.strength > 0.0 {
                active_rules[active_count] = Some(sanitized);
                active_count += 1;
            }
        }
    }

    let count = (width as usize).saturating_mul(height as usize);
    out.width = width;
    out.height = height;
    if width == 0 || height == 0 || count == 0 {
        out.diffuse.clear();
        out.height_map.clear();
        out.normal.clear();
        out.roughness.clear();
        out.metallic.clear();
        out.ao.clear();
        out.emission.clear();
        return;
    }

    let expected_bytes = count * 4;
    out.diffuse.resize(expected_bytes, 0);
    if mask.diffuse {
        let copy_len = diffuse_rgba.len().min(expected_bytes);
        out.diffuse[..copy_len].copy_from_slice(&diffuse_rgba[..copy_len]);
        if copy_len < expected_bytes {
            out.diffuse[copy_len..].fill(0);
            for i in (copy_len / 4)..count {
                out.diffuse[i * 4 + 3] = 255;
            }
        }
    } else {
        for px in out.diffuse.chunks_exact_mut(4) {
            px[0] = 128;
            px[1] = 128;
            px[2] = 128;
            px[3] = 255;
        }
    }

    let need_height = mask.height || mask.normal || mask.ao;
    if need_height {
        out.height_map.resize(count, 0.5);
    } else {
        out.height_map.resize(count, 0.5);
        out.height_map.fill(0.5);
    }
    out.normal.resize(count, [0.0, 0.0, 1.0]);
    if !mask.normal {
        out.normal.fill([0.0, 0.0, 1.0]);
    }
    out.roughness.resize(count, 0.5);
    if !mask.roughness {
        out.roughness.fill(0.5);
    }
    out.metallic.resize(count, 0.0);
    if !mask.metallic {
        out.metallic.fill(0.0);
    }
    out.ao.resize(count, 1.0);
    if !mask.ao {
        out.ao.fill(1.0);
    }
    out.emission.resize(count, [0.0, 0.0, 0.0]);
    if !mask.emission {
        out.emission.fill([0.0, 0.0, 0.0]);
    }

    let default_metallic_opts = !opt.metallic_invert
        && (opt.metallic_sat_weight - 0.85).abs() < 1e-6
        && (opt.metallic_scale - 1.0).abs() < 1e-6;
    let default_emission_opts = !opt.emission_invert
        && (opt.emission_tint[0] - 1.0).abs() < 1e-6
        && (opt.emission_tint[1] - 1.0).abs() < 1e-6
        && (opt.emission_tint[2] - 1.0).abs() < 1e-6
        && opt.emission_preserve_hue;
    let default_diffuse_opts = opt.diffuse_deshadow <= 1e-6
        && opt.diffuse_ao_bake <= 1e-6
        && (opt.diffuse_saturation - 1.0).abs() < 1e-6
        && (opt.diffuse_brightness - 1.0).abs() < 1e-6;
    let default_height_opts = opt.height_black_level <= 1e-6
        && (opt.height_white_level - 1.0).abs() < 1e-6
        && opt.height_blur_radius == 0
        && opt.height_sharpen <= 1e-6
        && opt.height_highpass_mix <= 1e-6;
    let default_roughness_opts = opt.roughness_slope_influence <= 1e-6
        && opt.roughness_cavity_influence <= 1e-6
        && (opt.roughness_min - 0.04).abs() < 1e-6
        && (opt.roughness_max - 1.0).abs() < 1e-6;

    let read_px = |i: usize| -> (f32, f32, f32) {
        let idx = i * 4;
        if idx + 2 < diffuse_rgba.len() {
            (
                diffuse_rgba[idx] as f32 / 255.0,
                diffuse_rgba[idx + 1] as f32 / 255.0,
                diffuse_rgba[idx + 2] as f32 / 255.0,
            )
        } else {
            (0.0, 0.0, 0.0)
        }
    };

    // Optional diffuse pre-adjustments (only if non-default & diffuse enabled)
    if mask.diffuse && !default_diffuse_opts {
        let local_luma = if opt.diffuse_deshadow > 1e-6 {
            let mut luma_buf = vec![0.0f32; count];
            for (i, l) in luma_buf.iter_mut().enumerate() {
                let (r, g, b) = read_px(i);
                *l = 0.299 * r + 0.587 * g + 0.114 * b;
            }
            Some(separable_box_blur_f32(&luma_buf, width, height, 6, p.seamless))
        } else {
            None
        };

        for i in 0..count {
            let idx = i * 4;
            let mut r = out.diffuse[idx] as f32 / 255.0;
            let mut g = out.diffuse[idx + 1] as f32 / 255.0;
            let mut b = out.diffuse[idx + 2] as f32 / 255.0;

            if let Some(ref ll) = local_luma {
                let luma = 0.299 * r + 0.587 * g + 0.114 * b;
                let mean_l = ll[i];
                if luma < mean_l {
                    let lift = (mean_l - luma) * opt.diffuse_deshadow;
                    r = (r + lift).clamp(0.0, 1.0);
                    g = (g + lift).clamp(0.0, 1.0);
                    b = (b + lift).clamp(0.0, 1.0);
                }
            }

            if (opt.diffuse_saturation - 1.0).abs() >= 1e-6 {
                let luma = 0.299 * r + 0.587 * g + 0.114 * b;
                r = luma + (r - luma) * opt.diffuse_saturation;
                g = luma + (g - luma) * opt.diffuse_saturation;
                b = luma + (b - luma) * opt.diffuse_saturation;
            }

            if (opt.diffuse_brightness - 1.0).abs() >= 1e-6 {
                r *= opt.diffuse_brightness;
                g *= opt.diffuse_brightness;
                b *= opt.diffuse_brightness;
            }

            out.diffuse[idx] = (r.clamp(0.0, 1.0) * 255.0).round() as u8;
            out.diffuse[idx + 1] = (g.clamp(0.0, 1.0) * 255.0).round() as u8;
            out.diffuse[idx + 2] = (b.clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }

    // Pass 1: Per-pixel Height, Roughness, Metallic, Emission
    let h_range = (opt.height_white_level - opt.height_black_level).max(0.01);
    let metal_denom = (p.metallic_fuzz * 2.0).max(0.01);
    let emi_denom = (1.0 - p.emission_threshold).max(0.02);

    for i in 0..count {
        let (r, g, b) = read_px(i);
        let luma = 0.299 * r + 0.587 * g + 0.114 * b;
        let max_c = r.max(g).max(b);
        let min_c = r.min(g).min(b);
        let sat = if max_c > 0.001 {
            (max_c - min_c) / max_c
        } else {
            0.0
        };

        if need_height {
            let mut h = ((luma - 0.5) * p.height_contrast + 0.5).clamp(0.0, 1.0);
            h = (h * (0.65 + 0.35 * p.height_detail)).clamp(0.0, 1.0);
            if p.height_invert {
                h = 1.0 - h;
            }
            if !default_height_opts {
                h = ((h - opt.height_black_level) / h_range).clamp(0.0, 1.0);
            }
            out.height_map[i] = h.clamp(0.0, 1.0);
        }

        if mask.roughness {
            let rough_src = if p.roughness_invert { 1.0 - luma } else { luma };
            let r_val = ((rough_src - 0.5) * p.roughness_contrast + p.roughness_base)
                .clamp(opt.roughness_min, opt.roughness_max);
            out.roughness[i] = if default_roughness_opts {
                ((rough_src - 0.5) * p.roughness_contrast + p.roughness_base).clamp(0.04, 1.0)
            } else {
                r_val
            };
        }

        if mask.metallic {
            if default_metallic_opts {
                let metal_signal = luma * (1.0 - sat * 0.85);
                out.metallic[i] =
                    ((metal_signal - (p.metallic_threshold - p.metallic_fuzz)) / metal_denom)
                        .clamp(0.0, 1.0);
            } else {
                let metal_signal = luma * (1.0 - sat * opt.metallic_sat_weight);
                let mut m =
                    ((metal_signal - (p.metallic_threshold - p.metallic_fuzz)) / metal_denom)
                        .clamp(0.0, 1.0);
                m = (m * opt.metallic_scale).clamp(0.0, 1.0);
                if opt.metallic_invert {
                    m = 1.0 - m;
                }
                out.metallic[i] = m.clamp(0.0, 1.0);
            }
        }

        if mask.emission {
            let emi_signal = luma.max(max_c * 0.92);
            if default_emission_opts {
                if emi_signal > p.emission_threshold {
                    let glow = (((emi_signal - p.emission_threshold) / emi_denom)
                        * p.emission_strength)
                        .clamp(0.0, 1.0);
                    out.emission[i] = [r * glow, g * glow, b * glow];
                } else {
                    out.emission[i] = [0.0, 0.0, 0.0];
                }
            } else {
                let sig = if opt.emission_invert {
                    1.0 - emi_signal
                } else {
                    emi_signal
                };
                if sig > p.emission_threshold {
                    let glow = (((sig - p.emission_threshold) / emi_denom) * p.emission_strength)
                        .clamp(0.0, 1.0);
                    let [cr, cg, cb] = if opt.emission_preserve_hue {
                        [r, g, b]
                    } else {
                        [1.0, 1.0, 1.0]
                    };
                    out.emission[i] = [
                        (cr * glow * opt.emission_tint[0]).clamp(0.0, 4.0),
                        (cg * glow * opt.emission_tint[1]).clamp(0.0, 4.0),
                        (cb * glow * opt.emission_tint[2]).clamp(0.0, 4.0),
                    ];
                } else {
                    out.emission[i] = [0.0, 0.0, 0.0];
                }
            }
        }

        if active_count > 0 {
            let idx = i * 4;
            let px_rgb = if idx + 2 < diffuse_rgba.len() {
                [
                    diffuse_rgba[idx],
                    diffuse_rgba[idx + 1],
                    diffuse_rgba[idx + 2],
                ]
            } else {
                [0, 0, 0]
            };
            for rule in active_rules[..active_count].iter().flatten() {
                let w = evaluate_color_rule_weight(px_rgb, rule);
                let eff = (w * rule.strength).clamp(0.0, 1.0);
                if eff <= 0.0 {
                    continue;
                }
                if need_height {
                    if let Some(ov_h) = rule.height_override {
                        out.height_map[i] = lerp(out.height_map[i], ov_h, eff).clamp(0.0, 1.0);
                    }
                }
                if mask.roughness {
                    if let Some(ov_r) = rule.roughness_override {
                        out.roughness[i] = lerp(out.roughness[i], ov_r, eff).clamp(0.04, 1.0);
                    }
                }
                if mask.metallic {
                    if let Some(ov_m) = rule.metallic_override {
                        out.metallic[i] = lerp(out.metallic[i], ov_m, eff).clamp(0.0, 1.0);
                    }
                }
                if mask.emission {
                    if let Some(ov_e) = rule.emission_override {
                        let cur = out.emission[i];
                        out.emission[i] = [
                            lerp(cur[0], ov_e[0], eff).clamp(0.0, 10.0),
                            lerp(cur[1], ov_e[1], eff).clamp(0.0, 10.0),
                            lerp(cur[2], ov_e[2], eff).clamp(0.0, 10.0),
                        ];
                    }
                }
            }
        }
    }

    // Optional height blur, sharpen & highpass micro-detail before normal/AO
    if need_height
        && (opt.height_blur_radius > 0
            || opt.height_sharpen > 1e-6
            || opt.height_highpass_mix > 1e-6)
    {
        let orig_for_hp = if opt.height_highpass_mix > 1e-6 {
            Some(out.height_map.clone())
        } else {
            None
        };
        apply_scalar_blur_sharpen(
            &mut out.height_map,
            width,
            height,
            opt.height_blur_radius,
            opt.height_sharpen,
            p.seamless,
            0.0,
            1.0,
        );
        if let Some(orig) = orig_for_hp {
            let low = separable_box_blur_f32(&orig, width, height, 2, p.seamless);
            for i in 0..count {
                let detail = orig[i] - low[i];
                out.height_map[i] =
                    (out.height_map[i] + detail * opt.height_highpass_mix).clamp(0.0, 1.0);
            }
        }
    }

    // Pass 2: Normal & Cavity AO from height_map
    if mask.normal || mask.ao {
        let w_i = width as i64;
        let h_i = height as i64;
        let w_u = width as usize;
        let height_ref = &out.height_map;

        let sample_h = |x: i64, y: i64| -> f32 {
            let (wx, wy) = if p.seamless {
                (x.rem_euclid(w_i) as usize, y.rem_euclid(h_i) as usize)
            } else {
                (
                    x.clamp(0, w_i - 1) as usize,
                    y.clamp(0, h_i - 1) as usize,
                )
            };
            height_ref[wy * w_u + wx]
        };

        let kernel = opt.normal_kernel_override.unwrap_or(match p.normal_kernel {
            NormalKernel::Scharr => NormalFilterKernel::Scharr,
            NormalKernel::Sobel => NormalFilterKernel::Sobel,
        });
        let (k_side, k_center, norm_div) = match kernel {
            NormalFilterKernel::Scharr => (3.0f32, 10.0f32, 16.0f32),
            NormalFilterKernel::Sobel => (1.0f32, 2.0f32, 4.0f32),
            NormalFilterKernel::Prewitt => (1.0f32, 1.0f32, 3.0f32),
        };
        let flip_y = if p.normal_flip_y { -1.0f32 } else { 1.0f32 };
        let detail_str = opt.normal_detail_strength;
        let detail_rad = opt.normal_detail_radius as i64;
        let ao_rad = opt.ao_radius as i64;
        let ao_pow = opt.ao_power;
        let fast_ao = ao_rad <= 1 && (ao_pow - 1.0).abs() < 1e-6;

        for y in 0..h_i {
            for x in 0..w_i {
                let tl = sample_h(x - 1, y - 1);
                let t = sample_h(x, y - 1);
                let tr = sample_h(x + 1, y - 1);
                let l = sample_h(x - 1, y);
                let c = sample_h(x, y);
                let r = sample_h(x + 1, y);
                let bl = sample_h(x - 1, y + 1);
                let b = sample_h(x, y + 1);
                let br = sample_h(x + 1, y + 1);

                let idx = (y as usize) * w_u + (x as usize);

                if mask.normal {
                    let dx = ((tr * k_side + r * k_center + br * k_side)
                        - (tl * k_side + l * k_center + bl * k_side))
                        / norm_div;
                    let dy = ((bl * k_side + b * k_center + br * k_side)
                        - (tl * k_side + t * k_center + tr * k_side))
                        / norm_div;

                    let mut nx = -dx * p.normal_strength;
                    let mut ny = -dy * p.normal_strength * flip_y;
                    if detail_str > 1e-6 {
                        let d_dx = (sample_h(x + detail_rad, y) - sample_h(x - detail_rad, y))
                            / (2.0 * detail_rad as f32);
                        let d_dy = (sample_h(x, y + detail_rad) - sample_h(x, y - detail_rad))
                            / (2.0 * detail_rad as f32);
                        nx -= d_dx * detail_str;
                        ny -= d_dy * detail_str * flip_y;
                    }
                    let nz = 1.0f32;
                    let len = (nx * nx + ny * ny + nz * nz).sqrt();
                    if len > 1e-8 && len.is_finite() {
                        out.normal[idx] = [nx / len, ny / len, nz / len];
                    } else {
                        out.normal[idx] = [0.0, 0.0, 1.0];
                    }
                }

                if mask.ao {
                    if fast_ao {
                        let avg_neighbors = (tl + t + tr + l + r + bl + b + br) / 8.0;
                        let cavity = (avg_neighbors - c).max(0.0);
                        out.ao[idx] =
                            (1.0 - cavity * 3.5 * p.ao_intensity - (1.0 - c) * p.ao_bias * 0.45)
                                .clamp(0.12, 1.0);
                    } else {
                        let mut sum = 0.0f32;
                        let mut weight_sum = 0.0f32;
                        let dirs = [
                            (-1i64, -1i64),
                            (0, -1),
                            (1, -1),
                            (-1, 0),
                            (1, 0),
                            (-1, 1),
                            (0, 1),
                            (1, 1),
                        ];
                        for ring in 1..=ao_rad {
                            let w_ring = 1.0 / (ring as f32);
                            for &(dx, dy) in &dirs {
                                sum += sample_h(x + dx * ring, y + dy * ring) * w_ring;
                                weight_sum += w_ring;
                            }
                        }
                        let avg_neighbors = sum / weight_sum.max(1e-6);
                        let cavity = (avg_neighbors - c).max(0.0);
                        let raw_ao =
                            (1.0 - cavity * 3.5 * p.ao_intensity - (1.0 - c) * p.ao_bias * 0.45)
                                .clamp(0.12, 1.0);
                        out.ao[idx] = raw_ao.powf(ao_pow).clamp(0.05, 1.0);
                    }
                }
            }
        }
    }

    // Post-filter Normal and AO maps before roughness slope/cavity modulation & diffuse AO bake
    if mask.normal {
        apply_normal_blur_sharpen(
            &mut out.normal,
            width,
            height,
            opt.normal_blur_radius,
            opt.normal_sharpen,
            p.seamless,
        );
    }
    if mask.ao {
        apply_scalar_blur_sharpen(
            &mut out.ao,
            width,
            height,
            opt.ao_blur_radius,
            opt.ao_sharpen,
            p.seamless,
            0.05,
            1.0,
        );
    }

    // Post-Normal/AO roughness slope & cavity modulation
    if mask.roughness
        && (opt.roughness_slope_influence > 1e-6 || opt.roughness_cavity_influence > 1e-6)
    {
        for i in 0..count {
            let slope = if mask.normal {
                (1.0 - out.normal[i][2]).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let cavity = if mask.ao {
                (1.0 - out.ao[i]).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let r = out.roughness[i]
                + slope * opt.roughness_slope_influence
                + cavity * opt.roughness_cavity_influence;
            out.roughness[i] = r.clamp(opt.roughness_min, opt.roughness_max);
        }
    }

    // Per-map blur & sharpen for Roughness, Metallic, and Emission
    if mask.roughness {
        apply_scalar_blur_sharpen(
            &mut out.roughness,
            width,
            height,
            opt.roughness_blur_radius,
            opt.roughness_sharpen,
            p.seamless,
            opt.roughness_min,
            opt.roughness_max,
        );
    }
    if mask.metallic {
        apply_scalar_blur_sharpen(
            &mut out.metallic,
            width,
            height,
            opt.metallic_blur_radius,
            opt.metallic_sharpen,
            p.seamless,
            0.0,
            1.0,
        );
    }
    if mask.emission {
        let emi_max = if active_count > 0 { 10.0 } else { 4.0 };
        apply_rgb_blur_sharpen(
            &mut out.emission,
            width,
            height,
            opt.emission_blur_radius,
            opt.emission_sharpen,
            p.seamless,
            0.0,
            emi_max,
        );
    }

    // Optional diffuse AO bake
    if mask.diffuse && mask.ao && opt.diffuse_ao_bake > 1e-6 {
        for i in 0..count {
            let factor = 1.0 - opt.diffuse_ao_bake * (1.0 - out.ao[i]);
            let p4 = i * 4;
            out.diffuse[p4] = ((out.diffuse[p4] as f32 * factor).clamp(0.0, 255.0)).round() as u8;
            out.diffuse[p4 + 1] =
                ((out.diffuse[p4 + 1] as f32 * factor).clamp(0.0, 255.0)).round() as u8;
            out.diffuse[p4 + 2] =
                ((out.diffuse[p4 + 2] as f32 * factor).clamp(0.0, 255.0)).round() as u8;
        }
    }

    // Per-map blur & sharpen for Diffuse
    if mask.diffuse {
        apply_rgba_blur_sharpen(
            &mut out.diffuse,
            width,
            height,
            opt.diffuse_blur_radius,
            opt.diffuse_sharpen,
            p.seamless,
        );
    }

    // If height was only computed for Normal/AO, reset height_map to neutral 0.5
    if !mask.height && need_height {
        out.height_map.fill(0.5);
    }
}

/// Derive all PBR texture channels into a reusable `PbrMaps` buffer, respecting `ChannelMask`
/// and `PbrGeneratorOptions`.
pub fn derive_pbr_maps_into(
    diffuse_rgba: &[u8],
    width: u32,
    height: u32,
    params: &ChannelParams,
    options: &PbrGeneratorOptions,
    mask: &ChannelMask,
    out: &mut PbrMaps,
) {
    derive_pbr_maps_with_rules_into(
        diffuse_rgba,
        width,
        height,
        params,
        options,
        mask,
        &[],
        out,
    );
}

/// Derive all PBR texture channels deterministically with `ColorMaskRule` overrides.
pub fn derive_pbr_maps_with_rules(
    diffuse_rgba: &[u8],
    width: u32,
    height: u32,
    params: &ChannelParams,
    options: &PbrGeneratorOptions,
    mask: &ChannelMask,
    rules: &[ColorMaskRule],
) -> PbrMaps {
    let mut out = PbrMaps {
        width,
        height,
        diffuse: Vec::new(),
        height_map: Vec::new(),
        normal: Vec::new(),
        roughness: Vec::new(),
        metallic: Vec::new(),
        ao: Vec::new(),
        emission: Vec::new(),
    };
    derive_pbr_maps_with_rules_into(
        diffuse_rgba,
        width,
        height,
        params,
        options,
        mask,
        rules,
        &mut out,
    );
    out
}

/// Derive all PBR texture channels (Height, Normal, Roughness, Metallic, AO, Emission)
/// deterministically from an RGBA8 diffuse texture, `ChannelParams`, and `PbrGeneratorOptions`.
pub fn derive_pbr_maps_ex(
    diffuse_rgba: &[u8],
    width: u32,
    height: u32,
    params: &ChannelParams,
    options: &PbrGeneratorOptions,
) -> PbrMaps {
    let mut out = PbrMaps {
        width,
        height,
        diffuse: Vec::new(),
        height_map: Vec::new(),
        normal: Vec::new(),
        roughness: Vec::new(),
        metallic: Vec::new(),
        ao: Vec::new(),
        emission: Vec::new(),
    };
    derive_pbr_maps_into(
        diffuse_rgba,
        width,
        height,
        params,
        options,
        &ChannelMask::all(),
        &mut out,
    );
    out
}

/// Derive all PBR texture channels (Height, Normal, Roughness, Metallic, AO, Emission)
/// deterministically from an RGBA8 diffuse texture and `ChannelParams`.
pub fn derive_pbr_maps(
    diffuse_rgba: &[u8],
    width: u32,
    height: u32,
    params: &ChannelParams,
) -> PbrMaps {
    derive_pbr_maps_ex(
        diffuse_rgba,
        width,
        height,
        params,
        &PbrGeneratorOptions::default(),
    )
}

/// Deterministic procedural retro crate texture (wood planks, steel rim, corner rivets,
/// rust patches, and an emissive green status lamp).
pub fn generate_sample_crate_texture(width: u32, height: u32) -> Vec<u8> {
    let count = (width as usize).saturating_mul(height as usize);
    let mut buf = vec![0u8; count * 4];
    if width == 0 || height == 0 {
        return buf;
    }

    let w_f = width as f32;
    let h_f = height as f32;
    let rivets = [[7.0f32, 7.0], [120.0, 7.0], [7.0, 120.0], [120.0, 120.0]];

    for py in 0..height {
        for px in 0..width {
            let x = (px as f32 * 128.0) / w_f;
            let y = (py as f32 * 128.0) / h_f;
            let ix = x.floor() as i32;
            let iy = y.floor() as i32;

            let border = x < 14.0 || x >= 114.0 || y < 14.0 || y >= 114.0;
            let diag = (x - y).abs() < 8.0 && x >= 14.0 && x < 114.0;

            let h = (x * 12.9898 + y * 78.233).sin() * 43758.5453;
            let grain = h - h.floor();

            let (mut r, mut g, mut b): (f32, f32, f32);
            if border || diag {
                let sheen =
                    148.0 + if (ix + iy).rem_euclid(7) == 0 { 18.0 } else { 0.0 } + (grain - 0.5) * 26.0;
                r = sheen - 4.0;
                g = sheen;
                b = sheen + 6.0;

                if (x < 26.0 && y > 96.0) || (x > 98.0 && y < 30.0) {
                    if grain > 0.28 {
                        r = 145.0 + grain * 45.0;
                        g = 68.0 + grain * 25.0;
                        b = 34.0 + grain * 15.0;
                    }
                }
            } else {
                let plank_seam = iy.rem_euclid(20) == 0 || iy.rem_euclid(20) == 1;
                let streak = (x * 0.19 + ((iy / 20) as f32) * 2.1).sin() * 12.0;
                if plank_seam {
                    r = 58.0;
                    g = 37.0;
                    b = 22.0;
                } else {
                    r = 142.0 + streak + (grain - 0.5) * 22.0;
                    g = 90.0 + streak * 0.7 + (grain - 0.5) * 16.0;
                    b = 52.0 + streak * 0.4 + (grain - 0.5) * 12.0;
                }
            }

            // Corner rivets
            for riv in &rivets {
                let dx = x - riv[0];
                let dy = y - riv[1];
                let d2 = dx * dx + dy * dy;
                if d2 <= 9.0 {
                    r = 212.0;
                    g = 218.0;
                    b = 214.0;
                } else if d2 <= 14.0 {
                    r = 55.0;
                    g = 60.0;
                    b = 55.0;
                }
            }

            // Glowing emissive status lamp near top-right bracket
            let ldx = x - 102.0;
            let ldy = y - 24.0;
            let ld2 = ldx * ldx + ldy * ldy;
            if ld2 <= 16.0 {
                r = 110.0;
                g = 255.0;
                b = 158.0;
            } else if ld2 <= 28.0 {
                r = 45.0;
                g = 75.0;
                b = 54.0;
            }

            let idx = ((py as usize) * (width as usize) + (px as usize)) * 4;
            buf[idx] = r.clamp(0.0, 255.0).round() as u8;
            buf[idx + 1] = g.clamp(0.0, 255.0).round() as u8;
            buf[idx + 2] = b.clamp(0.0, 255.0).round() as u8;
            buf[idx + 3] = 255;
        }
    }

    buf
}

/// Convert a sub-rectangle `[x0, y0, rw, rh]` of any solo PBR channel in `PbrMaps` to RGBA8.
pub fn solo_channel_rect(maps: &PbrMaps, channel: ChannelId, rect: [u32; 4]) -> Vec<u8> {
    if maps.width == 0 || maps.height == 0 || rect[2] == 0 || rect[3] == 0 {
        return Vec::new();
    }
    let x0 = rect[0].min(maps.width - 1);
    let y0 = rect[1].min(maps.height - 1);
    let x1 = (rect[0].saturating_add(rect[2])).min(maps.width);
    let y1 = (rect[1].saturating_add(rect[3])).min(maps.height);
    if x1 <= x0 || y1 <= y0 {
        return Vec::new();
    }
    let rw = (x1 - x0) as usize;
    let rh = (y1 - y0) as usize;
    let w_u = maps.width as usize;
    let mut out = vec![0u8; rw * rh * 4];

    for ry in 0..rh {
        let sy = (y0 as usize) + ry;
        for rx in 0..rw {
            let sx = (x0 as usize) + rx;
            let i = sy * w_u + sx;
            let d = (ry * rw + rx) * 4;
            match channel {
                ChannelId::Final | ChannelId::Diffuse => {
                    let s = i * 4;
                    if s + 3 < maps.diffuse.len() {
                        out[d..d + 4].copy_from_slice(&maps.diffuse[s..s + 4]);
                    } else {
                        out[d + 3] = 255;
                    }
                }
                ChannelId::Height => {
                    let h = maps.height_map.get(i).copied().unwrap_or(0.5);
                    let v = (h.clamp(0.0, 1.0) * 255.0).round() as u8;
                    out[d..d + 4].copy_from_slice(&[v, v, v, 255]);
                }
                ChannelId::Normal => {
                    let n = maps.normal.get(i).copied().unwrap_or([0.0, 0.0, 1.0]);
                    let r = ((n[0] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
                    let g = ((n[1] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
                    let b = ((n[2] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
                    out[d..d + 4].copy_from_slice(&[r, g, b, 255]);
                }
                ChannelId::Roughness => {
                    let r = maps.roughness.get(i).copied().unwrap_or(0.5);
                    let v = (r.clamp(0.0, 1.0) * 255.0).round() as u8;
                    out[d..d + 4].copy_from_slice(&[v, v, v, 255]);
                }
                ChannelId::Metallic => {
                    let m = maps.metallic.get(i).copied().unwrap_or(0.0);
                    let v = (m.clamp(0.0, 1.0) * 255.0).round() as u8;
                    out[d..d + 4].copy_from_slice(&[v, v, v, 255]);
                }
                ChannelId::Ao => {
                    let a = maps.ao.get(i).copied().unwrap_or(1.0);
                    let v = (a.clamp(0.0, 1.0) * 255.0).round() as u8;
                    out[d..d + 4].copy_from_slice(&[v, v, v, 255]);
                }
                ChannelId::Emission => {
                    let e = maps.emission.get(i).copied().unwrap_or([0.0, 0.0, 0.0]);
                    let r = (e[0].clamp(0.0, 1.0) * 255.0).round() as u8;
                    let g = (e[1].clamp(0.0, 1.0) * 255.0).round() as u8;
                    let b = (e[2].clamp(0.0, 1.0) * 255.0).round() as u8;
                    out[d..d + 4].copy_from_slice(&[r, g, b, 255]);
                }
            }
        }
    }
    out
}

/// Convert any solo PBR channel in `PbrMaps` into an RGBA8 buffer for 2D preview or export.
pub fn solo_channel_rgba(maps: &PbrMaps, channel: ChannelId) -> Vec<u8> {
    let count = (maps.width as usize).saturating_mul(maps.height as usize);
    let mut out = vec![0u8; count * 4];
    match channel {
        ChannelId::Final | ChannelId::Diffuse => {
            let len = maps.diffuse.len().min(out.len());
            out[..len].copy_from_slice(&maps.diffuse[..len]);
            for i in (len / 4)..count {
                out[i * 4 + 3] = 255;
            }
        }
        ChannelId::Height => {
            for (i, out_px) in out.chunks_exact_mut(4).enumerate() {
                let h = maps.height_map.get(i).copied().unwrap_or(0.5);
                let v = (h.clamp(0.0, 1.0) * 255.0).round() as u8;
                out_px.copy_from_slice(&[v, v, v, 255]);
            }
        }
        ChannelId::Normal => {
            for (i, out_px) in out.chunks_exact_mut(4).enumerate() {
                let n = maps.normal.get(i).copied().unwrap_or([0.0, 0.0, 1.0]);
                let r = ((n[0] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
                let g = ((n[1] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
                let b = ((n[2] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
                out_px.copy_from_slice(&[r, g, b, 255]);
            }
        }
        ChannelId::Roughness => {
            for (i, out_px) in out.chunks_exact_mut(4).enumerate() {
                let r = maps.roughness.get(i).copied().unwrap_or(0.5);
                let v = (r.clamp(0.0, 1.0) * 255.0).round() as u8;
                out_px.copy_from_slice(&[v, v, v, 255]);
            }
        }
        ChannelId::Metallic => {
            for (i, out_px) in out.chunks_exact_mut(4).enumerate() {
                let m = maps.metallic.get(i).copied().unwrap_or(0.0);
                let v = (m.clamp(0.0, 1.0) * 255.0).round() as u8;
                out_px.copy_from_slice(&[v, v, v, 255]);
            }
        }
        ChannelId::Ao => {
            for (i, out_px) in out.chunks_exact_mut(4).enumerate() {
                let a = maps.ao.get(i).copied().unwrap_or(1.0);
                let v = (a.clamp(0.0, 1.0) * 255.0).round() as u8;
                out_px.copy_from_slice(&[v, v, v, 255]);
            }
        }
        ChannelId::Emission => {
            for (i, out_px) in out.chunks_exact_mut(4).enumerate() {
                let e = maps.emission.get(i).copied().unwrap_or([0.0, 0.0, 0.0]);
                let r = (e[0].clamp(0.0, 1.0) * 255.0).round() as u8;
                let g = (e[1].clamp(0.0, 1.0) * 255.0).round() as u8;
                let b = (e[2].clamp(0.0, 1.0) * 255.0).round() as u8;
                out_px.copy_from_slice(&[r, g, b, 255]);
            }
        }
    }
    out
}

/// Convert `PbrMaps.height_map` (`0.0..=1.0`) to 16-bit unsigned grayscale (`R16_UNORM`).
pub fn height_to_r16(maps: &PbrMaps) -> Vec<u16> {
    maps.height_map
        .iter()
        .map(|&h| (h.clamp(0.0, 1.0) * 65535.0).round() as u16)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sample_crate_is_deterministic_and_varied() {
        let a = generate_sample_crate_texture(128, 128);
        let b = generate_sample_crate_texture(128, 128);
        assert_eq!(a.len(), 128 * 128 * 4);
        assert_eq!(a, b);
        // Status lamp center at (102, 24) should be bright green
        let lamp_idx = (24 * 128 + 102) * 4;
        assert_eq!(&a[lamp_idx..lamp_idx + 4], &[110, 255, 158, 255]);
    }

    #[test]
    fn derive_pbr_maps_respects_params() {
        let tex = generate_sample_crate_texture(64, 64);
        let base_params = ChannelParams::default();
        let m1 = derive_pbr_maps(&tex, 64, 64, &base_params);
        assert_eq!(m1.height_map.len(), 64 * 64);
        assert_eq!(m1.normal.len(), 64 * 64);

        // Height invert flips height
        let mut inv_params = base_params.clone();
        inv_params.height_invert = true;
        let m_inv = derive_pbr_maps(&tex, 64, 64, &inv_params);
        for (h1, h2) in m1.height_map.iter().zip(m_inv.height_map.iter()) {
            assert!((h1 + h2 - 1.0).abs() < 1e-4);
        }

        // Flip Y negates normal.y
        let mut flip_params = base_params.clone();
        flip_params.normal_flip_y = true;
        let m_flip = derive_pbr_maps(&tex, 64, 64, &flip_params);
        for (n1, n2) in m1.normal.iter().zip(m_flip.normal.iter()) {
            assert!((n1[0] - n2[0]).abs() < 1e-5);
            assert!((n1[1] + n2[1]).abs() < 1e-5);
            assert!((n1[2] - n2[2]).abs() < 1e-5);
        }

        // Sobel vs Scharr differs on gradient pixels
        let mut sobel_params = base_params.clone();
        sobel_params.normal_kernel = NormalKernel::Sobel;
        let m_sobel = derive_pbr_maps(&tex, 64, 64, &sobel_params);
        assert_ne!(m1.normal, m_sobel.normal);

        // Normals remain unit length
        for n in &m1.normal {
            let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            assert!((len - 1.0).abs() < 1e-4);
        }

        // Lamp produces nonzero emission, wood produces zero emission
        let has_emission = m1.emission.iter().any(|e| e[1] > 0.1);
        assert!(has_emission);
    }

    #[test]
    fn solo_channel_and_r16_have_expected_lengths() {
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
            assert_eq!(solo_channel_rgba(&maps, ch).len(), 32 * 32 * 4);
        }
        let r16 = height_to_r16(&maps);
        assert_eq!(r16.len(), 32 * 32);
        assert!(r16.iter().any(|&v| v > 255));
    }

    #[test]
    fn blur_and_sharpen_affect_all_channels_and_preserve_invariants() {
        let mut tex = generate_sample_crate_texture(32, 32);
        for (i, px) in tex.chunks_exact_mut(4).enumerate() {
            px[3] = if i % 5 == 0 { 200 } else { 255 };
        }
        let params = ChannelParams::default();
        let base_opt = PbrGeneratorOptions::default();
        let base = derive_pbr_maps_ex(&tex, 32, 32, &params, &base_opt);

        // 1. Diffuse blur & sharpen alter RGB while preserving exact alpha
        let mut diff_blur_opt = base_opt.clone();
        diff_blur_opt.diffuse_blur_radius = 2;
        let diff_blur = derive_pbr_maps_ex(&tex, 32, 32, &params, &diff_blur_opt);
        assert_ne!(diff_blur.diffuse, base.diffuse);
        for i in 0..(32 * 32) {
            assert_eq!(diff_blur.diffuse[i * 4 + 3], tex[i * 4 + 3]);
        }

        let mut diff_sharp_opt = base_opt.clone();
        diff_sharp_opt.diffuse_sharpen = 1.5;
        let diff_sharp = derive_pbr_maps_ex(&tex, 32, 32, &params, &diff_sharp_opt);
        assert_ne!(diff_sharp.diffuse, base.diffuse);
        for i in 0..(32 * 32) {
            assert_eq!(diff_sharp.diffuse[i * 4 + 3], tex[i * 4 + 3]);
        }

        // 2. Height blur reduces local gradient energy & sharpen increases edge contrast
        let mut h_blur_opt = base_opt.clone();
        h_blur_opt.height_blur_radius = 3;
        let h_blur = derive_pbr_maps_ex(&tex, 32, 32, &params, &h_blur_opt);
        let grad_energy = |m: &[f32]| -> f32 {
            let mut e = 0.0f32;
            for y in 0..32usize {
                for x in 0..31usize {
                    e += (m[y * 32 + x + 1] - m[y * 32 + x]).abs();
                }
            }
            e
        };
        assert!(grad_energy(&h_blur.height_map) < grad_energy(&base.height_map));
        assert!(h_blur
            .height_map
            .iter()
            .all(|v| v.is_finite() && (0.0..=1.0).contains(v)));

        let mut h_sharp_opt = base_opt.clone();
        h_sharp_opt.height_sharpen = 1.5;
        let h_sharp = derive_pbr_maps_ex(&tex, 32, 32, &params, &h_sharp_opt);
        assert!(grad_energy(&h_sharp.height_map) > grad_energy(&base.height_map));
        assert!(h_sharp
            .height_map
            .iter()
            .all(|v| v.is_finite() && (0.0..=1.0).contains(v)));

        // 3. Normal blur & sharpen keep all normals unit-length with nz > 0, and flat stays flat
        let mut flat_normals = vec![[0.0, 0.0, 1.0]; 16 * 16];
        apply_normal_blur_sharpen(&mut flat_normals, 16, 16, 3, 2.0, false);
        assert!(flat_normals
            .iter()
            .all(|n| (n[0]).abs() < 1e-6 && (n[1]).abs() < 1e-6 && (n[2] - 1.0).abs() < 1e-6));

        for (blur_r, sharp_a) in [(2, 0.0), (0, 1.5), (2, 1.0)] {
            let mut n_opt = base_opt.clone();
            n_opt.normal_blur_radius = blur_r;
            n_opt.normal_sharpen = sharp_a;
            let n_maps = derive_pbr_maps_ex(&tex, 32, 32, &params, &n_opt);
            assert_ne!(n_maps.normal, base.normal);
            for n in &n_maps.normal {
                let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
                assert!((len - 1.0).abs() < 1e-4);
                assert!(n[2] > 0.0);
            }
        }

        // 4. Roughness, Metallic, AO, Emission blur & sharpen
        let mut r_opt = base_opt.clone();
        r_opt.roughness_blur_radius = 2;
        r_opt.roughness_sharpen = 0.8;
        let r_maps = derive_pbr_maps_ex(&tex, 32, 32, &params, &r_opt);
        assert_ne!(r_maps.roughness, base.roughness);
        assert!(r_maps
            .roughness
            .iter()
            .all(|v| (r_opt.roughness_min..=r_opt.roughness_max).contains(v)));

        let mut m_opt = base_opt.clone();
        m_opt.metallic_blur_radius = 2;
        m_opt.metallic_sharpen = 1.0;
        let m_maps = derive_pbr_maps_ex(&tex, 32, 32, &params, &m_opt);
        assert_ne!(m_maps.metallic, base.metallic);
        assert!(m_maps.metallic.iter().all(|v| (0.0..=1.0).contains(v)));

        let mut a_opt = base_opt.clone();
        a_opt.ao_blur_radius = 2;
        a_opt.ao_sharpen = 1.0;
        let a_maps = derive_pbr_maps_ex(&tex, 32, 32, &params, &a_opt);
        assert_ne!(a_maps.ao, base.ao);
        assert!(a_maps.ao.iter().all(|v| (0.05..=1.0).contains(v)));

        let mut e_opt = base_opt.clone();
        e_opt.emission_blur_radius = 2;
        e_opt.emission_sharpen = 0.5;
        let e_maps = derive_pbr_maps_ex(&tex, 32, 32, &params, &e_opt);
        assert_ne!(e_maps.emission, base.emission);
        assert!(e_maps
            .emission
            .iter()
            .all(|e| e.iter().all(|c| c.is_finite() && (0.0..=4.0).contains(c))));

        // 5. Sanitization & legacy JSON compatibility
        let mut legacy: PbrGeneratorOptions = serde_json::from_str("{}").unwrap();
        assert_eq!(legacy.normal_blur_radius, 0);
        assert_eq!(legacy.normal_sharpen, 0.0);
        assert_eq!(legacy.height_sharpen, 0.0);
        legacy.diffuse_blur_radius = 99;
        legacy.normal_blur_radius = 99;
        legacy.height_blur_radius = 99;
        legacy.normal_sharpen = f32::NAN;
        legacy.height_sharpen = 20.0;
        legacy.emission_sharpen = -3.0;
        legacy.sanitize_finite();
        assert_eq!(legacy.diffuse_blur_radius, 16);
        assert_eq!(legacy.normal_blur_radius, 16);
        assert_eq!(legacy.height_blur_radius, 16);
        assert_eq!(legacy.normal_sharpen, 0.0);
        assert_eq!(legacy.height_sharpen, 3.0);
        assert_eq!(legacy.emission_sharpen, 0.0);
    }
}
