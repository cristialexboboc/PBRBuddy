use std::f64::consts::TAU;

use crate::math::{lerp, sanitize_f32};
use crate::types::{
    ChannelId, ChannelMask, ChannelParams, ColorMaskRule, ColorMatchSpace, HeightAlgorithm,
    NormalAlgorithm, NormalFilterKernel, NormalKernel, PbrGeneratorOptions, PbrMaps,
    MAX_COLOR_MASK_RULES,
};

const PBR_PARALLEL_MIN_PIXELS: usize = 65_536;

#[inline]
fn pbr_thread_count(count: usize, rows: usize) -> usize {
    if count < PBR_PARALLEL_MIN_PIXELS || rows < 2 {
        1
    } else {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .clamp(1, 16)
            .min(rows)
    }
}

#[inline]
fn ensure_len_zeroed<T: Clone>(buf: &mut Vec<T>, count: usize, zero: T) {
    if buf.capacity() < count {
        *buf = vec![zero; count];
    } else {
        buf.resize(count, zero);
    }
}

#[inline]
fn wrap_axis(idx: isize, len: usize, seamless: bool) -> usize {
    if seamless {
        if idx >= 0 && (idx as usize) < len {
            idx as usize
        } else if idx < 0 && (-idx as usize) <= len {
            (len as isize + idx) as usize
        } else if idx >= len as isize && (idx as usize) < len * 2 {
            idx as usize - len
        } else {
            idx.rem_euclid(len as isize) as usize
        }
    } else if idx <= 0 {
        0
    } else if (idx as usize) >= len {
        len - 1
    } else {
        idx as usize
    }
}

#[inline]
fn take_opt_slice<'a, T>(opt: &mut Option<&'a mut [T]>, n: usize) -> Option<&'a mut [T]> {
    let slice = opt.take()?;
    let (head, tail) = slice.split_at_mut(n);
    *opt = Some(tail);
    Some(head)
}

fn box_blur_horiz_strip(
    src_strip: &[f32],
    dst_strip: &mut [f32],
    w: usize,
    rows: usize,
    r: isize,
    win: f64,
    seamless: bool,
) {
    let r_u = r as usize;
    let fast_interior = w > 2 * r_u + 1;
    for y in 0..rows {
        let row = &src_strip[y * w..(y + 1) * w];
        let out_row = &mut dst_strip[y * w..(y + 1) * w];
        let mut sum = 0.0f64;
        for dx in -r..=r {
            let sx = wrap_axis(dx, w, seamless);
            sum += row[sx] as f64;
        }
        out_row[0] = (sum / win) as f32;
        if fast_interior {
            let left_end = (r_u + 1).min(w);
            for x in 1..left_end {
                let ax = wrap_axis(x as isize + r, w, seamless);
                let sx = wrap_axis(x as isize - r - 1, w, seamless);
                sum += row[ax] as f64 - row[sx] as f64;
                out_row[x] = (sum / win) as f32;
            }
            let right_start = w - r_u;
            for x in left_end..right_start {
                sum += row[x + r_u] as f64 - row[x - r_u - 1] as f64;
                out_row[x] = (sum / win) as f32;
            }
            for x in right_start..w {
                let ax = wrap_axis(x as isize + r, w, seamless);
                let sx = wrap_axis(x as isize - r - 1, w, seamless);
                sum += row[ax] as f64 - row[sx] as f64;
                out_row[x] = (sum / win) as f32;
            }
        } else {
            for x in 1..w {
                let ax = wrap_axis(x as isize + r, w, seamless);
                let sx = wrap_axis(x as isize - r - 1, w, seamless);
                sum += row[ax] as f64 - row[sx] as f64;
                out_row[x] = (sum / win) as f32;
            }
        }
    }
}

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
    let count = w * h;
    let r = radius as isize;
    let win = (2 * r + 1) as f64;

    let mut horiz = vec![0.0f32; count];
    let threads = pbr_thread_count(count, h);
    if threads <= 1 {
        box_blur_horiz_strip(&src[..count], &mut horiz, w, h, r, win, seamless);
    } else {
        let rows_per_thread = h.div_ceil(threads);
        std::thread::scope(|scope| {
            let mut src_rem = &src[..count];
            let mut dst_rem = horiz.as_mut_slice();
            let mut y_rem = h;
            while y_rem > 0 {
                let chunk_rows = rows_per_thread.min(y_rem);
                let chunk_px = chunk_rows * w;
                let (s_head, s_tail) = src_rem.split_at(chunk_px);
                let (d_head, d_tail) = dst_rem.split_at_mut(chunk_px);
                src_rem = s_tail;
                dst_rem = d_tail;
                y_rem -= chunk_rows;
                scope.spawn(move || {
                    box_blur_horiz_strip(s_head, d_head, w, chunk_rows, r, win, seamless);
                });
            }
        });
    }

    // Row-major vertical pass preserves exact per-column f64 accumulation order while staying cache-friendly.
    let mut out = vec![0.0f32; count];
    let mut col_sum = vec![0.0f64; w];
    for dy in -r..=r {
        let sy = wrap_axis(dy, h, seamless);
        let row = &horiz[sy * w..(sy + 1) * w];
        for x in 0..w {
            col_sum[x] += row[x] as f64;
        }
    }
    for x in 0..w {
        out[x] = (col_sum[x] / win) as f32;
    }
    for y in 1..h {
        let ay = wrap_axis(y as isize + r, h, seamless);
        let sy = wrap_axis(y as isize - r - 1, h, seamless);
        let row_a = &horiz[ay * w..(ay + 1) * w];
        let row_s = &horiz[sy * w..(sy + 1) * w];
        let row_out = &mut out[y * w..(y + 1) * w];
        for x in 0..w {
            col_sum[x] += row_a[x] as f64 - row_s[x] as f64;
            row_out[x] = (col_sum[x] / win) as f32;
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

fn sharpen_f32_rows(
    src: &[f32],
    w: usize,
    h: usize,
    y_start: usize,
    y_end: usize,
    out_strip: &mut [f32],
    amt: f32,
    seamless: bool,
    min_val: f32,
    max_val: f32,
) {
    let x_prev_0 = if w == 1 { 0 } else if seamless { w - 1 } else { 0 };
    let x_next_0 = if w == 1 { 0 } else { 1 };
    let x_next_last = if seamless { 0 } else { w - 1 };

    for (local_y, y) in (y_start..y_end).enumerate() {
        let y_prev = if y == 0 { if seamless { h - 1 } else { 0 } } else { y - 1 };
        let y_next = if y + 1 == h { if seamless { 0 } else { h - 1 } } else { y + 1 };
        let row_p = &src[y_prev * w..(y_prev + 1) * w];
        let row_c = &src[y * w..(y + 1) * w];
        let row_n = &src[y_next * w..(y_next + 1) * w];
        let out_row = &mut out_strip[local_y * w..(local_y + 1) * w];

        {
            let c = row_c[0];
            let n = row_p[0];
            let s = row_n[0];
            let l = row_c[x_prev_0];
            let r = row_c[x_next_0];
            let lap = c * 4.0 - (n + s + l + r);
            out_row[0] = (c + lap * amt * 0.25).clamp(min_val, max_val);
        }

        if w >= 3 {
            for (dx, win_c) in row_c.windows(3).enumerate() {
                let x = dx + 1;
                let c = win_c[1];
                let n = row_p[x];
                let s = row_n[x];
                let l = win_c[0];
                let r = win_c[2];
                let lap = c * 4.0 - (n + s + l + r);
                out_row[x] = (c + lap * amt * 0.25).clamp(min_val, max_val);
            }
        }

        if w >= 2 {
            let x = w - 1;
            let c = row_c[x];
            let n = row_p[x];
            let s = row_n[x];
            let l = row_c[x - 1];
            let r = row_c[x_next_last];
            let lap = c * 4.0 - (n + s + l + r);
            out_row[x] = (c + lap * amt * 0.25).clamp(min_val, max_val);
        }
    }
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
    let w_u = width as usize;
    let h_u = height as usize;
    let count = w_u.saturating_mul(h_u);
    if !amount.is_finite() || amount <= 1e-6 || width == 0 || height == 0 || src.len() < count {
        return src.to_vec();
    }
    let amt = amount.clamp(0.0, 4.0);
    let mut out = vec![0.0f32; count];
    let threads = pbr_thread_count(count, h_u);
    if threads <= 1 {
        sharpen_f32_rows(&src[..count], w_u, h_u, 0, h_u, &mut out, amt, seamless, min_val, max_val);
    } else {
        let rows_per_thread = h_u.div_ceil(threads);
        std::thread::scope(|scope| {
            let src_ref = &src[..count];
            let mut out_rem = out.as_mut_slice();
            let mut y = 0usize;
            while y < h_u {
                let y_end = (y + rows_per_thread).min(h_u);
                let chunk_px = (y_end - y) * w_u;
                let (o_head, o_tail) = out_rem.split_at_mut(chunk_px);
                out_rem = o_tail;
                let ys = y;
                y = y_end;
                scope.spawn(move || {
                    sharpen_f32_rows(src_ref, w_u, h_u, ys, y_end, o_head, amt, seamless, min_val, max_val);
                });
            }
        });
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

fn sharpen_normal_rows(
    src: &[[f32; 3]],
    w: usize,
    h: usize,
    y_start: usize,
    y_end: usize,
    out_strip: &mut [[f32; 3]],
    amt: f32,
    seamless: bool,
) {
    let x_prev_0 = if w == 1 { 0 } else if seamless { w - 1 } else { 0 };
    let x_next_0 = if w == 1 { 0 } else { 1 };
    let x_next_last = if seamless { 0 } else { w - 1 };

    let calc = |c: [f32; 3], n: [f32; 3], s: [f32; 3], l: [f32; 3], r: [f32; 3]| -> [f32; 3] {
        let lap_x = c[0] * 4.0 - (n[0] + s[0] + l[0] + r[0]);
        let lap_y = c[1] * 4.0 - (n[1] + s[1] + l[1] + r[1]);
        let nx = (c[0] + lap_x * amt * 0.25).clamp(-4.0, 4.0);
        let ny = (c[1] + lap_y * amt * 0.25).clamp(-4.0, 4.0);
        let nz = c[2].max(0.05);
        let len = (nx * nx + ny * ny + nz * nz).sqrt();
        if len > 1e-8 && len.is_finite() {
            [nx / len, ny / len, nz / len]
        } else {
            [0.0, 0.0, 1.0]
        }
    };

    for (local_y, y) in (y_start..y_end).enumerate() {
        let y_prev = if y == 0 { if seamless { h - 1 } else { 0 } } else { y - 1 };
        let y_next = if y + 1 == h { if seamless { 0 } else { h - 1 } } else { y + 1 };
        let row_p = &src[y_prev * w..(y_prev + 1) * w];
        let row_c = &src[y * w..(y + 1) * w];
        let row_n = &src[y_next * w..(y_next + 1) * w];
        let out_row = &mut out_strip[local_y * w..(local_y + 1) * w];

        out_row[0] = calc(row_c[0], row_p[0], row_n[0], row_c[x_prev_0], row_c[x_next_0]);
        if w >= 3 {
            for (dx, win_c) in row_c.windows(3).enumerate() {
                let x = dx + 1;
                out_row[x] = calc(win_c[1], row_p[x], row_n[x], win_c[0], win_c[2]);
            }
        }
        if w >= 2 {
            let x = w - 1;
            out_row[x] = calc(row_c[x], row_p[x], row_n[x], row_c[x - 1], row_c[x_next_last]);
        }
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
    let w_u = width as usize;
    let h_u = height as usize;
    let count = w_u.saturating_mul(h_u);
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
        let (bx, by, bz) = if count >= PBR_PARALLEL_MIN_PIXELS {
            std::thread::scope(|scope| {
                let hx = scope.spawn(|| smooth_blur_f32(&nx, width, height, blur_radius, seamless));
                let hy = scope.spawn(|| smooth_blur_f32(&ny, width, height, blur_radius, seamless));
                let hz = scope.spawn(|| smooth_blur_f32(&nz, width, height, blur_radius, seamless));
                (hx.join().unwrap(), hy.join().unwrap(), hz.join().unwrap())
            })
        } else {
            (
                smooth_blur_f32(&nx, width, height, blur_radius, seamless),
                smooth_blur_f32(&ny, width, height, blur_radius, seamless),
                smooth_blur_f32(&nz, width, height, blur_radius, seamless),
            )
        };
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
        let threads = pbr_thread_count(count, h_u);
        if threads <= 1 {
            sharpen_normal_rows(&src[..count], w_u, h_u, 0, h_u, &mut buf[..count], amt, seamless);
        } else {
            let rows_per_thread = h_u.div_ceil(threads);
            std::thread::scope(|scope| {
                let src_ref = &src[..count];
                let mut out_rem = &mut buf[..count];
                let mut y = 0usize;
                while y < h_u {
                    let y_end = (y + rows_per_thread).min(h_u);
                    let chunk_px = (y_end - y) * w_u;
                    let (o_head, o_tail) = out_rem.split_at_mut(chunk_px);
                    out_rem = o_tail;
                    let ys = y;
                    y = y_end;
                    scope.spawn(move || {
                        sharpen_normal_rows(src_ref, w_u, h_u, ys, y_end, o_head, amt, seamless);
                    });
                }
            });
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
    if count >= PBR_PARALLEL_MIN_PIXELS {
        std::thread::scope(|scope| {
            scope.spawn(|| {
                apply_scalar_blur_sharpen(&mut ch_r, width, height, blur_radius, sharpen, seamless, min_val, max_val);
            });
            scope.spawn(|| {
                apply_scalar_blur_sharpen(&mut ch_g, width, height, blur_radius, sharpen, seamless, min_val, max_val);
            });
            scope.spawn(|| {
                apply_scalar_blur_sharpen(&mut ch_b, width, height, blur_radius, sharpen, seamless, min_val, max_val);
            });
        });
    } else {
        apply_scalar_blur_sharpen(&mut ch_r, width, height, blur_radius, sharpen, seamless, min_val, max_val);
        apply_scalar_blur_sharpen(&mut ch_g, width, height, blur_radius, sharpen, seamless, min_val, max_val);
        apply_scalar_blur_sharpen(&mut ch_b, width, height, blur_radius, sharpen, seamless, min_val, max_val);
    }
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
        for px in buf[..count * 4].chunks_exact(4) {
            ch_r.push(px[0] as f32);
            ch_g.push(px[1] as f32);
            ch_b.push(px[2] as f32);
        }
        let (br, bg, bb) = if count >= PBR_PARALLEL_MIN_PIXELS {
            std::thread::scope(|scope| {
                let hr = scope.spawn(|| smooth_blur_f32(&ch_r, width, height, blur_radius, seamless));
                let hg = scope.spawn(|| smooth_blur_f32(&ch_g, width, height, blur_radius, seamless));
                let hb = scope.spawn(|| smooth_blur_f32(&ch_b, width, height, blur_radius, seamless));
                (hr.join().unwrap(), hg.join().unwrap(), hb.join().unwrap())
            })
        } else {
            (
                smooth_blur_f32(&ch_r, width, height, blur_radius, seamless),
                smooth_blur_f32(&ch_g, width, height, blur_radius, seamless),
                smooth_blur_f32(&ch_b, width, height, blur_radius, seamless),
            )
        };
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

    let downsample_rows = |y_start: usize, y_end: usize, out_strip: &mut [u8]| {
        if sw == dw * 4 && sh == dh * 4 && rgba.len() >= sw * sh * 4 {
            let row_stride = sw * 4;
            for (local_y, dy) in (y_start..y_end).enumerate() {
                let sy0 = dy * 4;
                let r0 = &rgba[sy0 * row_stride..(sy0 + 1) * row_stride];
                let r1 = &rgba[(sy0 + 1) * row_stride..(sy0 + 2) * row_stride];
                let r2 = &rgba[(sy0 + 2) * row_stride..(sy0 + 3) * row_stride];
                let r3 = &rgba[(sy0 + 3) * row_stride..(sy0 + 4) * row_stride];
                let dst_row = &mut out_strip[local_y * dw * 4..(local_y + 1) * dw * 4];
                for dx in 0..dw {
                    let sx = dx * 16;
                    let mut sr = 0u32;
                    let mut sg = 0u32;
                    let mut sb = 0u32;
                    let mut sa = 0u32;
                    for row in [r0, r1, r2, r3] {
                        for k in 0..4 {
                            let p = sx + k * 4;
                            sr += row[p] as u32;
                            sg += row[p + 1] as u32;
                            sb += row[p + 2] as u32;
                            sa += row[p + 3] as u32;
                        }
                    }
                    let d = dx * 4;
                    dst_row[d] = (sr >> 4) as u8;
                    dst_row[d + 1] = (sg >> 4) as u8;
                    dst_row[d + 2] = (sb >> 4) as u8;
                    dst_row[d + 3] = (sa >> 4) as u8;
                }
            }
            return;
        }

        for (local_y, dy) in (y_start..y_end).enumerate() {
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
                let d = (local_y * dw + dx) * 4;
                let c = cnt.max(1);
                out_strip[d] = (sr / c) as u8;
                out_strip[d + 1] = (sg / c) as u8;
                out_strip[d + 2] = (sb / c) as u8;
                out_strip[d + 3] = (sa / c) as u8;
            }
        }
    };

    let threads = pbr_thread_count(sw.saturating_mul(sh), dh);
    if threads <= 1 {
        downsample_rows(0, dh, &mut out);
    } else {
        let rows_per_thread = dh.div_ceil(threads);
        std::thread::scope(|scope| {
            let mut out_rem = out.as_mut_slice();
            let mut dy = 0usize;
            while dy < dh {
                let y_end = (dy + rows_per_thread).min(dh);
                let chunk_bytes = (y_end - dy) * dw * 4;
                let (o_head, o_tail) = out_rem.split_at_mut(chunk_bytes);
                out_rem = o_tail;
                let ys = dy;
                dy = y_end;
                scope.spawn(move || {
                    downsample_rows(ys, y_end, o_head);
                });
            }
        });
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

#[derive(Clone, Copy)]
struct PreparedColorRule {
    match_space: ColorMatchSpace,
    target_rgb_f: [f32; 3],
    target_hue: f32,
    feather: f32,
    tol: f32,
    min_sat: f32,
    min_val: f32,
    sat_low: f32,
    val_low: f32,
    band_hsv: f32,
    band_rgb: f32,
    max_dist: f32,
    strength: f32,
    height_override: Option<f32>,
    roughness_override: Option<f32>,
    metallic_override: Option<f32>,
    emission_override: Option<[f32; 3]>,
}

impl PreparedColorRule {
    fn from_rule(rule: &ColorMaskRule) -> Self {
        let feather = sanitize_f32(rule.feather, 0.25, 0.0, 1.0);
        let [target_hue, _, _] = rgb_to_hsv(rule.target_rgb);
        let tol = match rule.match_space {
            ColorMatchSpace::HsvRange => sanitize_f32(rule.tolerance, 24.0, 0.0, 180.0),
            ColorMatchSpace::RgbDistance => sanitize_f32(rule.tolerance, 0.2, 0.0, 1.0),
        };
        let min_sat = sanitize_f32(rule.min_saturation, 0.15, 0.0, 1.0);
        let min_val = sanitize_f32(rule.min_value, 0.10, 0.0, 1.0);
        Self {
            match_space: rule.match_space,
            target_rgb_f: [
                rule.target_rgb[0] as f32,
                rule.target_rgb[1] as f32,
                rule.target_rgb[2] as f32,
            ],
            target_hue,
            feather,
            tol,
            min_sat,
            min_val,
            sat_low: (min_sat * 0.5).max(min_sat - 0.1).max(0.0),
            val_low: (min_val * 0.5).max(min_val - 0.1).max(0.0),
            band_hsv: feather * 90.0,
            band_rgb: feather * 0.5,
            max_dist: (3.0f32 * 255.0 * 255.0).sqrt(),
            strength: rule.strength,
            height_override: rule.height_override,
            roughness_override: rule.roughness_override,
            metallic_override: rule.metallic_override,
            emission_override: rule.emission_override,
        }
    }

    #[inline]
    fn evaluate_weight(&self, rgb: [u8; 3]) -> f32 {
        match self.match_space {
            ColorMatchSpace::HsvRange => {
                let [px_hue, px_sat, px_val] = rgb_to_hsv(rgb);
                let raw_dh = (px_hue - self.target_hue).abs().rem_euclid(360.0);
                let dh = raw_dh.min(360.0 - raw_dh);
                let hue_w = if dh <= self.tol {
                    1.0
                } else if self.feather > 1e-6 {
                    if dh >= self.tol + self.band_hsv {
                        0.0
                    } else {
                        1.0 - smoothstep_unit(self.tol, self.tol + self.band_hsv, dh)
                    }
                } else {
                    0.0
                };
                if hue_w <= 0.0 {
                    return 0.0;
                }
                let sat_w = if self.min_sat <= 0.0 || px_sat >= self.min_sat {
                    1.0
                } else {
                    smoothstep_unit(self.sat_low, self.min_sat, px_sat)
                };
                if sat_w <= 0.0 {
                    return 0.0;
                }
                let val_w = if self.min_val <= 0.0 || px_val >= self.min_val {
                    1.0
                } else {
                    smoothstep_unit(self.val_low, self.min_val, px_val)
                };
                (hue_w * sat_w * val_w).clamp(0.0, 1.0)
            }
            ColorMatchSpace::RgbDistance => {
                let dr = rgb[0] as f32 - self.target_rgb_f[0];
                let dg = rgb[1] as f32 - self.target_rgb_f[1];
                let db = rgb[2] as f32 - self.target_rgb_f[2];
                let d = ((dr * dr + dg * dg + db * db).sqrt() / self.max_dist).clamp(0.0, 1.0);
                if d <= self.tol {
                    1.0
                } else if self.feather > 1e-6 {
                    if d >= self.tol + self.band_rgb {
                        0.0
                    } else {
                        (1.0 - smoothstep_unit(self.tol, self.tol + self.band_rgb, d)).clamp(0.0, 1.0)
                    }
                } else {
                    0.0
                }
            }
        }
    }
}

fn radix2_fft(buf: &mut [(f32, f32)], inverse: bool) {
    let n = buf.len();
    if n <= 1 {
        return;
    }
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(i, j);
        }
    }

    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let angle = (if inverse { TAU } else { -TAU }) / (len as f64);
        let wlen_re = angle.cos();
        let wlen_im = angle.sin();
        let mut i = 0usize;
        while i < n {
            let mut w_re = 1.0f64;
            let mut w_im = 0.0f64;
            for k in 0..half {
                let u = buf[i + k];
                let v = buf[i + k + half];
                let vr = (v.0 as f64 * w_re - v.1 as f64 * w_im) as f32;
                let vi = (v.0 as f64 * w_im + v.1 as f64 * w_re) as f32;
                buf[i + k] = (u.0 + vr, u.1 + vi);
                buf[i + k + half] = (u.0 - vr, u.1 - vi);
                let next_re = w_re * wlen_re - w_im * wlen_im;
                w_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_re;
            }
            i += len;
        }
        len <<= 1;
    }

    if inverse {
        let inv_n = 1.0 / (n as f32);
        for v in buf.iter_mut() {
            v.0 *= inv_n;
            v.1 *= inv_n;
        }
    }
}

struct FftPlan1D {
    n: usize,
    is_pow2: bool,
    m: usize,
    chirp: Vec<(f32, f32)>,
    fft_b: Vec<(f32, f32)>,
}

impl FftPlan1D {
    fn new(n: usize) -> Self {
        if n <= 1 || n.is_power_of_two() {
            return Self {
                n,
                is_pow2: true,
                m: n,
                chirp: Vec::new(),
                fft_b: Vec::new(),
            };
        }
        let m = (2 * n - 1).next_power_of_two();
        let two_n = (2 * n) as u64;
        let mut chirp = Vec::with_capacity(n);
        let mut b = vec![(0.0f32, 0.0f32); m];
        for k in 0..n {
            let k2 = ((k as u64) * (k as u64)) % two_n;
            let angle = -std::f64::consts::PI * (k2 as f64) / (n as f64);
            let c = angle.cos() as f32;
            let s = angle.sin() as f32;
            chirp.push((c, s));
            if k == 0 {
                b[0] = (1.0, 0.0);
            } else {
                b[k] = (c, -s);
                b[m - k] = (c, -s);
            }
        }
        radix2_fft(&mut b, false);
        Self {
            n,
            is_pow2: false,
            m,
            chirp,
            fft_b: b,
        }
    }

    fn transform(&self, buf: &mut [(f32, f32)], inverse: bool, scratch_a: &mut Vec<(f32, f32)>) {
        if self.n <= 1 || buf.len() < self.n {
            return;
        }
        if self.is_pow2 {
            radix2_fft(&mut buf[..self.n], inverse);
            return;
        }
        if inverse {
            for z in &mut buf[..self.n] {
                z.1 = -z.1;
            }
        }
        scratch_a.clear();
        scratch_a.resize(self.m, (0.0, 0.0));
        for k in 0..self.n {
            let x = buf[k];
            let w = self.chirp[k];
            scratch_a[k] = (x.0 * w.0 - x.1 * w.1, x.0 * w.1 + x.1 * w.0);
        }
        radix2_fft(scratch_a, false);
        for k in 0..self.m {
            let a = scratch_a[k];
            let b = self.fft_b[k];
            scratch_a[k] = (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0);
        }
        radix2_fft(scratch_a, true);
        if inverse {
            let inv_n = 1.0 / (self.n as f32);
            for k in 0..self.n {
                let c = scratch_a[k];
                let w = self.chirp[k];
                let xr = c.0 * w.0 - c.1 * w.1;
                let xi = c.0 * w.1 + c.1 * w.0;
                buf[k] = (xr * inv_n, -xi * inv_n);
            }
        } else {
            for k in 0..self.n {
                let c = scratch_a[k];
                let w = self.chirp[k];
                buf[k] = (c.0 * w.0 - c.1 * w.1, c.0 * w.1 + c.1 * w.0);
            }
        }
    }
}

fn fft2d(
    buf: &mut [(f32, f32)],
    fw: usize,
    fh: usize,
    inverse: bool,
    plan_x: &FftPlan1D,
    plan_y: &FftPlan1D,
) {
    let mut scratch = Vec::new();
    for y in 0..fh {
        plan_x.transform(&mut buf[y * fw..(y + 1) * fw], inverse, &mut scratch);
    }
    let mut col = vec![(0.0f32, 0.0f32); fh];
    for x in 0..fw {
        for y in 0..fh {
            col[y] = buf[y * fw + x];
        }
        plan_y.transform(&mut col, inverse, &mut scratch);
        for y in 0..fh {
            buf[y * fw + x] = col[y];
        }
    }
}

/// Integrate tangent-space normals into a `[0.0, 1.0]` height map using Frankot-Chellappa 2D FFT.
///
/// Supports arbitrary (including non-power-of-two) dimensions via Bluestein's FFT, seamless periodic
/// boundary conditions, and Neumann mirror extension for non-seamless inputs.
pub fn frankot_chellappa_normal_to_height(
    normals: &[[f32; 3]],
    width: u32,
    height: u32,
    seamless: bool,
    flip_y: bool,
) -> Vec<f32> {
    let w = width as usize;
    let h = height as usize;
    let count = w.saturating_mul(h);
    if w == 0 || h == 0 || count == 0 {
        return Vec::new();
    }
    if normals.len() < count {
        return vec![0.5; count];
    }

    let fy = if flip_y { -1.0f32 } else { 1.0f32 };
    let (fw, fh) = if seamless { (w, h) } else { (w * 2, h * 2) };
    let mut p_freq = vec![(0.0f32, 0.0f32); fw * fh];
    let mut q_freq = vec![(0.0f32, 0.0f32); fw * fh];

    for y in 0..h {
        for x in 0..w {
            let n = normals[y * w + x];
            let (p, q) = if n[0].is_finite() && n[1].is_finite() && n[2].is_finite() {
                let nz = n[2].max(0.05);
                (-n[0] / nz, -(n[1] * fy) / nz)
            } else {
                (0.0, 0.0)
            };
            p_freq[y * fw + x] = (p, 0.0);
            q_freq[y * fw + x] = (q, 0.0);
            if !seamless {
                let rx = fw - 1 - x;
                let ry = fh - 1 - y;
                p_freq[y * fw + rx] = (-p, 0.0);
                q_freq[y * fw + rx] = (q, 0.0);
                p_freq[ry * fw + x] = (p, 0.0);
                q_freq[ry * fw + x] = (-q, 0.0);
                p_freq[ry * fw + rx] = (-p, 0.0);
                q_freq[ry * fw + rx] = (-q, 0.0);
            }
        }
    }

    let plan_x = FftPlan1D::new(fw);
    let plan_y = if fh == fw {
        None
    } else {
        Some(FftPlan1D::new(fh))
    };
    let py = plan_y.as_ref().unwrap_or(&plan_x);

    fft2d(&mut p_freq, fw, fh, false, &plan_x, py);
    fft2d(&mut q_freq, fw, fh, false, &plan_x, py);

    let mut h_freq = vec![(0.0f32, 0.0f32); fw * fh];
    for v in 0..fh {
        let v_signed = if v <= fh / 2 {
            v as f64
        } else {
            v as f64 - fh as f64
        };
        let ky = TAU * v_signed / (fh as f64);
        for u in 0..fw {
            let u_signed = if u <= fw / 2 {
                u as f64
            } else {
                u as f64 - fw as f64
            };
            let kx = TAU * u_signed / (fw as f64);
            let denom = kx * kx + ky * ky;
            if denom > 1e-12 {
                let idx = v * fw + u;
                let p_c = p_freq[idx];
                let q_c = q_freq[idx];
                let h_re = (kx * (p_c.1 as f64) + ky * (q_c.1 as f64)) / denom;
                let h_im = -(kx * (p_c.0 as f64) + ky * (q_c.0 as f64)) / denom;
                h_freq[idx] = (h_re as f32, h_im as f32);
            }
        }
    }

    fft2d(&mut h_freq, fw, fh, true, &plan_x, py);

    let mut out = vec![0.5f32; count];
    let mut min_h = f32::INFINITY;
    let mut max_h = f32::NEG_INFINITY;
    for y in 0..h {
        for x in 0..w {
            let val = h_freq[y * fw + x].0;
            if val.is_finite() {
                min_h = min_h.min(val);
                max_h = max_h.max(val);
            }
            out[y * w + x] = val;
        }
    }
    let span = max_h - min_h;
    if !min_h.is_finite() || !max_h.is_finite() || span <= 1e-6 {
        return vec![0.5; count];
    }
    for v in &mut out {
        *v = ((*v - min_h) / span).clamp(0.0, 1.0);
    }
    out
}

/// Compute a `[0.0, 1.0]` normal-divergence curvature map centered at `0.5`
/// (`> 0.5` = convex ridge/edge, `< 0.5` = concave cavity/crevice).
pub fn compute_curvature_map(
    normals: &[[f32; 3]],
    width: u32,
    height: u32,
    strength: f32,
    seamless: bool,
) -> Vec<f32> {
    compute_curvature_map_ex(normals, width, height, strength, seamless, false)
}

fn compute_curvature_map_ex(
    normals: &[[f32; 3]],
    width: u32,
    height: u32,
    strength: f32,
    seamless: bool,
    flip_y: bool,
) -> Vec<f32> {
    let w = width as usize;
    let h = height as usize;
    let count = w.saturating_mul(h);
    if w == 0 || h == 0 || count == 0 {
        return Vec::new();
    }
    if normals.len() < count || !strength.is_finite() || strength <= 0.0 {
        return vec![0.5; count];
    }
    let eff_strength = strength.clamp(0.0, 4.0);
    let fy = if flip_y { -1.0f32 } else { 1.0f32 };
    let mut out = vec![0.5f32; count];

    let sample_n = |x: isize, y: isize| -> [f32; 3] {
        let wx = wrap_axis(x, w, seamless);
        let wy = wrap_axis(y, h, seamless);
        normals[wy * w + wx]
    };

    for y in 0..h {
        let yi = y as isize;
        for x in 0..w {
            let xi = x as isize;
            let dnx_dx = (sample_n(xi + 1, yi)[0] - sample_n(xi - 1, yi)[0]) * 0.5;
            let dny_dy = (sample_n(xi, yi + 1)[1] - sample_n(xi, yi - 1)[1]) * 0.5 * fy;
            let signed = ((dnx_dx + dny_dy) * eff_strength).clamp(-1.0, 1.0);
            out[y * w + x] = (0.5 + 0.5 * signed).clamp(0.0, 1.0);
        }
    }
    out
}

fn extract_luma_buffer(diffuse_rgba: &[u8], count: usize) -> Vec<f32> {
    let mut luma = vec![0.0f32; count];
    let full_px = (diffuse_rgba.len() / 4).min(count);
    for (dst, px) in luma[..full_px]
        .iter_mut()
        .zip(diffuse_rgba[..full_px * 4].chunks_exact(4))
    {
        let r = px[0] as f32 / 255.0;
        let g = px[1] as f32 / 255.0;
        let b = px[2] as f32 / 255.0;
        *dst = 0.299 * r + 0.587 * g + 0.114 * b;
    }
    luma
}

fn compute_multiscale_relief_height(
    diffuse_rgba: &[u8],
    width: u32,
    height: u32,
    p: &ChannelParams,
    opt: &PbrGeneratorOptions,
    default_height_opts: bool,
    h_range: f32,
    out_height: &mut [f32],
) {
    let count = (width as usize).saturating_mul(height as usize);
    let luma = extract_luma_buffer(diffuse_rgba, count);
    let global_mean = (luma.iter().map(|&v| v as f64).sum::<f64>() / (count.max(1) as f64)) as f32;
    let min_dim = width.min(height);
    let (b1, b2, b3) = if min_dim <= 2 {
        (luma.clone(), luma.clone(), luma.clone())
    } else {
        let r_macro = (min_dim / 8).clamp(4, 24);
        (
            smooth_blur_f32(&luma, width, height, 2, p.seamless),
            smooth_blur_f32(&luma, width, height, 6, p.seamless),
            smooth_blur_f32(&luma, width, height, r_macro, p.seamless),
        )
    };
    let detail_amp = 0.65 + 0.35 * p.height_detail;
    for i in 0..count {
        let inv_shadow = (0.5 / b3[i].max(0.18)).clamp(0.65, 2.0);
        let deshadow = lerp(1.0, inv_shadow, 0.5);
        let band_fine = luma[i] - b1[i];
        let band_med = b1[i] - b2[i];
        let band_coarse = b2[i] - b3[i];
        let raw_h = 0.5
            + (0.55 * band_fine + 0.45 * band_med + 0.35 * band_coarse) * deshadow * detail_amp
            + 0.12 * (b3[i] - global_mean);
        let mut h = ((raw_h - 0.5) * p.height_contrast + 0.5).clamp(0.0, 1.0);
        if p.height_invert {
            h = 1.0 - h;
        }
        if !default_height_opts {
            h = ((h - opt.height_black_level) / h_range).clamp(0.0, 1.0);
        }
        out_height[i] = h.clamp(0.0, 1.0);
    }
}

fn compute_scharr_normals_from_scalar(
    scalar: &[f32],
    width: u32,
    height: u32,
    strength: f32,
    seamless: bool,
    flip_y: bool,
) -> Vec<[f32; 3]> {
    let w = width as usize;
    let h = height as usize;
    let count = w.saturating_mul(h);
    let mut out = vec![[0.0f32, 0.0, 1.0]; count];
    let fy = if flip_y { -1.0f32 } else { 1.0f32 };
    for y in 0..h {
        let y_prev = if y == 0 { if seamless { h - 1 } else { 0 } } else { y - 1 };
        let y_next = if y + 1 == h { if seamless { 0 } else { h - 1 } } else { y + 1 };
        let rp = &scalar[y_prev * w..(y_prev + 1) * w];
        let rc = &scalar[y * w..(y + 1) * w];
        let rn = &scalar[y_next * w..(y_next + 1) * w];
        for x in 0..w {
            let xp = if x == 0 { if seamless { w - 1 } else { 0 } } else { x - 1 };
            let xn = if x + 1 == w { if seamless { 0 } else { w - 1 } } else { x + 1 };
            let dx = ((rp[xn] * 3.0 + rc[xn] * 10.0 + rn[xn] * 3.0)
                - (rp[xp] * 3.0 + rc[xp] * 10.0 + rn[xp] * 3.0))
                / 16.0;
            let dy = ((rn[xp] * 3.0 + rn[x] * 10.0 + rn[xn] * 3.0)
                - (rp[xp] * 3.0 + rp[x] * 10.0 + rp[xn] * 3.0))
                / 16.0;
            let nx = -dx * strength;
            let ny = -dy * strength * fy;
            let nz = 1.0f32;
            let len = (nx * nx + ny * ny + nz * nz).sqrt();
            if len > 1e-8 && len.is_finite() {
                out[y * w + x] = [nx / len, ny / len, nz / len];
            }
        }
    }
    out
}

fn compute_multiscale_normals(
    height_map: &[f32],
    width: u32,
    height: u32,
    p: &ChannelParams,
    opt: &PbrGeneratorOptions,
    out_normal: &mut [[f32; 3]],
) {
    let w = width as usize;
    let h = height as usize;
    let h_med = smooth_blur_f32(height_map, width, height, 2, p.seamless);
    let h_coarse = smooth_blur_f32(height_map, width, height, 5, p.seamless);
    let fy = if p.normal_flip_y { -1.0f32 } else { 1.0f32 };
    let detail_str = opt.normal_detail_strength;
    let detail_rad = opt.normal_detail_radius as isize;

    let scharr_grad = |buf: &[f32], x: usize, xp: usize, xn: usize, yp: usize, y: usize, yn: usize| -> (f32, f32) {
        let rp = &buf[yp * w..(yp + 1) * w];
        let rc = &buf[y * w..(y + 1) * w];
        let rn = &buf[yn * w..(yn + 1) * w];
        let dx = ((rp[xn] * 3.0 + rc[xn] * 10.0 + rn[xn] * 3.0)
            - (rp[xp] * 3.0 + rc[xp] * 10.0 + rn[xp] * 3.0))
            / 16.0;
        let dy = ((rn[xp] * 3.0 + rn[x] * 10.0 + rn[xn] * 3.0)
            - (rp[xp] * 3.0 + rp[x] * 10.0 + rp[xn] * 3.0))
            / 16.0;
        (dx, dy)
    };

    for y in 0..h {
        let yp = if y == 0 { if p.seamless { h - 1 } else { 0 } } else { y - 1 };
        let yn = if y + 1 == h { if p.seamless { 0 } else { h - 1 } } else { y + 1 };
        for x in 0..w {
            let xp = if x == 0 { if p.seamless { w - 1 } else { 0 } } else { x - 1 };
            let xn = if x + 1 == w { if p.seamless { 0 } else { w - 1 } } else { x + 1 };
            let (dx0, dy0) = scharr_grad(height_map, x, xp, xn, yp, y, yn);
            let (dx1, dy1) = scharr_grad(&h_med, x, xp, xn, yp, y, yn);
            let (dx2, dy2) = scharr_grad(&h_coarse, x, xp, xn, yp, y, yn);
            let dx = 0.50 * dx0 + 0.64 * dx1 + 0.72 * dx2;
            let dy = 0.50 * dy0 + 0.64 * dy1 + 0.72 * dy2;
            let mut nx = -dx * p.normal_strength;
            let mut ny = -dy * p.normal_strength * fy;
            if detail_str > 1e-6 {
                let xp_d = wrap_axis(x as isize - detail_rad, w, p.seamless);
                let xn_d = wrap_axis(x as isize + detail_rad, w, p.seamless);
                let yp_d = wrap_axis(y as isize - detail_rad, h, p.seamless);
                let yn_d = wrap_axis(y as isize + detail_rad, h, p.seamless);
                let d_dx = (height_map[y * w + xn_d] - height_map[y * w + xp_d])
                    / (2.0 * detail_rad as f32);
                let d_dy = (height_map[yn_d * w + x] - height_map[yp_d * w + x])
                    / (2.0 * detail_rad as f32);
                nx -= d_dx * detail_str;
                ny -= d_dy * detail_str * fy;
            }
            let nz = 1.0f32;
            let len = (nx * nx + ny * ny + nz * nz).sqrt();
            out_normal[y * w + x] = if len > 1e-8 && len.is_finite() {
                [nx / len, ny / len, nz / len]
            } else {
                [0.0, 0.0, 1.0]
            };
        }
    }
}

fn apply_height_color_rules(
    diffuse_rgba: &[u8],
    count: usize,
    prepared_rules: &[PreparedColorRule],
    height_map: &mut [f32],
) {
    let any_height_rule = prepared_rules.iter().any(|r| r.height_override.is_some());
    if !any_height_rule || prepared_rules.is_empty() {
        return;
    }
    for i in 0..count {
        let idx = i * 4;
        let px_rgb = if idx + 2 < diffuse_rgba.len() {
            [diffuse_rgba[idx], diffuse_rgba[idx + 1], diffuse_rgba[idx + 2]]
        } else {
            [0, 0, 0]
        };
        for rule in prepared_rules {
            if let Some(ov_h) = rule.height_override {
                let w = rule.evaluate_weight(px_rgb);
                let eff = (w * rule.strength).clamp(0.0, 1.0);
                if eff > 0.0 {
                    height_map[i] = lerp(height_map[i], ov_h, eff).clamp(0.0, 1.0);
                }
            }
        }
    }
}

struct Pass1Params<'a> {
    p: &'a ChannelParams,
    opt: &'a PbrGeneratorOptions,
    mask: &'a ChannelMask,
    compute_luma_height: bool,
    default_height_opts: bool,
    default_roughness_opts: bool,
    default_metallic_opts: bool,
    default_emission_opts: bool,
    h_range: f32,
    metal_denom: f32,
    emi_denom: f32,
    prepared_rules: &'a [PreparedColorRule],
}

fn run_pass1_strip(
    diffuse_strip: &[u8],
    strip_px: usize,
    nn_height_strip: Option<&[f32]>,
    mut out_h: Option<&mut [f32]>,
    mut out_r: Option<&mut [f32]>,
    mut out_m: Option<&mut [f32]>,
    mut out_e: Option<&mut [[f32; 3]]>,
    cfg: &Pass1Params<'_>,
) {
    let p = cfg.p;
    let opt = cfg.opt;
    let full_bytes = diffuse_strip.len() == strip_px * 4;

    // Fast-path 1A: full input, all channels enabled, default options, luminance height, zero rules
    if full_bytes
        && nn_height_strip.is_none()
        && cfg.prepared_rules.is_empty()
        && cfg.compute_luma_height
        && cfg.default_height_opts
        && cfg.default_roughness_opts
        && cfg.default_metallic_opts
        && cfg.default_emission_opts
        && cfg.mask.roughness
        && cfg.mask.metallic
        && cfg.mask.emission
    {
        if let (Some(h_buf), Some(r_buf), Some(m_buf), Some(e_buf)) = (
            out_h.as_deref_mut(),
            out_r.as_deref_mut(),
            out_m.as_deref_mut(),
            out_e.as_deref_mut(),
        ) {
            let h_detail_scale = 0.65 + 0.35 * p.height_detail;
            let h_contrast = p.height_contrast;
            let h_invert = p.height_invert;
            let r_invert = p.roughness_invert;
            let r_contrast = p.roughness_contrast;
            let r_base = p.roughness_base;
            let m_edge = p.metallic_threshold - p.metallic_fuzz;
            let m_denom = cfg.metal_denom;
            let e_thresh = p.emission_threshold;
            let e_denom = cfg.emi_denom;
            let e_str = p.emission_strength;

            for (i, px) in diffuse_strip.chunks_exact(4).enumerate() {
                let r = px[0] as f32 / 255.0;
                let g = px[1] as f32 / 255.0;
                let b = px[2] as f32 / 255.0;
                let luma = 0.299 * r + 0.587 * g + 0.114 * b;
                let max_c = r.max(g).max(b);
                let min_c = r.min(g).min(b);
                let sat = if max_c > 0.001 {
                    (max_c - min_c) / max_c
                } else {
                    0.0
                };

                let mut h = ((luma - 0.5) * h_contrast + 0.5).clamp(0.0, 1.0);
                h = (h * h_detail_scale).clamp(0.0, 1.0);
                if h_invert {
                    h = 1.0 - h;
                }
                h_buf[i] = h.clamp(0.0, 1.0);

                let rough_src = if r_invert { 1.0 - luma } else { luma };
                r_buf[i] = ((rough_src - 0.5) * r_contrast + r_base).clamp(0.04, 1.0);

                let metal_signal = luma * (1.0 - sat * 0.85);
                m_buf[i] = ((metal_signal - m_edge) / m_denom).clamp(0.0, 1.0);

                let emi_signal = luma.max(max_c * 0.92);
                if emi_signal > e_thresh {
                    let glow = (((emi_signal - e_thresh) / e_denom) * e_str).clamp(0.0, 1.0);
                    e_buf[i] = [r * glow, g * glow, b * glow];
                } else {
                    e_buf[i] = [0.0, 0.0, 0.0];
                }
            }
            return;
        }
    }

    let has_rules = !cfg.prepared_rules.is_empty();
    let use_nn_h = nn_height_strip.is_some();

    for i in 0..strip_px {
        let idx = i * 4;
        let (px_rgb, r, g, b) = if idx + 2 < diffuse_strip.len() {
            let pr = diffuse_strip[idx];
            let pg = diffuse_strip[idx + 1];
            let pb = diffuse_strip[idx + 2];
            (
                [pr, pg, pb],
                pr as f32 / 255.0,
                pg as f32 / 255.0,
                pb as f32 / 255.0,
            )
        } else {
            ([0, 0, 0], 0.0, 0.0, 0.0)
        };
        let luma = 0.299 * r + 0.587 * g + 0.114 * b;
        let max_c = r.max(g).max(b);
        let min_c = r.min(g).min(b);
        let sat = if max_c > 0.001 {
            (max_c - min_c) / max_c
        } else {
            0.0
        };

        if let Some(h_buf) = out_h.as_deref_mut() {
            if let Some(nn_h) = nn_height_strip {
                let mut h = nn_h[i].clamp(0.0, 1.0);
                if p.height_invert {
                    h = 1.0 - h;
                }
                if !cfg.default_height_opts {
                    h = ((h - opt.height_black_level) / cfg.h_range).clamp(0.0, 1.0);
                }
                h_buf[i] = h.clamp(0.0, 1.0);
            } else if cfg.compute_luma_height {
                let mut h = ((luma - 0.5) * p.height_contrast + 0.5).clamp(0.0, 1.0);
                h = (h * (0.65 + 0.35 * p.height_detail)).clamp(0.0, 1.0);
                if p.height_invert {
                    h = 1.0 - h;
                }
                if !cfg.default_height_opts {
                    h = ((h - opt.height_black_level) / cfg.h_range).clamp(0.0, 1.0);
                }
                h_buf[i] = h.clamp(0.0, 1.0);
            }
        }

        if let Some(r_buf) = out_r.as_deref_mut() {
            let rough_src = if p.roughness_invert { 1.0 - luma } else { luma };
            r_buf[i] = if cfg.default_roughness_opts {
                ((rough_src - 0.5) * p.roughness_contrast + p.roughness_base).clamp(0.04, 1.0)
            } else {
                ((rough_src - 0.5) * p.roughness_contrast + p.roughness_base)
                    .clamp(opt.roughness_min, opt.roughness_max)
            };
        }

        if let Some(m_buf) = out_m.as_deref_mut() {
            if cfg.default_metallic_opts {
                let metal_signal = luma * (1.0 - sat * 0.85);
                m_buf[i] =
                    ((metal_signal - (p.metallic_threshold - p.metallic_fuzz)) / cfg.metal_denom)
                        .clamp(0.0, 1.0);
            } else {
                let metal_signal = luma * (1.0 - sat * opt.metallic_sat_weight);
                let mut m =
                    ((metal_signal - (p.metallic_threshold - p.metallic_fuzz)) / cfg.metal_denom)
                        .clamp(0.0, 1.0);
                m = (m * opt.metallic_scale).clamp(0.0, 1.0);
                if opt.metallic_invert {
                    m = 1.0 - m;
                }
                m_buf[i] = m.clamp(0.0, 1.0);
            }
        }

        if let Some(e_buf) = out_e.as_deref_mut() {
            let emi_signal = luma.max(max_c * 0.92);
            if cfg.default_emission_opts {
                if emi_signal > p.emission_threshold {
                    let glow = (((emi_signal - p.emission_threshold) / cfg.emi_denom)
                        * p.emission_strength)
                        .clamp(0.0, 1.0);
                    e_buf[i] = [r * glow, g * glow, b * glow];
                } else {
                    e_buf[i] = [0.0, 0.0, 0.0];
                }
            } else {
                let sig = if opt.emission_invert {
                    1.0 - emi_signal
                } else {
                    emi_signal
                };
                if sig > p.emission_threshold {
                    let glow = (((sig - p.emission_threshold) / cfg.emi_denom)
                        * p.emission_strength)
                        .clamp(0.0, 1.0);
                    let [cr, cg, cb] = if opt.emission_preserve_hue {
                        [r, g, b]
                    } else {
                        [1.0, 1.0, 1.0]
                    };
                    e_buf[i] = [
                        (cr * glow * opt.emission_tint[0]).clamp(0.0, 4.0),
                        (cg * glow * opt.emission_tint[1]).clamp(0.0, 4.0),
                        (cb * glow * opt.emission_tint[2]).clamp(0.0, 4.0),
                    ];
                } else {
                    e_buf[i] = [0.0, 0.0, 0.0];
                }
            }
        }

        if has_rules {
            for rule in cfg.prepared_rules {
                let w = rule.evaluate_weight(px_rgb);
                let eff = (w * rule.strength).clamp(0.0, 1.0);
                if eff <= 0.0 {
                    continue;
                }
                if cfg.compute_luma_height || use_nn_h {
                    if let (Some(h_buf), Some(ov_h)) = (out_h.as_deref_mut(), rule.height_override)
                    {
                        h_buf[i] = lerp(h_buf[i], ov_h, eff).clamp(0.0, 1.0);
                    }
                }
                if let (Some(r_buf), Some(ov_r)) = (out_r.as_deref_mut(), rule.roughness_override) {
                    r_buf[i] = lerp(r_buf[i], ov_r, eff).clamp(0.04, 1.0);
                }
                if let (Some(m_buf), Some(ov_m)) = (out_m.as_deref_mut(), rule.metallic_override) {
                    m_buf[i] = lerp(m_buf[i], ov_m, eff).clamp(0.0, 1.0);
                }
                if let (Some(e_buf), Some(ov_e)) = (out_e.as_deref_mut(), rule.emission_override) {
                    let cur = e_buf[i];
                    e_buf[i] = [
                        lerp(cur[0], ov_e[0], eff).clamp(0.0, 10.0),
                        lerp(cur[1], ov_e[1], eff).clamp(0.0, 10.0),
                        lerp(cur[2], ov_e[2], eff).clamp(0.0, 10.0),
                    ];
                }
            }
        }
    }
}

struct Pass2Params {
    k_side: f32,
    k_center: f32,
    norm_div: f32,
    normal_strength: f32,
    flip_y: f32,
    detail_str: f32,
    detail_rad: isize,
    ao_rad: isize,
    ao_pow: f32,
    ao_intensity: f32,
    ao_bias: f32,
    fast_ao: bool,
    seamless: bool,
}

#[inline]
fn calc_normal_3x3(
    tl: f32,
    t: f32,
    tr: f32,
    l: f32,
    r: f32,
    bl: f32,
    b: f32,
    br: f32,
    k_side: f32,
    k_center: f32,
    norm_div: f32,
    normal_strength: f32,
    flip_y: f32,
) -> [f32; 3] {
    let dx = ((tr * k_side + r * k_center + br * k_side)
        - (tl * k_side + l * k_center + bl * k_side))
        / norm_div;
    let dy = ((bl * k_side + b * k_center + br * k_side)
        - (tl * k_side + t * k_center + tr * k_side))
        / norm_div;
    let nx = -dx * normal_strength;
    let ny = -dy * normal_strength * flip_y;
    let nz = 1.0f32;
    let len = (nx * nx + ny * ny + nz * nz).sqrt();
    if len > 1e-8 && len.is_finite() {
        [nx / len, ny / len, nz / len]
    } else {
        [0.0, 0.0, 1.0]
    }
}

#[inline]
fn calc_fast_ao(
    tl: f32,
    t: f32,
    tr: f32,
    l: f32,
    c: f32,
    r: f32,
    bl: f32,
    b: f32,
    br: f32,
    ao_intensity: f32,
    ao_bias: f32,
) -> f32 {
    let avg_neighbors = (tl + t + tr + l + r + bl + b + br) / 8.0;
    let cavity = (avg_neighbors - c).max(0.0);
    (1.0 - cavity * 3.5 * ao_intensity - (1.0 - c) * ao_bias * 0.45).clamp(0.12, 1.0)
}

fn run_pass2_rows(
    height_ref: &[f32],
    w: usize,
    h: usize,
    y_start: usize,
    y_end: usize,
    mut out_n: Option<&mut [[f32; 3]]>,
    mut out_ao: Option<&mut [f32]>,
    cfg: &Pass2Params,
) {
    let seamless = cfg.seamless;
    let k_side = cfg.k_side;
    let k_center = cfg.k_center;
    let norm_div = cfg.norm_div;
    let normal_strength = cfg.normal_strength;
    let flip_y = cfg.flip_y;
    let ao_intensity = cfg.ao_intensity;
    let ao_bias = cfg.ao_bias;

    let x_prev_0 = if w == 1 { 0 } else if seamless { w - 1 } else { 0 };
    let x_next_0 = if w == 1 { 0 } else { 1 };
    let x_next_last = if seamless { 0 } else { w - 1 };

    if cfg.detail_str <= 1e-6 && cfg.fast_ao {
        for (local_y, y) in (y_start..y_end).enumerate() {
            let y_prev = if y == 0 { if seamless { h - 1 } else { 0 } } else { y - 1 };
            let y_next = if y + 1 == h { if seamless { 0 } else { h - 1 } } else { y + 1 };
            let row_p = &height_ref[y_prev * w..(y_prev + 1) * w];
            let row_c = &height_ref[y * w..(y + 1) * w];
            let row_n = &height_ref[y_next * w..(y_next + 1) * w];
            let row_off = local_y * w;

            match (out_n.as_deref_mut(), out_ao.as_deref_mut()) {
                (Some(n_buf), Some(ao_buf)) => {
                    let n_row = &mut n_buf[row_off..row_off + w];
                    let ao_row = &mut ao_buf[row_off..row_off + w];

                    {
                        let (tl, t, tr) = (row_p[x_prev_0], row_p[0], row_p[x_next_0]);
                        let (l, c, r) = (row_c[x_prev_0], row_c[0], row_c[x_next_0]);
                        let (bl, b, br) = (row_n[x_prev_0], row_n[0], row_n[x_next_0]);
                        n_row[0] = calc_normal_3x3(tl, t, tr, l, r, bl, b, br, k_side, k_center, norm_div, normal_strength, flip_y);
                        ao_row[0] = calc_fast_ao(tl, t, tr, l, c, r, bl, b, br, ao_intensity, ao_bias);
                    }

                    if w >= 3 {
                        for (dx, ((wp, wc), wn)) in row_p
                            .windows(3)
                            .zip(row_c.windows(3))
                            .zip(row_n.windows(3))
                            .enumerate()
                        {
                            let x = dx + 1;
                            let (tl, t, tr) = (wp[0], wp[1], wp[2]);
                            let (l, c, r) = (wc[0], wc[1], wc[2]);
                            let (bl, b, br) = (wn[0], wn[1], wn[2]);
                            n_row[x] = calc_normal_3x3(tl, t, tr, l, r, bl, b, br, k_side, k_center, norm_div, normal_strength, flip_y);
                            ao_row[x] = calc_fast_ao(tl, t, tr, l, c, r, bl, b, br, ao_intensity, ao_bias);
                        }
                    }

                    if w >= 2 {
                        let x = w - 1;
                        let (tl, t, tr) = (row_p[x - 1], row_p[x], row_p[x_next_last]);
                        let (l, c, r) = (row_c[x - 1], row_c[x], row_c[x_next_last]);
                        let (bl, b, br) = (row_n[x - 1], row_n[x], row_n[x_next_last]);
                        n_row[x] = calc_normal_3x3(tl, t, tr, l, r, bl, b, br, k_side, k_center, norm_div, normal_strength, flip_y);
                        ao_row[x] = calc_fast_ao(tl, t, tr, l, c, r, bl, b, br, ao_intensity, ao_bias);
                    }
                }
                (Some(n_buf), None) => {
                    let n_row = &mut n_buf[row_off..row_off + w];
                    n_row[0] = calc_normal_3x3(
                        row_p[x_prev_0], row_p[0], row_p[x_next_0],
                        row_c[x_prev_0], row_c[x_next_0],
                        row_n[x_prev_0], row_n[0], row_n[x_next_0],
                        k_side, k_center, norm_div, normal_strength, flip_y,
                    );
                    if w >= 3 {
                        for (dx, ((wp, wc), wn)) in row_p
                            .windows(3)
                            .zip(row_c.windows(3))
                            .zip(row_n.windows(3))
                            .enumerate()
                        {
                            n_row[dx + 1] = calc_normal_3x3(
                                wp[0], wp[1], wp[2], wc[0], wc[2], wn[0], wn[1], wn[2],
                                k_side, k_center, norm_div, normal_strength, flip_y,
                            );
                        }
                    }
                    if w >= 2 {
                        let x = w - 1;
                        n_row[x] = calc_normal_3x3(
                            row_p[x - 1], row_p[x], row_p[x_next_last],
                            row_c[x - 1], row_c[x_next_last],
                            row_n[x - 1], row_n[x], row_n[x_next_last],
                            k_side, k_center, norm_div, normal_strength, flip_y,
                        );
                    }
                }
                (None, Some(ao_buf)) => {
                    let ao_row = &mut ao_buf[row_off..row_off + w];
                    ao_row[0] = calc_fast_ao(
                        row_p[x_prev_0], row_p[0], row_p[x_next_0],
                        row_c[x_prev_0], row_c[0], row_c[x_next_0],
                        row_n[x_prev_0], row_n[0], row_n[x_next_0],
                        ao_intensity, ao_bias,
                    );
                    if w >= 3 {
                        for (dx, ((wp, wc), wn)) in row_p
                            .windows(3)
                            .zip(row_c.windows(3))
                            .zip(row_n.windows(3))
                            .enumerate()
                        {
                            ao_row[dx + 1] = calc_fast_ao(
                                wp[0], wp[1], wp[2], wc[0], wc[1], wc[2], wn[0], wn[1], wn[2],
                                ao_intensity, ao_bias,
                            );
                        }
                    }
                    if w >= 2 {
                        let x = w - 1;
                        ao_row[x] = calc_fast_ao(
                            row_p[x - 1], row_p[x], row_p[x_next_last],
                            row_c[x - 1], row_c[x], row_c[x_next_last],
                            row_n[x - 1], row_n[x], row_n[x_next_last],
                            ao_intensity, ao_bias,
                        );
                    }
                }
                (None, None) => {}
            }
        }
        return;
    }

    let sample_h = |x: isize, y: isize| -> f32 {
        let wx = wrap_axis(x, w, seamless);
        let wy = wrap_axis(y, h, seamless);
        height_ref[wy * w + wx]
    };
    let dirs: [(isize, isize); 8] = [
        (-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1),
    ];

    for (local_y, y) in (y_start..y_end).enumerate() {
        let yi = y as isize;
        let y_prev = if y == 0 { if seamless { h - 1 } else { 0 } } else { y - 1 };
        let y_next = if y + 1 == h { if seamless { 0 } else { h - 1 } } else { y + 1 };
        let row_p = &height_ref[y_prev * w..(y_prev + 1) * w];
        let row_c = &height_ref[y * w..(y + 1) * w];
        let row_n = &height_ref[y_next * w..(y_next + 1) * w];
        let row_off = local_y * w;

        for x in 0..w {
            let xi = x as isize;
            let xp = if x == 0 { x_prev_0 } else { x - 1 };
            let xn = if x + 1 == w { x_next_last } else { x + 1 };
            let (tl, t, tr) = (row_p[xp], row_p[x], row_p[xn]);
            let (l, c, r) = (row_c[xp], row_c[x], row_c[xn]);
            let (bl, b, br) = (row_n[xp], row_n[x], row_n[xn]);
            let idx = row_off + x;

            if let Some(n_buf) = out_n.as_deref_mut() {
                let dx = ((tr * k_side + r * k_center + br * k_side)
                    - (tl * k_side + l * k_center + bl * k_side))
                    / norm_div;
                let dy = ((bl * k_side + b * k_center + br * k_side)
                    - (tl * k_side + t * k_center + tr * k_side))
                    / norm_div;
                let mut nx = -dx * normal_strength;
                let mut ny = -dy * normal_strength * flip_y;
                if cfg.detail_str > 1e-6 {
                    let d_dx = (sample_h(xi + cfg.detail_rad, yi)
                        - sample_h(xi - cfg.detail_rad, yi))
                        / (2.0 * cfg.detail_rad as f32);
                    let d_dy = (sample_h(xi, yi + cfg.detail_rad)
                        - sample_h(xi, yi - cfg.detail_rad))
                        / (2.0 * cfg.detail_rad as f32);
                    nx -= d_dx * cfg.detail_str;
                    ny -= d_dy * cfg.detail_str * flip_y;
                }
                let nz = 1.0f32;
                let len = (nx * nx + ny * ny + nz * nz).sqrt();
                n_buf[idx] = if len > 1e-8 && len.is_finite() {
                    [nx / len, ny / len, nz / len]
                } else {
                    [0.0, 0.0, 1.0]
                };
            }

            if let Some(ao_buf) = out_ao.as_deref_mut() {
                if cfg.fast_ao {
                    ao_buf[idx] = calc_fast_ao(tl, t, tr, l, c, r, bl, b, br, ao_intensity, ao_bias);
                } else {
                    let mut sum = 0.0f32;
                    let mut weight_sum = 0.0f32;
                    for ring in 1..=cfg.ao_rad {
                        let w_ring = 1.0 / (ring as f32);
                        for &(dx, dy) in &dirs {
                            sum += sample_h(xi + dx * ring, yi + dy * ring) * w_ring;
                            weight_sum += w_ring;
                        }
                    }
                    let avg_neighbors = sum / weight_sum.max(1e-6);
                    let cavity = (avg_neighbors - c).max(0.0);
                    let raw_ao = (1.0 - cavity * 3.5 * ao_intensity - (1.0 - c) * ao_bias * 0.45)
                        .clamp(0.12, 1.0);
                    ao_buf[idx] = raw_ao.powf(cfg.ao_pow).clamp(0.05, 1.0);
                }
            }
        }
    }
}

/// Derive all PBR texture channels into a reusable `PbrMaps` buffer, supporting optional neural ONNX
/// inference, pure-Rust multi-scale / Frankot-Chellappa algorithms, curvature modulation, `ChannelMask`,
/// `PbrGeneratorOptions`, and up to `MAX_COLOR_MASK_RULES` color-mask override rules.
pub fn derive_pbr_maps_with_context_into(
    diffuse_rgba: &[u8],
    width: u32,
    height: u32,
    params: &ChannelParams,
    options: &PbrGeneratorOptions,
    mask: &ChannelMask,
    rules: &[ColorMaskRule],
    mut neural: Option<&mut crate::neural::NeuralRuntime>,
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
    let prepared_rules: Vec<PreparedColorRule> = active_rules[..active_count]
        .iter()
        .flatten()
        .map(PreparedColorRule::from_rule)
        .collect();

    let w_u = width as usize;
    let h_u = height as usize;
    let count = w_u.saturating_mul(h_u);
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
    let full_input = diffuse_rgba.len() >= expected_bytes;

    if mask.diffuse {
        if full_input {
            ensure_len_zeroed(&mut out.diffuse, expected_bytes, 0);
            out.diffuse[..expected_bytes].copy_from_slice(&diffuse_rgba[..expected_bytes]);
        } else {
            out.diffuse.resize(expected_bytes, 0);
            let copy_len = diffuse_rgba.len();
            out.diffuse[..copy_len].copy_from_slice(&diffuse_rgba[..copy_len]);
            out.diffuse[copy_len..].fill(0);
            for i in (copy_len / 4)..count {
                out.diffuse[i * 4 + 3] = 255;
            }
        }
    } else {
        out.diffuse.resize(expected_bytes, 0);
        for px in out.diffuse.chunks_exact_mut(4) {
            px[0] = 128;
            px[1] = 128;
            px[2] = 128;
            px[3] = 255;
        }
    }

    let need_height = mask.height || mask.normal || mask.ao;
    if need_height {
        ensure_len_zeroed(&mut out.height_map, count, 0.0);
    } else {
        out.height_map.resize(count, 0.5);
        out.height_map.fill(0.5);
    }
    if mask.normal {
        ensure_len_zeroed(&mut out.normal, count, [0.0, 0.0, 0.0]);
    } else {
        out.normal.resize(count, [0.0, 0.0, 1.0]);
        out.normal.fill([0.0, 0.0, 1.0]);
    }
    if mask.roughness {
        ensure_len_zeroed(&mut out.roughness, count, 0.0);
    } else {
        out.roughness.resize(count, 0.5);
        out.roughness.fill(0.5);
    }
    if mask.metallic {
        ensure_len_zeroed(&mut out.metallic, count, 0.0);
    } else {
        out.metallic.resize(count, 0.0);
        out.metallic.fill(0.0);
    }
    if mask.ao {
        ensure_len_zeroed(&mut out.ao, count, 0.0);
    } else {
        out.ao.resize(count, 1.0);
        out.ao.fill(1.0);
    }
    if mask.emission {
        ensure_len_zeroed(&mut out.emission, count, [0.0, 0.0, 0.0]);
    } else {
        out.emission.resize(count, [0.0, 0.0, 0.0]);
        out.emission.fill([0.0, 0.0, 0.0]);
    }

    let want_nn_h = need_height && opt.height_algorithm == HeightAlgorithm::NeuralOnnx;
    let want_nn_n = (mask.normal || (need_height && opt.height_algorithm == HeightAlgorithm::NormalToHeight))
        && opt.normal_algorithm == NormalAlgorithm::NeuralOnnx;
    let (nn_height, nn_normal) = if want_nn_h || want_nn_n {
        if let Some(rt) = neural.as_deref_mut() {
            let (h_opt, n_opt, _st) = crate::neural::infer_or_cached_height_normal(
                rt,
                diffuse_rgba,
                width,
                height,
                p.seamless,
                want_nn_h,
                want_nn_n,
            );
            (h_opt, n_opt)
        } else {
            (None, None)
        }
    } else {
        (None, None)
    };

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

    // Optional diffuse pre-adjustments (only if non-default & diffuse enabled)
    if mask.diffuse && !default_diffuse_opts {
        let local_luma = if opt.diffuse_deshadow > 1e-6 {
            let luma_buf = extract_luma_buffer(diffuse_rgba, count);
            Some(separable_box_blur_f32(&luma_buf, width, height, 6, p.seamless))
        } else {
            None
        };

        let adjust_diffuse_slice = |diff_slice: &mut [u8], ll_slice: Option<&[f32]>| {
            for (i, px) in diff_slice.chunks_exact_mut(4).enumerate() {
                let mut r = px[0] as f32 / 255.0;
                let mut g = px[1] as f32 / 255.0;
                let mut b = px[2] as f32 / 255.0;

                if let Some(ll) = ll_slice {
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

                px[0] = (r.clamp(0.0, 1.0) * 255.0).round() as u8;
                px[1] = (g.clamp(0.0, 1.0) * 255.0).round() as u8;
                px[2] = (b.clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        };

        let threads = pbr_thread_count(count, h_u);
        if threads <= 1 {
            adjust_diffuse_slice(&mut out.diffuse[..expected_bytes], local_luma.as_deref());
        } else {
            let rows_per_thread = h_u.div_ceil(threads);
            std::thread::scope(|scope| {
                let mut diff_rem = &mut out.diffuse[..expected_bytes];
                let mut ll_rem = local_luma.as_deref();
                let mut y_rem = h_u;
                while y_rem > 0 {
                    let chunk_rows = rows_per_thread.min(y_rem);
                    let chunk_px = chunk_rows * w_u;
                    let (d_head, d_tail) = diff_rem.split_at_mut(chunk_px * 4);
                    diff_rem = d_tail;
                    let ll_head = ll_rem.take().map(|s| {
                        let (lh, lt) = s.split_at(chunk_px);
                        ll_rem = Some(lt);
                        lh
                    });
                    y_rem -= chunk_rows;
                    scope.spawn(move || {
                        adjust_diffuse_slice(d_head, ll_head);
                    });
                }
            });
        }
    }

    let h_range = (opt.height_white_level - opt.height_black_level).max(0.01);
    let metal_denom = (p.metallic_fuzz * 2.0).max(0.01);
    let emi_denom = (1.0 - p.emission_threshold).max(0.02);

    let effective_height_alg = match opt.height_algorithm {
        HeightAlgorithm::Luminance => HeightAlgorithm::Luminance,
        HeightAlgorithm::MultiScaleRelief => HeightAlgorithm::MultiScaleRelief,
        HeightAlgorithm::NormalToHeight => HeightAlgorithm::NormalToHeight,
        HeightAlgorithm::NeuralOnnx => {
            if nn_height.is_some() {
                HeightAlgorithm::NeuralOnnx
            } else {
                HeightAlgorithm::MultiScaleRelief
            }
        }
    };
    let compute_luma_height = need_height && effective_height_alg == HeightAlgorithm::Luminance;

    // Pass 1: Per-pixel Height (when Luminance or NeuralOnnx succeeded), Roughness, Metallic, Emission
    {
        let pass1_cfg = Pass1Params {
            p: &p,
            opt: &opt,
            mask,
            compute_luma_height,
            default_height_opts,
            default_roughness_opts,
            default_metallic_opts,
            default_emission_opts,
            h_range,
            metal_denom,
            emi_denom,
            prepared_rules: &prepared_rules,
        };

        let threads = if full_input {
            pbr_thread_count(count, h_u)
        } else {
            1
        };

        let h_slice = if need_height {
            Some(&mut out.height_map[..count])
        } else {
            None
        };
        let r_slice = if mask.roughness {
            Some(&mut out.roughness[..count])
        } else {
            None
        };
        let m_slice = if mask.metallic {
            Some(&mut out.metallic[..count])
        } else {
            None
        };
        let e_slice = if mask.emission {
            Some(&mut out.emission[..count])
        } else {
            None
        };

        if threads <= 1 {
            run_pass1_strip(
                diffuse_rgba,
                count,
                if need_height { nn_height.as_deref() } else { None },
                h_slice,
                r_slice,
                m_slice,
                e_slice,
                &pass1_cfg,
            );
        } else {
            let rows_per_thread = h_u.div_ceil(threads);
            let cfg_ref = &pass1_cfg;
            std::thread::scope(|scope| {
                let mut diff_rem = &diffuse_rgba[..expected_bytes];
                let mut nn_h_rem = if need_height { nn_height.as_deref() } else { None };
                let mut h_rem = h_slice;
                let mut r_rem = r_slice;
                let mut m_rem = m_slice;
                let mut e_rem = e_slice;
                let mut y_rem = h_u;
                while y_rem > 0 {
                    let chunk_rows = rows_per_thread.min(y_rem);
                    let chunk_px = chunk_rows * w_u;
                    let (d_head, d_tail) = diff_rem.split_at(chunk_px * 4);
                    diff_rem = d_tail;
                    let nn_head = nn_h_rem.take().map(|s| {
                        let (nh, nt) = s.split_at(chunk_px);
                        nn_h_rem = Some(nt);
                        nh
                    });
                    let h_head = take_opt_slice(&mut h_rem, chunk_px);
                    let r_head = take_opt_slice(&mut r_rem, chunk_px);
                    let m_head = take_opt_slice(&mut m_rem, chunk_px);
                    let e_head = take_opt_slice(&mut e_rem, chunk_px);
                    y_rem -= chunk_rows;
                    scope.spawn(move || {
                        run_pass1_strip(
                            d_head, chunk_px, nn_head, h_head, r_head, m_head, e_head, cfg_ref,
                        );
                    });
                }
            });
        }
    }

    // Non-luminance height algorithms (MultiScaleRelief / NormalToHeight / NeuralOnnx fallback)
    if need_height {
        match effective_height_alg {
            HeightAlgorithm::MultiScaleRelief => {
                compute_multiscale_relief_height(
                    diffuse_rgba,
                    width,
                    height,
                    &p,
                    &opt,
                    default_height_opts,
                    h_range,
                    &mut out.height_map[..count],
                );
                if active_count > 0 {
                    apply_height_color_rules(
                        diffuse_rgba,
                        count,
                        &prepared_rules,
                        &mut out.height_map[..count],
                    );
                }
            }
            HeightAlgorithm::NormalToHeight => {
                let integrated = if let Some(ref nn_n) = nn_normal {
                    frankot_chellappa_normal_to_height(nn_n, width, height, p.seamless, false)
                } else {
                    let luma = extract_luma_buffer(diffuse_rgba, count);
                    let luma_normals = compute_scharr_normals_from_scalar(
                        &luma,
                        width,
                        height,
                        p.normal_strength.max(1.0),
                        p.seamless,
                        false,
                    );
                    frankot_chellappa_normal_to_height(
                        &luma_normals,
                        width,
                        height,
                        p.seamless,
                        false,
                    )
                };
                for i in 0..count {
                    let mut h = ((integrated[i] - 0.5) * p.height_contrast + 0.5).clamp(0.0, 1.0);
                    if p.height_invert {
                        h = 1.0 - h;
                    }
                    if !default_height_opts {
                        h = ((h - opt.height_black_level) / h_range).clamp(0.0, 1.0);
                    }
                    out.height_map[i] = h.clamp(0.0, 1.0);
                }
                if active_count > 0 {
                    apply_height_color_rules(
                        diffuse_rgba,
                        count,
                        &prepared_rules,
                        &mut out.height_map[..count],
                    );
                }
            }
            HeightAlgorithm::Luminance | HeightAlgorithm::NeuralOnnx => {}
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

    // Pass 2: Normal & Cavity AO
    if mask.normal || mask.ao {
        let mut normal_handled = false;
        let mut effective_from_height_kernel: Option<NormalFilterKernel> = None;

        if mask.normal {
            match opt.normal_algorithm {
                NormalAlgorithm::NeuralOnnx => {
                    if let Some(ref nn_n) = nn_normal {
                        let scale = p.normal_strength / 2.20;
                        let fy = if p.normal_flip_y { -1.0f32 } else { 1.0f32 };
                        for i in 0..count {
                            let n = nn_n[i];
                            let nx = n[0] * scale;
                            let ny = n[1] * fy * scale;
                            let nz = n[2].max(1e-4);
                            let len = (nx * nx + ny * ny + nz * nz).sqrt();
                            out.normal[i] = if len > 1e-8 && len.is_finite() {
                                [nx / len, ny / len, nz / len]
                            } else {
                                [0.0, 0.0, 1.0]
                            };
                        }
                        normal_handled = true;
                    } else {
                        effective_from_height_kernel = Some(NormalFilterKernel::Scharr);
                    }
                }
                NormalAlgorithm::MultiScale => {
                    compute_multiscale_normals(
                        &out.height_map[..count],
                        width,
                        height,
                        &p,
                        &opt,
                        &mut out.normal[..count],
                    );
                    normal_handled = true;
                }
                NormalAlgorithm::FromHeight(alg_kernel) => {
                    let kernel = opt.normal_kernel_override.unwrap_or_else(|| {
                        if alg_kernel != NormalFilterKernel::Scharr {
                            alg_kernel
                        } else {
                            match p.normal_kernel {
                                NormalKernel::Scharr => NormalFilterKernel::Scharr,
                                NormalKernel::Sobel => NormalFilterKernel::Sobel,
                            }
                        }
                    });
                    effective_from_height_kernel = Some(kernel);
                }
            }
        }

        let need_pass2_normal = mask.normal && !normal_handled;
        if need_pass2_normal || mask.ao {
            let kernel = effective_from_height_kernel.unwrap_or(NormalFilterKernel::Scharr);
            let (k_side, k_center, norm_div) = match kernel {
                NormalFilterKernel::Scharr => (3.0f32, 10.0f32, 16.0f32),
                NormalFilterKernel::Sobel => (1.0f32, 2.0f32, 4.0f32),
                NormalFilterKernel::Prewitt => (1.0f32, 1.0f32, 3.0f32),
            };
            let pass2_cfg = Pass2Params {
                k_side,
                k_center,
                norm_div,
                normal_strength: p.normal_strength,
                flip_y: if p.normal_flip_y { -1.0f32 } else { 1.0f32 },
                detail_str: opt.normal_detail_strength,
                detail_rad: opt.normal_detail_radius as isize,
                ao_rad: opt.ao_radius as isize,
                ao_pow: opt.ao_power,
                ao_intensity: p.ao_intensity,
                ao_bias: p.ao_bias,
                fast_ao: opt.ao_radius <= 1 && (opt.ao_power - 1.0).abs() < 1e-6,
                seamless: p.seamless,
            };

            let threads = pbr_thread_count(count, h_u);
            let n_slice = if need_pass2_normal {
                Some(&mut out.normal[..count])
            } else {
                None
            };
            let ao_slice = if mask.ao {
                Some(&mut out.ao[..count])
            } else {
                None
            };

            if threads <= 1 {
                run_pass2_rows(
                    &out.height_map[..count],
                    w_u,
                    h_u,
                    0,
                    h_u,
                    n_slice,
                    ao_slice,
                    &pass2_cfg,
                );
            } else {
                let rows_per_thread = h_u.div_ceil(threads);
                let height_ref = &out.height_map[..count];
                let cfg_ref = &pass2_cfg;
                std::thread::scope(|scope| {
                    let mut n_rem = n_slice;
                    let mut ao_rem = ao_slice;
                    let mut y = 0usize;
                    while y < h_u {
                        let y_end = (y + rows_per_thread).min(h_u);
                        let chunk_px = (y_end - y) * w_u;
                        let n_head = take_opt_slice(&mut n_rem, chunk_px);
                        let ao_head = take_opt_slice(&mut ao_rem, chunk_px);
                        let ys = y;
                        y = y_end;
                        scope.spawn(move || {
                            run_pass2_rows(
                                height_ref, w_u, h_u, ys, y_end, n_head, ao_head, cfg_ref,
                            );
                        });
                    }
                });
            }
        }
    }

    // Post-filter Normal and AO maps before roughness slope/cavity/curvature modulation & diffuse AO bake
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

    // Optional Curvature computation (zero cost when disabled)
    let curvature = if mask.normal
        && opt.curvature_strength > 1e-6
        && ((mask.roughness && opt.curvature_roughness_influence.abs() > 1e-6)
            || (mask.diffuse && opt.curvature_diffuse_influence.abs() > 1e-6))
    {
        Some(compute_curvature_map_ex(
            &out.normal,
            width,
            height,
            opt.curvature_strength,
            p.seamless,
            p.normal_flip_y,
        ))
    } else {
        None
    };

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

    // Optional curvature roughness modulation (edge wear / cavity roughness)
    if mask.roughness {
        if let Some(ref curv) = curvature {
            if opt.curvature_roughness_influence.abs() > 1e-6 {
                for i in 0..count {
                    let signed_curv = (curv[i] - 0.5) * 2.0;
                    let r = out.roughness[i]
                        + signed_curv * opt.curvature_roughness_influence * 0.5;
                    out.roughness[i] = r.clamp(opt.roughness_min, opt.roughness_max);
                }
            }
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

    // Optional curvature diffuse tinting (preserving alpha)
    if mask.diffuse {
        if let Some(ref curv) = curvature {
            if opt.curvature_diffuse_influence.abs() > 1e-6 {
                for i in 0..count {
                    let signed_curv = (curv[i] - 0.5) * 2.0;
                    let tint_scale =
                        (1.0 + signed_curv * opt.curvature_diffuse_influence * 0.35)
                            .clamp(0.2, 2.0);
                    let p4 = i * 4;
                    out.diffuse[p4] =
                        ((out.diffuse[p4] as f32 * tint_scale).clamp(0.0, 255.0)).round() as u8;
                    out.diffuse[p4 + 1] = ((out.diffuse[p4 + 1] as f32 * tint_scale)
                        .clamp(0.0, 255.0))
                    .round() as u8;
                    out.diffuse[p4 + 2] = ((out.diffuse[p4 + 2] as f32 * tint_scale)
                        .clamp(0.0, 255.0))
                    .round() as u8;
                }
            }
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
    derive_pbr_maps_with_context_into(
        diffuse_rgba,
        width,
        height,
        params,
        options,
        mask,
        rules,
        None,
        out,
    );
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
