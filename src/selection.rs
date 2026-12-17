//! 2D rectangular selection, clipboard, and pixel transform operations.

use crate::math::{clamp, lerp};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SelectionRect {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

impl SelectionRect {
    /// Builds a `SelectionRect` spanning the inclusive pixel endpoints `p0` and `p1`,
    /// clamped to `[0..canvas_w, 0..canvas_h]`. Returns `None` if the canvas is empty
    /// or the rectangle does not intersect the canvas.
    pub fn from_points_clamped(
        p0: [i32; 2],
        p1: [i32; 2],
        canvas_w: u32,
        canvas_h: u32,
    ) -> Option<Self> {
        if canvas_w == 0 || canvas_h == 0 {
            return None;
        }
        let max_cx = (canvas_w as i64) - 1;
        let max_cy = (canvas_h as i64) - 1;

        let min_x = (p0[0] as i64).min(p1[0] as i64);
        let max_x = (p0[0] as i64).max(p1[0] as i64);
        let min_y = (p0[1] as i64).min(p1[1] as i64);
        let max_y = (p0[1] as i64).max(p1[1] as i64);

        let cx0 = min_x.max(0);
        let cx1 = max_x.min(max_cx);
        let cy0 = min_y.max(0);
        let cy1 = max_y.min(max_cy);

        if cx0 > cx1 || cy0 > cy1 {
            return None;
        }

        Some(Self {
            x: cx0 as u32,
            y: cy0 as u32,
            w: (cx1 - cx0 + 1) as u32,
            h: (cy1 - cy0 + 1) as u32,
        })
    }

    /// Returns a `SelectionRect` covering the full canvas, or `None` if either dimension is zero.
    pub fn full_canvas(canvas_w: u32, canvas_h: u32) -> Option<Self> {
        if canvas_w == 0 || canvas_h == 0 {
            return None;
        }
        Some(Self {
            x: 0,
            y: 0,
            w: canvas_w,
            h: canvas_h,
        })
    }

    /// Clamps this selection rectangle to `[0..canvas_w, 0..canvas_h]`, returning `None`
    /// if the selection is empty or lies completely outside the canvas.
    pub fn clamped_to_canvas(self, canvas_w: u32, canvas_h: u32) -> Option<Self> {
        if canvas_w == 0 || canvas_h == 0 || self.w == 0 || self.h == 0 {
            return None;
        }
        if self.x >= canvas_w || self.y >= canvas_h {
            return None;
        }
        let w = self.w.min(canvas_w - self.x);
        let h = self.h.min(canvas_h - self.y);
        if w == 0 || h == 0 {
            None
        } else {
            Some(Self {
                x: self.x,
                y: self.y,
                w,
                h,
            })
        }
    }

    #[inline]
    pub fn to_dirty_rect(self) -> [u32; 4] {
        [self.x, self.y, self.w, self.h]
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClipboardBuffer {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

#[inline]
fn validate_buffer_len<const BPP: usize>(
    buf_len: usize,
    canvas_w: u32,
    canvas_h: u32,
) -> Option<usize> {
    if canvas_w == 0 || canvas_h == 0 {
        return None;
    }
    let expected = (canvas_w as usize)
        .checked_mul(canvas_h as usize)?
        .checked_mul(BPP)?;
    if buf_len < expected {
        return None;
    }
    Some(expected)
}

#[inline]
fn union_dirty(a: [u32; 4], b: [u32; 4]) -> [u32; 4] {
    let x0 = a[0].min(b[0]);
    let y0 = a[1].min(b[1]);
    let x1 = a[0].saturating_add(a[2]).max(b[0].saturating_add(b[2]));
    let y1 = a[1].saturating_add(a[3]).max(b[1].saturating_add(b[3]));
    [x0, y0, x1 - x0, y1 - y0]
}

fn copy_region_bytes<const BPP: usize>(
    buf: &[u8],
    canvas_w: u32,
    canvas_h: u32,
    sel: SelectionRect,
) -> Option<(SelectionRect, Vec<u8>)> {
    validate_buffer_len::<BPP>(buf.len(), canvas_w, canvas_h)?;
    let r = sel.clamped_to_canvas(canvas_w, canvas_h)?;
    let row_bytes = (r.w as usize).checked_mul(BPP)?;
    let total_bytes = row_bytes.checked_mul(r.h as usize)?;
    let mut out = vec![0u8; total_bytes];
    let stride = (canvas_w as usize) * BPP;
    let x_off = (r.x as usize) * BPP;
    for row in 0..r.h as usize {
        let src_start = (r.y as usize + row) * stride + x_off;
        let dst_start = row * row_bytes;
        out[dst_start..dst_start + row_bytes].copy_from_slice(&buf[src_start..src_start + row_bytes]);
    }
    Some((r, out))
}

fn clear_region_bytes<const BPP: usize>(buf: &mut [u8], canvas_w: u32, r: SelectionRect) {
    let stride = (canvas_w as usize) * BPP;
    let row_bytes = (r.w as usize) * BPP;
    let x_off = (r.x as usize) * BPP;
    for row in 0..r.h as usize {
        let start = (r.y as usize + row) * stride + x_off;
        buf[start..start + row_bytes].fill(0);
    }
}

fn nudge_region_bytes<const BPP: usize>(
    buf: &mut [u8],
    canvas_w: u32,
    canvas_h: u32,
    sel: SelectionRect,
    dx: i32,
    dy: i32,
    seamless: bool,
) -> (Option<SelectionRect>, Option<[u32; 4]>) {
    if validate_buffer_len::<BPP>(buf.len(), canvas_w, canvas_h).is_none() {
        return (None, None);
    }
    let Some(r) = sel.clamped_to_canvas(canvas_w, canvas_h) else {
        return (None, None);
    };
    if dx == 0 && dy == 0 {
        return (Some(r), None);
    }

    let Some((_, extracted)) = copy_region_bytes::<BPP>(buf, canvas_w, canvas_h, r) else {
        return (None, None);
    };
    clear_region_bytes::<BPP>(buf, canvas_w, r);

    let cw_i = canvas_w as i64;
    let ch_i = canvas_h as i64;
    let mut min_x = r.x;
    let mut min_y = r.y;
    let mut max_x = r.x + r.w - 1;
    let mut max_y = r.y + r.h - 1;

    for sy in 0..r.h {
        let ty_raw = (r.y as i64) + (sy as i64) + (dy as i64);
        let py = if seamless {
            ty_raw.rem_euclid(ch_i) as u32
        } else {
            if ty_raw < 0 || ty_raw >= ch_i {
                continue;
            }
            ty_raw as u32
        };

        for sx in 0..r.w {
            let tx_raw = (r.x as i64) + (sx as i64) + (dx as i64);
            let px = if seamless {
                tx_raw.rem_euclid(cw_i) as u32
            } else {
                if tx_raw < 0 || tx_raw >= cw_i {
                    continue;
                }
                tx_raw as u32
            };

            let src_idx = ((sy as usize) * (r.w as usize) + (sx as usize)) * BPP;
            let dst_idx = ((py as usize) * (canvas_w as usize) + (px as usize)) * BPP;
            buf[dst_idx..dst_idx + BPP].copy_from_slice(&extracted[src_idx..src_idx + BPP]);

            min_x = min_x.min(px);
            min_y = min_y.min(py);
            max_x = max_x.max(px);
            max_y = max_y.max(py);
        }
    }

    let updated_sel = if seamless {
        let nx = ((r.x as i64) + (dx as i64)).rem_euclid(cw_i) as u32;
        let ny = ((r.y as i64) + (dy as i64)).rem_euclid(ch_i) as u32;
        Some(SelectionRect {
            x: nx,
            y: ny,
            w: r.w.min(canvas_w - nx),
            h: r.h.min(canvas_h - ny),
        })
    } else {
        let x0 = (r.x as i64) + (dx as i64);
        let y0 = (r.y as i64) + (dy as i64);
        let x1 = x0 + (r.w as i64) - 1;
        let y1 = y0 + (r.h as i64) - 1;
        let cx0 = x0.max(0);
        let cx1 = x1.min(cw_i - 1);
        let cy0 = y0.max(0);
        let cy1 = y1.min(ch_i - 1);
        if cx0 > cx1 || cy0 > cy1 {
            None
        } else {
            Some(SelectionRect {
                x: cx0 as u32,
                y: cy0 as u32,
                w: (cx1 - cx0 + 1) as u32,
                h: (cy1 - cy0 + 1) as u32,
            })
        }
    };

    let dirty = [min_x, min_y, max_x - min_x + 1, max_y - min_y + 1];
    (updated_sel, Some(dirty))
}

fn flip_region_h_bytes<const BPP: usize>(
    buf: &mut [u8],
    canvas_w: u32,
    canvas_h: u32,
    region: SelectionRect,
) -> Option<[u32; 4]> {
    validate_buffer_len::<BPP>(buf.len(), canvas_w, canvas_h)?;
    let r = region.clamped_to_canvas(canvas_w, canvas_h)?;
    let stride = (canvas_w as usize) * BPP;
    for row in 0..r.h as usize {
        let y_off = (r.y as usize + row) * stride;
        for col in 0..(r.w as usize) / 2 {
            let left = y_off + (r.x as usize + col) * BPP;
            let right = y_off + (r.x as usize + r.w as usize - 1 - col) * BPP;
            for c in 0..BPP {
                buf.swap(left + c, right + c);
            }
        }
    }
    Some(r.to_dirty_rect())
}

fn flip_region_v_bytes<const BPP: usize>(
    buf: &mut [u8],
    canvas_w: u32,
    canvas_h: u32,
    region: SelectionRect,
) -> Option<[u32; 4]> {
    validate_buffer_len::<BPP>(buf.len(), canvas_w, canvas_h)?;
    let r = region.clamped_to_canvas(canvas_w, canvas_h)?;
    let stride = (canvas_w as usize) * BPP;
    for row in 0..(r.h as usize) / 2 {
        let top_y = (r.y as usize + row) * stride;
        let bot_y = (r.y as usize + r.h as usize - 1 - row) * stride;
        for col in 0..r.w as usize {
            let a = top_y + (r.x as usize + col) * BPP;
            let b = bot_y + (r.x as usize + col) * BPP;
            for c in 0..BPP {
                buf.swap(a + c, b + c);
            }
        }
    }
    Some(r.to_dirty_rect())
}

fn rotate_region_90_bytes<const BPP: usize>(
    buf: &mut [u8],
    canvas_w: u32,
    canvas_h: u32,
    region: SelectionRect,
    cw: bool,
) -> (SelectionRect, Option<[u32; 4]>) {
    if validate_buffer_len::<BPP>(buf.len(), canvas_w, canvas_h).is_none() {
        return (region, None);
    }
    let Some(r) = region.clamped_to_canvas(canvas_w, canvas_h) else {
        return (region, None);
    };
    let Some((_, extracted)) = copy_region_bytes::<BPP>(buf, canvas_w, canvas_h, r) else {
        return (region, None);
    };

    clear_region_bytes::<BPP>(buf, canvas_w, r);

    let rot_w = r.h;
    let rot_h = r.w;
    let (new_x, new_w) = if rot_w <= canvas_w {
        (r.x.min(canvas_w - rot_w), rot_w)
    } else {
        (0, canvas_w)
    };
    let (new_y, new_h) = if rot_h <= canvas_h {
        (r.y.min(canvas_h - rot_h), rot_h)
    } else {
        (0, canvas_h)
    };

    for sy in 0..r.h {
        for sx in 0..r.w {
            let (dx, dy) = if cw {
                (r.h - 1 - sy, sx)
            } else {
                (sy, r.w - 1 - sx)
            };
            if dx < new_w && dy < new_h {
                let src_idx = ((sy as usize) * (r.w as usize) + (sx as usize)) * BPP;
                let dst_idx = (((new_y + dy) as usize) * (canvas_w as usize) + ((new_x + dx) as usize)) * BPP;
                buf[dst_idx..dst_idx + BPP].copy_from_slice(&extracted[src_idx..src_idx + BPP]);
            }
        }
    }

    let new_rect = SelectionRect {
        x: new_x,
        y: new_y,
        w: new_w,
        h: new_h,
    };
    let dirty = union_dirty(r.to_dirty_rect(), new_rect.to_dirty_rect());
    (new_rect, Some(dirty))
}

/// Copies the selected rectangle from an RGBA8 canvas into a `ClipboardBuffer`.
pub fn copy_selection(
    rgba: &[u8],
    canvas_w: u32,
    canvas_h: u32,
    sel: SelectionRect,
) -> Option<ClipboardBuffer> {
    let (r, pixels) = copy_region_bytes::<4>(rgba, canvas_w, canvas_h, sel)?;
    Some(ClipboardBuffer {
        width: r.w,
        height: r.h,
        rgba: pixels,
    })
}

/// Composites `clip` onto `rgba` at `(dest_x, dest_y)` using straight RGBA alpha-over.
/// Respects `seamless` wrapping and `lock_alpha`, returning the dirty rect `[x, y, w, h]`.
#[allow(clippy::too_many_arguments)]
pub fn paste_clipboard_into(
    rgba: &mut [u8],
    canvas_w: u32,
    canvas_h: u32,
    clip: &ClipboardBuffer,
    dest_x: i32,
    dest_y: i32,
    seamless: bool,
    lock_alpha: bool,
) -> Option<[u32; 4]> {
    validate_buffer_len::<4>(rgba.len(), canvas_w, canvas_h)?;
    validate_buffer_len::<4>(clip.rgba.len(), clip.width, clip.height)?;

    let cw_i = canvas_w as i64;
    let ch_i = canvas_h as i64;
    let mut min_x = u32::MAX;
    let mut min_y = u32::MAX;
    let mut max_x = 0u32;
    let mut max_y = 0u32;
    let mut mutated = false;

    for sy in 0..clip.height {
        let ty_raw = (dest_y as i64) + (sy as i64);
        let py = if seamless {
            ty_raw.rem_euclid(ch_i) as u32
        } else {
            if ty_raw < 0 || ty_raw >= ch_i {
                continue;
            }
            ty_raw as u32
        };

        for sx in 0..clip.width {
            let tx_raw = (dest_x as i64) + (sx as i64);
            let px = if seamless {
                tx_raw.rem_euclid(cw_i) as u32
            } else {
                if tx_raw < 0 || tx_raw >= cw_i {
                    continue;
                }
                tx_raw as u32
            };

            let sp = ((sy as usize) * (clip.width as usize) + (sx as usize)) * 4;
            let src = [
                clip.rgba[sp],
                clip.rgba[sp + 1],
                clip.rgba[sp + 2],
                clip.rgba[sp + 3],
            ];
            if src[3] == 0 {
                continue;
            }

            let dp = ((py as usize) * (canvas_w as usize) + (px as usize)) * 4;
            if lock_alpha {
                if rgba[dp + 3] == 0 {
                    continue;
                }
                let src_a = src[3] as f32 / 255.0;
                for c in 0..3 {
                    let dst_c = rgba[dp + c] as f32 / 255.0;
                    let src_c = src[c] as f32 / 255.0;
                    rgba[dp + c] = (clamp(lerp(dst_c, src_c, src_a), 0.0, 1.0) * 255.0).round() as u8;
                }
            } else if src[3] == 255 {
                rgba[dp..dp + 4].copy_from_slice(&src);
            } else {
                let src_a = src[3] as f32 / 255.0;
                let dst_a = rgba[dp + 3] as f32 / 255.0;
                let out_a = src_a + dst_a * (1.0 - src_a);
                if out_a > 1e-6 {
                    let inv = 1.0 - src_a;
                    for c in 0..3 {
                        let dst_c = rgba[dp + c] as f32 / 255.0;
                        let src_c = src[c] as f32 / 255.0;
                        let out_c = (src_c * src_a + dst_c * dst_a * inv) / out_a;
                        rgba[dp + c] = (clamp(out_c, 0.0, 1.0) * 255.0).round() as u8;
                    }
                    rgba[dp + 3] = (clamp(out_a, 0.0, 1.0) * 255.0).round() as u8;
                }
            }

            min_x = min_x.min(px);
            min_y = min_y.min(py);
            max_x = max_x.max(px);
            max_y = max_y.max(py);
            mutated = true;
        }
    }

    if mutated {
        Some([min_x, min_y, max_x - min_x + 1, max_y - min_y + 1])
    } else {
        None
    }
}

/// Moves the pixels inside `sel` by `(dx, dy)` in an RGBA8 buffer, clearing vacated
/// source pixels to `[0, 0, 0, 0]`, wrapping across borders if `seamless`, or clipping
/// if `!seamless`. Returns `(updated_selection_rect, union_dirty_rect)`.
pub fn nudge_selection_pixels(
    rgba: &mut [u8],
    canvas_w: u32,
    canvas_h: u32,
    sel: SelectionRect,
    dx: i32,
    dy: i32,
    seamless: bool,
) -> (Option<SelectionRect>, Option<[u32; 4]>) {
    nudge_region_bytes::<4>(rgba, canvas_w, canvas_h, sel, dx, dy, seamless)
}

/// Flips the pixels within `region` horizontally in-place.
pub fn flip_region_horizontal(
    rgba: &mut [u8],
    canvas_w: u32,
    canvas_h: u32,
    region: SelectionRect,
) -> Option<[u32; 4]> {
    flip_region_h_bytes::<4>(rgba, canvas_w, canvas_h, region)
}

/// Flips the pixels within `region` vertically in-place.
pub fn flip_region_vertical(
    rgba: &mut [u8],
    canvas_w: u32,
    canvas_h: u32,
    region: SelectionRect,
) -> Option<[u32; 4]> {
    flip_region_v_bytes::<4>(rgba, canvas_w, canvas_h, region)
}

/// Rotates `region` 90 degrees clockwise in-place, anchoring at `(region.x, region.y)`
/// clamped so rotated dimensions `(region.h, region.w)` fit within the canvas (or clipped
/// cleanly if a rotated dimension exceeds the canvas). Vacated source pixels inside
/// `region` are cleared to `[0, 0, 0, 0]`.
pub fn rotate_region_90_cw(
    rgba: &mut [u8],
    canvas_w: u32,
    canvas_h: u32,
    region: SelectionRect,
) -> (SelectionRect, Option<[u32; 4]>) {
    rotate_region_90_bytes::<4>(rgba, canvas_w, canvas_h, region, true)
}

/// Rotates `region` 90 degrees counter-clockwise in-place, anchoring at `(region.x, region.y)`
/// clamped so rotated dimensions `(region.h, region.w)` fit within the canvas (or clipped
/// cleanly if a rotated dimension exceeds the canvas). Vacated source pixels inside
/// `region` are cleared to `[0, 0, 0, 0]`.
pub fn rotate_region_90_ccw(
    rgba: &mut [u8],
    canvas_w: u32,
    canvas_h: u32,
    region: SelectionRect,
) -> (SelectionRect, Option<[u32; 4]>) {
    rotate_region_90_bytes::<4>(rgba, canvas_w, canvas_h, region, false)
}

/// Copies a grayscale 1-byte-per-pixel mask region into an opaque grayscale `ClipboardBuffer`.
pub fn copy_mask_selection(
    mask: &[u8],
    canvas_w: u32,
    canvas_h: u32,
    sel: SelectionRect,
) -> Option<ClipboardBuffer> {
    let (r, bytes) = copy_region_bytes::<1>(mask, canvas_w, canvas_h, sel)?;
    let mut rgba = Vec::with_capacity(bytes.len() * 4);
    for v in bytes {
        rgba.extend_from_slice(&[v, v, v, 255]);
    }
    Some(ClipboardBuffer {
        width: r.w,
        height: r.h,
        rgba,
    })
}

/// Pastes a `ClipboardBuffer` into a grayscale 1-byte-per-pixel mask buffer using BT.601 luminance
/// blended by source alpha.
pub fn paste_clipboard_into_mask(
    mask: &mut [u8],
    canvas_w: u32,
    canvas_h: u32,
    clip: &ClipboardBuffer,
    dest_x: i32,
    dest_y: i32,
    seamless: bool,
) -> Option<[u32; 4]> {
    validate_buffer_len::<1>(mask.len(), canvas_w, canvas_h)?;
    validate_buffer_len::<4>(clip.rgba.len(), clip.width, clip.height)?;

    let cw_i = canvas_w as i64;
    let ch_i = canvas_h as i64;
    let mut min_x = u32::MAX;
    let mut min_y = u32::MAX;
    let mut max_x = 0u32;
    let mut max_y = 0u32;
    let mut mutated = false;

    for sy in 0..clip.height {
        let ty_raw = (dest_y as i64) + (sy as i64);
        let py = if seamless {
            ty_raw.rem_euclid(ch_i) as u32
        } else {
            if ty_raw < 0 || ty_raw >= ch_i {
                continue;
            }
            ty_raw as u32
        };

        for sx in 0..clip.width {
            let tx_raw = (dest_x as i64) + (sx as i64);
            let px = if seamless {
                tx_raw.rem_euclid(cw_i) as u32
            } else {
                if tx_raw < 0 || tx_raw >= cw_i {
                    continue;
                }
                tx_raw as u32
            };

            let sp = ((sy as usize) * (clip.width as usize) + (sx as usize)) * 4;
            let a = clip.rgba[sp + 3];
            if a == 0 {
                continue;
            }
            let r = clip.rgba[sp];
            let g = clip.rgba[sp + 1];
            let b = clip.rgba[sp + 2];
            let idx = (py as usize) * (canvas_w as usize) + (px as usize);

            if a == 255 && r == g && g == b {
                mask[idx] = r;
            } else {
                let luma = 0.299 * (r as f32) + 0.587 * (g as f32) + 0.114 * (b as f32);
                let src_a = a as f32 / 255.0;
                mask[idx] = clamp(lerp(mask[idx] as f32, luma, src_a), 0.0, 255.0).round() as u8;
            }

            min_x = min_x.min(px);
            min_y = min_y.min(py);
            max_x = max_x.max(px);
            max_y = max_y.max(py);
            mutated = true;
        }
    }

    if mutated {
        Some([min_x, min_y, max_x - min_x + 1, max_y - min_y + 1])
    } else {
        None
    }
}

/// Nudges pixels inside `sel` in a grayscale mask buffer, clearing vacated pixels to `0`.
pub fn nudge_mask_pixels(
    mask: &mut [u8],
    canvas_w: u32,
    canvas_h: u32,
    sel: SelectionRect,
    dx: i32,
    dy: i32,
    seamless: bool,
) -> (Option<SelectionRect>, Option<[u32; 4]>) {
    nudge_region_bytes::<1>(mask, canvas_w, canvas_h, sel, dx, dy, seamless)
}

/// Flips a grayscale mask region horizontally in-place.
pub fn flip_mask_horizontal(
    mask: &mut [u8],
    canvas_w: u32,
    canvas_h: u32,
    region: SelectionRect,
) -> Option<[u32; 4]> {
    flip_region_h_bytes::<1>(mask, canvas_w, canvas_h, region)
}

/// Flips a grayscale mask region vertically in-place.
pub fn flip_mask_vertical(
    mask: &mut [u8],
    canvas_w: u32,
    canvas_h: u32,
    region: SelectionRect,
) -> Option<[u32; 4]> {
    flip_region_v_bytes::<1>(mask, canvas_w, canvas_h, region)
}

/// Rotates a grayscale mask region 90 degrees clockwise in-place.
pub fn rotate_mask_90_cw(
    mask: &mut [u8],
    canvas_w: u32,
    canvas_h: u32,
    region: SelectionRect,
) -> (SelectionRect, Option<[u32; 4]>) {
    rotate_region_90_bytes::<1>(mask, canvas_w, canvas_h, region, true)
}

/// Rotates a grayscale mask region 90 degrees counter-clockwise in-place.
pub fn rotate_mask_90_ccw(
    mask: &mut [u8],
    canvas_w: u32,
    canvas_h: u32,
    region: SelectionRect,
) -> (SelectionRect, Option<[u32; 4]>) {
    rotate_region_90_bytes::<1>(mask, canvas_w, canvas_h, region, false)
}
