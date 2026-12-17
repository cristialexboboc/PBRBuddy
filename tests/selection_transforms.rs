use pbrbuddy::selection::{
    copy_mask_selection, copy_selection, flip_mask_horizontal, flip_mask_vertical,
    flip_region_horizontal, flip_region_vertical, nudge_mask_pixels, nudge_selection_pixels,
    paste_clipboard_into, paste_clipboard_into_mask, rotate_mask_90_ccw, rotate_mask_90_cw,
    rotate_region_90_ccw, rotate_region_90_cw, ClipboardBuffer, SelectionRect,
};

fn make_patterned_rgba(w: u32, h: u32) -> Vec<u8> {
    let mut buf = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let p = ((y * w + x) * 4) as usize;
            buf[p] = ((x * 29 + y * 7 + 13) % 256) as u8;
            buf[p + 1] = ((x * 11 + y * 37 + 41) % 256) as u8;
            buf[p + 2] = ((x * 53 + y * 19 + 97) % 256) as u8;
            buf[p + 3] = 255;
        }
    }
    buf
}

fn px(buf: &[u8], w: u32, x: u32, y: u32) -> [u8; 4] {
    let p = ((y * w + x) * 4) as usize;
    [buf[p], buf[p + 1], buf[p + 2], buf[p + 3]]
}

fn set_px(buf: &mut [u8], w: u32, x: u32, y: u32, rgba: [u8; 4]) {
    let p = ((y * w + x) * 4) as usize;
    buf[p..p + 4].copy_from_slice(&rgba);
}

#[test]
fn selection_rect_clamping_and_full_canvas() {
    assert_eq!(SelectionRect::full_canvas(0, 8), None);
    assert_eq!(SelectionRect::full_canvas(8, 0), None);
    assert_eq!(
        SelectionRect::full_canvas(8, 6),
        Some(SelectionRect {
            x: 0,
            y: 0,
            w: 8,
            h: 6
        })
    );

    // Reversed endpoints and single pixel.
    assert_eq!(
        SelectionRect::from_points_clamped([5, 4], [2, 1], 8, 8),
        Some(SelectionRect {
            x: 2,
            y: 1,
            w: 4,
            h: 4
        })
    );
    assert_eq!(
        SelectionRect::from_points_clamped([3, 3], [3, 3], 8, 8),
        Some(SelectionRect {
            x: 3,
            y: 3,
            w: 1,
            h: 1
        })
    );

    // Partial out-of-bounds clamping.
    assert_eq!(
        SelectionRect::from_points_clamped([-4, -2], [2, 1], 8, 6),
        Some(SelectionRect {
            x: 0,
            y: 0,
            w: 3,
            h: 2
        })
    );
    assert_eq!(
        SelectionRect::from_points_clamped([5, 4], [20, 20], 8, 6),
        Some(SelectionRect {
            x: 5,
            y: 4,
            w: 3,
            h: 2
        })
    );

    // Completely out-of-bounds or zero-sized canvas.
    assert_eq!(
        SelectionRect::from_points_clamped([-5, -5], [-1, -1], 8, 8),
        None
    );
    assert_eq!(
        SelectionRect::from_points_clamped([8, 2], [12, 5], 8, 8),
        None
    );
    assert_eq!(
        SelectionRect::from_points_clamped([0, 0], [2, 2], 0, 8),
        None
    );
}

#[test]
fn copy_paste_roundtrip_and_alpha_over() {
    let src = make_patterned_rgba(8, 8);
    let sel = SelectionRect {
        x: 2,
        y: 1,
        w: 3,
        h: 4,
    };
    let clip = copy_selection(&src, 8, 8, sel).expect("copy should succeed");
    assert_eq!(clip.width, 3);
    assert_eq!(clip.height, 4);
    assert_eq!(clip.rgba.len(), 3 * 4 * 4);

    let mut dst = vec![0u8; 8 * 8 * 4];
    let dirty = paste_clipboard_into(&mut dst, 8, 8, &clip, 4, 2, false, false);
    assert_eq!(dirty, Some([4, 2, 3, 4]));
    for sy in 0..4 {
        for sx in 0..3 {
            assert_eq!(px(&dst, 8, 4 + sx, 2 + sy), px(&src, 8, 2 + sx, 1 + sy));
        }
    }

    // Semi-transparent alpha-over composite.
    let mut base = vec![0u8; 2 * 2 * 4];
    set_px(&mut base, 2, 0, 0, [0, 0, 200, 255]);
    let semi_clip = ClipboardBuffer {
        width: 1,
        height: 1,
        rgba: vec![200, 0, 0, 128],
    };
    let dirty_semi = paste_clipboard_into(&mut base, 2, 2, &semi_clip, 0, 0, false, false);
    assert_eq!(dirty_semi, Some([0, 0, 1, 1]));
    let blended = px(&base, 2, 0, 0);
    assert!((blended[0] as i32 - 100).abs() <= 1);
    assert_eq!(blended[1], 0);
    assert!((blended[2] as i32 - 100).abs() <= 1);
    assert_eq!(blended[3], 255);
}

#[test]
fn paste_partial_oob_clamping_and_seamless_wrap() {
    let clip = ClipboardBuffer {
        width: 3,
        height: 2,
        rgba: vec![
            10, 20, 30, 255, 40, 50, 60, 255, 70, 80, 90, 255, // row 0
            110, 120, 130, 255, 140, 150, 160, 255, 170, 180, 190, 255, // row 1
        ],
    };

    // Partial out-of-bounds without seamless: clips cleanly.
    let mut non_seamless = vec![0u8; 4 * 4 * 4];
    let dirty = paste_clipboard_into(&mut non_seamless, 4, 4, &clip, -1, 3, false, false);
    assert_eq!(dirty, Some([0, 3, 2, 1]));
    assert_eq!(px(&non_seamless, 4, 0, 3), [40, 50, 60, 255]);
    assert_eq!(px(&non_seamless, 4, 1, 3), [70, 80, 90, 255]);
    assert_eq!(px(&non_seamless, 4, 2, 3), [0, 0, 0, 0]);

    // Completely out-of-bounds without seamless: returns None, untouched.
    let mut oob = vec![0u8; 4 * 4 * 4];
    assert_eq!(
        paste_clipboard_into(&mut oob, 4, 4, &clip, 10, 10, false, false),
        None
    );
    assert!(oob.iter().all(|&b| b == 0));

    // Seamless wrap around both axes.
    let mut seamless_buf = vec![0u8; 4 * 4 * 4];
    let dirty_wrap = paste_clipboard_into(&mut seamless_buf, 4, 4, &clip, -1, 3, true, false);
    assert_eq!(dirty_wrap, Some([0, 0, 4, 4]));
    assert_eq!(px(&seamless_buf, 4, 3, 3), [10, 20, 30, 255]);
    assert_eq!(px(&seamless_buf, 4, 0, 3), [40, 50, 60, 255]);
    assert_eq!(px(&seamless_buf, 4, 1, 3), [70, 80, 90, 255]);
    assert_eq!(px(&seamless_buf, 4, 3, 0), [110, 120, 130, 255]);
    assert_eq!(px(&seamless_buf, 4, 0, 0), [140, 150, 160, 255]);
    assert_eq!(px(&seamless_buf, 4, 1, 0), [170, 180, 190, 255]);
}

#[test]
fn paste_respects_lock_alpha() {
    let mut dst = vec![0u8; 2 * 2 * 4];
    set_px(&mut dst, 2, 0, 0, [10, 20, 30, 0]); // transparent: must stay untouched
    set_px(&mut dst, 2, 1, 0, [10, 20, 30, 120]); // semi-transparent: RGB updates, alpha stays 120

    let clip = ClipboardBuffer {
        width: 2,
        height: 1,
        rgba: vec![200, 100, 50, 255, 210, 120, 60, 255],
    };
    let dirty = paste_clipboard_into(&mut dst, 2, 2, &clip, 0, 0, false, true);
    assert_eq!(dirty, Some([1, 0, 1, 1]));
    assert_eq!(px(&dst, 2, 0, 0), [10, 20, 30, 0]);
    assert_eq!(px(&dst, 2, 1, 0), [210, 120, 60, 120]);
}

#[test]
fn nudge_clears_vacated_pixels_and_updates_selection() {
    let mut buf = vec![0u8; 6 * 6 * 4];
    set_px(&mut buf, 6, 1, 1, [10, 20, 30, 255]);
    set_px(&mut buf, 6, 2, 1, [40, 50, 60, 255]);
    set_px(&mut buf, 6, 1, 2, [70, 80, 90, 255]);
    set_px(&mut buf, 6, 2, 2, [100, 110, 120, 255]);
    // Outside selection pixel should remain untouched.
    set_px(&mut buf, 6, 5, 5, [255, 255, 255, 255]);

    let sel = SelectionRect {
        x: 1,
        y: 1,
        w: 2,
        h: 2,
    };

    // Zero delta is a clean no-op.
    let (same_sel, same_dirty) = nudge_selection_pixels(&mut buf, 6, 6, sel, 0, 0, false);
    assert_eq!(same_sel, Some(sel));
    assert_eq!(same_dirty, None);

    // Move (+2, +1) non-seamless.
    let (new_sel, dirty) = nudge_selection_pixels(&mut buf, 6, 6, sel, 2, 1, false);
    assert_eq!(
        new_sel,
        Some(SelectionRect {
            x: 3,
            y: 2,
            w: 2,
            h: 2
        })
    );
    assert_eq!(dirty, Some([1, 1, 4, 3]));
    // Vacated source pixels are cleared to [0,0,0,0].
    assert_eq!(px(&buf, 6, 1, 1), [0, 0, 0, 0]);
    assert_eq!(px(&buf, 6, 2, 1), [0, 0, 0, 0]);
    assert_eq!(px(&buf, 6, 1, 2), [0, 0, 0, 0]);
    assert_eq!(px(&buf, 6, 2, 2), [0, 0, 0, 0]);
    // Destination pixels match moved data.
    assert_eq!(px(&buf, 6, 3, 2), [10, 20, 30, 255]);
    assert_eq!(px(&buf, 6, 4, 2), [40, 50, 60, 255]);
    assert_eq!(px(&buf, 6, 3, 3), [70, 80, 90, 255]);
    assert_eq!(px(&buf, 6, 4, 3), [100, 110, 120, 255]);
    assert_eq!(px(&buf, 6, 5, 5), [255, 255, 255, 255]);

    // Nudge seamlessly across left border.
    let mut wrap_buf = vec![0u8; 4 * 4 * 4];
    set_px(&mut wrap_buf, 4, 0, 0, [11, 22, 33, 255]);
    set_px(&mut wrap_buf, 4, 1, 0, [44, 55, 66, 255]);
    let (wrapped_sel, _) = nudge_selection_pixels(
        &mut wrap_buf,
        4,
        4,
        SelectionRect {
            x: 0,
            y: 0,
            w: 2,
            h: 1,
        },
        -2,
        0,
        true,
    );
    assert_eq!(
        wrapped_sel,
        Some(SelectionRect {
            x: 2,
            y: 0,
            w: 2,
            h: 1
        })
    );
    assert_eq!(px(&wrap_buf, 4, 0, 0), [0, 0, 0, 0]);
    assert_eq!(px(&wrap_buf, 4, 1, 0), [0, 0, 0, 0]);
    assert_eq!(px(&wrap_buf, 4, 2, 0), [11, 22, 33, 255]);
    assert_eq!(px(&wrap_buf, 4, 3, 0), [44, 55, 66, 255]);

    // Nudge completely off-canvas without seamless -> selection becomes None, vacated cleared.
    let (oob_sel, oob_dirty) = nudge_selection_pixels(
        &mut wrap_buf,
        4,
        4,
        SelectionRect {
            x: 2,
            y: 0,
            w: 2,
            h: 1,
        },
        5,
        0,
        false,
    );
    assert_eq!(oob_sel, None);
    assert_eq!(oob_dirty, Some([2, 0, 2, 1]));
    assert_eq!(px(&wrap_buf, 4, 2, 0), [0, 0, 0, 0]);
    assert_eq!(px(&wrap_buf, 4, 3, 0), [0, 0, 0, 0]);
}

#[test]
fn flip_horizontal_and_vertical_roundtrip() {
    let orig = make_patterned_rgba(7, 6);
    let mut buf = orig.clone();
    let region = SelectionRect {
        x: 1,
        y: 1,
        w: 4,
        h: 3,
    };

    let d1 = flip_region_horizontal(&mut buf, 7, 6, region);
    assert_eq!(d1, Some([1, 1, 4, 3]));
    // Check flipped pixels inside region and untouched outside pixels.
    assert_eq!(px(&buf, 7, 1, 1), px(&orig, 7, 4, 1));
    assert_eq!(px(&buf, 7, 4, 1), px(&orig, 7, 1, 1));
    assert_eq!(px(&buf, 7, 0, 0), px(&orig, 7, 0, 0));

    let d2 = flip_region_horizontal(&mut buf, 7, 6, region);
    assert_eq!(d2, Some([1, 1, 4, 3]));
    assert_eq!(buf, orig);

    let dv1 = flip_region_vertical(&mut buf, 7, 6, region);
    assert_eq!(dv1, Some([1, 1, 4, 3]));
    assert_eq!(px(&buf, 7, 2, 1), px(&orig, 7, 2, 3));
    assert_eq!(px(&buf, 7, 2, 3), px(&orig, 7, 2, 1));
    assert_eq!(px(&buf, 7, 6, 5), px(&orig, 7, 6, 5));

    let dv2 = flip_region_vertical(&mut buf, 7, 6, region);
    assert_eq!(dv2, Some([1, 1, 4, 3]));
    assert_eq!(buf, orig);
}

#[test]
fn rotate_90_cw_ccw_identities_and_nonsquare_anchoring() {
    // 1. Square sub-region: 4x CW == identity, CW + CCW == identity.
    let orig = make_patterned_rgba(8, 8);
    let mut buf = orig.clone();
    let sq = SelectionRect {
        x: 2,
        y: 3,
        w: 3,
        h: 3,
    };

    let mut cur = sq;
    for _ in 0..4 {
        let (next, dirty) = rotate_region_90_cw(&mut buf, 8, 8, cur);
        assert_eq!(next, sq);
        assert_eq!(dirty, Some([2, 3, 3, 3]));
        cur = next;
    }
    assert_eq!(buf, orig);

    // 4x CCW == identity on full square canvas.
    let full = SelectionRect::full_canvas(8, 8).unwrap();
    let mut cur_full = full;
    for _ in 0..4 {
        let (next, dirty) = rotate_region_90_ccw(&mut buf, 8, 8, cur_full);
        assert_eq!(next, full);
        assert_eq!(dirty, Some([0, 0, 8, 8]));
        cur_full = next;
    }
    assert_eq!(buf, orig);

    // 2. Non-square region near right edge: anchor clamped, vacated cleared, CW + CCW == identity.
    let mut ns_buf = vec![0u8; 8 * 8 * 4];
    set_px(&mut ns_buf, 8, 5, 1, [1, 0, 0, 255]);
    set_px(&mut ns_buf, 8, 6, 1, [2, 0, 0, 255]);
    set_px(&mut ns_buf, 8, 5, 2, [3, 0, 0, 255]);
    set_px(&mut ns_buf, 8, 6, 2, [4, 0, 0, 255]);
    set_px(&mut ns_buf, 8, 5, 3, [5, 0, 0, 255]);
    set_px(&mut ns_buf, 8, 6, 3, [6, 0, 0, 255]);
    set_px(&mut ns_buf, 8, 5, 4, [7, 0, 0, 255]);
    set_px(&mut ns_buf, 8, 6, 4, [8, 0, 0, 255]);
    let ns_orig = ns_buf.clone();

    // Region at (5, 1, w=2, h=4) -> rotated dims (4, 2).
    // canvas_w = 8 -> anchor x clamped to 8 - 4 = 4, y stays 1 -> new_rect = (4, 1, 4, 2).
    let ns_sel = SelectionRect {
        x: 5,
        y: 1,
        w: 2,
        h: 4,
    };
    let (rot_rect, dirty_rot) = rotate_region_90_cw(&mut ns_buf, 8, 8, ns_sel);
    assert_eq!(
        rot_rect,
        SelectionRect {
            x: 4,
            y: 1,
            w: 4,
            h: 2
        }
    );
    assert_eq!(dirty_rot, Some([4, 1, 4, 4]));
    // Vacated rows (y=3, y=4) at x=5,6 must be cleared to [0,0,0,0].
    assert_eq!(px(&ns_buf, 8, 5, 3), [0, 0, 0, 0]);
    assert_eq!(px(&ns_buf, 8, 6, 4), [0, 0, 0, 0]);
    // Verify CW pixel placement:
    // (sx=0, sy=0)=[1] -> dx=3, dy=0 -> (7, 1)
    assert_eq!(px(&ns_buf, 8, 7, 1), [1, 0, 0, 255]);
    // (sx=0, sy=3)=[7] -> dx=0, dy=0 -> (4, 1)
    assert_eq!(px(&ns_buf, 8, 4, 1), [7, 0, 0, 255]);
    // (sx=1, sy=3)=[8] -> dx=0, dy=1 -> (4, 2)
    assert_eq!(px(&ns_buf, 8, 4, 2), [8, 0, 0, 255]);

    // Rotate CW + CCW on an interior non-square region (1, 1, 2, 4):
    // pixels inside r_int return identically, and vacated pixels in (3..5, 1..3) are cleared.
    let mut interior = make_patterned_rgba(8, 8);
    let interior_orig = interior.clone();
    let r_int = SelectionRect {
        x: 1,
        y: 1,
        w: 2,
        h: 4,
    };
    let (r_cw, _) = rotate_region_90_cw(&mut interior, 8, 8, r_int);
    assert_eq!(
        r_cw,
        SelectionRect {
            x: 1,
            y: 1,
            w: 4,
            h: 2
        }
    );
    let (r_back, _) = rotate_region_90_ccw(&mut interior, 8, 8, r_cw);
    assert_eq!(r_back, r_int);
    for sy in r_int.y..r_int.y + r_int.h {
        for sx in r_int.x..r_int.x + r_int.w {
            assert_eq!(px(&interior, 8, sx, sy), px(&interior_orig, 8, sx, sy));
        }
    }
    assert_eq!(px(&interior, 8, 3, 1), [0, 0, 0, 0]);
    assert_eq!(px(&interior, 8, 4, 2), [0, 0, 0, 0]);

    // 3. Oversized rotated dims (region.w > canvas_h) clip cleanly without panic.
    let mut wide_buf = make_patterned_rgba(8, 4);
    let wide_sel = SelectionRect {
        x: 0,
        y: 0,
        w: 8,
        h: 2,
    };
    let (clipped_rect, dirty_clip) = rotate_region_90_cw(&mut wide_buf, 8, 4, wide_sel);
    assert_eq!(
        clipped_rect,
        SelectionRect {
            x: 0,
            y: 0,
            w: 2,
            h: 4
        }
    );
    assert_eq!(dirty_clip, Some([0, 0, 8, 4]));
    // Vacated right side of wide_sel (x=2..8, y=0..2) cleared to [0,0,0,0].
    assert_eq!(px(&wide_buf, 8, 7, 1), [0, 0, 0, 0]);
    let _ = ns_orig;
}

#[test]
fn invalid_buffers_and_zero_sizes_are_safe_noops() {
    let empty: Vec<u8> = Vec::new();
    let sel = SelectionRect {
        x: 0,
        y: 0,
        w: 2,
        h: 2,
    };
    assert_eq!(copy_selection(&empty, 0, 0, sel), None);
    assert_eq!(copy_selection(&empty, 4, 4, sel), None);

    let mut short = vec![1u8; 10];
    assert_eq!(flip_region_horizontal(&mut short, 4, 4, sel), None);
    assert_eq!(flip_region_vertical(&mut short, 4, 4, sel), None);
    assert_eq!(nudge_selection_pixels(&mut short, 4, 4, sel, 1, 1, false), (None, None));
    assert_eq!(rotate_region_90_cw(&mut short, 4, 4, sel), (sel, None));
    assert_eq!(rotate_region_90_ccw(&mut short, 4, 4, sel), (sel, None));

    let empty_clip = ClipboardBuffer {
        width: 0,
        height: 0,
        rgba: vec![],
    };
    let mut canvas = vec![0u8; 4 * 4 * 4];
    assert_eq!(
        paste_clipboard_into(&mut canvas, 4, 4, &empty_clip, 0, 0, false, false),
        None
    );

    // Out-of-bounds or 0-sized selection rects.
    let zero_sel = SelectionRect {
        x: 1,
        y: 1,
        w: 0,
        h: 2,
    };
    let oob_sel = SelectionRect {
        x: 10,
        y: 10,
        w: 2,
        h: 2,
    };
    assert_eq!(copy_selection(&canvas, 4, 4, zero_sel), None);
    assert_eq!(copy_selection(&canvas, 4, 4, oob_sel), None);
    assert_eq!(flip_region_horizontal(&mut canvas, 4, 4, oob_sel), None);
    assert_eq!(rotate_region_90_cw(&mut canvas, 4, 4, oob_sel), (oob_sel, None));
}

#[test]
fn grayscale_mask_helpers_roundtrip_and_transform() {
    let orig: Vec<u8> = (0u8..16).map(|v| v * 16).collect();
    let sel = SelectionRect {
        x: 1,
        y: 1,
        w: 2,
        h: 2,
    };
    let clip = copy_mask_selection(&orig, 4, 4, sel).expect("mask copy");
    let mut dst_mask = vec![0u8; 4 * 4];
    assert_eq!(
        paste_clipboard_into_mask(&mut dst_mask, 4, 4, &clip, 1, 1, false),
        Some([1, 1, 2, 2])
    );
    assert_eq!(dst_mask[1 * 4 + 1], orig[1 * 4 + 1]);
    assert_eq!(dst_mask[2 * 4 + 2], orig[2 * 4 + 2]);

    let mut work = orig.clone();
    assert_eq!(flip_mask_horizontal(&mut work, 4, 4, sel), Some([1, 1, 2, 2]));
    assert_eq!(flip_mask_horizontal(&mut work, 4, 4, sel), Some([1, 1, 2, 2]));
    assert_eq!(work, orig);

    assert_eq!(flip_mask_vertical(&mut work, 4, 4, sel), Some([1, 1, 2, 2]));
    assert_eq!(flip_mask_vertical(&mut work, 4, 4, sel), Some([1, 1, 2, 2]));
    assert_eq!(work, orig);

    let (r1, _) = rotate_mask_90_cw(&mut work, 4, 4, sel);
    let (r2, _) = rotate_mask_90_ccw(&mut work, 4, 4, r1);
    assert_eq!(r2, sel);
    assert_eq!(work, orig);

    let (nsel, dirty) = nudge_mask_pixels(&mut work, 4, 4, sel, 1, 0, false);
    assert_eq!(
        nsel,
        Some(SelectionRect {
            x: 2,
            y: 1,
            w: 2,
            h: 2
        })
    );
    assert_eq!(dirty, Some([1, 1, 3, 2]));
    assert_eq!(work[1 * 4 + 1], 0);
    assert_eq!(work[2 * 4 + 1], 0);
    assert_eq!(work[1 * 4 + 2], orig[1 * 4 + 1]);
    assert_eq!(work[2 * 4 + 3], orig[2 * 4 + 2]);
}
