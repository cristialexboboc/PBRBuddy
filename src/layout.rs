//! Responsive UI scaling and layout solvers.

use crate::types::{compute_viewport_metrics, UiScaleMode, ViewportMetrics, WorkspaceLayoutMode};

/// Computes the effective `pixels_per_point` given the UI scale mode, manual multiplier,
/// and OS/native `pixels_per_point`.
pub fn effective_ui_scale(mode: UiScaleMode, manual_scale: f32, native_ppp: f32) -> f32 {
    let native = if native_ppp.is_finite() && native_ppp > 0.0 {
        native_ppp.clamp(0.5, 4.0)
    } else {
        1.0
    };
    match mode {
        UiScaleMode::Auto => native,
        UiScaleMode::Manual => {
            let manual = if manual_scale.is_finite() {
                manual_scale.clamp(0.75, 2.0)
            } else {
                1.0
            };
            (native * manual).clamp(0.5, 4.0)
        }
    }
}

/// Solved dock widths and drag bounds guaranteeing that left dock, right dock, and center pane
/// fit within `window_w` without starving the center area.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DockBounds {
    pub left_w: f32,
    pub right_w: f32,
    pub left_min: f32,
    pub left_max: f32,
    pub right_min: f32,
    pub right_max: f32,
    pub center_w: f32,
}

/// Solves responsive left and right dock widths and drag bounds for a given window width.
pub fn solve_dock_widths(
    window_w: f32,
    desired_left: f32,
    desired_right: f32,
    min_center: f32,
) -> DockBounds {
    let win = if window_w.is_finite() {
        window_w.max(0.0)
    } else {
        0.0
    };
    let d_left = if desired_left.is_finite() {
        desired_left.max(0.0)
    } else {
        0.0
    };
    let d_right = if desired_right.is_finite() {
        desired_right.max(0.0)
    } else {
        0.0
    };
    let min_c = if min_center.is_finite() {
        min_center.max(0.0)
    } else {
        0.0
    };

    let avail_for_docks = (win - min_c).max(0.0);
    let desired_total = d_left + d_right;

    let (left_w, right_w) = if desired_total <= avail_for_docks {
        (d_left, d_right)
    } else if avail_for_docks <= 0.0 || desired_total <= 0.0 {
        (0.0, 0.0)
    } else if d_right <= 0.0 {
        (avail_for_docks, 0.0)
    } else if d_left <= 0.0 {
        (0.0, avail_for_docks)
    } else {
        let scale = avail_for_docks / desired_total;
        let lw = (d_left * scale).min(avail_for_docks);
        let rw = (avail_for_docks - lw).max(0.0);
        (lw, rw)
    };

    let center_w = (win - left_w - right_w).max(0.0);
    let reserved_center = min_c.min(win * 0.35);

    let left_min = (80.0_f32).min(left_w);
    let right_min = (80.0_f32).min(right_w);
    let left_max = (win - right_w - reserved_center).max(left_w);
    let right_max = (win - left_w - reserved_center).max(right_w);

    DockBounds {
        left_w,
        right_w,
        left_min,
        left_max,
        right_min,
        right_max,
        center_w,
    }
}

/// Solved center workspace split geometry.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SplitLayout {
    pub left_rect: egui::Rect,
    pub splitter_rect: egui::Rect,
    pub right_rect: egui::Rect,
    pub is_vertical: bool,
    pub effective_mode: WorkspaceLayoutMode,
}

fn sanitize_rect(rect: egui::Rect) -> egui::Rect {
    let min_x = if rect.min.x.is_finite() {
        rect.min.x
    } else {
        0.0
    };
    let min_y = if rect.min.y.is_finite() {
        rect.min.y
    } else {
        0.0
    };
    let max_x = if rect.max.x.is_finite() {
        rect.max.x.max(min_x)
    } else {
        min_x
    };
    let max_y = if rect.max.y.is_finite() {
        rect.max.y.max(min_y)
    } else {
        min_y
    };
    egui::Rect::from_min_max(egui::Pos2::new(min_x, min_y), egui::Pos2::new(max_x, max_y))
}

/// Solves center split pane rects strictly contained within `avail`.
pub fn solve_split_rects(
    avail: egui::Rect,
    split_ratio: f32,
    mode: WorkspaceLayoutMode,
) -> SplitLayout {
    let avail = sanitize_rect(avail);
    let ratio = if split_ratio.is_finite() {
        split_ratio.clamp(0.15, 0.85)
    } else {
        0.52
    };

    match mode {
        WorkspaceLayoutMode::Viewport3DOnly => {
            let zero_right = egui::Rect::from_min_size(
                egui::Pos2::new(avail.max.x, avail.min.y),
                egui::Vec2::ZERO,
            );
            SplitLayout {
                left_rect: avail,
                splitter_rect: zero_right,
                right_rect: zero_right,
                is_vertical: false,
                effective_mode: WorkspaceLayoutMode::Viewport3DOnly,
            }
        }
        WorkspaceLayoutMode::Viewport2DOnly => {
            let zero_left = egui::Rect::from_min_size(avail.min, egui::Vec2::ZERO);
            SplitLayout {
                left_rect: zero_left,
                splitter_rect: zero_left,
                right_rect: avail,
                is_vertical: false,
                effective_mode: WorkspaceLayoutMode::Viewport2DOnly,
            }
        }
        WorkspaceLayoutMode::SplitHorizontal | WorkspaceLayoutMode::SplitVertical => {
            let effective_mode = if mode == WorkspaceLayoutMode::SplitHorizontal
                && avail.width() < 460.0
                && avail.height() >= avail.width() * 0.85
            {
                WorkspaceLayoutMode::SplitVertical
            } else {
                mode
            };
            let is_vertical = effective_mode == WorkspaceLayoutMode::SplitVertical;

            let total_axis = if is_vertical {
                avail.height()
            } else {
                avail.width()
            }
            .max(0.0);

            let splitter_thickness = 7.0_f32.min(total_axis);
            let usable_axis = (total_axis - splitter_thickness).max(0.0);
            let min_pane = (200.0_f32).min(usable_axis * 0.45).max(0.0);
            let max_first = (usable_axis - min_pane).max(min_pane);
            let first_size = (usable_axis * ratio).clamp(min_pane, max_first);

            if is_vertical {
                let first_max_y = (avail.min.y + first_size).min(avail.max.y);
                let split_max_y = (first_max_y + splitter_thickness).min(avail.max.y);
                SplitLayout {
                    left_rect: egui::Rect::from_min_max(
                        avail.min,
                        egui::Pos2::new(avail.max.x, first_max_y),
                    ),
                    splitter_rect: egui::Rect::from_min_max(
                        egui::Pos2::new(avail.min.x, first_max_y),
                        egui::Pos2::new(avail.max.x, split_max_y),
                    ),
                    right_rect: egui::Rect::from_min_max(
                        egui::Pos2::new(avail.min.x, split_max_y),
                        avail.max,
                    ),
                    is_vertical: true,
                    effective_mode,
                }
            } else {
                let first_max_x = (avail.min.x + first_size).min(avail.max.x);
                let split_max_x = (first_max_x + splitter_thickness).min(avail.max.x);
                SplitLayout {
                    left_rect: egui::Rect::from_min_max(
                        avail.min,
                        egui::Pos2::new(first_max_x, avail.max.y),
                    ),
                    splitter_rect: egui::Rect::from_min_max(
                        egui::Pos2::new(first_max_x, avail.min.y),
                        egui::Pos2::new(split_max_x, avail.max.y),
                    ),
                    right_rect: egui::Rect::from_min_max(
                        egui::Pos2::new(split_max_x, avail.min.y),
                        avail.max,
                    ),
                    is_vertical: false,
                    effective_mode,
                }
            }
        }
    }
}

/// Solved HUD overlay badge rects strictly inside a viewport well.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HudLayout {
    pub top_rect: Option<egui::Rect>,
    pub bot_rect: Option<egui::Rect>,
}

/// Computes non-overlapping top and bottom HUD badge rects strictly inside `well_rect`.
pub fn solve_hud_badges(
    well_rect: egui::Rect,
    top_needed_w: f32,
    bot_needed_w: f32,
    badge_h: f32,
) -> HudLayout {
    let well = sanitize_rect(well_rect);
    if !badge_h.is_finite()
        || badge_h <= 0.0
        || well.width() < 24.0
        || well.height() < badge_h + 4.0
    {
        return HudLayout {
            top_rect: None,
            bot_rect: None,
        };
    }

    let inset_x = if well.width() >= 48.0 { 6.0 } else { 2.0 };
    let inset_y = if well.height() >= badge_h + 12.0 {
        6.0
    } else {
        2.0
    };
    let max_w = (well.width() - inset_x * 2.0).max(0.0);
    if max_w <= 0.0 {
        return HudLayout {
            top_rect: None,
            bot_rect: None,
        };
    }

    let top_w = if top_needed_w.is_finite() {
        top_needed_w.max(0.0).min(max_w)
    } else {
        max_w
    };
    let bot_w = if bot_needed_w.is_finite() {
        bot_needed_w.max(0.0).min(max_w)
    } else {
        max_w
    };

    let top_rect = if top_w > 0.0 {
        let r = egui::Rect::from_min_size(
            egui::Pos2::new(well.min.x + inset_x, well.min.y + inset_y),
            egui::Vec2::new(top_w, badge_h),
        )
        .intersect(well);
        if r.is_positive() {
            Some(r)
        } else {
            None
        }
    } else {
        None
    };

    let bot_min_y = well.max.y - inset_y - badge_h;
    let fits_bot = if bot_w <= 0.0 || bot_min_y < well.min.y + inset_y {
        false
    } else if let Some(tr) = top_rect {
        tr.max.y + 2.0 <= bot_min_y
    } else {
        true
    };

    let bot_rect = if fits_bot {
        let r = egui::Rect::from_min_size(
            egui::Pos2::new(well.min.x + inset_x, bot_min_y),
            egui::Vec2::new(bot_w, badge_h),
        )
        .intersect(well);
        if r.is_positive() {
            Some(r)
        } else {
            None
        }
    } else {
        None
    };

    HudLayout { top_rect, bot_rect }
}

/// Computes responsive `(columns, cell_width)` fitting strictly inside `avail_w`.
pub fn adaptive_grid_columns(
    avail_w: f32,
    min_cell_w: f32,
    max_cols: usize,
    spacing: f32,
) -> (usize, f32) {
    let w = if avail_w.is_finite() {
        avail_w.max(0.0)
    } else {
        0.0
    };
    let min_cw = if min_cell_w.is_finite() {
        min_cell_w.max(1.0)
    } else {
        1.0
    };
    let sp = if spacing.is_finite() {
        spacing.max(0.0)
    } else {
        0.0
    };
    let max_c = max_cols.max(1);

    let raw_cols = ((w + sp) / (min_cw + sp)).floor();
    let cols = if raw_cols.is_finite() && raw_cols >= 1.0 {
        (raw_cols as usize).clamp(1, max_c)
    } else {
        1
    };

    let total_spacing = sp * (cols.saturating_sub(1) as f32);
    let cell_w = ((w - total_spacing) / (cols as f32)).max(0.0);
    (cols, cell_w)
}

/// Computes a viewport well rect strictly matching `well_avail` without minimum-size overflow.
pub fn well_rect_for_avail(well_avail: egui::Vec2, min_origin: egui::Pos2) -> egui::Rect {
    let ox = if min_origin.x.is_finite() {
        min_origin.x
    } else {
        0.0
    };
    let oy = if min_origin.y.is_finite() {
        min_origin.y
    } else {
        0.0
    };
    let w = if well_avail.x.is_finite() {
        well_avail.x.max(0.0)
    } else {
        0.0
    };
    let h = if well_avail.y.is_finite() {
        well_avail.y.max(0.0)
    } else {
        0.0
    };
    egui::Rect::from_min_size(egui::Pos2::new(ox, oy), egui::Vec2::new(w, h))
}

/// Per-frame layout telemetry for responsive layout verification and tests.
#[derive(Debug, Clone)]
pub struct ViewportLayoutReport {
    pub window_rect: egui::Rect,
    pub left_dock_rect: egui::Rect,
    pub right_dock_rect: egui::Rect,
    pub center_rect: egui::Rect,
    pub pane_3d_rect: egui::Rect,
    pub well_3d_rect: egui::Rect,
    pub hud_3d_top_rect: Option<egui::Rect>,
    pub hud_3d_bot_rect: Option<egui::Rect>,
    pub pane_2d_rect: egui::Rect,
    pub well_2d_rect: egui::Rect,
    pub hud_2d_top_rect: Option<egui::Rect>,
    pub hud_2d_bot_rect: Option<egui::Rect>,
    pub effective_ppp: f32,
    pub viewport_3d_metrics: ViewportMetrics,
    pub hardware_3d_active: bool,
}

impl Default for ViewportLayoutReport {
    fn default() -> Self {
        Self {
            window_rect: egui::Rect::ZERO,
            left_dock_rect: egui::Rect::ZERO,
            right_dock_rect: egui::Rect::ZERO,
            center_rect: egui::Rect::ZERO,
            pane_3d_rect: egui::Rect::ZERO,
            well_3d_rect: egui::Rect::ZERO,
            hud_3d_top_rect: None,
            hud_3d_bot_rect: None,
            pane_2d_rect: egui::Rect::ZERO,
            well_2d_rect: egui::Rect::ZERO,
            hud_2d_top_rect: None,
            hud_2d_bot_rect: None,
            effective_ppp: 1.0,
            viewport_3d_metrics: compute_viewport_metrics(1.0, 1.0, 1.0, 1.0),
            hardware_3d_active: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn effective_ui_scale_handles_auto_manual_and_non_finite() {
        assert!((effective_ui_scale(UiScaleMode::Auto, 1.5, 1.25) - 1.25).abs() < 1e-6);
        assert!((effective_ui_scale(UiScaleMode::Auto, 1.5, 0.2) - 0.5).abs() < 1e-6);
        assert!((effective_ui_scale(UiScaleMode::Auto, 1.5, 8.0) - 4.0).abs() < 1e-6);
        assert!((effective_ui_scale(UiScaleMode::Auto, 1.5, f32::NAN) - 1.0).abs() < 1e-6);

        assert!((effective_ui_scale(UiScaleMode::Manual, 1.5, 1.0) - 1.5).abs() < 1e-6);
        assert!((effective_ui_scale(UiScaleMode::Manual, 1.25, 2.0) - 2.5).abs() < 1e-6);
        assert!((effective_ui_scale(UiScaleMode::Manual, 0.1, 1.0) - 0.75).abs() < 1e-6);
        assert!((effective_ui_scale(UiScaleMode::Manual, 5.0, 2.5) - 4.0).abs() < 1e-6);
        assert!((effective_ui_scale(UiScaleMode::Manual, f32::INFINITY, 1.5) - 1.5).abs() < 1e-6);
    }

    #[test]
    fn solve_dock_widths_never_overflows_across_window_widths() {
        for win_w in [200.0, 320.0, 480.0, 520.0, 640.0, 800.0, 960.0, 1360.0, 1920.0, 2560.0] {
            let b = solve_dock_widths(win_w, 220.0, 336.0, 240.0);
            assert!(b.left_w >= 0.0);
            assert!(b.right_w >= 0.0);
            assert!(b.center_w >= 0.0);
            assert!(
                b.left_w + b.right_w + b.center_w <= win_w + 1e-3,
                "overflow at {win_w}: {b:?}"
            );
            assert!(b.left_min <= b.left_w && b.left_w <= b.left_max);
            assert!(b.right_min <= b.right_w && b.right_w <= b.right_max);

            let reserved = 240.0_f32.min(win_w * 0.35);
            assert!(b.left_max + b.right_w + reserved <= win_w + 1e-2);
            assert!(b.left_w + b.right_max + reserved <= win_w + 1e-2);
        }

        // Wide window keeps exact desired sizes
        let wide = solve_dock_widths(1600.0, 220.0, 336.0, 280.0);
        assert!((wide.left_w - 220.0).abs() < 1e-4);
        assert!((wide.right_w - 336.0).abs() < 1e-4);
        assert!((wide.center_w - 1044.0).abs() < 1e-4);

        // Narrow window scales docks down proportionally while preserving center_w
        let narrow = solve_dock_widths(520.0, 220.0, 336.0, 260.0);
        assert!((narrow.center_w - 260.0).abs() < 1e-3);
        assert!(narrow.left_w < 220.0 && narrow.right_w < 336.0);
        assert!(narrow.right_w > narrow.left_w);
    }

    #[test]
    fn solve_split_rects_contained_and_responsive_across_modes() {
        let cases = [
            egui::Rect::from_min_size(egui::Pos2::new(100.0, 40.0), egui::Vec2::new(800.0, 600.0)),
            egui::Rect::from_min_size(egui::Pos2::new(50.0, 20.0), egui::Vec2::new(360.0, 600.0)),
            egui::Rect::from_min_size(egui::Pos2::ZERO, egui::Vec2::new(320.0, 200.0)),
            egui::Rect::from_min_size(egui::Pos2::ZERO, egui::Vec2::new(4.0, 4.0)),
            egui::Rect::from_min_size(egui::Pos2::ZERO, egui::Vec2::ZERO),
        ];

        for avail in cases {
            for mode in [
                WorkspaceLayoutMode::SplitHorizontal,
                WorkspaceLayoutMode::SplitVertical,
                WorkspaceLayoutMode::Viewport3DOnly,
                WorkspaceLayoutMode::Viewport2DOnly,
            ] {
                let s = solve_split_rects(avail, 0.52, mode);
                assert!(avail.contains_rect(s.left_rect), "{mode:?} left {s:?} not in {avail:?}");
                assert!(avail.contains_rect(s.splitter_rect), "{mode:?} split {s:?} not in {avail:?}");
                assert!(avail.contains_rect(s.right_rect), "{mode:?} right {s:?} not in {avail:?}");
                assert!(s.left_rect.width() >= 0.0 && s.left_rect.height() >= 0.0);
                assert!(s.splitter_rect.width() >= 0.0 && s.splitter_rect.height() >= 0.0);
                assert!(s.right_rect.width() >= 0.0 && s.right_rect.height() >= 0.0);
                assert!(!s.left_rect.intersect(s.right_rect).is_positive());
                assert!(!s.left_rect.intersect(s.splitter_rect).is_positive());
                assert!(!s.splitter_rect.intersect(s.right_rect).is_positive());
                if s.is_vertical {
                    assert!(s.left_rect.max.y <= s.splitter_rect.min.y);
                    assert!(s.splitter_rect.max.y <= s.right_rect.min.y);
                } else {
                    assert!(s.left_rect.max.x <= s.splitter_rect.min.x);
                    assert!(s.splitter_rect.max.x <= s.right_rect.min.x);
                }
            }
        }

        // Narrow tall center area adapts SplitHorizontal -> SplitVertical
        let tall_narrow =
            egui::Rect::from_min_size(egui::Pos2::ZERO, egui::Vec2::new(360.0, 500.0));
        let adapted = solve_split_rects(tall_narrow, 0.52, WorkspaceLayoutMode::SplitHorizontal);
        assert!(adapted.is_vertical);
        assert_eq!(adapted.effective_mode, WorkspaceLayoutMode::SplitVertical);
        assert!((adapted.left_rect.height() + adapted.splitter_rect.height() + adapted.right_rect.height() - 500.0).abs() < 1e-3);

        // Single-pane modes allocate entire avail to active pane
        let wide = egui::Rect::from_min_size(egui::Pos2::new(10.0, 20.0), egui::Vec2::new(700.0, 400.0));
        let only3d = solve_split_rects(wide, 0.52, WorkspaceLayoutMode::Viewport3DOnly);
        assert_eq!(only3d.left_rect, wide);
        assert_eq!(only3d.right_rect.width(), 0.0);

        let only2d = solve_split_rects(wide, 0.52, WorkspaceLayoutMode::Viewport2DOnly);
        assert_eq!(only2d.right_rect, wide);
        assert_eq!(only2d.left_rect.width(), 0.0);
    }

    #[test]
    fn solve_hud_badges_prevents_overlap_and_hides_when_tiny() {
        let normal = egui::Rect::from_min_size(egui::Pos2::new(10.0, 20.0), egui::Vec2::new(400.0, 240.0));
        let hud = solve_hud_badges(normal, 260.0, 310.0, 18.0);
        let top = hud.top_rect.expect("top badge visible");
        let bot = hud.bot_rect.expect("bot badge visible");
        assert!(normal.contains_rect(top));
        assert!(normal.contains_rect(bot));
        assert!(top.max.y + 2.0 <= bot.min.y);

        // Narrow width clamps badge widths inside well_rect
        let narrow = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::Vec2::new(80.0, 120.0));
        let hud_n = solve_hud_badges(narrow, 300.0, 300.0, 18.0);
        let top_n = hud_n.top_rect.unwrap();
        let bot_n = hud_n.bot_rect.unwrap();
        assert!(narrow.contains_rect(top_n));
        assert!(narrow.contains_rect(bot_n));
        assert!(top_n.width() <= 80.0 - 12.0 + 1e-3);

        // Short well keeps top only without overlap
        let short = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::Vec2::new(200.0, 30.0));
        let hud_s = solve_hud_badges(short, 140.0, 140.0, 18.0);
        assert!(hud_s.top_rect.is_some());
        assert!(hud_s.bot_rect.is_none());

        // Tiny well hides both
        let tiny_h = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::Vec2::new(200.0, 20.0));
        let hud_th = solve_hud_badges(tiny_h, 140.0, 140.0, 18.0);
        assert!(hud_th.top_rect.is_none());
        assert!(hud_th.bot_rect.is_none());

        let tiny_w = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::Vec2::new(20.0, 200.0));
        let hud_tw = solve_hud_badges(tiny_w, 140.0, 140.0, 18.0);
        assert!(hud_tw.top_rect.is_none());
        assert!(hud_tw.bot_rect.is_none());
    }

    #[test]
    fn adaptive_grid_columns_and_well_rect_fit_strictly() {
        for avail_w in [20.0, 80.0, 150.0, 210.0, 330.0, 500.0] {
            let (cols, cell_w) = adaptive_grid_columns(avail_w, 54.0, 4, 4.0);
            assert!((1..=4).contains(&cols));
            let total_w = cols as f32 * cell_w + (cols - 1) as f32 * 4.0;
            assert!(total_w <= avail_w + 1e-3, "cols={cols} cell_w={cell_w} > {avail_w}");
        }

        let small_well = well_rect_for_avail(egui::Vec2::new(40.0, 25.0), egui::Pos2::new(10.0, 15.0));
        assert_eq!(small_well.width(), 40.0);
        assert_eq!(small_well.height(), 25.0);

        let neg_well = well_rect_for_avail(egui::Vec2::new(-10.0, f32::NAN), egui::Pos2::ZERO);
        assert_eq!(neg_well.width(), 0.0);
        assert_eq!(neg_well.height(), 0.0);
    }
}
