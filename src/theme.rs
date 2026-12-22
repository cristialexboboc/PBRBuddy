use egui::{
    style::{Selection, WidgetVisuals, Widgets},
    Color32, FontFamily, FontId, Margin, Painter, Pos2, Rect, Rounding, Stroke, TextStyle, Vec2,
    Visuals,
};

use crate::types::ThemeId;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ThemePalette {
    pub bg_panel: Color32,
    pub bg_well: Color32,
    pub bg_deep: Color32,
    pub bg_hover: Color32,
    pub bg_title: Color32,
    pub bevel_light: Color32,
    pub bevel_dark: Color32,
    pub bevel_inner_dark: Color32,
    pub text_main: Color32,
    pub text_muted: Color32,
    pub text_disabled: Color32,
    pub accent: Color32,
    pub accent_bright: Color32,
    pub accent_text: Color32,
    pub danger: Color32,
    pub ok: Color32,
    pub scroll_track: Color32,
    pub scroll_thumb: Color32,
    pub is_light: bool,
}

const fn rgb(r: u8, g: u8, b: u8) -> Color32 {
    Color32::from_rgb(r, g, b)
}

impl ThemePalette {
    /// Exact color tokens matching `docs/styles.css` for all 5 selectable themes.
    pub const fn for_theme(theme: ThemeId) -> Self {
        match theme {
            ThemeId::VguiClassic => Self {
                bg_panel: rgb(0x4C, 0x58, 0x44),
                bg_well: rgb(0x3E, 0x46, 0x37),
                bg_deep: rgb(0x28, 0x2E, 0x22),
                bg_hover: rgb(0x5A, 0x6A, 0x50),
                bg_title: rgb(0x4C, 0x58, 0x44),
                bevel_light: rgb(0x88, 0x91, 0x80),
                bevel_dark: rgb(0x28, 0x2E, 0x22),
                bevel_inner_dark: rgb(0x20, 0x25, 0x1B),
                text_main: rgb(0xD8, 0xDE, 0xD3),
                text_muted: rgb(0xA0, 0xAA, 0x95),
                text_disabled: rgb(0x6F, 0x7A, 0x66),
                accent: rgb(0xC4, 0xB5, 0x50),
                accent_bright: rgb(0xE2, 0xCE, 0x63),
                accent_text: rgb(0x1B, 0x20, 0x17),
                danger: rgb(0xD9, 0x6B, 0x52),
                ok: rgb(0x88, 0xC0, 0x70),
                scroll_track: rgb(0x35, 0x3D, 0x2F),
                scroll_thumb: rgb(0x59, 0x67, 0x4F),
                is_light: false,
            },
            ThemeId::NeutralDark => Self {
                bg_panel: rgb(0x2E, 0x2E, 0x2E),
                bg_well: rgb(0x23, 0x23, 0x23),
                bg_deep: rgb(0x18, 0x18, 0x18),
                bg_hover: rgb(0x3B, 0x3B, 0x3B),
                bg_title: rgb(0x2E, 0x2E, 0x2E),
                bevel_light: rgb(0x4D, 0x4D, 0x4D),
                bevel_dark: rgb(0x12, 0x12, 0x12),
                bevel_inner_dark: rgb(0x0D, 0x0D, 0x0D),
                text_main: rgb(0xE2, 0xE2, 0xE2),
                text_muted: rgb(0x9E, 0x9E, 0x9E),
                text_disabled: rgb(0x63, 0x63, 0x63),
                accent: rgb(0x68, 0xA0, 0xD8),
                accent_bright: rgb(0x8A, 0xC0, 0xF4),
                accent_text: rgb(0x0E, 0x17, 0x20),
                danger: rgb(0xE0, 0x6C, 0x75),
                ok: rgb(0x7E, 0xC6, 0x99),
                scroll_track: rgb(0x1D, 0x1D, 0x1D),
                scroll_thumb: rgb(0x46, 0x46, 0x46),
                is_light: false,
            },
            ThemeId::NeutralLight => Self {
                bg_panel: rgb(0xD4, 0xD0, 0xC8),
                bg_well: rgb(0xC4, 0xC0, 0xB8),
                bg_deep: rgb(0xF2, 0xF0, 0xEC),
                bg_hover: rgb(0xE0, 0xDD, 0xD6),
                bg_title: rgb(0xC8, 0xC4, 0xBC),
                bevel_light: rgb(0xFF, 0xFF, 0xFF),
                bevel_dark: rgb(0x80, 0x7E, 0x78),
                bevel_inner_dark: rgb(0x5B, 0x59, 0x53),
                text_main: rgb(0x1A, 0x1A, 0x1A),
                text_muted: rgb(0x55, 0x55, 0x55),
                text_disabled: rgb(0x8A, 0x87, 0x80),
                accent: rgb(0x2B, 0x5C, 0x9E),
                accent_bright: rgb(0x3B, 0x73, 0xBE),
                accent_text: rgb(0xFF, 0xFF, 0xFF),
                danger: rgb(0xB9, 0x38, 0x2C),
                ok: rgb(0x2D, 0x7A, 0x43),
                scroll_track: rgb(0xB8, 0xB4, 0xAC),
                scroll_thumb: rgb(0x9E, 0x9A, 0x92),
                is_light: true,
            },
            ThemeId::HalflifeAmber => Self {
                bg_panel: rgb(0x2E, 0x2C, 0x28),
                bg_well: rgb(0x23, 0x21, 0x1E),
                bg_deep: rgb(0x17, 0x16, 0x14),
                bg_hover: rgb(0x3D, 0x39, 0x33),
                bg_title: rgb(0x2E, 0x2C, 0x28),
                bevel_light: rgb(0x57, 0x52, 0x49),
                bevel_dark: rgb(0x10, 0x0F, 0x0D),
                bevel_inner_dark: rgb(0x09, 0x08, 0x07),
                text_main: rgb(0xE6, 0xDF, 0xD3),
                text_muted: rgb(0xA6, 0x9D, 0x8E),
                text_disabled: rgb(0x6B, 0x64, 0x59),
                accent: rgb(0xE8, 0x92, 0x28),
                accent_bright: rgb(0xFF, 0xB0, 0x4A),
                accent_text: rgb(0x1B, 0x13, 0x06),
                danger: rgb(0xE0, 0x5A, 0x47),
                ok: rgb(0x90, 0xB8, 0x60),
                scroll_track: rgb(0x1B, 0x19, 0x16),
                scroll_thumb: rgb(0x47, 0x43, 0x3B),
                is_light: false,
            },
            ThemeId::CobaltSlate => Self {
                bg_panel: rgb(0x38, 0x44, 0x52),
                bg_well: rgb(0x2C, 0x36, 0x42),
                bg_deep: rgb(0x1E, 0x26, 0x30),
                bg_hover: rgb(0x45, 0x54, 0x66),
                bg_title: rgb(0x38, 0x44, 0x52),
                bevel_light: rgb(0x64, 0x77, 0x8C),
                bevel_dark: rgb(0x17, 0x1D, 0x24),
                bevel_inner_dark: rgb(0x11, 0x16, 0x1C),
                text_main: rgb(0xDC, 0xE5, 0xEE),
                text_muted: rgb(0x97, 0xA9, 0xBC),
                text_disabled: rgb(0x62, 0x73, 0x85),
                accent: rgb(0x7C, 0xC4, 0xFA),
                accent_bright: rgb(0xA4, 0xD8, 0xFF),
                accent_text: rgb(0x0E, 0x1B, 0x28),
                danger: rgb(0xE8, 0x78, 0x78),
                ok: rgb(0x78, 0xD2, 0x9B),
                scroll_track: rgb(0x24, 0x2C, 0x36),
                scroll_thumb: rgb(0x50, 0x61, 0x75),
                is_light: false,
            },
        }
    }
}

pub fn all_themes() -> [ThemeId; 5] {
    [
        ThemeId::VguiClassic,
        ThemeId::NeutralDark,
        ThemeId::NeutralLight,
        ThemeId::HalflifeAmber,
        ThemeId::CobaltSlate,
    ]
}

pub fn theme_label(theme: ThemeId) -> &'static str {
    match theme {
        ThemeId::VguiClassic => "VGUI Classic (2003 Steam)",
        ThemeId::NeutralDark => "Neutral Dark",
        ThemeId::NeutralLight => "Neutral Light (Win2K)",
        ThemeId::HalflifeAmber => "Half-Life Amber",
        ThemeId::CobaltSlate => "Cobalt Slate",
    }
}

pub fn theme_short_name(theme: ThemeId) -> &'static str {
    match theme {
        ThemeId::VguiClassic => "vgui-classic",
        ThemeId::NeutralDark => "neutral-dark",
        ThemeId::NeutralLight => "neutral-light",
        ThemeId::HalflifeAmber => "halflife-amber",
        ThemeId::CobaltSlate => "cobalt-slate",
    }
}

/// Returns mid-gray `#505050` when Color Neutrality mode is active, otherwise `bg_deep`.
pub fn viewport_surround_color(theme: ThemeId, neutral_surround: bool) -> Color32 {
    if neutral_surround {
        rgb(0x50, 0x50, 0x50)
    } else {
        ThemePalette::for_theme(theme).bg_deep
    }
}

/// Applies 2003 Steam / Source Engine VGUI styling (`Rounding::ZERO`, 1px bevels, compact fonts).
pub fn apply_vgui_style(ctx: &egui::Context, theme: ThemeId) {
    apply_vgui_style_with_options(ctx, theme, false);
}

/// Applies VGUI styling with optional compact density for narrow/small viewports.
pub fn apply_vgui_style_with_options(ctx: &egui::Context, theme: ThemeId, compact: bool) {
    apply_vgui_style_with_text_scale(ctx, theme, compact, 1.0);
}

/// Applies VGUI styling with optional compact density and a user-configurable text size multiplier.
pub fn apply_vgui_style_with_text_scale(
    ctx: &egui::Context,
    theme: ThemeId,
    compact: bool,
    text_scale: f32,
) {
    let pal = ThemePalette::for_theme(theme);
    let mut style = (*ctx.style()).clone();
    let ts = if text_scale.is_finite() {
        text_scale.clamp(0.85, 1.60)
    } else {
        1.15
    };

    if compact {
        style.text_styles = [
            (TextStyle::Small, FontId::new(9.5 * ts, FontFamily::Proportional)),
            (TextStyle::Body, FontId::new(10.5 * ts, FontFamily::Proportional)),
            (TextStyle::Button, FontId::new(10.5 * ts, FontFamily::Proportional)),
            (TextStyle::Heading, FontId::new(11.5 * ts, FontFamily::Proportional)),
            (TextStyle::Monospace, FontId::new(9.5 * ts, FontFamily::Monospace)),
        ]
        .into();

        style.spacing.item_spacing = Vec2::new(3.0, 2.0);
        style.spacing.button_padding = Vec2::new(4.0, 1.5);
        style.spacing.window_margin = Margin::same(4.0);
        style.spacing.indent = 9.0;
        style.spacing.interact_size = Vec2::new(24.0, 16.0);
        style.spacing.slider_width = 82.0;
        style.spacing.combo_width = 88.0;
        style.spacing.scroll.bar_width = 8.0;
    } else {
        style.text_styles = [
            (TextStyle::Small, FontId::new(10.0 * ts, FontFamily::Proportional)),
            (TextStyle::Body, FontId::new(11.0 * ts, FontFamily::Proportional)),
            (TextStyle::Button, FontId::new(11.0 * ts, FontFamily::Proportional)),
            (TextStyle::Heading, FontId::new(12.5 * ts, FontFamily::Proportional)),
            (TextStyle::Monospace, FontId::new(10.0 * ts, FontFamily::Monospace)),
        ]
        .into();

        style.spacing.item_spacing = Vec2::new(4.0, 3.0);
        style.spacing.button_padding = Vec2::new(6.0, 2.0);
        style.spacing.window_margin = Margin::same(6.0);
        style.spacing.indent = 12.0;
        style.spacing.interact_size = Vec2::new(32.0, 18.0);
        style.spacing.slider_width = 105.0;
        style.spacing.combo_width = 110.0;
        style.spacing.scroll.bar_width = 10.0;
    }
    style.spacing.scroll.bar_inner_margin = 1.0;
    style.spacing.scroll.bar_outer_margin = 1.0;

    let mut visuals = if pal.is_light {
        Visuals::light()
    } else {
        Visuals::dark()
    };

    visuals.dark_mode = !pal.is_light;
    visuals.override_text_color = Some(pal.text_main);
    visuals.panel_fill = pal.bg_panel;
    visuals.window_fill = pal.bg_panel;
    visuals.extreme_bg_color = pal.bg_deep;
    visuals.faint_bg_color = pal.bg_well;
    visuals.code_bg_color = pal.bg_deep;

    visuals.window_rounding = Rounding::ZERO;
    visuals.menu_rounding = Rounding::ZERO;
    visuals.window_stroke = Stroke::new(1.0_f32, pal.bevel_dark);
    visuals.window_shadow = egui::epaint::Shadow::NONE;
    visuals.popup_shadow = egui::epaint::Shadow::NONE;
    visuals.resize_corner_size = 8.0;
    visuals.slider_trailing_fill = true;

    visuals.selection = Selection {
        bg_fill: pal.accent,
        stroke: Stroke::new(1.0_f32, pal.accent_bright),
    };

    visuals.widgets = Widgets {
        noninteractive: WidgetVisuals {
            bg_fill: pal.bg_panel,
            weak_bg_fill: pal.bg_well,
            bg_stroke: Stroke::new(1.0_f32, pal.bevel_dark),
            rounding: Rounding::ZERO,
            fg_stroke: Stroke::new(1.0_f32, pal.text_main),
            expansion: 0.0,
        },
        inactive: WidgetVisuals {
            bg_fill: pal.bg_well,
            weak_bg_fill: pal.bg_panel,
            bg_stroke: Stroke::new(1.0_f32, pal.bevel_dark),
            rounding: Rounding::ZERO,
            fg_stroke: Stroke::new(1.0_f32, pal.text_main),
            expansion: 0.0,
        },
        hovered: WidgetVisuals {
            bg_fill: pal.bg_hover,
            weak_bg_fill: pal.bg_hover,
            bg_stroke: Stroke::new(1.0_f32, pal.bevel_light),
            rounding: Rounding::ZERO,
            fg_stroke: Stroke::new(1.0_f32, pal.accent_bright),
            expansion: 0.0,
        },
        active: WidgetVisuals {
            bg_fill: pal.bg_deep,
            weak_bg_fill: pal.bg_well,
            bg_stroke: Stroke::new(1.0_f32, pal.accent),
            rounding: Rounding::ZERO,
            fg_stroke: Stroke::new(1.0_f32, pal.accent),
            expansion: 0.0,
        },
        open: WidgetVisuals {
            bg_fill: pal.bg_hover,
            weak_bg_fill: pal.bg_well,
            bg_stroke: Stroke::new(1.0_f32, pal.accent),
            rounding: Rounding::ZERO,
            fg_stroke: Stroke::new(1.0_f32, pal.accent),
            expansion: 0.0,
        },
    };

    style.visuals = visuals;
    ctx.set_style(style);
}

/// Paints a crisp 1px raised VGUI bevel (light top/left, dark bottom/right).
pub fn paint_raised_bevel(painter: &Painter, rect: Rect, pal: &ThemePalette) {
    let min_x = rect.min.x + 0.5;
    let min_y = rect.min.y + 0.5;
    let max_x = rect.max.x - 0.5;
    let max_y = rect.max.y - 0.5;
    if max_x <= min_x || max_y <= min_y {
        return;
    }
    let light = Stroke::new(1.0_f32, pal.bevel_light);
    let dark = Stroke::new(1.0_f32, pal.bevel_dark);
    // Top & Left
    painter.line_segment([Pos2::new(min_x, min_y), Pos2::new(max_x, min_y)], light);
    painter.line_segment([Pos2::new(min_x, min_y), Pos2::new(min_x, max_y)], light);
    // Bottom & Right
    painter.line_segment([Pos2::new(min_x, max_y), Pos2::new(max_x, max_y)], dark);
    painter.line_segment([Pos2::new(max_x, min_y), Pos2::new(max_x, max_y)], dark);
}

/// Paints a crisp 1px sunken VGUI bevel (dark top/left, light bottom/right).
pub fn paint_sunken_bevel(painter: &Painter, rect: Rect, pal: &ThemePalette) {
    let min_x = rect.min.x + 0.5;
    let min_y = rect.min.y + 0.5;
    let max_x = rect.max.x - 0.5;
    let max_y = rect.max.y - 0.5;
    if max_x <= min_x || max_y <= min_y {
        return;
    }
    let dark = Stroke::new(1.0_f32, pal.bevel_dark);
    let light = Stroke::new(1.0_f32, pal.bevel_light);
    // Top & Left
    painter.line_segment([Pos2::new(min_x, min_y), Pos2::new(max_x, min_y)], dark);
    painter.line_segment([Pos2::new(min_x, min_y), Pos2::new(min_x, max_y)], dark);
    // Bottom & Right
    painter.line_segment([Pos2::new(min_x, max_y), Pos2::new(max_x, max_y)], light);
    painter.line_segment([Pos2::new(max_x, min_y), Pos2::new(max_x, max_y)], light);
}

/// Returns a 0px-cornered VGUI frame suitable for raised panels or sunken wells.
pub fn vgui_panel_frame(pal: &ThemePalette, sunken: bool) -> egui::Frame {
    egui::Frame::none()
        .fill(if sunken { pal.bg_well } else { pal.bg_panel })
        .rounding(Rounding::ZERO)
        .inner_margin(Margin::same(4.0))
        .stroke(Stroke::new(
            1.0_f32,
            if sunken {
                pal.bevel_dark
            } else {
                pal.bevel_light
            },
        ))
}

/// Renders a crisp 2003 Steam VGUI button with 0px corners, 1px bevel, and active/hover states.
pub fn vgui_button(
    ui: &mut egui::Ui,
    label: &str,
    active: bool,
    pal: &ThemePalette,
) -> egui::Response {
    vgui_button_sized(ui, label, active, pal, None)
}

pub fn vgui_button_sized(
    ui: &mut egui::Ui,
    label: &str,
    active: bool,
    pal: &ThemePalette,
    min_size: Option<Vec2>,
) -> egui::Response {
    let font_id = FontId::new(11.0, FontFamily::Proportional);
    let galley = ui
        .painter()
        .layout_no_wrap(label.to_string(), font_id, pal.text_main);
    let pad = Vec2::new(10.0, 4.0);
    let mut desired = galley.size() + pad;
    desired.y = desired.y.max(20.0);
    if let Some(ms) = min_size {
        desired.x = desired.x.max(ms.x);
        desired.y = desired.y.max(ms.y);
    }

    let (rect, response) = ui.allocate_exact_size(desired, egui::Sense::click());
    if ui.is_rect_visible(rect) {
        let pressed = response.is_pointer_button_down_on();
        let sunken = active || pressed;
        let fill = if sunken {
            pal.bg_well
        } else if response.hovered() {
            pal.bg_hover
        } else {
            pal.bg_panel
        };

        let painter = ui.painter();
        painter.rect_filled(rect, Rounding::ZERO, fill);
        if sunken {
            paint_sunken_bevel(painter, rect, pal);
        } else {
            paint_raised_bevel(painter, rect, pal);
        }

        let text_color = if active {
            pal.accent
        } else if response.hovered() {
            pal.accent_bright
        } else {
            pal.text_main
        };

        let shift = if sunken { Vec2::new(1.0, 1.0) } else { Vec2::ZERO };
        let text_pos = Pos2::new(
            rect.center().x - galley.size().x * 0.5 + shift.x,
            rect.center().y - galley.size().y * 0.5 + shift.y,
        );
        painter.galley(text_pos, galley, text_color);
    }
    response
}

/// Paints a dark semi-transparent VGUI HUD badge clipped strictly within `well_rect ∩ badge_rect`,
/// eliding text cleanly with `"..."` if it exceeds the available badge width.
pub fn paint_hud_badge_clipped(
    painter: &Painter,
    well_rect: Rect,
    badge_rect: Rect,
    text: &str,
    color: Color32,
    pal: &ThemePalette,
) {
    let clip = well_rect.intersect(badge_rect);
    if !clip.is_positive() {
        return;
    }

    let clipped = painter.with_clip_rect(clip);
    clipped.rect_filled(
        badge_rect,
        Rounding::ZERO,
        Color32::from_rgba_unmultiplied(20, 24, 18, 212),
    );
    clipped.rect_stroke(badge_rect, Rounding::ZERO, Stroke::new(1.0_f32, pal.bevel_dark));

    let max_text_w = (badge_rect.width() - 8.0).max(0.0);
    if max_text_w <= 1.0 || text.is_empty() {
        return;
    }

    let font = FontId::monospace(10.0);
    let mut galley = clipped.layout_no_wrap(text.to_string(), font.clone(), color);
    if galley.size().x > max_text_w {
        let mut char_ends: Vec<usize> = text.char_indices().map(|(idx, _)| idx).collect();
        char_ends.push(text.len());
        let mut lo = 0usize;
        let mut hi = char_ends.len().saturating_sub(1);
        let mut best = None;
        while lo <= hi {
            let mid = lo + (hi - lo) / 2;
            let prefix = &text[..char_ends[mid]];
            let candidate = if prefix.is_empty() {
                "...".to_string()
            } else {
                format!("{prefix}...")
            };
            let g = clipped.layout_no_wrap(candidate, font.clone(), color);
            if g.size().x <= max_text_w {
                best = Some(g);
                lo = mid + 1;
            } else if mid == 0 {
                break;
            } else {
                hi = mid - 1;
            }
        }
        galley = best.unwrap_or_else(|| clipped.layout_no_wrap(String::new(), font, color));
    }

    let text_pos = Pos2::new(
        badge_rect.min.x + 4.0,
        badge_rect.center().y - galley.size().y * 0.5,
    );
    clipped.galley(text_pos, galley, color);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_five_themes_have_distinct_accurate_palettes() {
        let themes = all_themes();
        assert_eq!(themes.len(), 5);

        let vgui = ThemePalette::for_theme(ThemeId::VguiClassic);
        assert_eq!(vgui.bg_panel, Color32::from_rgb(0x4C, 0x58, 0x44));
        assert_eq!(vgui.accent, Color32::from_rgb(0xC4, 0xB5, 0x50));
        assert!(!vgui.is_light);

        let dark = ThemePalette::for_theme(ThemeId::NeutralDark);
        assert_eq!(dark.bg_panel, Color32::from_rgb(0x2E, 0x2E, 0x2E));
        assert_eq!(dark.accent, Color32::from_rgb(0x68, 0xA0, 0xD8));
        assert!(!dark.is_light);

        let light = ThemePalette::for_theme(ThemeId::NeutralLight);
        assert_eq!(light.bg_panel, Color32::from_rgb(0xD4, 0xD0, 0xC8));
        assert_eq!(light.accent, Color32::from_rgb(0x2B, 0x5C, 0x9E));
        assert!(light.is_light);

        let amber = ThemePalette::for_theme(ThemeId::HalflifeAmber);
        assert_eq!(amber.bg_panel, Color32::from_rgb(0x2E, 0x2C, 0x28));
        assert_eq!(amber.accent, Color32::from_rgb(0xE8, 0x92, 0x28));

        let slate = ThemePalette::for_theme(ThemeId::CobaltSlate);
        assert_eq!(slate.bg_panel, Color32::from_rgb(0x38, 0x44, 0x52));
        assert_eq!(slate.accent, Color32::from_rgb(0x7C, 0xC4, 0xFA));

        // Ensure all 5 themes produce unique palettes
        for i in 0..themes.len() {
            for j in (i + 1)..themes.len() {
                assert_ne!(
                    ThemePalette::for_theme(themes[i]),
                    ThemePalette::for_theme(themes[j])
                );
            }
        }
    }

    #[test]
    fn viewport_surround_color_respects_neutral_override() {
        let neutral = Color32::from_rgb(0x50, 0x50, 0x50);
        for t in all_themes() {
            assert_eq!(viewport_surround_color(t, true), neutral);
            assert_eq!(
                viewport_surround_color(t, false),
                ThemePalette::for_theme(t).bg_deep
            );
        }
    }

    #[test]
    fn apply_vgui_style_with_options_switches_compact_spacing() {
        let ctx = egui::Context::default();
        apply_vgui_style_with_options(&ctx, ThemeId::VguiClassic, false);
        let normal_spacing = ctx.style().spacing.clone();
        assert_eq!(normal_spacing.slider_width, 105.0);
        assert_eq!(normal_spacing.item_spacing, Vec2::new(4.0, 3.0));

        apply_vgui_style_with_options(&ctx, ThemeId::CobaltSlate, true);
        let compact_spacing = ctx.style().spacing.clone();
        assert!(compact_spacing.slider_width < normal_spacing.slider_width);
        assert!(compact_spacing.item_spacing.x < normal_spacing.item_spacing.x);
        assert!(compact_spacing.combo_width < normal_spacing.combo_width);
    }

    #[test]
    fn paint_hud_badge_clipped_stays_within_well_intersection() {
        let ctx = egui::Context::default();
        let pal = ThemePalette::for_theme(ThemeId::VguiClassic);
        let well_rect = Rect::from_min_size(Pos2::new(20.0, 20.0), Vec2::new(120.0, 80.0));
        let badge_rect = Rect::from_min_size(Pos2::new(26.0, 26.0), Vec2::new(90.0, 18.0));

        let mut raw = egui::RawInput::default();
        raw.screen_rect = Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(400.0, 300.0)));
        ctx.begin_pass(raw);
        let painter = ctx.layer_painter(egui::LayerId::background());
        paint_hud_badge_clipped(
            &painter,
            well_rect,
            badge_rect,
            "Very long HUD status string that should elide cleanly",
            pal.text_main,
            &pal,
        );
        // Out-of-bounds badge produces no panic and clips safely
        let outside = Rect::from_min_size(Pos2::new(300.0, 250.0), Vec2::new(50.0, 18.0));
        paint_hud_badge_clipped(&painter, well_rect, outside, "Hidden", pal.text_main, &pal);
        let output = ctx.end_pass();
        assert!(!output.shapes.is_empty());
        for clipped in &output.shapes {
            assert!(
                well_rect.contains_rect(clipped.clip_rect) || clipped.clip_rect == well_rect,
                "clip rect {:?} escaped well {:?}",
                clipped.clip_rect,
                well_rect
            );
        }
    }
}
