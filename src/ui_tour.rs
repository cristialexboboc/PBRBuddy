//! Guided interactive tour: dims the screen, spotlights one UI region at a time and shows a
//! popup card next to it (with in-engine screenshots for the visual features).

use std::collections::HashMap;

use eframe::egui::{
    self, Align2, Color32, ColorImage, Id, Key, LayerId, Order, Pos2, Rect, Rounding, Sense, Stroke,
    TextureHandle, TextureOptions, Vec2,
};

use crate::theme::{vgui_button, ThemePalette};
use crate::ui_help::{generate_help_screenshot, HelpTopic};

/// Region of the main window a tour step points at.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TourTarget {
    /// No spotlight; the card is centered.
    None,
    MenuBar,
    TopBar,
    Tools,
    ToolsGrid,
    Palette,
    Pane3d,
    Pane2d,
    Inspector,
    StatusBar,
}

/// Where the popup card sits relative to the spotlighted region.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TourSide {
    Left,
    Right,
    Above,
    Below,
    /// Card is drawn over the middle of a (large) region.
    Inside,
}

/// UI state changes a step needs so the spotlighted region shows the right content.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TourAction {
    InspectorPbrGen,
    InspectorLayers,
    InspectorRetro,
    InspectorExport,
}

pub struct TourStep {
    pub title: &'static str,
    pub body: &'static [&'static str],
    pub target: TourTarget,
    pub side: TourSide,
    pub screenshot: Option<HelpTopic>,
    pub action: Option<TourAction>,
}

pub const TOUR_STEPS: &[TourStep] = &[
    TourStep {
        title: "Welcome to PBRBuddy",
        body: &[
            "A fast texture painter and PBR material generator.",
            "This short tour spotlights each part of the window. Use Next / Back, the arrow keys, or press Esc to leave at any time.",
            "You can replay it later from Help > Take the Tour.",
        ],
        target: TourTarget::None,
        side: TourSide::Inside,
        screenshot: Some(HelpTopic::QuickStart),
        action: None,
    },
    TourStep {
        title: "Menu bar",
        body: &[
            "File: new / open / save (.pbrb), import a base texture, quick re-export.",
            "Edit: undo / redo, preferences, key rebinding.",
            "View: layout, themes, docking. Mesh: primitives and model import.",
            "Menu items show their keyboard shortcut on the right (Ctrl+S saves, Ctrl+Shift+S saves as).",
        ],
        target: TourTarget::MenuBar,
        side: TourSide::Below,
        screenshot: None,
        action: None,
    },
    TourStep {
        title: "Quick toolbar",
        body: &[
            "Undo / Redo, brush Size and Opacity, Seamless wrapping and Nearest / Linear filtering.",
            "Layout switches between split, 3D-only and 2D-only views.",
            "Solo previews a single channel (Diffuse, Height, Normal...) on both viewports. Keys 1-8 do the same.",
        ],
        target: TourTarget::TopBar,
        side: TourSide::Below,
        screenshot: None,
        action: None,
    },
    TourStep {
        title: "Tools",
        body: &[
            "Pixel, Soft, Alpha stamp, Eraser, Mask, Fill, Picker, Smudge, Select and Clone live here.",
            "Shapes opens Line / Rect / Ellipse / Gradient. Hover any tool to see its hotkey.",
            "Brush Dynamics holds hardness, angle, alpha rotation and symmetry.",
        ],
        target: TourTarget::ToolsGrid,
        side: TourSide::Right,
        screenshot: None,
        action: None,
    },
    TourStep {
        title: "Color & palettes",
        body: &[
            "Left-click a swatch for the foreground color, middle-click for background, right-click for more.",
            "Browse the palette library, add or edit swatches, and extract a palette straight from your texture (8 - 64 colors).",
        ],
        target: TourTarget::Palette,
        side: TourSide::Right,
        screenshot: None,
        action: None,
    },
    TourStep {
        title: "3D PBR viewport",
        body: &[
            "Orbit with the mouse (the cursor locks while you drag), scroll to zoom, F recenters, RMB + WASD flies.",
            "Camera, Lighting and Display menus hold FOV, environment presets, wireframe, UV checker and POM.",
            "POM is Godot-style deep height parallax: turn it on and tune depth and layer count.",
            "Paint 3D lets you paint directly on the mesh.",
        ],
        target: TourTarget::Pane3d,
        side: TourSide::Inside,
        screenshot: Some(HelpTopic::Viewport3D),
        action: None,
    },
    TourStep {
        title: "2D texture canvas",
        body: &[
            "Paint here. The View menu toggles grid and UV overlay and previews 2x2 / 3x3 tiling.",
            "Transform has Offset W/2 (fix seams), flips and 90 degree rotations.",
            "Cmp splits the canvas to compare any channel against the final result.",
        ],
        target: TourTarget::Pane2d,
        side: TourSide::Inside,
        screenshot: Some(HelpTopic::PaintingAndSeamless),
        action: None,
    },
    TourStep {
        title: "Inspector: PBR Gen",
        body: &[
            "Each channel (Diffuse, Height, Normal, Roughness, Metallic, AO, Emission) has its own section and an Enabled checkbox.",
            "Height and Normal have an Algorithm menu: Luminance, Multi-Scale Relief, Normal to Height, Sobel / Scharr / Prewitt, or a Neural (ONNX) model from a 2D image.",
            "Color-mask rules override channels by color, e.g. make green LEDs glow.",
        ],
        target: TourTarget::Inspector,
        side: TourSide::Left,
        screenshot: Some(HelpTopic::PbrAndRules),
        action: Some(TourAction::InspectorPbrGen),
    },
    TourStep {
        title: "Inspector: Layers",
        body: &[
            "+ Add makes Paint, Fill or Retro Filter layers. Mask fills masks from luma, height, AO or curvature.",
            "Ops has duplicate, merge down, solo, show all and flatten. Each layer has blend mode, opacity and a channel mask.",
        ],
        target: TourTarget::Inspector,
        side: TourSide::Left,
        screenshot: None,
        action: Some(TourAction::InspectorLayers),
    },
    TourStep {
        title: "Inspector: Retro Filter",
        body: &[
            "Pixelizer, indexed palette dithering (Bayer, Floyd-Steinberg, Atkinson...), UV dilation and extended filters.",
            "Dither Channels checkboxes limit dithering to only the material channels you pick.",
        ],
        target: TourTarget::Inspector,
        side: TourSide::Left,
        screenshot: Some(HelpTopic::RetroAndPalettes),
        action: Some(TourAction::InspectorRetro),
    },
    TourStep {
        title: "Inspector: Export",
        body: &[
            "Pick the format, a preset (Godot 4, Unreal, Unity URP, Blender) and a resolution.",
            "Export All Pack writes textures, a Godot .tres, Blender .py and .glb. Quick Re-Export repeats the last export (Ctrl+Shift+E).",
            "Batch Convert processes a whole folder.",
        ],
        target: TourTarget::Inspector,
        side: TourSide::Left,
        screenshot: Some(HelpTopic::Exporting),
        action: Some(TourAction::InspectorExport),
    },
    TourStep {
        title: "Status bar",
        body: &[
            "Shows hints for the current action, the cursor texel position, render stats and PBR recompute status.",
        ],
        target: TourTarget::StatusBar,
        side: TourSide::Above,
        screenshot: None,
        action: None,
    },
    TourStep {
        title: "You're ready",
        body: &[
            "F1 opens the full Help Center (searchable guides). Ctrl+Z / Ctrl+Y undo and redo, Ctrl+S saves.",
            "Replay this tour any time from Help > Take the Tour.",
        ],
        target: TourTarget::None,
        side: TourSide::Inside,
        screenshot: None,
        action: Some(TourAction::InspectorPbrGen),
    },
];

/// Screen rectangles of each tour target, refreshed by the app every frame.
#[derive(Debug, Clone, Copy)]
pub struct TourRects {
    pub menu_bar: Rect,
    pub top_bar: Rect,
    pub tools: Rect,
    pub tools_grid: Rect,
    pub palette: Rect,
    pub pane_3d: Rect,
    pub pane_2d: Rect,
    pub inspector: Rect,
    pub status_bar: Rect,
}

impl Default for TourRects {
    fn default() -> Self {
        let z = Rect::ZERO;
        Self {
            menu_bar: z,
            top_bar: z,
            tools: z,
            tools_grid: z,
            palette: z,
            pane_3d: z,
            pane_2d: z,
            inspector: z,
            status_bar: z,
        }
    }
}

impl TourRects {
    pub fn get(&self, target: TourTarget) -> Option<Rect> {
        let r = match target {
            TourTarget::None => return None,
            TourTarget::MenuBar => self.menu_bar,
            TourTarget::TopBar => self.top_bar,
            TourTarget::Tools => self.tools,
            TourTarget::ToolsGrid => self.tools_grid,
            TourTarget::Palette => self.palette,
            TourTarget::Pane3d => self.pane_3d,
            TourTarget::Pane2d => self.pane_2d,
            TourTarget::Inspector => self.inspector,
            TourTarget::StatusBar => self.status_bar,
        };
        if r.width() >= 4.0 && r.height() >= 4.0 && r.is_finite() {
            Some(r)
        } else {
            None
        }
    }
}

#[derive(Default)]
pub struct TourState {
    pub active: bool,
    pub step: usize,
    /// Set when the app should apply a `TourAction`; consumed by `take_action`.
    pending_action: Option<TourAction>,
    action_applied_for_step: Option<usize>,
    screenshots: HashMap<HelpTopic, TextureHandle>,
}

impl TourState {
    pub fn start(&mut self) {
        self.active = true;
        self.step = 0;
        self.action_applied_for_step = None;
        self.pending_action = None;
    }

    pub fn finish(&mut self) {
        self.active = false;
        self.pending_action = None;
        self.action_applied_for_step = None;
    }

    pub fn take_action(&mut self) -> Option<TourAction> {
        self.pending_action.take()
    }

    pub fn step_count() -> usize {
        TOUR_STEPS.len()
    }

    pub fn current(&self) -> &'static TourStep {
        &TOUR_STEPS[self.step.min(TOUR_STEPS.len() - 1)]
    }

    pub fn next(&mut self) {
        if self.step + 1 >= TOUR_STEPS.len() {
            self.finish();
        } else {
            self.step += 1;
        }
    }

    pub fn back(&mut self) {
        self.step = self.step.saturating_sub(1);
    }

    fn queue_action_for_step(&mut self) {
        if self.action_applied_for_step != Some(self.step) {
            self.action_applied_for_step = Some(self.step);
            if let Some(a) = self.current().action {
                self.pending_action = Some(a);
            }
        }
    }

    fn screenshot_texture(
        &mut self,
        ctx: &egui::Context,
        topic: HelpTopic,
    ) -> Option<(egui::TextureId, [usize; 2])> {
        if !self.screenshots.contains_key(&topic) {
            let (w, h, rgba) = generate_help_screenshot(topic)?;
            let img = ColorImage::from_rgba_unmultiplied([w as usize, h as usize], &rgba);
            let tex = ctx.load_texture(
                format!("tour_screenshot_{topic:?}"),
                img,
                TextureOptions::NEAREST,
            );
            self.screenshots.insert(topic, tex);
        }
        self.screenshots
            .get(&topic)
            .map(|t| (t.id(), [t.size()[0], t.size()[1]]))
    }
}

const CARD_W: f32 = 340.0;
const MARGIN: f32 = 10.0;
const GAP: f32 = 16.0;

fn nearest_point_on_rect(r: Rect, p: Pos2) -> Pos2 {
    Pos2::new(p.x.clamp(r.min.x, r.max.x), p.y.clamp(r.min.y, r.max.y))
}

/// Picks a side that still fits on screen, preferring the step's requested side.
fn resolve_side(preferred: TourSide, target: Rect, screen: Rect, est_h: f32) -> TourSide {
    let need_w = CARD_W + GAP + MARGIN;
    let fits = |side: TourSide| match side {
        TourSide::Left => target.min.x - screen.min.x >= need_w,
        TourSide::Right => screen.max.x - target.max.x >= need_w,
        TourSide::Above => target.min.y - screen.min.y >= est_h + GAP + MARGIN,
        TourSide::Below => screen.max.y - target.max.y >= est_h + GAP + MARGIN,
        TourSide::Inside => true,
    };
    if fits(preferred) {
        return preferred;
    }
    for s in [
        TourSide::Right,
        TourSide::Left,
        TourSide::Below,
        TourSide::Above,
    ] {
        if fits(s) {
            return s;
        }
    }
    TourSide::Inside
}

/// Draws the dimmed overlay, spotlight and popup card. Returns true while the tour is active.
pub fn render_tour(
    ctx: &egui::Context,
    state: &mut TourState,
    rects: &TourRects,
    pal: &ThemePalette,
) -> bool {
    if !state.active {
        return false;
    }
    state.queue_action_for_step();

    let screen = ctx.screen_rect();
    let step = state.current();
    let spot = rects.get(step.target).map(|r| r.expand(4.0).intersect(screen));
    let time = ctx.input(|i| i.time) as f32;

    // --- Keyboard navigation ---
    let (esc, next, back) = ctx.input(|i| {
        (
            i.key_pressed(Key::Escape),
            i.key_pressed(Key::ArrowRight) || i.key_pressed(Key::Enter) || i.key_pressed(Key::Space),
            i.key_pressed(Key::ArrowLeft),
        )
    });
    if esc {
        state.finish();
        return false;
    }
    if next {
        state.next();
        if !state.active {
            return false;
        }
    } else if back {
        state.back();
    }
    let step = state.current();

    // --- Dim overlay (also swallows input so the UI underneath stays inert) ---
    let dim = Color32::from_rgba_unmultiplied(6, 8, 6, 178);
    egui::Area::new(Id::new("tour_overlay"))
        .order(Order::Foreground)
        .fixed_pos(screen.min)
        .constrain(false)
        .interactable(true)
        .show(ctx, |ui| {
            let (_rect, _resp) = ui.allocate_exact_size(screen.size(), Sense::click_and_drag());
            let p = ui.painter();
            match spot {
                Some(h) => {
                    let (tl, br) = (screen.min, screen.max);
                    p.rect_filled(
                        Rect::from_min_max(tl, Pos2::new(br.x, h.min.y)),
                        Rounding::ZERO,
                        dim,
                    );
                    p.rect_filled(
                        Rect::from_min_max(Pos2::new(tl.x, h.max.y), br),
                        Rounding::ZERO,
                        dim,
                    );
                    p.rect_filled(
                        Rect::from_min_max(Pos2::new(tl.x, h.min.y), Pos2::new(h.min.x, h.max.y)),
                        Rounding::ZERO,
                        dim,
                    );
                    p.rect_filled(
                        Rect::from_min_max(Pos2::new(h.max.x, h.min.y), Pos2::new(br.x, h.max.y)),
                        Rounding::ZERO,
                        dim,
                    );
                    let pulse = 0.5 + 0.5 * (time * 3.0).sin();
                    let glow_a = (60.0 + 90.0 * pulse) as u8;
                    p.rect_stroke(
                        h.expand(3.0),
                        Rounding::same(2.0_f32),
                        Stroke::new(
                            3.0_f32,
                            Color32::from_rgba_unmultiplied(
                                pal.accent.r(),
                                pal.accent.g(),
                                pal.accent.b(),
                                glow_a,
                            ),
                        ),
                    );
                    p.rect_stroke(h, Rounding::ZERO, Stroke::new(2.0_f32, pal.accent_bright));
                }
                None => {
                    p.rect_filled(screen, Rounding::ZERO, dim);
                }
            }
        });
    ctx.request_repaint();

    // --- Popup card ---
    let has_shot = step.screenshot.is_some();
    let est_h = 150.0 + step.body.len() as f32 * 44.0 + if has_shot { 130.0 } else { 0.0 };
    let est_h = est_h.min(screen.height() - 2.0 * MARGIN);
    let side = match spot {
        Some(h) => resolve_side(step.side, h, screen, est_h),
        None => TourSide::Inside,
    };

    let half_w = CARD_W * 0.5 + MARGIN;
    let half_h = est_h * 0.5 + MARGIN;
    let clamp_x = |x: f32| x.clamp(screen.min.x + half_w, (screen.max.x - half_w).max(screen.min.x + half_w));
    let clamp_y = |y: f32| y.clamp(screen.min.y + half_h, (screen.max.y - half_h).max(screen.min.y + half_h));

    let (pos, pivot) = match (spot, side) {
        (Some(h), TourSide::Right) => (Pos2::new(h.max.x + GAP, clamp_y(h.center().y)), Align2::LEFT_CENTER),
        (Some(h), TourSide::Left) => (Pos2::new(h.min.x - GAP, clamp_y(h.center().y)), Align2::RIGHT_CENTER),
        (Some(h), TourSide::Below) => (Pos2::new(clamp_x(h.center().x), h.max.y + GAP), Align2::CENTER_TOP),
        (Some(h), TourSide::Above) => (Pos2::new(clamp_x(h.center().x), h.min.y - GAP), Align2::CENTER_BOTTOM),
        (Some(h), TourSide::Inside) => (Pos2::new(clamp_x(h.center().x), clamp_y(h.center().y)), Align2::CENTER_CENTER),
        (None, _) => (screen.center(), Align2::CENTER_CENTER),
    };

    let mut go_next = false;
    let mut go_back = false;
    let mut go_skip = false;
    let total = TourState::step_count();
    let step_idx = state.step;
    let screenshot = step.screenshot.and_then(|t| state.screenshot_texture(ctx, t));

    let card = egui::Area::new(Id::new("tour_card"))
        .order(Order::Tooltip)
        .fixed_pos(pos)
        .pivot(pivot)
        .constrain(true)
        .show(ctx, |ui| {
            egui::Frame::none()
                .fill(pal.bg_panel)
                .stroke(Stroke::new(2.0_f32, pal.accent))
                .rounding(Rounding::same(3.0_f32))
                .inner_margin(egui::Margin::same(10.0))
                .shadow(egui::Shadow {
                    offset: Vec2::new(0.0, 3.0),
                    blur: 12.0,
                    spread: 0.0,
                    color: Color32::from_black_alpha(140),
                })
                .show(ui, |ui| {
                    ui.set_width(CARD_W);
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new(format!("Step {} of {}", step_idx + 1, total))
                                .small()
                                .monospace()
                                .color(pal.text_muted),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if vgui_button(ui, "Skip tour (Esc)", false, pal).clicked() {
                                go_skip = true;
                            }
                        });
                    });
                    let frac = (step_idx + 1) as f32 / total as f32;
                    let (bar, _) = ui.allocate_exact_size(Vec2::new(CARD_W, 4.0), Sense::hover());
                    ui.painter().rect_filled(bar, Rounding::ZERO, pal.bg_deep);
                    ui.painter().rect_filled(
                        Rect::from_min_size(bar.min, Vec2::new(bar.width() * frac, bar.height())),
                        Rounding::ZERO,
                        pal.accent,
                    );
                    ui.add_space(6.0);
                    ui.label(
                        egui::RichText::new(step.title)
                            .strong()
                            .size(16.0)
                            .color(pal.accent_bright),
                    );
                    ui.add_space(4.0);
                    for line in step.body {
                        ui.label(egui::RichText::new(*line).color(pal.text_main));
                        ui.add_space(2.0);
                    }
                    if let Some((tex_id, [tw, th])) = screenshot {
                        ui.add_space(4.0);
                        let w = CARD_W;
                        let h = w * th as f32 / (tw.max(1)) as f32;
                        let (rect, _) = ui.allocate_exact_size(Vec2::new(w, h), Sense::hover());
                        ui.painter().image(
                            tex_id,
                            rect,
                            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                            Color32::WHITE,
                        );
                        ui.painter()
                            .rect_stroke(rect, Rounding::ZERO, Stroke::new(1.0_f32, pal.bevel_dark));
                    }
                    ui.add_space(8.0);
                    ui.horizontal(|ui| {
                        ui.add_enabled_ui(step_idx > 0, |ui| {
                            if vgui_button(ui, "< Back", false, pal).clicked() {
                                go_back = true;
                            }
                        });
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let last = step_idx + 1 >= total;
                            let label = if last { "Finish" } else { "Next >" };
                            if vgui_button(ui, label, true, pal).clicked() {
                                go_next = true;
                            }
                        });
                    });
                });
        });

    // Arrow from the card to the spotlight.
    if let (Some(h), true) = (spot, side != TourSide::Inside) {
        let c = card.response.rect;
        let from = match side {
            TourSide::Right => Pos2::new(c.min.x, c.center().y.clamp(c.min.y + 12.0, c.max.y - 12.0)),
            TourSide::Left => Pos2::new(c.max.x, c.center().y.clamp(c.min.y + 12.0, c.max.y - 12.0)),
            TourSide::Below => Pos2::new(c.center().x.clamp(c.min.x + 12.0, c.max.x - 12.0), c.min.y),
            TourSide::Above => Pos2::new(c.center().x.clamp(c.min.x + 12.0, c.max.x - 12.0), c.max.y),
            TourSide::Inside => c.center(),
        };
        let to = nearest_point_on_rect(h, from);
        let painter = ctx.layer_painter(LayerId::new(Order::Tooltip, Id::new("tour_arrow")));
        painter.line_segment([from, to], Stroke::new(2.0_f32, pal.accent_bright));
        painter.circle_filled(to, 5.0, pal.accent_bright);
        painter.circle_stroke(to, 5.0, Stroke::new(1.5_f32, pal.bg_deep));
    }

    if go_skip {
        state.finish();
        return false;
    }
    if go_next {
        state.next();
    } else if go_back {
        state.back();
    }
    state.active
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tour_steps_are_well_formed() {
        assert!(TOUR_STEPS.len() >= 10);
        for s in TOUR_STEPS {
            assert!(!s.title.is_empty());
            assert!(!s.body.is_empty());
            if let Some(t) = s.screenshot {
                assert!(
                    generate_help_screenshot(t).is_some(),
                    "tour screenshot topic {t:?} must have a generated image"
                );
            }
        }
    }

    #[test]
    fn navigation_clamps_and_finishes() {
        let mut st = TourState::default();
        st.start();
        st.back();
        assert_eq!(st.step, 0);
        for _ in 0..TOUR_STEPS.len() + 2 {
            st.next();
        }
        assert!(!st.active);
    }

    #[test]
    fn rects_ignore_degenerate_targets() {
        let r = TourRects::default();
        assert!(r.get(TourTarget::Inspector).is_none());
        assert!(r.get(TourTarget::None).is_none());
        let r2 = TourRects {
            inspector: Rect::from_min_size(Pos2::new(10.0, 10.0), Vec2::new(100.0, 200.0)),
            ..Default::default()
        };
        assert!(r2.get(TourTarget::Inspector).is_some());
    }

    #[test]
    fn side_falls_back_when_no_room() {
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1000.0, 700.0));
        let target = Rect::from_min_size(Pos2::new(5.0, 100.0), Vec2::new(200.0, 400.0));
        assert_eq!(resolve_side(TourSide::Left, target, screen, 300.0), TourSide::Right);
    }
}
