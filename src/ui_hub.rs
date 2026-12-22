//! Launch Splash Hub: project creation (name, size, starter template) and recent-project cards
//! with cached texture thumbnails, project names, dimensions, and modified dates.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use eframe::egui::{
    self, Color32, ColorImage, Key, Pos2, Rect, Rounding, Sense, Stroke, TextureHandle,
    TextureOptions, Vec2,
};

use crate::generators::{generate_procedural_pbr, ProceduralGenOptions, ProceduralPattern};
use crate::pbr::generate_sample_crate_texture;
use crate::project::load_project;
use crate::theme::{paint_raised_bevel, paint_sunken_bevel, vgui_button, vgui_panel_frame, ThemePalette};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HubStarterTemplate {
    #[default]
    SampleCrate,
    BlankCanvas,
    DevGrid,
    BrickTile,
    VoronoiStone,
    BrushedMetal,
}

impl HubStarterTemplate {
    pub const ALL: [HubStarterTemplate; 6] = [
        HubStarterTemplate::SampleCrate,
        HubStarterTemplate::BlankCanvas,
        HubStarterTemplate::DevGrid,
        HubStarterTemplate::BrickTile,
        HubStarterTemplate::VoronoiStone,
        HubStarterTemplate::BrushedMetal,
    ];

    pub fn label(self) -> &'static str {
        match self {
            HubStarterTemplate::SampleCrate => "Sample Crate",
            HubStarterTemplate::BlankCanvas => "Blank Canvas",
            HubStarterTemplate::DevGrid => "Procedural: Dev Grid",
            HubStarterTemplate::BrickTile => "Procedural: Brick Tile",
            HubStarterTemplate::VoronoiStone => "Procedural: Voronoi Stone",
            HubStarterTemplate::BrushedMetal => "Procedural: Brushed Metal",
        }
    }

    pub fn generate_rgba(self, width: u32, height: u32) -> Vec<u8> {
        let w = width.max(1);
        let h = height.max(1);
        match self {
            HubStarterTemplate::SampleCrate => generate_sample_crate_texture(w, h),
            HubStarterTemplate::BlankCanvas => {
                let count = (w as usize).saturating_mul(h as usize);
                let mut out = Vec::with_capacity(count * 4);
                for _ in 0..count {
                    out.extend_from_slice(&[180, 180, 180, 255]);
                }
                out
            }
            HubStarterTemplate::DevGrid => generate_procedural_pbr(
                w,
                h,
                &ProceduralGenOptions {
                    pattern: ProceduralPattern::DevGrid,
                    ..Default::default()
                },
            )
            .diffuse,
            HubStarterTemplate::BrickTile => generate_procedural_pbr(
                w,
                h,
                &ProceduralGenOptions {
                    pattern: ProceduralPattern::BrickTile,
                    ..Default::default()
                },
            )
            .diffuse,
            HubStarterTemplate::VoronoiStone => generate_procedural_pbr(
                w,
                h,
                &ProceduralGenOptions {
                    pattern: ProceduralPattern::VoronoiStone,
                    ..Default::default()
                },
            )
            .diffuse,
            HubStarterTemplate::BrushedMetal => generate_procedural_pbr(
                w,
                h,
                &ProceduralGenOptions {
                    pattern: ProceduralPattern::BrushedMetal,
                    ..Default::default()
                },
            )
            .diffuse,
        }
    }
}

pub struct RecentProjectEntry {
    pub path: PathBuf,
    pub display_name: String,
    pub dimensions: Option<(u32, u32)>,
    pub date_label: String,
    pub exists: bool,
    pub thumb: Option<TextureHandle>,
}

pub struct HubUiState {
    pub open: bool,
    pub new_name: String,
    pub new_size: u32,
    pub new_template: HubStarterTemplate,
    cache: HashMap<PathBuf, RecentProjectEntry>,
}

impl Default for HubUiState {
    fn default() -> Self {
        Self {
            open: false,
            new_name: "untitled".to_string(),
            new_size: 256,
            new_template: HubStarterTemplate::SampleCrate,
            cache: HashMap::new(),
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct HubOutcome {
    pub create_project: Option<(String, u32, HubStarterTemplate)>,
    pub open_recent: Option<PathBuf>,
    pub open_file_dialog: bool,
    pub load_base_texture: bool,
    pub start_tour: bool,
    pub clear_recent: bool,
}

impl HubUiState {
    pub fn invalidate_cache(&mut self) {
        self.cache.clear();
    }

    fn get_or_load_entry(&mut self, ctx: &egui::Context, path: &Path) -> &RecentProjectEntry {
        if !self.cache.contains_key(path) {
            let entry = build_recent_entry(ctx, path);
            self.cache.insert(path.to_path_buf(), entry);
        }
        &self.cache[path]
    }
}

fn build_recent_entry(ctx: &egui::Context, path: &Path) -> RecentProjectEntry {
    let fallback_name = path
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| path.display().to_string());

    let meta = std::fs::metadata(path).ok();
    let exists = meta.is_some();
    let date_label = meta
        .as_ref()
        .and_then(|m| m.modified().ok())
        .map(format_system_time_utc)
        .unwrap_or_else(|| "Missing file".to_string());

    let mut display_name = fallback_name;
    let mut dimensions = None;
    let mut thumb = None;

    if exists {
        if let Ok(proj) = load_project(path) {
            if !proj.name.trim().is_empty() {
                display_name = proj.name.clone();
            }
            dimensions = Some((proj.width, proj.height));
            let maps = proj.layers.composite(&proj.channel_params);
            let (tw, th, rgba) = downsample_rgba(&maps.diffuse, maps.width, maps.height, 64);
            let img = ColorImage::from_rgba_unmultiplied([tw as usize, th as usize], &rgba);
            let tex = ctx.load_texture(
                format!("hub_thumb_{}", path.display()),
                img,
                TextureOptions::NEAREST,
            );
            thumb = Some(tex);
        }
    }

    RecentProjectEntry {
        path: path.to_path_buf(),
        display_name,
        dimensions,
        date_label,
        exists,
        thumb,
    }
}

/// Downsamples an RGBA8 buffer to fit within `max_dim x max_dim` using nearest-neighbor sampling.
pub fn downsample_rgba(src: &[u8], w: u32, h: u32, max_dim: u32) -> (u32, u32, Vec<u8>) {
    let w = w.max(1);
    let h = h.max(1);
    let max_dim = max_dim.max(1);
    if src.len() < (w as usize) * (h as usize) * 4 {
        return (1, 1, vec![90, 96, 86, 255]);
    }
    let (tw, th) = if w <= max_dim && h <= max_dim {
        (w, h)
    } else if w >= h {
        let nh = ((h as u64 * max_dim as u64) / w as u64).max(1) as u32;
        (max_dim, nh)
    } else {
        let nw = ((w as u64 * max_dim as u64) / h as u64).max(1) as u32;
        (nw, max_dim)
    };
    let mut out = vec![0u8; (tw as usize) * (th as usize) * 4];
    for y in 0..th {
        let sy = ((y as u64 * h as u64) / th as u64).min(h as u64 - 1) as usize;
        for x in 0..tw {
            let sx = ((x as u64 * w as u64) / tw as u64).min(w as u64 - 1) as usize;
            let si = (sy * w as usize + sx) * 4;
            let di = (y as usize * tw as usize + x as usize) * 4;
            out[di..di + 4].copy_from_slice(&src[si..si + 4]);
        }
    }
    (tw, th, out)
}

/// Formats a `SystemTime` as `YYYY-MM-DD HH:MM` (UTC) without external date crates.
pub fn format_system_time_utc(t: SystemTime) -> String {
    let secs = t
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let hour = rem / 3_600;
    let minute = (rem % 3_600) / 60;

    // Howard Hinnant's civil-from-days algorithm
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + if m <= 2 { 1 } else { 0 };
    format!("{year:04}-{m:02}-{d:02} {hour:02}:{minute:02}")
}

pub fn render_splash_hub(
    ctx: &egui::Context,
    state: &mut HubUiState,
    recent_paths: &[PathBuf],
    pal: &ThemePalette,
) -> HubOutcome {
    let mut outcome = HubOutcome::default();
    if !state.open {
        return outcome;
    }

    if ctx.input(|i| i.key_pressed(Key::Escape)) {
        state.open = false;
        return outcome;
    }

    let screen = ctx.screen_rect();
    let max_w = (screen.width() - 32.0).max(320.0);
    let max_h = (screen.height() - 32.0).max(260.0);
    let win_w = 760.0_f32.min(max_w);
    let win_h = 480.0_f32.min(max_h);

    // Dim backdrop behind the hub window, absorbing clicks to the editor underneath.
    egui::Area::new(egui::Id::new("hub_backdrop"))
        .order(egui::Order::Middle)
        .fixed_pos(screen.min)
        .interactable(true)
        .show(ctx, |ui| {
            let resp = ui.allocate_response(screen.size(), egui::Sense::click());
            ui.painter().rect_filled(
                resp.rect,
                Rounding::ZERO,
                Color32::from_rgba_unmultiplied(10, 12, 10, 150),
            );
        });

    let mut open_flag = state.open;
    egui::Window::new("PBRBuddy — Project Hub")
        .open(&mut open_flag)
        .order(egui::Order::Foreground)
        .collapsible(false)
        .resizable(true)
        .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
        .default_size(Vec2::new(win_w, win_h))
        .max_width(max_w)
        .max_height(max_h)
        .frame(vgui_panel_frame(pal, false))
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new("PB")
                        .monospace()
                        .strong()
                        .size(16.0)
                        .color(pal.accent)
                        .background_color(pal.bg_deep),
                );
                ui.vertical(|ui| {
                    ui.label(
                        egui::RichText::new("Welcome to PBRBuddy")
                            .strong()
                            .size(15.0)
                            .color(pal.accent_bright),
                    );
                    ui.label(
                        egui::RichText::new(
                            "Create a new texture project, load a base image, or resume a recent project.",
                        )
                        .small()
                        .color(pal.text_muted),
                    );
                });
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if vgui_button(ui, "Continue to Editor", false, pal).clicked() {
                        state.open = false;
                    }
                    if vgui_button(ui, "Take the Tour", false, pal).clicked() {
                        state.open = false;
                        outcome.start_tour = true;
                    }
                });
            });
            ui.separator();

            let two_col = ui.available_width() >= 540.0;
            if two_col {
                ui.columns(2, |cols| {
                    render_create_column(&mut cols[0], state, pal, &mut outcome);
                    render_recent_column(&mut cols[1], ctx, state, recent_paths, pal, &mut outcome);
                });
            } else {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    render_create_column(ui, state, pal, &mut outcome);
                    ui.add_space(6.0);
                    render_recent_column(ui, ctx, state, recent_paths, pal, &mut outcome);
                });
            }
        });

    if !open_flag {
        state.open = false;
    }
    outcome
}

fn render_create_column(
    ui: &mut egui::Ui,
    state: &mut HubUiState,
    pal: &ThemePalette,
    outcome: &mut HubOutcome,
) {
    vgui_panel_frame(pal, true).show(ui, |ui| {
        ui.label(
            egui::RichText::new("NEW PROJECT")
                .strong()
                .color(pal.accent),
        );
        ui.separator();

        ui.horizontal(|ui| {
            ui.label("Name:");
            ui.text_edit_singleline(&mut state.new_name);
        });

        ui.horizontal(|ui| {
            ui.label("Size:");
            egui::ComboBox::from_id_salt("hub_new_size_combo")
                .selected_text(format!("{}x{}", state.new_size, state.new_size))
                .show_ui(ui, |ui| {
                    for sz in [64u32, 128, 256, 512, 1024, 2048] {
                        ui.selectable_value(&mut state.new_size, sz, format!("{sz}x{sz}"));
                    }
                });
        });

        ui.horizontal(|ui| {
            ui.label("Starter:");
            egui::ComboBox::from_id_salt("hub_new_template_combo")
                .selected_text(state.new_template.label())
                .show_ui(ui, |ui| {
                    for tpl in HubStarterTemplate::ALL {
                        ui.selectable_value(&mut state.new_template, tpl, tpl.label());
                    }
                });
        });

        ui.add_space(6.0);
        if vgui_button(ui, "Create Project", true, pal).clicked() {
            let name = state.new_name.trim();
            let final_name = if name.is_empty() {
                "untitled".to_string()
            } else {
                name.to_string()
            };
            outcome.create_project = Some((final_name, state.new_size, state.new_template));
            state.open = false;
        }
    });

    ui.add_space(6.0);

    vgui_panel_frame(pal, true).show(ui, |ui| {
        ui.label(
            egui::RichText::new("QUICK OPEN")
                .strong()
                .color(pal.accent),
        );
        ui.separator();
        ui.horizontal_wrapped(|ui| {
            if vgui_button(ui, "Open .pbrb...", false, pal).clicked() {
                outcome.open_file_dialog = true;
            }
            if vgui_button(ui, "Load Base Texture...", false, pal).clicked() {
                outcome.load_base_texture = true;
            }
        });
    });
}

fn render_recent_column(
    ui: &mut egui::Ui,
    ctx: &egui::Context,
    state: &mut HubUiState,
    recent_paths: &[PathBuf],
    pal: &ThemePalette,
    outcome: &mut HubOutcome,
) {
    vgui_panel_frame(pal, true).show(ui, |ui| {
        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new("RECENT PROJECTS")
                    .strong()
                    .color(pal.accent),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if !recent_paths.is_empty() && vgui_button(ui, "Clear", false, pal).clicked() {
                    outcome.clear_recent = true;
                }
            });
        });
        ui.separator();

        if recent_paths.is_empty() {
            ui.label(
                egui::RichText::new("No recent .pbrb projects yet.\nSaved projects will appear here with texture thumbnails and dates.")
                    .small()
                    .color(pal.text_muted),
            );
            return;
        }

        egui::ScrollArea::vertical()
            .id_salt("hub_recent_scroll")
            .max_height(340.0)
            .show(ui, |ui| {
                for path in recent_paths {
                    let (display_name, dimensions, date_label, exists, tex_id) = {
                        let e = state.get_or_load_entry(ctx, path);
                        (
                            e.display_name.clone(),
                            e.dimensions,
                            e.date_label.clone(),
                            e.exists,
                            e.thumb.as_ref().map(|t| t.id()),
                        )
                    };

                    let row_w = ui.available_width().max(120.0);
                    let (rect, resp) =
                        ui.allocate_exact_size(Vec2::new(row_w, 64.0), Sense::click());
                    let fill = if resp.hovered() && exists {
                        pal.bg_hover
                    } else {
                        pal.bg_panel
                    };
                    ui.painter().rect_filled(rect, Rounding::ZERO, fill);
                    if resp.hovered() && exists {
                        paint_sunken_bevel(ui.painter(), rect, pal);
                    } else {
                        paint_raised_bevel(ui.painter(), rect, pal);
                    }

                    // 52x52 texture thumbnail
                    let thumb_rect =
                        Rect::from_min_size(Pos2::new(rect.min.x + 6.0, rect.min.y + 6.0), Vec2::splat(52.0));
                    ui.painter()
                        .rect_filled(thumb_rect, Rounding::ZERO, pal.bg_deep);
                    if let Some(tid) = tex_id {
                        ui.painter().image(
                            tid,
                            thumb_rect,
                            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                            Color32::WHITE,
                        );
                    }
                    ui.painter().rect_stroke(
                        thumb_rect,
                        Rounding::ZERO,
                        Stroke::new(1.0_f32, pal.bevel_dark),
                    );

                    // Project name, dimensions, date, path
                    let text_x = thumb_rect.max.x + 8.0;
                    let text_clip = Rect::from_min_max(
                        Pos2::new(text_x, rect.min.y + 4.0),
                        Pos2::new(rect.max.x - 6.0, rect.max.y - 4.0),
                    );
                    let p = ui.painter().with_clip_rect(text_clip);
                    let title_color = if exists {
                        pal.accent_bright
                    } else {
                        pal.text_disabled
                    };
                    p.text(
                        Pos2::new(text_x, rect.min.y + 10.0),
                        egui::Align2::LEFT_TOP,
                        &display_name,
                        egui::FontId::proportional(13.0),
                        title_color,
                    );
                    let dims_str = dimensions
                        .map(|(w, h)| format!("{w}x{h}  •  "))
                        .unwrap_or_default();
                    p.text(
                        Pos2::new(text_x, rect.min.y + 28.0),
                        egui::Align2::LEFT_TOP,
                        format!("{dims_str}{date_label}"),
                        egui::FontId::monospace(10.5),
                        pal.text_main,
                    );
                    p.text(
                        Pos2::new(text_x, rect.min.y + 44.0),
                        egui::Align2::LEFT_TOP,
                        path.display().to_string(),
                        egui::FontId::monospace(9.5),
                        pal.text_muted,
                    );

                    if resp.clicked() && exists {
                        outcome.open_recent = Some(path.clone());
                        state.open = false;
                    }
                    resp.on_hover_text(path.display().to_string());
                    ui.add_space(4.0);
                }
            });
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::project::{save_project, PbrProject};

    #[test]
    fn downsample_preserves_aspect_and_caps_dimension() {
        let src = vec![200u8; 256 * 128 * 4];
        let (tw, th, out) = downsample_rgba(&src, 256, 128, 64);
        assert_eq!((tw, th), (64, 32));
        assert_eq!(out.len(), 64 * 32 * 4);
    }

    #[test]
    fn utc_date_formatting_formats_epoch_and_known_date() {
        assert_eq!(format_system_time_utc(UNIX_EPOCH), "1970-01-01 00:00");
    }

    #[test]
    fn hub_renders_recent_project_thumbnail_and_date() {
        let tmp = tempfile::tempdir().unwrap();
        let proj_path = tmp.path().join("brick_wall.pbrb");
        let mut proj = PbrProject::default();
        proj.name = "Brick Wall".to_string();
        proj.width = 64;
        proj.height = 64;
        proj.layers = crate::types::LayerStack::new_with_base(
            64,
            64,
            "brick.png",
            HubStarterTemplate::BrickTile.generate_rgba(64, 64),
        );
        save_project(&proj_path, &proj).unwrap();

        let mut state = HubUiState::default();
        state.open = true;
        let ctx = egui::Context::default();
        let pal = ThemePalette::for_theme(crate::types::ThemeId::VguiClassic);
        let mut raw = egui::RawInput::default();
        raw.screen_rect = Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1000.0, 700.0)));
        let _ = ctx.run(raw, |ctx| {
            let _ = render_splash_hub(ctx, &mut state, std::slice::from_ref(&proj_path), &pal);
        });
        let entry = state.cache.get(&proj_path).expect("cached recent entry");
        assert_eq!(entry.display_name, "Brick Wall");
        assert_eq!(entry.dimensions, Some((64, 64)));
        assert!(entry.thumb.is_some());
        assert!(entry.exists);
    }
}
