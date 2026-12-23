use std::path::PathBuf;

use eframe::egui::{self, Align, Layout, Vec2};

use crate::preferences::{Preferences, PreferencesSection};
use crate::theme::{all_themes, theme_label, vgui_button, vgui_panel_frame, ThemePalette};
use crate::types::{
    ControlAction, ExportFormat, KeyBinding, LightPreset, ProjectionMode, ResizeFilter,
    UiScaleMode, WorkspaceLayoutMode,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PreferencesModalOutcome {
    pub changed: bool,
    pub reset_section: Option<PreferencesSection>,
    pub reset_all: bool,
    pub closed: bool,
}

pub fn action_label(action: ControlAction) -> &'static str {
    match action {
        ControlAction::FlyForward => "Fly Forward",
        ControlAction::FlyBackward => "Fly Backward",
        ControlAction::FlyLeft => "Fly Left",
        ControlAction::FlyRight => "Fly Right",
        ControlAction::FlyUp => "Fly Up",
        ControlAction::FlyDown => "Fly Down",
        ControlAction::ToggleNavMode => "Toggle Orbit/Fly",
        ControlAction::ResetCamera => "Reset Camera",
        ControlAction::FocusViewport => "Recenter / Frame Viewport",
        ControlAction::ToggleFullscreen => "Toggle Fullscreen (F11)",
        ControlAction::LightAzimPlus => "Light Azimuth +",
        ControlAction::LightAzimMinus => "Light Azimuth -",
        ControlAction::LightElevPlus => "Light Elevation +",
        ControlAction::LightElevMinus => "Light Elevation -",
        ControlAction::ToolPixel => "Tool: Pixel",
        ControlAction::ToolSoft => "Tool: Soft",
        ControlAction::ToolAlpha => "Tool: Alpha Stamp",
        ControlAction::ToolEraser => "Tool: Eraser",
        ControlAction::ToolMask => "Tool: Mask",
        ControlAction::ToolFill => "Tool: Flood Fill",
        ControlAction::ToolPicker => "Tool: Eyedropper",
        ControlAction::QuickColorPick => "Quick Color Pick (Substance P)",
        ControlAction::ToolLine => "Tool: Line",
        ControlAction::ToolRect => "Tool: Rect",
        ControlAction::ToolEllipse => "Tool: Ellipse",
        ControlAction::ToolSmudge => "Tool: Smudge",
        ControlAction::ToolGradient => "Tool: Gradient",
        ControlAction::ToolSelectRect => "Tool: Select Rect",
        ControlAction::ToolCloneStamp => "Tool: Clone Stamp",
        ControlAction::BrushSizeUp => "Brush Size +",
        ControlAction::BrushSizeDown => "Brush Size -",
        ControlAction::BrushOpacityUp => "Brush Flow / Opacity +",
        ControlAction::BrushOpacityDown => "Brush Flow / Opacity -",
        ControlAction::BrushHardnessUp => "Brush Hardness +",
        ControlAction::BrushHardnessDown => "Brush Hardness -",
        ControlAction::BrushAngleCw => "Brush Angle +15 deg",
        ControlAction::BrushAngleCcw => "Brush Angle -15 deg",
        ControlAction::ToggleSymmetryX => "Toggle Symmetry X",
        ControlAction::SwapColors => "Swap FG/BG",
        ControlAction::Undo => "Undo",
        ControlAction::Redo => "Redo",
        ControlAction::SaveProject => "Save .pbrb",
        ControlAction::SaveProjectAs => "Save .pbrb As...",
        ControlAction::QuickReExport => "Quick Re-Export",
        ControlAction::CopySelection => "Copy Selection",
        ControlAction::PasteSelection => "Paste Selection",
        ControlAction::ClearSelection => "Clear Selection",
        ControlAction::CaptureScreenshot3D => "3D Viewport Screenshot",
        ControlAction::SoloFinal => "Solo 1: Final",
        ControlAction::SoloDiffuse => "Solo 2: Diffuse",
        ControlAction::SoloHeight => "Solo 3: Height",
        ControlAction::SoloNormal => "Solo 4: Normal",
        ControlAction::SoloRoughness => "Solo 5: Roughness",
        ControlAction::SoloMetallic => "Solo 6: Metallic",
        ControlAction::SoloAo => "Solo 7: AO",
        ControlAction::SoloEmission => "Solo 8: Emission",
    }
}

pub fn format_binding(kb: KeyBinding) -> String {
    let mut parts = Vec::new();
    if kb.ctrl {
        parts.push("Ctrl".to_string());
    }
    if kb.shift {
        parts.push("Shift".to_string());
    }
    if kb.alt {
        parts.push("Alt".to_string());
    }
    parts.push(format!("{:?}", kb.key));
    parts.join("+")
}

pub fn layout_mode_label(mode: WorkspaceLayoutMode) -> &'static str {
    match mode {
        WorkspaceLayoutMode::SplitHorizontal => "Split Horizontal (3D | 2D)",
        WorkspaceLayoutMode::SplitVertical => "Split Vertical (3D / 2D)",
        WorkspaceLayoutMode::Viewport3DOnly => "3D Viewport Only",
        WorkspaceLayoutMode::Viewport2DOnly => "2D Canvas Only",
    }
}

pub fn render_preferences_modal(
    ctx: &egui::Context,
    prefs: &mut Preferences,
    section: &mut PreferencesSection,
    open: &mut bool,
    capturing_action: &mut Option<ControlAction>,
    pal: &ThemePalette,
) -> PreferencesModalOutcome {
    let mut outcome = PreferencesModalOutcome::default();
    if !*open {
        return outcome;
    }

    let screen = ctx.screen_rect();
    let max_w = (screen.width() - 24.0).max(260.0);
    let max_h = (screen.height() - 24.0).max(220.0);
    let def_w = 590.0_f32.min(max_w);
    let def_h = 500.0_f32.min(max_h);
    let scroll_max_h = (max_h - 140.0).max(96.0);

    let mut win_open = *open;
    let mut close_clicked = false;
    let mut edited = false;

    egui::Window::new("Preferences (Auto-Saved)")
        .open(&mut win_open)
        .resizable(true)
        .collapsible(false)
        .default_width(def_w)
        .default_height(def_h)
        .max_width(max_w)
        .max_height(max_h)
        .show(ctx, |ui| {
            // Section Tabs (wrapping for narrow windows)
            ui.horizontal_wrapped(|ui| {
                for &sec in PreferencesSection::all() {
                    if vgui_button(ui, sec.short_label(), *section == sec, pal).clicked() {
                        *section = sec;
                        if sec != PreferencesSection::ControlsShortcuts {
                            *capturing_action = None;
                        }
                    }
                }
            });
            ui.separator();

            ui.label(
                egui::RichText::new(section.label())
                    .strong()
                    .color(pal.accent),
            );
            ui.add_space(4.0);

            egui::ScrollArea::vertical()
                .max_height(scroll_max_h)
                .auto_shrink([false, false])
                .show(ui, |ui| match *section {
                    PreferencesSection::General => {
                        edited |= render_section_general(ui, prefs, pal);
                    }
                    PreferencesSection::UiScalingTheme => {
                        edited |= render_section_ui_scaling(ui, prefs, pal);
                    }
                    PreferencesSection::Viewport3D => {
                        edited |= render_section_viewport_3d(ui, prefs, pal);
                    }
                    PreferencesSection::PaintingTabletUndo => {
                        edited |= render_section_painting(ui, prefs, pal);
                    }
                    PreferencesSection::ControlsShortcuts => {
                        edited |= render_section_controls(ui, prefs, capturing_action, pal);
                    }
                    PreferencesSection::ExportDefaults => {
                        edited |= render_section_export(ui, prefs, pal);
                    }
                });

            ui.separator();

            // Footer Actions
            ui.horizontal_wrapped(|ui| {
                if vgui_button(ui, "Reset Section", false, pal).clicked() {
                    prefs.reset_section(*section);
                    *capturing_action = None;
                    outcome.reset_section = Some(*section);
                    edited = true;
                }
                if vgui_button(ui, "Reset All Defaults", false, pal).clicked() {
                    prefs.reset_to_defaults();
                    *capturing_action = None;
                    outcome.reset_all = true;
                    edited = true;
                }
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if vgui_button(ui, "Close", true, pal).clicked() {
                        close_clicked = true;
                    }
                });
            });
        });

    if edited {
        prefs.sanitize_finite();
        outcome.changed = true;
    }

    if !win_open || close_clicked {
        *open = false;
        *capturing_action = None;
        outcome.closed = true;
    }

    outcome
}

fn render_section_general(
    ui: &mut egui::Ui,
    prefs: &mut Preferences,
    pal: &ThemePalette,
) -> bool {
    let mut changed = false;

    vgui_panel_frame(pal, true).show(ui, |ui| {
        ui.label(
            egui::RichText::new("CANVAS & PROJECT DEFAULTS")
                .strong()
                .color(pal.accent),
        );
        ui.horizontal_wrapped(|ui| {
            ui.label("Default Size:");
            for sz in [64u32, 128, 256, 512, 1024] {
                let active = prefs.general.default_canvas_size == (sz, sz);
                if vgui_button(ui, &format!("{sz}x{sz}"), active, pal).clicked() {
                    prefs.general.default_canvas_size = (sz, sz);
                    changed = true;
                }
            }
        });
        ui.horizontal_wrapped(|ui| {
            ui.label("Width:");
            changed |= ui
                .add(
                    egui::DragValue::new(&mut prefs.general.default_canvas_size.0)
                        .range(1..=4096)
                        .suffix(" px"),
                )
                .changed();
            ui.label("Height:");
            changed |= ui
                .add(
                    egui::DragValue::new(&mut prefs.general.default_canvas_size.1)
                        .range(1..=4096)
                        .suffix(" px"),
                )
                .changed();
        });
        changed |= ui
            .checkbox(&mut prefs.general.default_seamless, "Default Seamless Wrap")
            .changed();
        changed |= ui
            .checkbox(
                &mut prefs.general.auto_recompute_pbr,
                "Auto-Recompute PBR Maps on Edit",
            )
            .on_hover_text(
                "When disabled, use the manual 'Recompute PBR' button to update derived maps on demand.",
            )
            .changed();
    });

    ui.add_space(4.0);
    vgui_panel_frame(pal, true).show(ui, |ui| {
        ui.label(
            egui::RichText::new("WORKSPACE LAYOUT")
                .strong()
                .color(pal.accent),
        );
        changed |= ui
            .checkbox(
                &mut prefs.general.remember_layout,
                "Remember Dock & Split Sizes Across Sessions",
            )
            .changed();

        ui.horizontal_wrapped(|ui| {
            ui.label("Layout Mode:");
            egui::ComboBox::from_id_salt("pref_layout_mode")
                .selected_text(layout_mode_label(prefs.general.layout_mode))
                .show_ui(ui, |ui| {
                    for mode in [
                        WorkspaceLayoutMode::SplitHorizontal,
                        WorkspaceLayoutMode::SplitVertical,
                        WorkspaceLayoutMode::Viewport3DOnly,
                        WorkspaceLayoutMode::Viewport2DOnly,
                    ] {
                        if ui
                            .selectable_label(
                                prefs.general.layout_mode == mode,
                                layout_mode_label(mode),
                            )
                            .clicked()
                        {
                            prefs.general.layout_mode = mode;
                            changed = true;
                        }
                    }
                });
        });

        changed |= ui
            .add(
                egui::Slider::new(&mut prefs.general.default_split_ratio, 0.20..=0.80)
                    .text("Split Ratio"),
            )
            .changed();
        changed |= ui
            .add(
                egui::Slider::new(&mut prefs.general.left_dock_width, 150.0..=480.0)
                    .text("Left Dock Width (px)"),
            )
            .changed();
        changed |= ui
            .add(
                egui::Slider::new(&mut prefs.general.right_dock_width, 220.0..=560.0)
                    .text("Right Dock Width (px)"),
            )
            .changed();
    });

    ui.add_space(4.0);
    vgui_panel_frame(pal, true).show(ui, |ui| {
        ui.label(
            egui::RichText::new("AUTOSAVE, PROXY & RECENT PROJECTS")
                .strong()
                .color(pal.accent),
        );
        ui.horizontal_wrapped(|ui| {
            ui.label("Auto-Save Interval:");
            changed |= ui
                .add(
                    egui::DragValue::new(&mut prefs.general.autosave_interval_secs)
                        .range(0..=3600)
                        .speed(5.0)
                        .suffix(" s"),
                )
                .on_hover_text("0 disables automatic recovery saves.")
                .changed();
            for (secs, lbl) in [(0u32, "Off"), (60, "60s"), (120, "120s"), (300, "300s")] {
                if vgui_button(
                    ui,
                    lbl,
                    prefs.general.autosave_interval_secs == secs,
                    pal,
                )
                .clicked()
                {
                    prefs.general.autosave_interval_secs = secs;
                    changed = true;
                }
            }
        });

        ui.horizontal_wrapped(|ui| {
            changed |= ui
                .add(
                    egui::Slider::new(&mut prefs.general.proxy_preview_threshold, 256..=4096)
                        .suffix(" px")
                        .text("Proxy Preview Threshold"),
                )
                .on_hover_text(
                    "Textures above this dimension use proxy resolution during active slider drags.",
                )
                .changed();
        });
        ui.horizontal_wrapped(|ui| {
            ui.label("Proxy Presets:");
            for px in [512u32, 1024, 2048] {
                if vgui_button(
                    ui,
                    &format!("{px}px"),
                    prefs.general.proxy_preview_threshold == px,
                    pal,
                )
                .clicked()
                {
                    prefs.general.proxy_preview_threshold = px;
                    changed = true;
                }
            }
        });

        ui.horizontal_wrapped(|ui| {
            ui.label(format!(
                "Recent Projects: {} saved",
                prefs.general.recent_projects.len()
            ));
            if ui
                .add_enabled(
                    !prefs.general.recent_projects.is_empty(),
                    egui::Button::new("Clear Recent Projects"),
                )
                .clicked()
            {
                prefs.general.recent_projects.clear();
                changed = true;
            }
        });
        for p in prefs.general.recent_projects.iter().take(4) {
            ui.label(
                egui::RichText::new(p.display().to_string())
                    .monospace()
                    .small()
                    .color(pal.text_muted),
            );
        }
    });

    changed
}

fn render_section_ui_scaling(
    ui: &mut egui::Ui,
    prefs: &mut Preferences,
    pal: &ThemePalette,
) -> bool {
    let mut changed = false;

    vgui_panel_frame(pal, true).show(ui, |ui| {
        ui.label(
            egui::RichText::new("THEME & COLOR ACCURACY")
                .strong()
                .color(pal.accent),
        );
        ui.horizontal_wrapped(|ui| {
            ui.label("Theme:");
            egui::ComboBox::from_id_salt("pref_theme_combo")
                .selected_text(theme_label(prefs.ui.theme))
                .show_ui(ui, |ui| {
                    for t in all_themes() {
                        if ui
                            .selectable_label(prefs.ui.theme == t, theme_label(t))
                            .clicked()
                        {
                            prefs.ui.theme = t;
                            changed = true;
                        }
                    }
                });
        });
        changed |= ui
            .checkbox(
                &mut prefs.ui.neutral_surround,
                "Neutral Viewport Surround (#505050)",
            )
            .changed();
    });

    ui.add_space(4.0);
    vgui_panel_frame(pal, true).show(ui, |ui| {
        ui.label(
            egui::RichText::new("UI SCALING & DENSITY")
                .strong()
                .color(pal.accent),
        );
        ui.horizontal_wrapped(|ui| {
            ui.label("Scale Mode:");
            if vgui_button(ui, "Auto (OS DPI)", prefs.ui.scale_mode == UiScaleMode::Auto, pal)
                .clicked()
            {
                prefs.ui.scale_mode = UiScaleMode::Auto;
                changed = true;
            }
            if vgui_button(
                ui,
                "Manual",
                prefs.ui.scale_mode == UiScaleMode::Manual,
                pal,
            )
            .clicked()
            {
                prefs.ui.scale_mode = UiScaleMode::Manual;
                changed = true;
            }
        });
        ui.add_enabled_ui(prefs.ui.scale_mode == UiScaleMode::Manual, |ui| {
            changed |= ui
                .add(
                    egui::Slider::new(&mut prefs.ui.manual_scale, 0.75..=2.0)
                        .step_by(0.05)
                        .text("Manual UI Scale"),
                )
                .changed();
        });
        changed |= ui
            .add(
                egui::Slider::new(&mut prefs.ui.text_scale, 0.85..=1.60)
                    .step_by(0.05)
                    .custom_formatter(|v, _| format!("{:.0}%", v * 100.0))
                    .text("Text Size"),
            )
            .changed();
        changed |= ui
            .checkbox(&mut prefs.ui.show_viewport_hud, "Show Viewport HUD Overlays")
            .changed();
        changed |= ui
            .checkbox(&mut prefs.ui.compact_mode, "Compact UI Spacing")
            .changed();
    });

    changed
}

fn render_section_viewport_3d(
    ui: &mut egui::Ui,
    prefs: &mut Preferences,
    pal: &ThemePalette,
) -> bool {
    let mut changed = false;

    vgui_panel_frame(pal, true).show(ui, |ui| {
        ui.label(
            egui::RichText::new("HARDWARE ACCELERATION & QUALITY")
                .strong()
                .color(pal.accent),
        );
        changed |= ui
            .checkbox(
                &mut prefs.viewport.hardware_acceleration,
                "Enable Hardware-Accelerated 3D Viewport (OpenGL)",
            )
            .on_hover_text("Disable to fall back to the pure-Rust CPU software rasterizer.")
            .changed();
        changed |= ui
            .add(
                egui::Slider::new(&mut prefs.viewport.render_scale, 0.5..=2.0)
                    .step_by(0.05)
                    .text("3D Render Scale"),
            )
            .changed();
        changed |= ui
            .checkbox(
                &mut prefs.viewport.default_nearest_filter,
                "Nearest-Neighbor Texture Filtering (Retro)",
            )
            .changed();
        changed |= ui
            .checkbox(&mut prefs.viewport.default_wireframe, "Show Wireframe Overlay")
            .changed();
    });

    ui.add_space(4.0);
    vgui_panel_frame(pal, true).show(ui, |ui| {
        ui.label(
            egui::RichText::new("CAMERA & LIGHTING DEFAULTS")
                .strong()
                .color(pal.accent),
        );
        ui.horizontal_wrapped(|ui| {
            ui.label("Projection:");
            if vgui_button(
                ui,
                "Perspective",
                prefs.viewport.default_projection == ProjectionMode::Perspective,
                pal,
            )
            .clicked()
            {
                prefs.viewport.default_projection = ProjectionMode::Perspective;
                changed = true;
            }
            if vgui_button(
                ui,
                "Orthographic",
                prefs.viewport.default_projection == ProjectionMode::Orthographic,
                pal,
            )
            .clicked()
            {
                prefs.viewport.default_projection = ProjectionMode::Orthographic;
                changed = true;
            }
        });
        changed |= ui
            .add(
                egui::Slider::new(&mut prefs.viewport.default_fov_deg, 20.0..=110.0)
                    .suffix("°")
                    .text("Default FOV"),
            )
            .changed();
        changed |= ui
            .add(
                egui::Slider::new(&mut prefs.viewport.default_fly_speed, 0.5..=25.0)
                    .suffix(" m/s")
                    .text("Default Fly Speed"),
            )
            .changed();
        ui.horizontal_wrapped(|ui| {
            ui.label("Light Preset:");
            egui::ComboBox::from_id_salt("pref_light_preset")
                .selected_text(format!("{:?}", prefs.viewport.default_light_preset))
                .show_ui(ui, |ui| {
                    for preset in [
                        LightPreset::Studio,
                        LightPreset::Hl2Warm,
                        LightPreset::IndustrialCool,
                        LightPreset::Unlit,
                        LightPreset::Custom,
                    ] {
                        if ui
                            .selectable_label(
                                prefs.viewport.default_light_preset == preset,
                                format!("{preset:?}"),
                            )
                            .clicked()
                        {
                            prefs.viewport.default_light_preset = preset;
                            changed = true;
                        }
                    }
                });
        });
    });

    changed
}

fn render_section_painting(
    ui: &mut egui::Ui,
    prefs: &mut Preferences,
    pal: &ThemePalette,
) -> bool {
    let mut changed = false;

    vgui_panel_frame(pal, true).show(ui, |ui| {
        ui.label(
            egui::RichText::new("BRUSH, FLOOD FILL & UNDO")
                .strong()
                .color(pal.accent),
        );
        changed |= ui
            .add(
                egui::Slider::new(&mut prefs.painting.default_brush_size, 1.0..=64.0)
                    .step_by(1.0)
                    .text("Default Brush Size (px)"),
            )
            .changed();
        changed |= ui
            .add(
                egui::Slider::new(&mut prefs.painting.default_brush_opacity, 0.05..=1.0)
                    .text("Default Brush Opacity"),
            )
            .changed();
        changed |= ui
            .add(
                egui::Slider::new(&mut prefs.painting.flood_tolerance, 0..=255)
                    .text("Flood Fill Tolerance"),
            )
            .changed();
        changed |= ui
            .add(
                egui::Slider::new(&mut prefs.painting.undo_max_steps, 5..=200)
                    .text("Undo Max Steps"),
            )
            .changed();
        changed |= ui
            .checkbox(&mut prefs.painting.show_grid_2d, "Show 2D Pixel Grid")
            .changed();
    });

    ui.add_space(4.0);
    vgui_panel_frame(pal, true).show(ui, |ui| {
        ui.label(
            egui::RichText::new("TABLET & PEN PRESSURE")
                .strong()
                .color(pal.accent),
        );
        changed |= ui
            .checkbox(
                &mut prefs.painting.tablet.pressure_to_size,
                "Pressure -> Size",
            )
            .changed();
        changed |= ui
            .add(
                egui::Slider::new(&mut prefs.painting.tablet.min_size_scale, 0.0..=1.0)
                    .text("Min Size Factor"),
            )
            .changed();
        changed |= ui
            .checkbox(
                &mut prefs.painting.tablet.pressure_to_opacity,
                "Pressure -> Opacity",
            )
            .changed();
        changed |= ui
            .add(
                egui::Slider::new(&mut prefs.painting.tablet.min_opacity_scale, 0.0..=1.0)
                    .text("Min Opacity Factor"),
            )
            .changed();
        changed |= ui
            .add(
                egui::Slider::new(&mut prefs.painting.tablet.smoothing, 0.0..=0.98)
                    .text("Stroke Smoothing"),
            )
            .changed();
        changed |= ui
            .add(
                egui::Slider::new(&mut prefs.painting.tablet.curve_gamma, 0.1..=4.0)
                    .text("Pressure Curve Gamma"),
            )
            .changed();

        let mut override_on = prefs.painting.tablet.manual_pressure_override.is_some();
        if ui
            .checkbox(&mut override_on, "Manual Pressure Override")
            .changed()
        {
            prefs.painting.tablet.manual_pressure_override =
                if override_on { Some(0.65) } else { None };
            changed = true;
        }
        if let Some(ref mut ov) = prefs.painting.tablet.manual_pressure_override {
            changed |= ui.add(egui::Slider::new(ov, 0.0..=1.0).text("Pressure")).changed();
        }
    });

    changed
}

fn render_section_controls(
    ui: &mut egui::Ui,
    prefs: &mut Preferences,
    capturing_action: &mut Option<ControlAction>,
    pal: &ThemePalette,
) -> bool {
    let mut changed = false;

    ui.horizontal_wrapped(|ui| {
        ui.label(
            egui::RichText::new(format!(
                "Saved in {}",
                Preferences::default_config_path().display()
            ))
            .monospace()
            .small()
            .color(pal.text_muted),
        );
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if vgui_button(ui, "Reset Controls", false, pal).clicked() {
                prefs.controls.reset_to_defaults();
                *capturing_action = None;
                changed = true;
            }
        });
    });

    if let Some(act) = *capturing_action {
        ui.add_space(2.0);
        ui.label(
            egui::RichText::new(format!(
                "Press any key (+Ctrl/Shift/Alt) to bind '{}' — Esc to cancel",
                action_label(act)
            ))
            .strong()
            .color(pal.accent_bright),
        );
    }

    ui.add_space(4.0);
    let search_id = egui::Id::new("prefs_controls_search_query");
    let mut search_query = ui
        .data_mut(|d| d.get_temp::<String>(search_id))
        .unwrap_or_default();
    ui.horizontal(|ui| {
        ui.label("Search:");
        ui.add(
            egui::TextEdit::singleline(&mut search_query)
                .desired_width((ui.available_width() - 48.0).max(120.0))
                .hint_text("Filter action or key (e.g. orbit, ctrl+s, brush)..."),
        );
        if !search_query.is_empty() && vgui_button(ui, "×", false, pal).clicked() {
            search_query.clear();
        }
    });
    ui.data_mut(|d| d.insert_temp(search_id, search_query.clone()));

    let q_lower = search_query.trim().to_ascii_lowercase();
    ui.add_space(4.0);
    let actions: Vec<ControlAction> = prefs
        .controls
        .bindings
        .keys()
        .copied()
        .filter(|&act| {
            if q_lower.is_empty() {
                return true;
            }
            let lbl = action_label(act).to_ascii_lowercase();
            let kb_str = format_binding(prefs.controls.binding_for(act)).to_ascii_lowercase();
            lbl.contains(&q_lower) || kb_str.contains(&q_lower)
        })
        .collect();
    if actions.is_empty() {
        ui.label(
            egui::RichText::new("No controls match your filter.")
                .small()
                .color(pal.text_muted),
        );
    } else {
        egui::Grid::new("prefs_controls_grid")
            .num_columns(3)
            .striped(true)
            .spacing(Vec2::new(10.0, 4.0))
            .show(ui, |ui| {
                for act in actions {
                    let kb = prefs.controls.binding_for(act);
                    let capturing = *capturing_action == Some(act);
                    ui.label(action_label(act));
                    ui.label(
                        egui::RichText::new(format_binding(kb))
                            .monospace()
                            .color(pal.accent),
                    );
                    let btn_lbl = if capturing { "Press key..." } else { "Rebind" };
                    if vgui_button(ui, btn_lbl, capturing, pal).clicked() {
                        *capturing_action = Some(act);
                    }
                    ui.end_row();
                }
            });
    }

    changed
}

fn render_section_export(
    ui: &mut egui::Ui,
    prefs: &mut Preferences,
    pal: &ThemePalette,
) -> bool {
    let mut changed = false;

    vgui_panel_frame(pal, true).show(ui, |ui| {
        ui.label(
            egui::RichText::new("EXPORT DEFAULTS")
                .strong()
                .color(pal.accent),
        );
        ui.horizontal_wrapped(|ui| {
            ui.label("Default Format:");
            for (fmt, lbl) in [
                (ExportFormat::Png, "PNG"),
                (ExportFormat::Jpg, "JPG"),
                (ExportFormat::Bmp, "BMP"),
                (ExportFormat::Tga, "TGA"),
            ] {
                if vgui_button(ui, lbl, prefs.export.default_format == fmt, pal).clicked() {
                    prefs.export.default_format = fmt;
                    changed = true;
                }
            }
        });
        ui.horizontal_wrapped(|ui| {
            ui.label("Default Asset Name:");
            changed |= ui
                .text_edit_singleline(&mut prefs.export.default_asset_name)
                .changed();
        });
        ui.horizontal_wrapped(|ui| {
            ui.label("Default Godot Prefix:");
            changed |= ui
                .text_edit_singleline(&mut prefs.export.default_godot_prefix)
                .changed();
        });
        changed |= ui
            .checkbox(
                &mut prefs.export.include_pbrb_in_pack,
                "Include .pbrb Project in 'Export All Pack'",
            )
            .changed();

        ui.horizontal_wrapped(|ui| {
            ui.label("Default Resize Filter:");
            if vgui_button(
                ui,
                "Nearest",
                prefs.export.default_resize_filter == ResizeFilter::Nearest,
                pal,
            )
            .clicked()
            {
                prefs.export.default_resize_filter = ResizeFilter::Nearest;
                changed = true;
            }
            if vgui_button(
                ui,
                "Bilinear",
                prefs.export.default_resize_filter == ResizeFilter::Bilinear,
                pal,
            )
            .clicked()
            {
                prefs.export.default_resize_filter = ResizeFilter::Bilinear;
                changed = true;
            }
        });

        let mut last_dir_str = prefs
            .export
            .last_export_dir
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_default();
        ui.horizontal_wrapped(|ui| {
            ui.label("Last Export Dir:");
            if ui.text_edit_singleline(&mut last_dir_str).changed() {
                let trimmed = last_dir_str.trim();
                prefs.export.last_export_dir = if trimmed.is_empty() {
                    None
                } else {
                    Some(PathBuf::from(trimmed))
                };
                changed = true;
            }
            if prefs.export.last_export_dir.is_some()
                && vgui_button(ui, "Clear", false, pal).clicked()
            {
                prefs.export.last_export_dir = None;
                changed = true;
            }
        });
    });

    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::ThemeId;

    #[test]
    fn preferences_modal_renders_all_six_sections_in_narrow_viewport_without_overflow() {
        let ctx = egui::Context::default();
        let mut prefs = Preferences::default();
        let pal = ThemePalette::for_theme(ThemeId::VguiClassic);
        let mut capturing = None;

        for &sec in PreferencesSection::all() {
            let mut active_sec = sec;
            let mut open = true;
            let mut raw = egui::RawInput::default();
            raw.screen_rect = Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::Vec2::new(640.0, 480.0),
            ));

            let mut outcome = PreferencesModalOutcome::default();
            let full = ctx.run(raw, |ctx| {
                outcome = render_preferences_modal(
                    ctx,
                    &mut prefs,
                    &mut active_sec,
                    &mut open,
                    &mut capturing,
                    &pal,
                );
            });
            assert!(!full.shapes.is_empty(), "section {sec:?} emitted no shapes");
            assert!(open);
            assert!(!outcome.closed);
        }
    }

    #[test]
    fn preferences_modal_closed_returns_empty_outcome() {
        let ctx = egui::Context::default();
        let mut prefs = Preferences::default();
        let pal = ThemePalette::for_theme(ThemeId::NeutralDark);
        let mut sec = PreferencesSection::General;
        let mut open = false;
        let mut capturing = None;
        let mut outcome = PreferencesModalOutcome::default();
        let _ = ctx.run(egui::RawInput::default(), |ctx| {
            outcome = render_preferences_modal(
                ctx,
                &mut prefs,
                &mut sec,
                &mut open,
                &mut capturing,
                &pal,
            );
        });
        assert_eq!(outcome, PreferencesModalOutcome::default());
    }
}
