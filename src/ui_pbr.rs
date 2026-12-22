use eframe::egui;

use crate::presets::MaterialPreset;
use crate::theme::{vgui_button, vgui_panel_frame, ThemePalette};
use crate::types::{
    ChannelId, ChannelMask, ChannelParams, ColorMaskRule, ColorMatchSpace, HeightAlgorithm,
    NormalAlgorithm, NormalFilterKernel, NormalKernel, PbrGeneratorOptions, ThemeId,
    MAX_COLOR_MASK_RULES,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PbrPanelOutcome {
    pub params_changed: bool,
    pub options_changed: bool,
    pub channels_changed: bool,
    pub dragging_slider: bool,
    pub solo_changed: bool,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct PbrRulesPanelOutcome {
    pub base: PbrPanelOutcome,
    pub rules_changed: bool,
    pub pick_rule_color_idx: Option<usize>,
    pub apply_preset: Option<MaterialPreset>,
    pub save_preset_requested: bool,
    pub load_preset_requested: bool,
}

#[derive(Debug, Clone, Default)]
pub struct PbrRulesUiState {
    pub selected_preset_idx: usize,
}

const MASK_DIFFUSE_NORMAL: ChannelMask = ChannelMask {
    diffuse: true,
    height: false,
    normal: true,
    roughness: false,
    metallic: false,
    ao: false,
    emission: false,
};

const MASK_PBR_CORE: ChannelMask = ChannelMask {
    diffuse: true,
    height: false,
    normal: true,
    roughness: true,
    metallic: true,
    ao: true,
    emission: false,
};

fn slider_f32(
    ui: &mut egui::Ui,
    val: &mut f32,
    default_val: f32,
    range: std::ops::RangeInclusive<f32>,
    label: &str,
    changed: &mut bool,
    dragging: &mut bool,
) {
    let resp = ui
        .add(egui::Slider::new(val, range).text(label))
        .on_hover_text(format!("Right-click to reset ({default_val:.2})"));
    if resp.secondary_clicked() {
        *val = default_val;
        *changed = true;
    }
    *changed |= resp.changed();
    *dragging |= resp.dragged();
}

fn slider_u32(
    ui: &mut egui::Ui,
    val: &mut u32,
    default_val: u32,
    range: std::ops::RangeInclusive<u32>,
    label: &str,
    changed: &mut bool,
    dragging: &mut bool,
) {
    let resp = ui
        .add(egui::Slider::new(val, range).text(label))
        .on_hover_text(format!("Right-click to reset ({default_val})"));
    if resp.secondary_clicked() {
        *val = default_val;
        *changed = true;
    }
    *changed |= resp.changed();
    *dragging |= resp.dragged();
}

struct ChannelSectionOutcome {
    reset_clicked: bool,
    channels_changed: bool,
    solo_changed: bool,
}

fn render_channel_section(
    ui: &mut egui::Ui,
    id_salt: &str,
    title: &str,
    channel: ChannelId,
    enabled: &mut bool,
    solo: &mut Option<&mut ChannelId>,
    pal: &ThemePalette,
    add_contents: impl FnOnce(&mut egui::Ui),
) -> ChannelSectionOutcome {
    let mut header = ChannelSectionOutcome {
        reset_clicked: false,
        channels_changed: false,
        solo_changed: false,
    };
    vgui_panel_frame(pal, true).show(ui, |ui| {
        let id = ui.make_persistent_id(id_salt);
        let default_open = matches!(
            channel,
            ChannelId::Diffuse | ChannelId::Height | ChannelId::Normal
        );
        let mut state = egui::collapsing_header::CollapsingState::load_with_default_open(
            ui.ctx(),
            id,
            default_open,
        );
        ui.horizontal(|ui| {
            let toggle_glyph = if state.is_open() { "[-]" } else { "[+]" };
            if vgui_button(ui, toggle_glyph, false, pal).clicked() {
                state.toggle(ui);
            }
            let title_color = if *enabled {
                pal.accent
            } else {
                pal.text_disabled
            };
            if ui
                .add(
                    egui::Label::new(egui::RichText::new(title).strong().color(title_color))
                        .sense(egui::Sense::click()),
                )
                .clicked()
            {
                state.toggle(ui);
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.checkbox(enabled, "Enabled").changed() {
                    header.channels_changed = true;
                }
                if vgui_button(ui, "R", false, pal)
                    .on_hover_text("Reset this channel's parameters to defaults")
                    .clicked()
                {
                    header.reset_clicked = true;
                }
                if let Some(ref mut solo_ch) = solo {
                    let is_solo = **solo_ch == channel;
                    if vgui_button(ui, "Solo", is_solo, pal)
                        .on_hover_text(
                            "Solo this channel in 3D & 2D viewports (click again for Final)",
                        )
                        .clicked()
                    {
                        **solo_ch = if is_solo { ChannelId::Final } else { channel };
                        header.solo_changed = true;
                    }
                }
            });
        });
        state.show_body_unindented(ui, |ui| {
            ui.add_space(2.0);
            ui.add_enabled_ui(*enabled, add_contents);
        });
    });
    ui.add_space(4.0);
    header
}

/// Renders the expanded 7-channel PBR generator inspector tab with per-channel enable toggles,
/// quick mask presets, all `ChannelParams` and `PbrGeneratorOptions` controls, and active slider
/// drag reporting for R1 proxy-resolution live previews.
pub fn render_pbr_gen_tab(
    ui: &mut egui::Ui,
    params: &mut ChannelParams,
    options: &mut PbrGeneratorOptions,
    mask: &mut ChannelMask,
    pal: &ThemePalette,
) -> PbrPanelOutcome {
    render_pbr_gen_tab_ex(ui, params, options, mask, None, pal)
}

/// Extended version of `render_pbr_gen_tab` that also exposes per-channel `[Solo]` buttons
/// bound to `solo` and per-channel `[R]` reset buttons + right-click slider resets.
pub fn render_pbr_gen_tab_ex(
    ui: &mut egui::Ui,
    params: &mut ChannelParams,
    options: &mut PbrGeneratorOptions,
    mask: &mut ChannelMask,
    mut solo: Option<&mut ChannelId>,
    pal: &ThemePalette,
) -> PbrPanelOutcome {
    let mut outcome = PbrPanelOutcome::default();
    let d_params = ChannelParams::default();
    let d_opts = PbrGeneratorOptions::default();

    // Quick Channel Mask Bar + Seamless & Reset
    vgui_panel_frame(pal, true).show(ui, |ui| {
        ui.label(
            egui::RichText::new("MATERIAL CHANNELS")
                .strong()
                .color(pal.accent),
        );
        ui.horizontal_wrapped(|ui| {
            if vgui_button(ui, "All", *mask == ChannelMask::all(), pal).clicked() {
                *mask = ChannelMask::all();
                outcome.channels_changed = true;
            }
            if vgui_button(ui, "Diffuse+Normal", *mask == MASK_DIFFUSE_NORMAL, pal).clicked() {
                *mask = MASK_DIFFUSE_NORMAL;
                outcome.channels_changed = true;
            }
            if vgui_button(ui, "PBR Core", *mask == MASK_PBR_CORE, pal).clicked() {
                *mask = MASK_PBR_CORE;
                outcome.channels_changed = true;
            }
        });
        ui.horizontal_wrapped(|ui| {
            if ui
                .checkbox(&mut params.seamless, "Seamless Wrap Derivation")
                .changed()
            {
                outcome.params_changed = true;
            }
            if vgui_button(ui, "Reset PBR Options", false, pal).clicked() {
                *options = PbrGeneratorOptions::default();
                outcome.options_changed = true;
            }
        });
    });
    ui.add_space(4.0);

    // 1. Diffuse / Albedo
    let sec = render_channel_section(
        ui,
        "pbr_sec_diffuse",
        "DIFFUSE [RGB8]",
        ChannelId::Diffuse,
        &mut mask.diffuse,
        &mut solo,
        pal,
        |ui| {
            slider_f32(
                ui,
                &mut options.diffuse_deshadow,
                d_opts.diffuse_deshadow,
                0.0..=1.0,
                "De-Shadow",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
            slider_f32(
                ui,
                &mut options.diffuse_ao_bake,
                d_opts.diffuse_ao_bake,
                0.0..=1.0,
                "AO Bake",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
            slider_f32(
                ui,
                &mut options.diffuse_saturation,
                d_opts.diffuse_saturation,
                0.0..=2.0,
                "Saturation",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
            slider_f32(
                ui,
                &mut options.diffuse_brightness,
                d_opts.diffuse_brightness,
                0.0..=2.0,
                "Brightness",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
            slider_u32(
                ui,
                &mut options.diffuse_blur_radius,
                d_opts.diffuse_blur_radius,
                0..=16,
                "Blur Radius",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
            slider_f32(
                ui,
                &mut options.diffuse_sharpen,
                d_opts.diffuse_sharpen,
                0.0..=3.0,
                "Sharpen",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
        },
    );
    outcome.channels_changed |= sec.channels_changed;
    outcome.solo_changed |= sec.solo_changed;
    if sec.reset_clicked {
        options.diffuse_deshadow = d_opts.diffuse_deshadow;
        options.diffuse_ao_bake = d_opts.diffuse_ao_bake;
        options.diffuse_saturation = d_opts.diffuse_saturation;
        options.diffuse_brightness = d_opts.diffuse_brightness;
        options.diffuse_blur_radius = d_opts.diffuse_blur_radius;
        options.diffuse_sharpen = d_opts.diffuse_sharpen;
        outcome.options_changed = true;
    }

    // 2. Height
    let sec = render_channel_section(
        ui,
        "pbr_sec_height",
        "HEIGHT [R16]",
        ChannelId::Height,
        &mut mask.height,
        &mut solo,
        pal,
        |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label("Algorithm:");
                let h_lbl = match options.height_algorithm {
                    HeightAlgorithm::Luminance => "Luminance",
                    HeightAlgorithm::MultiScaleRelief => "Multi-Scale Relief",
                    HeightAlgorithm::NormalToHeight => "Normal to Height",
                    HeightAlgorithm::NeuralOnnx => "Neural (ONNX)",
                };
                egui::ComboBox::from_id_salt("pbr_height_algo_combo")
                    .selected_text(h_lbl)
                    .show_ui(ui, |ui| {
                        for (algo, lbl) in [
                            (HeightAlgorithm::Luminance, "Luminance"),
                            (HeightAlgorithm::MultiScaleRelief, "Multi-Scale Relief"),
                            (HeightAlgorithm::NormalToHeight, "Normal to Height"),
                            (HeightAlgorithm::NeuralOnnx, "Neural (ONNX)"),
                        ] {
                            if ui
                                .selectable_label(options.height_algorithm == algo, lbl)
                                .clicked()
                            {
                                options.height_algorithm = algo;
                                outcome.options_changed = true;
                            }
                        }
                    });
            });
            if options.height_algorithm == HeightAlgorithm::NeuralOnnx {
                ui.label(
                    egui::RichText::new(
                        "2D image-to-height ONNX (recommended: Depth-Anything-V2-Small, Apache-2.0, in models/). Falls back to Multi-Scale Relief if absent.",
                    )
                    .small()
                    .color(pal.text_muted),
                );
            }
            slider_f32(
                ui,
                &mut params.height_contrast,
                d_params.height_contrast,
                0.2..=2.5,
                "Contrast",
                &mut outcome.params_changed,
                &mut outcome.dragging_slider,
            );
            slider_f32(
                ui,
                &mut params.height_detail,
                d_params.height_detail,
                0.0..=1.5,
                "Detail Mix",
                &mut outcome.params_changed,
                &mut outcome.dragging_slider,
            );
            outcome.params_changed |= ui
                .checkbox(&mut params.height_invert, "Invert Height")
                .changed();
            slider_f32(
                ui,
                &mut options.height_black_level,
                d_opts.height_black_level,
                0.0..=0.95,
                "Black Level",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
            slider_f32(
                ui,
                &mut options.height_white_level,
                d_opts.height_white_level,
                0.05..=1.0,
                "White Level",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
            slider_u32(
                ui,
                &mut options.height_blur_radius,
                d_opts.height_blur_radius,
                0..=16,
                "Blur Radius",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
            slider_f32(
                ui,
                &mut options.height_sharpen,
                d_opts.height_sharpen,
                0.0..=3.0,
                "Sharpen",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
            slider_f32(
                ui,
                &mut options.height_highpass_mix,
                d_opts.height_highpass_mix,
                0.0..=1.0,
                "Highpass Mix",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
        },
    );
    outcome.channels_changed |= sec.channels_changed;
    outcome.solo_changed |= sec.solo_changed;
    if sec.reset_clicked {
        params.height_contrast = d_params.height_contrast;
        params.height_detail = d_params.height_detail;
        params.height_invert = d_params.height_invert;
        options.height_black_level = d_opts.height_black_level;
        options.height_white_level = d_opts.height_white_level;
        options.height_blur_radius = d_opts.height_blur_radius;
        options.height_sharpen = d_opts.height_sharpen;
        options.height_highpass_mix = d_opts.height_highpass_mix;
        outcome.params_changed = true;
        outcome.options_changed = true;
    }

    // 3. Normal
    let sec = render_channel_section(
        ui,
        "pbr_sec_normal",
        "NORMAL [RGB8]",
        ChannelId::Normal,
        &mut mask.normal,
        &mut solo,
        pal,
        |ui| {
            slider_f32(
                ui,
                &mut params.normal_strength,
                d_params.normal_strength,
                0.0..=6.0,
                "Strength",
                &mut outcome.params_changed,
                &mut outcome.dragging_slider,
            );
            let active_kernel = options.normal_kernel_override.unwrap_or(match params.normal_kernel {
                NormalKernel::Sobel => NormalFilterKernel::Sobel,
                NormalKernel::Scharr => NormalFilterKernel::Scharr,
            });
            let active_normal_algo = match options.normal_algorithm {
                NormalAlgorithm::MultiScale => NormalAlgorithm::MultiScale,
                NormalAlgorithm::NeuralOnnx => NormalAlgorithm::NeuralOnnx,
                NormalAlgorithm::FromHeight(_) => NormalAlgorithm::FromHeight(active_kernel),
            };
            let n_lbl = match active_normal_algo {
                NormalAlgorithm::FromHeight(NormalFilterKernel::Sobel) => "From Height: Sobel",
                NormalAlgorithm::FromHeight(NormalFilterKernel::Scharr) => "From Height: Scharr",
                NormalAlgorithm::FromHeight(NormalFilterKernel::Prewitt) => "From Height: Prewitt",
                NormalAlgorithm::MultiScale => "Multi-Scale Normal",
                NormalAlgorithm::NeuralOnnx => "Neural (ONNX)",
            };
            ui.horizontal_wrapped(|ui| {
                ui.label("Algorithm:");
                egui::ComboBox::from_id_salt("pbr_normal_algo_combo")
                    .selected_text(n_lbl)
                    .show_ui(ui, |ui| {
                        for (algo, lbl) in [
                            (
                                NormalAlgorithm::FromHeight(NormalFilterKernel::Sobel),
                                "From Height: Sobel",
                            ),
                            (
                                NormalAlgorithm::FromHeight(NormalFilterKernel::Scharr),
                                "From Height: Scharr",
                            ),
                            (
                                NormalAlgorithm::FromHeight(NormalFilterKernel::Prewitt),
                                "From Height: Prewitt",
                            ),
                            (NormalAlgorithm::MultiScale, "Multi-Scale Normal"),
                            (NormalAlgorithm::NeuralOnnx, "Neural (ONNX)"),
                        ] {
                            if ui
                                .selectable_label(active_normal_algo == algo, lbl)
                                .clicked()
                            {
                                options.normal_algorithm = algo;
                                match algo {
                                    NormalAlgorithm::FromHeight(NormalFilterKernel::Sobel) => {
                                        params.normal_kernel = NormalKernel::Sobel;
                                        options.normal_kernel_override = None;
                                        outcome.params_changed = true;
                                    }
                                    NormalAlgorithm::FromHeight(NormalFilterKernel::Scharr) => {
                                        params.normal_kernel = NormalKernel::Scharr;
                                        options.normal_kernel_override = None;
                                        outcome.params_changed = true;
                                    }
                                    NormalAlgorithm::FromHeight(NormalFilterKernel::Prewitt) => {
                                        options.normal_kernel_override =
                                            Some(NormalFilterKernel::Prewitt);
                                    }
                                    NormalAlgorithm::MultiScale | NormalAlgorithm::NeuralOnnx => {
                                        options.normal_kernel_override = None;
                                    }
                                }
                                outcome.options_changed = true;
                            }
                        }
                    });
            });
            if options.normal_algorithm == NormalAlgorithm::NeuralOnnx {
                ui.label(
                    egui::RichText::new(
                        "2D image-to-normal ONNX in models/ (falls back to Scharr if absent).",
                    )
                    .small()
                    .color(pal.text_muted),
                );
            }
            outcome.params_changed |= ui
                .checkbox(&mut params.normal_flip_y, "Flip Y (DX)")
                .changed();
            slider_f32(
                ui,
                &mut options.normal_detail_strength,
                d_opts.normal_detail_strength,
                0.0..=4.0,
                "Detail Strength",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
            slider_u32(
                ui,
                &mut options.normal_detail_radius,
                d_opts.normal_detail_radius,
                1..=4,
                "Detail Radius",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
            slider_u32(
                ui,
                &mut options.normal_blur_radius,
                d_opts.normal_blur_radius,
                0..=16,
                "Blur Radius",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
            slider_f32(
                ui,
                &mut options.normal_sharpen,
                d_opts.normal_sharpen,
                0.0..=3.0,
                "Sharpen",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
        },
    );
    outcome.channels_changed |= sec.channels_changed;
    outcome.solo_changed |= sec.solo_changed;
    if sec.reset_clicked {
        params.normal_strength = d_params.normal_strength;
        params.normal_kernel = d_params.normal_kernel;
        params.normal_flip_y = d_params.normal_flip_y;
        options.normal_kernel_override = d_opts.normal_kernel_override;
        options.normal_detail_strength = d_opts.normal_detail_strength;
        options.normal_detail_radius = d_opts.normal_detail_radius;
        options.normal_blur_radius = d_opts.normal_blur_radius;
        options.normal_sharpen = d_opts.normal_sharpen;
        outcome.params_changed = true;
        outcome.options_changed = true;
    }

    // 4. Roughness
    let sec = render_channel_section(
        ui,
        "pbr_sec_roughness",
        "ROUGHNESS [ORM.G]",
        ChannelId::Roughness,
        &mut mask.roughness,
        &mut solo,
        pal,
        |ui| {
            slider_f32(
                ui,
                &mut params.roughness_base,
                d_params.roughness_base,
                0.04..=1.0,
                "Base Level",
                &mut outcome.params_changed,
                &mut outcome.dragging_slider,
            );
            slider_f32(
                ui,
                &mut params.roughness_contrast,
                d_params.roughness_contrast,
                0.2..=2.5,
                "Contrast",
                &mut outcome.params_changed,
                &mut outcome.dragging_slider,
            );
            outcome.params_changed |= ui
                .checkbox(&mut params.roughness_invert, "Invert (Dark = Rough)")
                .changed();
            slider_f32(
                ui,
                &mut options.roughness_slope_influence,
                d_opts.roughness_slope_influence,
                0.0..=2.0,
                "Slope Influence",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
            slider_f32(
                ui,
                &mut options.roughness_cavity_influence,
                d_opts.roughness_cavity_influence,
                0.0..=2.0,
                "Cavity Influence",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
            slider_f32(
                ui,
                &mut options.roughness_min,
                d_opts.roughness_min,
                0.04..=0.95,
                "Min Roughness",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
            slider_f32(
                ui,
                &mut options.roughness_max,
                d_opts.roughness_max,
                0.05..=1.0,
                "Max Roughness",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
            slider_u32(
                ui,
                &mut options.roughness_blur_radius,
                d_opts.roughness_blur_radius,
                0..=16,
                "Blur Radius",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
            slider_f32(
                ui,
                &mut options.roughness_sharpen,
                d_opts.roughness_sharpen,
                0.0..=3.0,
                "Sharpen",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
        },
    );
    outcome.channels_changed |= sec.channels_changed;
    outcome.solo_changed |= sec.solo_changed;
    if sec.reset_clicked {
        params.roughness_base = d_params.roughness_base;
        params.roughness_contrast = d_params.roughness_contrast;
        params.roughness_invert = d_params.roughness_invert;
        options.roughness_slope_influence = d_opts.roughness_slope_influence;
        options.roughness_cavity_influence = d_opts.roughness_cavity_influence;
        options.roughness_min = d_opts.roughness_min;
        options.roughness_max = d_opts.roughness_max;
        options.roughness_blur_radius = d_opts.roughness_blur_radius;
        options.roughness_sharpen = d_opts.roughness_sharpen;
        outcome.params_changed = true;
        outcome.options_changed = true;
    }

    // 5. Metallic
    let sec = render_channel_section(
        ui,
        "pbr_sec_metallic",
        "METALLIC [ORM.B]",
        ChannelId::Metallic,
        &mut mask.metallic,
        &mut solo,
        pal,
        |ui| {
            slider_f32(
                ui,
                &mut params.metallic_threshold,
                d_params.metallic_threshold,
                0.0..=1.0,
                "Threshold",
                &mut outcome.params_changed,
                &mut outcome.dragging_slider,
            );
            slider_f32(
                ui,
                &mut params.metallic_fuzz,
                d_params.metallic_fuzz,
                0.01..=0.5,
                "Fuzziness",
                &mut outcome.params_changed,
                &mut outcome.dragging_slider,
            );
            outcome.options_changed |= ui
                .checkbox(&mut options.metallic_invert, "Invert Metallic")
                .changed();
            slider_f32(
                ui,
                &mut options.metallic_sat_weight,
                d_opts.metallic_sat_weight,
                0.0..=1.0,
                "Saturation Weight",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
            slider_f32(
                ui,
                &mut options.metallic_scale,
                d_opts.metallic_scale,
                0.0..=2.0,
                "Metallic Scale",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
            slider_u32(
                ui,
                &mut options.metallic_blur_radius,
                d_opts.metallic_blur_radius,
                0..=16,
                "Blur Radius",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
            slider_f32(
                ui,
                &mut options.metallic_sharpen,
                d_opts.metallic_sharpen,
                0.0..=3.0,
                "Sharpen",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
        },
    );
    outcome.channels_changed |= sec.channels_changed;
    outcome.solo_changed |= sec.solo_changed;
    if sec.reset_clicked {
        params.metallic_threshold = d_params.metallic_threshold;
        params.metallic_fuzz = d_params.metallic_fuzz;
        options.metallic_invert = d_opts.metallic_invert;
        options.metallic_sat_weight = d_opts.metallic_sat_weight;
        options.metallic_scale = d_opts.metallic_scale;
        options.metallic_blur_radius = d_opts.metallic_blur_radius;
        options.metallic_sharpen = d_opts.metallic_sharpen;
        outcome.params_changed = true;
        outcome.options_changed = true;
    }

    // 6. Ambient Occlusion
    let sec = render_channel_section(
        ui,
        "pbr_sec_ao",
        "AO [ORM.R]",
        ChannelId::Ao,
        &mut mask.ao,
        &mut solo,
        pal,
        |ui| {
            slider_f32(
                ui,
                &mut params.ao_intensity,
                d_params.ao_intensity,
                0.0..=2.5,
                "Intensity",
                &mut outcome.params_changed,
                &mut outcome.dragging_slider,
            );
            slider_f32(
                ui,
                &mut params.ao_bias,
                d_params.ao_bias,
                0.0..=1.0,
                "Bias",
                &mut outcome.params_changed,
                &mut outcome.dragging_slider,
            );
            slider_u32(
                ui,
                &mut options.ao_radius,
                d_opts.ao_radius,
                1..=8,
                "Horizon Radius",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
            slider_f32(
                ui,
                &mut options.ao_power,
                d_opts.ao_power,
                0.25..=4.0,
                "AO Power",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
            slider_u32(
                ui,
                &mut options.ao_blur_radius,
                d_opts.ao_blur_radius,
                0..=16,
                "Blur Radius",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
            slider_f32(
                ui,
                &mut options.ao_sharpen,
                d_opts.ao_sharpen,
                0.0..=3.0,
                "Sharpen",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
        },
    );
    outcome.channels_changed |= sec.channels_changed;
    outcome.solo_changed |= sec.solo_changed;
    if sec.reset_clicked {
        params.ao_intensity = d_params.ao_intensity;
        params.ao_bias = d_params.ao_bias;
        options.ao_radius = d_opts.ao_radius;
        options.ao_power = d_opts.ao_power;
        options.ao_blur_radius = d_opts.ao_blur_radius;
        options.ao_sharpen = d_opts.ao_sharpen;
        outcome.params_changed = true;
        outcome.options_changed = true;
    }

    // 7. Emission
    let sec = render_channel_section(
        ui,
        "pbr_sec_emission",
        "EMISSION [RGB8]",
        ChannelId::Emission,
        &mut mask.emission,
        &mut solo,
        pal,
        |ui| {
            slider_f32(
                ui,
                &mut params.emission_threshold,
                d_params.emission_threshold,
                0.1..=1.0,
                "Threshold",
                &mut outcome.params_changed,
                &mut outcome.dragging_slider,
            );
            slider_f32(
                ui,
                &mut params.emission_strength,
                d_params.emission_strength,
                0.0..=3.0,
                "Strength",
                &mut outcome.params_changed,
                &mut outcome.dragging_slider,
            );
            outcome.options_changed |= ui
                .checkbox(&mut options.emission_invert, "Invert Luminance")
                .changed();
            outcome.options_changed |= ui
                .checkbox(&mut options.emission_preserve_hue, "Preserve Diffuse Hue")
                .changed();
            let mut preview_rgb = [
                options.emission_tint[0].clamp(0.0, 1.0),
                options.emission_tint[1].clamp(0.0, 1.0),
                options.emission_tint[2].clamp(0.0, 1.0),
            ];
            ui.horizontal(|ui| {
                ui.label("Emission Tint:");
                if ui.color_edit_button_rgb(&mut preview_rgb).changed() {
                    options.emission_tint = preview_rgb;
                    outcome.options_changed = true;
                }
            });
            slider_f32(
                ui,
                &mut options.emission_tint[0],
                d_opts.emission_tint[0],
                0.0..=4.0,
                "Tint R",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
            slider_f32(
                ui,
                &mut options.emission_tint[1],
                d_opts.emission_tint[1],
                0.0..=4.0,
                "Tint G",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
            slider_f32(
                ui,
                &mut options.emission_tint[2],
                d_opts.emission_tint[2],
                0.0..=4.0,
                "Tint B",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
            slider_u32(
                ui,
                &mut options.emission_blur_radius,
                d_opts.emission_blur_radius,
                0..=16,
                "Blur Radius",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
            slider_f32(
                ui,
                &mut options.emission_sharpen,
                d_opts.emission_sharpen,
                0.0..=3.0,
                "Sharpen",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
        },
    );
    outcome.channels_changed |= sec.channels_changed;
    outcome.solo_changed |= sec.solo_changed;
    if sec.reset_clicked {
        params.emission_threshold = d_params.emission_threshold;
        params.emission_strength = d_params.emission_strength;
        options.emission_invert = d_opts.emission_invert;
        options.emission_preserve_hue = d_opts.emission_preserve_hue;
        options.emission_tint = d_opts.emission_tint;
        options.emission_blur_radius = d_opts.emission_blur_radius;
        options.emission_sharpen = d_opts.emission_sharpen;
        outcome.params_changed = true;
        outcome.options_changed = true;
    }

    // 8. Curvature & Edge Wear (collapsed by default)
    vgui_panel_frame(pal, true).show(ui, |ui| {
        egui::CollapsingHeader::new(
            egui::RichText::new("CURVATURE & EDGE WEAR")
                .strong()
                .color(pal.accent),
        )
        .id_salt("pbr_sec_curvature")
        .default_open(false)
        .show(ui, |ui| {
            slider_f32(
                ui,
                &mut options.curvature_strength,
                d_opts.curvature_strength,
                0.0..=4.0,
                "Curvature Strength",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
            slider_f32(
                ui,
                &mut options.curvature_roughness_influence,
                d_opts.curvature_roughness_influence,
                -2.0..=2.0,
                "Roughness Edge Wear",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
            slider_f32(
                ui,
                &mut options.curvature_diffuse_influence,
                d_opts.curvature_diffuse_influence,
                -2.0..=2.0,
                "Diffuse Edge Tint",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
        });
    });

    if outcome.params_changed {
        params.sanitize_finite();
    }
    if outcome.options_changed {
        options.sanitize_finite();
    }

    outcome
}

/// Renders the Material Presets selector, Color-Mask PBR Rules (1–4) editor,
/// and all standard 7-channel PBR generator controls.
#[allow(clippy::too_many_arguments)]
pub fn render_pbr_gen_tab_with_rules(
    ui: &mut egui::Ui,
    params: &mut ChannelParams,
    options: &mut PbrGeneratorOptions,
    mask: &mut ChannelMask,
    rules: &mut Vec<ColorMaskRule>,
    presets: &[MaterialPreset],
    ui_state: &mut PbrRulesUiState,
    picking_rule_idx: Option<usize>,
) -> PbrRulesPanelOutcome {
    let pal = ThemePalette::for_theme(ThemeId::default());
    render_pbr_gen_tab_with_rules_ex(
        ui,
        params,
        options,
        mask,
        rules,
        presets,
        ui_state,
        picking_rule_idx,
        None,
        &pal,
    )
}

/// Extended version of `render_pbr_gen_tab_with_rules` accepting optional solo channel binding
/// and an explicit `ThemePalette`.
#[allow(clippy::too_many_arguments)]
pub fn render_pbr_gen_tab_with_rules_ex(
    ui: &mut egui::Ui,
    params: &mut ChannelParams,
    options: &mut PbrGeneratorOptions,
    mask: &mut ChannelMask,
    rules: &mut Vec<ColorMaskRule>,
    presets: &[MaterialPreset],
    ui_state: &mut PbrRulesUiState,
    picking_rule_idx: Option<usize>,
    solo: Option<&mut ChannelId>,
    pal: &ThemePalette,
) -> PbrRulesPanelOutcome {
    let mut outcome = PbrRulesPanelOutcome::default();

    // 1. Material Presets
    vgui_panel_frame(pal, true).show(ui, |ui| {
        ui.label(
            egui::RichText::new("MATERIAL PRESETS")
                .strong()
                .color(pal.accent),
        );

        if presets.is_empty() {
            ui_state.selected_preset_idx = 0;
        } else if ui_state.selected_preset_idx >= presets.len() {
            ui_state.selected_preset_idx = 0;
        }

        let selected_label = presets
            .get(ui_state.selected_preset_idx)
            .map(|p| p.name.as_str())
            .unwrap_or("No Presets");

        ui.horizontal_wrapped(|ui| {
            egui::ComboBox::from_id_salt("pbr_material_preset_combo")
                .selected_text(selected_label)
                .show_ui(ui, |ui| {
                    for (idx, preset) in presets.iter().enumerate() {
                        ui.selectable_value(&mut ui_state.selected_preset_idx, idx, &preset.name);
                    }
                });

            ui.add_enabled_ui(!presets.is_empty(), |ui| {
                if vgui_button(ui, "Apply", false, pal).clicked() {
                    if let Some(p) = presets.get(ui_state.selected_preset_idx) {
                        outcome.apply_preset = Some(p.clone());
                    }
                }
            });
            if vgui_button(ui, "Save Preset...", false, pal).clicked() {
                outcome.save_preset_requested = true;
            }
            if vgui_button(ui, "Load Preset...", false, pal).clicked() {
                outcome.load_preset_requested = true;
            }
        });

        if let Some(preset) = presets.get(ui_state.selected_preset_idx) {
            if !preset.description.trim().is_empty() {
                ui.label(
                    egui::RichText::new(&preset.description)
                        .small()
                        .color(pal.text_muted),
                );
            }
        }
    });
    ui.add_space(4.0);

    // 2. Color-Mask PBR Rules (1-4)
    vgui_panel_frame(pal, true).show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.label(
                egui::RichText::new(format!(
                    "COLOR-MASK PBR RULES ({}/{})",
                    rules.len().min(MAX_COLOR_MASK_RULES),
                    MAX_COLOR_MASK_RULES
                ))
                .strong()
                .color(pal.accent),
            );
            if rules.len() < MAX_COLOR_MASK_RULES
                && vgui_button(ui, "+ Add Rule", false, pal).clicked()
            {
                rules.push(ColorMaskRule::default());
                outcome.rules_changed = true;
            }
        });

        if rules.is_empty() {
            ui.label(
                egui::RichText::new(
                    "No color-mask rules. Add up to 4 rules to override Metallic, Roughness, Height, or Emission by color.",
                )
                .small()
                .color(pal.text_muted),
            );
        }

        let mut remove_idx: Option<usize> = None;
        for (i, rule) in rules.iter_mut().enumerate().take(MAX_COLOR_MASK_RULES) {
            ui.add_space(2.0);
            ui.push_id(("color_mask_rule", i), |ui| {
                vgui_panel_frame(pal, false).show(ui, |ui| {
                    let mut edited = false;
                    let is_picking = picking_rule_idx == Some(i);

                    ui.horizontal_wrapped(|ui| {
                        edited |= ui.checkbox(&mut rule.enabled, "").changed();
                        edited |= ui
                            .add(egui::TextEdit::singleline(&mut rule.name).desired_width(100.0))
                            .changed();
                        if vgui_button(ui, "Pick Color", is_picking, pal)
                            .on_hover_text("Click a pixel in the 2D canvas to sample target color")
                            .clicked()
                        {
                            outcome.pick_rule_color_idx = Some(i);
                        }
                        edited |= ui.color_edit_button_srgb(&mut rule.target_rgb).changed();
                        if vgui_button(ui, "Remove", false, pal).clicked() {
                            remove_idx = Some(i);
                        }
                    });

                    if is_picking {
                        ui.label(
                            egui::RichText::new("Picking color from 2D canvas...")
                                .small()
                                .color(pal.accent_bright),
                        );
                    }

                    ui.horizontal_wrapped(|ui| {
                        ui.label("Space:");
                        if vgui_button(
                            ui,
                            "HsvRange",
                            rule.match_space == ColorMatchSpace::HsvRange,
                            pal,
                        )
                        .clicked()
                            && rule.match_space != ColorMatchSpace::HsvRange
                        {
                            rule.match_space = ColorMatchSpace::HsvRange;
                            if rule.tolerance <= 1.0 {
                                rule.tolerance = 24.0;
                            }
                            edited = true;
                        }
                        if vgui_button(
                            ui,
                            "RgbDistance",
                            rule.match_space == ColorMatchSpace::RgbDistance,
                            pal,
                        )
                        .clicked()
                            && rule.match_space != ColorMatchSpace::RgbDistance
                        {
                            rule.match_space = ColorMatchSpace::RgbDistance;
                            if rule.tolerance > 1.0 {
                                rule.tolerance = 0.2;
                            }
                            edited = true;
                        }
                    });

                    let tol_range = match rule.match_space {
                        ColorMatchSpace::HsvRange => 0.0..=180.0,
                        ColorMatchSpace::RgbDistance => 0.0..=1.0,
                    };
                    edited |= ui
                        .add(egui::Slider::new(&mut rule.tolerance, tol_range).text("Tolerance"))
                        .changed();
                    edited |= ui
                        .add(egui::Slider::new(&mut rule.feather, 0.0..=1.0).text("Feather"))
                        .changed();

                    if rule.match_space == ColorMatchSpace::HsvRange {
                        edited |= ui
                            .add(
                                egui::Slider::new(&mut rule.min_saturation, 0.0..=1.0)
                                    .text("Min Sat"),
                            )
                            .changed();
                        edited |= ui
                            .add(egui::Slider::new(&mut rule.min_value, 0.0..=1.0).text("Min Val"))
                            .changed();
                    }

                    edited |= ui
                        .add(egui::Slider::new(&mut rule.strength, 0.0..=1.0).text("Strength"))
                        .changed();

                    // Optional Overrides
                    ui.horizontal_wrapped(|ui| {
                        let mut has_metal = rule.metallic_override.is_some();
                        if ui.checkbox(&mut has_metal, "Metallic").changed() {
                            rule.metallic_override = if has_metal { Some(0.5) } else { None };
                            edited = true;
                        }
                        if let Some(ref mut v) = rule.metallic_override {
                            edited |= ui
                                .add(egui::Slider::new(v, 0.0..=1.0).text("Metal"))
                                .changed();
                        }
                    });

                    ui.horizontal_wrapped(|ui| {
                        let mut has_rough = rule.roughness_override.is_some();
                        if ui.checkbox(&mut has_rough, "Roughness").changed() {
                            rule.roughness_override = if has_rough { Some(0.5) } else { None };
                            edited = true;
                        }
                        if let Some(ref mut v) = rule.roughness_override {
                            edited |= ui
                                .add(egui::Slider::new(v, 0.04..=1.0).text("Rough"))
                                .changed();
                        }
                    });

                    ui.horizontal_wrapped(|ui| {
                        let mut has_height = rule.height_override.is_some();
                        if ui.checkbox(&mut has_height, "Height").changed() {
                            rule.height_override = if has_height { Some(0.5) } else { None };
                            edited = true;
                        }
                        if let Some(ref mut v) = rule.height_override {
                            edited |= ui
                                .add(egui::Slider::new(v, 0.0..=1.0).text("Hgt"))
                                .changed();
                        }
                    });

                    ui.horizontal_wrapped(|ui| {
                        let mut has_emi = rule.emission_override.is_some();
                        if ui.checkbox(&mut has_emi, "Emission").changed() {
                            rule.emission_override =
                                if has_emi { Some([1.0, 1.0, 1.0]) } else { None };
                            edited = true;
                        }
                        if let Some(ref mut emi) = rule.emission_override {
                            let mut preview = [
                                emi[0].clamp(0.0, 1.0),
                                emi[1].clamp(0.0, 1.0),
                                emi[2].clamp(0.0, 1.0),
                            ];
                            if ui.color_edit_button_rgb(&mut preview).changed() {
                                *emi = preview;
                                edited = true;
                            }
                            edited |= ui
                                .add(
                                    egui::DragValue::new(&mut emi[0])
                                        .speed(0.05)
                                        .range(0.0..=10.0)
                                        .prefix("R "),
                                )
                                .changed();
                            edited |= ui
                                .add(
                                    egui::DragValue::new(&mut emi[1])
                                        .speed(0.05)
                                        .range(0.0..=10.0)
                                        .prefix("G "),
                                )
                                .changed();
                            edited |= ui
                                .add(
                                    egui::DragValue::new(&mut emi[2])
                                        .speed(0.05)
                                        .range(0.0..=10.0)
                                        .prefix("B "),
                                )
                                .changed();
                        }
                    });

                    if edited {
                        rule.sanitize_finite();
                        outcome.rules_changed = true;
                    }
                });
            });
        }

        if let Some(idx) = remove_idx {
            if idx < rules.len() {
                rules.remove(idx);
                outcome.rules_changed = true;
            }
        }
    });
    ui.add_space(4.0);

    // 3. Standard PBR generator controls
    outcome.base = render_pbr_gen_tab_ex(ui, params, options, mask, solo, pal);

    outcome
}

#[cfg(test)]
mod tests {
    use super::*;

    fn find_first_text_center(shapes: &[egui::epaint::ClippedShape], needle: &str) -> Option<egui::Pos2> {
        for cs in shapes {
            if let egui::Shape::Text(t) = &cs.shape {
                if t.galley.text() == needle {
                    return Some(t.pos + t.galley.rect.center().to_vec2());
                }
            }
        }
        None
    }

    #[test]
    fn pbr_gen_ex_supports_solo_toggle_and_channel_reset() {
        let ctx = egui::Context::default();
        let pal = ThemePalette::for_theme(crate::types::ThemeId::VguiClassic);
        let mut params = ChannelParams::default();
        let mut options = PbrGeneratorOptions::default();
        options.normal_blur_radius = 4;
        options.normal_sharpen = 1.5;
        let mut mask = ChannelMask::all();
        let mut solo = ChannelId::Final;

        let mut raw0 = egui::RawInput::default();
        raw0.screen_rect = Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::Vec2::new(360.0, 1400.0),
        ));
        let out0 = ctx.run(raw0, |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    let _ = render_pbr_gen_tab_ex(
                        ui,
                        &mut params,
                        &mut options,
                        &mut mask,
                        Some(&mut solo),
                        &pal,
                    );
                });
            });
        });

        let solo_pos = find_first_text_center(&out0.shapes, "Solo").expect("Solo button");
        let reset_pos = find_first_text_center(&out0.shapes, "R").expect("Reset button");

        for pressed in [true, false] {
            let mut raw = egui::RawInput::default();
            raw.screen_rect = Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::Vec2::new(360.0, 1400.0),
            ));
            raw.events.push(egui::Event::PointerMoved(solo_pos));
            raw.events.push(egui::Event::PointerButton {
                pos: solo_pos,
                button: egui::PointerButton::Primary,
                pressed,
                modifiers: egui::Modifiers::NONE,
            });
            let _ = ctx.run(raw, |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    egui::ScrollArea::vertical().show(ui, |ui| {
                        let o = render_pbr_gen_tab_ex(
                            ui,
                            &mut params,
                            &mut options,
                            &mut mask,
                            Some(&mut solo),
                            &pal,
                        );
                        if !pressed {
                            assert!(o.solo_changed);
                        }
                    });
                });
            });
        }
        assert_eq!(solo, ChannelId::Diffuse);

        // Reset DIFFUSE options (while NORMAL blur remains untouched)
        options.diffuse_brightness = 1.75;
        for pressed in [true, false] {
            let mut raw = egui::RawInput::default();
            raw.screen_rect = Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::Vec2::new(360.0, 1400.0),
            ));
            raw.events.push(egui::Event::PointerMoved(reset_pos));
            raw.events.push(egui::Event::PointerButton {
                pos: reset_pos,
                button: egui::PointerButton::Primary,
                pressed,
                modifiers: egui::Modifiers::NONE,
            });
            let _ = ctx.run(raw, |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    egui::ScrollArea::vertical().show(ui, |ui| {
                        let _ = render_pbr_gen_tab_ex(
                            ui,
                            &mut params,
                            &mut options,
                            &mut mask,
                            Some(&mut solo),
                            &pal,
                        );
                    });
                });
            });
        }
        assert!((options.diffuse_brightness - 1.0).abs() < 1e-6);
        assert_eq!(options.normal_blur_radius, 4);
    }
}
