use eframe::egui;

use crate::theme::{vgui_button, vgui_panel_frame, ThemePalette};
use crate::types::{ChannelMask, ChannelParams, NormalFilterKernel, NormalKernel, PbrGeneratorOptions};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PbrPanelOutcome {
    pub params_changed: bool,
    pub options_changed: bool,
    pub channels_changed: bool,
    pub dragging_slider: bool,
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
    range: std::ops::RangeInclusive<f32>,
    label: &str,
    changed: &mut bool,
    dragging: &mut bool,
) {
    let resp = ui.add(egui::Slider::new(val, range).text(label));
    *changed |= resp.changed();
    *dragging |= resp.dragged();
}

fn slider_u32(
    ui: &mut egui::Ui,
    val: &mut u32,
    range: std::ops::RangeInclusive<u32>,
    label: &str,
    changed: &mut bool,
    dragging: &mut bool,
) {
    let resp = ui.add(egui::Slider::new(val, range).text(label));
    *changed |= resp.changed();
    *dragging |= resp.dragged();
}

fn render_channel_section(
    ui: &mut egui::Ui,
    id_salt: &str,
    title: &str,
    enabled: &mut bool,
    channels_changed: &mut bool,
    pal: &ThemePalette,
    add_contents: impl FnOnce(&mut egui::Ui),
) {
    vgui_panel_frame(pal, true).show(ui, |ui| {
        let id = ui.make_persistent_id(id_salt);
        let mut state = egui::collapsing_header::CollapsingState::load_with_default_open(
            ui.ctx(),
            id,
            true,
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
                    *channels_changed = true;
                }
            });
        });
        state.show_body_unindented(ui, |ui| {
            ui.add_space(2.0);
            ui.add_enabled_ui(*enabled, add_contents);
        });
    });
    ui.add_space(4.0);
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
    let mut outcome = PbrPanelOutcome::default();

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
    render_channel_section(
        ui,
        "pbr_sec_diffuse",
        "DIFFUSE [RGB8]",
        &mut mask.diffuse,
        &mut outcome.channels_changed,
        pal,
        |ui| {
            slider_f32(
                ui,
                &mut options.diffuse_deshadow,
                0.0..=1.0,
                "De-Shadow",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
            slider_f32(
                ui,
                &mut options.diffuse_ao_bake,
                0.0..=1.0,
                "AO Bake",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
            slider_f32(
                ui,
                &mut options.diffuse_saturation,
                0.0..=2.0,
                "Saturation",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
            slider_f32(
                ui,
                &mut options.diffuse_brightness,
                0.0..=2.0,
                "Brightness",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
            slider_u32(
                ui,
                &mut options.diffuse_blur_radius,
                0..=16,
                "Blur Radius",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
            slider_f32(
                ui,
                &mut options.diffuse_sharpen,
                0.0..=3.0,
                "Sharpen",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
        },
    );

    // 2. Height
    render_channel_section(
        ui,
        "pbr_sec_height",
        "HEIGHT [R16]",
        &mut mask.height,
        &mut outcome.channels_changed,
        pal,
        |ui| {
            slider_f32(
                ui,
                &mut params.height_contrast,
                0.2..=2.5,
                "Contrast",
                &mut outcome.params_changed,
                &mut outcome.dragging_slider,
            );
            slider_f32(
                ui,
                &mut params.height_detail,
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
                0.0..=0.95,
                "Black Level",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
            slider_f32(
                ui,
                &mut options.height_white_level,
                0.05..=1.0,
                "White Level",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
            slider_u32(
                ui,
                &mut options.height_blur_radius,
                0..=16,
                "Blur Radius",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
            slider_f32(
                ui,
                &mut options.height_sharpen,
                0.0..=3.0,
                "Sharpen",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
            slider_f32(
                ui,
                &mut options.height_highpass_mix,
                0.0..=1.0,
                "Highpass Mix",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
        },
    );

    // 3. Normal
    render_channel_section(
        ui,
        "pbr_sec_normal",
        "NORMAL [RGB8]",
        &mut mask.normal,
        &mut outcome.channels_changed,
        pal,
        |ui| {
            slider_f32(
                ui,
                &mut params.normal_strength,
                0.0..=6.0,
                "Strength",
                &mut outcome.params_changed,
                &mut outcome.dragging_slider,
            );
            let active_kernel = options.normal_kernel_override.unwrap_or(match params.normal_kernel {
                NormalKernel::Sobel => NormalFilterKernel::Sobel,
                NormalKernel::Scharr => NormalFilterKernel::Scharr,
            });
            ui.horizontal_wrapped(|ui| {
                ui.label("Kernel:");
                if vgui_button(ui, "Sobel", active_kernel == NormalFilterKernel::Sobel, pal).clicked() {
                    params.normal_kernel = NormalKernel::Sobel;
                    options.normal_kernel_override = None;
                    outcome.params_changed = true;
                    outcome.options_changed = true;
                }
                if vgui_button(ui, "Scharr", active_kernel == NormalFilterKernel::Scharr, pal).clicked() {
                    params.normal_kernel = NormalKernel::Scharr;
                    options.normal_kernel_override = None;
                    outcome.params_changed = true;
                    outcome.options_changed = true;
                }
                if vgui_button(ui, "Prewitt", active_kernel == NormalFilterKernel::Prewitt, pal).clicked() {
                    options.normal_kernel_override = Some(NormalFilterKernel::Prewitt);
                    outcome.options_changed = true;
                }
            });
            outcome.params_changed |= ui
                .checkbox(&mut params.normal_flip_y, "Flip Y (DX)")
                .changed();
            slider_f32(
                ui,
                &mut options.normal_detail_strength,
                0.0..=4.0,
                "Detail Strength",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
            slider_u32(
                ui,
                &mut options.normal_detail_radius,
                1..=4,
                "Detail Radius",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
            slider_u32(
                ui,
                &mut options.normal_blur_radius,
                0..=16,
                "Blur Radius",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
            slider_f32(
                ui,
                &mut options.normal_sharpen,
                0.0..=3.0,
                "Sharpen",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
        },
    );

    // 4. Roughness
    render_channel_section(
        ui,
        "pbr_sec_roughness",
        "ROUGHNESS [ORM.G]",
        &mut mask.roughness,
        &mut outcome.channels_changed,
        pal,
        |ui| {
            slider_f32(
                ui,
                &mut params.roughness_base,
                0.04..=1.0,
                "Base Level",
                &mut outcome.params_changed,
                &mut outcome.dragging_slider,
            );
            slider_f32(
                ui,
                &mut params.roughness_contrast,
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
                0.0..=2.0,
                "Slope Influence",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
            slider_f32(
                ui,
                &mut options.roughness_cavity_influence,
                0.0..=2.0,
                "Cavity Influence",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
            slider_f32(
                ui,
                &mut options.roughness_min,
                0.04..=0.95,
                "Min Roughness",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
            slider_f32(
                ui,
                &mut options.roughness_max,
                0.05..=1.0,
                "Max Roughness",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
            slider_u32(
                ui,
                &mut options.roughness_blur_radius,
                0..=16,
                "Blur Radius",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
            slider_f32(
                ui,
                &mut options.roughness_sharpen,
                0.0..=3.0,
                "Sharpen",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
        },
    );

    // 5. Metallic
    render_channel_section(
        ui,
        "pbr_sec_metallic",
        "METALLIC [ORM.B]",
        &mut mask.metallic,
        &mut outcome.channels_changed,
        pal,
        |ui| {
            slider_f32(
                ui,
                &mut params.metallic_threshold,
                0.0..=1.0,
                "Threshold",
                &mut outcome.params_changed,
                &mut outcome.dragging_slider,
            );
            slider_f32(
                ui,
                &mut params.metallic_fuzz,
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
                0.0..=1.0,
                "Saturation Weight",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
            slider_f32(
                ui,
                &mut options.metallic_scale,
                0.0..=2.0,
                "Metallic Scale",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
            slider_u32(
                ui,
                &mut options.metallic_blur_radius,
                0..=16,
                "Blur Radius",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
            slider_f32(
                ui,
                &mut options.metallic_sharpen,
                0.0..=3.0,
                "Sharpen",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
        },
    );

    // 6. Ambient Occlusion
    render_channel_section(
        ui,
        "pbr_sec_ao",
        "AO [ORM.R]",
        &mut mask.ao,
        &mut outcome.channels_changed,
        pal,
        |ui| {
            slider_f32(
                ui,
                &mut params.ao_intensity,
                0.0..=2.5,
                "Intensity",
                &mut outcome.params_changed,
                &mut outcome.dragging_slider,
            );
            slider_f32(
                ui,
                &mut params.ao_bias,
                0.0..=1.0,
                "Bias",
                &mut outcome.params_changed,
                &mut outcome.dragging_slider,
            );
            slider_u32(
                ui,
                &mut options.ao_radius,
                1..=8,
                "Horizon Radius",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
            slider_f32(
                ui,
                &mut options.ao_power,
                0.25..=4.0,
                "AO Power",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
            slider_u32(
                ui,
                &mut options.ao_blur_radius,
                0..=16,
                "Blur Radius",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
            slider_f32(
                ui,
                &mut options.ao_sharpen,
                0.0..=3.0,
                "Sharpen",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
        },
    );

    // 7. Emission
    render_channel_section(
        ui,
        "pbr_sec_emission",
        "EMISSION [RGB8]",
        &mut mask.emission,
        &mut outcome.channels_changed,
        pal,
        |ui| {
            slider_f32(
                ui,
                &mut params.emission_threshold,
                0.1..=1.0,
                "Threshold",
                &mut outcome.params_changed,
                &mut outcome.dragging_slider,
            );
            slider_f32(
                ui,
                &mut params.emission_strength,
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
                0.0..=4.0,
                "Tint R",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
            slider_f32(
                ui,
                &mut options.emission_tint[1],
                0.0..=4.0,
                "Tint G",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
            slider_f32(
                ui,
                &mut options.emission_tint[2],
                0.0..=4.0,
                "Tint B",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
            slider_u32(
                ui,
                &mut options.emission_blur_radius,
                0..=16,
                "Blur Radius",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
            slider_f32(
                ui,
                &mut options.emission_sharpen,
                0.0..=3.0,
                "Sharpen",
                &mut outcome.options_changed,
                &mut outcome.dragging_slider,
            );
        },
    );

    if outcome.params_changed {
        params.sanitize_finite();
    }
    if outcome.options_changed {
        options.sanitize_finite();
    }

    outcome
}
