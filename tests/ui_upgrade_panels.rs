use std::path::PathBuf;

use eframe::egui;
use egui::{epaint::Shape, Event, Modifiers, PointerButton, Pos2, Rect, Vec2};
use pbrbuddy::export::ImageExportFormat;
use pbrbuddy::export_templates::builtin_channel_pack_templates;
use pbrbuddy::mesh::create_primitive;
use pbrbuddy::pbr::{derive_pbr_maps, generate_sample_crate_texture};
use pbrbuddy::presets::builtin_material_presets;
use pbrbuddy::theme::ThemePalette;
use pbrbuddy::types::{
    ChannelMask, ChannelPackSource, ChannelParams, ColorMaskRule, ColorMatchSpace, DialogPurpose,
    DialogResult, ExportOptions, MeshPrimitive, PbrGeneratorOptions, ThemeId, MAX_COLOR_MASK_RULES,
};
use pbrbuddy::ui_export::{render_export_tab, DialogRunner, ExportUiOutcome, ExportUiState};
use pbrbuddy::ui_pbr::{
    render_pbr_gen_tab_with_rules, PbrRulesPanelOutcome, PbrRulesUiState,
};

fn collect_text_rects(shapes: &[egui::epaint::ClippedShape]) -> Vec<(String, Rect)> {
    fn walk(shape: &Shape, out: &mut Vec<(String, Rect)>) {
        match shape {
            Shape::Text(t) => {
                out.push((t.galley.text().to_string(), t.visual_bounding_rect()));
            }
            Shape::Vec(v) => {
                for s in v {
                    walk(s, out);
                }
            }
            _ => {}
        }
    }
    let mut out = Vec::new();
    for c in shapes {
        walk(&c.shape, &mut out);
    }
    out
}

fn find_text_center(shapes: &[egui::epaint::ClippedShape], needle: &str) -> Option<Pos2> {
    collect_text_rects(shapes)
        .into_iter()
        .find(|(txt, _)| txt.contains(needle))
        .map(|(_, r)| r.center())
}

fn find_exact_text_center(shapes: &[egui::epaint::ClippedShape], exact: &str) -> Option<Pos2> {
    collect_text_rects(shapes)
        .into_iter()
        .find(|(txt, _)| txt == exact)
        .map(|(_, r)| r.center())
}

fn find_text_near_y(
    shapes: &[egui::epaint::ClippedShape],
    exact: &str,
    target_y: f32,
    max_dy: f32,
) -> Option<Pos2> {
    collect_text_rects(shapes)
        .into_iter()
        .filter(|(txt, r)| txt == exact && (r.center().y - target_y).abs() <= max_dy)
        .min_by(|(_, a), (_, b)| {
            (a.center().y - target_y)
                .abs()
                .total_cmp(&(b.center().y - target_y).abs())
        })
        .map(|(_, r)| r.center())
}

fn click_at<F>(ctx: &egui::Context, size: Vec2, pos: Pos2, mut render_fn: F)
where
    F: FnMut(&mut egui::Ui, bool),
{
    for pressed in [true, false] {
        let mut raw = egui::RawInput::default();
        raw.screen_rect = Some(Rect::from_min_size(Pos2::ZERO, size));
        raw.events.push(Event::PointerMoved(pos));
        raw.events.push(Event::PointerButton {
            pos,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        });
        let _ = ctx.run(raw, |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    render_fn(ui, !pressed);
                });
            });
        });
    }
}

fn passive_render<R>(
    ctx: &egui::Context,
    size: Vec2,
    mut render_fn: impl FnMut(&mut egui::Ui) -> R,
) -> (egui::FullOutput, R) {
    let mut raw = egui::RawInput::default();
    raw.screen_rect = Some(Rect::from_min_size(Pos2::ZERO, size));
    let mut res = None;
    let out = ctx.run(raw, |ctx| {
        egui::CentralPanel::default().show(ctx, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                res = Some(render_fn(ui));
            });
        });
    });
    (out, res.unwrap())
}

#[test]
fn pbr_rules_panel_add_four_rules_overrides_pick_color_and_presets() {
    let ctx = egui::Context::default();
    let size = Vec2::new(380.0, 3600.0);

    let mut params = ChannelParams::default();
    let mut options = PbrGeneratorOptions::default();
    let mut mask = ChannelMask::all();
    let mut rules: Vec<ColorMaskRule> = Vec::new();
    let presets = builtin_material_presets();
    let mut ui_state = PbrRulesUiState::default();

    // Passive render at narrow and standard widths has zero side effects
    for w in [260.0f32, 380.0] {
        let (out0, o0) = passive_render(&ctx, Vec2::new(w, 3600.0), |ui| {
            render_pbr_gen_tab_with_rules(
                ui,
                &mut params,
                &mut options,
                &mut mask,
                &mut rules,
                &presets,
                &mut ui_state,
                None,
            )
        });
        assert_eq!(o0, PbrRulesPanelOutcome::default());
        assert!(find_text_center(&out0.shapes, "MATERIAL PRESETS").is_some());
        assert!(find_text_center(&out0.shapes, "COLOR-MASK PBR RULES (0/4)").is_some());
    }
    let (out0, _) = passive_render(&ctx, size, |ui| {
        render_pbr_gen_tab_with_rules(
            ui,
            &mut params,
            &mut options,
            &mut mask,
            &mut rules,
            &presets,
            &mut ui_state,
            None,
        )
    });
    assert!(find_text_center(&out0.shapes, "DIFFUSE [RGB8]").is_some());

    // 1. Add up to 4 rules using "+ Add Rule"
    for expected_len in 1..=MAX_COLOR_MASK_RULES {
        let (frame, _) = passive_render(&ctx, size, |ui| {
            render_pbr_gen_tab_with_rules(
                ui,
                &mut params,
                &mut options,
                &mut mask,
                &mut rules,
                &presets,
                &mut ui_state,
                None,
            )
        });
        let add_pos = find_exact_text_center(&frame.shapes, "+ Add Rule")
            .expect("+ Add Rule button should be visible below 4 rules");
        click_at(&ctx, size, add_pos, |ui, released| {
            let o = render_pbr_gen_tab_with_rules(
                ui,
                &mut params,
                &mut options,
                &mut mask,
                &mut rules,
                &presets,
                &mut ui_state,
                None,
            );
            if released {
                assert!(o.rules_changed);
            }
        });
        assert_eq!(rules.len(), expected_len);
    }

    // At 4 rules, "+ Add Rule" should no longer be shown
    let (full4, _) = passive_render(&ctx, size, |ui| {
        render_pbr_gen_tab_with_rules(
            ui,
            &mut params,
            &mut options,
            &mut mask,
            &mut rules,
            &presets,
            &mut ui_state,
            None,
        )
    });
    assert!(find_text_center(&full4.shapes, "COLOR-MASK PBR RULES (4/4)").is_some());
    assert!(find_exact_text_center(&full4.shapes, "+ Add Rule").is_none());

    // 2. Toggle Metallic, Roughness, Height, Emission overrides on rule 0 and switch space to RgbDistance
    for label in ["Metallic", "Roughness", "Height", "Emission", "RgbDistance"] {
        let (frame, _) = passive_render(&ctx, size, |ui| {
            render_pbr_gen_tab_with_rules(
                ui,
                &mut params,
                &mut options,
                &mut mask,
                &mut rules,
                &presets,
                &mut ui_state,
                None,
            )
        });
        let pos = find_exact_text_center(&frame.shapes, label)
            .unwrap_or_else(|| panic!("Missing control '{label}'"));
        click_at(&ctx, size, pos, |ui, released| {
            let o = render_pbr_gen_tab_with_rules(
                ui,
                &mut params,
                &mut options,
                &mut mask,
                &mut rules,
                &presets,
                &mut ui_state,
                None,
            );
            if released {
                assert!(o.rules_changed, "clicking '{label}' should flag rules_changed");
            }
        });
    }
    assert!(rules[0].metallic_override.is_some());
    assert!(rules[0].roughness_override.is_some());
    assert!(rules[0].height_override.is_some());
    assert!(rules[0].emission_override.is_some());
    assert_eq!(rules[0].match_space, ColorMatchSpace::RgbDistance);
    assert!(rules[0].tolerance <= 1.0);

    // 3. Click "Pick Color" on rule 0 -> pick_rule_color_idx == Some(0)
    let (frame_pick, _) = passive_render(&ctx, size, |ui| {
        render_pbr_gen_tab_with_rules(
            ui,
            &mut params,
            &mut options,
            &mut mask,
            &mut rules,
            &presets,
            &mut ui_state,
            Some(0),
        )
    });
    assert!(find_text_center(&frame_pick.shapes, "Picking color from 2D canvas").is_some());
    let pick_pos = find_exact_text_center(&frame_pick.shapes, "Pick Color")
        .expect("Pick Color button");
    click_at(&ctx, size, pick_pos, |ui, released| {
        let o = render_pbr_gen_tab_with_rules(
            ui,
            &mut params,
            &mut options,
            &mut mask,
            &mut rules,
            &presets,
            &mut ui_state,
            None,
        );
        if released {
            assert_eq!(o.pick_rule_color_idx, Some(0));
        }
    });

    // 4. Remove a rule
    let remove_pos = find_exact_text_center(&frame_pick.shapes, "Remove").expect("Remove button");
    click_at(&ctx, size, remove_pos, |ui, released| {
        let o = render_pbr_gen_tab_with_rules(
            ui,
            &mut params,
            &mut options,
            &mut mask,
            &mut rules,
            &presets,
            &mut ui_state,
            None,
        );
        if released {
            assert!(o.rules_changed);
        }
    });
    assert_eq!(rules.len(), 3);

    // 5. Select preset #1 ("Wood Planks") or apply current preset #0 ("Rusted Metal"), plus Save/Load Preset
    ui_state.selected_preset_idx = 0;
    let (frame_preset, _) = passive_render(&ctx, size, |ui| {
        render_pbr_gen_tab_with_rules(
            ui,
            &mut params,
            &mut options,
            &mut mask,
            &mut rules,
            &presets,
            &mut ui_state,
            None,
        )
    });

    let apply_pos = find_exact_text_center(&frame_preset.shapes, "Apply").expect("Apply button");
    click_at(&ctx, size, apply_pos, |ui, released| {
        let o = render_pbr_gen_tab_with_rules(
            ui,
            &mut params,
            &mut options,
            &mut mask,
            &mut rules,
            &presets,
            &mut ui_state,
            None,
        );
        if released {
            assert_eq!(o.apply_preset.as_ref().map(|p| p.name.as_str()), Some("Rusted Metal"));
        }
    });

    let save_pos = find_exact_text_center(&frame_preset.shapes, "Save Preset...")
        .expect("Save Preset... button");
    click_at(&ctx, size, save_pos, |ui, released| {
        let o = render_pbr_gen_tab_with_rules(
            ui,
            &mut params,
            &mut options,
            &mut mask,
            &mut rules,
            &presets,
            &mut ui_state,
            None,
        );
        if released {
            assert!(o.save_preset_requested);
        }
    });

    let load_pos = find_exact_text_center(&frame_preset.shapes, "Load Preset...")
        .expect("Load Preset... button");
    click_at(&ctx, size, load_pos, |ui, released| {
        let o = render_pbr_gen_tab_with_rules(
            ui,
            &mut params,
            &mut options,
            &mut mask,
            &mut rules,
            &presets,
            &mut ui_state,
            None,
        );
        if released {
            assert!(o.load_preset_requested);
        }
    });
}

#[test]
fn export_tab_templates_custom_slots_quick_re_export_and_batch_convert_ui() {
    let ctx = egui::Context::default();
    let size = Vec2::new(420.0, 2200.0);
    let pal = ThemePalette::for_theme(ThemeId::VguiClassic);

    let mut state = ExportUiState::default();
    assert_eq!(state.pack_template_mode, 0);
    assert!(state.active_pack_template().is_none());
    assert!(state.batch_apply_retro_filters);
    assert!(state.batch_export_godot_tres);
    assert_eq!(state.custom_pack_template.suffix, "_packed");
    assert!(!state.custom_pack_template.use_alpha);

    let mut runner = DialogRunner::new_dry_run();
    let mut asset_name = "crate".to_string();
    let mut prefix = "res://textures".to_string();
    let mut fmt = ImageExportFormat::Png;
    let mut opts = ExportOptions::default();
    let mask = ChannelMask::all();
    let tex = generate_sample_crate_texture(16, 16);
    let maps = derive_pbr_maps(&tex, 16, 16, &ChannelParams::default());
    let params = ChannelParams::default();
    let meshes = vec![create_primitive(MeshPrimitive::Cube)];

    // 1. Passive render at narrow and standard widths
    for w in [260.0f32, 420.0] {
        let (_, o) = passive_render(&ctx, Vec2::new(w, 2200.0), |ui| {
            render_export_tab(
                ui,
                &mut state,
                &mut runner,
                &mut asset_name,
                &mut prefix,
                &mut fmt,
                true,
                &mut opts,
                &mask,
                &maps,
                &params,
                &meshes,
                None,
                &pal,
            )
        });
        assert!(!o.options_changed);
        assert!(!o.quick_re_export_requested);
        assert!(!o.batch_convert_requested);
        assert!(!o.pack_template_changed);
    }

    // 2. Select "Unity URP Mask Map" from Channel Packing Template dropdown
    let (frame_tpl, _) = passive_render(&ctx, size, |ui| {
        render_export_tab(
            ui,
            &mut state,
            &mut runner,
            &mut asset_name,
            &mut prefix,
            &mut fmt,
            true,
            &mut opts,
            &mask,
            &maps,
            &params,
            &meshes,
            None,
            &pal,
        )
    });
    let tpl_combo_pos =
        find_exact_text_center(&frame_tpl.shapes, "Default ORM").expect("Template combo");
    click_at(&ctx, size, tpl_combo_pos, |ui, _| {
        let _ = render_export_tab(
            ui,
            &mut state,
            &mut runner,
            &mut asset_name,
            &mut prefix,
            &mut fmt,
            true,
            &mut opts,
            &mask,
            &maps,
            &params,
            &meshes,
            None,
            &pal,
        );
    });
    let (popup_frame, _) = passive_render(&ctx, size, |ui| {
        render_export_tab(
            ui,
            &mut state,
            &mut runner,
            &mut asset_name,
            &mut prefix,
            &mut fmt,
            true,
            &mut opts,
            &mask,
            &maps,
            &params,
            &meshes,
            None,
            &pal,
        )
    });
    let unity_pos = find_exact_text_center(&popup_frame.shapes, "Unity URP Mask Map")
        .expect("Unity URP Mask Map option in combo popup");
    click_at(&ctx, size, unity_pos, |ui, released| {
        let o = render_export_tab(
            ui,
            &mut state,
            &mut runner,
            &mut asset_name,
            &mut prefix,
            &mut fmt,
            true,
            &mut opts,
            &mask,
            &maps,
            &params,
            &meshes,
            None,
            &pal,
        );
        if released {
            assert!(o.pack_template_changed);
            assert!(o.options_changed);
        }
    });
    let expected_unity = builtin_channel_pack_templates()
        .into_iter()
        .find(|t| t.name == "Unity URP Mask Map")
        .unwrap();
    assert_eq!(state.pack_template_mode, 2);
    assert_eq!(opts.pack_template, Some(expected_unity));

    // 3. Switch to "Custom" template and customize Use Alpha + R/G/B/A slots
    let (frame_u, _) = passive_render(&ctx, size, |ui| {
        render_export_tab(
            ui,
            &mut state,
            &mut runner,
            &mut asset_name,
            &mut prefix,
            &mut fmt,
            true,
            &mut opts,
            &mask,
            &maps,
            &params,
            &meshes,
            None,
            &pal,
        )
    });
    let combo_u_pos = find_exact_text_center(&frame_u.shapes, "Unity URP Mask Map")
        .expect("Template combo showing Unity URP Mask Map");
    click_at(&ctx, size, combo_u_pos, |ui, _| {
        let _ = render_export_tab(
            ui,
            &mut state,
            &mut runner,
            &mut asset_name,
            &mut prefix,
            &mut fmt,
            true,
            &mut opts,
            &mask,
            &maps,
            &params,
            &meshes,
            None,
            &pal,
        );
    });
    let (popup_custom, _) = passive_render(&ctx, size, |ui| {
        render_export_tab(
            ui,
            &mut state,
            &mut runner,
            &mut asset_name,
            &mut prefix,
            &mut fmt,
            true,
            &mut opts,
            &mask,
            &maps,
            &params,
            &meshes,
            None,
            &pal,
        )
    });
    // Pick the "Custom" entry inside the template popup (below the Preset combo)
    let custom_pos = collect_text_rects(&popup_custom.shapes)
        .into_iter()
        .filter(|(t, _)| t == "Custom")
        .map(|(_, r)| r.center())
        .max_by(|a, b| a.y.total_cmp(&b.y))
        .expect("Custom template option");
    click_at(&ctx, size, custom_pos, |ui, released| {
        let o = render_export_tab(
            ui,
            &mut state,
            &mut runner,
            &mut asset_name,
            &mut prefix,
            &mut fmt,
            true,
            &mut opts,
            &mask,
            &maps,
            &params,
            &meshes,
            None,
            &pal,
        );
        if released {
            assert!(o.pack_template_changed);
        }
    });
    assert_eq!(state.pack_template_mode, 5);

    // Toggle Use Alpha (A) and invert on R slot, and change A slot from 1.0 (White) to Smoothness (1-R)
    let (frame_custom, _) = passive_render(&ctx, size, |ui| {
        render_export_tab(
            ui,
            &mut state,
            &mut runner,
            &mut asset_name,
            &mut prefix,
            &mut fmt,
            true,
            &mut opts,
            &mask,
            &maps,
            &params,
            &meshes,
            None,
            &pal,
        )
    });
    let use_alpha_pos =
        find_exact_text_center(&frame_custom.shapes, "Use Alpha (A)").expect("Use Alpha checkbox");
    click_at(&ctx, size, use_alpha_pos, |ui, released| {
        let o = render_export_tab(
            ui,
            &mut state,
            &mut runner,
            &mut asset_name,
            &mut prefix,
            &mut fmt,
            true,
            &mut opts,
            &mask,
            &maps,
            &params,
            &meshes,
            None,
            &pal,
        );
        if released {
            assert!(o.pack_template_changed);
        }
    });
    assert!(state.custom_pack_template.use_alpha);

    let r_lbl = find_exact_text_center(&frame_custom.shapes, "R:").expect("R: slot label");
    let r_invert = find_text_near_y(&frame_custom.shapes, "Invert", r_lbl.y, 12.0)
        .expect("R slot Invert checkbox");
    click_at(&ctx, size, r_invert, |ui, released| {
        let o = render_export_tab(
            ui,
            &mut state,
            &mut runner,
            &mut asset_name,
            &mut prefix,
            &mut fmt,
            true,
            &mut opts,
            &mask,
            &maps,
            &params,
            &meshes,
            None,
            &pal,
        );
        if released {
            assert!(o.pack_template_changed);
        }
    });
    assert!(state.custom_pack_template.slots[0].invert);

    // Change A slot source to Smoothness (1-R)
    let a_combo_pos =
        find_exact_text_center(&frame_custom.shapes, "1.0 (White)").expect("A slot combo");
    click_at(&ctx, size, a_combo_pos, |ui, _| {
        let _ = render_export_tab(
            ui,
            &mut state,
            &mut runner,
            &mut asset_name,
            &mut prefix,
            &mut fmt,
            true,
            &mut opts,
            &mask,
            &maps,
            &params,
            &meshes,
            None,
            &pal,
        );
    });
    let (a_popup, _) = passive_render(&ctx, size, |ui| {
        render_export_tab(
            ui,
            &mut state,
            &mut runner,
            &mut asset_name,
            &mut prefix,
            &mut fmt,
            true,
            &mut opts,
            &mask,
            &maps,
            &params,
            &meshes,
            None,
            &pal,
        )
    });
    let smooth_pos =
        find_exact_text_center(&a_popup.shapes, "Smoothness (1-R)").expect("Smoothness option");
    click_at(&ctx, size, smooth_pos, |ui, released| {
        let o = render_export_tab(
            ui,
            &mut state,
            &mut runner,
            &mut asset_name,
            &mut prefix,
            &mut fmt,
            true,
            &mut opts,
            &mask,
            &maps,
            &params,
            &meshes,
            None,
            &pal,
        );
        if released {
            assert!(o.pack_template_changed);
        }
    });
    assert_eq!(
        state.custom_pack_template.slots[3].source,
        ChannelPackSource::Smoothness
    );
    assert_eq!(opts.pack_template, Some(state.custom_pack_template.clone()));

    // 4. Click "Quick Re-Export (Ctrl+Shift+E)"
    let quick_pos = find_exact_text_center(&frame_custom.shapes, "Quick Re-Export (Ctrl+Shift+E)")
        .expect("Quick Re-Export button");
    click_at(&ctx, size, quick_pos, |ui, released| {
        let o = render_export_tab(
            ui,
            &mut state,
            &mut runner,
            &mut asset_name,
            &mut prefix,
            &mut fmt,
            true,
            &mut opts,
            &mask,
            &maps,
            &params,
            &meshes,
            None,
            &pal,
        );
        if released {
            assert!(o.quick_re_export_requested);
        }
    });

    // 5. Batch Folder Convert: Browse Input & Output emit BatchConvertInput / BatchConvertOutput
    let in_lbl = find_exact_text_center(&frame_custom.shapes, "Input Folder:").expect("Input Folder:");
    let in_browse = find_text_near_y(&frame_custom.shapes, "Browse...", in_lbl.y, 12.0)
        .expect("Input Browse...");
    click_at(&ctx, size, in_browse, |ui, released| {
        let o: ExportUiOutcome = render_export_tab(
            ui,
            &mut state,
            &mut runner,
            &mut asset_name,
            &mut prefix,
            &mut fmt,
            true,
            &mut opts,
            &mask,
            &maps,
            &params,
            &meshes,
            None,
            &pal,
        );
        if released {
            assert_eq!(
                o.dialog_request.as_ref().map(|r| &r.purpose),
                Some(&DialogPurpose::BatchConvertInput)
            );
        }
    });

    let out_lbl =
        find_exact_text_center(&frame_custom.shapes, "Output Folder:").expect("Output Folder:");
    let out_browse = find_text_near_y(&frame_custom.shapes, "Browse...", out_lbl.y, 12.0)
        .expect("Output Browse...");
    click_at(&ctx, size, out_browse, |ui, released| {
        let o = render_export_tab(
            ui,
            &mut state,
            &mut runner,
            &mut asset_name,
            &mut prefix,
            &mut fmt,
            true,
            &mut opts,
            &mask,
            &maps,
            &params,
            &meshes,
            None,
            &pal,
        );
        if released {
            assert_eq!(
                o.dialog_request.as_ref().map(|r| &r.purpose),
                Some(&DialogPurpose::BatchConvertOutput)
            );
        }
    });

    let recorded = runner.take_recorded_requests();
    assert_eq!(recorded.len(), 2);
    assert_eq!(recorded[0].purpose, DialogPurpose::BatchConvertInput);
    assert_eq!(recorded[1].purpose, DialogPurpose::BatchConvertOutput);

    // 6. Clicking "Run Batch Convert" when dirs are NOT set should be disabled (no request)
    let run_pos =
        find_exact_text_center(&frame_custom.shapes, "Run Batch Convert").expect("Run Batch Convert");
    click_at(&ctx, size, run_pos, |ui, released| {
        let o = render_export_tab(
            ui,
            &mut state,
            &mut runner,
            &mut asset_name,
            &mut prefix,
            &mut fmt,
            true,
            &mut opts,
            &mask,
            &maps,
            &params,
            &meshes,
            None,
            &pal,
        );
        if released {
            assert!(!o.batch_convert_requested);
        }
    });

    // Complete both batch folder dialogs via handle_dialog_result, then click "Run Batch Convert"
    let _ = state.handle_dialog_result(
        DialogResult {
            purpose: DialogPurpose::BatchConvertInput,
            outcome: Ok(Some(PathBuf::from("C:/in_textures"))),
        },
        &asset_name,
        &maps,
        &params,
        &meshes,
        fmt,
        true,
        &prefix,
        &mask,
        &opts,
        None,
    );
    let _ = state.handle_dialog_result(
        DialogResult {
            purpose: DialogPurpose::BatchConvertOutput,
            outcome: Ok(Some(PathBuf::from("C:/out_pbr"))),
        },
        &asset_name,
        &maps,
        &params,
        &meshes,
        fmt,
        true,
        &prefix,
        &mask,
        &opts,
        None,
    );
    state.batch_last_report = Some("Processed 3 textures (0 failed)".to_string());

    let (frame_ready, _) = passive_render(&ctx, size, |ui| {
        render_export_tab(
            ui,
            &mut state,
            &mut runner,
            &mut asset_name,
            &mut prefix,
            &mut fmt,
            true,
            &mut opts,
            &mask,
            &maps,
            &params,
            &meshes,
            None,
            &pal,
        )
    });
    assert!(find_text_center(&frame_ready.shapes, "Processed 3 textures").is_some());
    let run_ready_pos = find_exact_text_center(&frame_ready.shapes, "Run Batch Convert")
        .expect("Run Batch Convert enabled");
    click_at(&ctx, size, run_ready_pos, |ui, released| {
        let o = render_export_tab(
            ui,
            &mut state,
            &mut runner,
            &mut asset_name,
            &mut prefix,
            &mut fmt,
            true,
            &mut opts,
            &mask,
            &maps,
            &params,
            &meshes,
            None,
            &pal,
        );
        if released {
            assert!(o.batch_convert_requested);
        }
    });
}
