use eframe::egui;
use egui::{epaint::Shape, Event, Modifiers, PointerButton, Pos2, Rect, Vec2};
use pbrbuddy::camera::CameraPreset;
use pbrbuddy::math::Vec3;
use pbrbuddy::mesh::{create_primitive, uv_bounds_stats, validate_mesh_uvs};
use pbrbuddy::pbr::{derive_pbr_maps_into, generate_sample_crate_texture};
use pbrbuddy::preferences::{Preferences, PreferencesSection};
use pbrbuddy::theme::{all_themes, ThemePalette};
use pbrbuddy::types::{
    Camera3D, ChannelId, ChannelMask, ChannelParams, ImportedScene, MeshData, MeshPrimitive,
    NavMode, NormalFilterKernel, PbrGeneratorOptions, PbrMaps, ThemeId, Vertex,
};
use pbrbuddy::ui_pbr::{render_pbr_gen_tab, PbrPanelOutcome};
use pbrbuddy::ui_preferences::{render_preferences_modal, PreferencesModalOutcome};

fn find_text_center(shapes: &[egui::epaint::ClippedShape], needle: &str) -> Option<Pos2> {
    fn walk(shape: &Shape, needle: &str) -> Option<Pos2> {
        match shape {
            Shape::Text(t) => {
                if t.galley.text().contains(needle) {
                    let r = t.visual_bounding_rect();
                    return Some(r.center());
                }
                None
            }
            Shape::Vec(v) => v.iter().find_map(|s| walk(s, needle)),
            _ => None,
        }
    }
    shapes.iter().find_map(|c| walk(&c.shape, needle))
}

#[test]
fn camera_presets_and_turntable_orbit_fly_and_non_finite_guards() {
    assert_eq!(CameraPreset::ALL.len(), 6);
    for preset in CameraPreset::ALL {
        assert!(!preset.label().is_empty());
    }

    let mut cam = Camera3D::default();
    cam.target = Vec3::new(0.5, -1.0, 2.0);
    cam.orbit_distance = 5.0;
    cam.toggle_nav_mode();
    assert_eq!(cam.nav_mode, NavMode::Fly);

    let checks: [(CameraPreset, Vec3); 6] = [
        (CameraPreset::Front, Vec3::new(0.0, 0.0, -1.0)),
        (CameraPreset::Back, Vec3::new(0.0, 0.0, 1.0)),
        (CameraPreset::Left, Vec3::new(1.0, 0.0, 0.0)),
        (CameraPreset::Right, Vec3::new(-1.0, 0.0, 0.0)),
        (CameraPreset::Top, Vec3::new(0.0, -1.0, 0.0)),
        (
            CameraPreset::Isometric,
            Vec3::new(-1.0, -1.0, -1.0).normalized(),
        ),
    ];
    for (preset, expected_dir) in checks {
        cam.apply_preset(preset);
        assert_eq!(cam.nav_mode, NavMode::Orbit);
        let fwd = cam.forward_dir();
        assert!(
            fwd.dot(expected_dir) > 0.90,
            "{preset:?} forward {fwd:?} did not align with {expected_dir:?}"
        );
        assert!(
            ((cam.eye_position() - cam.target).length() - cam.orbit_distance).abs() < 1e-3,
            "{preset:?} eye distance mismatch"
        );
        assert!((cam.fly_pos - cam.eye_position()).length() < 1e-4);
    }

    // Non-finite target / distance are sanitized by apply_preset
    cam.target = Vec3::new(f32::NAN, f32::INFINITY, 1.0);
    cam.orbit_distance = f32::NAN;
    cam.apply_preset(CameraPreset::Front);
    assert!(cam.target.is_finite());
    assert!(cam.orbit_distance.is_finite());

    // step_turntable in Orbit mode wraps yaw inside [-PI, PI]
    cam.orbit_yaw = 3.05;
    cam.step_turntable(0.5, 1.0);
    assert!(cam.orbit_yaw >= -std::f32::consts::PI && cam.orbit_yaw <= std::f32::consts::PI);

    // Negative speed wraps safely too
    cam.orbit_yaw = -3.05;
    cam.step_turntable(0.5, -1.0);
    assert!(cam.orbit_yaw >= -std::f32::consts::PI && cam.orbit_yaw <= std::f32::consts::PI);

    // Recovers from non-finite orbit_yaw
    cam.orbit_yaw = f32::NAN;
    cam.step_turntable(0.25, 1.0);
    assert!(cam.orbit_yaw.is_finite());

    // Guards against invalid/zero dt or speed
    let yaw_snap = cam.orbit_yaw;
    for (dt, spd) in [
        (0.0, 1.0),
        (-0.5, 1.0),
        (f32::NAN, 1.0),
        (f32::INFINITY, 1.0),
        (0.5, 0.0),
        (0.5, f32::NAN),
        (0.5, f32::NEG_INFINITY),
    ] {
        cam.step_turntable(dt, spd);
        assert_eq!(cam.orbit_yaw, yaw_snap);
    }

    // step_turntable in Fly mode orbits fly_pos around target at constant radius and looks at target
    cam.apply_preset(CameraPreset::Front);
    cam.toggle_nav_mode();
    assert_eq!(cam.nav_mode, NavMode::Fly);
    let r_before = (cam.fly_pos - cam.target).length();
    let pos_before = cam.fly_pos;
    cam.step_turntable(0.4, 1.25);
    assert!((cam.fly_pos - pos_before).length() > 0.1);
    assert!(((cam.fly_pos - cam.target).length() - r_before).abs() < 1e-4);
    let to_target = (cam.target - cam.fly_pos).normalized();
    assert!(cam.forward_dir().dot(to_target) > 0.99);
}

#[test]
fn mesh_uv_bounds_and_validation_audit() {
    for kind in [
        MeshPrimitive::Cube,
        MeshPrimitive::Sphere,
        MeshPrimitive::Plane,
        MeshPrimitive::Cylinder,
        MeshPrimitive::Torus,
    ] {
        let mesh = create_primitive(kind);
        let stats = uv_bounds_stats(&mesh);
        assert!(stats.all_in_unit_square(), "{kind:?} UVs invalid: {stats:?}");
        assert!(!stats.has_issues());
        let warnings = validate_mesh_uvs(&ImportedScene {
            meshes: vec![mesh],
            ..Default::default()
        });
        assert!(warnings.is_empty(), "{kind:?} produced warnings: {warnings:?}");
    }

    let bad = MeshData {
        name: "AuditMesh".to_string(),
        vertices: vec![
            Vertex {
                uv: [0.0, 0.0],
                ..Default::default()
            },
            Vertex {
                uv: [1.5, -0.25],
                ..Default::default()
            },
            Vertex {
                uv: [f32::NAN, 0.5],
                ..Default::default()
            },
        ],
        indices: vec![0, 1, 2],
    };
    let stats = uv_bounds_stats(&bad);
    assert_eq!(stats.vertex_count, 3);
    assert_eq!(stats.out_of_range_count, 1);
    assert_eq!(stats.non_finite_count, 1);
    assert!(stats.has_issues());
    assert!(!stats.all_in_unit_square());

    let warnings = validate_mesh_uvs(&ImportedScene {
        meshes: vec![bad],
        ..Default::default()
    });
    assert_eq!(warnings.len(), 2);
    assert!(warnings[0].contains("AuditMesh") && warnings[0].contains("non-finite"));
    assert!(warnings[1].contains("AuditMesh") && warnings[1].contains("outside [0, 1]"));
}

#[test]
fn pbr_generator_options_sanitization_and_channel_mask_toggling() {
    let mut opts = PbrGeneratorOptions {
        diffuse_deshadow: f32::NAN,
        diffuse_ao_bake: 9.0,
        diffuse_saturation: -2.0,
        diffuse_brightness: f32::INFINITY,
        height_black_level: 0.90,
        height_white_level: 0.20, // inverted below black + 0.05
        height_blur_radius: 99,
        height_highpass_mix: -1.0,
        normal_kernel_override: Some(NormalFilterKernel::Prewitt),
        normal_detail_strength: 100.0,
        normal_detail_radius: 0,
        roughness_slope_influence: f32::NEG_INFINITY,
        roughness_cavity_influence: 5.0,
        roughness_min: 0.85,
        roughness_max: 0.10, // inverted below min + 0.01
        metallic_invert: true,
        metallic_sat_weight: 2.0,
        metallic_scale: -1.0,
        ao_radius: 42,
        ao_power: 0.01,
        emission_invert: true,
        emission_tint: [f32::NAN, -1.0, 99.0],
        emission_preserve_hue: false,
        ..PbrGeneratorOptions::default()
    };
    opts.sanitize_finite();

    let d = PbrGeneratorOptions::default();
    assert!((opts.diffuse_deshadow - d.diffuse_deshadow).abs() < 1e-6);
    assert!((opts.diffuse_ao_bake - 1.0).abs() < 1e-6);
    assert!((opts.diffuse_saturation - 0.0).abs() < 1e-6);
    assert!((opts.diffuse_brightness - d.diffuse_brightness).abs() < 1e-6);
    assert!((opts.height_black_level - 0.90).abs() < 1e-6);
    assert!(opts.height_white_level >= opts.height_black_level + 0.05 - 1e-6);
    assert_eq!(opts.height_blur_radius, 16);
    assert!((opts.height_highpass_mix - 0.0).abs() < 1e-6);
    assert_eq!(opts.normal_kernel_override, Some(NormalFilterKernel::Prewitt));
    assert!((opts.normal_detail_strength - 4.0).abs() < 1e-6);
    assert_eq!(opts.normal_detail_radius, 1);
    assert!((opts.roughness_slope_influence - d.roughness_slope_influence).abs() < 1e-6);
    assert!((opts.roughness_cavity_influence - 2.0).abs() < 1e-6);
    assert!((opts.roughness_min - 0.85).abs() < 1e-6);
    assert!(opts.roughness_max >= opts.roughness_min + 0.01 - 1e-6);
    assert!((opts.metallic_sat_weight - 1.0).abs() < 1e-6);
    assert!((opts.metallic_scale - 0.0).abs() < 1e-6);
    assert_eq!(opts.ao_radius, 8);
    assert!((opts.ao_power - 0.25).abs() < 1e-6);
    assert!((opts.emission_tint[0] - 1.0).abs() < 1e-6);
    assert!((opts.emission_tint[1] - 0.0).abs() < 1e-6);
    assert!((opts.emission_tint[2] - 4.0).abs() < 1e-6);

    // ChannelMask toggling
    let mut mask = ChannelMask::all();
    assert!(mask.is_enabled(ChannelId::Final));
    for ch in [
        ChannelId::Diffuse,
        ChannelId::Height,
        ChannelId::Normal,
        ChannelId::Roughness,
        ChannelId::Metallic,
        ChannelId::Ao,
        ChannelId::Emission,
    ] {
        assert!(mask.is_enabled(ch));
        mask.set(ch, false);
        assert!(!mask.is_enabled(ch));
        mask.set(ch, true);
        assert!(mask.is_enabled(ch));
    }
    mask.set(ChannelId::Final, false);
    assert!(mask.is_enabled(ChannelId::Final));

    // derive_pbr_maps_into excludes disabled channels cleanly
    let tex = generate_sample_crate_texture(16, 16);
    let mut out = PbrMaps::neutral(0, 0);
    let mut partial = ChannelMask::diffuse_only();
    partial.set(ChannelId::Normal, true);
    derive_pbr_maps_into(
        &tex,
        16,
        16,
        &ChannelParams::default(),
        &PbrGeneratorOptions::default(),
        &partial,
        &mut out,
    );
    assert_eq!(out.diffuse, tex);
    assert!(out.normal.iter().any(|&n| n != [0.0, 0.0, 1.0]));
    assert!(out.height_map.iter().all(|&h| (h - 0.5).abs() < 1e-6));
    assert!(out.roughness.iter().all(|&r| (r - 0.5).abs() < 1e-6));
    assert!(out.metallic.iter().all(|&m| m == 0.0));
    assert!(out.ao.iter().all(|&a| (a - 1.0).abs() < 1e-6));
    assert!(out.emission.iter().all(|&e| e == [0.0, 0.0, 0.0]));
}

#[test]
fn headless_egui_render_pbr_gen_tab_smoke_and_interactions() {
    let ctx = egui::Context::default();
    let mut params = ChannelParams::default();
    let mut options = PbrGeneratorOptions::default();
    let mut mask = ChannelMask::all();

    // 1. Passive render across all 5 themes at normal and narrow dock widths
    for theme in all_themes() {
        let pal = ThemePalette::for_theme(theme);
        for width in [340.0f32, 260.0] {
            let mut raw = egui::RawInput::default();
            raw.screen_rect = Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(width, 900.0)));
            let mut outcome = PbrPanelOutcome::default();
            let output = ctx.run(raw, |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    egui::ScrollArea::vertical().show(ui, |ui| {
                        outcome = render_pbr_gen_tab(ui, &mut params, &mut options, &mut mask, &pal);
                    });
                });
            });
            assert!(!output.shapes.is_empty(), "theme {theme:?} produced no shapes");
            assert_eq!(outcome, PbrPanelOutcome::default());
        }
    }

    // 2. Render with disabled channels & non-default Prewitt/HDR emission options
    mask = ChannelMask::diffuse_only();
    options.normal_kernel_override = Some(NormalFilterKernel::Prewitt);
    options.emission_tint = [2.2, 0.8, 0.4];

    let pal = ThemePalette::for_theme(all_themes()[0]);
    let mut first_raw = egui::RawInput::default();
    first_raw.screen_rect = Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(360.0, 1400.0)));
    let out1 = ctx.run(first_raw, |ctx| {
        egui::CentralPanel::default().show(ctx, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                let _ = render_pbr_gen_tab(ui, &mut params, &mut options, &mut mask, &pal);
            });
        });
    });

    // 3. Click "PBR Core" quick mask button and verify channels_changed + mask update
    let pbr_core_pos = find_text_center(&out1.shapes, "PBR Core").expect("PBR Core button");
    for pressed in [true, false] {
        let mut raw = egui::RawInput::default();
        raw.screen_rect = Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(360.0, 1400.0)));
        raw.events.push(Event::PointerMoved(pbr_core_pos));
        raw.events.push(Event::PointerButton {
            pos: pbr_core_pos,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        });
        let _ = ctx.run(raw, |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    let o = render_pbr_gen_tab(ui, &mut params, &mut options, &mut mask, &pal);
                    if !pressed {
                        assert!(o.channels_changed, "clicking PBR Core should flag channels_changed");
                    }
                });
            });
        });
    }
    assert!(mask.diffuse && mask.normal && mask.roughness && mask.metallic && mask.ao);
    assert!(!mask.height && !mask.emission);

    // 4. Click "Reset PBR Options" and verify options reset to defaults
    let reset_pos =
        find_text_center(&out1.shapes, "Reset PBR Options").expect("Reset PBR Options button");
    for pressed in [true, false] {
        let mut raw = egui::RawInput::default();
        raw.screen_rect = Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(360.0, 1400.0)));
        raw.events.push(Event::PointerMoved(reset_pos));
        raw.events.push(Event::PointerButton {
            pos: reset_pos,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        });
        let _ = ctx.run(raw, |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    let o = render_pbr_gen_tab(ui, &mut params, &mut options, &mut mask, &pal);
                    if !pressed {
                        assert!(
                            o.options_changed,
                            "clicking Reset PBR Options should flag options_changed"
                        );
                    }
                });
            });
        });
    }
    assert_eq!(options, PbrGeneratorOptions::default());

    // 5. Dragging a slider reports dragging_slider == true for R1 proxy preview
    let mut mask_all = ChannelMask::all();
    let mut pre_drag = egui::RawInput::default();
    pre_drag.screen_rect = Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(360.0, 1400.0)));
    let out_pre = ctx.run(pre_drag, |ctx| {
        egui::CentralPanel::default().show(ctx, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                let _ = render_pbr_gen_tab(ui, &mut params, &mut options, &mut mask_all, &pal);
            });
        });
    });
    let sat_pos = find_text_center(&out_pre.shapes, "De-Shadow").expect("De-Shadow slider label");
    let rail_start = Pos2::new((sat_pos.x - 60.0).max(16.0), sat_pos.y);
    let rail_drag = Pos2::new(rail_start.x + 24.0, sat_pos.y);

    let mut press = egui::RawInput::default();
    press.screen_rect = Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(360.0, 1400.0)));
    press.events.push(Event::PointerMoved(rail_start));
    press.events.push(Event::PointerButton {
        pos: rail_start,
        button: PointerButton::Primary,
        pressed: true,
        modifiers: Modifiers::NONE,
    });
    let _ = ctx.run(press, |ctx| {
        egui::CentralPanel::default().show(ctx, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                let _ = render_pbr_gen_tab(ui, &mut params, &mut options, &mut mask_all, &pal);
            });
        });
    });

    let mut drag = egui::RawInput::default();
    drag.screen_rect = Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(360.0, 1400.0)));
    drag.events.push(Event::PointerMoved(rail_drag));
    let mut drag_outcome = PbrPanelOutcome::default();
    let _ = ctx.run(drag, |ctx| {
        egui::CentralPanel::default().show(ctx, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                drag_outcome =
                    render_pbr_gen_tab(ui, &mut params, &mut options, &mut mask_all, &pal);
            });
        });
    });
    assert!(
        drag_outcome.dragging_slider,
        "dragging De-Shadow slider must set dragging_slider"
    );

    let mut rel = egui::RawInput::default();
    rel.screen_rect = Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(360.0, 1400.0)));
    rel.events.push(Event::PointerButton {
        pos: rail_drag,
        button: PointerButton::Primary,
        pressed: false,
        modifiers: Modifiers::NONE,
    });
    let _ = ctx.run(rel, |ctx| {
        egui::CentralPanel::default().show(ctx, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                let _ = render_pbr_gen_tab(ui, &mut params, &mut options, &mut mask_all, &pal);
            });
        });
    });
}

#[test]
fn headless_egui_preferences_modal_exposes_autosave_proxy_recent_projects_and_export_dir() {
    let ctx = egui::Context::default();
    let pal = ThemePalette::for_theme(ThemeId::VguiClassic);
    let mut prefs = Preferences::default();
    prefs
        .general
        .push_recent_project(std::path::PathBuf::from("C:/art/crate.pbrb"));
    prefs
        .general
        .push_recent_project(std::path::PathBuf::from("C:/art/barrel.pbrb"));
    prefs.export.last_export_dir = Some(std::path::PathBuf::from("C:/art/export"));

    let mut sec = PreferencesSection::General;
    let mut open = true;
    let mut capturing = None;

    let mut raw = egui::RawInput::default();
    raw.screen_rect = Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(800.0, 900.0)));
    let _ = ctx.run(raw.clone(), |ctx| {
        let _ = render_preferences_modal(
            ctx,
            &mut prefs,
            &mut sec,
            &mut open,
            &mut capturing,
            &pal,
        );
    });
    // Scroll down inside the preferences ScrollArea so the Autosave/Proxy/Recent section is visible
    let mut scroll_raw = raw;
    scroll_raw.events.push(Event::PointerMoved(Pos2::new(300.0, 300.0)));
    scroll_raw.events.push(Event::MouseWheel {
        unit: egui::MouseWheelUnit::Point,
        delta: Vec2::new(0.0, -400.0),
        modifiers: Modifiers::NONE,
    });
    let out1 = ctx.run(scroll_raw, |ctx| {
        let _ = render_preferences_modal(
            ctx,
            &mut prefs,
            &mut sec,
            &mut open,
            &mut capturing,
            &pal,
        );
    });
    assert!(find_text_center(&out1.shapes, "Auto-Save Interval").is_some());
    assert!(find_text_center(&out1.shapes, "Proxy Preview Threshold").is_some());
    let clear_pos = find_text_center(&out1.shapes, "Clear Recent Projects")
        .expect("Clear Recent Projects button");

    for pressed in [true, false] {
        let mut r = egui::RawInput::default();
        r.screen_rect = Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(800.0, 720.0)));
        r.events.push(Event::PointerMoved(clear_pos));
        r.events.push(Event::PointerButton {
            pos: clear_pos,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        });
        let _ = ctx.run(r, |ctx| {
            let o: PreferencesModalOutcome = render_preferences_modal(
                ctx,
                &mut prefs,
                &mut sec,
                &mut open,
                &mut capturing,
                &pal,
            );
            if !pressed {
                assert!(o.changed);
            }
        });
    }
    assert!(prefs.general.recent_projects.is_empty());

    // Render ExportDefaults section too
    sec = PreferencesSection::ExportDefaults;
    let mut raw_exp = egui::RawInput::default();
    raw_exp.screen_rect = Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(800.0, 720.0)));
    let out_exp = ctx.run(raw_exp, |ctx| {
        let _ = render_preferences_modal(
            ctx,
            &mut prefs,
            &mut sec,
            &mut open,
            &mut capturing,
            &pal,
        );
    });
    assert!(find_text_center(&out_exp.shapes, "Last Export Dir").is_some());
}
