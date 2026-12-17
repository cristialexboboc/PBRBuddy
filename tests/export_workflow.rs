use std::path::Path;
use std::process::Command;

use image::GenericImageView;
use pbrbuddy::export::{
    build_packed_orm_with_mask, compute_glb_total_len, export_blender_py_with_options,
    export_glb_with_options, export_godot_tres_with_options, export_texture_set_with_options,
    generate_blender_py_with_mask, generate_godot_tres_with_mask, prepare_maps_for_export,
    resize_pbr_maps, ImageExportFormat,
};
use pbrbuddy::mesh::create_primitive;
use pbrbuddy::pbr::{derive_pbr_maps, generate_sample_crate_texture};
use pbrbuddy::preferences::Preferences;
use pbrbuddy::project::PbrProject;
use pbrbuddy::theme::ThemePalette;
use pbrbuddy::types::{
    ChannelId, ChannelMask, ChannelParams, DialogPurpose, DialogResult, ExportOptions,
    ExportPresetKind, ExportTargetKind, LayerStack, MeshPrimitive, PbrMaps, ResizeFilter, ThemeId,
};
use pbrbuddy::ui_export::{
    apply_export_preset, render_export_tab, DialogRunner, ExportBannerKind, ExportUiState,
};

fn sample_maps_sized(w: u32, h: u32) -> PbrMaps {
    let tex = generate_sample_crate_texture(w, h);
    derive_pbr_maps(&tex, w, h, &ChannelParams::default())
}

#[test]
fn resize_pbr_maps_supports_nearest_and_bilinear_with_unit_normals() {
    let src = sample_maps_sized(16, 16);

    for filter in [ResizeFilter::Nearest, ResizeFilter::Bilinear] {
        let up = resize_pbr_maps(&src, 32, 24, filter);
        assert_eq!((up.width, up.height), (32, 24));
        let count = 32 * 24;
        assert_eq!(up.diffuse.len(), count * 4);
        assert_eq!(up.height_map.len(), count);
        assert_eq!(up.normal.len(), count);
        assert_eq!(up.roughness.len(), count);
        assert_eq!(up.metallic.len(), count);
        assert_eq!(up.ao.len(), count);
        assert_eq!(up.emission.len(), count);

        for n in &up.normal {
            let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            assert!(
                (len - 1.0).abs() < 1e-4,
                "normal {n:?} not unit length ({len}) for {filter:?}"
            );
        }

        let down = resize_pbr_maps(&src, 8, 8, filter);
        assert_eq!((down.width, down.height), (8, 8));
        assert_eq!(down.diffuse.len(), 8 * 8 * 4);
        for n in &down.normal {
            let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            assert!((len - 1.0).abs() < 1e-4);
        }
    }
}

#[test]
fn prepare_maps_for_export_flips_dx_normal_and_resizes_without_mutating_source() {
    let src = sample_maps_sized(16, 16);
    let orig_normals = src.normal.clone();

    let mut opts = ExportOptions::default();
    opts.resolution = Some((32, 32));
    opts.resize_filter = ResizeFilter::Bilinear;
    opts.flip_normal_y_dx = true;

    let prepared = prepare_maps_for_export(&src, &opts);
    assert_eq!((prepared.width, prepared.height), (32, 32));
    // Original must remain untouched
    assert_eq!((src.width, src.height), (16, 16));
    assert_eq!(src.normal, orig_normals);

    // Same-size DX flip check on exact pixels
    let mut same_opts = ExportOptions::default();
    same_opts.preset = ExportPresetKind::UnrealEngine; // implies DX -Y
    let ue_maps = prepare_maps_for_export(&src, &same_opts);
    for (orig, flipped) in src.normal.iter().zip(ue_maps.normal.iter()) {
        assert!((orig[0] - flipped[0]).abs() < 1e-6);
        assert!((orig[1] + flipped[1]).abs() < 1e-6);
        assert!((orig[2] - flipped[2]).abs() < 1e-6);
    }
    assert_eq!(src.normal, orig_normals);
}

#[test]
fn channel_filtered_texture_set_writes_only_enabled_and_packs_neutral_orm() {
    let dir = tempfile::tempdir().unwrap();
    let maps = sample_maps_sized(16, 16);

    // Diffuse only -> only 1 file written, no ORM
    let only_diff_dir = dir.path().join("only_diff");
    let diff_mask = ChannelMask::diffuse_only();
    let rep_diff = export_texture_set_with_options(
        &only_diff_dir,
        "crate",
        &maps,
        ImageExportFormat::Png,
        &diff_mask,
        &ExportOptions::default(),
    )
    .unwrap();
    assert_eq!(rep_diff.written_files.len(), 1);
    assert!(only_diff_dir.join("crate_diffuse.png").exists());
    assert!(!only_diff_dir.join("crate_orm.png").exists());
    assert!(!only_diff_dir.join("crate_normal.png").exists());
    assert_eq!(rep_diff.skipped_channels.len(), 6);
    assert!(rep_diff.total_bytes > 0);

    // Roughness only -> writes ORM + roughness, with neutral AO=255 and Metallic=0 in ORM
    let rough_dir = dir.path().join("only_rough");
    let rough_mask = ChannelMask {
        diffuse: false,
        height: false,
        normal: false,
        roughness: true,
        metallic: false,
        ao: false,
        emission: false,
    };
    let mut opts = ExportOptions::default();
    opts.resolution = Some((24, 24));
    opts.suffixes.orm = "_packed".to_string();
    opts.suffixes.roughness = "_rgh".to_string();

    let rep_rough = export_texture_set_with_options(
        &rough_dir,
        "crate",
        &maps,
        ImageExportFormat::Png,
        &rough_mask,
        &opts,
    )
    .unwrap();
    assert_eq!(rep_rough.written_files.len(), 2);
    let orm_path = rough_dir.join("crate_packed.png");
    let rgh_path = rough_dir.join("crate_rgh.png");
    assert!(orm_path.exists());
    assert!(rgh_path.exists());

    let orm_img = image::open(&orm_path).unwrap();
    assert_eq!(orm_img.dimensions(), (24, 24));
    let orm_rgba = orm_img.to_rgba8();
    for px in orm_rgba.chunks_exact(4) {
        assert_eq!(px[0], 255, "disabled AO must pack to 1.0 (255)");
        assert_eq!(px[2], 0, "disabled Metallic must pack to 0.0 (0)");
        assert_eq!(px[3], 255);
    }

    // Verify build_packed_orm_with_mask neutral defaults directly
    let packed = build_packed_orm_with_mask(&maps, &rough_mask);
    for (i, px) in packed.chunks_exact(4).enumerate() {
        assert_eq!(px[0], 255);
        assert_eq!(px[1], (maps.roughness[i].clamp(0.0, 1.0) * 255.0).round() as u8);
        assert_eq!(px[2], 0);
        assert_eq!(px[3], 255);
    }
}

#[test]
fn godot_tres_with_mask_computes_dynamic_load_steps_ids_and_metallic() {
    let params = ChannelParams::default();
    let opts = ExportOptions::default();

    // All enabled -> load_steps = 5, metallic = 1.0 present
    let all_tres = generate_godot_tres_with_mask(
        "crate",
        &params,
        ImageExportFormat::Png,
        true,
        "res://mats",
        &ChannelMask::all(),
        &opts,
    );
    assert!(all_tres.contains("load_steps=5 format=3"));
    assert!(all_tres.contains("metallic = 1.0"));
    assert!(all_tres.contains("id=\"1_diff\""));
    assert!(all_tres.contains("id=\"2_orm\""));
    assert!(all_tres.contains("id=\"3_nrm\""));
    assert!(all_tres.contains("id=\"4_emi\""));

    // Diffuse + Normal only -> load_steps = 3, no ORM, no metallic = 1.0, contiguous IDs 1_diff, 2_nrm
    let dn_mask = ChannelMask {
        diffuse: true,
        height: false,
        normal: true,
        roughness: false,
        metallic: false,
        ao: false,
        emission: false,
    };
    let dn_tres = generate_godot_tres_with_mask(
        "crate",
        &params,
        ImageExportFormat::Png,
        false,
        "res://mats/",
        &dn_mask,
        &opts,
    );
    assert!(dn_tres.contains("load_steps=3 format=3"));
    assert!(!dn_tres.contains("metallic = 1.0"));
    assert!(!dn_tres.contains("_orm"));
    assert!(!dn_tres.contains("_emission"));
    assert!(dn_tres.contains("id=\"1_diff\""));
    assert!(dn_tres.contains("id=\"2_nrm\""));
    assert!(dn_tres.contains("albedo_texture = ExtResource(\"1_diff\")"));
    assert!(dn_tres.contains("normal_texture = ExtResource(\"2_nrm\")"));

    // Roughness + AO without metallic -> load_steps = 2, ORM present, metallic = 1.0 OMITTED
    let ra_mask = ChannelMask {
        diffuse: false,
        height: false,
        normal: false,
        roughness: true,
        metallic: false,
        ao: true,
        emission: false,
    };
    let ra_tres = generate_godot_tres_with_mask(
        "crate",
        &params,
        ImageExportFormat::Png,
        true,
        "res://mats",
        &ra_mask,
        &opts,
    );
    assert!(ra_tres.contains("load_steps=2 format=3"));
    assert!(!ra_tres.contains("metallic = 1.0"));
    assert!(!ra_tres.contains("metallic_texture"));
    assert!(ra_tres.contains("roughness_texture = ExtResource(\"1_orm\")"));
    assert!(ra_tres.contains("ao_texture = ExtResource(\"1_orm\")"));
}

#[test]
fn blender_py_with_mask_handles_all_channel_combinations_without_dangling_links() {
    let dir = tempfile::tempdir().unwrap();
    let params = ChannelParams::default();
    let opts = ExportOptions::default();

    let masks = [
        ("all", ChannelMask::all()),
        ("diffuse_only", ChannelMask::diffuse_only()),
        (
            "diffuse_no_ao_with_rough",
            ChannelMask {
                diffuse: true,
                height: false,
                normal: true,
                roughness: true,
                metallic: false,
                ao: false,
                emission: false,
            },
        ),
        (
            "ao_only_no_diffuse",
            ChannelMask {
                diffuse: false,
                height: false,
                normal: false,
                roughness: false,
                metallic: false,
                ao: true,
                emission: false,
            },
        ),
        (
            "normal_emission_no_orm",
            ChannelMask {
                diffuse: false,
                height: false,
                normal: true,
                roughness: false,
                metallic: false,
                ao: false,
                emission: true,
            },
        ),
    ];

    for (name, mask) in &masks {
        let py = generate_blender_py_with_mask(
            "crate",
            &params,
            ImageExportFormat::Png,
            true,
            mask,
            &opts,
        );
        let py_path = dir.path().join(format!("{name}.py"));
        std::fs::write(&py_path, &py).unwrap();

        if let Ok(output) = Command::new("python")
            .arg("-c")
            .arg("import ast, sys; ast.parse(open(sys.argv[1], 'r', encoding='utf-8').read())")
            .arg(&py_path)
            .output()
        {
            assert!(
                output.status.success(),
                "Python ast.parse failed for {name}: {}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
    }

    // Diffuse only: no orm, no SeparateColor, no ao_mix, direct Base Color link
    let py_diff = generate_blender_py_with_mask(
        "crate",
        &params,
        ImageExportFormat::Png,
        true,
        &ChannelMask::diffuse_only(),
        &opts,
    );
    assert!(py_diff.contains("diff = load_tex"));
    assert!(!py_diff.contains("orm = load_tex"));
    assert!(!py_diff.contains("ShaderNodeSeparateColor"));
    assert!(!py_diff.contains("ao_mix"));
    assert!(py_diff.contains("links.new(diff.outputs[\"Color\"], bsdf.inputs[\"Base Color\"])"));

    // AO only without diffuse: omits ao_mix and diff cleanly, keeps sep for orm
    let py_ao = generate_blender_py_with_mask(
        "crate",
        &params,
        ImageExportFormat::Png,
        true,
        &ChannelMask {
            diffuse: false,
            height: false,
            normal: false,
            roughness: false,
            metallic: false,
            ao: true,
            emission: false,
        },
        &opts,
    );
    assert!(!py_ao.contains("diff ="));
    assert!(!py_ao.contains("ao_mix"));
    assert!(py_ao.contains("orm = load_tex"));
    assert!(py_ao.contains("ShaderNodeSeparateColor"));

    // Normal + Emission without ORM: omits orm and ShaderNodeSeparateColor
    let py_ne = generate_blender_py_with_mask(
        "crate",
        &params,
        ImageExportFormat::Png,
        true,
        &ChannelMask {
            diffuse: false,
            height: false,
            normal: true,
            roughness: false,
            metallic: false,
            ao: false,
            emission: true,
        },
        &opts,
    );
    assert!(!py_ne.contains("orm = load_tex"));
    assert!(!py_ne.contains("ShaderNodeSeparateColor"));
    assert!(py_ne.contains("ShaderNodeNormalMap"));
    assert!(py_ne.contains("Emission Color"));
}

#[test]
fn glb_with_options_assigns_dynamic_indices_metallic_factor_and_checks_overflow() {
    let dir = tempfile::tempdir().unwrap();
    let maps = sample_maps_sized(16, 16);
    let meshes = vec![create_primitive(MeshPrimitive::Cube)];

    // Diffuse + Normal only: 2 images, metallicFactor == 0.0, resized to 24x24
    let mask = ChannelMask {
        diffuse: true,
        height: false,
        normal: true,
        roughness: false,
        metallic: false,
        ao: false,
        emission: false,
    };
    let mut opts = ExportOptions::default();
    opts.resolution = Some((24, 24));

    let glb_path = dir.path().join("subset.glb");
    let rep = export_glb_with_options(&glb_path, &meshes, &maps, true, &mask, &opts).unwrap();
    assert_eq!(rep.written_files, vec![glb_path.clone()]);
    assert!(rep.total_bytes > 0);

    let bytes = std::fs::read(&glb_path).unwrap();
    assert_eq!(&bytes[0..4], b"glTF");
    assert_eq!(
        u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize,
        bytes.len()
    );

    let (doc, _, images) = gltf::import_slice(&bytes).unwrap();
    assert_eq!(images.len(), 2);
    assert_eq!(images[0].width, 24);
    assert_eq!(images[0].height, 24);

    let mat = doc.materials().next().unwrap();
    let mr = mat.pbr_metallic_roughness();
    assert!((mr.metallic_factor() - 0.0).abs() < 1e-6);
    assert!(mr.base_color_texture().is_some());
    assert!(mr.metallic_roughness_texture().is_none());
    assert!(mat.normal_texture().is_some());
    assert!(mat.occlusion_texture().is_none());
    assert!(mat.emissive_texture().is_none());

    // Overflow guard unit check
    assert!(compute_glb_total_len(1024, 2048).is_ok());
    assert!(compute_glb_total_len(usize::MAX, 16).is_err());
    assert!(compute_glb_total_len(u32::MAX as usize - 10, 100).is_err());
}

#[test]
fn export_validation_rejects_empty_asset_invalid_dir_and_disabled_channels() {
    let dir = tempfile::tempdir().unwrap();
    let maps = sample_maps_sized(16, 16);
    let params = ChannelParams::default();
    let opts = ExportOptions::default();
    let all_off = ChannelMask {
        diffuse: false,
        height: false,
        normal: false,
        roughness: false,
        metallic: false,
        ao: false,
        emission: false,
    };

    // Empty asset name
    assert!(export_texture_set_with_options(
        dir.path(),
        "   ",
        &maps,
        ImageExportFormat::Png,
        &ChannelMask::all(),
        &opts
    )
    .is_err());
    assert!(export_godot_tres_with_options(
        &dir.path().join("x.tres"),
        "",
        &params,
        ImageExportFormat::Png,
        true,
        "res://",
        &ChannelMask::all(),
        &opts
    )
    .is_err());
    assert!(export_blender_py_with_options(
        &dir.path().join("x.py"),
        "",
        &params,
        ImageExportFormat::Png,
        true,
        &ChannelMask::all(),
        &opts
    )
    .is_err());

    // Empty export dir / file path in place of dir
    assert!(export_texture_set_with_options(
        Path::new(""),
        "crate",
        &maps,
        ImageExportFormat::Png,
        &ChannelMask::all(),
        &opts
    )
    .is_err());
    let file_as_dir = dir.path().join("not_a_dir.txt");
    std::fs::write(&file_as_dir, b"hi").unwrap();
    assert!(export_texture_set_with_options(
        &file_as_dir,
        "crate",
        &maps,
        ImageExportFormat::Png,
        &ChannelMask::all(),
        &opts
    )
    .is_err());

    // Zero-sized maps
    let empty_maps = PbrMaps::neutral(0, 0);
    assert!(export_texture_set_with_options(
        dir.path(),
        "crate",
        &empty_maps,
        ImageExportFormat::Png,
        &ChannelMask::all(),
        &opts
    )
    .is_err());

    // All channels disabled
    let err = export_texture_set_with_options(
        dir.path(),
        "crate",
        &maps,
        ImageExportFormat::Png,
        &all_off,
        &opts,
    )
    .unwrap_err();
    assert!(err.to_lowercase().contains("disabled"));
    assert!(export_godot_tres_with_options(
        &dir.path().join("x.tres"),
        "crate",
        &params,
        ImageExportFormat::Png,
        true,
        "res://",
        &all_off,
        &opts
    )
    .is_err());
    assert!(export_blender_py_with_options(
        &dir.path().join("x.py"),
        "crate",
        &params,
        ImageExportFormat::Png,
        true,
        &all_off,
        &opts
    )
    .is_err());
}

#[test]
fn export_ui_state_immediate_and_pending_folder_workflows() {
    let dir = tempfile::tempdir().unwrap();
    let maps = sample_maps_sized(16, 16);
    let params = ChannelParams::default();
    let meshes = vec![create_primitive(MeshPrimitive::Cube)];
    let mask = ChannelMask::all();
    let mut opts = ExportOptions::default();
    apply_export_preset(&mut opts, ExportPresetKind::UnrealEngine);
    assert!(opts.flip_normal_y_dx);
    apply_export_preset(&mut opts, ExportPresetKind::Godot4);
    assert!(!opts.flip_normal_y_dx);

    // 1. Immediate export when export_dir is populated
    let out_dir = dir.path().join("pack_out");
    let mut state = ExportUiState::new(Some(&out_dir));
    let mut runner = DialogRunner::new();
    assert!(!runner.is_busy());
    assert!(runner.poll().is_none());

    let tex = generate_sample_crate_texture(16, 16);
    let stack = LayerStack::new_with_base(16, 16, "Base", tex);
    let project = PbrProject::new("crate", 16, 16, stack);

    let outcome = state.request_or_run_export(
        ExportTargetKind::AllPack,
        &mut runner,
        None,
        "crate",
        &maps,
        &params,
        &meshes,
        ImageExportFormat::Png,
        true,
        "res://textures",
        &mask,
        &opts,
        Some(&project),
    );
    assert!(outcome.error.is_none());
    let report = outcome.export_report.expect("AllPack report");
    // 8 textures + .tres + _material.py + .glb + .pbrb = 12 files
    assert_eq!(report.written_files.len(), 12);
    assert!(out_dir.join("crate.tres").exists());
    assert!(out_dir.join("crate_material.py").exists());
    assert!(out_dir.join("crate.glb").exists());
    assert!(out_dir.join("crate.pbrb").exists());
    assert_eq!(
        state.banner.as_ref().map(|b| b.kind),
        Some(ExportBannerKind::Success)
    );

    // 2. Pending-folder-selection auto-export flow
    let mut pending_state = ExportUiState::default();
    assert!(pending_state.export_dir_path().is_none());
    pending_state.pending_export = Some(ExportTargetKind::GodotTres);
    let auto_dir = dir.path().join("auto_godot");

    let dlg_outcome = pending_state.handle_dialog_result(
        DialogResult {
            purpose: DialogPurpose::ExportFolder(ExportTargetKind::GodotTres),
            outcome: Ok(Some(auto_dir.clone())),
        },
        "crate",
        &maps,
        &params,
        &meshes,
        ImageExportFormat::Png,
        true,
        "res://textures",
        &mask,
        &opts,
        None,
    );
    assert!(pending_state.pending_export.is_none());
    assert_eq!(dlg_outcome.export_dir_changed, Some(auto_dir.clone()));
    assert!(auto_dir.join("crate.tres").exists());
    assert!(auto_dir.join("crate_diffuse.png").exists());
    assert_eq!(
        pending_state.banner.as_ref().map(|b| b.kind),
        Some(ExportBannerKind::Success)
    );

    // 3. Cancel & error handling clear pending_export and report banner
    pending_state.pending_export = Some(ExportTargetKind::Glb);
    let cancel_out = pending_state.handle_dialog_result(
        DialogResult {
            purpose: DialogPurpose::ExportFolder(ExportTargetKind::Glb),
            outcome: Ok(None),
        },
        "crate",
        &maps,
        &params,
        &meshes,
        ImageExportFormat::Png,
        true,
        "res://textures",
        &mask,
        &opts,
        None,
    );
    assert!(pending_state.pending_export.is_none());
    assert!(cancel_out.error.is_none());
    assert_eq!(
        pending_state.banner.as_ref().map(|b| b.kind),
        Some(ExportBannerKind::Info)
    );

    let err_out = pending_state.handle_dialog_result(
        DialogResult {
            purpose: DialogPurpose::ExportFolder(ExportTargetKind::Glb),
            outcome: Err("COM error 0x80004005".to_string()),
        },
        "crate",
        &maps,
        &params,
        &meshes,
        ImageExportFormat::Png,
        true,
        "res://textures",
        &mask,
        &opts,
        None,
    );
    assert!(err_out.error.is_some());
    assert_eq!(
        pending_state.banner.as_ref().map(|b| b.kind),
        Some(ExportBannerKind::Error)
    );

    // 4. Headless egui render check for render_export_tab
    let ctx = egui::Context::default();
    let pal = ThemePalette::for_theme(ThemeId::VguiClassic);
    let mut asset_name = "crate".to_string();
    let mut prefix = "res://textures".to_string();
    let mut fmt = ImageExportFormat::Png;
    state.show_suffix_editor = true;
    let mut raw = egui::RawInput::default();
    raw.screen_rect = Some(egui::Rect::from_min_size(
        egui::Pos2::ZERO,
        egui::Vec2::new(400.0, 700.0),
    ));
    let full = ctx.run(raw, |ctx| {
        egui::CentralPanel::default().show(ctx, |ui| {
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
                Some(&project),
                &pal,
            );
        });
    });
    assert!(!full.shapes.is_empty());
}

#[test]
fn preferences_backward_compat_and_recent_projects_cap_dedupe() {
    let dir = tempfile::tempdir().unwrap();
    let legacy_path = dir.path().join("legacy_prefs.json");
    let legacy_json = r#"{
        "general": {
            "default_canvas_size": [256, 256]
        },
        "export": {
            "default_format": "Png",
            "default_asset_name": "old_crate"
        }
    }"#;
    std::fs::write(&legacy_path, legacy_json).unwrap();

    let loaded = Preferences::load_from_file(&legacy_path).unwrap();
    assert_eq!(loaded.general.default_canvas_size, (256, 256));
    assert!(loaded.general.recent_projects.is_empty());
    assert_eq!(loaded.general.autosave_interval_secs, 120);
    assert_eq!(loaded.general.proxy_preview_threshold, 1024);
    assert_eq!(loaded.export.last_export_dir, None);
    assert_eq!(loaded.export.default_asset_name, "old_crate");

    // Recent projects dedupe & cap at 10
    let mut prefs = Preferences::default();
    for i in 0..15 {
        prefs.push_recent_project(dir.path().join(format!("proj_{i}.pbrb")));
    }
    assert_eq!(prefs.general.recent_projects.len(), 10);
    assert_eq!(
        prefs.general.recent_projects[0],
        dir.path().join("proj_14.pbrb")
    );

    // Pushing an existing item moves it to front without increasing length
    let dup = dir.path().join("proj_8.pbrb");
    prefs.push_recent_project(dup.clone());
    assert_eq!(prefs.general.recent_projects.len(), 10);
    assert_eq!(prefs.general.recent_projects[0], dup);

    prefs.export.last_export_dir = Some(dir.path().join("exports"));
    let saved_path = dir.path().join("new_prefs.json");
    prefs.save_to_file(&saved_path).unwrap();
    let reloaded = Preferences::load_from_file(&saved_path).unwrap();
    assert_eq!(reloaded, prefs);
}

#[test]
fn export_report_tracks_skipped_channels_consistently() {
    let dir = tempfile::tempdir().unwrap();
    let maps = sample_maps_sized(8, 8);
    let mut mask = ChannelMask::all();
    mask.height = false;
    mask.emission = false;

    let rep = export_texture_set_with_options(
        dir.path(),
        "wall",
        &maps,
        ImageExportFormat::Bmp,
        &mask,
        &ExportOptions::default(),
    )
    .unwrap();
    assert_eq!(
        rep.skipped_channels,
        vec![ChannelId::Height, ChannelId::Emission]
    );
    // diffuse, orm, normal, roughness, metallic, ao = 6 files
    assert_eq!(rep.written_files.len(), 6);
}
