use std::collections::BTreeSet;
use std::io::{Cursor, Write};

use flate2::write::ZlibEncoder;
use flate2::Compression;
use image::RgbaImage;
use pbrbuddy::palette::{
    export_gpl, export_hex, export_jasc_pal, export_palette_to_path, export_png_bytes,
    import_palette_from_path, parse_gpl, parse_hex, parse_pal_bytes, parse_png_bytes,
    ColorPalette, PaletteLibrary, PaletteSource, MS_PAINT_28_COLORS,
};
use pbrbuddy::project::{load_project, save_project, PbrProject, PBRB_MAGIC};
use pbrbuddy::theme::ThemePalette;
use pbrbuddy::types::{
    ChannelMask, DialogPurpose, DialogResult, LayerStack, ThemeId,
};
use pbrbuddy::ui_palette::{render_palette_panel, PaletteUiState};

#[test]
fn default_library_has_ms_paint_28_active_plus_all_aseprite_and_curated_palettes() {
    let lib = PaletteLibrary::default();

    // Active default is MS Paint (Classic 28)
    assert_eq!(lib.active_palette_id, "ms-paint-28");
    let active = lib.active_palette();
    assert_eq!(active.id, "ms-paint-28");
    assert_eq!(active.name, "MS Paint (Classic 28)");
    assert_eq!(active.source, PaletteSource::BuiltInDefault);
    assert_eq!(active.colors.len(), 28);
    assert_eq!(active.colors.as_slice(), &MS_PAINT_28_COLORS);
    assert_eq!(
        active.tags,
        vec![
            "retro".to_string(),
            "bold".to_string(),
            "classic".to_string(),
            "ms-paint".to_string(),
        ]
    );

    // All 20 Aseprite bundled palettes + HL1 Industrial & PS1 Warm
    let expected_aseprite = [
        ("DB16", 16),
        ("DB32", 32),
        ("PICO-8", 16),
        ("Arne16", 16),
        ("Arne32", 32),
        ("Endesga 32", 32),
        ("Endesga 64", 64),
        ("AAP-64", 64),
        ("Sweetie 16", 16),
        ("Resurrect 64", 64),
        ("Commodore 64", 16),
        ("GameBoy", 4),
        ("GameBoy Pocket", 4),
        ("NES", 54),
        ("CGA", 16),
        ("EGA", 16),
        ("Apple II", 16),
        ("ZX Spectrum", 15),
        ("Solarized", 16),
        ("NYX8", 8),
        ("HL1 Industrial", 16),
        ("PS1 Warm", 32),
    ];
    for (name, count) in expected_aseprite {
        let found = lib
            .palettes
            .iter()
            .find(|p| p.name == name)
            .unwrap_or_else(|| panic!("Missing Aseprite palette '{name}'"));
        assert_eq!(found.source, PaletteSource::BuiltInAseprite, "{name}");
        assert_eq!(found.colors.len(), count, "{name} swatch count");
    }

    // All 20 curated default palettes
    let expected_curated = [
        ("Ember Forge", 12),
        ("Glacier Drift", 12),
        ("Neon Arcade", 12),
        ("Terracotta Clay", 12),
        ("Nordic Slate", 12),
        ("Pastel Candy", 12),
        ("Cyber Grid", 12),
        ("Autumn Rust", 12),
        ("Deep Abyss", 12),
        ("Brutalist Concrete", 10),
        ("Moss & Bark", 12),
        ("Synthwave Sunset", 12),
        ("Cryo Lab", 12),
        ("Studio Skin Tones", 12),
        ("Toxic Hazard", 10),
        ("Parchment Ink", 10),
        ("Arctic Aurora", 12),
        ("Alloy & Chrome", 10),
        ("Vampire Crypt", 12),
        ("Pop Bauhaus", 10),
    ];
    for (name, count) in expected_curated {
        let found = lib
            .palettes
            .iter()
            .find(|p| p.name == name)
            .unwrap_or_else(|| panic!("Missing curated palette '{name}'"));
        assert_eq!(found.source, PaletteSource::BuiltInCurated, "{name}");
        assert_eq!(found.colors.len(), count, "{name} swatch count");
        assert!(!found.tags.is_empty(), "{name} should have tags");
    }

    assert_eq!(lib.palettes.len(), 1 + 22 + 20 + 18);
}

#[test]
fn tag_and_search_filtering_covers_required_tags() {
    let lib = PaletteLibrary::default();
    let tags = lib.all_tags();
    for required in ["warm", "cold", "retro", "modern", "bold"] {
        assert!(
            tags.contains(&required.to_string()),
            "all_tags() missing '{required}'"
        );
        let filtered = lib.filter("", &[required.to_string()]);
        assert!(
            !filtered.is_empty(),
            "Filter for tag '{required}' returned no palettes"
        );
    }

    // Multi-tag intersection + case-insensitive normalization
    let warm_bold = lib.filter("", &["  WARM ".to_string(), "Bold".to_string()]);
    assert!(warm_bold.iter().any(|p| p.name == "Ember Forge"));
    assert!(!warm_bold.iter().any(|p| p.name == "Glacier Drift"));

    // Name / tag search
    let cyber = lib.filter("cyber", &[]);
    assert_eq!(cyber.len(), 1);
    assert_eq!(cyber[0].name, "Cyber Grid");
}

#[test]
fn palette_library_crud_and_sanitize_invariants() {
    let mut lib = PaletteLibrary::default();
    let initial_len = lib.palettes.len();

    // Create + select
    let custom_id = lib.create_palette(
        "Studio Forge",
        vec!["  Warm ".to_string(), "warm".to_string(), "Custom".to_string()],
        vec![[10, 20, 30], [40, 50, 60]],
    );
    assert_eq!(lib.palettes.len(), initial_len + 1);
    assert!(lib.select_palette(&custom_id));
    assert_eq!(lib.active_palette().id, custom_id);
    assert_eq!(
        lib.active_palette().tags,
        vec!["warm".to_string(), "custom".to_string()]
    );

    // Add / edit / remove colors
    assert!(lib.add_color(&custom_id, [255, 128, 0]));
    assert_eq!(lib.active_palette().colors.len(), 3);
    assert!(lib.set_color(&custom_id, 1, [99, 88, 77]));
    assert_eq!(lib.active_palette().colors[1], [99, 88, 77]);
    assert!(!lib.set_color(&custom_id, 99, [0, 0, 0]));
    assert!(lib.remove_color(&custom_id, 0));
    assert_eq!(
        lib.active_palette().colors,
        vec![[99, 88, 77], [255, 128, 0]]
    );

    // Add / remove tags
    assert!(lib.add_tag(&custom_id, "  METAL "));
    assert!(!lib.add_tag(&custom_id, "metal")); // duplicate
    assert!(!lib.add_tag(&custom_id, "   ")); // empty
    assert!(lib.active_palette().tags.contains(&"metal".to_string()));
    assert!(lib.remove_tag(&custom_id, "METAL"));
    assert!(!lib.active_palette().tags.contains(&"metal".to_string()));

    // Duplicate + rename
    let dup_id = lib.duplicate_palette(&custom_id).expect("duplicate");
    assert!(lib.rename_palette(&dup_id, "Studio Forge v2"));
    assert_eq!(
        lib.palette_by_id(&dup_id).unwrap().name,
        "Studio Forge v2"
    );
    assert!(!lib.rename_palette(&dup_id, "   "));

    // Delete active updates active_palette_id
    assert!(lib.select_palette(&dup_id));
    assert!(lib.delete_palette(&dup_id));
    assert_ne!(lib.active_palette_id, dup_id);
    assert!(lib.palette_by_id(&lib.active_palette_id).is_some());

    // Delete guard when only 1 palette remains
    let mut single = PaletteLibrary {
        palettes: vec![lib.palettes[0].clone()],
        active_palette_id: lib.palettes[0].id.clone(),
    };
    assert!(!single.delete_palette(&single.palettes[0].id.clone()));
    assert_eq!(single.palettes.len(), 1);

    // Sanitize recovers empty library and invalid active_palette_id
    let mut empty = PaletteLibrary {
        palettes: vec![],
        active_palette_id: "missing".to_string(),
    };
    empty.sanitize();
    assert_eq!(empty.active_palette_id, "ms-paint-28");
    assert_eq!(empty.palettes.len(), 1 + 22 + 20 + 18);
}

#[test]
fn palette_import_export_gpl_hex_pal_riff_and_png_round_trips() {
    let dir = tempfile::tempdir().unwrap();
    let sample = ColorPalette {
        id: "test-triad".to_string(),
        name: "Test Triad".to_string(),
        tags: vec!["warm".to_string(), "bold".to_string()],
        colors: vec![[12, 34, 56], [200, 100, 50], [255, 240, 128], [1, 2, 3]],
        source: PaletteSource::Custom,
    };

    // 1. .gpl round-trip
    let gpl_path = dir.path().join("triad.gpl");
    export_palette_to_path(&gpl_path, &sample).unwrap();
    let gpl_loaded = import_palette_from_path(&gpl_path).unwrap();
    assert_eq!(gpl_loaded.name, "Test Triad");
    assert_eq!(gpl_loaded.colors, sample.colors);
    assert_eq!(gpl_loaded.source, PaletteSource::Imported);
    assert!(export_gpl(&sample).starts_with("GIMP Palette\n"));

    // 2. .hex round-trip + shorthand #RGB and RRGGBBAA parsing
    let hex_path = dir.path().join("triad.hex");
    export_palette_to_path(&hex_path, &sample).unwrap();
    let hex_loaded = import_palette_from_path(&hex_path).unwrap();
    assert_eq!(hex_loaded.colors, sample.colors);
    assert!(export_hex(&sample).contains("#0C2238"));

    let mixed_hex = parse_hex("#f80\n112233\n#445566AA\n", "MixedHex").unwrap();
    assert_eq!(
        mixed_hex.colors,
        vec![[255, 136, 0], [0x11, 0x22, 0x33], [0x44, 0x55, 0x66]]
    );

    // 3. .pal JASC-PAL round-trip + Microsoft binary RIFF PAL parsing
    let pal_path = dir.path().join("triad.pal");
    export_palette_to_path(&pal_path, &sample).unwrap();
    let jasc_loaded = import_palette_from_path(&pal_path).unwrap();
    assert_eq!(jasc_loaded.colors, sample.colors);
    assert!(export_jasc_pal(&sample).starts_with("JASC-PAL\n0100\n4\n"));

    // Construct a synthetic binary RIFF PAL file
    let mut riff = Vec::new();
    let data_payload_len = 4 + sample.colors.len() * 4;
    let riff_size = (4 + 8 + data_payload_len) as u32;
    riff.extend_from_slice(b"RIFF");
    riff.extend_from_slice(&riff_size.to_le_bytes());
    riff.extend_from_slice(b"PAL ");
    riff.extend_from_slice(b"data");
    riff.extend_from_slice(&(data_payload_len as u32).to_le_bytes());
    riff.extend_from_slice(&0x0300u16.to_le_bytes());
    riff.extend_from_slice(&(sample.colors.len() as u16).to_le_bytes());
    for c in &sample.colors {
        riff.extend_from_slice(&[c[0], c[1], c[2], 0]);
    }
    let riff_path = dir.path().join("triad_riff.pal");
    std::fs::write(&riff_path, &riff).unwrap();
    let riff_loaded = import_palette_from_path(&riff_path).unwrap();
    assert_eq!(riff_loaded.colors, sample.colors);

    // 4. .png round-trip (N×1 lossless RGBA PNG + transparent pixel skip + 1024 cap)
    let png_path = dir.path().join("triad.png");
    export_palette_to_path(&png_path, &sample).unwrap();
    let png_loaded = import_palette_from_path(&png_path).unwrap();
    assert_eq!(png_loaded.colors, sample.colors);

    // Verify transparent pixel skip and uniqueness preservation
    let mut img = RgbaImage::new(4, 1);
    img.put_pixel(0, 0, image::Rgba([0, 0, 0, 0])); // transparent -> skipped
    img.put_pixel(1, 0, image::Rgba([10, 20, 30, 255]));
    img.put_pixel(2, 0, image::Rgba([10, 20, 30, 255])); // duplicate -> skipped
    img.put_pixel(3, 0, image::Rgba([40, 50, 60, 128]));
    let mut raw_png = Vec::new();
    img.write_to(&mut Cursor::new(&mut raw_png), image::ImageFormat::Png)
        .unwrap();
    let parsed_png = parse_png_bytes(&raw_png, "TransTest").unwrap();
    assert_eq!(parsed_png.colors, vec![[10, 20, 30], [40, 50, 60]]);

    // Verify 1024-color cap on PNG import
    let mut big_img = RgbaImage::new(40, 40);
    for y in 0..40u32 {
        for x in 0..40u32 {
            let idx = y * 40 + x;
            big_img.put_pixel(
                x,
                y,
                image::Rgba([(idx & 0xFF) as u8, ((idx >> 8) * 32) as u8, 127, 255]),
            );
        }
    }
    let mut big_png = Vec::new();
    big_img
        .write_to(&mut Cursor::new(&mut big_png), image::ImageFormat::Png)
        .unwrap();
    let capped = parse_png_bytes(&big_png, "Big").unwrap();
    assert_eq!(capped.colors.len(), 1024);

    // Error handling on invalid inputs
    assert!(parse_gpl("NOT A GPL FILE\n1 2 3\n", "bad").is_err());
    assert!(parse_hex("ZZZZZZ\n", "bad").is_err());
    assert!(parse_pal_bytes(b"RIFF\x10\x00\x00\x00PAL data", "bad").is_err());
    assert!(parse_pal_bytes(b"BAD-PAL\n0100\n1\n0 0 0\n", "bad").is_err());
    assert!(export_png_bytes(&ColorPalette {
        id: "empty".into(),
        name: "Empty".into(),
        tags: vec![],
        colors: vec![],
        source: PaletteSource::Custom,
    })
    .is_err());
    let bad_ext = dir.path().join("unsupported.xyz");
    assert!(export_palette_to_path(&bad_ext, &sample).is_err());
    assert!(import_palette_from_path(&bad_ext).is_err());
}

#[test]
fn pbrb_persists_custom_and_active_palettes_and_loads_legacy_files() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("palette_persist.pbrb");

    let stack = LayerStack::new_with_base(4, 4, "Base", vec![255; 4 * 4 * 4]);
    let base_id = stack.layers[0].id;
    let mut proj = PbrProject::new("pal_proj", 4, 4, stack);
    let custom_id = proj.palette_library.create_palette(
        "My Studio Palette",
        vec!["warm".to_string(), "studio".to_string()],
        vec![[220, 120, 40], [30, 40, 50]],
    );
    assert!(proj.palette_library.select_palette(&custom_id));
    proj.material_channels = ChannelMask {
        metallic: false,
        ..ChannelMask::all()
    };
    proj.locked_alpha_layer_ids = BTreeSet::from([base_id, 999_999]); // 999_999 is stale

    save_project(&path, &proj).unwrap();
    let loaded = load_project(&path).unwrap();

    assert_eq!(loaded.palette_library.active_palette_id, custom_id);
    let active = loaded.palette_library.active_palette();
    assert_eq!(active.name, "My Studio Palette");
    assert_eq!(active.colors, vec![[220, 120, 40], [30, 40, 50]]);
    assert_eq!(
        active.tags,
        vec!["warm".to_string(), "studio".to_string()]
    );
    assert!(!loaded.material_channels.metallic);
    assert_eq!(loaded.locked_alpha_layer_ids, BTreeSet::from([base_id]));

    // Legacy .pbrb JSON without the new #[serde(default)] fields
    let legacy_path = dir.path().join("legacy.pbrb");
    let full_val = serde_json::to_value(&proj).unwrap();
    let mut obj = full_val.as_object().unwrap().clone();
    obj.remove("palette_library");
    obj.remove("pbr_options");
    obj.remove("material_channels");
    obj.remove("extended_filters");
    obj.remove("export_options");
    obj.remove("locked_alpha_layer_ids");
    let legacy_json = serde_json::to_vec(&obj).unwrap();

    let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
    enc.write_all(&legacy_json).unwrap();
    let compressed = enc.finish().unwrap();
    let mut raw = Vec::new();
    raw.extend_from_slice(PBRB_MAGIC);
    raw.extend_from_slice(&compressed);
    std::fs::write(&legacy_path, &raw).unwrap();

    let legacy_loaded = load_project(&legacy_path).unwrap();
    assert_eq!(
        legacy_loaded.palette_library.active_palette_id,
        "ms-paint-28"
    );
    assert_eq!(legacy_loaded.material_channels, ChannelMask::all());
    assert!(legacy_loaded.locked_alpha_layer_ids.is_empty());
}

#[test]
fn ui_palette_headless_helpers_and_render_smoke() {
    let mut lib = PaletteLibrary::default();
    let mut state = PaletteUiState::default();

    // Tag filter toggle + filtered_palettes
    state.toggle_tag_filter("Warm");
    assert_eq!(state.selected_tags, vec!["warm".to_string()]);
    assert!(state
        .filtered_palettes(&lib)
        .iter()
        .all(|p| p.tags.contains(&"warm".to_string())));
    state.clear_tag_filters();
    assert_eq!(state.filtered_palettes(&lib).len(), lib.palettes.len());

    // Create, rename, add tag, delete via UI state helpers
    let created = state.create_and_select_palette(
        &mut lib,
        "UI Custom",
        vec!["modern".to_string()],
        vec![[10, 20, 30]],
    );
    assert_eq!(lib.active_palette_id, created);
    state.start_rename(&lib);
    state.rename_buffer = "UI Renamed".to_string();
    assert!(state.commit_rename(&mut lib));
    assert_eq!(lib.active_palette().name, "UI Renamed");
    state.new_tag_input = "Bold".to_string();
    assert!(state.commit_new_tag(&mut lib));
    assert!(lib.active_palette().tags.contains(&"bold".to_string()));

    // Dialog request + result handling (import & export)
    let dir = tempfile::tempdir().unwrap();
    let export_req = PaletteUiState::build_export_dialog_request(lib.active_palette());
    assert_eq!(
        export_req.purpose,
        DialogPurpose::ExportPalette(created.clone())
    );
    let out_hex = dir.path().join("ui_export.hex");
    state.handle_dialog_result(
        &mut lib,
        DialogResult {
            purpose: DialogPurpose::ExportPalette(created.clone()),
            outcome: Ok(Some(out_hex.clone())),
        },
    );
    assert!(out_hex.exists());

    let import_req = PaletteUiState::build_import_dialog_request();
    assert_eq!(import_req.purpose, DialogPurpose::ImportPalette);
    let imported = state.handle_dialog_result(
        &mut lib,
        DialogResult {
            purpose: DialogPurpose::ImportPalette,
            outcome: Ok(Some(out_hex)),
        },
    );
    assert!(imported);
    assert_eq!(lib.active_palette().source, PaletteSource::Imported);

    // Render smoke test (collapsed and expanded)
    let ctx = egui::Context::default();
    let pal = ThemePalette::for_theme(ThemeId::VguiClassic);
    for expanded in [false, true] {
        state.expanded = expanded;
        let mut raw = egui::RawInput::default();
        raw.screen_rect = Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::Vec2::new(320.0, 640.0),
        ));
        ctx.begin_pass(raw);
        egui::CentralPanel::default().show(&ctx, |ui| {
            let outcome = render_palette_panel(
                ui,
                &pal,
                &mut lib,
                &mut state,
                [255, 0, 0, 255],
                [0, 0, 0, 255],
                None,
                Some(&ctx),
            );
            assert!(outcome.set_fg.is_none());
        });
        let output = ctx.end_pass();
        assert!(!output.shapes.is_empty());
    }
}

#[test]
fn expanded_32_64_128_color_palettes_have_exact_unique_counts_and_tags() {
    use std::collections::HashSet;

    let mut lib = PaletteLibrary::default();
    let expected = [
        ("pico-extended-32", "PICO-8 Extended 32", 32usize, "32-color"),
        ("sweet-canyon-32", "Sweet Canyon 32", 32, "32-color"),
        ("source-industrial-32", "Source Industrial 32", 32, "32-color"),
        ("nordic-frost-32", "Nordic Frost 32", 32, "32-color"),
        ("gothic-dungeon-32", "Gothic Dungeon 32", 32, "32-color"),
        ("pastel-dream-32", "Pastel Dream 32", 32, "32-color"),
        ("ega-full-64", "EGA Full 64", 64, "64-color"),
        ("retro-console-64", "Retro Console 64", 64, "64-color"),
        ("ps1-gritty-64", "PS1 Gritty 64", 64, "64-color"),
        ("material-studio-64", "Material Studio 64", 64, "64-color"),
        ("neon-synth-64", "Neon Synth 64", 64, "64-color"),
        ("botanical-earth-64", "Botanical Earth 64", 64, "64-color"),
        ("master-spectrum-128", "Master Spectrum 128", 128, "128-color"),
        ("retro-vga-128", "Retro VGA 128", 128, "128-color"),
        ("ps1-world-128", "PS1 World 128", 128, "128-color"),
        ("pbr-materials-128", "PBR Materials 128", 128, "128-color"),
        ("pastel-painter-128", "Pastel Painter 128", 128, "128-color"),
        ("horror-noir-128", "Horror Noir 128", 128, "128-color"),
    ];

    for (id, name, count, size_tag) in expected {
        let p = lib
            .palette_by_id(id)
            .unwrap_or_else(|| panic!("Missing expanded palette '{id}'"));
        assert_eq!(p.name, name);
        assert_eq!(p.source, PaletteSource::BuiltInCurated, "{id}");
        assert_eq!(p.colors.len(), count, "{id} count");
        assert!(
            p.tags.contains(&size_tag.to_string()),
            "{id} missing size tag '{size_tag}'"
        );
        let uniq: HashSet<[u8; 3]> = p.colors.iter().copied().collect();
        assert_eq!(
            uniq.len(),
            count,
            "{id} contains duplicate colors ({} unique of {count})",
            uniq.len()
        );
    }

    // Tag filters return exact sizes
    let p32 = lib.filter("", &["32-color".to_string()]);
    assert!(p32.len() >= 10);
    assert!(p32.iter().all(|p| p.colors.len() == 32));

    let p64 = lib.filter("", &["64-color".to_string()]);
    assert!(p64.len() >= 9);
    assert!(p64.iter().all(|p| p.colors.len() == 64));

    let p128 = lib.filter("", &["128-color".to_string()]);
    assert!(p128.len() >= 6);
    assert!(p128.iter().all(|p| p.colors.len() == 128));

    // EGA Full 64 contains all 64 exact 6-bit RGB combinations
    let ega = lib.palette_by_id("ega-full-64").unwrap();
    for &r in &[0x00u8, 0x55, 0xAA, 0xFF] {
        for &g in &[0x00u8, 0x55, 0xAA, 0xFF] {
            for &b in &[0x00u8, 0x55, 0xAA, 0xFF] {
                assert!(
                    ega.colors.contains(&[r, g, b]),
                    "EGA Full 64 missing [{r:#04X}, {g:#04X}, {b:#04X}]"
                );
            }
        }
    }

    // Selecting a 128-color palette renders cleanly in headless egui
    assert!(lib.select_palette("master-spectrum-128"));
    let mut state = PaletteUiState {
        expanded: true,
        ..PaletteUiState::default()
    };
    let ctx = egui::Context::default();
    let pal = ThemePalette::for_theme(ThemeId::VguiClassic);
    let mut raw = egui::RawInput::default();
    raw.screen_rect = Some(egui::Rect::from_min_size(
        egui::Pos2::ZERO,
        egui::Vec2::new(320.0, 640.0),
    ));
    ctx.begin_pass(raw);
    egui::CentralPanel::default().show(&ctx, |ui| {
        let _ = render_palette_panel(
            ui,
            &pal,
            &mut lib,
            &mut state,
            [255, 0, 0, 255],
            [0, 0, 0, 255],
            None,
            Some(&ctx),
        );
    });
    let output = ctx.end_pass();
    assert!(!output.shapes.is_empty());
}
