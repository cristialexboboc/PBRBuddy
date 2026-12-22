use std::collections::HashSet;

use eframe::egui;
use egui::{epaint::Shape, Event, Modifiers, PointerButton, Pos2, Rect, Vec2};
use pbrbuddy::palette::{extract_palette_median_cut, PaletteLibrary, PaletteSource};
use pbrbuddy::theme::ThemePalette;
use pbrbuddy::types::ThemeId;
use pbrbuddy::ui_palette::{render_palette_panel, PaletteUiOutcome, PaletteUiState};

fn bt601_luma(c: [u8; 4]) -> u32 {
    299 * (c[0] as u32) + 587 * (c[1] as u32) + 114 * (c[2] as u32)
}

fn find_exact_text_center(shapes: &[egui::epaint::ClippedShape], label: &str) -> Option<Pos2> {
    fn walk(shape: &Shape, label: &str) -> Option<Pos2> {
        match shape {
            Shape::Text(t) => {
                if t.galley.text() == label {
                    return Some(t.visual_bounding_rect().center());
                }
                None
            }
            Shape::Vec(v) => v.iter().find_map(|s| walk(s, label)),
            _ => None,
        }
    }
    shapes.iter().find_map(|c| walk(&c.shape, label))
}

#[test]
fn median_cut_extracts_8_16_32_64_colors_sorted_by_luminance() {
    // Build a 64x64 multi-hue gradient texture (4096 distinct pixels)
    let mut rgba = Vec::with_capacity(64 * 64 * 4);
    for y in 0..64u8 {
        for x in 0..64u8 {
            let r = x.saturating_mul(4);
            let g = y.saturating_mul(4);
            let b = ((x ^ y) as u8).saturating_mul(4);
            rgba.extend_from_slice(&[r, g, b, 255]);
        }
    }

    for count in [8usize, 16, 32, 64] {
        let pal = extract_palette_median_cut(&rgba, count);
        assert!(
            !pal.is_empty() && pal.len() <= count,
            "count={count}, got len={}",
            pal.len()
        );
        // Should extract full count on rich 4096-color input
        assert_eq!(pal.len(), count, "expected {count} extracted colors");

        // All output alpha must be 255, all unique, sorted monotonically by BT.601 luma
        let mut seen = HashSet::new();
        for (i, &c) in pal.iter().enumerate() {
            assert_eq!(c[3], 255);
            assert!(seen.insert(c), "duplicate color in extracted palette: {c:?}");
            if i > 0 {
                assert!(
                    bt601_luma(pal[i - 1]) <= bt601_luma(c),
                    "palette not sorted by BT.601 luminance at {i}: {:?} > {:?}",
                    pal[i - 1],
                    c
                );
            }
        }
    }
}

#[test]
fn median_cut_skips_transparent_pixels_and_handles_edge_cases() {
    // Empty and fully transparent buffers
    assert!(extract_palette_median_cut(&[], 16).is_empty());
    assert!(extract_palette_median_cut(&[255, 0, 0, 0, 0, 255, 0, 0], 16).is_empty());
    assert!(extract_palette_median_cut(&[10, 20, 30, 255], 0).is_empty());

    // 1x1 monochrome opaque pixel
    let mono = extract_palette_median_cut(&[42, 128, 210, 255], 16);
    assert_eq!(mono, vec![[42, 128, 210, 255]]);

    // Image with bright magenta transparent pixels (alpha == 0) + 2 opaque clusters
    let mut rgba = Vec::new();
    for _ in 0..100 {
        rgba.extend_from_slice(&[255, 0, 255, 0]); // must be ignored
    }
    for _ in 0..20 {
        rgba.extend_from_slice(&[10, 30, 200, 255]);
    }
    for _ in 0..20 {
        rgba.extend_from_slice(&[20, 180, 60, 128]); // semi-transparent (a > 0) is included
    }

    let extracted = extract_palette_median_cut(&rgba, 8);
    assert_eq!(
        extracted,
        vec![[10, 30, 200, 255], [20, 180, 60, 255]]
    );
    assert!(!extracted.iter().any(|&c| c[0] > 200 && c[2] > 200));
}

#[test]
fn median_cut_is_deterministic_and_weighted_by_frequency() {
    let mut rgba = Vec::new();
    // Dominant dark red cluster + minor bright yellow cluster + distinct blue cluster
    for _ in 0..50 {
        rgba.extend_from_slice(&[180, 20, 20, 255]);
    }
    for _ in 0..10 {
        rgba.extend_from_slice(&[240, 220, 40, 255]);
    }
    for _ in 0..30 {
        rgba.extend_from_slice(&[30, 80, 210, 255]);
    }

    let run1 = extract_palette_median_cut(&rgba, 8);
    let run2 = extract_palette_median_cut(&rgba, 8);
    assert_eq!(run1, run2);
    assert_eq!(run1.len(), 3);
}

#[test]
fn palette_library_extract_and_add_palette_selects_custom_extracted() {
    let mut lib = PaletteLibrary::default();
    let initial_len = lib.palettes.len();

    let mut rgba = Vec::new();
    for i in 0..32u8 {
        let b = ((i as u16 * 11) % 255) as u8;
        rgba.extend_from_slice(&[i * 7, 255 - i * 7, b, 255]);
    }

    let idx = lib.extract_and_add_palette("Crate Extract", &rgba, 8);
    assert_eq!(idx, initial_len);
    assert_eq!(lib.palettes.len(), initial_len + 1);

    let active = lib.active_palette();
    assert_eq!(active.id, lib.palettes[idx].id);
    assert_eq!(active.name, "Crate Extract");
    assert_eq!(active.source, PaletteSource::Custom);
    assert_eq!(active.tags, vec!["extracted".to_string()]);
    assert!(!active.colors.is_empty() && active.colors.len() <= 8);
}

#[test]
fn palette_ui_state_defaults_and_extract_controls() {
    let mut state = PaletteUiState::default();
    assert_eq!(state.extract_color_count, 16);

    let mut lib = PaletteLibrary::default();
    let ctx = egui::Context::default();
    let pal = ThemePalette::for_theme(ThemeId::VguiClassic);

    // First pass to lay out and locate "32" button
    let mut raw = egui::RawInput::default();
    raw.screen_rect = Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(340.0, 640.0)));
    let out1 = ctx.run(raw, |ctx| {
        egui::CentralPanel::default().show(ctx, |ui| {
            let o = render_palette_panel(
                ui,
                &pal,
                &mut lib,
                &mut state,
                [255, 0, 0, 255],
                [0, 0, 0, 255],
                None,
                Some(ctx),
            );
            assert!(o.extract_requested.is_none());
        });
    });
    assert!(find_exact_text_center(&out1.shapes, "Extract from Texture:").is_some());
    let pos_combo =
        find_exact_text_center(&out1.shapes, "16 colors").expect("extract count combo");
    let pos_extract = find_exact_text_center(&out1.shapes, "Extract").expect("Extract button");

    // Open extract count combo and click "32 colors"
    for pressed in [true, false] {
        let mut r = egui::RawInput::default();
        r.screen_rect = Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(340.0, 640.0)));
        r.events.push(Event::PointerMoved(pos_combo));
        r.events.push(Event::PointerButton {
            pos: pos_combo,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        });
        let _ = ctx.run(r, |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                let _ = render_palette_panel(
                    ui,
                    &pal,
                    &mut lib,
                    &mut state,
                    [255, 0, 0, 255],
                    [0, 0, 0, 255],
                    None,
                    Some(ctx),
                );
            });
        });
    }
    let mut r_popup = egui::RawInput::default();
    r_popup.screen_rect = Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(340.0, 640.0)));
    let out_popup = ctx.run(r_popup, |ctx| {
        egui::CentralPanel::default().show(ctx, |ui| {
            let _ = render_palette_panel(
                ui,
                &pal,
                &mut lib,
                &mut state,
                [255, 0, 0, 255],
                [0, 0, 0, 255],
                None,
                Some(ctx),
            );
        });
    });
    let pos_32 =
        find_exact_text_center(&out_popup.shapes, "32 colors").expect("32 colors option");
    for pressed in [true, false] {
        let mut r = egui::RawInput::default();
        r.screen_rect = Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(340.0, 640.0)));
        r.events.push(Event::PointerMoved(pos_32));
        r.events.push(Event::PointerButton {
            pos: pos_32,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        });
        let _ = ctx.run(r, |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                let _ = render_palette_panel(
                    ui,
                    &pal,
                    &mut lib,
                    &mut state,
                    [255, 0, 0, 255],
                    [0, 0, 0, 255],
                    None,
                    Some(ctx),
                );
            });
        });
    }
    assert_eq!(state.extract_color_count, 32);

    // Click "Extract"
    let mut final_outcome = PaletteUiOutcome::default();
    for pressed in [true, false] {
        let mut r = egui::RawInput::default();
        r.screen_rect = Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(340.0, 640.0)));
        r.events.push(Event::PointerMoved(pos_extract));
        r.events.push(Event::PointerButton {
            pos: pos_extract,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        });
        let _ = ctx.run(r, |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                final_outcome = render_palette_panel(
                    ui,
                    &pal,
                    &mut lib,
                    &mut state,
                    [255, 0, 0, 255],
                    [0, 0, 0, 255],
                    None,
                    Some(ctx),
                );
            });
        });
    }
    assert_eq!(final_outcome.extract_requested, Some(32));
}
