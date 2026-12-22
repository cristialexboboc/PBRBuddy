use egui::{Color32, Rounding, Sense, Stroke, Vec2};

use crate::palette::{
    export_palette_to_path, import_palette_from_path, normalize_tag, ColorPalette, PaletteLibrary,
};
use crate::theme::{vgui_button, vgui_panel_frame, ThemePalette};
use crate::types::{DialogPurpose, DialogRequest, DialogResult};
use crate::ui_export::DialogRunner;

const FEATURED_TAGS: [&str; 8] = [
    "warm",
    "cold",
    "retro",
    "modern",
    "bold",
    "32-color",
    "64-color",
    "128-color",
];

fn sample_preview_colors(colors: &[[u8; 3]], max_samples: usize) -> Vec<[u8; 3]> {
    if colors.len() <= max_samples || max_samples <= 1 {
        return colors.iter().take(max_samples).copied().collect();
    }
    let last = colors.len() - 1;
    let denom = max_samples - 1;
    (0..max_samples)
        .map(|i| colors[(i * last) / denom])
        .collect()
}

#[derive(Debug, Clone)]
pub struct PaletteUiState {
    pub expanded: bool,
    pub search_query: String,
    pub selected_tags: Vec<String>,
    pub edit_swatches_mode: bool,
    pub selected_swatch: Option<usize>,
    pub rename_active: bool,
    pub rename_buffer: String,
    pub new_tag_input: String,
    pub status_message: Option<String>,
    pub status_is_error: bool,
    pub extract_color_count: usize,
}

impl Default for PaletteUiState {
    fn default() -> Self {
        Self {
            expanded: false,
            search_query: String::new(),
            selected_tags: Vec::new(),
            edit_swatches_mode: false,
            selected_swatch: None,
            rename_active: false,
            rename_buffer: String::new(),
            new_tag_input: String::new(),
            status_message: None,
            status_is_error: false,
            extract_color_count: 16,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct PaletteUiOutcome {
    pub set_fg: Option<[u8; 4]>,
    pub set_bg: Option<[u8; 4]>,
    pub palette_changed: bool,
    pub dialog_request: Option<DialogRequest>,
    pub extract_requested: Option<usize>,
}

impl PaletteUiState {
    pub fn toggle_tag_filter(&mut self, tag: &str) {
        let norm = normalize_tag(tag);
        if norm.is_empty() || norm == "all" {
            self.selected_tags.clear();
            return;
        }
        if let Some(pos) = self.selected_tags.iter().position(|t| t == &norm) {
            self.selected_tags.remove(pos);
        } else {
            self.selected_tags.push(norm);
        }
    }

    pub fn clear_tag_filters(&mut self) {
        self.selected_tags.clear();
    }

    pub fn filtered_palettes<'a>(&self, library: &'a PaletteLibrary) -> Vec<&'a ColorPalette> {
        library.filter(&self.search_query, &self.selected_tags)
    }

    pub fn create_and_select_palette(
        &mut self,
        library: &mut PaletteLibrary,
        name: &str,
        tags: Vec<String>,
        colors: Vec<[u8; 3]>,
    ) -> String {
        let id = library.create_palette(name, tags, colors);
        library.select_palette(&id);
        self.selected_swatch = None;
        self.rename_active = false;
        self.set_status(format!("Created palette '{name}'."), false);
        id
    }

    pub fn duplicate_and_select_active(&mut self, library: &mut PaletteLibrary) -> Option<String> {
        let active_id = library.active_palette().id.clone();
        let new_id = library.duplicate_palette(&active_id)?;
        library.select_palette(&new_id);
        self.selected_swatch = None;
        self.rename_active = false;
        let new_name = library.active_palette().name.clone();
        self.set_status(format!("Duplicated palette as '{new_name}'."), false);
        Some(new_id)
    }

    pub fn start_rename(&mut self, library: &PaletteLibrary) {
        self.rename_buffer = library.active_palette().name.clone();
        self.rename_active = true;
    }

    pub fn commit_rename(&mut self, library: &mut PaletteLibrary) -> bool {
        let active_id = library.active_palette().id.clone();
        let ok = library.rename_palette(&active_id, &self.rename_buffer);
        if ok {
            let new_name = library.active_palette().name.clone();
            self.rename_active = false;
            self.set_status(format!("Renamed palette to '{new_name}'."), false);
        } else {
            self.set_status("Palette name cannot be empty.", true);
        }
        ok
    }

    pub fn delete_active(&mut self, library: &mut PaletteLibrary) -> bool {
        let active_id = library.active_palette().id.clone();
        let active_name = library.active_palette().name.clone();
        if library.delete_palette(&active_id) {
            self.selected_swatch = None;
            self.rename_active = false;
            self.set_status(format!("Deleted palette '{active_name}'."), false);
            true
        } else {
            self.set_status("Cannot delete the last remaining palette.", true);
            false
        }
    }

    pub fn commit_new_tag(&mut self, library: &mut PaletteLibrary) -> bool {
        let active_id = library.active_palette().id.clone();
        let tag = self.new_tag_input.trim().to_string();
        if tag.is_empty() {
            return false;
        }
        let added = library.add_tag(&active_id, &tag);
        if added {
            self.new_tag_input.clear();
            self.set_status(format!("Added tag '{}'.", normalize_tag(&tag)), false);
        } else {
            self.set_status("Tag is empty or already present.", true);
        }
        added
    }

    pub fn build_import_dialog_request() -> DialogRequest {
        DialogRequest {
            purpose: DialogPurpose::ImportPalette,
            title: "Import Palette (.gpl, .hex, .pal, .png)".to_string(),
            default_dir: None,
            default_name: None,
            filters: vec![
                (
                    "Palette Files".to_string(),
                    vec![
                        "gpl".to_string(),
                        "hex".to_string(),
                        "pal".to_string(),
                        "png".to_string(),
                    ],
                ),
                ("GIMP Palette".to_string(), vec!["gpl".to_string()]),
                ("Hex Palette".to_string(), vec!["hex".to_string()]),
                ("JASC/RIFF Palette".to_string(), vec!["pal".to_string()]),
                ("PNG Palette".to_string(), vec!["png".to_string()]),
            ],
            pick_folder: false,
            save_dialog: false,
        }
    }

    pub fn build_export_dialog_request(pal: &ColorPalette) -> DialogRequest {
        DialogRequest {
            purpose: DialogPurpose::ExportPalette(pal.id.clone()),
            title: format!("Export Palette '{}'", pal.name),
            default_dir: None,
            default_name: Some(format!("{}.gpl", pal.id)),
            filters: vec![
                ("GIMP Palette (*.gpl)".to_string(), vec!["gpl".to_string()]),
                ("Lospec Hex (*.hex)".to_string(), vec!["hex".to_string()]),
                ("JASC Palette (*.pal)".to_string(), vec!["pal".to_string()]),
                ("PNG Swatch (*.png)".to_string(), vec!["png".to_string()]),
            ],
            pick_folder: false,
            save_dialog: true,
        }
    }

    pub fn handle_dialog_result(
        &mut self,
        library: &mut PaletteLibrary,
        result: DialogResult,
    ) -> bool {
        match result.purpose {
            DialogPurpose::ImportPalette => match result.outcome {
                Ok(Some(path)) => match import_palette_from_path(&path) {
                    Ok(pal) => {
                        let name = pal.name.clone();
                        let count = pal.colors.len();
                        let id = library.add_imported_palette(pal);
                        library.select_palette(&id);
                        self.selected_swatch = None;
                        self.set_status(
                            format!("Imported '{name}' ({count} colors)."),
                            false,
                        );
                        true
                    }
                    Err(e) => {
                        self.set_status(format!("Import failed: {e}"), true);
                        false
                    }
                },
                Ok(None) => {
                    self.set_status("Palette import cancelled.", false);
                    false
                }
                Err(e) => {
                    self.set_status(format!("Import dialog error: {e}"), true);
                    false
                }
            },
            DialogPurpose::ExportPalette(pal_id) => match result.outcome {
                Ok(Some(path)) => {
                    let Some(pal) = library.palette_by_id(&pal_id) else {
                        self.set_status("Target palette no longer exists.", true);
                        return false;
                    };
                    match export_palette_to_path(&path, pal) {
                        Ok(()) => {
                            self.set_status(
                                format!("Exported '{}' to '{}'.", pal.name, path.display()),
                                false,
                            );
                            false
                        }
                        Err(e) => {
                            self.set_status(format!("Export failed: {e}"), true);
                            false
                        }
                    }
                }
                Ok(None) => {
                    self.set_status("Palette export cancelled.", false);
                    false
                }
                Err(e) => {
                    self.set_status(format!("Export dialog error: {e}"), true);
                    false
                }
            },
            _ => false,
        }
    }

    fn set_status(&mut self, msg: impl Into<String>, is_error: bool) {
        self.status_message = Some(msg.into());
        self.status_is_error = is_error;
    }
}

fn swatch_grid_dims(avail_w: f32, min_cell: f32, max_cols: usize, gap: f32) -> (usize, f32) {
    let w = avail_w.max(min_cell);
    let cols = (((w + gap) / (min_cell + gap)).floor() as usize).clamp(1, max_cols.max(1));
    let cell_w = ((w - gap * (cols.saturating_sub(1) as f32)) / (cols as f32)).max(10.0);
    (cols, cell_w)
}

#[derive(Debug, Clone, Copy)]
enum SwatchMenuAction {
    SetBg([u8; 3]),
    AddAfter(usize),
    AddEnd,
    Replace(usize),
    Remove(usize),
    ResetActiveDefault,
    ResetAllDefault,
}

pub fn render_palette_panel(
    ui: &mut egui::Ui,
    pal: &ThemePalette,
    library: &mut PaletteLibrary,
    ui_state: &mut PaletteUiState,
    fg_color: [u8; 4],
    bg_color: [u8; 4],
    mut dialog_runner: Option<&mut DialogRunner>,
    ctx: Option<&egui::Context>,
) -> PaletteUiOutcome {
    let mut outcome = PaletteUiOutcome::default();

    // Active palette selector + Expand toggle
    let active_snapshot = library.active_palette().clone();
    ui.horizontal_wrapped(|ui| {
        let combo_label = format!(
            "{} ({})",
            active_snapshot.name,
            active_snapshot.colors.len()
        );
        let all_items: Vec<(String, String, usize)> = library
            .palettes
            .iter()
            .map(|p| (p.id.clone(), p.name.clone(), p.colors.len()))
            .collect();
        egui::ComboBox::from_id_salt("palette_library_combo")
            .selected_text(combo_label)
            .show_ui(ui, |ui| {
                for (pid, pname, pcount) in &all_items {
                    let is_sel = *pid == active_snapshot.id;
                    if ui
                        .selectable_label(is_sel, format!("{pname} ({pcount})"))
                        .clicked()
                    {
                        if library.select_palette(pid) {
                            ui_state.selected_swatch = None;
                            ui_state.rename_active = false;
                            outcome.palette_changed = true;
                        }
                    }
                }
            });

        let expand_lbl = if ui_state.expanded {
            "Collapse"
        } else {
            "Expand Library"
        };
        if vgui_button(ui, expand_lbl, ui_state.expanded, pal).clicked() {
            ui_state.expanded = !ui_state.expanded;
        }
    });

    ui.add_space(3.0);

    // Swatch Grid for Active Palette
    let active_after_combo = library.active_palette().clone();
    let active_id_for_menu = active_after_combo.id.clone();
    let active_is_builtin = PaletteLibrary::is_builtin_palette_id(&active_id_for_menu);
    let fg_rgb = [fg_color[0], fg_color[1], fg_color[2]];
    let mut menu_action: Option<SwatchMenuAction> = None;

    let (pcols, pcell_w) = swatch_grid_dims(ui.available_width(), 16.0, 8, 2.0);
    let swatch_sz = pcell_w.clamp(12.0, 22.0);
    if active_after_combo.colors.is_empty() {
        let empty_resp = ui.add(
            egui::Label::new(
                egui::RichText::new(
                    "No swatches in active palette. Right-click or click [+ Add FG].",
                )
                .small()
                .color(pal.text_muted),
            )
            .sense(Sense::click()),
        );
        empty_resp.context_menu(|ui| {
            if ui.button("Add FG Color to End").clicked() {
                menu_action = Some(SwatchMenuAction::AddEnd);
                ui.close_menu();
            }
            ui.separator();
            if ui
                .add_enabled(
                    active_is_builtin,
                    egui::Button::new("Reset Palette to Default"),
                )
                .clicked()
            {
                menu_action = Some(SwatchMenuAction::ResetActiveDefault);
                ui.close_menu();
            }
            if ui.button("Reset All Palettes to Default").clicked() {
                menu_action = Some(SwatchMenuAction::ResetAllDefault);
                ui.close_menu();
            }
        });
    } else {
        let mut render_swatch_grid = |ui: &mut egui::Ui| {
            egui::Grid::new("palette_swatch_grid")
                .num_columns(pcols)
                .min_col_width(0.0)
                .spacing(Vec2::new(2.0, 2.0))
                .show(ui, |ui| {
                    for (idx, rgb) in active_after_combo.colors.iter().enumerate() {
                        let c = Color32::from_rgb(rgb[0], rgb[1], rgb[2]);
                        let (rect, resp) =
                            ui.allocate_exact_size(Vec2::splat(swatch_sz), Sense::click());
                        let is_fg = fg_color[0..3] == *rgb;
                        let is_bg = bg_color[0..3] == *rgb;
                        let is_edit_sel =
                            ui_state.edit_swatches_mode && ui_state.selected_swatch == Some(idx);

                        ui.painter().rect_filled(rect, Rounding::ZERO, c);
                        let (stroke_w, stroke_c) = if is_edit_sel || is_fg {
                            (1.5_f32, pal.accent_bright)
                        } else if is_bg {
                            (1.5_f32, pal.accent)
                        } else if resp.hovered() {
                            (1.0_f32, pal.bevel_light)
                        } else {
                            (1.0_f32, pal.bevel_dark)
                        };
                        ui.painter().rect_stroke(
                            rect,
                            Rounding::ZERO,
                            Stroke::new(stroke_w, stroke_c),
                        );

                        if resp.clicked() {
                            if ui_state.edit_swatches_mode {
                                ui_state.selected_swatch = Some(idx);
                            } else {
                                outcome.set_fg = Some([rgb[0], rgb[1], rgb[2], 255]);
                            }
                        }
                        if resp.middle_clicked() {
                            outcome.set_bg = Some([rgb[0], rgb[1], rgb[2], 255]);
                        }
                        resp.context_menu(|ui| {
                            ui.label(
                                egui::RichText::new(format!(
                                    "#{:02X}{:02X}{:02X}",
                                    rgb[0], rgb[1], rgb[2]
                                ))
                                .strong(),
                            );
                            ui.separator();
                            if ui.button("Set as Background (BG)").clicked() {
                                menu_action = Some(SwatchMenuAction::SetBg(*rgb));
                                ui.close_menu();
                            }
                            ui.separator();
                            if ui.button("Add FG Color Here").clicked() {
                                menu_action = Some(SwatchMenuAction::AddAfter(idx));
                                ui.close_menu();
                            }
                            if ui.button("Add FG Color to End").clicked() {
                                menu_action = Some(SwatchMenuAction::AddEnd);
                                ui.close_menu();
                            }
                            if ui.button("Replace with FG Color").clicked() {
                                menu_action = Some(SwatchMenuAction::Replace(idx));
                                ui.close_menu();
                            }
                            if ui.button("Remove Color").clicked() {
                                menu_action = Some(SwatchMenuAction::Remove(idx));
                                ui.close_menu();
                            }
                            ui.separator();
                            if ui
                                .add_enabled(
                                    active_is_builtin,
                                    egui::Button::new("Reset Palette to Default"),
                                )
                                .clicked()
                            {
                                menu_action = Some(SwatchMenuAction::ResetActiveDefault);
                                ui.close_menu();
                            }
                            if ui.button("Reset All Palettes to Default").clicked() {
                                menu_action = Some(SwatchMenuAction::ResetAllDefault);
                                ui.close_menu();
                            }
                        });
                        resp.on_hover_text(format!(
                            "#{:02X}{:02X}{:02X} (LMB: FG, MMB: BG, RMB: Menu)",
                            rgb[0], rgb[1], rgb[2]
                        ));

                        if idx % pcols == pcols - 1 {
                            ui.end_row();
                        }
                    }
                });
        };
        if active_after_combo.colors.len() > 64 {
            egui::ScrollArea::vertical()
                .id_salt("palette_swatch_scroll")
                .max_height(216.0)
                .auto_shrink([false, true])
                .show(ui, render_swatch_grid);
        } else {
            render_swatch_grid(ui);
        }
    }

    if let Some(action) = menu_action {
        match action {
            SwatchMenuAction::SetBg(rgb) => {
                outcome.set_bg = Some([rgb[0], rgb[1], rgb[2], 255]);
            }
            SwatchMenuAction::AddAfter(idx) => {
                if library.insert_color(&active_id_for_menu, idx + 1, fg_rgb) {
                    if ui_state.edit_swatches_mode {
                        ui_state.selected_swatch = Some(idx + 1);
                    }
                    ui_state.set_status(
                        format!("Added #{:02X}{:02X}{:02X} after swatch #{}.", fg_rgb[0], fg_rgb[1], fg_rgb[2], idx + 1),
                        false,
                    );
                    outcome.palette_changed = true;
                }
            }
            SwatchMenuAction::AddEnd => {
                if library.add_color(&active_id_for_menu, fg_rgb) {
                    if ui_state.edit_swatches_mode {
                        let new_len = library.active_palette().colors.len();
                        ui_state.selected_swatch = new_len.checked_sub(1);
                    }
                    ui_state.set_status(
                        format!("Added #{:02X}{:02X}{:02X} to palette.", fg_rgb[0], fg_rgb[1], fg_rgb[2]),
                        false,
                    );
                    outcome.palette_changed = true;
                }
            }
            SwatchMenuAction::Replace(idx) => {
                if library.set_color(&active_id_for_menu, idx, fg_rgb) {
                    ui_state.set_status(
                        format!("Replaced swatch #{} with #{:02X}{:02X}{:02X}.", idx + 1, fg_rgb[0], fg_rgb[1], fg_rgb[2]),
                        false,
                    );
                    outcome.palette_changed = true;
                }
            }
            SwatchMenuAction::Remove(idx) => {
                if library.remove_color(&active_id_for_menu, idx) {
                    let new_len = library.active_palette().colors.len();
                    ui_state.selected_swatch = if new_len == 0 {
                        None
                    } else if ui_state.selected_swatch.is_some() {
                        Some(idx.min(new_len - 1))
                    } else {
                        None
                    };
                    ui_state.set_status(format!("Removed swatch #{}.", idx + 1), false);
                    outcome.palette_changed = true;
                }
            }
            SwatchMenuAction::ResetActiveDefault => {
                if library.reset_palette_to_default(&active_id_for_menu) {
                    ui_state.selected_swatch = None;
                    ui_state.rename_active = false;
                    let pal_name = library.active_palette().name.clone();
                    ui_state.set_status(format!("Reset palette '{pal_name}' to default."), false);
                    outcome.palette_changed = true;
                }
            }
            SwatchMenuAction::ResetAllDefault => {
                library.reset_all_to_default();
                ui_state.selected_swatch = None;
                ui_state.rename_active = false;
                ui_state.set_status("Reset all palettes to default.", false);
                outcome.palette_changed = true;
            }
        }
    }

    ui.add_space(3.0);
    ui.horizontal_wrapped(|ui| {
        if vgui_button(ui, "+ Add FG", false, pal).clicked() {
            let active_id = library.active_palette().id.clone();
            if library.add_color(&active_id, [fg_color[0], fg_color[1], fg_color[2]]) {
                outcome.palette_changed = true;
            }
        }
        if vgui_button(ui, "Edit Swatches", ui_state.edit_swatches_mode, pal).clicked() {
            ui_state.edit_swatches_mode = !ui_state.edit_swatches_mode;
            if !ui_state.edit_swatches_mode {
                ui_state.selected_swatch = None;
            }
        }
        if ui_state.edit_swatches_mode {
            if let Some(sel) = ui_state.selected_swatch {
                if sel < library.active_palette().colors.len() {
                    if vgui_button(ui, "Set FG", false, pal).clicked() {
                        let active_id = library.active_palette().id.clone();
                        if library.set_color(&active_id, sel, [fg_color[0], fg_color[1], fg_color[2]])
                        {
                            outcome.palette_changed = true;
                        }
                    }
                    if vgui_button(ui, "Del Swatch", false, pal).clicked() {
                        let active_id = library.active_palette().id.clone();
                        if library.remove_color(&active_id, sel) {
                            let new_len = library.active_palette().colors.len();
                            ui_state.selected_swatch = if new_len == 0 {
                                None
                            } else {
                                Some(sel.min(new_len - 1))
                            };
                            outcome.palette_changed = true;
                        }
                    }
                }
            }
        }
    });

    if !matches!(ui_state.extract_color_count, 8 | 16 | 32 | 64) {
        ui_state.extract_color_count = 16;
    }
    ui.add_space(2.0);
    ui.horizontal_wrapped(|ui| {
        ui.label(
            egui::RichText::new("Extract from Texture:")
                .small()
                .color(pal.text_muted),
        );
        egui::ComboBox::from_id_salt("palette_extract_count_combo")
            .selected_text(format!("{} colors", ui_state.extract_color_count))
            .width(78.0)
            .show_ui(ui, |ui| {
                for count in [8usize, 16, 32, 64] {
                    ui.selectable_value(
                        &mut ui_state.extract_color_count,
                        count,
                        format!("{count} colors"),
                    );
                }
            });
        if vgui_button(ui, "Extract", false, pal).clicked() {
            outcome.extract_requested = Some(ui_state.extract_color_count);
        }
    });

    if !ui_state.expanded {
        return outcome;
    }

    ui.add_space(4.0);
    vgui_panel_frame(pal, true).show(ui, |ui| {
        ui.label(
            egui::RichText::new("PALETTE LIBRARY BROWSER")
                .strong()
                .color(pal.accent),
        );
        ui.separator();

        // Search input
        ui.horizontal(|ui| {
            ui.label("Search:");
            ui.add(
                egui::TextEdit::singleline(&mut ui_state.search_query)
                    .desired_width((ui.available_width() - 48.0).max(60.0))
                    .hint_text("name or tag..."),
            );
            if !ui_state.search_query.is_empty() && vgui_button(ui, "×", false, pal).clicked() {
                ui_state.search_query.clear();
            }
        });

        // Tag filter pills
        ui.add_space(2.0);
        let all_tags = library.all_tags();
        let mut ordered_tags = Vec::new();
        for ft in FEATURED_TAGS {
            if all_tags.iter().any(|t| t == ft) {
                ordered_tags.push(ft.to_string());
            }
        }
        for t in all_tags {
            if !ordered_tags.contains(&t) {
                ordered_tags.push(t);
            }
        }

        ui.horizontal_wrapped(|ui| {
            if vgui_button(ui, "All", ui_state.selected_tags.is_empty(), pal).clicked() {
                ui_state.clear_tag_filters();
            }
            for tag in &ordered_tags {
                let active = ui_state.selected_tags.contains(tag);
                if vgui_button(ui, tag, active, pal).clicked() {
                    ui_state.toggle_tag_filter(tag);
                }
            }
        });

        ui.add_space(3.0);

        // Filtered palette list
        let filtered_entries: Vec<(String, String, usize, Vec<[u8; 3]>)> = ui_state
            .filtered_palettes(library)
            .into_iter()
            .map(|p| {
                (
                    p.id.clone(),
                    p.name.clone(),
                    p.colors.len(),
                    sample_preview_colors(&p.colors, 8),
                )
            })
            .collect();

        let active_id = library.active_palette().id.clone();
        egui::ScrollArea::vertical()
            .id_salt("palette_browser_list")
            .max_height(132.0)
            .auto_shrink([false, false])
            .show(ui, |ui| {
                if filtered_entries.is_empty() {
                    ui.label(
                        egui::RichText::new("No palettes match the current filter.")
                            .small()
                            .color(pal.text_muted),
                    );
                }
                for (pid, pname, pcount, preview) in &filtered_entries {
                    let is_active = *pid == active_id;
                    ui.horizontal(|ui| {
                        if vgui_button(
                            ui,
                            &format!("{pname} ({pcount})"),
                            is_active,
                            pal,
                        )
                        .clicked()
                        {
                            if library.select_palette(pid) {
                                ui_state.selected_swatch = None;
                                ui_state.rename_active = false;
                                outcome.palette_changed = true;
                            }
                        }
                        for c in preview {
                            let (r, _) =
                                ui.allocate_exact_size(Vec2::splat(7.0), Sense::hover());
                            ui.painter().rect_filled(
                                r,
                                Rounding::ZERO,
                                Color32::from_rgb(c[0], c[1], c[2]),
                            );
                        }
                    });
                }
            });

        ui.separator();

        // CRUD buttons: [New] [Dup] [Rename] [Del]
        ui.horizontal_wrapped(|ui| {
            if vgui_button(ui, "New", false, pal).clicked() {
                let n = library.palettes.len() + 1;
                ui_state.create_and_select_palette(
                    library,
                    &format!("Custom {n}"),
                    vec!["custom".to_string()],
                    vec![
                        [fg_color[0], fg_color[1], fg_color[2]],
                        [bg_color[0], bg_color[1], bg_color[2]],
                    ],
                );
                outcome.palette_changed = true;
            }
            if vgui_button(ui, "Dup", false, pal).clicked()
                && ui_state.duplicate_and_select_active(library).is_some()
            {
                outcome.palette_changed = true;
            }
            if vgui_button(ui, "Rename", ui_state.rename_active, pal).clicked() {
                if ui_state.rename_active {
                    ui_state.rename_active = false;
                } else {
                    ui_state.start_rename(library);
                }
            }
            if library.palettes.len() > 1 && vgui_button(ui, "Del", false, pal).clicked() {
                if ui_state.delete_active(library) {
                    outcome.palette_changed = true;
                }
            }
        });

        if ui_state.rename_active {
            ui.horizontal(|ui| {
                let edit = ui.add(
                    egui::TextEdit::singleline(&mut ui_state.rename_buffer)
                        .desired_width((ui.available_width() - 88.0).max(60.0)),
                );
                let enter = edit.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                if (vgui_button(ui, "OK", false, pal).clicked() || enter)
                    && ui_state.commit_rename(library)
                {
                    outcome.palette_changed = true;
                }
                if vgui_button(ui, "Cancel", false, pal).clicked() {
                    ui_state.rename_active = false;
                }
            });
        }

        // Tag Editor Chips for Active Palette
        ui.add_space(3.0);
        ui.label(
            egui::RichText::new("ACTIVE PALETTE TAGS")
                .small()
                .strong()
                .color(pal.text_muted),
        );
        let active_tags = library.active_palette().tags.clone();
        let active_id_for_tags = library.active_palette().id.clone();
        ui.horizontal_wrapped(|ui| {
            for t in &active_tags {
                if vgui_button(ui, &format!("{t} ×"), false, pal).clicked()
                    && library.remove_tag(&active_id_for_tags, t)
                {
                    outcome.palette_changed = true;
                }
            }
        });
        ui.horizontal(|ui| {
            let edit = ui.add(
                egui::TextEdit::singleline(&mut ui_state.new_tag_input)
                    .desired_width((ui.available_width() - 56.0).max(60.0))
                    .hint_text("add tag..."),
            );
            let enter = edit.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
            if (vgui_button(ui, "+Tag", false, pal).clicked() || enter)
                && ui_state.commit_new_tag(library)
            {
                outcome.palette_changed = true;
            }
        });

        ui.separator();

        // Import / Export buttons
        ui.horizontal_wrapped(|ui| {
            if vgui_button(ui, "Import (.gpl/.hex/.pal/.png)", false, pal).clicked() {
                let req = PaletteUiState::build_import_dialog_request();
                if let Some(ref mut runner) = dialog_runner {
                    runner.spawn(req.clone(), ctx);
                }
                outcome.dialog_request = Some(req);
            }
            if vgui_button(ui, "Export (.gpl/.hex/.pal/.png)", false, pal).clicked() {
                let req = PaletteUiState::build_export_dialog_request(library.active_palette());
                if let Some(ref mut runner) = dialog_runner {
                    runner.spawn(req.clone(), ctx);
                }
                outcome.dialog_request = Some(req);
            }
        });

        if let Some(ref msg) = ui_state.status_message {
            ui.add_space(2.0);
            let col = if ui_state.status_is_error {
                pal.danger
            } else {
                pal.ok
            };
            ui.label(egui::RichText::new(msg).small().color(col));
        }
    });

    outcome
}
