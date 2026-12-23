use eframe::egui::{self, Color32, ColorImage, Pos2, Rect, Rounding, Stroke, TextureHandle, TextureOptions, Vec2};

use crate::brushes::BUNDLED_ALPHA_ATTRIBUTION;
use crate::docs::{
    find_doc_entry, parse_inline_links, search_docs, DocBlock, DocCategory, DocEntry, DocUiJump,
    InlineSpan, DOC_ENTRIES,
};
use crate::export_templates::{builtin_channel_pack_templates, pack_channels_with_template};
use crate::filters::apply_retro_filters;
use crate::mesh::create_primitive;
use crate::pbr::{derive_pbr_maps_with_rules, generate_sample_crate_texture, solo_channel_rgba};
use crate::renderer3d::render_scene_rgba_ex;
use crate::theme::{vgui_button, vgui_panel_frame, ThemePalette};
use crate::types::{
    BrushAlpha, ChannelId, ChannelMask, ChannelParams, ColorMaskRule, ColorMatchSpace,
    ControlBindings, DitherMode, EnvironmentPreset, MeshPrimitive, PalettePreset,
    PbrGeneratorOptions, RetroFilterSettings, Viewport3DState, ViewportOptions,
};
use crate::ui_preferences::format_binding;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum HelpTopic {
    #[default]
    QuickStart,
    PbrAndRules,
    PaintingAndSeamless,
    RetroAndPalettes,
    Viewport3D,
    Exporting,
    Shortcuts,
    About,
}

impl HelpTopic {
    pub const ALL: [HelpTopic; 8] = [
        HelpTopic::QuickStart,
        HelpTopic::PbrAndRules,
        HelpTopic::PaintingAndSeamless,
        HelpTopic::RetroAndPalettes,
        HelpTopic::Viewport3D,
        HelpTopic::Exporting,
        HelpTopic::Shortcuts,
        HelpTopic::About,
    ];

    pub fn label(self) -> &'static str {
        match self {
            HelpTopic::QuickStart => "Quick Start",
            HelpTopic::PbrAndRules => "PBR & Color Rules",
            HelpTopic::PaintingAndSeamless => "2D/3D Paint & Seamless",
            HelpTopic::RetroAndPalettes => "Retro & Palettes",
            HelpTopic::Viewport3D => "3D View, POM & Lights",
            HelpTopic::Exporting => "Exporting & Batch",
            HelpTopic::Shortcuts => "Shortcuts & Tablet",
            HelpTopic::About => "About & CC0 Alphas",
        }
    }

    pub fn title(self) -> &'static str {
        match self {
            HelpTopic::QuickStart => "Quick Start Workflow",
            HelpTopic::PbrAndRules => "PBR Channel Derivation & Color-Mask Rules",
            HelpTopic::PaintingAndSeamless => "2D/3D Painting, Selection & Seamless Toolkit",
            HelpTopic::RetroAndPalettes => "Retro Filters, Indexed Dithering & Palettes",
            HelpTopic::Viewport3D => "3D Viewport, POM Height & Environment Lighting",
            HelpTopic::Exporting => "Exporting (Godot 4, Blender, Templates & Batch)",
            HelpTopic::Shortcuts => "Keyboard Shortcuts & Stylus Controls",
            HelpTopic::About => "About PBRBuddy & Bundled CC0 Brush Alphas",
        }
    }

    fn screenshot_slot(self) -> Option<usize> {
        match self {
            HelpTopic::QuickStart => Some(0),
            HelpTopic::PbrAndRules => Some(1),
            HelpTopic::PaintingAndSeamless => Some(2),
            HelpTopic::RetroAndPalettes => Some(3),
            HelpTopic::Viewport3D => Some(4),
            HelpTopic::Exporting => Some(5),
            HelpTopic::Shortcuts | HelpTopic::About => None,
        }
    }

    fn search_corpus(self) -> &'static str {
        match self {
            HelpTopic::QuickStart => {
                "quick start workflow import texture model drag drop split screen 3d 2d base layer pbr export godot blender"
            }
            HelpTopic::PbrAndRules => {
                "pbr height normal roughness metallic ao emission solo reset blur sharpen color mask rule hsv rgb pick rivets rust led presets"
            }
            HelpTopic::PaintingAndSeamless => {
                "2d 3d paint brush clone stamp alt click marquee selection copy paste nudge flip rotate seamless offset w/2 3x3 tile tiling raycast uv"
            }
            HelpTopic::RetroAndPalettes => {
                "retro filter pixelizer dither bayer floyd steinberg atkinson ordered indexed palette 32 64 128 ms paint pico-8 extract median cut dilation"
            }
            HelpTopic::Viewport3D => {
                "3d viewport orbit fly wasd f recenter light rotation parallax occlusion pom godot sky dark dungeon warm sun studio neutral f12 screenshot uv tiling"
            }
            HelpTopic::Exporting => {
                "export png jpg bmp orm unity urp mask map unreal smoothness invert channel packing godot tres res blender python glb batch convert quick re-export ctrl+shift+e watch base image"
            }
            HelpTopic::Shortcuts => {
                "shortcuts hotkeys keys f1 f11 f12 ctrl+z ctrl+y ctrl+c ctrl+v ctrl+shift+e bracket size hardness opacity angle solo 1-8 tablet pen pressure stylus"
            }
            HelpTopic::About => {
                "about pbrbuddy version license mit cc0 brush alpha kenney attribution opengl vgui theme performance stats"
            }
        }
    }
}

pub struct HelpUiState {
    pub active_topic: HelpTopic,
    pub active_doc_id: &'static str,
    pub active_category: Option<DocCategory>,
    pub search_query: String,
    pub history_back: Vec<&'static str>,
    pub history_forward: Vec<&'static str>,
    pub hovered_doc_id_this_frame: Option<&'static str>,
    pub requested_open_doc: Option<&'static str>,
    screenshot_cache: [Option<TextureHandle>; 6],
}

impl Default for HelpUiState {
    fn default() -> Self {
        Self {
            active_topic: HelpTopic::default(),
            active_doc_id: "quick_start",
            active_category: None,
            search_query: String::new(),
            history_back: Vec::new(),
            history_forward: Vec::new(),
            hovered_doc_id_this_frame: None,
            requested_open_doc: None,
            screenshot_cache: Default::default(),
        }
    }
}

impl HelpUiState {
    /// Call once at the start of each frame before UI panels register hover targets.
    pub fn begin_frame(&mut self) {
        self.hovered_doc_id_this_frame = None;
    }

    /// Navigate to a specific documentation entry by id, pushing the current entry onto back history.
    pub fn open_doc(&mut self, doc_id: &'static str) {
        if find_doc_entry(doc_id).is_none() {
            return;
        }
        if self.active_doc_id != doc_id {
            self.history_back.push(self.active_doc_id);
            if self.history_back.len() > 32 {
                self.history_back.remove(0);
            }
            self.history_forward.clear();
            self.active_doc_id = doc_id;
        }
    }

    pub fn navigate_back(&mut self) {
        if let Some(prev) = self.history_back.pop() {
            self.history_forward.push(self.active_doc_id);
            self.active_doc_id = prev;
        }
    }

    pub fn navigate_forward(&mut self) {
        if let Some(next) = self.history_forward.pop() {
            self.history_back.push(self.active_doc_id);
            self.active_doc_id = next;
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HelpUiOutcome {
    pub open_controls_modal: bool,
    pub open_preferences_modal: bool,
    pub ui_jump: Option<DocUiJump>,
}

/// Attaches a Godot-style contextual documentation tooltip to `resp` and registers `doc_id`
/// for instant `F1` deep-linking while hovered.
pub fn with_doc_tooltip(
    resp: egui::Response,
    doc_id: &'static str,
    controls: &ControlBindings,
    help_state: &mut HelpUiState,
    pal: &ThemePalette,
) -> egui::Response {
    if resp.hovered() {
        help_state.hovered_doc_id_this_frame = Some(doc_id);
    }
    let Some(entry) = find_doc_entry(doc_id) else {
        return resp;
    };
    let shortcut = entry
        .shortcut_action
        .map(|a| format_binding(controls.binding_for(a)));
    resp.on_hover_ui(|ui| {
        ui.set_max_width(300.0);
        ui.horizontal_wrapped(|ui| {
            ui.label(
                egui::RichText::new(entry.title)
                    .strong()
                    .color(pal.accent_bright),
            );
            if let Some(ref sc) = shortcut {
                ui.label(
                    egui::RichText::new(format!("[{sc}]"))
                        .monospace()
                        .small()
                        .color(pal.text_main),
                );
            }
        });
        ui.label(egui::RichText::new(entry.summary).small().color(pal.text_main));
        ui.label(
            egui::RichText::new("Press F1 for full documentation")
                .small()
                .italics()
                .color(pal.text_muted),
        );
    })
}

/// Renders a compact `[?]` documentation button that opens the Doc Browser to `doc_id`.
pub fn doc_help_button(
    ui: &mut egui::Ui,
    doc_id: &'static str,
    help_state: &mut HelpUiState,
    pal: &ThemePalette,
) -> egui::Response {
    let resp = vgui_button(ui, "?", false, pal);
    if resp.hovered() {
        help_state.hovered_doc_id_this_frame = Some(doc_id);
    }
    if resp.clicked() {
        help_state.requested_open_doc = Some(doc_id);
    }
    if let Some(entry) = find_doc_entry(doc_id) {
        resp.on_hover_text(format!("Docs: {} (F1)", entry.title))
    } else {
        resp
    }
}

/// Returns true if `topic` matches `query` across its label, title, and indexed guide keywords.
pub fn topic_matches_search(topic: HelpTopic, query: &str) -> bool {
    let q = query.trim().to_ascii_lowercase();
    if q.is_empty() {
        return true;
    }
    let hay = format!(
        "{} {} {}",
        topic.label().to_ascii_lowercase(),
        topic.title().to_ascii_lowercase(),
        topic.search_corpus()
    );
    q.split_whitespace().all(|term| hay.contains(term))
}

fn fill_canvas(w: u32, h: u32, rgba: [u8; 4]) -> Vec<u8> {
    let mut out = Vec::with_capacity((w * h * 4) as usize);
    for _ in 0..(w * h) {
        out.extend_from_slice(&rgba);
    }
    out
}

fn blit_rgba(
    dst: &mut [u8],
    dst_w: u32,
    dst_h: u32,
    src: &[u8],
    src_w: u32,
    src_h: u32,
    dx: u32,
    dy: u32,
) {
    for sy in 0..src_h {
        let ty = dy + sy;
        if ty >= dst_h {
            break;
        }
        for sx in 0..src_w {
            let tx = dx + sx;
            if tx >= dst_w {
                break;
            }
            let si = ((sy * src_w + sx) * 4) as usize;
            let di = ((ty * dst_w + tx) * 4) as usize;
            if si + 3 < src.len() && di + 3 < dst.len() {
                dst[di..di + 4].copy_from_slice(&src[si..si + 4]);
            }
        }
    }
}

fn draw_rect_border(dst: &mut [u8], dst_w: u32, dst_h: u32, x: u32, y: u32, w: u32, h: u32, rgba: [u8; 4]) {
    if w == 0 || h == 0 {
        return;
    }
    let x1 = (x + w - 1).min(dst_w.saturating_sub(1));
    let y1 = (y + h - 1).min(dst_h.saturating_sub(1));
    for px in x..=x1 {
        for py in [y, y1] {
            if py < dst_h {
                let i = ((py * dst_w + px) * 4) as usize;
                dst[i..i + 4].copy_from_slice(&rgba);
            }
        }
    }
    for py in y..=y1 {
        for px in [x, x1] {
            if px < dst_w {
                let i = ((py * dst_w + px) * 4) as usize;
                dst[i..i + 4].copy_from_slice(&rgba);
            }
        }
    }
}

fn nn_scale_rgba(src: &[u8], sw: u32, sh: u32, dw: u32, dh: u32) -> Vec<u8> {
    let mut out = vec![0u8; (dw * dh * 4) as usize];
    for y in 0..dh {
        let sy = (y * sh / dh.max(1)).min(sh.saturating_sub(1));
        for x in 0..dw {
            let sx = (x * sw / dw.max(1)).min(sw.saturating_sub(1));
            let si = ((sy * sw + sx) * 4) as usize;
            let di = ((y * dw + x) * 4) as usize;
            out[di..di + 4].copy_from_slice(&src[si..si + 4]);
        }
    }
    out
}

fn grayscale_to_rgba(vals: &[f32], w: u32, h: u32) -> Vec<u8> {
    let count = (w * h) as usize;
    let mut out = vec![255u8; count * 4];
    for i in 0..count {
        let v = (vals.get(i).copied().unwrap_or(0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
        out[i * 4] = v;
        out[i * 4 + 1] = v;
        out[i * 4 + 2] = v;
    }
    out
}

/// Generates a deterministic, self-contained in-engine screenshot `(w, h, rgba)` for visual help topics.
pub fn generate_help_screenshot(topic: HelpTopic) -> Option<(u32, u32, Vec<u8>)> {
    if topic.screenshot_slot().is_none() {
        return None;
    }
    let w = 436u32;
    let h = 156u32;
    let bg = [26u8, 30, 26, 255];
    let border = [92u8, 108, 86, 255];
    let accent_border = [196u8, 181, 80, 255];
    let mut canvas = fill_canvas(w, h, bg);

    let crate_64 = generate_sample_crate_texture(64, 64);
    let crate_100 = nn_scale_rgba(&crate_64, 64, 64, 96, 96);
    let mut rules = Vec::new();
    let mut led_rule = ColorMaskRule::default();
    led_rule.name = "LED Glow".to_string();
    led_rule.match_space = ColorMatchSpace::HsvRange;
    led_rule.target_rgb = [90, 240, 130];
    led_rule.tolerance = 40.0;
    led_rule.emission_override = Some([0.35, 1.0, 0.55]);
    led_rule.roughness_override = Some(0.15);
    rules.push(led_rule);
    let maps = derive_pbr_maps_with_rules(
        &crate_64,
        64,
        64,
        &ChannelParams::default(),
        &PbrGeneratorOptions::default(),
        &ChannelMask::all(),
        &rules,
    );
    let cube = [create_primitive(MeshPrimitive::Cube)];
    let sphere = [create_primitive(MeshPrimitive::Sphere)];

    match topic {
        HelpTopic::QuickStart => {
            // Left: 3D Lit Crate render | Right: 2D Crate + pixel grid lines
            let vp = Viewport3DState::default();
            let vo = ViewportOptions::default();
            let render_3d = render_scene_rgba_ex(
                &cube,
                &maps,
                &vp,
                &vo,
                &ChannelMask::all(),
                200,
                136,
                vp.env_preset.spec().default_bg_rgb,
            );
            blit_rgba(&mut canvas, w, h, &render_3d, 200, 136, 8, 10);
            draw_rect_border(&mut canvas, w, h, 7, 9, 202, 138, accent_border);

            let tex_2d = nn_scale_rgba(&crate_64, 64, 64, 136, 136);
            blit_rgba(&mut canvas, w, h, &tex_2d, 136, 136, 250, 10);
            // Draw crisp UV/grid crosshairs over 2D pane preview
            draw_rect_border(&mut canvas, w, h, 249, 9, 138, 138, border);
            draw_rect_border(&mut canvas, w, h, 284, 44, 68, 68, [120, 210, 255, 255]);
        }
        HelpTopic::PbrAndRules => {
            let mut metal_rule = ColorMaskRule::default();
            metal_rule.name = "Steel Trim".to_string();
            metal_rule.match_space = ColorMatchSpace::RgbDistance;
            metal_rule.target_rgb = [132, 140, 148];
            metal_rule.tolerance = 0.25;
            metal_rule.metallic_override = Some(0.95);
            metal_rule.roughness_override = Some(0.24);
            let mut r_list = rules.clone();
            r_list.push(metal_rule);
            let ruled_maps = derive_pbr_maps_with_rules(
                &crate_64,
                64,
                64,
                &ChannelParams::default(),
                &PbrGeneratorOptions::default(),
                &ChannelMask::all(),
                &r_list,
            );

            let tiles = [
                solo_channel_rgba(&ruled_maps, ChannelId::Diffuse),
                solo_channel_rgba(&ruled_maps, ChannelId::Height),
                solo_channel_rgba(&ruled_maps, ChannelId::Normal),
                solo_channel_rgba(&ruled_maps, ChannelId::Metallic),
            ];
            for (i, tile) in tiles.iter().enumerate() {
                let scaled = nn_scale_rgba(tile, 64, 64, 96, 96);
                let x = 10 + i as u32 * 106;
                blit_rgba(&mut canvas, w, h, &scaled, 96, 96, x, 28);
                draw_rect_border(
                    &mut canvas,
                    w,
                    h,
                    x - 1,
                    27,
                    98,
                    98,
                    if i == 3 { accent_border } else { border },
                );
            }
        }
        HelpTopic::PaintingAndSeamless => {
            // Left: 3x3 Seamless tile preview (3x3 of 44px = 132x132)
            let tile_44 = nn_scale_rgba(&crate_64, 64, 64, 44, 44);
            for ty in 0..3u32 {
                for tx in 0..3u32 {
                    let dx = 12 + tx * 44;
                    let dy = 12 + ty * 44;
                    blit_rgba(&mut canvas, w, h, &tile_44, 44, 44, dx, dy);
                }
            }
            draw_rect_border(&mut canvas, w, h, 11, 11, 134, 134, border);
            draw_rect_border(&mut canvas, w, h, 56, 56, 44, 44, accent_border);

            // Right: 3D cube painted across faces (orange/cyan diagnostic stroke on diffuse)
            let mut painted = maps.clone();
            for y in 20..44u32 {
                for x in 0..64u32 {
                    let i = ((y * 64 + x) * 4) as usize;
                    if (x + y) % 16 < 3 {
                        painted.diffuse[i] = 240;
                        painted.diffuse[i + 1] = 155;
                        painted.diffuse[i + 2] = 50;
                    }
                }
            }
            let mut vp = Viewport3DState::default();
            vp.tiling = 2.0;
            let vo = ViewportOptions::default();
            let render_3d = render_scene_rgba_ex(
                &cube,
                &painted,
                &vp,
                &vo,
                &ChannelMask::all(),
                244,
                132,
                vp.env_preset.spec().default_bg_rgb,
            );
            blit_rgba(&mut canvas, w, h, &render_3d, 244, 132, 176, 12);
            draw_rect_border(&mut canvas, w, h, 175, 11, 246, 134, border);
        }
        HelpTopic::RetroAndPalettes => {
            let s_bayer = RetroFilterSettings {
                pixelizer_enabled: true,
                pixel_size: 16,
                dither_enabled: true,
                palette: PalettePreset::Pico8,
                dither_mode: DitherMode::Bayer4x4,
                dither_strength: 0.9,
                ..RetroFilterSettings::default()
            };
            let (bayer_rgba, _, _) = apply_retro_filters(&crate_64, 64, 64, &s_bayer);

            let s_fs = RetroFilterSettings {
                pixelizer_enabled: true,
                pixel_size: 32,
                dither_enabled: true,
                palette: PalettePreset::Hl1,
                dither_mode: DitherMode::FloydSteinberg,
                dither_strength: 0.85,
                ..RetroFilterSettings::default()
            };
            let (fs_rgba, _, _) = apply_retro_filters(&crate_64, 64, 64, &s_fs);

            let strips = [
                crate_100,
                nn_scale_rgba(&bayer_rgba, 64, 64, 96, 96),
                nn_scale_rgba(&fs_rgba, 64, 64, 96, 96),
            ];
            for (i, tile) in strips.iter().enumerate() {
                let x = 32 + i as u32 * 138;
                blit_rgba(&mut canvas, w, h, tile, 96, 96, x, 28);
                draw_rect_border(&mut canvas, w, h, x - 1, 27, 98, 98, border);
            }
        }
        HelpTopic::Viewport3D => {
            let presets = [
                EnvironmentPreset::GodotDefaultSky,
                EnvironmentPreset::WarmSun,
                EnvironmentPreset::DarkDungeon,
                EnvironmentPreset::StudioNeutral,
            ];
            for (i, preset) in presets.iter().enumerate() {
                let spec = preset.spec();
                let mut vp = Viewport3DState::default();
                vp.env_preset = *preset;
                vp.light_color = spec.default_light_color;
                vp.light_intensity = spec.default_light_intensity;
                let mut vo = ViewportOptions::default();
                vo.ambient_strength = spec.default_ambient_strength;
                let render = render_scene_rgba_ex(
                    &sphere,
                    &maps,
                    &vp,
                    &vo,
                    &ChannelMask::all(),
                    96,
                    96,
                    spec.default_bg_rgb,
                );
                let x = 10 + i as u32 * 106;
                blit_rgba(&mut canvas, w, h, &render, 96, 96, x, 28);
                draw_rect_border(&mut canvas, w, h, x - 1, 27, 98, 98, border);
            }
        }
        HelpTopic::Exporting => {
            let templates = builtin_channel_pack_templates();
            let orm_rgba = pack_channels_with_template(&maps, &ChannelMask::all(), &templates[0]);
            let maskmap_rgba = pack_channels_with_template(&maps, &ChannelMask::all(), &templates[1]);
            let nrm_rgba = solo_channel_rgba(&maps, ChannelId::Normal);
            let h_rgba = grayscale_to_rgba(&maps.height_map, 64, 64);

            let tiles = [nrm_rgba, h_rgba, orm_rgba, maskmap_rgba];
            for (i, tile) in tiles.iter().enumerate() {
                let scaled = nn_scale_rgba(tile, 64, 64, 96, 96);
                let x = 10 + i as u32 * 106;
                blit_rgba(&mut canvas, w, h, &scaled, 96, 96, x, 28);
                draw_rect_border(
                    &mut canvas,
                    w,
                    h,
                    x - 1,
                    27,
                    98,
                    98,
                    if i >= 2 { accent_border } else { border },
                );
            }
        }
        HelpTopic::Shortcuts | HelpTopic::About => return None,
    }

    Some((w, h, canvas))
}

fn ensure_topic_screenshot(
    ctx: &egui::Context,
    state: &mut HelpUiState,
    topic: HelpTopic,
) -> Option<(egui::TextureId, [u32; 2])> {
    let slot = topic.screenshot_slot()?;
    if state.screenshot_cache[slot].is_none() {
        let (w, h, rgba) = generate_help_screenshot(topic)?;
        let img = ColorImage::from_rgba_unmultiplied([w as usize, h as usize], &rgba);
        let tex = ctx.load_texture(
            format!("help_screenshot_{slot}"),
            img,
            TextureOptions::LINEAR,
        );
        state.screenshot_cache[slot] = Some(tex);
    }
    state.screenshot_cache[slot].as_ref().map(|t| {
        let sz = t.size();
        (t.id(), [sz[0] as u32, sz[1] as u32])
    })
}

fn screenshot_captions(topic: HelpTopic) -> &'static [&'static str] {
    match topic {
        HelpTopic::QuickStart => &[
            "1. 3D Lit Preview (Godot Sky)",
            "2. 2D Paint Canvas + UV Overlay",
        ],
        HelpTopic::PbrAndRules => &["Diffuse", "Height R16", "Normal", "Metallic + Rules"],
        HelpTopic::PaintingAndSeamless => &[
            "3x3 Seamless Tiling + Center",
            "3D Seam Paint + UV Tiling 2x",
        ],
        HelpTopic::RetroAndPalettes => &[
            "Original Base",
            "Pixelize + Bayer (PICO-8)",
            "Floyd-Steinberg (HL1)",
        ],
        HelpTopic::Viewport3D => &[
            "Godot Sky",
            "Warm Sun",
            "Dark Dungeon",
            "Studio Neutral",
        ],
        HelpTopic::Exporting => &[
            "Normal (GL/DX)",
            "Height R16",
            "Packed ORM",
            "Unity Mask Map",
        ],
        HelpTopic::Shortcuts | HelpTopic::About => &[],
    }
}

fn render_screenshot_card(
    ui: &mut egui::Ui,
    pal: &ThemePalette,
    ctx: &egui::Context,
    state: &mut HelpUiState,
    topic: HelpTopic,
) {
    let Some((tex_id, [tw, th])) = ensure_topic_screenshot(ctx, state, topic) else {
        return;
    };
    let captions = screenshot_captions(topic);
    vgui_panel_frame(pal, true).show(ui, |ui| {
        let avail_w = ui.available_width().clamp(180.0, 520.0);
        let disp_h = (avail_w * (th as f32 / tw.max(1) as f32)).round().max(72.0);
        let (img_rect, _) = ui.allocate_exact_size(Vec2::new(avail_w, disp_h), egui::Sense::hover());
        ui.painter().image(
            tex_id,
            img_rect,
            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
            Color32::WHITE,
        );
        ui.painter().rect_stroke(
            img_rect,
            Rounding::ZERO,
            Stroke::new(1.0_f32, pal.bevel_dark),
        );

        if !captions.is_empty() {
            ui.add_space(3.0);
            ui.horizontal_wrapped(|ui| {
                for (idx, cap) in captions.iter().enumerate() {
                    let prefix = if captions.len() > 2 {
                        format!("[{}] {}", idx + 1, cap)
                    } else {
                        (*cap).to_string()
                    };
                    ui.label(
                        egui::RichText::new(prefix)
                            .monospace()
                            .small()
                            .color(pal.accent_bright),
                    );
                    if idx + 1 < captions.len() {
                        ui.separator();
                    }
                }
            });
        }
    });
}

fn render_inline_text(
    ui: &mut egui::Ui,
    text: &str,
    pal: &ThemePalette,
    pending_nav: &mut Option<&'static str>,
) {
    let spans = parse_inline_links(text);
    if spans.iter().all(|s| matches!(s, InlineSpan::Text(_))) {
        ui.label(text);
        return;
    }
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 0.0;
        for span in spans {
            match span {
                InlineSpan::Text(t) => {
                    ui.label(t);
                }
                InlineSpan::Link { id, label } => {
                    if let Some(target) = find_doc_entry(id) {
                        let link = ui
                            .add(
                                egui::Label::new(
                                    egui::RichText::new(label)
                                        .underline()
                                        .strong()
                                        .color(pal.accent_bright),
                                )
                                .sense(egui::Sense::click()),
                            )
                            .on_hover_cursor(egui::CursorIcon::PointingHand)
                            .on_hover_text(format!("Open: {}", target.title));
                        if link.clicked() {
                            *pending_nav = Some(target.id);
                        }
                    } else {
                        ui.label(label);
                    }
                }
            }
        }
    });
}

fn render_doc_entry_body(
    ui: &mut egui::Ui,
    pal: &ThemePalette,
    ctx: &egui::Context,
    state: &mut HelpUiState,
    entry: &'static DocEntry,
    controls: &ControlBindings,
    alphas: &[BrushAlpha],
    outcome: &mut HelpUiOutcome,
    pending_nav: &mut Option<&'static str>,
) {
    // Breadcrumb + Jump to UI header
    ui.horizontal_wrapped(|ui| {
        ui.label(
            egui::RichText::new(format!("{}  ›  {}", entry.category.label(), entry.title))
                .small()
                .monospace()
                .color(pal.text_muted),
        );
        if let Some(act) = entry.shortcut_action {
            let sc = format_binding(controls.binding_for(act));
            ui.label(
                egui::RichText::new(format!(" {sc} "))
                    .monospace()
                    .small()
                    .strong()
                    .color(pal.accent_bright)
                    .background_color(pal.bg_deep),
            );
        }
        if let Some(jump) = entry.ui_jump {
            if vgui_button(ui, &format!("{} →", jump.label()), false, pal).clicked() {
                outcome.ui_jump = Some(jump);
                match jump {
                    DocUiJump::Controls => outcome.open_controls_modal = true,
                    DocUiJump::Preferences => outcome.open_preferences_modal = true,
                    _ => {}
                }
            }
        }
    });

    ui.add_space(2.0);
    ui.label(
        egui::RichText::new(entry.title)
            .size(16.0)
            .strong()
            .color(pal.accent_bright),
    );
    ui.label(egui::RichText::new(entry.summary).color(pal.text_muted));
    ui.add_space(6.0);

    if let Some(topic) = entry.screenshot_topic {
        render_screenshot_card(ui, pal, ctx, state, topic);
        ui.add_space(6.0);
    }

    for block in entry.body {
        match block {
            DocBlock::Paragraph(text) => {
                render_inline_text(ui, text, pal, pending_nav);
                ui.add_space(5.0);
            }
            DocBlock::Bullets(items) => {
                vgui_panel_frame(pal, true).show(ui, |ui| {
                    for item in *items {
                        ui.horizontal_top(|ui| {
                            ui.label(egui::RichText::new("•").strong().color(pal.accent));
                            ui.vertical(|ui| {
                                render_inline_text(ui, item, pal, pending_nav);
                            });
                        });
                    }
                });
                ui.add_space(5.0);
            }
            DocBlock::Code(code) => {
                vgui_panel_frame(pal, true).show(ui, |ui| {
                    ui.label(
                        egui::RichText::new(*code)
                            .monospace()
                            .color(pal.accent_bright),
                    );
                });
                ui.add_space(5.0);
            }
            DocBlock::Tip(tip) => {
                vgui_panel_frame(pal, false).show(ui, |ui| {
                    ui.label(egui::RichText::new("TIP").small().strong().color(pal.accent_bright));
                    render_inline_text(ui, tip, pal, pending_nav);
                });
                ui.add_space(5.0);
            }
            DocBlock::Note(note) => {
                vgui_panel_frame(pal, false).show(ui, |ui| {
                    ui.label(egui::RichText::new("NOTE").small().strong().color(pal.text_muted));
                    render_inline_text(ui, note, pal, pending_nav);
                });
                ui.add_space(5.0);
            }
        }
    }

    if entry.id == "tool_alpha_stamp" {
        vgui_panel_frame(pal, true).show(ui, |ui| {
            ui.label(
                egui::RichText::new(format!(
                    "Bundled Alphas Loaded: {} ({})",
                    alphas.len(),
                    BUNDLED_ALPHA_ATTRIBUTION
                ))
                .small()
                .color(pal.text_muted),
            );
        });
        ui.add_space(5.0);
    }

    if !entry.related.is_empty() {
        ui.separator();
        ui.horizontal_wrapped(|ui| {
            ui.label(
                egui::RichText::new("See Also:")
                    .small()
                    .strong()
                    .color(pal.text_muted),
            );
            for &rel_id in entry.related {
                if let Some(rel) = find_doc_entry(rel_id) {
                    if vgui_button(ui, rel.title, false, pal).clicked() {
                        *pending_nav = Some(rel.id);
                    }
                }
            }
        });
    }
}

/// Renders the searchable Godot-style Documentation Browser modal using default keybindings.
pub fn render_help_window(
    ctx: &egui::Context,
    open: &mut bool,
    state: &mut HelpUiState,
    pal: &ThemePalette,
    alphas: &[BrushAlpha],
) -> HelpUiOutcome {
    let default_controls = ControlBindings::default();
    render_help_window_with_controls(ctx, open, state, &default_controls, pal, alphas)
}

/// Renders the searchable Godot-style Documentation Browser modal with live shortcut display,
/// category tabs, clickable inline cross-references, history navigation, and Jump-to-UI actions.
pub fn render_help_window_with_controls(
    ctx: &egui::Context,
    open: &mut bool,
    state: &mut HelpUiState,
    controls: &ControlBindings,
    pal: &ThemePalette,
    alphas: &[BrushAlpha],
) -> HelpUiOutcome {
    let mut outcome = HelpUiOutcome::default();
    if !*open {
        return outcome;
    }
    let screen = ctx.screen_rect();
    let max_w = (screen.width() - 24.0).max(260.0);
    let max_h = (screen.height() - 24.0).max(220.0);
    let mut win_open = *open;
    let mut pending_nav: Option<&'static str> = None;

    egui::Window::new("PBRBuddy — Documentation & Visual Reference (F1)")
        .open(&mut win_open)
        .order(egui::Order::Foreground)
        .resizable(true)
        .default_width(820.0_f32.min(max_w))
        .default_height(560.0_f32.min(max_h))
        .max_width(max_w)
        .max_height(max_h)
        .show(ctx, |ui| {
            // Navigation & Search bar
            ui.horizontal(|ui| {
                let can_back = !state.history_back.is_empty();
                let can_fwd = !state.history_forward.is_empty();
                if ui
                    .add_enabled(can_back, egui::Button::new("◀"))
                    .on_hover_text("Back")
                    .clicked()
                {
                    state.navigate_back();
                }
                if ui
                    .add_enabled(can_fwd, egui::Button::new("▶"))
                    .on_hover_text("Forward")
                    .clicked()
                {
                    state.navigate_forward();
                }
                ui.label(egui::RichText::new("Search:").strong().color(pal.text_main));
                ui.add(
                    egui::TextEdit::singleline(&mut state.search_query)
                        .hint_text("Search tools, ONNX, POM, TGA, CLI, shortcuts, filters...")
                        .desired_width((ui.available_width() - 56.0).max(120.0)),
                );
                if !state.search_query.is_empty() && vgui_button(ui, "Clear", false, pal).clicked() {
                    state.search_query.clear();
                }
            });

            // Category filter tabs
            ui.add_space(2.0);
            ui.horizontal_wrapped(|ui| {
                if vgui_button(
                    ui,
                    &format!("All ({})", DOC_ENTRIES.len()),
                    state.active_category.is_none(),
                    pal,
                )
                .clicked()
                {
                    state.active_category = None;
                }
                for cat in DocCategory::ALL {
                    if vgui_button(ui, cat.label(), state.active_category == Some(cat), pal)
                        .clicked()
                    {
                        state.active_category = Some(cat);
                    }
                }
            });
            ui.separator();

            let matches = search_docs(&state.search_query, state.active_category);
            if !matches.is_empty()
                && !matches.iter().any(|(e, _)| e.id == state.active_doc_id)
                && (!state.search_query.trim().is_empty() || state.active_category.is_some())
            {
                state.active_doc_id = matches[0].0.id;
            }
            let active_entry = find_doc_entry(state.active_doc_id).unwrap_or(&DOC_ENTRIES[0]);

            let narrow = ui.available_width() < 560.0;
            if narrow {
                egui::ComboBox::from_id_salt("doc_narrow_entry_combo")
                    .selected_text(active_entry.title)
                    .width((ui.available_width() - 8.0).max(160.0))
                    .show_ui(ui, |ui| {
                        for (entry, _) in &matches {
                            if ui
                                .selectable_label(state.active_doc_id == entry.id, entry.title)
                                .clicked()
                            {
                                pending_nav = Some(entry.id);
                            }
                        }
                    });
                ui.separator();
                egui::ScrollArea::vertical()
                    .id_salt("doc_body_narrow")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        if matches.is_empty() {
                            ui.label(
                                egui::RichText::new("No documentation entries match your search.")
                                    .color(pal.text_muted),
                            );
                        } else {
                            render_doc_entry_body(
                                ui,
                                pal,
                                ctx,
                                state,
                                active_entry,
                                controls,
                                alphas,
                                &mut outcome,
                                &mut pending_nav,
                            );
                        }
                    });
            } else {
                let total_w = ui.available_width();
                let side_w = 210.0_f32.min((total_w * 0.30).max(155.0));
                let body_h = ui.available_height().max(220.0);
                ui.horizontal_top(|ui| {
                    ui.allocate_ui_with_layout(
                        Vec2::new(side_w, body_h),
                        egui::Layout::top_down_justified(egui::Align::LEFT),
                        |ui| {
                            vgui_panel_frame(pal, false).show(ui, |ui| {
                                ui.label(
                                    egui::RichText::new(format!("TOPICS ({})", matches.len()))
                                        .small()
                                        .strong()
                                        .color(pal.text_muted),
                                );
                                ui.add_space(3.0);
                                egui::ScrollArea::vertical()
                                    .id_salt("doc_topic_nav")
                                    .auto_shrink([false, false])
                                    .show(ui, |ui| {
                                        if matches.is_empty() {
                                            ui.label(
                                                egui::RichText::new("No matches")
                                                    .small()
                                                    .color(pal.text_muted),
                                            );
                                        }
                                        for (entry, _) in &matches {
                                            let active = state.active_doc_id == entry.id;
                                            if vgui_button(ui, entry.title, active, pal).clicked() {
                                                pending_nav = Some(entry.id);
                                            }
                                        }
                                    });
                            });
                        },
                    );
                    ui.add_space(4.0);
                    let right_w = ui.available_width().max(240.0);
                    ui.allocate_ui_with_layout(
                        Vec2::new(right_w, body_h),
                        egui::Layout::top_down(egui::Align::LEFT),
                        |ui| {
                            egui::ScrollArea::vertical()
                                .id_salt("doc_body_wide")
                                .auto_shrink([false, false])
                                .show(ui, |ui| {
                                    if matches.is_empty() {
                                        ui.label(
                                            egui::RichText::new(
                                                "No documentation entries match your search.",
                                            )
                                            .color(pal.text_muted),
                                        );
                                    } else {
                                        render_doc_entry_body(
                                            ui,
                                            pal,
                                            ctx,
                                            state,
                                            active_entry,
                                            controls,
                                            alphas,
                                            &mut outcome,
                                            &mut pending_nav,
                                        );
                                    }
                                });
                        },
                    );
                });
            }
        });
    if let Some(target_id) = pending_nav {
        state.open_doc(target_id);
    }
    *open = win_open;
    outcome
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brushes::bundled_alphas;
    use crate::types::ThemeId;
    use std::collections::HashSet;

    #[test]
    fn help_screenshots_generate_distinct_non_uniform_images() {
        for topic in HelpTopic::ALL {
            match topic {
                HelpTopic::Shortcuts | HelpTopic::About => {
                    assert!(generate_help_screenshot(topic).is_none());
                }
                _ => {
                    let (w, h, rgba) = generate_help_screenshot(topic)
                        .unwrap_or_else(|| panic!("expected screenshot for {topic:?}"));
                    assert!(w >= 300 && h >= 120);
                    assert_eq!(rgba.len(), (w * h * 4) as usize);
                    let uniq: HashSet<[u8; 3]> = rgba
                        .chunks_exact(4)
                        .map(|p| [p[0], p[1], p[2]])
                        .collect();
                    assert!(
                        uniq.len() >= 16,
                        "screenshot for {topic:?} looks flat ({} unique colors)",
                        uniq.len()
                    );
                }
            }
        }
    }

    #[test]
    fn help_search_and_headless_render_all_topics_cleanly() {
        assert!(topic_matches_search(HelpTopic::Exporting, "godot tres"));
        assert!(topic_matches_search(HelpTopic::Viewport3D, "pom"));
        assert!(topic_matches_search(HelpTopic::RetroAndPalettes, "dither 128"));
        assert!(topic_matches_search(HelpTopic::PaintingAndSeamless, "clone 3x3"));
        assert!(topic_matches_search(HelpTopic::Shortcuts, "f12"));
        assert!(topic_matches_search(HelpTopic::About, "cc0"));
        assert!(!topic_matches_search(HelpTopic::About, "zzznonexistent"));

        let ctx = egui::Context::default();
        let pal = ThemePalette::for_theme(ThemeId::VguiClassic);
        let alphas = bundled_alphas();
        let mut state = HelpUiState::default();

        for (w, h) in [(1280.0f32, 720.0), (520.0, 380.0)] {
            for topic in HelpTopic::ALL {
                state.active_topic = topic;
                let mut open = true;
                let mut raw = egui::RawInput::default();
                raw.screen_rect = Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(w, h)));
                ctx.begin_pass(raw);
                let _ = render_help_window(&ctx, &mut open, &mut state, &pal, &alphas);
                let out = ctx.end_pass();
                assert!(!out.shapes.is_empty(), "{topic:?} at {w}x{h} rendered empty");
            }
        }
    }
}
