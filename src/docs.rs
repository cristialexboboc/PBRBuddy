use crate::types::ControlAction;
use crate::ui_help::HelpTopic;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DocCategory {
    Workflow,
    Tool,
    Channel,
    Filter,
    Layer,
    Viewport,
    Export,
    Shortcut,
    ThemeAndPrefs,
}

impl DocCategory {
    pub const ALL: [Self; 9] = [
        Self::Workflow,
        Self::Tool,
        Self::Channel,
        Self::Filter,
        Self::Layer,
        Self::Viewport,
        Self::Export,
        Self::Shortcut,
        Self::ThemeAndPrefs,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Workflow => "Workflow",
            Self::Tool => "Tools",
            Self::Channel => "PBR Channels",
            Self::Filter => "Filters",
            Self::Layer => "Layers",
            Self::Viewport => "Viewports",
            Self::Export => "Export & CLI",
            Self::Shortcut => "Shortcuts",
            Self::ThemeAndPrefs => "Prefs & Themes",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DocUiJump {
    PbrGenTab,
    LayersTab,
    RetroFilterTab,
    ExportTab,
    Preferences,
    Controls,
    GeneratorModal,
    ProjectHub,
    GuidedTour,
}

impl DocUiJump {
    pub fn label(self) -> &'static str {
        match self {
            Self::PbrGenTab => "Open PBR Gen Tab",
            Self::LayersTab => "Open Layers Tab",
            Self::RetroFilterTab => "Open Retro Filter Tab",
            Self::ExportTab => "Open Export Tab",
            Self::Preferences => "Open Preferences",
            Self::Controls => "Open Controls",
            Self::GeneratorModal => "Open Procedural Generator",
            Self::ProjectHub => "Open Project Hub",
            Self::GuidedTour => "Start Guided Tour",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DocBlock {
    Paragraph(&'static str),
    Bullets(&'static [&'static str]),
    Code(&'static str),
    Tip(&'static str),
    Note(&'static str),
}

#[derive(Debug, Clone, Copy)]
pub struct DocEntry {
    pub id: &'static str,
    pub title: &'static str,
    pub category: DocCategory,
    pub summary: &'static str,
    pub keywords: &'static [&'static str],
    pub body: &'static [DocBlock],
    pub related: &'static [&'static str],
    pub shortcut_action: Option<ControlAction>,
    pub screenshot_topic: Option<HelpTopic>,
    pub ui_jump: Option<DocUiJump>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InlineSpan<'a> {
    Text(&'a str),
    Link { id: &'a str, label: &'a str },
}

/// Parses inline cross-reference markup of the form `[link:target_id|Display Text]`.
pub fn parse_inline_links(text: &str) -> Vec<InlineSpan<'_>> {
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find("[link:") {
        if start > 0 {
            out.push(InlineSpan::Text(&rest[..start]));
        }
        let after_prefix = &rest[start + 6..];
        if let Some(end) = after_prefix.find(']') {
            let inner = &after_prefix[..end];
            if let Some(sep) = inner.find('|') {
                let id = inner[..sep].trim();
                let label = inner[sep + 1..].trim();
                if !id.is_empty() && !label.is_empty() {
                    out.push(InlineSpan::Link { id, label });
                } else {
                    out.push(InlineSpan::Text(&rest[start..start + 6 + end + 1]));
                }
            } else if !inner.trim().is_empty() {
                let id = inner.trim();
                out.push(InlineSpan::Link { id, label: id });
            }
            rest = &after_prefix[end + 1..];
        } else {
            out.push(InlineSpan::Text(rest));
            rest = "";
            break;
        }
    }
    if !rest.is_empty() {
        out.push(InlineSpan::Text(rest));
    }
    out
}

pub static DOC_ENTRIES: &[DocEntry] = &[
    DocEntry {
        id: "quick_start",
        title: "Quick Start Workflow",
        category: DocCategory::Workflow,
        summary: "Load or generate a base texture, tune PBR channels, paint details in 2D/3D, and export to Godot or Blender.",
        keywords: &["start", "intro", "overview", "import", "base", "workflow", "drag", "drop"],
        body: &[
            DocBlock::Paragraph(
                "PBRBuddy turns any retro pixel texture, painted canvas, or procedural pattern into a full 7-channel PBR material (Diffuse, Height R16, Normal, Roughness, Metallic, AO, Emission) with real-time 3D preview.",
            ),
            DocBlock::Bullets(&[
                "Click Load Base on the top bar (or drag & drop a .png/.jpg/.bmp/.tga file) to import your albedo texture. Sibling maps (_normal, _height, _orm, _roughness) are auto-detected.",
                "Switch to [link:channel_height|Height] and [link:channel_normal|Normal] in the PBR Gen tab to pick Luminance, Multi-Scale Relief, Normal-to-Height, or [link:channel_neural_onnx|Neural ONNX] algorithms.",
                "Paint directly in the [link:viewport_2d_seamless|2D UV Canvas] or enable Paint 3D in the [link:viewport_3d_pom|3D Viewport].",
                "Export all maps, Godot 4 .tres, Blender 4 .py, or binary .glb from [link:export_godot_blender_glb|Exporting].",
            ]),
            DocBlock::Tip(
                "Hover over any major control and press F1 to jump straight to its documentation entry, or open [link:guided_tour|Guided Tour] from the Help menu.",
            ),
        ],
        related: &["project_hub", "guided_tour", "channel_height", "export_godot_blender_glb"],
        shortcut_action: None,
        screenshot_topic: Some(HelpTopic::QuickStart),
        ui_jump: Some(DocUiJump::PbrGenTab),
    },
    DocEntry {
        id: "project_hub",
        title: "Project Hub & Templates",
        category: DocCategory::Workflow,
        summary: "Launch splash hub with recent .pbrb thumbnails, modified dates, and starter project templates.",
        keywords: &["hub", "splash", "recent", "thumbnail", "new project", "template", "startup"],
        body: &[
            DocBlock::Paragraph(
                "The Project Hub opens on launch (once the first-run [link:guided_tour|Guided Tour] has been viewed) and can be reopened anytime via File > Project Hub.",
            ),
            DocBlock::Bullets(&[
                "Recent Projects: Displays saved .pbrb projects with a live downsampled texture thumbnail, resolution, and UTC modified timestamp.",
                "New Project: Pick a name, canvas resolution (64 to 2048), and starter template (Sample Crate, Blank Canvas, Dev Grid, Brick Tile, Voronoi Stone, or Brushed Metal).",
                "Quick Open: Open an existing .pbrb file, import a base image directly, or start the interactive tour.",
            ]),
        ],
        related: &["quick_start", "procedural_generators", "guided_tour"],
        shortcut_action: None,
        screenshot_topic: None,
        ui_jump: Some(DocUiJump::ProjectHub),
    },
    DocEntry {
        id: "guided_tour",
        title: "Interactive Guided Tour",
        category: DocCategory::Workflow,
        summary: "Step-by-step spotlight walkthrough highlighting every workspace panel with popups and screenshots.",
        keywords: &["tour", "walkthrough", "tutorial", "onboarding", "first launch", "spotlight"],
        body: &[
            DocBlock::Paragraph(
                "The Guided Tour walks through PBRBuddy's workspace step by step, dimming the rest of the interface and spotlighting each toolbar, viewport, and inspector panel.",
            ),
            DocBlock::Bullets(&[
                "Runs automatically on first launch and can be replayed anytime from Help > Take the Tour or the [link:project_hub|Project Hub].",
                "Use Next / Back buttons or Left / Right arrow keys to step through, and Esc to exit.",
            ]),
        ],
        related: &["quick_start", "project_hub", "shortcuts_reference"],
        shortcut_action: None,
        screenshot_topic: Some(HelpTopic::QuickStart),
        ui_jump: Some(DocUiJump::GuidedTour),
    },
    DocEntry {
        id: "procedural_generators",
        title: "Procedural Seamless Generators",
        category: DocCategory::Workflow,
        summary: "Generate tileable Diffuse + Height + Roughness PBR materials from built-in procedural patterns.",
        keywords: &["generator", "procedural", "dev grid", "brick", "voronoi", "fbm", "noise", "checker", "brushed metal", "tileable"],
        body: &[
            DocBlock::Paragraph(
                "Open File > Generate Procedural Texture or Layers > + Add > Procedural Layer to synthesize seamless textures with paired 16-bit Height and Roughness PBR overrides.",
            ),
            DocBlock::Bullets(&[
                "Dev Grid: Metric prototype grid with major/minor divisions for level greyboxing.",
                "Brick / Stone Tile: Staggered masonry courses with configurable mortar width and per-brick variation.",
                "FBM Noise: Multi-octave periodic value noise for terrain, plaster, and grime.",
                "Voronoi Stone: Cellular flagstones with beveled edges and recessed mortar cracks.",
                "Checker & Brushed Metal: Anisotropic streaked metal and crisp alternating tiles.",
            ]),
            DocBlock::Tip(
                "Enable 'Add as Base Layer' to attach the generated Height and Roughness directly as [link:layer_masks_overrides|Base Channel Overrides].",
            ),
        ],
        related: &["project_hub", "layer_masks_overrides", "channel_height"],
        shortcut_action: None,
        screenshot_topic: None,
        ui_jump: Some(DocUiJump::GeneratorModal),
    },
    DocEntry {
        id: "tool_brushes",
        title: "Paint Brushes (Pixel, Soft, Eraser)",
        category: DocCategory::Tool,
        summary: "Hard pixel-art brush, soft radial brush, and alpha-aware eraser with Substance-style shortcuts.",
        keywords: &["brush", "pixel", "soft", "eraser", "size", "hardness", "opacity", "stroke", "shift", "line"],
        body: &[
            DocBlock::Paragraph(
                "Use Pixel (B) for crisp nearest-neighbor retro pixel art, Soft (S) for feathered shading with configurable Hardness, and Eraser (E) to clear paint or mask opacity.",
            ),
            DocBlock::Bullets(&[
                "Hold Shift and click to draw a straight brush stroke connecting from the last stroke end.",
                "Use [ and ] to resize the brush, Shift+[ / ] for Hardness, and Alt+[ / ] for Opacity.",
                "Combine with [link:tool_symmetry_seamless|Seamless Paint & Symmetry] and [link:tool_tablet_pressure|Tablet Pressure].",
            ]),
        ],
        related: &["tool_alpha_stamp", "tool_smudge_clone", "tool_symmetry_seamless", "tool_tablet_pressure"],
        shortcut_action: Some(ControlAction::ToolPixel),
        screenshot_topic: Some(HelpTopic::PaintingAndSeamless),
        ui_jump: None,
    },
    DocEntry {
        id: "tool_alpha_stamp",
        title: "Alpha Stamp & CC0 Brush Alphas",
        category: DocCategory::Tool,
        summary: "Stamp custom PNG or bundled CC0 procedural brush alphas with rotation, jitter, and 3D parity.",
        keywords: &["alpha", "stamp", "grunge", "splatter", "scratches", "chisel", "png", "rotation", "jitter"],
        body: &[
            DocBlock::Paragraph(
                "Alpha Stamp (A) paints using grayscale alpha masks from the bundled CC0 procedural pack (Pixel Square, Soft Round, Grunge Speckle, Splatter, Scratch Lines, Chisel) or any imported PNG alpha.",
            ),
            DocBlock::Bullets(&[
                "Configure Spacing, Size Jitter, Rotation Jitter, and Follow Stroke Angle under Brush Dynamics.",
                "Works identically in the 2D UV Canvas and in 3D Paint mode.",
            ]),
        ],
        related: &["tool_brushes", "tool_symmetry_seamless", "viewport_3d_pom"],
        shortcut_action: Some(ControlAction::ToolAlpha),
        screenshot_topic: Some(HelpTopic::PaintingAndSeamless),
        ui_jump: None,
    },
    DocEntry {
        id: "tool_smudge_clone",
        title: "Smudge, Clone Stamp & Eyedropper",
        category: DocCategory::Tool,
        summary: "Blend texels with Smudge, repair seams with Clone Stamp, and sample colors with Eyedropper.",
        keywords: &["smudge", "clone", "stamp", "eyedropper", "picker", "alt", "seam", "repair"],
        body: &[
            DocBlock::Paragraph(
                "Smudge (J) smears existing paint along your stroke direction. Clone Stamp (C) copies texels from a sampled source point to hide tiling seams. Eyedropper (I or Alt+Click) picks the composited diffuse color.",
            ),
            DocBlock::Bullets(&[
                "Clone Stamp: Alt+Click to set the clone source point (or click Pick Source), then drag to paint cloned texels.",
                "In 3D Paint mode, Eyedropper, Smudge, and Clone Stamp project directly onto mesh UVs.",
            ]),
            DocBlock::Tip(
                "Use 2D Viewport > Transform > Offset W/2, H/2 together with Clone Stamp to seamlessly erase tiling edges.",
            ),
        ],
        related: &["tool_brushes", "viewport_2d_seamless", "viewport_3d_pom"],
        shortcut_action: Some(ControlAction::ToolCloneStamp),
        screenshot_topic: Some(HelpTopic::PaintingAndSeamless),
        ui_jump: None,
    },
    DocEntry {
        id: "tool_selection_fill",
        title: "Marquee Selection, Flood Fill & Shapes",
        category: DocCategory::Tool,
        summary: "Rectangular selection with copy/paste/nudge, tolerance flood fill, gradients, and shape primitives.",
        keywords: &["select", "marquee", "copy", "paste", "flood", "fill", "gradient", "line", "rect", "ellipse"],
        body: &[
            DocBlock::Paragraph(
                "Select Rect (M) restricts painting or copies/pastes rectangular regions (Ctrl+C / Ctrl+V). Flood Fill (G) fills contiguous pixels within tolerance, and Shapes (L/U/O) draw crisp lines, rectangles, and ellipses.",
            ),
            DocBlock::Bullets(&[
                "Adjust Flood Fill Tolerance in Preferences > Painting.",
                "Press Escape or click Clear Selection in the 2D toolbar to dismiss an active marquee.",
            ]),
        ],
        related: &["tool_brushes", "viewport_2d_seamless", "shortcuts_reference"],
        shortcut_action: Some(ControlAction::ToolSelectRect),
        screenshot_topic: Some(HelpTopic::PaintingAndSeamless),
        ui_jump: None,
    },
    DocEntry {
        id: "tool_symmetry_seamless",
        title: "Seamless Painting & Symmetry",
        category: DocCategory::Tool,
        summary: "Toroidal wrap-around painting plus horizontal, vertical, and radial symmetry axes.",
        keywords: &["seamless", "wrap", "tile", "symmetry", "mirror", "radial", "x", "y"],
        body: &[
            DocBlock::Paragraph(
                "When Seamless is enabled on the top bar, every brush stroke, flood fill, gradient, and filter wraps smoothly across texture borders.",
            ),
            DocBlock::Bullets(&[
                "Enable Sym X (X), Sym Y, or Radial Symmetry (2–16 folds) in Brush Dynamics to mirror strokes in both 2D and 3D paint.",
                "Toggle 2x2 or 3x3 tiling in the [link:viewport_2d_seamless|2D Viewport] to inspect repeats while painting.",
            ]),
        ],
        related: &["tool_brushes", "viewport_2d_seamless", "filter_extended_filters"],
        shortcut_action: Some(ControlAction::ToggleSymmetryX),
        screenshot_topic: Some(HelpTopic::PaintingAndSeamless),
        ui_jump: None,
    },
    DocEntry {
        id: "tool_tablet_pressure",
        title: "Tablet & Stylus Pressure",
        category: DocCategory::Tool,
        summary: "Map pen pressure to brush size and opacity with customizable gamma curve and stroke smoothing.",
        keywords: &["tablet", "stylus", "pen", "pressure", "gamma", "smoothing", "wacom"],
        body: &[
            DocBlock::Paragraph(
                "PBRBuddy reads native tablet pressure and lets you map it independently to brush Size and Opacity with minimum floor scales, stroke smoothing, and response curve gamma.",
            ),
            DocBlock::Note(
                "Default tablet settings can also be persisted in [link:themes_and_preferences|Preferences > Painting].",
            ),
        ],
        related: &["tool_brushes", "themes_and_preferences"],
        shortcut_action: None,
        screenshot_topic: None,
        ui_jump: Some(DocUiJump::Preferences),
    },
    DocEntry {
        id: "channel_diffuse",
        title: "Diffuse / Albedo Channel",
        category: DocCategory::Channel,
        summary: "De-shadow albedo normalization, AO baking, saturation, brightness, and post-filter blur/sharpen.",
        keywords: &["diffuse", "albedo", "deshadow", "ao bake", "saturation", "brightness", "solo"],
        body: &[
            DocBlock::Paragraph(
                "The Diffuse channel represents base surface color without baked directional shadows. Use De-Shadow to flatten harsh lighting from photo textures and AO Bake to subtly reinforce crevices for retro engines.",
            ),
            DocBlock::Bullets(&[
                "Press 2 (or click Solo) to inspect Diffuse unlit on both 3D and 2D viewports.",
                "Combine with [link:channel_ao_curvature_emission|Curvature Diffuse Influence] to highlight worn edges.",
            ]),
        ],
        related: &["channel_height", "channel_ao_curvature_emission", "color_mask_rules"],
        shortcut_action: Some(ControlAction::SoloDiffuse),
        screenshot_topic: Some(HelpTopic::PbrAndRules),
        ui_jump: Some(DocUiJump::PbrGenTab),
    },
    DocEntry {
        id: "channel_height",
        title: "Height Channel (R16) & Algorithms",
        category: DocCategory::Channel,
        summary: "16-bit height generation via Luminance, Multi-Scale Relief, Normal-to-Height (FFT), or Neural ONNX.",
        keywords: &["height", "r16", "displacement", "luminance", "multiscale", "relief", "normal to height", "fft", "frankot", "parallax"],
        body: &[
            DocBlock::Paragraph(
                "PBRBuddy maintains a full 16-bit precision Height map (exported as 16-bit PNG R16) that drives Normal derivation, AO, and [link:viewport_3d_pom|Godot-style Deep Parallax].",
            ),
            DocBlock::Bullets(&[
                "Luminance: Fast weighted luminance height with Contrast, Detail Mix, Black/White levels, and Highpass Mix.",
                "Multi-Scale Relief: Pure-Rust multi-band DoG + shadow-invariant relief estimator that avoids false dips from dark paint.",
                "Normal-to-Height: Frankot-Chellappa FFT integrator that reconstructs seamless height from a Base Normal override.",
                "[link:channel_neural_onnx|Neural (ONNX)]: Runs a local ONNX depth model (e.g. Depth Anything V2) with automatic fallback if weights are absent.",
            ]),
        ],
        related: &["channel_normal", "channel_neural_onnx", "viewport_3d_pom"],
        shortcut_action: Some(ControlAction::SoloHeight),
        screenshot_topic: Some(HelpTopic::PbrAndRules),
        ui_jump: Some(DocUiJump::PbrGenTab),
    },
    DocEntry {
        id: "channel_normal",
        title: "Normal Map Channel & Kernels",
        category: DocCategory::Channel,
        summary: "Derive tangent-space normals with Sobel, Scharr, Prewitt, Multi-Scale, or Neural ONNX.",
        keywords: &["normal", "sobel", "scharr", "prewitt", "multiscale", "flip y", "directx", "opengl", "tangent"],
        body: &[
            DocBlock::Paragraph(
                "Generates tangent-space normal maps from the Height map or directly from the albedo image.",
            ),
            DocBlock::Bullets(&[
                "From Height (Sobel / Scharr / Prewitt): Classic gradient kernels with adjustable Strength and micro Detail Strength.",
                "Multi-Scale: Blends fine, medium, and coarse height gradients for chunky macro bevels plus crisp micro grain.",
                "[link:channel_neural_onnx|Neural (ONNX)]: Loads an optional local ONNX normal estimator with automatic Scharr fallback.",
                "Flip Y (DX): Toggles OpenGL (+Y up, Godot/Blender) vs DirectX (-Y, Unreal) green channel convention.",
            ]),
        ],
        related: &["channel_height", "channel_neural_onnx", "channel_ao_curvature_emission"],
        shortcut_action: Some(ControlAction::SoloNormal),
        screenshot_topic: Some(HelpTopic::PbrAndRules),
        ui_jump: Some(DocUiJump::PbrGenTab),
    },
    DocEntry {
        id: "channel_neural_onnx",
        title: "Neural ONNX Depth & Normal Inference",
        category: DocCategory::Channel,
        summary: "Pure-Rust tract-onnx inference for Depth Anything / ONNX depth & normal models with seamless caching.",
        keywords: &["neural", "ml", "onnx", "tract", "depth anything", "ai", "model", "weights", "fallback"],
        body: &[
            DocBlock::Paragraph(
                "PBRBuddy embeds tract-onnx (pure Rust, MIT/Apache-2.0) to run compatible local .onnx depth/height and normal models without Python or cloud dependencies.",
            ),
            DocBlock::Bullets(&[
                "Select Algorithm > Neural (ONNX) in either the [link:channel_height|Height] or [link:channel_normal|Normal] channel.",
                "Place model files in the models/ directory beside the executable or config folder, or click 'Load ONNX Model...' to browse.",
                "Inference results are input-hashed and cached so slider tweaks stay instant. If weights are missing or fail to load, PBRBuddy gracefully falls back to Multi-Scale Relief / Scharr.",
            ]),
            DocBlock::Note(
                "Supported models include ONNX exports of Depth Anything V2 Small (NCHW RGB [1,3,H,W] -> depth). Only use models with compatible licenses.",
            ),
        ],
        related: &["channel_height", "channel_normal"],
        shortcut_action: None,
        screenshot_topic: Some(HelpTopic::PbrAndRules),
        ui_jump: Some(DocUiJump::PbrGenTab),
    },
    DocEntry {
        id: "channel_roughness_metallic",
        title: "Roughness & Metallic Channels",
        category: DocCategory::Channel,
        summary: "Control specular roughness, slope/cavity influence, metallic thresholds, and ORM channel packing.",
        keywords: &["roughness", "metallic", "metal", "specular", "smoothness", "slope", "cavity", "orm"],
        body: &[
            DocBlock::Paragraph(
                "Roughness (5) controls micro-surface scatter (0 = mirror, 1 = matte), while Metallic (6) distinguishes dielectric surfaces (0) from bare metals (1).",
            ),
            DocBlock::Bullets(&[
                "Roughness supports Base Level, Contrast, Invert (Dark = Rough), Min/Max clamp, plus Slope & Cavity influence.",
                "Metallic uses luminance Threshold, Fuzz, Saturation Weight, and Scale, or exact material targeting via [link:color_mask_rules|Color-Mask Rules].",
                "Both pack automatically into the ORM texture on [link:export_formats_packing|Export].",
            ]),
        ],
        related: &["color_mask_rules", "material_presets", "export_formats_packing"],
        shortcut_action: Some(ControlAction::SoloRoughness),
        screenshot_topic: Some(HelpTopic::PbrAndRules),
        ui_jump: Some(DocUiJump::PbrGenTab),
    },
    DocEntry {
        id: "channel_ao_curvature_emission",
        title: "AO, Curvature / Edge Wear & Emission",
        category: DocCategory::Channel,
        summary: "Ambient occlusion crevice darkening, normal-divergence curvature edge wear, and emissive masks.",
        keywords: &["ao", "ambient occlusion", "curvature", "edge wear", "emission", "emissive", "glow", "cavity"],
        body: &[
            DocBlock::Paragraph(
                "Ambient Occlusion (7) darkens recessed cavities from the Height map. Curvature computes normal divergence to automatically polish or brighten convex edges and darken crevices. Emission (8) isolates glowing pixels like LEDs or lava.",
            ),
            DocBlock::Bullets(&[
                "Curvature Strength + Roughness/Diffuse Influence: Negative roughness influence makes worn edges shinier; positive diffuse influence lightens worn ridges.",
                "Extract Curvature or AO directly into any layer mask via [link:layer_masks_overrides|Layers > Mask > Fill Mask from Curvature/AO].",
            ]),
        ],
        related: &["channel_diffuse", "channel_roughness_metallic", "layer_masks_overrides"],
        shortcut_action: Some(ControlAction::SoloAo),
        screenshot_topic: Some(HelpTopic::PbrAndRules),
        ui_jump: Some(DocUiJump::PbrGenTab),
    },
    DocEntry {
        id: "color_mask_rules",
        title: "Color-Mask PBR Rules",
        category: DocCategory::Channel,
        summary: "Target up to 4 RGB/HSV color ranges to override Metallic, Roughness, Height, or Emission.",
        keywords: &["color mask", "rule", "hsv", "rgb", "rust", "rivets", "led", "override", "pick"],
        body: &[
            DocBlock::Paragraph(
                "Color-Mask PBR Rules let you separate multi-material textures automatically—for example making orange rust rough & dielectric while keeping bare steel metallic, or making cyan pixels glow emissive.",
            ),
            DocBlock::Bullets(&[
                "Click + Add Rule in the PBR Gen tab and use Pick to sample a target color directly from the 2D canvas.",
                "Tune Tolerance, Feather, and HSV Min Saturation / Value for clean transitions.",
            ]),
        ],
        related: &["material_presets", "channel_roughness_metallic"],
        shortcut_action: None,
        screenshot_topic: Some(HelpTopic::PbrAndRules),
        ui_jump: Some(DocUiJump::PbrGenTab),
    },
    DocEntry {
        id: "material_presets",
        title: "Built-In & Custom Material Presets",
        category: DocCategory::Channel,
        summary: "12 built-in retro & PBR material presets plus JSON save/load and batch conversion support.",
        keywords: &["preset", "rusted metal", "wood", "brick", "concrete", "ps1", "scifi", "steel", "stone", "ceramic", "leather", "copper", "asphalt"],
        body: &[
            DocBlock::Paragraph(
                "PBRBuddy ships with 12 built-in material presets: Rusted Metal, Wood Planks, Brick, Concrete, PS1 Matte, Sci-Fi Emissive, Brushed Steel, Mossy Stone, Polished Ceramic, Worn Leather, Copper Patina, and Asphalt Road.",
            ),
            DocBlock::Bullets(&[
                "Apply any preset from the PBR Gen tab, or save your own preset JSON via Save Preset.",
                "Presets also power [link:export_batch_cli|Batch Folder Convert] in both the GUI and headless CLI.",
            ]),
        ],
        related: &["color_mask_rules", "export_batch_cli"],
        shortcut_action: None,
        screenshot_topic: Some(HelpTopic::PbrAndRules),
        ui_jump: Some(DocUiJump::PbrGenTab),
    },
    DocEntry {
        id: "filter_pixelizer_posterize",
        title: "Pixelizer & Bit-Depth Posterize",
        category: DocCategory::Filter,
        summary: "Downsample grid pixelization (Top-Left or Block Average) and RGB444 / RGB555 / N-level posterization.",
        keywords: &["pixelizer", "pixel", "posterize", "rgb555", "rgb444", "bit depth", "block average", "top left", "ps1"],
        body: &[
            DocBlock::Paragraph(
                "Use the Retro Filter tab (or a non-destructive [link:layer_stack|Filter Layer]) to crunch high-res assets into crisp retro resolutions and console color depths.",
            ),
            DocBlock::Bullets(&[
                "Pixelizer Mode: Top-Left preserves hard sprite edges; Block Average blends texels cleanly for photographic sources.",
                "Posterize: Quickly snap to RGB444 (16 levels/channel), RGB555 (32 levels/channel, PS1/16-bit style), or any custom level count.",
            ]),
        ],
        related: &["filter_dither_palettes", "filter_extended_filters", "layer_stack"],
        shortcut_action: None,
        screenshot_topic: Some(HelpTopic::RetroAndPalettes),
        ui_jump: Some(DocUiJump::RetroFilterTab),
    },
    DocEntry {
        id: "filter_dither_palettes",
        title: "Indexed Palette Dithering",
        category: DocCategory::Filter,
        summary: "Bayer ordered, Blue Noise, Floyd-Steinberg, and Atkinson dithering with seamless wrap & channel masks.",
        keywords: &["dither", "palette", "bayer", "floyd", "steinberg", "atkinson", "blue noise", "indexed", "seamless", "extract"],
        body: &[
            DocBlock::Paragraph(
                "Quantize textures to retro palettes (HL1, PS1, PICO-8, GameBoy, or any Palette Library entry) with ordered or error-diffusion dithering.",
            ),
            DocBlock::Bullets(&[
                "Dither Channels Mask: Restrict dithering to Diffuse only or include Roughness/Height/Metallic.",
                "Seamless Horizontal Wrap: Wraps Floyd-Steinberg and Atkinson error diffusion across left/right edges so tiled textures stay seam-free.",
                "Extract custom palettes directly from your texture using the Color & Palette panel.",
            ]),
        ],
        related: &["filter_pixelizer_posterize", "filter_extended_filters"],
        shortcut_action: None,
        screenshot_topic: Some(HelpTopic::RetroAndPalettes),
        ui_jump: Some(DocUiJump::RetroFilterTab),
    },
    DocEntry {
        id: "filter_extended_filters",
        title: "Extended Filters & Seamless Tileable Blend",
        category: DocCategory::Filter,
        summary: "Make Tileable, HSL, Levels, Gaussian Blur, Sharpen, directional Emboss, and seeded Grain/Noise.",
        keywords: &["extended", "tileable", "hsl", "hue", "levels", "gamma", "blur", "sharpen", "emboss", "angle", "noise", "grain", "seed", "bake"],
        body: &[
            DocBlock::Paragraph(
                "Extended Filters provide non-destructive global adjustments or per-layer Filter passes, plus one-click baking onto Base/Paint layers.",
            ),
            DocBlock::Bullets(&[
                "Make Tileable: Cross-fades opposite texture borders smoothly by the configured Blend Width.",
                "Emboss: Directional relief embossing with configurable Strength and Angle (0–360°).",
                "Grain / Noise: Deterministic seeded monochrome or RGB film grain.",
                "Per-Layer Extended Filters: Select any Filter layer in the [link:layer_stack|Layers tab] to enable independent HSL, Blur, Sharpen, Emboss, or Noise passes.",
            ]),
        ],
        related: &["filter_pixelizer_posterize", "layer_stack"],
        shortcut_action: None,
        screenshot_topic: Some(HelpTopic::RetroAndPalettes),
        ui_jump: Some(DocUiJump::RetroFilterTab),
    },
    DocEntry {
        id: "layer_stack",
        title: "Layer Stack (Base, Paint, Fill, Filter)",
        category: DocCategory::Layer,
        summary: "Non-destructive PBR layer stack with blend modes, channel masks, layer locking, merge down, and flatten.",
        keywords: &["layer", "base", "paint", "fill", "filter", "lock", "merge", "flatten", "blend", "opacity", "solo"],
        body: &[
            DocBlock::Paragraph(
                "PBRBuddy composites layers bottom-to-top, letting each layer target any combination of D/H/N/R/M/A/E channels.",
            ),
            DocBlock::Bullets(&[
                "Layer Lock (L): Locks a layer against accidental painting, clearing, moving, or deletion.",
                "Alpha Lock: Restricts painting on a layer to existing opaque pixels.",
                "Merge Down & Flatten Visible: Preserve full PBR material channels, base overrides, Color-Mask Rules, and R16 height precision.",
                "+ Add > Procedural Layer opens the [link:procedural_generators|Procedural Seamless Generator].",
            ]),
        ],
        related: &["layer_masks_overrides", "procedural_generators", "filter_extended_filters"],
        shortcut_action: None,
        screenshot_topic: None,
        ui_jump: Some(DocUiJump::LayersTab),
    },
    DocEntry {
        id: "layer_masks_overrides",
        title: "Layer Masks & Base Channel Overrides",
        category: DocCategory::Layer,
        summary: "Generate masks from Luma/Height/AO/Curvature and manage per-channel Base overrides.",
        keywords: &["mask", "override", "companion", "base", "height", "ao", "curvature", "auto detect"],
        body: &[
            DocBlock::Paragraph(
                "Any layer can hold a grayscale mask painted directly or generated procedurally, and Base layers can store explicit PBR channel overrides.",
            ),
            DocBlock::Bullets(&[
                "Mask > Fill Mask from Luma / Height / AO / Curvature automatically populates the layer mask from derived PBR maps.",
                "Base Overrides: Importing a base texture auto-detects sibling _normal, _height, _orm, _roughness, _metallic, _ao, and _emission maps.",
                "Select a Base layer in the Layers tab to inspect active overrides, re-run Auto-Detect, or clear individual channels.",
            ]),
        ],
        related: &["layer_stack", "channel_ao_curvature_emission", "procedural_generators"],
        shortcut_action: None,
        screenshot_topic: Some(HelpTopic::PbrAndRules),
        ui_jump: Some(DocUiJump::LayersTab),
    },
    DocEntry {
        id: "viewport_3d_pom",
        title: "3D Viewport, Deep Parallax (POM) & 3D Paint",
        category: DocCategory::Viewport,
        summary: "Hardware OpenGL PBR viewport with Godot-style deep parallax occlusion, camera orbit/fly, and 3D painting.",
        keywords: &["3d", "viewport", "pom", "parallax", "godot", "orbit", "fly", "wasd", "lighting", "mesh", "obj", "glb", "paint 3d"],
        body: &[
            DocBlock::Paragraph(
                "Inspect your material live on Cube, Sphere, Cylinder, Plane, Torus, or custom imported .obj/.glb meshes with full GGX PBR lighting and Godot-style deep parallax occlusion mapping.",
            ),
            DocBlock::Bullets(&[
                "Orbit: Left-drag orbits with cursor lock (Middle-drag pans, Wheel zooms, F recenters).",
                "Fly: Hold RMB + WASD/QE to fly around large meshes.",
                "Lighting: Shift+RMB drags light azimuth/elevation; pick presets (Studio Neutral, Godot Sky, Warm Sun, Dark Dungeon) in Lighting.",
                "Display > POM: Enables Godot StandardMaterial3D-style deep parallax with Depth Scale, Min/Max Layers, and Height Flip.",
                "Paint 3D: Paint directly onto 3D surfaces with Pixel, Soft, Alpha Stamp, Eraser, Smudge, Clone Stamp, Eyedropper, and Symmetry.",
            ]),
        ],
        related: &["channel_height", "tool_alpha_stamp", "viewport_2d_seamless"],
        shortcut_action: Some(ControlAction::FocusViewport),
        screenshot_topic: Some(HelpTopic::Viewport3D),
        ui_jump: None,
    },
    DocEntry {
        id: "viewport_2d_seamless",
        title: "2D UV Canvas & Seamless Toolkit",
        category: DocCategory::Viewport,
        summary: "Pixel-snapped 2D editor with UV wireframe overlay, 2x2/3x3 tiling, W/2 seam offset, and split compare.",
        keywords: &["2d", "canvas", "uv", "grid", "tile", "offset", "compare", "split", "zoom", "pan"],
        body: &[
            DocBlock::Paragraph(
                "The 2D UV Canvas shows your active texture or solo channel with crisp nearest-neighbor zoom, optional pixel grid, and mesh UV wireframe overlay.",
            ),
            DocBlock::Bullets(&[
                "View menu: Toggle Pixel Grid, UV Overlay, and 1x1 / 2x2 / 3x3 live tiling.",
                "Transform menu: Offset W/2, H/2 shifts the seam into the center of the canvas for easy painting, and Un-Offset shifts it back.",
                "Compare Split (Cmp): Drag the vertical divider to compare before/after retro filters or channels side by side.",
            ]),
        ],
        related: &["tool_symmetry_seamless", "tool_smudge_clone", "viewport_3d_pom"],
        shortcut_action: None,
        screenshot_topic: Some(HelpTopic::PaintingAndSeamless),
        ui_jump: None,
    },
    DocEntry {
        id: "export_formats_packing",
        title: "Export Formats (PNG/JPG/BMP/TGA) & Channel Packing",
        category: DocCategory::Export,
        summary: "Export individual maps, 16-bit R16 Height PNG, TGA, and packed ORM / Unity URP / Unreal textures.",
        keywords: &["export", "png", "jpg", "bmp", "tga", "r16", "orm", "packing", "unity", "urp", "unreal", "smoothness"],
        body: &[
            DocBlock::Paragraph(
                "Export your PBR texture set in PNG (with 16-bit R16 height), JPG, BMP, or TGA at source resolution or scaled targets (128–4096).",
            ),
            DocBlock::Bullets(&[
                "Channel Packing Templates: Default ORM (R=AO, G=Rough, B=Metal), Unity URP MaskMap (R=Metal, G=AO, A=Smoothness), or custom templates.",
                "Quick Re-Export (Ctrl+Shift+E) repeats your last export immediately.",
            ]),
        ],
        related: &["export_godot_blender_glb", "export_batch_cli"],
        shortcut_action: Some(ControlAction::QuickReExport),
        screenshot_topic: Some(HelpTopic::Exporting),
        ui_jump: Some(DocUiJump::ExportTab),
    },
    DocEntry {
        id: "export_godot_blender_glb",
        title: "Godot 4 (.tres), Blender 4 (.py) & glTF (.glb)",
        category: DocCategory::Export,
        summary: "One-click engine material generation for Godot 4 StandardMaterial3D, Blender 4 Principled BSDF, and GLB.",
        keywords: &["godot", "tres", "blender", "python", "py", "glb", "gltf", "res://", "material"],
        body: &[
            DocBlock::Paragraph(
                "Generate ready-to-import engine materials alongside your textures, with live output preview in the Export tab.",
            ),
            DocBlock::Bullets(&[
                "Godot 4 .tres: Auto-detects project.godot for exact res:// paths (or clean relative sibling paths) and writes shading, filter, POM, normal, and ORM settings.",
                "Blender 4 .py: Creates a full Principled BSDF node tree with proper Non-Color data space on Normal/ORM/Height.",
                "Binary .glb: Embeds the active 3D mesh and PBR textures into a single portable glTF 2.0 file.",
            ]),
        ],
        related: &["export_formats_packing", "export_batch_cli"],
        shortcut_action: None,
        screenshot_topic: Some(HelpTopic::Exporting),
        ui_jump: Some(DocUiJump::ExportTab),
    },
    DocEntry {
        id: "export_batch_cli",
        title: "Batch Folder Convert & Headless CLI",
        category: DocCategory::Export,
        summary: "Convert entire texture folders via GUI Batch Convert or automate exports with headless CLI flags.",
        keywords: &["batch", "cli", "headless", "command line", "--export", "--batch-convert", "automation"],
        body: &[
            DocBlock::Paragraph(
                "Use Batch Folder Convert in the Export tab—or invoke pbrbuddy from the terminal without opening a window—to automate texture pipelines.",
            ),
            DocBlock::Code(
                "pbrbuddy --export crate.pbrb --out ./export --format tga --godot --glb\npbrbuddy --batch-convert ./raw_tex --out ./pbr_out --preset \"Mossy Stone\" --godot",
            ),
            DocBlock::Bullets(&[
                "--export <project.pbrb> --out <dir>: Exports maps plus optional --format png|jpg|bmp|tga, --godot, --blender, --glb.",
                "--batch-convert <in_dir> --out <out_dir>: Processes every image in <in_dir> using --preset <name>, optional --retro and --godot.",
            ]),
        ],
        related: &["export_formats_packing", "export_godot_blender_glb", "material_presets"],
        shortcut_action: None,
        screenshot_topic: Some(HelpTopic::Exporting),
        ui_jump: Some(DocUiJump::ExportTab),
    },
    DocEntry {
        id: "shortcuts_reference",
        title: "Keyboard Shortcuts & Rebinding",
        category: DocCategory::Shortcut,
        summary: "Searchable keybinding reference for tools, solo channels, camera navigation, and file operations.",
        keywords: &["shortcut", "hotkey", "key", "rebind", "f1", "f11", "f12", "ctrl+s", "ctrl+z", "solo"],
        body: &[
            DocBlock::Paragraph(
                "Almost every action in PBRBuddy can be rebound (and searched) in Preferences > Controls.",
            ),
            DocBlock::Bullets(&[
                "File: Ctrl+S (Save), Ctrl+Shift+S (Save As), Ctrl+Shift+E (Quick Re-Export).",
                "Solo Channels: 1=Final Lit, 2=Diffuse, 3=Height, 4=Normal, 5=Roughness, 6=Metallic, 7=AO, 8=Emission.",
                "Brush: B=Pixel, S=Soft, A=Alpha, E=Eraser, G=Fill, I=Eyedropper, J=Smudge, C=Clone, X=Sym X, [/]=Size.",
                "View: F=Recenter, F1=Contextual Docs, F11=Fullscreen, F12=3D Screenshot.",
            ]),
        ],
        related: &["themes_and_preferences", "tool_brushes", "viewport_3d_pom"],
        shortcut_action: None,
        screenshot_topic: None,
        ui_jump: Some(DocUiJump::Controls),
    },
    DocEntry {
        id: "themes_and_preferences",
        title: "Themes, Text Size & Preferences",
        category: DocCategory::ThemeAndPrefs,
        summary: "Customize retro VGUI themes, default UI text size, DPI scaling, autosave, and OpenGL acceleration.",
        keywords: &["theme", "vgui", "half-life", "amber", "cobalt", "text size", "font", "scale", "dpi", "preferences", "autosave"],
        body: &[
            DocBlock::Paragraph(
                "Configure PBRBuddy's look and defaults in Edit > Preferences (or the top-bar Prefs button).",
            ),
            DocBlock::Bullets(&[
                "5 Built-In Themes: VGUI Classic (2003 Steam), Half-Life Amber, Cobalt Slate, High Contrast, and Neutral Studio.",
                "Text Size & Scaling: Adjust Text Size (85%–160%, default 115%) independently of OS DPI Auto/Manual scaling.",
                "Controls Search: Filter keybindings by action name or key combo in Preferences > Controls.",
            ]),
        ],
        related: &["shortcuts_reference", "project_hub", "tool_tablet_pressure"],
        shortcut_action: None,
        screenshot_topic: None,
        ui_jump: Some(DocUiJump::Preferences),
    },
];

pub fn find_doc_entry(id: &str) -> Option<&'static DocEntry> {
    DOC_ENTRIES.iter().find(|e| e.id == id)
}

/// Ranked keyword search across all documentation entries.
/// Multi-word queries require every term to match at least one field of the entry.
pub fn search_docs(query: &str, category: Option<DocCategory>) -> Vec<(&'static DocEntry, i32)> {
    let trimmed = query.trim().to_ascii_lowercase();
    let terms: Vec<&str> = trimmed.split_whitespace().collect();

    let mut scored: Vec<(&'static DocEntry, i32)> = Vec::new();
    for entry in DOC_ENTRIES {
        if let Some(cat) = category {
            if entry.category != cat {
                continue;
            }
        }
        if terms.is_empty() {
            scored.push((entry, 0));
            continue;
        }

        let id_l = entry.id.to_ascii_lowercase();
        let title_l = entry.title.to_ascii_lowercase();
        let summary_l = entry.summary.to_ascii_lowercase();

        let mut total_score = 0i32;
        let mut all_match = true;
        for term in &terms {
            let mut term_score = 0i32;
            if id_l == *term || title_l == *term {
                term_score += 120;
            } else if title_l.starts_with(term) {
                term_score += 80;
            } else if title_l.contains(term) {
                term_score += 55;
            }
            if id_l.contains(term) {
                term_score += 35;
            }
            for kw in entry.keywords {
                let kw_l = kw.to_ascii_lowercase();
                if kw_l == *term {
                    term_score += 60;
                } else if kw_l.contains(term) {
                    term_score += 30;
                }
            }
            if summary_l.contains(term) {
                term_score += 20;
            }
            for block in entry.body {
                let matched_body = match block {
                    DocBlock::Paragraph(t)
                    | DocBlock::Code(t)
                    | DocBlock::Tip(t)
                    | DocBlock::Note(t) => t.to_ascii_lowercase().contains(term),
                    DocBlock::Bullets(items) => items
                        .iter()
                        .any(|it| it.to_ascii_lowercase().contains(term)),
                };
                if matched_body {
                    term_score += 10;
                    break;
                }
            }
            if term_score == 0 {
                all_match = false;
                break;
            }
            total_score += term_score;
        }
        if all_match {
            scored.push((entry, total_score));
        }
    }

    if !terms.is_empty() {
        scored.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.title.cmp(b.0.title)));
    }
    scored
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn doc_ids_are_unique_and_all_links_resolve() {
        let mut seen = HashSet::new();
        for entry in DOC_ENTRIES {
            assert!(
                seen.insert(entry.id),
                "Duplicate doc entry id '{}'",
                entry.id
            );
        }
        for entry in DOC_ENTRIES {
            for &rel in entry.related {
                assert!(
                    find_doc_entry(rel).is_some(),
                    "Broken related link '{}' in doc entry '{}'",
                    rel,
                    entry.id
                );
            }
            for block in entry.body {
                let check_text = |text: &str| {
                    for span in parse_inline_links(text) {
                        if let InlineSpan::Link { id, .. } = span {
                            assert!(
                                find_doc_entry(id).is_some(),
                                "Broken inline link '[link:{id}|...]' in doc entry '{}'",
                                entry.id
                            );
                        }
                    }
                };
                match block {
                    DocBlock::Paragraph(t)
                    | DocBlock::Code(t)
                    | DocBlock::Tip(t)
                    | DocBlock::Note(t) => check_text(t),
                    DocBlock::Bullets(items) => {
                        for item in *items {
                            check_text(item);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn search_docs_finds_expected_entries_across_categories() {
        let neural = search_docs("onnx depth anything", None);
        assert_eq!(neural.first().map(|(e, _)| e.id), Some("channel_neural_onnx"));

        let tga = search_docs("tga orm", Some(DocCategory::Export));
        assert_eq!(tga.first().map(|(e, _)| e.id), Some("export_formats_packing"));

        let cli = search_docs("--batch-convert", None);
        assert_eq!(cli.first().map(|(e, _)| e.id), Some("export_batch_cli"));

        let pom = search_docs("parallax pom", None);
        assert_eq!(pom.first().map(|(e, _)| e.id), Some("viewport_3d_pom"));

        let posterize = search_docs("rgb555 posterize", None);
        assert_eq!(
            posterize.first().map(|(e, _)| e.id),
            Some("filter_pixelizer_posterize")
        );

        let all = search_docs("", None);
        assert_eq!(all.len(), DOC_ENTRIES.len());
    }
}
