# Project: PBRBuddy Iteration (R1 Capabilities & ML, R2 Godot-Style Docs, R3 UI Decluttering)

## Architecture
PBRBuddy (`pbrbuddy` v0.1.0, MIT) is a single-crate Rust desktop application (`eframe 0.29` / `egui 0.29` + `glow` OpenGL) cleanly split between:
1. **Pure-Rust Headless Engine Modules**: `types`, `math`, `pbr`, `neural` (new), `filters`, `generators` (new), `layers`, `brushes`, `selection`, `history`, `palette`, `mesh`, `raycast3d`, `camera`, `renderer3d`, `export`, `export_templates`, `presets`, `project`, `controls`, `preferences`, `layout`, `theme`, `docs` (new).
2. **UI & Viewport Shell Modules**: `app` (root chrome, top bar, left dock, 2D/3D viewports, Layers/Retro tabs, status bar), `ui_pbr`, `ui_export`, `ui_palette`, `ui_preferences`, `ui_help`, `gl_viewport`.
3. **Headless Test & Benchmark Infrastructure**: `PbrBuddyApp::render_frame_for_test` / `render_frame_with_input_for_test` + `ViewportLayoutReport` + `tests/perf_4k.rs` (`< 25 ms` 4K dab, `< 60 ms` 1K proxy PBR).

Data flows from `LayerStack` (`Base` + `BaseChannelOverrides`, `Fill`, `Paint`, `Filter`) -> `CompositeCache` / `derive_pbr_maps_with_rules_into` (+ cached `NeuralMapCache` when `NeuralOnnx` selected) -> `PbrMaps` (Diffuse, Height R16, Normal, Roughness, Metallic, AO, Emission) -> 2D/3D OpenGL/CPU Viewports & Multi-target Export (`PNG/JPG/BMP/TGA`, `R16`, packed `ORM/AORM/RMA/URP`, `.tres`, `.py`, `.glb`, headless CLI).

## Code Layout
- Engine & CLI: `Cargo.toml`, `THIRD_PARTY_LICENSES.md`, `src/lib.rs`, `src/main.rs`, `src/types.rs`, `src/pbr.rs`, `src/neural.rs`, `src/layers.rs`, `src/filters.rs`, `src/generators.rs`, `src/presets.rs`, `src/export.rs`
- Documentation: `src/docs.rs`, `src/ui_help.rs`
- Inspector & Preferences UI: `src/ui_pbr.rs`, `src/ui_export.rs`, `src/ui_palette.rs`, `src/ui_preferences.rs`
- App Shell & Theme/Layout: `src/theme.rs`, `src/layout.rs`, `src/app.rs`
- Tests: `tests/` (existing 24 suites + new engine, doc, UI clutter/audit, and E2E Tiers 1–5 suites)

## Feature Inventory
Every feature from `ORIGINAL_REQUEST.md` and the 3-Explorer Survey is assigned below:

| # | Feature | Description | Milestone | Source |
|---|---------|-------------|-----------|--------|
| F1 | 4K Proxy PBR Performance Fix | Optimize `derive_pbr_maps_with_rules_into` (fast-paths + `std::thread::scope` row-strip parallelism) so `perf_4k_uv_dilation_dither_and_proxy_pbr` passes `< 60 ms` release budget with zero regression on `< 25 ms` 4K dab | M1 | survey_1, ORIGINAL_REQUEST |
| F2 | Layer `merge_down` & `flatten_visible` Fidelity | Preserve non-diffuse PBR material channels & `base_overrides` in `merge_down`; honor `PbrGeneratorOptions`, `ChannelMask`, `ColorMaskRule`s, and R16/f32 height precision in `flatten_visible` | M1 | survey_1 |
| F3 | Paint/Fill Height-Delta Normal & Cavity AO Parity | Support `Prewitt` kernel override, `normal_detail_strength`, and cavity AO perturbation from Paint/Fill height deltas in `LayerStack` | M1 | survey_1 |
| F4 | Per-Layer `ExtendedFilterOptions` & Missing Params | Support `ExtendedFilterOptions` inside `LayerKind::Filter`, expose `emboss_angle_deg` & `noise_seed`, and refine `preserve_non_diffuse_under_global_filters` | M1 | survey_1 |
| F5 | Layer Lock & Base Channel Override Management | Full layer edit lock (`Layer::locked`), `Mask = Height / AO / Curvature` generation, and `BaseChannelOverrides` import/clear helpers | M1 | survey_1, survey_3 |
| F6 | Pure-Rust Height & Normal Algorithms | `HeightAlgorithm::{Luminance, MultiScaleRelief, NormalToHeight}` (multi-band DoG/deshadow + Frankot-Chellappa FFT normal-to-height, also auto-filling missing `ov.height` from `ov.normal`) and `NormalAlgorithm::{Sobel, Scharr, Prewitt, MultiScale}` | M1 | survey_3, R1 |
| F7 | Curvature / Edge-Wear Map & Modulation | Derive normal-divergence curvature map to optionally modulate Roughness edge wear & Diffuse cavity/edge tint + Curvature mask extraction | M1 | survey_1, survey_3 |
| F8 | FOSS Neural/ML Height & Normal (`tract-onnx`) | `src/neural.rs` pure-Rust `tract-onnx` (`MIT OR Apache-2.0`) runtime `.onnx` loader & tiled/proxy cached inference (`HeightAlgorithm::NeuralOnnx`, `NormalAlgorithm::NeuralOnnx`) with graceful `MissingWeights`/`LoadError` fallback to `MultiScaleRelief`/`Scharr` + `THIRD_PARTY_LICENSES.md` attribution | M1 | survey_3, R1 |
| F9 | Procedural Seamless Texture Generators | `src/generators.rs`: tileable Dev Grid (metric prototype grid), Brick/Stone Tile, FBM/Perlin/Voronoi Noise, Checker/Brushed generators producing Diffuse + Height + Roughness | M1 | survey_1, survey_3 |
| F10 | Retro Filter Refinements | Bit-Depth Posterize (N-levels / RGB555 / RGB444), Pixelizer `TopLeft` vs `BlockAverage` mode, and Seamless horizontal-wrap Error-Diffusion dithering | M1 | survey_3 |
| F11 | Export TGA, Multi-Map Auto-Import, CLI & Presets | Add `.tga` export (`image` `tga` feature), multi-map filename suffix auto-detection, headless CLI `--export` / `--batch-convert` flags, and expand built-in `MaterialPreset`s from 6 to 12 | M1 | survey_1, survey_3 |
| F12 | Godot-Style In-App Doc Registry (`src/docs.rs`) | Structured `DOC_ENTRIES` database covering every tool, PBR channel/algorithm, filter, generator, layer feature, export/CLI, shortcut (`ControlAction`), and theme/prefs, with ranked keyword search & validated `[link:id|text]` cross-references | M2 | survey_2, R2 |
| F13 | Godot-Style Doc Browser & Contextual F1 Hook (`src/ui_help.rs`) | Upgrade `HelpUiState` with category tabs, clickable inline cross-reference links, Back/Forward history, breadcrumbs, `"Jump to UI"` actions, and `with_doc_tooltip` / `hovered_doc_id` F1 deep-linking helper | M2 | survey_2, R2 |
| F14 | Inspector & Preferences Decluttering (`ui_pbr`, `ui_export`, `ui_palette`, `ui_preferences`) | Collapse secondary PBR channels & per-channel Post-Filter, `ComboBox` for Height/Normal algos/kernels/ColorMaskRule space, collapsible rule cards, Preset I/O menu, Neural status/model loader UI, Base Override UI, Export Format/Res/Target consolidation + collapsed Batch/Preview, Palette `Extract` count combo, and Search bar in Preferences -> Controls | M3 | survey_2, R3 |
| F15 | Top Bar & Left Panel Decluttering (`src/app.rs`) | Top Bar: `Solo` `ComboBox`, `Layout` `ComboBox`, remove duplicate `Prefs`/Overview, compact Title display controls, contextual brush toolbar. Left Panel: compact Dock header, `Shapes ▾` / compact tools, collapsible `TABLET PRESSURE` with summary, compact palette swatch ops | M4 | survey_2, R3 |
| F16 | 3D & 2D Viewport Header Decluttering (`src/app.rs`) | 3D Viewport: collapse 3 rows (26+ controls) into 1 non-clipping row (`Mesh`, `Camera ▾`, `Lighting ▾`, `Display ▾`, `Paint 3D`, `Screenshot`). 2D Viewport: collapse 17+ controls into 1 row (`Overlays ▾`, `Tile` combo, `Transform ▾`, `Cmp`, `Zoom ▾`, contextual `Clear Sel`/`Pick Source`) | M4 | survey_2, R3 |
| F17 | Layers, Retro, 3D Paint Parity & R1/R2 App Wiring (`src/app.rs`, `src/theme.rs`, `src/layout.rs`) | Layers: 12 top buttons -> `[+ Add ▾]`, `[Layer Ops ▾]`, `[Del]`, move `D H N R M A E` out of inactive rows, `[Mask ▾]`, live Fill sliders + Layer Lock + Mask=Height/AO/Curvature. Retro: Grid/Size combos, `Channels ▾` popover, collapsible Extended Filters + `emboss_angle_deg`/`noise_seed` + per-layer Extended Filters + Generator dialog. 3D paint parity (`AlphaStamp`, `Symmetry`, `Smudge`, `CloneStamp`, `Eyedropper`). Merge `render_controls_modal` into Preferences. Wire `with_doc_tooltip`, `hovered_doc_id` F1, and `[?]` triggers across all 5 UI categories | M4 | survey_1, survey_2, R1, R2, R3 |
| F18 | UI Clutter Rubric & Theme/Doc Audit Tests | Automated headless UI tests verifying reduced exposed button counts across all 5 categories, zero horizontal clipping/overlap in `ViewportLayoutReport` across all 5 themes, tooltip/F1 wiring with zero dead links, and screenshot/layout inspection | M4 | survey_2, Acceptance Criteria |
| F19 | E2E Opaque-Box Test Suite (Tiers 1–4) | Requirement-driven E2E suite covering all user-facing features (`F1–F18`) across Tier 1 (>=5/feature), Tier 2 (>=5/feature), Tier 3 (pairwise), Tier 4 (real-world scenarios), publishing `TEST_READY.md` | E2E | Project Pattern, Acceptance Criteria |
| F20 | Final E2E Verification & Tier 5 Hardening | Phase 1: pass 100% of E2E Tiers 1–4 + `cargo test` + `cargo test --release --test perf_4k`; Phase 2: white-box adversarial coverage hardening (Tier 5) | M5 | Project Pattern, Acceptance Criteria |

## Milestones

| # | Name | Scope | Dependencies | Status |
|---|------|-------|-------------|--------|
| M1 | Core Engine, Perf & R1 Upgrades | F1–F11 (`Cargo.toml`, `THIRD_PARTY_LICENSES.md`, `src/lib.rs`, `src/main.rs`, `src/types.rs`, `src/pbr.rs`, `src/neural.rs`, `src/layers.rs`, `src/filters.rs`, `src/generators.rs`, `src/presets.rs`, `src/export.rs`, engine/perf tests) | none | PARTIAL (M1a DONE; M1b–M1c deferred per wrap-up) |
| M2 | Godot-Style In-App Docs | F12–F13 (`src/docs.rs`, `src/ui_help.rs`, doc unit/headless tests) | M1 | DEFERRED (per wrap-up) |
| M3 | Inspector & Prefs Decluttering | F14 (`src/ui_pbr.rs`, `src/ui_export.rs`, `src/ui_palette.rs`, `src/ui_preferences.rs`, inspector UI tests) | M1, M2 | DEFERRED (per wrap-up) |
| M4 | App Shell Decluttering & Wiring | F15–F18 (`src/app.rs`, `src/theme.rs`, `src/layout.rs`, shell/layout/clutter/doc audit tests) | M1, M2, M3 | DEFERRED (per wrap-up) |
| E2E | E2E Testing Track (Tiers 1–4) | F19 (`tests/e2e_*.rs`, `TEST_INFRA.md`, `TEST_READY.md`) — independent opaque-box test suite | none (parallel with M1–M4) | PARTIAL (E2E-M1 DONE; E2E-M2..M5 deferred per wrap-up) |
| M5 | Final E2E Pass & Tier 5 Hardening | F20 (Phase 1: Tiers 1–4 E2E pass + `perf_4k`; Phase 2: Tier 5 adversarial coverage hardening) | M4, E2E | DEFERRED (per wrap-up) |

## Interface Contracts

### Engine <-> UI Contracts (M1 -> M2/M3/M4)
- `src/types.rs`:
  - `pub enum HeightAlgorithm { #[default] Luminance, MultiScaleRelief, NormalToHeight, NeuralOnnx }` (`#[serde(default)]`)
  - `pub enum NormalAlgorithm { FromHeight(NormalFilterKernel), MultiScale, NeuralOnnx }` (or `NormalFilterKernel` + `NormalSourceMode` with `#[serde(default)]` preserving existing JSON deserialization!)
  - `ChannelParams` / `PbrGeneratorOptions`: `height_algorithm`, `normal_algorithm`, `curvature_strength`, `curvature_roughness_influence`, `curvature_diffuse_influence`, `#[serde(default)]` on all new fields.
  - `Layer`: `pub locked: bool` (`#[serde(default)]`), `LayerKind::Filter` / `RetroFilterSettings` / `ExtendedFilterOptions` extended with `posterize_levels: u8`, `pixelizer_mode: PixelizerMode`, `dither_seamless_wrap: bool`, `extended_filters: Option<ExtendedFilterOptions>` on `Filter` layer.
  - `ExportFormat`: add `Tga` variant (`#[serde(default)]`).
- `src/neural.rs`:
  - `pub enum NeuralModelKind { Height, Normal }`
  - `pub enum NeuralModelStatus { Ready(PathBuf), MissingWeights(Vec<PathBuf>), LoadError(String) }`
  - `pub struct NeuralRuntime` (manages `tract-onnx` sessions, model discovery in `<exe_dir>/models/` & `<config_dir>/pbrbuddy/models/` & custom path, input-hashed `NeuralMapCache`, capped/tiled seamless inference, deterministic `None`/fallback when absent).
  - `pub fn infer_or_cached_height_normal(...) -> (Option<Vec<f32>>, Option<Vec<[f32; 3]>>, NeuralModelStatus)`
- `src/pbr.rs`:
  - Keep existing `derive_pbr_maps*` signatures 100% backward compatible, plus `derive_pbr_maps_with_context_into(..., neural: Option<&mut NeuralRuntime>)` and `compute_curvature_map(...)`.
  - Optimize `derive_pbr_maps_with_rules_into` so 1024x1024 proxy PBR passes `< 60 ms` release (`tests/perf_4k.rs`).
- `src/generators.rs`:
  - `pub enum ProceduralPattern { DevGrid, BrickTile, FbmNoise, VoronoiStone, Checker, BrushedMetal }`
  - `pub struct ProceduralGenOptions { ... }`
  - `pub fn generate_procedural_pbr(width: u32, height: u32, opts: &ProceduralGenOptions) -> GeneratedPattern { diffuse: Vec<u8>, height: Vec<f32>, roughness: Vec<f32> }`
- `src/layers.rs`:
  - `LayerStack::fill_mask_from_channel(&mut self, layer_idx: usize, source: MaskSourceChannel, maps: &PbrMaps)` (`Luma`, `Height`, `Ao`, `Curvature`).
  - `LayerStack::merge_down` composites `material` + `base_overrides`; `flatten_visible` preserves `PbrGeneratorOptions`, `ChannelMask`, `ColorMaskRule`, and full height precision.
- `src/export.rs` & `src/main.rs`:
  - Multi-map auto-import helper `detect_companion_maps(base_path: &Path) -> DetectedMapSet`.
  - Headless CLI parser `try_run_cli_from_args(args) -> Option<Result<(), String>>` supporting `--export <project.pbrb> --out <dir>` and `--batch-convert <in_dir> --out <out_dir>`.

### Docs <-> UI Contracts (M2 -> M3/M4)
- `src/docs.rs`:
  - `pub enum DocCategory { Workflow, Tool, Channel, Filter, Layer, Viewport, Export, Shortcut, ThemeAndPrefs }`
  - `pub struct DocEntry { pub id: &'static str, pub title: &'static str, pub category: DocCategory, pub summary: &'static str, pub keywords: &'static [&'static str], pub body: &'static [DocBlock], pub related: &'static [&'static str], pub shortcut_action: Option<ControlAction>, pub screenshot_topic: Option<HelpTopic> }`
  - `pub static DOC_ENTRIES: &[DocEntry]`
  - `pub fn find_doc_entry(id: &str) -> Option<&'static DocEntry>`
  - `pub fn search_docs(query: &str, category: Option<DocCategory>) -> Vec<(&'static DocEntry, i32)>`
- `src/ui_help.rs`:
  - `HelpUiState` tracks `active_doc_id`, `history_back`, `history_forward`, `hovered_doc_id_this_frame`, `pending_ui_jump: Option<DocUiJump>`, and exposes:
    - `pub fn open_doc(&mut self, doc_id: &'static str)`
    - `pub fn with_doc_tooltip(resp: egui::Response, doc_id: &'static str, controls: &ControlBindings, help_state: &mut HelpUiState, pal: &ThemePalette) -> egui::Response`
    - `pub fn doc_help_button(ui: &mut egui::Ui, doc_id: &'static str, help_state: &mut HelpUiState, pal: &ThemePalette) -> egui::Response`

### Inspector <-> App Shell Contracts (M3 -> M4)
- `src/ui_pbr.rs`, `src/ui_export.rs`, `src/ui_palette.rs`, `src/ui_preferences.rs` accept `&mut HelpUiState` (or context struct containing `&ControlBindings` + `&mut HelpUiState` + `&mut NeuralRuntime` status) and return clean action structs consumed by `src/app.rs` without touching `src/app.rs` until M4.
