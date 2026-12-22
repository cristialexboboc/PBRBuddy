# PBRBuddy E2E Opaque-Box Test Infrastructure (`TEST_INFRA.md`)

## Test Philosophy

PBRBuddy's E2E test suite (`tests/e2e_*.rs`, Feature `F19`) is an **independent, requirement-driven, opaque-box** integration test suite designed to verify user-visible workflows, engine invariants, file contracts, CLI commands, documentation coverage, and UI layout integrity without coupling to unimplemented internal Rust modules.

1. **Opaque-Box & Parallel-Safety Principle**:
   - The implementation track (`M1–M4`) modifies `src/` and `Cargo.toml` in parallel with the E2E track (`E2E-M1..E2E-M5`).
   - E2E tests MUST ONLY write to `TEST_INFRA.md`, `TEST_READY.md`, `tests/e2e_common/`, and `tests/e2e_*.rs`.
   - E2E tests MUST NEVER reference unimplemented internal `M1–M4` Rust symbols (e.g., `pbrbuddy::neural`, `pbrbuddy::generators`, `pbrbuddy::docs`, `HeightAlgorithm`, `NormalAlgorithm`, `ExportFormat::Tga`, `ImageExportFormat::Tga`, `MaskSourceChannel`, `ProceduralPattern`, `PixelizerMode`, `Layer::locked`, `derive_pbr_maps_with_context_into`, `compute_curvature_map`, `detect_companion_maps`, `try_run_cli_from_args`) in shared harness code or prior to the milestone where those public symbols exist.
   - Instead, E2E tests drive PBRBuddy through stable opaque-box entry points:
     - **Headless UI**: `HeadlessAppDriver` wrapping `PbrBuddyApp::new_for_test()`, `render_frame_with_input_for_test()`, and `last_layout_report()` (`ViewportLayoutReport`).
     - **Headless CLI**: `CliDriver` spawning `CARGO_BIN_EXE_pbrbuddy` with stripped display env vars (`DISPLAY`, `WAYLAND_DISPLAY`, `WAYLAND_SOCKET`) and an isolated config dir (`XDG_CONFIG_HOME` / `APPDATA`).
     - **File & Engine Contracts**: `.pbrb` zlib-JSON archives (`PBRB0001`), exported `PNG`/`JPG`/`BMP`/`TGA`/`R16`/`.tres`/`.py`/`.glb` files, companion texture sets, and stable existing public engine APIs (`LayerStack`, `derive_pbr_maps*`, `export_*`, `batch_convert_folder`, `builtin_material_presets`, `apply_retro_filters`, `apply_extended_filters`, `ControlBindings`, `all_themes`).
2. **Genuine Failure Until Implemented (No Vacuous Passes)**:
   - Any test covering a not-yet-implemented `M1–M4` requirement MUST genuinely assert the expected requirement and FAIL at runtime (never `return;`, skip, or assert placeholder behavior) until the corresponding implementation lands.
3. **Zero Mock / Zero Hardcoding**:
   - All fixture textures are deterministically synthesized at runtime, all image/TGA/JSON/layout validations inspect real outputs, and all subprocess calls enforce a 30s timeout guard to prevent GUI hangs.

---

## Feature Inventory

The system under test comprises `N = 22` user-facing features: `4` core existing workflows (`W1–W4`) and `18` iterated/new features (`F1–F18`) derived from `ORIGINAL_REQUEST.md`, `PROJECT.md`, and `SCOPE.md`.

| # | Feature | Description | Target Milestone | Target Test File | Source Requirement |
|---|---------|-------------|------------------|------------------|--------------------|
| **W1** | 2D Painting, Selection & Undo/Redo | Brush/Eraser/FloodFill/Line/Rect/Ellipse, Selection/Transform, History undo/redo | E2E-M2 | `tests/e2e_layers_neural_gen.rs` | `ORIGINAL_REQUEST` § R1; `SCOPE.md` |
| **W2** | Palette Management & Extraction | Palette selection, swatch editing, extract from canvas | E2E-M3 | `tests/e2e_retro_export_cli.rs` | `ORIGINAL_REQUEST` § R1, R3; `SCOPE.md` |
| **W3** | 3D Viewport & Env Presets | 3D camera/lighting/env presets, 3D stroke painting base flow | E2E-M4 | `tests/e2e_ui_layout_audit.rs` | `ORIGINAL_REQUEST` § R1, R3; `SCOPE.md` |
| **W4** | Project Save/Load & Preferences | `.pbrb` persistence, preferences & keybinding persistence | E2E-M3 | `tests/e2e_retro_export_cli.rs` | `ORIGINAL_REQUEST` § R1; `SCOPE.md` |
| **F1** | 4K Proxy PBR Performance Fix | 1024x1024 proxy PBR `< 60 ms` release, 4K dab `< 25 ms`, functional parity | E2E-M2 | `tests/e2e_engine_pbr.rs` | `ORIGINAL_REQUEST` § Acceptance; `PROJECT.md` F1 |
| **F2** | Layer `merge_down` & `flatten_visible` Fidelity | Non-diffuse material & `base_overrides` preservation; R16/rules/options parity | E2E-M2 | `tests/e2e_layers_neural_gen.rs` | `ORIGINAL_REQUEST` § R1; `PROJECT.md` F2 |
| **F3** | Paint/Fill Height-Delta Normal & Cavity AO | Prewitt kernel override, `normal_detail_strength`, cavity AO perturbation | E2E-M2 | `tests/e2e_engine_pbr.rs` | `ORIGINAL_REQUEST` § R1; `PROJECT.md` F3 |
| **F4** | Per-Layer `ExtendedFilterOptions` & Params | `emboss_angle_deg`, `noise_seed`, per-layer `Filter` extended filters, non-diffuse preservation | E2E-M2 | `tests/e2e_engine_pbr.rs` | `ORIGINAL_REQUEST` § R1; `PROJECT.md` F4 |
| **F5** | Layer Lock & Base Channel Overrides | `Layer::locked`, `Mask = Height/AO/Curvature`, Base Override import/clear | E2E-M2 | `tests/e2e_layers_neural_gen.rs` | `ORIGINAL_REQUEST` § R1; `PROJECT.md` F5 |
| **F6** | Pure-Rust Height & Normal Algorithms | `Luminance`, `MultiScaleRelief`, `NormalToHeight`, `Sobel/Scharr/Prewitt/MultiScale` | E2E-M2 | `tests/e2e_engine_pbr.rs` | `ORIGINAL_REQUEST` § R1; `PROJECT.md` F6 |
| **F7** | Curvature / Edge-Wear Map & Modulation | Curvature map derivation, Roughness edge wear, Diffuse cavity/edge tint, Curvature mask | E2E-M2 | `tests/e2e_engine_pbr.rs` | `ORIGINAL_REQUEST` § R1; `PROJECT.md` F7 |
| **F8** | FOSS Neural/ML Height & Normal (`tract-onnx`) | Selectable `Neural (ONNX)` option, missing-weights graceful fallback, custom model path, license attribution | E2E-M2 | `tests/e2e_layers_neural_gen.rs` | `ORIGINAL_REQUEST` § R1 & Acceptance; `PROJECT.md` F8 |
| **F9** | Procedural Seamless Texture Generators | Dev Grid, Brick/Stone, FBM/Voronoi, Checker/Brushed producing seamless Diffuse+Height+Roughness | E2E-M2 | `tests/e2e_layers_neural_gen.rs` | `ORIGINAL_REQUEST` § R1; `PROJECT.md` F9 |
| **F10** | Retro Filter Refinements | Bit-depth posterize (N-levels/RGB555/RGB444), Pixelizer `TopLeft` vs `BlockAverage`, seamless dither | E2E-M3 | `tests/e2e_retro_export_cli.rs` | `ORIGINAL_REQUEST` § R1; `PROJECT.md` F10 |
| **F11** | Export TGA, Auto-Import, CLI & 12 Presets | `.tga` export, companion map auto-import, CLI `--export`/`--batch-convert`, 12 built-in presets | E2E-M3 | `tests/e2e_retro_export_cli.rs` | `ORIGINAL_REQUEST` § R1; `PROJECT.md` F11 |
| **F12** | Godot-Style In-App Doc Registry | Searchable doc coverage across tools, channels, filters, generators, layers, export, CLI, shortcuts | E2E-M4 | `tests/e2e_docs_ui_declutter.rs` | `ORIGINAL_REQUEST` § R2 & Acceptance; `PROJECT.md` F12 |
| **F13** | Doc Browser & Contextual F1 Hook | Category tabs, clickable cross-ref links, Back/Forward, Jump to UI, tooltips + F1 deep-linking | E2E-M4 | `tests/e2e_docs_ui_declutter.rs` | `ORIGINAL_REQUEST` § R2 & Acceptance; `PROJECT.md` F13 |
| **F14** | Inspector & Preferences Decluttering | Collapsed secondary channels/export sections, ComboBoxes, Neural/Base Override UI, Controls search | E2E-M4 | `tests/e2e_docs_ui_declutter.rs` | `ORIGINAL_REQUEST` § R3 & Acceptance; `PROJECT.md` F14 |
| **F15** | Top Bar & Left Panel Decluttering | Top bar Solo/Layout combos, Left panel compact tools & collapsible pressure | E2E-M4 | `tests/e2e_docs_ui_declutter.rs` | `ORIGINAL_REQUEST` § R3 & Acceptance; `PROJECT.md` F15 |
| **F16** | 3D & 2D Viewport Header Decluttering | Single-row non-clipping 3D & 2D viewport headers with dropdown popovers | E2E-M4 | `tests/e2e_ui_layout_audit.rs` | `ORIGINAL_REQUEST` § R3 & Acceptance; `PROJECT.md` F16 |
| **F17** | Layers, Retro, 3D Paint Parity & Wiring | Compact Layers/Retro controls, 3D `AlphaStamp`/`Symmetry`/`Smudge`/`CloneStamp`/`Eyedropper`, tooltip/F1 wiring | E2E-M4 | `tests/e2e_ui_layout_audit.rs` | `ORIGINAL_REQUEST` § R1, R2, R3; `PROJECT.md` F17 |
| **F18** | UI Clutter Rubric & Theme/Doc Audit | Measurable button-count reduction, zero overlap/clipping across all 5 themes & narrow widths, zero dead doc links | E2E-M4 | `tests/e2e_ui_layout_audit.rs` | `ORIGINAL_REQUEST` § Acceptance; `PROJECT.md` F18 |

---

## Test Architecture

### File Layout & Milestone Plan

| File | Milestone | Responsibility | Minimum Tier Budget |
|------|-----------|----------------|---------------------|
| `TEST_INFRA.md` | E2E-M1 | Requirements matrix, tier budgets, naming rules, harness contracts, Tier 4 specs | — |
| `tests/e2e_common/mod.rs` | E2E-M1 | Shared opaque-box drivers & fixture factory (`#![allow(dead_code)]`, imported via `mod e2e_common;`) | — |
| `tests/e2e_harness_smoke.rs` | E2E-M1 | Harness self-verification tests (`smoke_*` prefix only; excluded from Tier 1–4 counts) | `smoke_*` only |
| `tests/e2e_engine_pbr.rs` | E2E-M2 | Features `F1, F3, F4, F6, F7` (5 features) | `>= 25 t1_` + `>= 25 t2_` |
| `tests/e2e_layers_neural_gen.rs` | E2E-M2 | Features `W1, F2, F5, F8, F9` (5 features) | `>= 25 t1_` + `>= 25 t2_` |
| `tests/e2e_retro_export_cli.rs` | E2E-M3 | Features `W2, W4, F10, F11` (4 features) | `>= 20 t1_` + `>= 20 t2_` |
| `tests/e2e_docs_ui_declutter.rs` | E2E-M4 | Features `F12, F13, F14, F15` (4 features) | `>= 20 t1_` + `>= 20 t2_` |
| `tests/e2e_ui_layout_audit.rs` | E2E-M4 | Features `W3, F16, F17, F18` (4 features) | `>= 20 t1_` + `>= 20 t2_` |
| `tests/e2e_tier3_pairwise.rs` | E2E-M5 | Cross-feature pairwise integration tests across `W1–W4`, `F1–F18` | `>= 22 t3_` |
| `tests/e2e_tier4_scenarios.rs` | E2E-M5 | Multi-step real-world end-to-end user scenarios (`t4_s01_`..`t4_s12_`) | `>= 11 t4_` (12 specified) |
| `TEST_READY.md` | E2E-M5 | Final E2E compilation & execution audit report | — |

### 4-Tier Testing Model

- **Tier 1 (`t1_`) — Normal / Happy-Path Functional**: Verifies core expected user behavior for each feature under standard inputs (`>= 5` tests per feature).
- **Tier 2 (`t2_`) — Boundary, Error & Edge Cases**: Verifies extreme dimensions, malformed files, missing weights/files, locked layers, narrow viewports, legacy `.pbrb` schemas, and invalid CLI flags (`>= 5` tests per feature).
- **Tier 3 (`t3_`) — Pairwise Cross-Feature Interactions**: Verifies two or more features working together (e.g., procedural generator + retro dither, neural fallback + curvature modulation, doc F1 hook + decluttered viewport header) (`>= 22` tests).
- **Tier 4 (`t4_`) — Real-World Application Scenarios**: Verifies complete end-to-end artist/developer pipelines combining UI, engine, project persistence, CLI, and multi-format export (`>= 11` tests; 12 scenarios designed).

---

## Naming & Accounting Audit Convention

Every test function in `tests/e2e_*.rs` MUST follow this strict prefix convention so automated audits can verify tier thresholds unambiguously:

- **Tier 1**: `fn t1_<feat>_<slug>()` (e.g., `t1_f6_normal_to_height_from_normal_map`)
- **Tier 2**: `fn t2_<feat>_<slug>()` (e.g., `t2_f8_neural_missing_weights_graceful_fallback`)
- **Tier 3**: `fn t3_<feat_a>_x_<feat_b>_<slug>()` (e.g., `t3_f9_x_f10_procedural_brick_retro_dither`)
- **Tier 4**: `fn t4_s<01..12>_<slug>()` (e.g., `t4_s01_retro_ps1_crate_pipeline`)
- **`smoke_` Exclusion Rule**: Every test in `tests/e2e_harness_smoke.rs` MUST be prefixed with `smoke_` and MUST NEVER use `t1_`, `t2_`, `t3_`, or `t4_`. Harness smoke tests are excluded from Tier 1–4 threshold accounting so they never inflate coverage counts.

### Automated Tier Count Audit Commands

```bash
# Tier 1 count (must be >= 110)
grep -rnE "fn t1_" tests/e2e_*.rs | wc -l

# Tier 2 count (must be >= 110)
grep -rnE "fn t2_" tests/e2e_*.rs | wc -l

# Tier 3 count (must be >= 22)
grep -rnE "fn t3_" tests/e2e_*.rs | wc -l

# Tier 4 count (must be >= 11)
grep -rnE "fn t4_" tests/e2e_*.rs | wc -l

# Verify smoke test isolation (must be 0 matches)
grep -rnE "fn t[1-4]_" tests/e2e_harness_smoke.rs | wc -l
```

---

## Shared Harness API

`tests/e2e_common/mod.rs` begins with `#![allow(dead_code)]` and exposes three decoupled opaque-box components shared via `mod e2e_common;`:

### 1. `HeadlessAppDriver`

Wraps `pub app: PbrBuddyApp`, `pub ctx: egui::Context`, `pub width: f32`, `pub height: f32`, monotonically advancing `time: f64`, and `last_shapes: Vec<egui::Shape>`:

- `new(width: f32, height: f32) -> Self`: Constructs `PbrBuddyApp::new_for_test()` with `egui::Context::default()` (preserving egui's default `tooltip_delay` and `show_tooltips_only_when_still` so `click_pos`/`drag` do not open spontaneous tooltips) and steps 2 settle frames so `last_layout_report` and `last_shapes` are immediately populated.
- `set_size(&mut self, width: f32, height: f32)`: Updates viewport dimensions and steps 2 settle frames so dock widths and `ViewportLayoutReport` match the new resolution.
- `step_frame(&mut self) -> Vec<egui::Shape>` / `step_frames(&mut self, n: usize) -> Vec<egui::Shape>`: Advances `time` monotonically (`dt = 1.0 / 60.0`), invokes `render_frame_with_input_for_test`, and caches `last_shapes`.
- `last_shapes(&self) -> &[egui::Shape]`: Returns the most recently rendered shape tree.
- `click_pos(&mut self, pos: egui::Pos2)`: Emits a pre-press `PointerMoved(pos)` frame (`dt = 0.35` so consecutive `click_pos` calls exceed egui's `0.3s` double-click threshold and clear stale tooltips), clears any non-interactive `Order::Tooltip` layer still covering `pos` via `Event::PointerGone`, then dispatches primary press, release, and 1 settle frame (`step_frame`) so dock actions and `recompute_maps_if_needed` take effect.
- `hover_pos(&mut self, pos: egui::Pos2)`: Saves the current `(tooltip_delay, show_tooltips_only_when_still)` settings, temporarily sets `tooltip_delay = 0.0` and `show_tooltips_only_when_still = false`, advances `time` past egui's `0.1s` post-click tooltip suppression window (`dt = 0.12`), emits a 3-step `PointerMoved` sequence landing on `pos` (`dt = 0.015` each) to update `PointerState::last_move_time`, steps 1 settle frame (`dt = 0.12`) so `is_still() == true` and tooltips render deterministically into `last_shapes`, and restores the saved interaction settings afterward.
- `drag(&mut self, from: egui::Pos2, to: egui::Pos2, steps: usize)`: Emits a pre-press `PointerMoved(from)` frame (clearing any non-interactive `Order::Tooltip` layer covering `from` via `Event::PointerGone` if needed), presses primary pointer at `from`, interpolates `steps.max(1)` `PointerMoved` frames to `to`, releases at `to`, and steps 1 settle frame.
- `press_key(&mut self, key: egui::Key, modifiers: egui::Modifiers)`: Syncs `modifiers.command = true` when `modifiers.ctrl && !modifiers.mac_cmd`, then dispatches key-down and key-up frames.
- `type_text(&mut self, text: &str)`: Normalizes `\r\n` -> `\n`, emits `Event::Text` per line segment and `Key::Enter` between lines.
- `canvas_pixel_to_screen_2d(&self, px: f32, py: f32) -> Option<egui::Pos2>`: Maps 2D texture pixel coordinates `(px, py)` into screen-space coordinates inside `well_2d_rect` using current `zoom_2d`, `pan_2d`, and `fit_scale` (returning `None` if `well_2d_rect` has zero area).
- `collect_texts(shapes: &[egui::Shape]) -> Vec<(String, egui::Rect)>`: Recursively traverses nested `Shape::Vec` and extracts `Shape::Text` entries, guarding `Rect::NOTHING` / non-finite `visual_bounding_rect()` via `Rect::from_min_size(ts.pos, ts.galley.size())`.
- `find_text_rect(shapes: &[egui::Shape], needle: &str) -> Option<egui::Rect>`: Searches exact trimmed text match first, falling back to substring match.
- `click_text(&mut self, needle: &str) -> bool`: Steps 1 frame, locates `needle` via `find_text_rect`, and clicks its center if found.
- `count_texts_in_rect(shapes: &[egui::Shape], rect: egui::Rect) -> usize`: Counts non-whitespace text shapes whose rect center lies inside `rect`.
- `assert_layout_invariants(&self)`: Validates `ViewportLayoutReport` finite non-negative rects, window containment, dock/center non-overlap, mode-gated (`self.app.layout_mode`) 3D/2D pane & well containment, HUD rect ordering, and positive finite `effective_ppp` / `aspect_ratio`.

### 2. `CliDriver`

- `bin_path() -> &'static str`: Returns `env!("CARGO_BIN_EXE_pbrbuddy")`.
- `run(args: &[&str]) -> std::process::Output` / `run_with_env(args: &[&str], extra_env: &[(&str, &str)]) -> std::process::Output`:
  - Strips `DISPLAY`, `WAYLAND_DISPLAY`, and `WAYLAND_SOCKET` so headless runs fail fast instead of opening a GUI window.
  - Isolates `XDG_CONFIG_HOME` and `APPDATA` to a fresh per-invocation `tempfile::TempDir`.
  - Drains `stdout` and `stderr` in `std::thread::scope` reader threads and polls `try_wait()` with a **30s timeout**, killing the child process on timeout.

### 3. `FixtureFactory`

- **6 Deterministic RGBA Generators** (`Vec<u8>` of length `w * h * 4`):
  - `checkerboard_rgba(w, h, cell)`
  - `gradient_rgba(w, h)`
  - `brick_rgba(w, h)`
  - `noisy_photo_rgba(w, h, seed)`
  - `alpha_island_rgba(w, h)`
  - `seamless_tile_rgba(w, h)`
- **Temp Workspace & Companion Maps**:
  - `FixtureWorkspace` (`tempfile::TempDir`, `new()`, `path()`, `join()`)
  - `CompanionMapPaths` (`dir`, `stem`, `albedo`, `normal`, `roughness`, `height`, `ao`)
  - `write_image_rgba(path, w, h, rgba)` / `write_image_luma8(path, w, h, gray)` supporting PNG, JPG/JPEG, BMP, and pure-Rust uncompressed TGA (32-bit BGRA / 8-bit grayscale, top-down).
  - `create_companion_maps(dir, stem, w, h, ext)` writing `_albedo`, `_normal`, `_roughness`, `_height`, `_ao`.
- **`.pbrb` Archive Builder & Opaque JSON Patcher**:
  - `build_pbrb_project(path, name, w, h, rgba)`
  - `read_pbrb_json(path) -> Result<serde_json::Value, String>`
  - `write_pbrb_json(path, val)`
  - `patch_pbrb_json(path, patch)` (reads/modifies/writes `PBRB0001` + zlib JSON without importing unimplemented Rust types).
- **Image & Pure-Rust TGA Validators**:
  - `DecodedImage { width, height, rgba, is_l16 }`
  - `validate_png`, `validate_jpg`, `validate_bmp`, `validate_tga`, `validate_tga_bytes`, `validate_image_auto` (pure-Rust TGA decoder supporting header bytes, image types `2`/`3`/`10`/`11`, `8`/`16`/`24`/`32` bpp, orientation flags, and RLE packets — zero `image` `tga` feature dependency).
  - `assert_nontrivial_variance(rgba, min_rgb_span)`
  - `assert_edge_wrap_continuity(rgba, w, h, max_mean_delta)`

---

## Real-World Application Scenarios (Tier 4)

All 12 Tier 4 scenarios (`>= 11` threshold) live in `tests/e2e_tier4_scenarios.rs` and execute purely through opaque-box surfaces (`HeadlessAppDriver`, `CliDriver`, `.pbrb`, and exported artifact inspection), covering 100% of `W1–W4` and `F1–F18`:

| ID | Test Function Name | Features Covered | Scenario Summary |
|----|--------------------|------------------|------------------|
| **S01** | `t4_s01_retro_ps1_crate_pipeline` | `W1, W2, F10, F11, F17` | Paint corner rivets with 2D Brush + undo/redo, extract 16-color palette, apply RGB555 posterize + `BlockAverage` pixelizer + seamless wrap dither, export `.tga` texture set + Godot `.tres`, validate TGA headers & `.tres` refs. |
| **S02** | `t4_s02_highres_4k_stone_wall_authoring` | `W1, F1, F3, F6, F7` | Verify 1K proxy PBR `< 60 ms` & 4K dab `< 25 ms`, paint mortar/crack height deltas with `Prewitt` kernel override + cavity AO, switch to `MultiScaleRelief` + `Scharr`, apply Curvature edge-wear to Roughness & Diffuse, refine selection. |
| **S03** | `t4_s03_procedural_brick_prototype_to_orm_glb` | `F9, F5, F2, F11` | Generate seamless `BrickTile` & `DevGrid` procedural textures, add `BaseChannelOverrides` + `Mask = Curvature` + `Layer::locked`, `merge_down` & `flatten_visible` preserving non-diffuse channels, export packed ORM + `.glb` and validate glTF JSON + ORM channels. |
| **S04** | `t4_s04_normal_first_import_with_neural_fallback` | `F6, F8, F5, F11` | Stage `_albedo` + `_normal` companion maps and auto-import, derive height via `NormalToHeight`, switch to `Neural (ONNX)` verifying graceful `MissingWeights` fallback + status UI + custom ONNX model path, manage/clear base overrides. |
| **S05** | `t4_s05_multilayer_weathering_filters_and_pbrb` | `F2, F4, F7, W4` | Build multi-layer stack with `LayerKind::Filter` using `ExtendedFilterOptions` (`emboss_angle_deg`, `noise_seed`), add Curvature/Slope `ColorMaskRule`s, save & reload `.pbrb`, `flatten_visible` preserving rules & options. |
| **S06** | `t4_s06_3d_mesh_inspection_and_direct_3d_painting` | `W3, F16, F17, W1` | Switch 3D primitives (`Cube`/`Sphere`), camera presets, and `EnvironmentPreset` via single-row 3D header dropdowns, enable 3D paint and apply `AlphaStamp`/`Symmetry`/`Smudge`/`CloneStamp`/`Eyedropper` strokes on 3D well, verify 2D canvas update + `Ctrl+Z` undo. |
| **S07** | `t4_s07_newcomer_onboarding_docs_and_f1_shortcuts` | `F12, F13, F17, W4` | Open Doc Browser, search `"curvature"`, `"brick"`, `"--batch-convert"`, `"undo"`, switch category tabs, follow clickable cross-refs, test Back/Forward + `"Jump to UI"`, hover a control + press `F1` to deep-link, rebind shortcut via Controls search and persist across restart. |
| **S08** | `t4_s08_headless_cli_batch_pipeline_and_presets` | `F11, F9, F10, W2` | Generate `FbmNoise` / `Checker` inputs, extract/apply palette, configure one of the 12 built-in `MaterialPreset`s + retro posterize, save `.pbrb` and run `CARGO_BIN_EXE_pbrbuddy --export` and `--batch-convert`, validating outputs & pixel variance. |
| **S09** | `t4_s09_decluttered_responsive_workspace_all_themes` | `F14, F15, F16, F18` | Exercise Top Bar `Solo`/`Layout` combos + Left Panel `Shapes ▾` & collapsible `TABLET PRESSURE`, Inspector collapsed channels & Controls search, 3D/2D single-row header popovers, and assert zero overlap, zero horizontal clipping, and reduced exposed button counts across all 5 `ThemeId`s at `1360x840`, `1024x768`, and `640x480`. |
| **S10** | `t4_s10_legacy_project_migration_and_prefs_persistence` | `W4, F4, F5, F14, F18` | Load legacy `.pbrb` missing new fields (`locked`, `height_algorithm`, `curvature_*`), customize theme/layout/controls via Preferences search, inspect layout invariants, lock a layer + configure per-layer `ExtendedFilterOptions`, save & reload `.pbrb` verifying lossless roundtrip. |
| **S11** | `t4_s11_seamless_tileable_environment_material` | `W1, W3, F9, F10, F6` | Generate `VoronoiStone` seamless base, paint wrap-around strokes across canvas edges in 2D, compute `MultiScale` normal + seamless error-diffusion dither, verify horizontal/vertical wrap continuity and inspect tiled on 3D mesh with `EnvironmentPreset` lighting. |
| **S12** | `t4_s12_studio_material_kit_multi_target_delivery` | `W2, F1, F2, F7, F11, F12, F13` | Author a studio multi-layer kit with 1K proxy speed, curated palette, curvature roughness/diffuse modulation, `merge_down`, doc lookup for export target formats, and multi-target export (`PNG` + `TGA` + `R16` + `.tres` + `.py` + `.glb`). |

---

## Coverage Thresholds

With `N = 22` system features (`W1–W4`, `F1–F18`):

| Tier | Formula | Required Minimum | Planned Budget |
|------|---------|------------------|----------------|
| **Tier 1 (Normal Functional)** | `5 * N` (`5 * 22`) | **>= 110** | `110` (`50` E2E-M2 + `20` E2E-M3 + `40` E2E-M4) |
| **Tier 2 (Boundary & Error)** | `5 * N` (`5 * 22`) | **>= 110** | `110` (`50` E2E-M2 + `20` E2E-M3 + `40` E2E-M4) |
| **Tier 3 (Pairwise Interactions)** | `1 * N` (`1 * 22`) | **>= 22** | `22` (E2E-M5) |
| **Tier 4 (Real-World Scenarios)** | `max(5, N / 2)` (`max(5, 11)`) | **>= 11** | `12` (`t4_s01_`..`t4_s12_`, E2E-M5) |
| **Total E2E Tests (`t1_`..`t4_`)** | `110 + 110 + 22 + 11` | **>= 253** | `254` (`smoke_*` excluded) |

---

## Run & Verification Commands

```bash
# 1. Verify all test targets compile cleanly (parallel-safe with M1-M4)
cargo test --no-run

# 2. Run the E2E-M1 harness smoke suite
cargo test --test e2e_harness_smoke

# 3. Run all E2E test suites (once E2E-M2..E2E-M5 are populated)
cargo test --test 'e2e_*'

# 4. Run 4K / proxy PBR performance E2E tests in release mode (F1 budget)
cargo test --release --test e2e_engine_pbr

# 5. Run full project regression suite
cargo test
```
