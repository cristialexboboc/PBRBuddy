# Third-Party Licenses & Attribution

PBRBuddy itself is licensed under the **MIT License** (see `LICENSE`).

## Direct Rust Dependencies (`Cargo.toml`)

| Crate | Version | License | Purpose |
| --- | --- | --- | --- |
| `tract-onnx` | `0.23` (`default-features = false`) | `MIT OR Apache-2.0` | Pure-Rust ONNX neural inference runtime (`https://github.com/sonos/tract`) |
| `eframe` / `egui` | `0.29` | `MIT OR Apache-2.0` | Desktop windowing & immediate-mode UI |
| `image` | `0.25` | `MIT OR Apache-2.0` | Image decoding & encoding |
| `serde` / `serde_json` | `1.0` | `MIT OR Apache-2.0` | Project, preset, and settings serialization |
| `flate2` | `1.0` | `MIT OR Apache-2.0` | Compression utilities |
| `gltf` | `1.4` | `MIT OR Apache-2.0` | glTF / GLB mesh & material export |
| `tobj` | `4.0` | `MIT` | Wavefront `.obj` mesh loader |
| `rfd` | `0.15` | `MIT` | Native file dialogs |
| `windows-sys` | `0.59` | `MIT OR Apache-2.0` | Windows platform bindings (Windows target only) |
| `prost` *(dev-only)* | `0.14` | `Apache-2.0` | Test-only ONNX protobuf graph serialization (`tests/m1a_pbr_neural.rs`) |
| `tempfile` *(dev-only)* | `3` | `MIT OR Apache-2.0` | Test-only temporary directories |

## Optional User-Supplied Neural ONNX Models (Not Bundled)

PBRBuddy does **not** bundle any neural model weights in the repository or release binaries. When `HeightAlgorithm::NeuralOnnx` or `NormalAlgorithm::NeuralOnnx` is selected, PBRBuddy looks for compatible user-supplied `.onnx` weights in `<exe_dir>/models/`, `<config_dir>/pbrbuddy/models/`, `<config_dir>/PBRBuddy/models/`, or a user-configured path. If weights are absent, PBRBuddy gracefully falls back to `MultiScaleRelief` (Height) / `Scharr` (Normal).

Compatible open-source models you may supply yourself:

- **Depth-Anything-V2-Small** (`onnx-community/depth-anything-v2-small`, e.g. `depth_anything_v2_vits.onnx`) — **Apache-2.0**.
  - *Note*: Only the `Small` variant is `Apache-2.0`; `Base`, `Large`, and `Giant` variants are `CC-BY-NC-4.0` (non-commercial) and are **excluded**.
- **MiDaS v2.1 Small** (`Intel-ISL/MiDaS`, e.g. `midas_v21_small_256.onnx`) — **MIT**.
- **PBRify_Remix** (`Kim2091/PBRify_Remix`, e.g. `1x-PBRify_Height.onnx` & `1x-PBRify_NormalV3.onnx`) — repository license **CC0-1.0**.
  - *Provenance Note*: OpenModelDB metadata for `1x-PBRify_NormalV3` notes a `CC-BY-NC-SA-4.0` upstream pretrain (`UltraSharpV2`) discrepancy despite the `CC0-1.0` repository license. PBRBuddy does **not** bundle these weights; users supplying them are responsible for verifying suitability for their use case.

## Excluded Incompatible Models

The following models are **not** bundled, endorsed, or used due to incompatible licenses:

- **DeepBump** — `GPL-3.0` (copyleft incompatible with MIT distribution)
- **Ubisoft CHORD** — `Research-Only / Non-Commercial`
- **Depth-Anything-V2 Base / Large / Giant** — `CC-BY-NC-4.0` (non-commercial)
