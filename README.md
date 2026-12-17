# PBRBuddy

Fast desktop PBR texture generator and texture painter built in Rust, combining an Aseprite-inspired painting workflow with a Source Engine VGUI-style interface.

## Features
- **7-Channel PBR Derivation:** Generate Diffuse, Height, Normal, Roughness, Metallic, Ambient Occlusion, and Emission maps from a single base texture or layer stack, with per-channel enable toggles and per-map Blur & Sharpen controls.
- **Layer Stack & Painting:** Base, Paint, Fill, and Filter layers with layer masks, blend modes, alpha isolation, brush packs, stylus pressure support, seamless painting, and tile-delta undo/redo.
- **Retro Filters & Palette Library:** Pixelizer, resize filters, UV dilation, ordered/error-diffusion dithering, MS Paint + Aseprite + curated tagged palettes (`.gpl`, `.hex`, `.pal`, `.png` import/export) with right-click swatch management.
- **Hardware OpenGL 3D Viewport:** Split 3D + 2D UV view with Orbit and First-Person (`WASD` + scroll speed) controls, custom model import (`.obj`, `.glb`/`.gltf`), lighting rotation, FOV/projection controls, and solo channel inspection (`F` recenter, `F11` fullscreen).
- **Engine Export & Projects:** Save/load `.pbrb` projects and export PNG/JPG/BMP, packed ORM maps, Godot 4.4–4.8+ `StandardMaterial3D` `.tres`, Blender 4.4+ Python scripts, and `.glb`.

## Building & Testing

```bash
cargo test --no-fail-fast
cargo build --release
```

Prebuilt installers and release packages (ignored in `dist/`) should be published via GitHub Releases rather than committed to Git.

## License

MIT License — see [LICENSE](LICENSE).
