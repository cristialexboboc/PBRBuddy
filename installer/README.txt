PBRBuddy v0.1.0 — Retro PBR Texture Generator & Painter
=======================================================

What is PBRBuddy?
-----------------
PBRBuddy is a fast, retro-oriented PBR texture generator and 2D texture painter
with a 2003 Steam VGUI / Aseprite-inspired interface. Drop in a base texture
or 3D model (.obj / .glb / .gltf) to generate Diffuse, 16-bit Height, Normal
(Sobel/Scharr/Prewitt), Roughness, Metallic, Ambient Occlusion, and Emission
maps in real time.

Quick Shortcuts
---------------
- F11                  : Toggle Fullscreen
- F                    : Recenter / Frame active 3D or 2D viewport
- Ctrl + Z / Ctrl + Y  : Undo / Redo
- 1 .. 8               : Solo channel (Final, Diffuse, Height, Normal, Roughness, Metallic, AO, Emission)

3D Viewport
-----------
- LMB / MMB Drag       : Orbit 3D camera
- Shift + MMB Drag     : Pan camera
- Scroll               : Zoom
- Hold RMB + WASD / QE : Godot-style First-Person Fly mode
- Hold RMB + Scroll    : Adjust Fly speed
- Shift + RMB Drag     : Substance-style live light rotation

2D Paint Canvas
---------------
- Ctrl + RMB Drag      : Adjust Brush Size (horiz) & Hardness (vert)
- Ctrl + LMB Drag      : Adjust Flow / Opacity (horiz) & Alpha Angle (vert)
- [ / ]                : Brush Size - / +
- Ctrl + [ / ]         : Brush Flow / Opacity - / +
- Shift + [ / ]        : Brush Hardness - / +
- Alt + [ / ]          : Rotate Brush Alpha -15 deg / +15 deg
- Alt + Click or P / I : Quick Eyedropper
- Shift + Click        : Connect straight line from last stroke
- V                    : Toggle Horizontal Symmetry (X)
- X                    : Swap FG / BG Colors
- Tools                : B (Pixel), S (Soft), A (Alpha Stamp), E (Eraser), M (Mask),
                         G (Fill), L (Line), U (Rect), O (Ellipse), J (Smudge), K (Gradient)

All shortcuts can be rebound in Edit -> Preferences -> Controls.

Exports
-------
- PNG / JPG / BMP + packed ORM (R=AO, G=Roughness, B=Metallic)
- Godot 4.4-4.8+ (.tres StandardMaterial3D with full material & parallax options)
- Blender 4.4-4.8+ (.py Principled BSDF node builder + .glb)
- Native project format (.pbrb) with custom palettes saved inside
