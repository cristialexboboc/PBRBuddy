use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
#[cfg(windows)]
use std::sync::atomic::{AtomicBool, AtomicIsize, AtomicU32, Ordering};
use std::time::{Duration, Instant};

use eframe::egui::{
    self, Align, Color32, ColorImage, ImageData, Key, Layout, Pos2, Rect, Rounding, Sense, Stroke,
    TextureFilter, TextureHandle, TextureOptions, Vec2,
};

use crate::brushes::{bundled_alphas, BUNDLED_ALPHA_ATTRIBUTION};
use crate::export::{sanitize_asset_name, ImageExportFormat};
use crate::filters::{apply_extended_filters, apply_retro_filters, palette_colors};
use crate::gl_viewport::{build_gl_draw_params_ex, GlDrawParams, GlViewportScene};
use crate::history::{notify_layer_mutated, PatchTarget, UndoHistory};
use crate::layers::{symmetry_points, CompositeCache};
use crate::layout::{
    adaptive_grid_columns, effective_ui_scale, solve_dock_widths, solve_hud_badges,
    solve_split_rects, well_rect_for_avail, ViewportLayoutReport,
};
use crate::mesh::{
    compute_scene_bounds, create_primitive, load_gltf_file, load_obj_file, validate_mesh_uvs,
};
use crate::palette::PaletteLibrary;
use crate::pbr::{
    apply_channel_mask_neutral, derive_pbr_maps_with_context_into, downsample_rgba_proxy,
    generate_sample_crate_texture, solo_channel_rgba,
};
use crate::preferences::{Preferences, PreferencesSection};
use crate::presets::{
    batch_convert_folder, builtin_material_presets, load_material_preset_from_path,
    load_user_presets_from_dir, presets_dir, save_material_preset_to_path, BatchConvertConfig,
    MaterialPreset,
};
use crate::project::{load_project, save_project, PbrProject};
use crate::raycast3d::{
    compute_hit_world_radius, collect_3d_seam_texels, raycast_scene_ex, screen_point_to_ray,
    SeamTexelSample,
};
use crate::selection::{
    copy_mask_selection, copy_selection, flip_mask_horizontal, flip_mask_vertical,
    flip_region_horizontal, flip_region_vertical, nudge_mask_pixels, nudge_selection_pixels,
    paste_clipboard_into, paste_clipboard_into_mask, rotate_mask_90_ccw, rotate_mask_90_cw,
    rotate_region_90_ccw, rotate_region_90_cw, ClipboardBuffer, SelectionRect,
};
use crate::theme::{
    all_themes, apply_vgui_style_with_text_scale, paint_hud_badge_clipped, paint_raised_bevel,
    paint_sunken_bevel, theme_label, theme_short_name, vgui_button, vgui_panel_frame,
    viewport_surround_color, ThemePalette,
};
use crate::types::{
    compute_viewport_metrics, BlendMode, BrushAlpha, BrushOptions, BrushTool, ChannelId,
    ChannelMask, ChannelParams, ColorMaskRule, ControlAction, ControlBindings, DialogPurpose,
    DialogRequest, DialogResult, DitherMode, EnvironmentPreset, ExportOptions, ExportTargetKind,
    ExtendedFilterOptions, KeyBinding, KeyCode, Layer, LayerKind, LayerStack, LightPreset,
    MeshData, MeshPrimitive, NavMode, PaintMaterial, PalettePreset, PanelDockMode,
    PbrGeneratorOptions, PbrMaps, ProjectionMode, ResizeFilter, RetroFilterSettings,
    TabletSettings, ThemeId, Viewport3DState, ViewportOptions, WorkspaceLayoutMode,
};
use crate::ui_export::{DialogRunner, ExportUiState};
use crate::ui_palette::PaletteUiState;
use crate::ui_pbr::PbrRulesUiState;
use crate::ui_preferences::{action_label, format_binding, render_preferences_modal};

// ============================================================================
// Windows Stylus / Pen Pressure Hook (WM_POINTER + GetPointerPenInfo)
// ============================================================================
#[cfg(windows)]
mod win_pointer {
    use super::*;
    use windows_sys::Win32::Foundation::{HWND, LPARAM, LRESULT, WPARAM};
    use windows_sys::Win32::UI::Input::Pointer::{GetPointerPenInfo, POINTER_PEN_INFO};
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        CallWindowProcW, DefWindowProcW, GetForegroundWindow, GetWindowThreadProcessId,
        SetWindowLongPtrW, GWLP_WNDPROC, WM_CANCELMODE, WM_POINTERDOWN, WM_POINTERLEAVE,
        WM_POINTERUP, WM_POINTERUPDATE,
    };

    const PEN_MASK_PRESSURE: u32 = 0x0000_0001;
    const WM_POINTERCAPTURECHANGED_MSG: u32 = 0x024C;
    const POINTER_FLAG_INCONTACT_BIT: u32 = 0x0000_0004;

    static HOOKED_HWND: AtomicIsize = AtomicIsize::new(0);
    static PREV_WNDPROC: AtomicIsize = AtomicIsize::new(0);
    static PEN_ACTIVE: AtomicBool = AtomicBool::new(false);
    static PEN_PRESSURE_BITS: AtomicU32 = AtomicU32::new(0x3F80_0000); // 1.0f32

    unsafe extern "system" fn pointer_wndproc(
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        if msg == WM_POINTERDOWN || msg == WM_POINTERUPDATE {
            let pointer_id = (wparam & 0xFFFF) as u32;
            let mut pen_info: POINTER_PEN_INFO = std::mem::zeroed();
            if GetPointerPenInfo(pointer_id, &mut pen_info) != 0 {
                let in_contact = (pen_info.pointerInfo.pointerFlags & POINTER_FLAG_INCONTACT_BIT) != 0;
                if !in_contact && msg == WM_POINTERUPDATE {
                    PEN_ACTIVE.store(false, Ordering::Relaxed);
                } else if (pen_info.penMask & PEN_MASK_PRESSURE) != 0 {
                    let p = (pen_info.pressure as f32 / 1024.0).clamp(0.0, 1.0);
                    PEN_PRESSURE_BITS.store(p.to_bits(), Ordering::Relaxed);
                    PEN_ACTIVE.store(true, Ordering::Relaxed);
                }
            }
        } else if msg == WM_POINTERUP
            || msg == WM_POINTERLEAVE
            || msg == WM_POINTERCAPTURECHANGED_MSG
            || msg == WM_CANCELMODE
        {
            PEN_ACTIVE.store(false, Ordering::Relaxed);
        }

        let prev = PREV_WNDPROC.load(Ordering::Acquire);
        if prev != 0 {
            let prev_fn: unsafe extern "system" fn(HWND, u32, WPARAM, LPARAM) -> LRESULT =
                std::mem::transmute(prev);
            CallWindowProcW(Some(prev_fn), hwnd, msg, wparam, lparam)
        } else {
            DefWindowProcW(hwnd, msg, wparam, lparam)
        }
    }

    pub fn try_install_hook() {
        if HOOKED_HWND.load(Ordering::Acquire) != 0 {
            return;
        }
        unsafe {
            let hwnd = GetForegroundWindow();
            if hwnd.is_null() {
                return;
            }
            let mut pid = 0u32;
            GetWindowThreadProcessId(hwnd, &mut pid);
            if pid != std::process::id() {
                return;
            }
            let new_proc = pointer_wndproc as *const () as isize;
            let prev = SetWindowLongPtrW(hwnd, GWLP_WNDPROC, new_proc);
            if prev != 0 && prev != new_proc {
                PREV_WNDPROC.store(prev, Ordering::Release);
                HOOKED_HWND.store(hwnd as isize, Ordering::Release);
            }
        }
    }

    pub fn active_pen_pressure() -> Option<f32> {
        if PEN_ACTIVE.load(Ordering::Relaxed) {
            Some(f32::from_bits(PEN_PRESSURE_BITS.load(Ordering::Relaxed)))
        } else {
            None
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InspectorTab {
    PbrGen,
    Layers,
    RetroFilter,
    Export,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExportPreviewMode {
    Blender,
    Godot,
    Pbrb,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BrushPreviewPoint {
    pub canvas_pos: [f32; 2],
    pub is_mirror: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BrushPreviewGeometry {
    pub tool: BrushTool,
    pub center_canvas: [f32; 2],
    pub eff_size: f32,
    pub radius_px: f32,
    pub hardness: f32,
    pub px_scale: f32,
    pub primary_color: [u8; 4],
    pub is_eraser: bool,
    pub is_mask: bool,
    pub points: Vec<BrushPreviewPoint>,
    pub footprint_cells: Vec<[i32; 2]>,
    pub soft_inner_radius: Option<f32>,
    pub alpha_quad: Option<[f32; 4]>,
    pub alpha_rotation_rad: f32,
    pub smudge_vector: Option<[f32; 4]>,
    pub sampled_color: Option<[u8; 4]>,
    pub fill_tolerance_badge: Option<u8>,
    pub shape_preview: Option<[f32; 4]>,
    pub shape_filled: bool,
    pub wrap_ghost_centers: Vec<[f32; 2]>,
}

/// Builds deterministic, headless-testable 2D brush cursor preview geometry in canvas pixel
/// coordinates, including pixel-grid footprints, soft hardness rings, alpha stamp bounds,
/// smudge vectors, eyedropper swatch, live shape outlines, symmetry mirrors, and seamless
/// wrap-around ghosts.
#[allow(clippy::too_many_arguments)]
pub fn build_brush_preview_geometry(
    cursor_canvas: [f32; 2],
    tool: BrushTool,
    eff_size: f32,
    hardness: f32,
    px_scale: f32,
    canvas_w: u32,
    canvas_h: u32,
    seamless: bool,
    brush_opts: &BrushOptions,
    shape_start: Option<[f32; 2]>,
    shape_cur: Option<[f32; 2]>,
    last_paint_pt: Option<[f32; 2]>,
    fg_color: [u8; 4],
    sampled_color: Option<[u8; 4]>,
    flood_tolerance: u8,
    stroke_angle_rad: f32,
) -> BrushPreviewGeometry {
    let eff_sz = if eff_size.is_finite() {
        eff_size.clamp(1.0, 512.0)
    } else {
        1.0
    };
    let hard = if hardness.is_finite() {
        hardness.clamp(0.05, 1.0)
    } else {
        1.0
    };
    let radius_px = ((eff_sz - 1.0) * 0.5).max(0.0);

    let cx_raw = if cursor_canvas[0].is_finite() {
        cursor_canvas[0]
    } else {
        0.0
    };
    let cy_raw = if cursor_canvas[1].is_finite() {
        cursor_canvas[1]
    } else {
        0.0
    };
    let snap_x = if eff_sz <= 1.25 {
        cx_raw.floor() + 0.5
    } else {
        cx_raw.round() + 0.5
    };
    let snap_y = if eff_sz <= 1.25 {
        cy_raw.floor() + 0.5
    } else {
        cy_raw.round() + 0.5
    };

    let mut points = Vec::new();
    let sym_pts = if matches!(
        tool,
        BrushTool::Eyedropper | BrushTool::FloodFill | BrushTool::Gradient | BrushTool::SelectRect
    ) {
        vec![[cx_raw, cy_raw]]
    } else {
        symmetry_points(
            cx_raw,
            cy_raw,
            canvas_w.max(1),
            canvas_h.max(1),
            brush_opts.symmetry_x,
            brush_opts.symmetry_y,
            brush_opts.symmetry_radial,
        )
    };
    for (i, p) in sym_pts.into_iter().enumerate() {
        let px = if eff_sz <= 1.25 {
            p[0].floor() + 0.5
        } else {
            p[0].round() + 0.5
        };
        let py = if eff_sz <= 1.25 {
            p[1].floor() + 0.5
        } else {
            p[1].round() + 0.5
        };
        points.push(BrushPreviewPoint {
            canvas_pos: [px, py],
            is_mirror: i > 0,
        });
    }

    let mut footprint_cells = Vec::new();
    if px_scale >= 3.0
        && eff_sz <= 32.0
        && matches!(
            tool,
            BrushTool::PixelHard | BrushTool::Eraser | BrushTool::Mask
        )
    {
        let r_ceil = radius_px.ceil() as i32;
        for pt in &points {
            let ix0 = (pt.canvas_pos[0] - 0.5).floor() as i32;
            let iy0 = (pt.canvas_pos[1] - 0.5).floor() as i32;
            if eff_sz <= 1.25 {
                footprint_cells.push([ix0, iy0]);
            } else if eff_sz > 1.25 && eff_sz < 2.5 {
                for dy in 0..=1 {
                    for dx in 0..=1 {
                        footprint_cells.push([ix0 + dx, iy0 + dy]);
                    }
                }
            } else {
                let lim = (radius_px + 0.5) * (radius_px + 0.5);
                for dy in -r_ceil..=r_ceil {
                    for dx in -r_ceil..=r_ceil {
                        if ((dx * dx + dy * dy) as f32) <= lim {
                            footprint_cells.push([ix0 + dx, iy0 + dy]);
                        }
                    }
                }
            }
        }
    }

    let soft_inner_radius = if tool == BrushTool::Soft {
        Some((radius_px.max(0.5)) * (0.5 * hard))
    } else {
        None
    };

    let alpha_quad = if tool == BrushTool::AlphaStamp {
        let half = (eff_sz * 0.5).max(0.5);
        Some([snap_x - half, snap_y - half, snap_x + half, snap_y + half])
    } else {
        None
    };

    let alpha_rotation_rad = if brush_opts.follow_stroke {
        brush_opts.alpha_rotation_deg.to_radians() + stroke_angle_rad
    } else {
        brush_opts.alpha_rotation_deg.to_radians()
    };

    let smudge_vector = if tool == BrushTool::Smudge {
        last_paint_pt.map(|prev| [prev[0] + 0.5, prev[1] + 0.5, snap_x, snap_y])
    } else {
        None
    };

    let shape_preview = if matches!(
        tool,
        BrushTool::Line | BrushTool::Rect | BrushTool::Ellipse | BrushTool::Gradient
    ) {
        if let (Some(s), Some(c)) = (shape_start, shape_cur) {
            Some([s[0] + 0.5, s[1] + 0.5, c[0] + 0.5, c[1] + 0.5])
        } else {
            None
        }
    } else {
        None
    };

    let mut wrap_ghost_centers = Vec::new();
    if seamless
        && canvas_w > 0
        && canvas_h > 0
        && !matches!(
            tool,
            BrushTool::Eyedropper
                | BrushTool::FloodFill
                | BrushTool::Gradient
                | BrushTool::SelectRect
        )
    {
        let wf = canvas_w as f32;
        let hf = canvas_h as f32;
        let reach = (eff_sz * 0.5).max(0.5);
        for pt in &points {
            let x = pt.canvas_pos[0];
            let y = pt.canvas_pos[1];
            let mut x_offsets = vec![0.0f32];
            let mut y_offsets = vec![0.0f32];
            if x - reach < 0.0 {
                x_offsets.push(wf);
            }
            if x + reach > wf {
                x_offsets.push(-wf);
            }
            if y - reach < 0.0 {
                y_offsets.push(hf);
            }
            if y + reach > hf {
                y_offsets.push(-hf);
            }
            for &ox in &x_offsets {
                for &oy in &y_offsets {
                    if ox != 0.0 || oy != 0.0 {
                        wrap_ghost_centers.push([x + ox, y + oy]);
                    }
                }
            }
        }
    }

    BrushPreviewGeometry {
        tool,
        center_canvas: [snap_x, snap_y],
        eff_size: eff_sz,
        radius_px,
        hardness: hard,
        px_scale,
        primary_color: fg_color,
        is_eraser: tool == BrushTool::Eraser,
        is_mask: tool == BrushTool::Mask,
        points,
        footprint_cells,
        soft_inner_radius,
        alpha_quad,
        alpha_rotation_rad,
        smudge_vector,
        sampled_color: if tool == BrushTool::Eyedropper {
            sampled_color
        } else {
            None
        },
        fill_tolerance_badge: (tool == BrushTool::FloodFill).then_some(flood_tolerance),
        shape_preview,
        shape_filled: brush_opts.shape_filled,
        wrap_ghost_centers,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BrushDragMode {
    SizeAndHardness,
    OpacityAndAngle,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrushAdjustDrag {
    pub mode: BrushDragMode,
    pub anchor_screen: Pos2,
}

pub fn wrap_angle_deg(deg: f32) -> f32 {
    if !deg.is_finite() {
        return 0.0;
    }
    let mut a = (deg + 180.0).rem_euclid(360.0) - 180.0;
    if a <= -180.0 {
        a += 360.0;
    }
    a
}

pub fn apply_substance_size_hardness_drag(
    brush_size: &mut f32,
    hardness: &mut f32,
    dx: f32,
    dy: f32,
) {
    if dx.is_finite() && dx.abs() > 1e-4 {
        let cur = if brush_size.is_finite() { *brush_size } else { 4.0 };
        let next = cur * (1.0 + dx * 0.008) + dx * 0.05;
        *brush_size = next.clamp(1.0, 512.0);
    }
    if dy.is_finite() && dy.abs() > 1e-4 {
        let cur_h = if hardness.is_finite() { *hardness } else { 1.0 };
        *hardness = (cur_h - dy * 0.004).clamp(0.05, 1.0);
    }
}

pub fn apply_substance_opacity_angle_drag(
    brush_opacity: &mut f32,
    alpha_rotation_deg: &mut f32,
    dx: f32,
    dy: f32,
) {
    if dx.is_finite() && dx.abs() > 1e-4 {
        let cur = if brush_opacity.is_finite() { *brush_opacity } else { 1.0 };
        *brush_opacity = (cur + dx * 0.004).clamp(0.05, 1.0);
    }
    if dy.is_finite() && dy.abs() > 1e-4 {
        let cur_a = if alpha_rotation_deg.is_finite() { *alpha_rotation_deg } else { 0.0 };
        *alpha_rotation_deg = wrap_angle_deg(cur_a - dy * 0.6);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PendingDiscardAction {
    CloseApp,
    NewProject,
}

#[derive(Debug, Clone, Default)]
pub struct PerfStats {
    pub last_frame_at: Option<Instant>,
    pub smoothed_fps: f32,
    pub smoothed_frame_ms: f32,
    pub smoothed_cpu_ms: f32,
    pub last_pbr_ms: f32,
    pub last_pbr_partial: bool,
    pub frame_count: u64,
}

impl PerfStats {
    /// Records a frame's UI/CPU work duration and optional inter-frame delta.
    ///
    /// Reactive idle gaps (`dt >= 0.25s`) are ignored when smoothing FPS so
    /// pausing input does not falsely pull active FPS down toward zero.
    pub fn record_frame_timing(&mut self, dt_secs: Option<f32>, cpu_ms: f32) {
        self.frame_count = self.frame_count.saturating_add(1);
        const ALPHA: f32 = 0.18;

        if cpu_ms.is_finite() && cpu_ms >= 0.0 {
            if self.smoothed_cpu_ms <= 0.0 {
                self.smoothed_cpu_ms = cpu_ms;
            } else {
                self.smoothed_cpu_ms += (cpu_ms - self.smoothed_cpu_ms) * ALPHA;
            }
        }

        if let Some(dt) = dt_secs {
            if dt.is_finite() && dt > 1e-5 && dt < 0.25 {
                let inst_fps = (1.0 / dt).min(999.0);
                let inst_ms = dt * 1000.0;
                if self.smoothed_fps <= 0.0 {
                    self.smoothed_fps = inst_fps;
                    self.smoothed_frame_ms = inst_ms;
                } else {
                    self.smoothed_fps += (inst_fps - self.smoothed_fps) * ALPHA;
                    self.smoothed_frame_ms += (inst_ms - self.smoothed_frame_ms) * ALPHA;
                }
            }
        }
    }

    /// Records the most recent PBR map recomputation duration in milliseconds.
    pub fn record_pbr_ms(&mut self, ms: f32, partial: bool) {
        if ms.is_finite() && ms >= 0.0 {
            self.last_pbr_ms = ms;
            self.last_pbr_partial = partial;
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MemoryBreakdown {
    pub layers_bytes: usize,
    pub maps_bytes: usize,
    pub undo_bytes: usize,
}

impl MemoryBreakdown {
    pub fn total_bytes(&self) -> usize {
        self.layers_bytes
            .saturating_add(self.maps_bytes)
            .saturating_add(self.undo_bytes)
    }
}

fn pbr_maps_memory_bytes(m: &PbrMaps) -> usize {
    m.diffuse
        .len()
        .saturating_add(m.height_map.len().saturating_mul(std::mem::size_of::<f32>()))
        .saturating_add(m.normal.len().saturating_mul(std::mem::size_of::<[f32; 3]>()))
        .saturating_add(m.roughness.len().saturating_mul(std::mem::size_of::<f32>()))
        .saturating_add(m.metallic.len().saturating_mul(std::mem::size_of::<f32>()))
        .saturating_add(m.ao.len().saturating_mul(std::mem::size_of::<f32>()))
        .saturating_add(m.emission.len().saturating_mul(std::mem::size_of::<[f32; 3]>()))
}

pub fn format_mem_bytes(bytes: usize) -> String {
    const MB: f64 = 1024.0 * 1024.0;
    const KB: f64 = 1024.0;
    if bytes >= 1024 * 1024 {
        format!("{:.1}MB", bytes as f64 / MB)
    } else if bytes >= 1024 {
        format!("{:.0}KB", bytes as f64 / KB)
    } else {
        format!("{bytes}B")
    }
}

pub struct PbrBuddyApp {
    pub project_name: String,
    pub project_path: Option<PathBuf>,
    pub layers: LayerStack,
    pub history: UndoHistory,
    pub channel_params: ChannelParams,
    pub retro_filters: RetroFilterSettings,
    pub viewport: Viewport3DState,
    pub tablet: TabletSettings,
    pub controls: ControlBindings,
    pub theme: ThemeId,
    pub neutral_surround: bool,

    pub palette_library: PaletteLibrary,
    pub palette_ui: PaletteUiState,
    pub pbr_options: PbrGeneratorOptions,
    pub material_channels: ChannelMask,
    pub extended_filters: ExtendedFilterOptions,
    pub brush_options: BrushOptions,
    pub viewport_options: ViewportOptions,
    pub export_options: ExportOptions,
    pub locked_alpha_layer_ids: BTreeSet<u64>,
    pub color_mask_rules: Vec<ColorMaskRule>,
    pub picking_rule_color_idx: Option<usize>,
    pub pbr_rules_ui: PbrRulesUiState,
    pub available_presets: Vec<MaterialPreset>,
    pub last_project_export_dir: Option<PathBuf>,
    pub last_export_target: Option<ExportTargetKind>,
    pub watched_base_image: Option<PathBuf>,
    pub watch_base_image_enabled: bool,
    last_watched_meta: Option<(Option<std::time::SystemTime>, u64)>,
    last_watch_poll_at: Instant,
    pub dialog_runner: DialogRunner,
    pub export_ui: ExportUiState,
    pub dirty_project: bool,
    pub autosave_dir: Option<PathBuf>,
    last_autosave_at: Instant,
    autosave_dirty: bool,
    last_window_title: String,

    pub preferences: Preferences,
    pub preferences_path: Option<PathBuf>,
    pub show_preferences_modal: bool,
    pub preferences_tab: PreferencesSection,
    pub layout_mode: WorkspaceLayoutMode,
    pub tools_panel_dock: PanelDockMode,
    pub inspector_panel_dock: PanelDockMode,
    pub left_dock_width: f32,
    pub right_dock_width: f32,
    last_dock_window_w: f32,
    gl_viewport: GlViewportScene,
    mesh_version: u64,
    maps_version: u64,
    pub native_pixels_per_point: f32,
    last_os_native_ppp: f32,
    last_layout_report: ViewportLayoutReport,
    cpu_3d_rasterize_count: u64,

    pub meshes: Vec<MeshData>,
    pub custom_mesh_name: Option<String>,
    pub cached_maps: PbrMaps,
    composite_cache: CompositeCache,
    pub neural_runtime: crate::neural::NeuralRuntime,
    pub proxy_maps: Option<PbrMaps>,
    dirty_maps: bool,
    dirty_maps_rect: Option<[u32; 4]>,
    dirty_2d_tex: bool,
    dirty_2d_rect: Option<[u32; 4]>,
    dirty_3d_tex: bool,
    dirty_3d_rect: Option<[u32; 4]>,
    dragging_slider: bool,
    pending_full_res_recompute: Option<Instant>,

    tex_2d: Option<TextureHandle>,
    tex_2d_compare: Option<TextureHandle>,
    last_2d_solo: ChannelId,
    last_2d_tex_size: [u32; 2],
    last_2d_was_proxy: bool,
    last_2d_compare_ch: Option<ChannelId>,
    tex_3d: Option<TextureHandle>,
    uv_checker_maps: Option<PbrMaps>,
    alpha_thumbs: Vec<Option<TextureHandle>>,
    alpha_mask_thumbs: Vec<Option<TextureHandle>>,

    pub active_tool: BrushTool,
    pub brush_size: f32,
    pub brush_opacity: f32,
    pub fg_color: [u8; 4],
    pub bg_color: [u8; 4],
    pub paint_material: PaintMaterial,
    pub alphas: Vec<BrushAlpha>,
    pub selected_alpha: usize,
    pub edit_mask: bool,
    pub seamless_paint: bool,
    pub flood_tolerance: u8,
    line_rect_start: Option<[f32; 2]>,
    line_rect_cur: Option<[f32; 2]>,
    line_rect_pressure: f32,
    last_paint_pt: Option<[f32; 2]>,
    last_smoothed_pt: Option<[f32; 2]>,
    last_paint_pressure: f32,
    last_stroke_angle_rad: f32,
    stroke_step_seq: u32,
    stroke_snapshot_pushed: bool,
    last_stroke_end_pt: Option<[f32; 2]>,
    brush_adjust_drag: Option<BrushAdjustDrag>,
    drag_tile_offset_2d: [f32; 2],

    pub selection_2d: Option<SelectionRect>,
    pub clipboard_2d: Option<ClipboardBuffer>,
    selection_drag_start: Option<[i32; 2]>,
    pub clone_source: Option<[f32; 2]>,
    clone_stroke_offset: Option<[f32; 2]>,
    clone_source_snapshot: Option<Vec<u8>>,
    pub clone_picking: bool,

    pub paint_3d_enabled: bool,
    last_paint_3d_screen_pos: Option<[f32; 2]>,
    painting_3d_active: bool,
    pending_screenshot_save: bool,
    captured_screenshot_rgba: Option<(u32, u32, Vec<u8>)>,

    pub show_grid_2d: bool,
    pub show_uv_2d: bool,
    pub zoom_2d: f32,
    pub pan_2d: [f32; 2],
    pub cursor_2d: [i32; 2],

    pub split_ratio: f32,
    pub inspector_tab: InspectorTab,

    pub export_asset_name: String,
    pub export_format: ImageExportFormat,
    pub export_preview_mode: ExportPreviewMode,
    pub godot_res_prefix: String,
    pub resize_target_w: u32,
    pub resize_target_h: u32,
    pub resize_filter: ResizeFilter,

    pub show_controls_modal: bool,
    pub capturing_action: Option<ControlAction>,
    pub show_overview_modal: bool,
    pub help_ui: crate::ui_help::HelpUiState,
    pub hub_ui: crate::ui_hub::HubUiState,
    pub tour: crate::ui_tour::TourState,
    pub tour_rects: crate::ui_tour::TourRects,
    pub show_generator_modal: bool,
    pub generator_opts: crate::generators::ProceduralGenOptions,
    pub generator_as_base_layer: bool,
    pub is_fullscreen: bool,
    pub recent_colors: Vec<[u8; 4]>,
    pub dither_palette_search: String,
    pub pending_discard_action: Option<PendingDiscardAction>,
    allow_close_without_save: bool,
    dragging_compare_split: bool,

    renaming_layer_idx: Option<usize>,
    rename_layer_buf: String,
    last_selected_layer_idx: usize,
    pending_dock_sync: bool,
    opacity_drag_pushed: bool,
    filter_drag_pushed: bool,
    style_applied_theme: Option<ThemeId>,
    style_applied_compact: Option<bool>,
    style_applied_text_scale: Option<f32>,

    last_raw_pressure: f32,
    rmb_held_3d: bool,
    orbit_cursor_locked: bool,
    painting_3d_uses_2d_bridge: bool,
    last_3d_render_size: [u32; 2],
    pub last_mesh_warnings: Vec<String>,
    pub status_hint: String,
    pub perf_stats: PerfStats,
}

impl Default for PbrBuddyApp {
    fn default() -> Self {
        Self::new_for_test()
    }
}

impl PbrBuddyApp {
    pub fn resolve_autosave_dir(
        appdata: Option<&std::ffi::OsStr>,
        xdg_data: Option<&std::ffi::OsStr>,
        home: Option<&std::ffi::OsStr>,
        exe_dir: Option<&Path>,
    ) -> PathBuf {
        if let Some(appdata) = appdata.filter(|s| !s.is_empty()) {
            return PathBuf::from(appdata).join("PBRBuddy").join("autosave");
        }
        if let Some(xdg) = xdg_data.filter(|s| !s.is_empty()) {
            return PathBuf::from(xdg).join("PBRBuddy").join("autosave");
        }
        if let Some(home) = home.filter(|s| !s.is_empty()) {
            return PathBuf::from(home)
                .join(".local")
                .join("share")
                .join("PBRBuddy")
                .join("autosave");
        }
        if let Some(dir) = exe_dir.filter(|p| !p.as_os_str().is_empty()) {
            return dir.join("autosave");
        }
        PathBuf::from("autosave")
    }

    pub fn default_autosave_dir() -> PathBuf {
        let exe = std::env::current_exe().ok();
        let exe_dir = exe.as_deref().and_then(|p| p.parent());
        Self::resolve_autosave_dir(
            std::env::var_os("APPDATA").as_deref(),
            std::env::var_os("XDG_DATA_HOME").as_deref(),
            std::env::var_os("HOME").as_deref(),
            exe_dir,
        )
    }

    /// Deterministic headless-safe constructor for tests and startup initialization.
    pub fn new_for_test() -> Self {
        let size = 128u32;
        let sample = generate_sample_crate_texture(size, size);
        let mut layers = LayerStack::new_with_base(size, size, "crate_base.png", sample);
        layers.add_paint_layer("Paint Layer 1", ChannelMask::all());

        let channel_params = ChannelParams::default();
        let pbr_options = PbrGeneratorOptions::default();
        let material_channels = ChannelMask::all();
        let mut composite_cache = CompositeCache::new();
        let mut cached_maps = PbrMaps::neutral(0, 0);
        layers.composite_with_cache_with_rules_into(
            &channel_params,
            &pbr_options,
            &material_channels,
            &[],
            &mut composite_cache,
            &mut cached_maps,
        );
        let alphas = bundled_alphas();
        let alpha_thumbs = vec![None; alphas.len()];
        let alpha_mask_thumbs = vec![None; alphas.len()];
        let meshes = vec![create_primitive(MeshPrimitive::Cube)];
        let fg_color = [0xC4, 0x7A, 0x3A, 255];
        let prefs = Preferences::default();
        let export_ui = ExportUiState::new(prefs.export.last_export_dir.as_deref());
        let last_project_export_dir = prefs.export.last_export_dir.clone();
        let available_presets = Self::load_all_presets();

        Self {
            project_name: "rust_crate_retro".to_string(),
            project_path: None,
            layers,
            history: UndoHistory::new(prefs.painting.undo_max_steps),
            channel_params,
            retro_filters: RetroFilterSettings::default(),
            viewport: Viewport3DState::default(),
            tablet: prefs.painting.tablet.clone(),
            controls: prefs.controls.clone(),
            theme: prefs.ui.theme,
            neutral_surround: prefs.ui.neutral_surround,

            palette_library: PaletteLibrary::default(),
            palette_ui: PaletteUiState::default(),
            pbr_options,
            material_channels,
            extended_filters: ExtendedFilterOptions::default(),
            brush_options: BrushOptions::default(),
            viewport_options: ViewportOptions::default(),
            export_options: ExportOptions::default(),
            locked_alpha_layer_ids: BTreeSet::new(),
            color_mask_rules: Vec::new(),
            picking_rule_color_idx: None,
            pbr_rules_ui: PbrRulesUiState::default(),
            available_presets,
            last_project_export_dir,
            last_export_target: None,
            watched_base_image: None,
            watch_base_image_enabled: false,
            last_watched_meta: None,
            last_watch_poll_at: Instant::now(),
            dialog_runner: DialogRunner::new(),
            export_ui,
            dirty_project: false,
            autosave_dir: None,
            last_autosave_at: Instant::now(),
            autosave_dirty: false,
            last_window_title: String::new(),

            layout_mode: prefs.general.layout_mode,
            tools_panel_dock: prefs.general.tools_panel_dock,
            inspector_panel_dock: prefs.general.inspector_panel_dock,
            left_dock_width: prefs.general.left_dock_width,
            right_dock_width: prefs.general.right_dock_width,
            last_dock_window_w: 0.0,
            gl_viewport: GlViewportScene::new(),
            mesh_version: 1,
            maps_version: 1,
            native_pixels_per_point: 1.0,
            last_os_native_ppp: 0.0,
            last_layout_report: ViewportLayoutReport::default(),
            cpu_3d_rasterize_count: 0,

            meshes,
            custom_mesh_name: None,
            cached_maps,
            composite_cache,
            neural_runtime: crate::neural::NeuralRuntime::new(),
            proxy_maps: None,
            dirty_maps: false,
            dirty_maps_rect: None,
            dirty_2d_tex: true,
            dirty_2d_rect: None,
            dirty_3d_tex: true,
            dirty_3d_rect: None,
            dragging_slider: false,
            pending_full_res_recompute: None,

            tex_2d: None,
            tex_2d_compare: None,
            last_2d_solo: ChannelId::Final,
            last_2d_tex_size: [size, size],
            last_2d_was_proxy: false,
            last_2d_compare_ch: None,
            tex_3d: None,
            uv_checker_maps: None,
            alpha_thumbs,
            alpha_mask_thumbs,

            active_tool: BrushTool::PixelHard,
            brush_size: prefs.painting.default_brush_size,
            brush_opacity: prefs.painting.default_brush_opacity,
            fg_color,
            bg_color: [0x3A, 0x42, 0x34, 255],
            paint_material: PaintMaterial {
                color: fg_color,
                ..PaintMaterial::default()
            },
            alphas,
            selected_alpha: 0,
            edit_mask: false,
            seamless_paint: prefs.general.default_seamless,
            flood_tolerance: prefs.painting.flood_tolerance,
            line_rect_start: None,
            line_rect_cur: None,
            line_rect_pressure: 1.0,
            last_paint_pt: None,
            last_smoothed_pt: None,
            last_paint_pressure: 1.0,
            last_stroke_angle_rad: 0.0,
            stroke_step_seq: 0,
            stroke_snapshot_pushed: false,
            last_stroke_end_pt: None,
            brush_adjust_drag: None,
            drag_tile_offset_2d: [0.0, 0.0],

            selection_2d: None,
            clipboard_2d: None,
            selection_drag_start: None,
            clone_source: None,
            clone_stroke_offset: None,
            clone_source_snapshot: None,
            clone_picking: false,

            paint_3d_enabled: false,
            last_paint_3d_screen_pos: None,
            painting_3d_active: false,
            pending_screenshot_save: false,
            captured_screenshot_rgba: None,

            show_grid_2d: prefs.painting.show_grid_2d,
            show_uv_2d: false,
            zoom_2d: 1.0,
            pan_2d: [0.0, 0.0],
            cursor_2d: [64, 64],

            split_ratio: prefs.general.default_split_ratio,
            inspector_tab: InspectorTab::PbrGen,

            export_asset_name: prefs.export.default_asset_name.clone(),
            export_format: prefs.export.default_format.into(),
            export_preview_mode: ExportPreviewMode::Blender,
            godot_res_prefix: prefs.export.default_godot_prefix.clone(),
            resize_target_w: size,
            resize_target_h: size,
            resize_filter: prefs.export.default_resize_filter,

            preferences: prefs,
            preferences_path: None,
            show_preferences_modal: false,
            preferences_tab: PreferencesSection::General,
            show_controls_modal: false,
            capturing_action: None,
            show_overview_modal: false,
            help_ui: Default::default(),
            hub_ui: Default::default(),
            tour: Default::default(),
            tour_rects: Default::default(),
            show_generator_modal: false,
            generator_opts: crate::generators::ProceduralGenOptions::default(),
            generator_as_base_layer: true,
            is_fullscreen: false,
            recent_colors: vec![fg_color, [0x3A, 0x42, 0x34, 255]],
            dither_palette_search: String::new(),
            pending_discard_action: None,
            allow_close_without_save: false,
            dragging_compare_split: false,

            renaming_layer_idx: None,
            rename_layer_buf: String::new(),
            last_selected_layer_idx: 1,
            pending_dock_sync: false,
            opacity_drag_pushed: false,
            filter_drag_pushed: false,
            style_applied_theme: None,
            style_applied_compact: None,
            style_applied_text_scale: None,

            last_raw_pressure: 1.0,
            rmb_held_3d: false,
            orbit_cursor_locked: false,
            painting_3d_uses_2d_bridge: false,
            last_3d_render_size: [360, 320],
            last_mesh_warnings: Vec::new(),
            status_hint: "Ready — Paint on the 2D canvas or tweak PBR Gen sliders for live updates."
                .to_string(),
            perf_stats: PerfStats::default(),
        }
    }

    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        Self::new_with_startup_file(cc, None)
    }

    pub fn new_with_startup_file(
        cc: &eframe::CreationContext<'_>,
        startup_file: Option<PathBuf>,
    ) -> Self {
        let mut app = Self::new_for_test();
        let os_ppp = cc
            .egui_ctx
            .native_pixels_per_point()
            .unwrap_or_else(|| cc.egui_ctx.pixels_per_point());
        if os_ppp.is_finite() && os_ppp > 0.0 {
            app.native_pixels_per_point = os_ppp;
            app.last_os_native_ppp = os_ppp;
        }

        let prefs = Preferences::load_or_default_migrating(
            &Preferences::default_config_path(),
            &ControlBindings::default_config_path(),
        );
        let (cw, ch) = prefs.general.default_canvas_size;
        if (cw, ch) != (128, 128) {
            let sample = generate_sample_crate_texture(cw, ch);
            let mut stack = LayerStack::new_with_base(cw, ch, "crate_base.png", sample);
            stack.add_paint_layer("Paint Layer 1", ChannelMask::all());
            app.layers = stack;
            app.resize_target_w = cw;
            app.resize_target_h = ch;
            app.cursor_2d = [(cw / 2) as i32, (ch / 2) as i32];
            app.last_selected_layer_idx = app.layers.selected_index;
            app.mark_maps_dirty();
        }
        app.preferences_path = Some(Preferences::default_config_path());
        app.autosave_dir = Some(Self::default_autosave_dir());
        app.apply_preferences(prefs, Some(&cc.egui_ctx));
        let has_startup_file = startup_file.is_some();
        if let Some(path) = startup_file {
            app.open_startup_path(&path, Some(&cc.egui_ctx));
        }
        app.recompute_maps_full_now();

        if !app.preferences.general.tour_seen {
            app.preferences.general.tour_seen = true;
            app.persist_preferences_if_configured();
            app.start_tour();
        } else if !has_startup_file {
            app.hub_ui.open = true;
        }

        #[cfg(windows)]
        win_pointer::try_install_hook();
        app
    }

    /// Opens a `.pbrb` project, base texture image, or 3D model passed on the command line
    /// (e.g. from Windows file association or drag-onto-exe).
    /// Opens or imports any supported file dropped onto the PBRBuddy window
    /// (`.pbrb` project, `.png`/`.jpg`/`.bmp` texture, `.obj`/`.glb`/`.gltf` mesh, `.gpl`/`.hex`/`.pal` palette).
    pub fn import_dropped_path(
        &mut self,
        path: &Path,
        ctx: Option<&egui::Context>,
    ) -> Result<String, String> {
        if !path.is_file() {
            return Err(format!("Dropped path is not a file: '{}'", path.display()));
        }
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        match ext.as_str() {
            "pbrb" => {
                self.load_project_from_path(path, ctx)?;
                Ok(self.status_hint.clone())
            }
            "png" | "jpg" | "jpeg" | "bmp" => {
                self.import_base_texture_from_path(path, false)?;
                Ok(self.status_hint.clone())
            }
            "obj" | "glb" | "gltf" => {
                self.import_model_from_path(path)?;
                Ok(self.status_hint.clone())
            }
            "gpl" | "hex" | "pal" => {
                let pal = crate::palette::import_palette_from_path(path)?;
                let name = pal.name.clone();
                let count = pal.colors.len();
                let id = self.palette_library.add_imported_palette(pal);
                self.palette_library.select_palette(&id);
                self.palette_ui.selected_swatch = None;
                self.palette_ui.rename_active = false;
                self.mark_project_dirty();
                if self.extended_filters.use_active_palette_for_dither
                    || self.extended_filters.dither_palette_id.is_some()
                {
                    self.sync_dither_palette_from_library();
                    self.mark_maps_dirty();
                }
                let msg = format!("Imported palette '{name}' ({count} colors).");
                self.status_hint = msg.clone();
                Ok(msg)
            }
            _ => Err(format!("Unsupported dropped file type '.{ext}'")),
        }
    }

    pub fn open_startup_path(&mut self, path: &Path, ctx: Option<&egui::Context>) {
        if !path.is_file() {
            self.status_hint = format!("Startup file not found: '{}'.", path.display());
            return;
        }
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let res = match ext.as_str() {
            "pbrb" => self.load_project_from_path(path, ctx),
            "png" | "jpg" | "jpeg" | "bmp" => self.import_base_texture_from_path(path, false),
            "obj" | "glb" | "gltf" => self.import_model_from_path(path),
            _ => Err(format!("Unsupported startup file type '.{ext}'")),
        };
        if let Err(err) = res {
            self.status_hint = format!("Startup open failed: {err}");
        }
    }

    pub fn toggle_fullscreen(&mut self, ctx: &egui::Context) {
        self.is_fullscreen = !self.is_fullscreen;
        ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(self.is_fullscreen));
        self.status_hint = if self.is_fullscreen {
            "Fullscreen enabled (F11 to exit).".to_string()
        } else {
            "Windowed mode restored.".to_string()
        };
    }

    pub fn open_help_topic(&mut self, topic: crate::ui_help::HelpTopic) {
        self.help_ui.active_topic = topic;
        let doc_id = match topic {
            crate::ui_help::HelpTopic::QuickStart => "quick_start",
            crate::ui_help::HelpTopic::PbrAndRules => "channel_height",
            crate::ui_help::HelpTopic::PaintingAndSeamless => "tool_brushes",
            crate::ui_help::HelpTopic::RetroAndPalettes => "filter_pixelizer_posterize",
            crate::ui_help::HelpTopic::Viewport3D => "viewport_3d_pom",
            crate::ui_help::HelpTopic::Exporting => "export_godot_blender_glb",
            crate::ui_help::HelpTopic::Shortcuts => "shortcuts_reference",
            crate::ui_help::HelpTopic::About => "themes_and_preferences",
        };
        self.help_ui.open_doc(doc_id);
        self.show_overview_modal = true;
    }

    pub fn open_doc_entry(&mut self, doc_id: &'static str) {
        self.help_ui.open_doc(doc_id);
        self.show_overview_modal = true;
    }

    /// Applies all six sections of `prefs` live to application state and optionally updates `egui::Context`.
    pub fn apply_preferences(&mut self, mut prefs: Preferences, ctx: Option<&egui::Context>) {
        prefs.sanitize_finite();

        self.theme = prefs.ui.theme;
        self.neutral_surround = prefs.ui.neutral_surround;
        self.layout_mode = prefs.general.layout_mode;
        self.tools_panel_dock = prefs.general.tools_panel_dock;
        self.inspector_panel_dock = prefs.general.inspector_panel_dock;
        self.left_dock_width = prefs.general.left_dock_width;
        self.right_dock_width = prefs.general.right_dock_width;
        self.split_ratio = prefs.general.default_split_ratio;

        let seamless_changed = self.seamless_paint != prefs.general.default_seamless
            || self.channel_params.seamless != prefs.general.default_seamless;
        self.seamless_paint = prefs.general.default_seamless;
        self.channel_params.seamless = prefs.general.default_seamless;

        self.viewport.nearest_filter = prefs.viewport.default_nearest_filter;
        self.viewport.camera.projection = prefs.viewport.default_projection;
        self.viewport.camera.fov_deg = prefs.viewport.default_fov_deg;
        self.viewport.apply_light_preset(prefs.viewport.default_light_preset);
        self.viewport.show_wireframe = prefs.viewport.default_wireframe;
        self.viewport.camera.fly_speed = prefs.viewport.default_fly_speed;

        self.tablet = prefs.painting.tablet.clone();
        self.brush_size = prefs.painting.default_brush_size;
        self.brush_opacity = prefs.painting.default_brush_opacity;
        self.flood_tolerance = prefs.painting.flood_tolerance;
        self.history.set_max_steps(prefs.painting.undo_max_steps);
        self.show_grid_2d = prefs.painting.show_grid_2d;

        self.controls = prefs.controls.clone();

        self.export_format = prefs.export.default_format.into();
        self.godot_res_prefix = prefs.export.default_godot_prefix.clone();
        self.export_asset_name = prefs.export.default_asset_name.clone();
        self.resize_filter = prefs.export.default_resize_filter;
        if let Some(ref dir) = prefs.export.last_export_dir {
            if !dir.as_os_str().is_empty() && self.export_ui.export_dir.trim().is_empty() {
                self.export_ui.set_export_dir(dir);
            }
        }

        self.neural_runtime.set_custom_model_path(
            crate::neural::NeuralModelKind::Height,
            prefs.general.custom_height_onnx_path.clone(),
        );
        self.neural_runtime.set_custom_model_path(
            crate::neural::NeuralModelKind::Normal,
            prefs.general.custom_normal_onnx_path.clone(),
        );
        self.composite_cache.invalidate();
        self.preferences = prefs;
        self.pending_dock_sync = true;
        self.dirty_2d_tex = true;
        self.dirty_2d_rect = None;
        self.dirty_3d_tex = true;
        self.dirty_3d_rect = None;
        if seamless_changed {
            self.mark_maps_dirty();
        }

        if let Some(ctx) = ctx {
            Self::clear_dock_panel_state(ctx);
            self.pending_dock_sync = false;
            self.apply_ui_scale_if_needed(ctx);
            self.sync_vgui_style(ctx);
        }
    }

    fn sync_vgui_style(&mut self, ctx: &egui::Context) {
        let text_scale = self.preferences.ui.text_scale;
        apply_vgui_style_with_text_scale(
            ctx,
            self.theme,
            self.preferences.ui.compact_mode,
            text_scale,
        );
        self.style_applied_theme = Some(self.theme);
        self.style_applied_compact = Some(self.preferences.ui.compact_mode);
        self.style_applied_text_scale = Some(text_scale);
    }

    fn clear_dock_panel_state(ctx: &egui::Context) {
        ctx.data_mut(|d| {
            for id in [
                "left_dock",
                "right_dock",
                "tools_dock_right",
                "inspector_dock_left",
            ] {
                d.remove::<egui::panel::PanelState>(egui::Id::new(id));
            }
        });
    }

    pub fn set_tools_panel_dock(&mut self, mode: PanelDockMode) {
        if self.tools_panel_dock != mode {
            self.tools_panel_dock = mode;
            self.pending_dock_sync = true;
            if self.preferences.general.remember_layout {
                self.preferences.general.tools_panel_dock = mode;
                self.persist_preferences_if_configured();
            }
            self.status_hint = format!("Tools panel dock set to {mode:?}.");
        }
    }

    pub fn set_inspector_panel_dock(&mut self, mode: PanelDockMode) {
        if self.inspector_panel_dock != mode {
            self.inspector_panel_dock = mode;
            self.pending_dock_sync = true;
            if self.preferences.general.remember_layout {
                self.preferences.general.inspector_panel_dock = mode;
                self.persist_preferences_if_configured();
            }
            self.status_hint = format!("Inspector panel dock set to {mode:?}.");
        }
    }

    pub fn swap_side_panels(&mut self) {
        std::mem::swap(&mut self.tools_panel_dock, &mut self.inspector_panel_dock);
        self.pending_dock_sync = true;
        if self.preferences.general.remember_layout {
            self.preferences.general.tools_panel_dock = self.tools_panel_dock;
            self.preferences.general.inspector_panel_dock = self.inspector_panel_dock;
            self.persist_preferences_if_configured();
        }
        self.status_hint = "Swapped side panel dock positions.".to_string();
    }

    pub fn reset_dock_layout(&mut self) {
        self.tools_panel_dock = PanelDockMode::DockLeft;
        self.inspector_panel_dock = PanelDockMode::DockRight;
        self.left_dock_width = 220.0;
        self.right_dock_width = 336.0;
        self.pending_dock_sync = true;
        if self.preferences.general.remember_layout {
            self.preferences.general.tools_panel_dock = self.tools_panel_dock;
            self.preferences.general.inspector_panel_dock = self.inspector_panel_dock;
            self.preferences.general.left_dock_width = self.left_dock_width;
            self.preferences.general.right_dock_width = self.right_dock_width;
            self.persist_preferences_if_configured();
        }
        self.status_hint = "Side panel docks and widths reset to defaults.".to_string();
    }

    fn apply_ui_scale_if_needed(&mut self, ctx: &egui::Context) {
        if let Some(os_ppp) = ctx.native_pixels_per_point() {
            if os_ppp.is_finite()
                && os_ppp > 0.0
                && (os_ppp - self.last_os_native_ppp).abs() > 1e-3
            {
                self.native_pixels_per_point = os_ppp;
                self.last_os_native_ppp = os_ppp;
            }
        } else if self.last_os_native_ppp == 0.0 {
            let ctx_ppp = ctx.pixels_per_point();
            if (self.native_pixels_per_point - 1.0).abs() <= 1e-6
                && ctx_ppp.is_finite()
                && ctx_ppp > 0.0
            {
                self.native_pixels_per_point = ctx_ppp;
            }
            self.last_os_native_ppp = self.native_pixels_per_point;
        }

        let target_ppp = effective_ui_scale(
            self.preferences.ui.scale_mode,
            self.preferences.ui.manual_scale,
            self.native_pixels_per_point,
        );
        if (target_ppp - ctx.pixels_per_point()).abs() > 1e-3 {
            ctx.set_pixels_per_point(target_ppp);
        }
    }

    pub fn set_preferences_path_for_test(&mut self, path: Option<PathBuf>) {
        self.preferences_path = path;
    }

    /// Starts the guided tour (Help > Take the Tour, and automatically on first launch).
    /// Restores a split layout with both side panels visible so every step has a target.
    pub fn start_tour(&mut self) {
        if self.layout_mode != WorkspaceLayoutMode::SplitHorizontal {
            self.set_layout_mode(WorkspaceLayoutMode::SplitHorizontal);
        }
        if self.tools_panel_dock != PanelDockMode::DockLeft {
            self.set_tools_panel_dock(PanelDockMode::DockLeft);
        }
        if self.inspector_panel_dock != PanelDockMode::DockRight {
            self.set_inspector_panel_dock(PanelDockMode::DockRight);
        }
        self.show_overview_modal = false;
        self.tour.start();
    }

    fn render_tour_overlay(&mut self, ctx: &egui::Context, pal: &ThemePalette) {
        if !self.tour.active {
            return;
        }
        self.tour_rects.pane_3d = self.last_layout_report.pane_3d_rect;
        self.tour_rects.pane_2d = self.last_layout_report.pane_2d_rect;
        crate::ui_tour::render_tour(ctx, &mut self.tour, &self.tour_rects, pal);
        if let Some(action) = self.tour.take_action() {
            self.inspector_tab = match action {
                crate::ui_tour::TourAction::InspectorPbrGen => InspectorTab::PbrGen,
                crate::ui_tour::TourAction::InspectorLayers => InspectorTab::Layers,
                crate::ui_tour::TourAction::InspectorRetro => InspectorTab::RetroFilter,
                crate::ui_tour::TourAction::InspectorExport => InspectorTab::Export,
            };
        }
    }

    fn persist_preferences_if_configured(&self) {
        if let Some(ref path) = self.preferences_path {
            let _ = self.preferences.save_to_file(path);
        }
    }

    pub fn save_preferences_to(&self, path: &Path) -> Result<(), String> {
        self.preferences.save_to_file(path)
    }

    pub fn load_preferences_from(
        &mut self,
        path: &Path,
        ctx: Option<&egui::Context>,
    ) -> Result<(), String> {
        let prefs = Preferences::load_from_file(path)?;
        self.apply_preferences(prefs, ctx);
        Ok(())
    }

    /// Runs a full UI update pass in a headless `egui::Context`, updating `last_layout_report`
    /// and returning all emitted `egui::Shape`s.
    pub fn render_frame_for_test(&mut self, ctx: &egui::Context) -> Vec<egui::Shape> {
        self.render_frame_with_input_for_test(ctx, egui::RawInput::default())
    }

    /// Runs a full UI update pass with a custom `egui::RawInput` in a headless `egui::Context`.
    pub fn render_frame_with_input_for_test(
        &mut self,
        ctx: &egui::Context,
        raw: egui::RawInput,
    ) -> Vec<egui::Shape> {
        let full = ctx.run(raw, |ctx| {
            self.update_ui(ctx);
        });
        full.shapes.into_iter().map(|cs| cs.shape).collect()
    }

    pub fn last_layout_report(&self) -> &ViewportLayoutReport {
        &self.last_layout_report
    }

    pub fn uses_hardware_3d_path(&self) -> bool {
        self.preferences.viewport.hardware_acceleration && self.gl_viewport.is_gl_active()
    }

    pub fn cpu_3d_rasterize_count(&self) -> u64 {
        self.cpu_3d_rasterize_count
    }

    fn effective_3d_bg_rgb(&self) -> [u8; 3] {
        if self.viewport.env_preset == EnvironmentPreset::GodotDefaultSky {
            let surround = viewport_surround_color(self.theme, self.neutral_surround);
            [surround.r(), surround.g(), surround.b()]
        } else {
            self.viewport.env_preset.spec().default_bg_rgb
        }
    }

    pub fn gl_draw_params(&self) -> GlDrawParams {
        let metrics = if self.last_layout_report.well_3d_rect.width() > 0.0
            && self.last_layout_report.well_3d_rect.height() > 0.0
        {
            self.last_layout_report.viewport_3d_metrics
        } else {
            self.gl_viewport
                .last_metrics()
                .unwrap_or(self.last_layout_report.viewport_3d_metrics)
        };
        let bg = self.effective_3d_bg_rgb();
        build_gl_draw_params_ex(&self.meshes, &self.viewport, &self.viewport_options, metrics, bg)
    }

    pub fn mesh_version(&self) -> u64 {
        self.mesh_version
    }

    pub fn maps_version(&self) -> u64 {
        self.maps_version
    }

    pub fn set_theme(&mut self, theme: ThemeId) {
        self.theme = theme;
        self.preferences.ui.theme = theme;
        self.dirty_3d_tex = true;
        self.persist_preferences_if_configured();
        self.status_hint = format!("Theme switched to {}.", theme_label(theme));
    }

    pub fn set_solo(&mut self, solo: ChannelId) {
        self.viewport.solo = solo;
        self.dirty_2d_tex = true;
        self.dirty_2d_rect = None;
        self.dirty_3d_tex = true;
        self.dirty_3d_rect = None;
        self.status_hint = format!("Solo channel: {}", solo_label(solo));
    }

    pub fn set_fg_color(&mut self, rgba: [u8; 4]) {
        self.fg_color = rgba;
        self.paint_material.color = rgba;
        self.recent_colors
            .retain(|c| c[0] != rgba[0] || c[1] != rgba[1] || c[2] != rgba[2]);
        self.recent_colors.insert(0, rgba);
        self.recent_colors.truncate(8);
    }

    pub fn swap_fg_bg(&mut self) {
        let old = self.fg_color;
        self.set_fg_color(self.bg_color);
        self.bg_color = old;
        self.status_hint = "Swapped FG/BG colors.".to_string();
    }

    pub fn is_selected_layer_alpha_locked(&self) -> bool {
        self.layers
            .selected_layer()
            .is_some_and(|l| self.locked_alpha_layer_ids.contains(&l.id))
    }

    pub fn set_layer_alpha_locked(&mut self, layer_id: u64, locked: bool) {
        if locked {
            self.locked_alpha_layer_ids.insert(layer_id);
        } else {
            self.locked_alpha_layer_ids.remove(&layer_id);
        }
        self.mark_project_dirty();
    }

    pub fn set_autosave_dir_for_test(&mut self, dir: Option<PathBuf>) {
        self.autosave_dir = dir;
    }

    pub fn dirty_upload_rects_for_test(&self) -> (Option<[u32; 4]>, Option<[u32; 4]>) {
        (self.dirty_2d_rect, self.dirty_3d_rect)
    }

    fn mark_project_dirty(&mut self) {
        self.dirty_project = true;
        self.autosave_dirty = true;
    }

    #[inline]
    fn union_opt_rect(a: Option<[u32; 4]>, b: [u32; 4]) -> Option<[u32; 4]> {
        if b[2] == 0 || b[3] == 0 {
            return a;
        }
        match a {
            None => Some(b),
            Some(ra) if ra[2] == 0 || ra[3] == 0 => Some(b),
            Some(ra) => {
                let x0 = ra[0].min(b[0]);
                let y0 = ra[1].min(b[1]);
                let x1 = ra[0].saturating_add(ra[2]).max(b[0].saturating_add(b[2]));
                let y1 = ra[1].saturating_add(ra[3]).max(b[1].saturating_add(b[3]));
                Some([x0, y0, x1 - x0, y1 - y0])
            }
        }
    }

    pub fn mark_maps_dirty(&mut self) {
        self.dirty_maps = true;
        self.dirty_maps_rect = None;
        self.dirty_2d_tex = true;
        self.dirty_2d_rect = None;
        self.dirty_3d_tex = true;
        self.dirty_3d_rect = None;
    }

    pub fn mark_maps_dirty_rect(&mut self, rect: [u32; 4]) {
        if rect[2] == 0 || rect[3] == 0 {
            return;
        }
        if !self.dirty_maps {
            self.dirty_maps = true;
            self.dirty_maps_rect = Some(rect);
        } else if let Some(prev) = self.dirty_maps_rect {
            self.dirty_maps_rect = Self::union_opt_rect(Some(prev), rect);
        }
        if !self.dirty_2d_tex {
            self.dirty_2d_tex = true;
            self.dirty_2d_rect = Some(rect);
        } else if let Some(prev) = self.dirty_2d_rect {
            self.dirty_2d_rect = Self::union_opt_rect(Some(prev), rect);
        }
        if !self.dirty_3d_tex {
            self.dirty_3d_tex = true;
            self.dirty_3d_rect = Some(rect);
        } else if let Some(prev) = self.dirty_3d_rect {
            self.dirty_3d_rect = Self::union_opt_rect(Some(prev), rect);
        }
    }

    fn sync_selection_after_layer_change(&mut self) {
        if !self.layers.layers.is_empty()
            && self.layers.selected_index >= self.layers.layers.len()
        {
            self.layers.selected_index = self.layers.layers.len() - 1;
        }
        if self.layers.selected_index != self.last_selected_layer_idx {
            self.renaming_layer_idx = None;
            self.last_selected_layer_idx = self.layers.selected_index;
        }
        let has_mask = self
            .layers
            .selected_layer()
            .is_some_and(|l| l.mask.is_some());
        if !has_mask {
            self.edit_mask = false;
        }
        if let Some(sel) = self.layers.selected_layer() {
            if sel.kind == LayerKind::Fill {
                self.paint_material = sel.material.clone();
                self.fg_color = sel.material.color;
            }
        }
        if let Some(r_idx) = self.renaming_layer_idx {
            if r_idx >= self.layers.layers.len() {
                self.renaming_layer_idx = None;
            }
        }
        let valid_ids: BTreeSet<u64> = self.layers.layers.iter().map(|l| l.id).collect();
        self.locked_alpha_layer_ids.retain(|id| valid_ids.contains(id));
    }

    fn retro_filters_active(&self) -> bool {
        self.retro_filters.pixelizer_enabled
            || self.retro_filters.dither_enabled
            || self.retro_filters.uv_dilation_enabled
    }

    fn extended_filters_active(&self) -> bool {
        let e = &self.extended_filters;
        e.tileable_enabled
            || e.hsl_enabled
            || e.levels_enabled
            || (e.blur_enabled && e.blur_radius > 0)
            || (e.sharpen_enabled && e.sharpen_amount > 0.0)
            || (e.emboss_enabled && e.emboss_strength > 0.0)
            || (e.noise_enabled && e.noise_amount > 0.0)
    }

    pub fn resolve_dither_palette_colors(&self) -> Option<Vec<[u8; 3]>> {
        if self.extended_filters.use_active_palette_for_dither {
            Some(self.palette_library.active_palette().colors.clone())
        } else if let Some(ref id) = self.extended_filters.dither_palette_id {
            self.palette_library
                .palette_by_id(id)
                .map(|p| p.colors.clone())
        } else {
            None
        }
    }

    pub fn sync_dither_palette_from_library(&mut self) {
        if self.extended_filters.use_active_palette_for_dither {
            let colors = self.palette_library.active_palette().colors.clone();
            self.retro_filters.palette = PalettePreset::Custom(colors);
        } else if let Some(ref id) = self.extended_filters.dither_palette_id.clone() {
            if let Some(pal) = self.palette_library.palette_by_id(id) {
                self.retro_filters.palette = PalettePreset::Custom(pal.colors.clone());
            } else {
                self.extended_filters.dither_palette_id = None;
                self.retro_filters.palette = PalettePreset::Hl1;
            }
        }
    }

    fn preserve_non_diffuse_under_global_filters(&self) -> bool {
        self.layers.should_preserve_non_diffuse_under_global_filters()
    }

    fn apply_global_filters_to_maps(&mut self, maps: &mut PbrMaps) {
        let ext_active = self.extended_filters_active();
        let retro_active = self.retro_filters_active();
        if !ext_active && !retro_active {
            return;
        }
        let mut diff = maps.diffuse.clone();
        if ext_active {
            diff = apply_extended_filters(
                &diff,
                maps.width,
                maps.height,
                &self.extended_filters,
                self.seamless_paint,
            );
        }
        if retro_active {
            let mut flt = self.retro_filters.clone();
            flt.target_size = None;
            flt.seamless_wrap = self.seamless_paint;
            if let Some(colors) = self.resolve_dither_palette_colors() {
                flt.palette = PalettePreset::Custom(colors);
            }
            if flt.dither_enabled && flt.dither_channels != ChannelMask::all() {
                let has_pre_or_post_diff_filters =
                    ext_active || flt.pixelizer_enabled || flt.uv_dilation_enabled;
                let base_diff = if flt.pixelizer_enabled || flt.uv_dilation_enabled {
                    let mut base_flt = flt.clone();
                    base_flt.dither_enabled = false;
                    let (d, fw, fh) = apply_retro_filters(&diff, maps.width, maps.height, &base_flt);
                    if fw == maps.width && fh == maps.height && d.len() == maps.diffuse.len() {
                        d
                    } else {
                        diff.clone()
                    }
                } else {
                    diff.clone()
                };
                let dithered_diff = if flt.dither_channels.any_enabled() {
                    let (d, fw, fh) = apply_retro_filters(&diff, maps.width, maps.height, &flt);
                    if fw == maps.width && fh == maps.height && d.len() == maps.diffuse.len() {
                        d
                    } else {
                        base_diff.clone()
                    }
                } else {
                    base_diff.clone()
                };
                if self.preserve_non_diffuse_under_global_filters() {
                    maps.diffuse = if flt.dither_channels.diffuse {
                        dithered_diff
                    } else {
                        base_diff
                    };
                    apply_channel_mask_neutral(maps, &self.material_channels);
                } else {
                    if has_pre_or_post_diff_filters {
                        derive_pbr_maps_with_context_into(
                            &base_diff,
                            maps.width,
                            maps.height,
                            &self.channel_params,
                            &self.pbr_options,
                            &self.material_channels,
                            &self.color_mask_rules,
                            Some(&mut self.neural_runtime),
                            maps,
                        );
                    }
                    if flt.dither_channels.any_enabled() {
                        let mut dithered_maps = PbrMaps::neutral(maps.width, maps.height);
                        derive_pbr_maps_with_context_into(
                            &dithered_diff,
                            maps.width,
                            maps.height,
                            &self.channel_params,
                            &self.pbr_options,
                            &self.material_channels,
                            &self.color_mask_rules,
                            Some(&mut self.neural_runtime),
                            &mut dithered_maps,
                        );
                        maps.copy_selected_channels_from(&dithered_maps, &flt.dither_channels);
                    }
                }
                return;
            }
            let (filtered_diff, fw, fh) =
                apply_retro_filters(&diff, maps.width, maps.height, &flt);
            if fw == maps.width && fh == maps.height && filtered_diff.len() == maps.diffuse.len() {
                diff = filtered_diff;
            }
        }
        if diff.len() == maps.diffuse.len() {
            if self.preserve_non_diffuse_under_global_filters() {
                maps.diffuse = diff;
                apply_channel_mask_neutral(maps, &self.material_channels);
            } else {
                derive_pbr_maps_with_context_into(
                    &diff,
                    maps.width,
                    maps.height,
                    &self.channel_params,
                    &self.pbr_options,
                    &self.material_channels,
                    &self.color_mask_rules,
                    Some(&mut self.neural_runtime),
                    maps,
                );
            }
        }
    }

    fn compute_proxy_maps(&mut self) -> PbrMaps {
        let w = self.layers.width.max(1);
        let h = self.layers.height.max(1);
        let max_dim = 1024u32;
        let (pw, ph) = if w >= h {
            let dw = max_dim.min(w);
            let dh = ((h as u64 * dw as u64) / w as u64).max(1) as u32;
            (dw, dh)
        } else {
            let dh = max_dim.min(h);
            let dw = ((w as u64 * dh as u64) / h as u64).max(1) as u32;
            (dw, dh)
        };
        let mut proxy_layers = Vec::with_capacity(self.layers.layers.len());
        for l in &self.layers.layers {
            let proxy_rgba = if !l.rgba.is_empty() && l.visible {
                let (down, _, _) = downsample_rgba_proxy(&l.rgba, w, h, max_dim);
                down
            } else {
                Vec::new()
            };
            proxy_layers.push(Layer {
                id: l.id,
                name: l.name.clone(),
                kind: l.kind,
                visible: l.visible,
                opacity: l.opacity,
                blend_mode: l.blend_mode,
                channels: l.channels,
                rgba: proxy_rgba,
                material: l.material.clone(),
                filter: l.filter.clone(),
                mask: None,
                base_overrides: None,
                locked: l.locked,
                extended_filters: l.extended_filters.clone(),
            });
        }
        let proxy_stack = LayerStack {
            width: pw,
            height: ph,
            layers: proxy_layers,
            selected_index: self.layers.selected_index,
            next_id: self.layers.next_id,
        };
        let mut cache = CompositeCache::new();
        let mut maps = PbrMaps::neutral(0, 0);
        proxy_stack.composite_with_cache_with_rules_into(
            &self.channel_params,
            &self.pbr_options,
            &self.material_channels,
            &self.color_mask_rules,
            &mut cache,
            &mut maps,
        );
        self.apply_global_filters_to_maps(&mut maps);
        maps
    }

    pub fn recompute_maps_now(&mut self) {
        self.dirty_maps = true;
        self.dirty_maps_rect = None;
        self.recompute_maps_full_now();
    }

    pub fn recompute_maps_full_now(&mut self) {
        if !self.dirty_maps
            && self.proxy_maps.is_none()
            && self.pending_full_res_recompute.is_none()
        {
            return;
        }
        let pbr_start = Instant::now();
        let mut was_partial = false;
        self.proxy_maps = None;
        self.pending_full_res_recompute = None;

        let ext_or_retro = self.extended_filters_active() || self.retro_filters_active();
        if !ext_or_retro {
            if let Some(rect) = self.dirty_maps_rect {
                let updated = self.layers.composite_rect_with_rules_and_neural_into(
                    &self.channel_params,
                    &self.pbr_options,
                    &self.material_channels,
                    &self.color_mask_rules,
                    rect,
                    &mut self.composite_cache,
                    Some(&mut self.neural_runtime),
                    &mut self.cached_maps,
                );
                let full_rect = [0, 0, self.layers.width, self.layers.height];
                if updated == full_rect {
                    self.dirty_2d_rect = None;
                    self.dirty_3d_rect = None;
                } else if updated[2] > 0 && updated[3] > 0 {
                    was_partial = true;
                    if !(self.dirty_2d_tex && self.dirty_2d_rect.is_none()) {
                        self.dirty_2d_rect = Self::union_opt_rect(self.dirty_2d_rect, updated);
                    }
                    if !(self.dirty_3d_tex && self.dirty_3d_rect.is_none()) {
                        self.dirty_3d_rect = Self::union_opt_rect(self.dirty_3d_rect, updated);
                    }
                }
            } else {
                self.layers.composite_with_cache_with_rules_and_neural_into(
                    &self.channel_params,
                    &self.pbr_options,
                    &self.material_channels,
                    &self.color_mask_rules,
                    &mut self.composite_cache,
                    Some(&mut self.neural_runtime),
                    &mut self.cached_maps,
                );
                self.dirty_2d_rect = None;
                self.dirty_3d_rect = None;
            }
        } else {
            self.layers.composite_with_cache_with_rules_and_neural_into(
                &self.channel_params,
                &self.pbr_options,
                &self.material_channels,
                &self.color_mask_rules,
                &mut self.composite_cache,
                Some(&mut self.neural_runtime),
                &mut self.cached_maps,
            );
            let mut maps = std::mem::replace(&mut self.cached_maps, PbrMaps::neutral(0, 0));
            self.apply_global_filters_to_maps(&mut maps);
            self.cached_maps = maps;
            self.dirty_2d_rect = None;
            self.dirty_3d_rect = None;
        }

        self.dirty_maps = false;
        self.dirty_maps_rect = None;
        self.dirty_2d_tex = true;
        self.dirty_3d_tex = true;
        self.maps_version = self.maps_version.wrapping_add(1);
        self.perf_stats
            .record_pbr_ms(pbr_start.elapsed().as_secs_f32() * 1000.0, was_partial);
    }

    pub fn recompute_maps_if_needed(&mut self) {
        let thresh = self.preferences.general.proxy_preview_threshold.max(256) as u64;
        let is_large =
            (self.layers.width as u64).saturating_mul(self.layers.height as u64) > thresh * thresh;

        if self.dirty_maps {
            if self.dragging_slider && is_large && self.dirty_maps_rect.is_none() {
                let pbr_start = Instant::now();
                self.proxy_maps = Some(self.compute_proxy_maps());
                self.perf_stats
                    .record_pbr_ms(pbr_start.elapsed().as_secs_f32() * 1000.0, true);
                self.pending_full_res_recompute = Some(Instant::now());
                self.dirty_maps = false;
                self.dirty_2d_tex = true;
                self.dirty_2d_rect = None;
                self.dirty_3d_tex = true;
                self.dirty_3d_rect = None;
                self.maps_version = self.maps_version.wrapping_add(1);
                return;
            }
            self.recompute_maps_full_now();
            return;
        }

        if self.dragging_slider {
            if self.pending_full_res_recompute.is_some() {
                self.pending_full_res_recompute = Some(Instant::now());
            }
        } else if let Some(ts) = self.pending_full_res_recompute {
            if ts.elapsed() >= Duration::from_millis(120) {
                self.recompute_maps_full_now();
            }
        }
    }

    /// Returns approximate live memory usage across layer pixel buffers,
    /// derived PBR map buffers, and undo/redo history.
    pub fn memory_breakdown(&self) -> MemoryBreakdown {
        let mut layers_bytes = 0usize;
        for l in &self.layers.layers {
            layers_bytes = layers_bytes.saturating_add(l.rgba.len());
            if let Some(ref mask) = l.mask {
                layers_bytes = layers_bytes.saturating_add(mask.len());
            }
            if let Some(ref ov) = l.base_overrides {
                layers_bytes = layers_bytes
                    .saturating_add(ov.height.as_ref().map_or(0, Vec::len))
                    .saturating_add(ov.normal.as_ref().map_or(0, Vec::len))
                    .saturating_add(ov.orm.as_ref().map_or(0, Vec::len))
                    .saturating_add(ov.emission.as_ref().map_or(0, Vec::len));
            }
        }
        let maps_bytes = pbr_maps_memory_bytes(&self.cached_maps)
            .saturating_add(self.proxy_maps.as_ref().map_or(0, pbr_maps_memory_bytes))
            .saturating_add(self.uv_checker_maps.as_ref().map_or(0, pbr_maps_memory_bytes));
        let undo_bytes = self.history.approx_memory_bytes();
        MemoryBreakdown {
            layers_bytes,
            maps_bytes,
            undo_bytes,
        }
    }

    pub fn undo(&mut self) {
        self.stroke_snapshot_pushed = false;
        let _ = self.history.commit_tile_patch();
        if self.history.undo(&mut self.layers) {
            self.resize_target_w = self.layers.width;
            self.resize_target_h = self.layers.height;
            self.sync_selection_after_layer_change();
            self.mark_project_dirty();
            self.mark_maps_dirty();
            self.status_hint = "Undo applied.".to_string();
        }
    }

    pub fn redo(&mut self) {
        self.stroke_snapshot_pushed = false;
        if self.history.redo(&mut self.layers) {
            self.resize_target_w = self.layers.width;
            self.resize_target_h = self.layers.height;
            self.sync_selection_after_layer_change();
            self.mark_project_dirty();
            self.mark_maps_dirty();
            self.status_hint = "Redo applied.".to_string();
        }
    }

    fn select_primitive(&mut self, prim: MeshPrimitive) {
        self.viewport.mesh_primitive = prim;
        self.meshes = vec![create_primitive(prim)];
        self.custom_mesh_name = None;
        self.last_mesh_warnings.clear();
        self.mesh_version = self.mesh_version.wrapping_add(1);
        self.dirty_3d_tex = true;
        self.status_hint = format!("3D mesh set to primitive: {prim:?}.");
    }

    pub fn request_new_project_with_guard(&mut self) {
        if self.dirty_project {
            self.pending_discard_action = Some(PendingDiscardAction::NewProject);
        } else {
            self.action_new_project();
        }
    }

    fn action_new_project(&mut self) {
        let (w, h) = self.preferences.general.default_canvas_size;
        let w = w.clamp(1, 4096);
        let h = h.clamp(1, 4096);
        let sample = generate_sample_crate_texture(w, h);
        let project_name = self.preferences.export.default_asset_name.clone();
        self.reset_project_with_canvas(w, h, "crate_base.png", sample, project_name);
        self.status_hint = format!("Created new {w}x{h} retro PBR project.");
    }

    pub fn create_project_from_hub(
        &mut self,
        name: String,
        size: u32,
        template: crate::ui_hub::HubStarterTemplate,
    ) {
        let size = size.clamp(1, 4096);
        let base_rgba = template.generate_rgba(size, size);
        let trimmed = name.trim();
        let project_name = if trimmed.is_empty() {
            self.preferences.export.default_asset_name.clone()
        } else {
            trimmed.to_string()
        };
        let base_label = match template {
            crate::ui_hub::HubStarterTemplate::SampleCrate => "crate_base.png",
            crate::ui_hub::HubStarterTemplate::BlankCanvas => "blank_base.png",
            crate::ui_hub::HubStarterTemplate::DevGrid => "dev_grid_base.png",
            crate::ui_hub::HubStarterTemplate::BrickTile => "brick_base.png",
            crate::ui_hub::HubStarterTemplate::VoronoiStone => "stone_base.png",
            crate::ui_hub::HubStarterTemplate::BrushedMetal => "metal_base.png",
        };
        self.reset_project_with_canvas(size, size, base_label, base_rgba, project_name.clone());
        self.hub_ui.open = false;
        self.status_hint = format!(
            "Created new {size}x{size} project '{project_name}' ({}).",
            template.label()
        );
    }

    fn reset_project_with_canvas(
        &mut self,
        w: u32,
        h: u32,
        base_name: &str,
        base_rgba: Vec<u8>,
        project_name: String,
    ) {
        let mut stack = LayerStack::new_with_base(w, h, base_name, base_rgba);
        stack.add_paint_layer("Paint Layer 1", ChannelMask::all());
        self.layers = stack;
        self.history.clear();
        self.composite_cache.invalidate();
        self.neural_runtime.clear_cached_results();
        self.locked_alpha_layer_ids.clear();
        self.color_mask_rules.clear();
        self.picking_rule_color_idx = None;
        self.last_project_export_dir = None;
        self.last_export_target = None;
        self.export_ui.export_dir.clear();
        self.export_ui.last_export_target = None;
        self.watched_base_image = None;
        self.watch_base_image_enabled = false;
        self.last_watched_meta = None;
        self.selection_2d = None;
        self.selection_drag_start = None;
        self.clone_source = None;
        self.clone_stroke_offset = None;
        self.clone_source_snapshot = None;
        self.clone_picking = false;
        self.channel_params = ChannelParams {
            seamless: self.preferences.general.default_seamless,
            ..ChannelParams::default()
        };
        self.pbr_options = PbrGeneratorOptions::default();
        self.material_channels = ChannelMask::all();
        self.extended_filters = ExtendedFilterOptions::default();
        self.seamless_paint = self.preferences.general.default_seamless;
        self.retro_filters = RetroFilterSettings::default();
        self.project_name = project_name;
        self.export_asset_name = sanitize_asset_name(&self.project_name);
        self.project_path = None;
        self.dirty_project = false;
        self.autosave_dirty = false;
        self.edit_mask = false;
        self.line_rect_start = None;
        self.line_rect_cur = None;
        self.last_paint_pt = None;
        self.last_smoothed_pt = None;
        self.stroke_snapshot_pushed = false;
        self.last_stroke_end_pt = None;
        self.brush_adjust_drag = None;
        self.renaming_layer_idx = None;
        self.last_selected_layer_idx = self.layers.selected_index;
        self.pending_discard_action = None;
        self.dither_palette_search.clear();
        self.resize_target_w = w;
        self.resize_target_h = h;
        self.recompute_maps_now();
    }

    pub fn apply_loaded_project(
        &mut self,
        mut proj: PbrProject,
        path: Option<PathBuf>,
        ctx: Option<&egui::Context>,
    ) {
        proj.sanitize_finite();
        self.project_name = proj.name;
        self.export_asset_name = sanitize_asset_name(&self.project_name);
        self.project_path = path.clone();
        self.layers = proj.layers;
        if !self.layers.layers.is_empty() {
            self.layers.selected_index = self
                .layers
                .selected_index
                .min(self.layers.layers.len() - 1);
        } else {
            self.layers.selected_index = 0;
        }
        self.channel_params = proj.channel_params;
        self.retro_filters = proj.retro_filters;
        self.viewport = proj.viewport;
        self.tablet = proj.tablet;
        self.controls = proj.controls;
        self.controls.fill_missing_defaults();
        self.theme = proj.theme;
        self.neutral_surround = proj.neutral_surround;
        self.palette_library = proj.palette_library;
        self.pbr_options = proj.pbr_options;
        self.material_channels = proj.material_channels;
        self.extended_filters = proj.extended_filters;
        self.export_options = proj.export_options;
        self.locked_alpha_layer_ids = proj.locked_alpha_layer_ids;
        self.color_mask_rules = proj.color_mask_rules;
        self.picking_rule_color_idx = None;
        self.last_project_export_dir = proj.last_export_dir.clone();
        self.last_export_target = proj.last_export_target;
        self.export_ui.last_export_target = proj.last_export_target;
        if let Some(ref dir) = proj.last_export_dir {
            self.export_ui.set_export_dir(dir);
        } else {
            self.export_ui.export_dir.clear();
        }
        self.sync_export_ui_pack_template();
        self.watched_base_image = proj.watched_base_image;
        self.watch_base_image_enabled = proj.watch_base_image_enabled;
        self.last_watched_meta = self
            .watched_base_image
            .as_deref()
            .and_then(Self::read_file_meta);
        self.selection_2d = None;
        self.selection_drag_start = None;
        self.clone_source = None;
        self.clone_stroke_offset = None;
        self.clone_source_snapshot = None;
        self.clone_picking = false;
        self.sync_dither_palette_from_library();
        self.seamless_paint = self.channel_params.seamless;
        if self.custom_mesh_name.is_none() {
            self.meshes = vec![create_primitive(self.viewport.mesh_primitive)];
            self.mesh_version = self.mesh_version.wrapping_add(1);
        }
        self.edit_mask = false;
        self.line_rect_start = None;
        self.line_rect_cur = None;
        self.last_paint_pt = None;
        self.last_smoothed_pt = None;
        self.stroke_snapshot_pushed = false;
        self.last_stroke_end_pt = None;
        self.brush_adjust_drag = None;
        self.renaming_layer_idx = None;
        self.last_selected_layer_idx = self.layers.selected_index;
        self.resize_target_w = self.layers.width;
        self.resize_target_h = self.layers.height;
        self.history.clear();
        self.composite_cache.invalidate();
        self.neural_runtime.clear_cached_results();
        self.sync_selection_after_layer_change();
        self.dirty_project = false;
        self.autosave_dirty = false;
        if let Some(ref p) = path {
            self.preferences.push_recent_project(p.clone());
            self.persist_preferences_if_configured();
        }
        if let Some(ctx) = ctx {
            self.sync_vgui_style(ctx);
        }
        self.recompute_maps_now();
        self.status_hint = match path {
            Some(p) => format!("Opened project '{}'.", p.display()),
            None => format!("Opened project '{}'.", self.project_name),
        };
    }

    pub fn load_project_from_path(
        &mut self,
        path: &Path,
        ctx: Option<&egui::Context>,
    ) -> Result<(), String> {
        let proj = load_project(path)?;
        self.apply_loaded_project(proj, Some(path.to_path_buf()), ctx);
        Ok(())
    }

    pub fn save_project_to_path(&mut self, path: &Path) -> Result<(), String> {
        self.recompute_maps_full_now();
        if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
            self.project_name = stem.to_string();
        }
        let proj = self.build_project_snapshot();
        save_project(path, &proj)?;
        self.project_path = Some(path.to_path_buf());
        self.dirty_project = false;
        self.autosave_dirty = false;
        self.last_autosave_at = Instant::now();
        self.preferences.push_recent_project(path.to_path_buf());
        self.persist_preferences_if_configured();
        self.hub_ui.invalidate_cache();
        self.status_hint = format!("Saved project '{}'.", path.display());
        Ok(())
    }

    pub fn maybe_run_autosave(&mut self) -> Result<bool, String> {
        let Some(ref dir) = self.autosave_dir else {
            return Ok(false);
        };
        let interval = self.preferences.general.autosave_interval_secs;
        if interval == 0 || !self.autosave_dirty {
            return Ok(false);
        }
        if self.last_autosave_at.elapsed().as_secs() < interval as u64 {
            return Ok(false);
        }
        let target = dir.join("autosave_recovery.pbrb");
        let proj = self.build_project_snapshot();
        save_project(&target, &proj)?;
        self.autosave_dirty = false;
        self.last_autosave_at = Instant::now();
        Ok(true)
    }

    fn action_open_project(&mut self, ctx: &egui::Context) {
        self.dialog_runner.spawn(
            DialogRequest {
                purpose: DialogPurpose::OpenProject,
                title: "Open PBRBuddy Project".to_string(),
                default_dir: self
                    .project_path
                    .as_ref()
                    .and_then(|p| p.parent().map(Path::to_path_buf)),
                default_name: None,
                filters: vec![("PBRBuddy Project".to_string(), vec!["pbrb".to_string()])],
                pick_folder: false,
                save_dialog: false,
            },
            Some(ctx),
        );
    }

    pub fn build_project_snapshot(&self) -> PbrProject {
        PbrProject {
            format_version: crate::project::PBRB_FORMAT_VERSION,
            name: self.project_name.clone(),
            width: self.layers.width,
            height: self.layers.height,
            layers: self.layers.clone(),
            channel_params: self.channel_params.clone(),
            retro_filters: self.retro_filters.clone(),
            viewport: self.viewport.clone(),
            tablet: self.tablet.clone(),
            controls: self.controls.clone(),
            theme: self.theme,
            neutral_surround: self.neutral_surround,
            palette_library: self.palette_library.clone(),
            pbr_options: self.pbr_options.clone(),
            material_channels: self.material_channels,
            extended_filters: self.extended_filters.clone(),
            export_options: self.export_options.clone(),
            locked_alpha_layer_ids: self.locked_alpha_layer_ids.clone(),
            color_mask_rules: self.color_mask_rules.clone(),
            last_export_dir: self.last_project_export_dir.clone(),
            last_export_target: self.last_export_target,
            watched_base_image: self.watched_base_image.clone(),
            watch_base_image_enabled: self.watch_base_image_enabled,
        }
    }

    fn action_save_project(&mut self, save_as: bool, ctx: Option<&egui::Context>) {
        if !save_as {
            if let Some(ref path) = self.project_path.clone() {
                if let Err(e) = self.save_project_to_path(path) {
                    self.status_hint = format!("Save error: {e}");
                }
                return;
            }
        }
        self.dialog_runner.spawn(
            DialogRequest {
                purpose: DialogPurpose::SaveProjectAs,
                title: "Save PBRBuddy Project".to_string(),
                default_dir: self
                    .project_path
                    .as_ref()
                    .and_then(|p| p.parent().map(Path::to_path_buf)),
                default_name: Some(format!("{}.pbrb", self.project_name)),
                filters: vec![("PBRBuddy Project".to_string(), vec!["pbrb".to_string()])],
                pick_folder: false,
                save_dialog: true,
            },
            ctx,
        );
    }

    pub fn import_base_texture_from_path(
        &mut self,
        path: &Path,
        add_new_base_layer: bool,
    ) -> Result<(), String> {
        let img = image::open(path).map_err(|e| format!("Failed to load image: {e}"))?;
        let rgba_img = img.to_rgba8();
        let (w, h) = rgba_img.dimensions();
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("base.png")
            .to_string();
        self.history.push_snapshot(&self.layers);
        let base_idx = if add_new_base_layer {
            self.layers
                .add_base_layer(name.clone(), rgba_img.into_raw(), ChannelMask::all());
            self.layers.selected_index
        } else {
            let mut stack = LayerStack::new_with_base(w, h, name.clone(), rgba_img.into_raw());
            stack.add_paint_layer("Paint Layer 1", ChannelMask::all());
            self.layers = stack;
            self.locked_alpha_layer_ids.clear();
            self.resize_target_w = w;
            self.resize_target_h = h;
            0
        };

        // Auto-detect sibling companion PBR maps (e.g. *_normal, *_height, *_orm, *_roughness, etc.)
        let detected = crate::export::detect_companion_maps(path);
        let mut companion_note = String::new();
        if !detected.is_empty() {
            if let Ok((ov, loaded_count)) = crate::export::load_companion_overrides(
                &detected,
                self.layers.width,
                self.layers.height,
            ) {
                if loaded_count > 0 {
                    if let Some(layer) = self.layers.layers.get_mut(base_idx) {
                        layer.base_overrides = Some(ov);
                        notify_layer_mutated(layer);
                    }
                    companion_note = format!(" (+ {loaded_count} companion PBR map(s))");
                }
            }
        }

        self.watched_base_image = Some(path.to_path_buf());
        self.last_watched_meta = Self::read_file_meta(path);
        self.sync_selection_after_layer_change();
        self.mark_project_dirty();
        self.mark_maps_dirty();
        self.status_hint = format!("Loaded base texture '{name}' ({w}x{h}){companion_note}.");
        Ok(())
    }

    fn action_import_base_texture(
        &mut self,
        add_new_base_layer: bool,
        ctx: Option<&egui::Context>,
    ) {
        self.dialog_runner.spawn(
            DialogRequest {
                purpose: DialogPurpose::ImportBaseTexture {
                    add_layer: add_new_base_layer,
                },
                title: if add_new_base_layer {
                    "Add Base Layer from Image".to_string()
                } else {
                    "Import Base Texture".to_string()
                },
                default_dir: None,
                default_name: None,
                filters: vec![(
                    "Image".to_string(),
                    vec![
                        "png".to_string(),
                        "jpg".to_string(),
                        "jpeg".to_string(),
                        "bmp".to_string(),
                        "tga".to_string(),
                    ],
                )],
                pick_folder: false,
                save_dialog: false,
            },
            ctx,
        );
    }

    pub fn import_model_from_path(&mut self, path: &Path) -> Result<(), String> {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let scene = if ext == "obj" {
            load_obj_file(path)?
        } else {
            load_gltf_file(path)?
        };
        let warnings = validate_mesh_uvs(&scene);
        let mesh_count = scene.meshes.len();
        if !scene.meshes.is_empty() {
            self.meshes = scene.meshes.clone();
            self.mesh_version = self.mesh_version.wrapping_add(1);
            if let Some((min_v, max_v)) = compute_scene_bounds(&self.meshes) {
                self.viewport.camera.frame_bounds(min_v, max_v);
            }
        }
        self.custom_mesh_name = path
            .file_name()
            .and_then(|s| s.to_str())
            .map(|s| s.to_string());
        if scene.diffuse_texture.is_some()
            || scene.normal_texture.is_some()
            || scene.orm_texture.is_some()
            || scene.emission_texture.is_some()
        {
            self.history.push_snapshot(&self.layers);
            self.layers.apply_imported_textures(&scene);
            self.sync_selection_after_layer_change();
            self.mark_project_dirty();
            self.mark_maps_dirty();
        }
        self.dirty_3d_tex = true;
        self.last_mesh_warnings = warnings.clone();
        if warnings.is_empty() {
            self.status_hint = format!(
                "Imported '{}' ({mesh_count} mesh{}).",
                path.display(),
                if mesh_count == 1 { "" } else { "es" }
            );
        } else {
            self.status_hint = format!(
                "Imported '{}' ({mesh_count} mesh{}) — UV warning: {}",
                path.display(),
                if mesh_count == 1 { "" } else { "es" },
                warnings[0]
            );
        }
        Ok(())
    }

    fn action_import_model(&mut self, ctx: Option<&egui::Context>) {
        self.dialog_runner.spawn(
            DialogRequest {
                purpose: DialogPurpose::ImportModel,
                title: "Import 3D Model (.obj, .glb, .gltf)".to_string(),
                default_dir: None,
                default_name: None,
                filters: vec![(
                    "3D Models".to_string(),
                    vec!["obj".to_string(), "glb".to_string(), "gltf".to_string()],
                )],
                pick_folder: false,
                save_dialog: false,
            },
            ctx,
        );
    }

    pub fn import_alpha_from_path(&mut self, path: &Path) -> Result<(), String> {
        let alpha = BrushAlpha::from_png_file(path)?;
        let name = alpha.name.clone();
        self.alphas.push(alpha);
        self.alpha_thumbs.push(None);
        self.alpha_mask_thumbs.push(None);
        self.selected_alpha = self.alphas.len() - 1;
        self.active_tool = BrushTool::AlphaStamp;
        self.status_hint = format!("Imported brush alpha '{name}'.");
        Ok(())
    }

    fn action_import_alpha_png(&mut self, ctx: Option<&egui::Context>) {
        self.dialog_runner.spawn(
            DialogRequest {
                purpose: DialogPurpose::ImportAlphaPng,
                title: "Import Brush Alpha PNG".to_string(),
                default_dir: None,
                default_name: None,
                filters: vec![("PNG Brush Alpha".to_string(), vec!["png".to_string()])],
                pick_folder: false,
                save_dialog: false,
            },
            ctx,
        );
    }

    pub fn handle_dialog_result(&mut self, res: DialogResult, ctx: Option<&egui::Context>) {
        match res.purpose.clone() {
            DialogPurpose::ExportFolder(target_kind) => {
                self.recompute_maps_full_now();
                self.export_ui.sync_pack_template(&mut self.export_options);
                let snapshot = self.build_project_snapshot();
                let include_pbrb = self.preferences.export.include_pbrb_in_pack;
                let o = self.export_ui.handle_dialog_result(
                    res,
                    &self.export_asset_name,
                    &self.cached_maps,
                    &self.channel_params,
                    &self.meshes,
                    self.export_format,
                    self.viewport.nearest_filter,
                    &self.godot_res_prefix,
                    &self.material_channels,
                    &self.export_options,
                    if include_pbrb { Some(&snapshot) } else { None },
                );
                if let Some(dir) = o.export_dir_changed {
                    self.last_project_export_dir = Some(dir.clone());
                    self.last_export_target = Some(target_kind);
                    self.export_ui.last_export_target = Some(target_kind);
                    self.mark_project_dirty();
                    self.preferences.export.last_export_dir = Some(dir);
                    self.persist_preferences_if_configured();
                }
                if o.export_report.is_some() {
                    if let Some(t) = self.export_ui.last_export_target {
                        self.last_export_target = Some(t);
                    }
                    self.mark_project_dirty();
                }
                if let Some(msg) = o.status_message {
                    self.status_hint = msg;
                }
            }
            DialogPurpose::ExportGlbSaveAs => {
                self.recompute_maps_full_now();
                self.export_ui.sync_pack_template(&mut self.export_options);
                let snapshot = self.build_project_snapshot();
                let include_pbrb = self.preferences.export.include_pbrb_in_pack;
                let o = self.export_ui.handle_dialog_result(
                    res,
                    &self.export_asset_name,
                    &self.cached_maps,
                    &self.channel_params,
                    &self.meshes,
                    self.export_format,
                    self.viewport.nearest_filter,
                    &self.godot_res_prefix,
                    &self.material_channels,
                    &self.export_options,
                    if include_pbrb { Some(&snapshot) } else { None },
                );
                if let Some(dir) = o.export_dir_changed {
                    self.preferences.export.last_export_dir = Some(dir);
                    self.persist_preferences_if_configured();
                }
                if let Some(msg) = o.status_message {
                    self.status_hint = msg;
                }
            }
            DialogPurpose::BatchConvertInput => {
                let is_ok_dir = matches!(&res.outcome, Ok(Some(_)));
                let _ = self.export_ui.handle_dialog_result(
                    res,
                    &self.export_asset_name,
                    &self.cached_maps,
                    &self.channel_params,
                    &self.meshes,
                    self.export_format,
                    self.viewport.nearest_filter,
                    &self.godot_res_prefix,
                    &self.material_channels,
                    &self.export_options,
                    None,
                );
                if is_ok_dir {
                    if let Some(ref d) = self.export_ui.batch_input_dir {
                        self.status_hint = format!("Batch input folder set to '{}'.", d.display());
                    }
                }
            }
            DialogPurpose::BatchConvertOutput => {
                let is_ok_dir = matches!(&res.outcome, Ok(Some(_)));
                let _ = self.export_ui.handle_dialog_result(
                    res,
                    &self.export_asset_name,
                    &self.cached_maps,
                    &self.channel_params,
                    &self.meshes,
                    self.export_format,
                    self.viewport.nearest_filter,
                    &self.godot_res_prefix,
                    &self.material_channels,
                    &self.export_options,
                    None,
                );
                if is_ok_dir {
                    if let Some(ref d) = self.export_ui.batch_output_dir {
                        self.status_hint =
                            format!("Batch output folder set to '{}'.", d.display());
                    }
                }
            }
            DialogPurpose::ImportPalette | DialogPurpose::ExportPalette(_) => {
                let changed = self
                    .palette_ui
                    .handle_dialog_result(&mut self.palette_library, res);
                if changed {
                    self.mark_project_dirty();
                    if self.extended_filters.use_active_palette_for_dither
                        || self.extended_filters.dither_palette_id.is_some()
                    {
                        self.sync_dither_palette_from_library();
                        self.mark_maps_dirty();
                    }
                }
                if let Some(ref msg) = self.palette_ui.status_message {
                    self.status_hint = msg.clone();
                }
            }
            DialogPurpose::OpenProject => match res.outcome {
                Ok(Some(path)) => {
                    if let Err(e) = self.load_project_from_path(&path, ctx) {
                        self.status_hint = format!("Open error: {e}");
                    }
                }
                Ok(None) => self.status_hint = "Project open cancelled.".to_string(),
                Err(e) => self.status_hint = format!("Open dialog error: {e}"),
            },
            DialogPurpose::SaveProjectAs => match res.outcome {
                Ok(Some(path)) => {
                    if let Err(e) = self.save_project_to_path(&path) {
                        self.status_hint = format!("Save error: {e}");
                    }
                }
                Ok(None) => self.status_hint = "Project save cancelled.".to_string(),
                Err(e) => self.status_hint = format!("Save dialog error: {e}"),
            },
            DialogPurpose::ImportBaseTexture { add_layer } => match res.outcome {
                Ok(Some(path)) => {
                    if let Err(e) = self.import_base_texture_from_path(&path, add_layer) {
                        self.status_hint = e;
                    }
                }
                Ok(None) => self.status_hint = "Image import cancelled.".to_string(),
                Err(e) => self.status_hint = format!("Image dialog error: {e}"),
            },
            DialogPurpose::ImportModel => match res.outcome {
                Ok(Some(path)) => {
                    if let Err(e) = self.import_model_from_path(&path) {
                        self.status_hint = format!("Model import error: {e}");
                    }
                }
                Ok(None) => self.status_hint = "Model import cancelled.".to_string(),
                Err(e) => self.status_hint = format!("Model dialog error: {e}"),
            },
            DialogPurpose::ImportAlphaPng => match res.outcome {
                Ok(Some(path)) => {
                    if let Err(e) = self.import_alpha_from_path(&path) {
                        self.status_hint = format!("Alpha import error: {e}");
                    }
                }
                Ok(None) => self.status_hint = "Alpha import cancelled.".to_string(),
                Err(e) => self.status_hint = format!("Alpha dialog error: {e}"),
            },
            DialogPurpose::SaveScreenshot3D => match res.outcome {
                Ok(Some(path)) => {
                    let (w, h, rgba) = self
                        .captured_screenshot_rgba
                        .take()
                        .unwrap_or_else(|| self.capture_software_screenshot_rgba());
                    match crate::renderer3d::encode_and_save_rgba(&path, &rgba, w, h) {
                        Ok(()) => {
                            self.status_hint = format!(
                                "Saved 3D screenshot ({w}x{h}) to '{}'.",
                                path.display()
                            );
                        }
                        Err(e) => {
                            self.status_hint = format!("Screenshot save error: {e}");
                        }
                    }
                }
                Ok(None) => {
                    self.captured_screenshot_rgba = None;
                    self.status_hint = "3D screenshot save cancelled.".to_string();
                }
                Err(e) => {
                    self.captured_screenshot_rgba = None;
                    self.status_hint = format!("Screenshot dialog error: {e}");
                }
            },
            DialogPurpose::SaveMaterialPreset => match res.outcome {
                Ok(Some(path)) => {
                    let name = path
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .filter(|s| !s.trim().is_empty())
                        .unwrap_or("Custom Preset")
                        .to_string();
                    let preset = self.build_current_material_preset(name.clone());
                    match save_material_preset_to_path(&preset, &path) {
                        Ok(()) => {
                            self.refresh_available_presets();
                            if let Some(idx) = self
                                .available_presets
                                .iter()
                                .position(|p| !p.builtin && p.name == preset.name)
                            {
                                self.pbr_rules_ui.selected_preset_idx = idx;
                            }
                            self.status_hint =
                                format!("Saved material preset '{name}' to '{}'.", path.display());
                        }
                        Err(e) => {
                            self.status_hint = format!("Save preset error: {e}");
                        }
                    }
                }
                Ok(None) => self.status_hint = "Save material preset cancelled.".to_string(),
                Err(e) => self.status_hint = format!("Save preset dialog error: {e}"),
            },
            DialogPurpose::LoadMaterialPreset => match res.outcome {
                Ok(Some(path)) => match load_material_preset_from_path(&path) {
                    Ok(preset) => {
                        self.apply_material_preset(&preset);
                        if let Some(idx) = self
                            .available_presets
                            .iter()
                            .position(|p| p.name == preset.name)
                        {
                            self.pbr_rules_ui.selected_preset_idx = idx;
                        } else {
                            self.available_presets.push(preset);
                            self.pbr_rules_ui.selected_preset_idx =
                                self.available_presets.len() - 1;
                        }
                    }
                    Err(e) => {
                        self.status_hint = format!("Load preset error: {e}");
                    }
                },
                Ok(None) => self.status_hint = "Load material preset cancelled.".to_string(),
                Err(e) => self.status_hint = format!("Load preset dialog error: {e}"),
            },
            DialogPurpose::LoadNeuralOnnx { is_normal } => {
                let kind = if is_normal {
                    crate::neural::NeuralModelKind::Normal
                } else {
                    crate::neural::NeuralModelKind::Height
                };
                match res.outcome {
                    Ok(Some(path)) => {
                        self.set_neural_model_path(kind, Some(path));
                    }
                    Ok(None) => {
                        self.status_hint = "ONNX model selection cancelled.".to_string();
                    }
                    Err(e) => {
                        self.status_hint = format!("ONNX dialog error: {e}");
                    }
                }
            }
        }
    }

    pub fn set_neural_model_path(
        &mut self,
        kind: crate::neural::NeuralModelKind,
        path: Option<PathBuf>,
    ) {
        self.neural_runtime.set_custom_model_path(kind, path.clone());
        match kind {
            crate::neural::NeuralModelKind::Height => {
                self.preferences.general.custom_height_onnx_path = path.clone();
            }
            crate::neural::NeuralModelKind::Normal => {
                self.preferences.general.custom_normal_onnx_path = path.clone();
            }
        }
        self.persist_preferences_if_configured();
        self.composite_cache.invalidate();
        self.recompute_maps_now();
        let status = self.neural_runtime.last_status(kind).clone();
        self.status_hint = match status {
            crate::neural::NeuralModelStatus::Ready(p) => {
                format!("Loaded ONNX model '{}'.", p.display())
            }
            crate::neural::NeuralModelStatus::Running { path, stage, .. } => {
                format!(
                    "Running ONNX '{}' ({stage}) in background...",
                    path.file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("model.onnx")
                )
            }
            crate::neural::NeuralModelStatus::MissingWeights(_) => match path {
                Some(p) => format!("ONNX model not found at '{}'.", p.display()),
                None => "Cleared custom ONNX model path (using auto-discovery).".to_string(),
            },
            crate::neural::NeuralModelStatus::LoadError(err) => {
                format!("ONNX model load error: {err}")
            }
        };
    }

    pub fn trigger_neural_generate(&mut self, kind: crate::neural::NeuralModelKind) {
        let w = self.layers.width;
        let h = self.layers.height;
        if w == 0 || h == 0 {
            return;
        }
        let expected = (w as usize) * (h as usize) * 4;
        let diffuse = if self.cached_maps.width == w
            && self.cached_maps.height == h
            && self.cached_maps.diffuse.len() == expected
        {
            self.cached_maps.diffuse.clone()
        } else if let Some(base) = self.layers.layers.iter().find(|l| l.kind == LayerKind::Base) {
            base.rgba.clone()
        } else {
            return;
        };
        if diffuse.len() != expected {
            return;
        }
        let status = self.neural_runtime.trigger_manual_inference(
            kind,
            &diffuse,
            w,
            h,
            self.channel_params.seamless,
        );
        self.composite_cache.invalidate();
        self.recompute_maps_now();
        self.status_hint = match status {
            crate::neural::NeuralModelStatus::Ready(p) => {
                format!("Generated ONNX map using '{}'.", p.display())
            }
            crate::neural::NeuralModelStatus::Running { path, stage, .. } => {
                format!(
                    "Running ONNX '{}' ({stage}) in background...",
                    path.file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("model.onnx")
                )
            }
            crate::neural::NeuralModelStatus::MissingWeights(_) => {
                format!(
                    "No ONNX model found in '{}'.",
                    self.neural_runtime.primary_models_dir().display()
                )
            }
            crate::neural::NeuralModelStatus::LoadError(e) => {
                format!("ONNX error: {e}")
            }
        };
    }

    pub fn bake_cached_neural_to_base(&mut self, kind: crate::neural::NeuralModelKind) {
        let Some(base_idx) = self
            .layers
            .layers
            .iter()
            .position(|l| l.kind == LayerKind::Base)
        else {
            self.status_hint = "No Base layer found to bake ONNX map into.".to_string();
            return;
        };
        match kind {
            crate::neural::NeuralModelKind::Height => {
                let Some((h_slice, w, h)) = self.neural_runtime.cached_height_map() else {
                    self.status_hint = "No cached ONNX Height map to bake.".to_string();
                    return;
                };
                let r16: Vec<u16> = h_slice
                    .iter()
                    .map(|&v| (v.clamp(0.0, 1.0) * 65535.0).round() as u16)
                    .collect();
                self.history.push_snapshot(&self.layers);
                if self.layers.set_base_override_height_r16(
                    base_idx,
                    &r16,
                    w,
                    h,
                    ResizeFilter::Bilinear,
                ) {
                    self.composite_cache.invalidate();
                    self.mark_project_dirty();
                    self.recompute_maps_now();
                    self.status_hint =
                        "Baked ONNX Height map into Base layer overrides (saved with .pbrb)."
                            .to_string();
                } else {
                    self.history.undo_stack.pop();
                    self.status_hint = "Could not bake Height override (check if Base layer is locked).".to_string();
                }
            }
            crate::neural::NeuralModelKind::Normal => {
                let Some((n_slice, w, h)) = self.neural_runtime.cached_normal_map() else {
                    self.status_hint = "No cached ONNX Normal map to bake.".to_string();
                    return;
                };
                let mut rgba = Vec::with_capacity(n_slice.len() * 4);
                for n in n_slice {
                    rgba.push(((n[0] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8);
                    rgba.push(((n[1] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8);
                    rgba.push(((n[2] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8);
                    rgba.push(255);
                }
                self.history.push_snapshot(&self.layers);
                if self.layers.set_base_override_rgba(
                    base_idx,
                    crate::types::BaseOverrideChannel::Normal,
                    &rgba,
                    w,
                    h,
                    ResizeFilter::Bilinear,
                ) {
                    self.composite_cache.invalidate();
                    self.mark_project_dirty();
                    self.recompute_maps_now();
                    self.status_hint =
                        "Baked ONNX Normal map into Base layer overrides (saved with .pbrb)."
                            .to_string();
                } else {
                    self.history.undo_stack.pop();
                    self.status_hint = "Could not bake Normal override (check if Base layer is locked).".to_string();
                }
            }
        }
    }

    fn action_browse_neural_model(
        &mut self,
        kind: crate::neural::NeuralModelKind,
        ctx: Option<&egui::Context>,
    ) {
        let is_normal = kind == crate::neural::NeuralModelKind::Normal;
        let models_dir = self.neural_runtime.primary_models_dir();
        let default_dir = if models_dir.is_dir() {
            Some(models_dir)
        } else {
            None
        };
        self.dialog_runner.spawn(
            DialogRequest {
                purpose: DialogPurpose::LoadNeuralOnnx { is_normal },
                title: if is_normal {
                    "Select Normal Estimation ONNX Model".to_string()
                } else {
                    "Select Depth / Height ONNX Model (e.g. Depth-Anything-V2-Small)".to_string()
                },
                default_dir,
                default_name: None,
                filters: vec![("ONNX Model".to_string(), vec!["onnx".to_string()])],
                pick_folder: false,
                save_dialog: false,
            },
            ctx,
        );
    }

    fn action_open_models_folder(&mut self) {
        let dir = self.neural_runtime.primary_models_dir();
        if let Err(e) = std::fs::create_dir_all(&dir) {
            self.status_hint = format!("Failed to create models folder '{}': {e}", dir.display());
            return;
        }
        match crate::ui_export::open_folder_in_os(&dir) {
            Ok(()) => {
                self.status_hint = format!("Opened models folder: {}", dir.display());
            }
            Err(e) => {
                self.status_hint = format!("Models folder: {} ({e})", dir.display());
            }
        }
    }

    pub fn poll_dialogs(&mut self, ctx: &egui::Context) {
        while let Some(res) = self.dialog_runner.poll() {
            self.handle_dialog_result(res, Some(ctx));
        }
    }

    fn load_all_presets() -> Vec<MaterialPreset> {
        let mut presets = builtin_material_presets();
        presets.extend(load_user_presets_from_dir(&presets_dir()));
        presets
    }

    pub fn refresh_available_presets(&mut self) {
        self.available_presets = Self::load_all_presets();
    }

    fn read_file_meta(path: &Path) -> Option<(Option<std::time::SystemTime>, u64)> {
        let meta = std::fs::metadata(path).ok()?;
        Some((meta.modified().ok(), meta.len()))
    }

    fn sync_export_ui_pack_template(&mut self) {
        match &self.export_options.pack_template {
            None => {
                self.export_ui.pack_template_mode = 0;
            }
            Some(tpl) => {
                let builtins = crate::export_templates::builtin_channel_pack_templates();
                if let Some(idx) = builtins.iter().position(|b| b == tpl) {
                    self.export_ui.pack_template_mode = idx + 1;
                } else {
                    self.export_ui.pack_template_mode = 5;
                    self.export_ui.custom_pack_template = tpl.clone();
                }
            }
        }
    }

    pub fn build_current_material_preset(&self, name: impl Into<String>) -> MaterialPreset {
        let mut preset = MaterialPreset {
            name: name.into(),
            description: "User-saved material preset.".to_string(),
            category: "Custom".to_string(),
            builtin: false,
            channel_params: self.channel_params.clone(),
            pbr_options: self.pbr_options.clone(),
            retro_filters: self.retro_filters.clone(),
            extended_filters: self.extended_filters.clone(),
            color_mask_rules: self.color_mask_rules.clone(),
            channel_mask: self.material_channels,
        };
        preset.sanitize_finite();
        preset
    }

    pub fn apply_material_preset(&mut self, preset: &MaterialPreset) {
        let mut p = preset.clone();
        p.sanitize_finite();
        self.channel_params = p.channel_params;
        self.pbr_options = p.pbr_options;
        self.retro_filters = p.retro_filters;
        self.extended_filters = p.extended_filters;
        self.color_mask_rules = p.color_mask_rules;
        self.material_channels = p.channel_mask;
        self.seamless_paint = self.channel_params.seamless;
        self.picking_rule_color_idx = None;
        self.sync_dither_palette_from_library();
        self.composite_cache.invalidate();
        self.mark_project_dirty();
        self.mark_maps_dirty();
        self.recompute_maps_full_now();
        self.status_hint = format!("Applied material preset '{}'.", p.name);
    }

    fn action_save_material_preset(&mut self, ctx: Option<&egui::Context>) {
        let dir = presets_dir();
        let stem = sanitize_asset_name(&self.project_name);
        self.dialog_runner.spawn(
            DialogRequest {
                purpose: DialogPurpose::SaveMaterialPreset,
                title: "Save Material Preset".to_string(),
                default_dir: Some(dir),
                default_name: Some(format!("{stem}_preset.json")),
                filters: vec![("Material Preset JSON".to_string(), vec!["json".to_string()])],
                pick_folder: false,
                save_dialog: true,
            },
            ctx,
        );
    }

    fn action_load_material_preset(&mut self, ctx: Option<&egui::Context>) {
        let dir = presets_dir();
        self.dialog_runner.spawn(
            DialogRequest {
                purpose: DialogPurpose::LoadMaterialPreset,
                title: "Load Material Preset".to_string(),
                default_dir: Some(dir),
                default_name: None,
                filters: vec![("Material Preset JSON".to_string(), vec!["json".to_string()])],
                pick_folder: false,
                save_dialog: false,
            },
            ctx,
        );
    }

    pub fn run_batch_convert_from_ui(&mut self) {
        let Some(input_dir) = self.export_ui.batch_input_dir.clone() else {
            self.export_ui.batch_last_report =
                Some("Select a Batch Input Folder first.".to_string());
            return;
        };
        let Some(output_dir) = self.export_ui.batch_output_dir.clone() else {
            self.export_ui.batch_last_report =
                Some("Select a Batch Output Folder first.".to_string());
            return;
        };
        self.export_ui.sync_pack_template(&mut self.export_options);
        let preset = self
            .available_presets
            .get(self.export_ui.batch_preset_idx)
            .cloned()
            .unwrap_or_default();
        let cfg = BatchConvertConfig {
            input_dir,
            output_dir,
            preset,
            apply_retro_filters: self.export_ui.batch_apply_retro_filters,
            export_format: self.export_format,
            export_options: self.export_options.clone(),
            export_godot_tres: self.export_ui.batch_export_godot_tres,
            godot_res_prefix: if self.godot_res_prefix.trim().is_empty() {
                None
            } else {
                Some(self.godot_res_prefix.clone())
            },
        };
        match batch_convert_folder(&cfg) {
            Ok(rep) => {
                let msg = format!(
                    "Batch convert: {} processed, {} skipped, {} failed ({} files written).",
                    rep.processed,
                    rep.skipped,
                    rep.failed.len(),
                    rep.exported_files.len()
                );
                self.export_ui.batch_last_report = Some(msg.clone());
                self.status_hint = msg;
            }
            Err(e) => {
                let msg = format!("Batch convert failed: {e}");
                self.export_ui.batch_last_report = Some(msg.clone());
                self.status_hint = msg;
            }
        }
    }

    pub fn quick_re_export(&mut self) {
        self.quick_re_export_with_ctx(None);
    }

    pub fn quick_re_export_with_ctx(&mut self, ctx: Option<&egui::Context>) {
        self.recompute_maps_full_now();
        self.export_ui.sync_pack_template(&mut self.export_options);
        if let Some(dir) = self.last_project_export_dir.clone() {
            if dir.exists() && dir.is_dir() {
                let target = self
                    .last_export_target
                    .unwrap_or(ExportTargetKind::TextureSet);
                let snapshot = if self.preferences.export.include_pbrb_in_pack {
                    Some(self.build_project_snapshot())
                } else {
                    None
                };
                self.export_ui.set_export_dir(&dir);
                match self.export_ui.execute_export(
                    target,
                    &dir,
                    &self.export_asset_name,
                    &self.cached_maps,
                    &self.channel_params,
                    &self.meshes,
                    self.export_format,
                    self.viewport.nearest_filter,
                    &self.godot_res_prefix,
                    &self.material_channels,
                    &self.export_options,
                    snapshot.as_ref(),
                ) {
                    Ok(rep) => {
                        self.last_export_target = Some(target);
                        self.status_hint = format!(
                            "Quick re-exported {} file(s) to '{}'.",
                            rep.written_files.len(),
                            dir.display()
                        );
                    }
                    Err(e) => {
                        self.status_hint = format!("Quick re-export error: {e}");
                    }
                }
                return;
            }
        }
        let target = self
            .last_export_target
            .unwrap_or(ExportTargetKind::TextureSet);
        self.export_ui.pending_export = Some(target);
        self.dialog_runner.spawn(
            DialogRequest {
                purpose: DialogPurpose::ExportFolder(target),
                title: "Select Export Folder".to_string(),
                default_dir: self.last_project_export_dir.clone(),
                default_name: None,
                filters: Vec::new(),
                pick_folder: true,
                save_dialog: false,
            },
            ctx,
        );
        self.status_hint = "Select an export folder for Quick Re-Export...".to_string();
    }

    pub fn poll_watched_base_image(&mut self, now: Instant) -> bool {
        if !self.watch_base_image_enabled || self.watched_base_image.is_none() {
            return false;
        }
        if now.saturating_duration_since(self.last_watch_poll_at) < Duration::from_millis(250) {
            return false;
        }
        self.last_watch_poll_at = now;
        self.check_watched_base_image_now().unwrap_or(false)
    }

    pub fn check_watched_base_image_now(&mut self) -> Result<bool, String> {
        if !self.watch_base_image_enabled {
            return Ok(false);
        }
        let Some(path) = self.watched_base_image.clone() else {
            return Ok(false);
        };
        let Some(cur_meta) = Self::read_file_meta(&path) else {
            return Ok(false);
        };
        if self.last_watched_meta == Some(cur_meta) {
            return Ok(false);
        }

        let img = image::open(&path)
            .map_err(|e| format!("Watched base image decode deferred: {e}"))?;
        let rgba_img = img.to_rgba8();
        let (new_w, new_h) = rgba_img.dimensions();
        if new_w == 0 || new_h == 0 {
            return Err("Watched base image has zero dimensions".to_string());
        }
        let new_rgba = rgba_img.into_raw();

        self.last_watched_meta = Some(cur_meta);
        self.history.push_snapshot(&self.layers);
        if self.layers.width != new_w || self.layers.height != new_h {
            self.layers.resize(new_w, new_h, self.resize_filter);
            self.resize_target_w = new_w;
            self.resize_target_h = new_h;
        }
        if let Some(base_idx) = self
            .layers
            .layers
            .iter()
            .position(|l| l.kind == LayerKind::Base)
        {
            let layer_id = {
                let layer = &mut self.layers.layers[base_idx];
                layer.rgba = new_rgba;
                notify_layer_mutated(layer);
                layer.id
            };
            self.history.bump_layer_epoch(layer_id);
        } else {
            let name = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("base.png")
                .to_string();
            self.layers
                .add_base_layer(name, new_rgba, ChannelMask::all());
            if let Some(layer) = self.layers.selected_layer() {
                self.history.bump_layer_epoch(layer.id);
            }
        }
        self.composite_cache.invalidate();
        self.sync_selection_after_layer_change();
        self.mark_project_dirty();
        self.mark_maps_dirty();
        self.recompute_maps_full_now();
        self.status_hint = format!(
            "Reloaded watched base image '{}' ({new_w}x{new_h}).",
            path.display()
        );
        Ok(true)
    }

    pub fn apply_offset_half_canvas(&mut self, invert: bool) -> bool {
        if self.layers.width < 2 && self.layers.height < 2 {
            return false;
        }
        self.finish_active_stroke();
        self.history.push_snapshot(&self.layers);
        let changed = if invert {
            self.layers.unoffset_half_canvas()
        } else {
            self.layers.offset_half_canvas()
        };
        if changed {
            let ids: Vec<u64> = self.layers.layers.iter().map(|l| l.id).collect();
            for id in ids {
                self.history.bump_layer_epoch(id);
            }
            self.composite_cache.invalidate();
            self.mark_project_dirty();
            self.mark_maps_dirty();
            self.recompute_maps_full_now();
            self.status_hint = if invert {
                "Shifted canvas back (-W/2, -H/2).".to_string()
            } else {
                "Offset canvas by (W/2, H/2) for seamless seam editing.".to_string()
            };
        }
        changed
    }

    pub fn apply_environment_preset(&mut self, preset: EnvironmentPreset) {
        let spec = preset.spec();
        self.viewport.env_preset = preset;
        self.viewport.light_color = spec.default_light_color;
        self.viewport.light_intensity = spec.default_light_intensity;
        self.viewport_options.ambient_strength = spec.default_ambient_strength;
        self.dirty_3d_tex = true;
        self.mark_project_dirty();
        self.status_hint = format!("Environment preset: {}.", preset.label());
    }

    pub fn capture_software_screenshot_rgba(&self) -> (u32, u32, Vec<u8>) {
        let [lw, lh] = self.last_3d_render_size;
        let w = if lw > 0 && lh > 0 { lw.max(512) } else { 1024 };
        let h = if lw > 0 && lh > 0 { lh.max(512) } else { 1024 };
        let bg = self.effective_3d_bg_rgb();
        let use_checker = self.viewport_options.uv_checker_overlay;
        let active_maps = if use_checker {
            self.uv_checker_maps.as_ref().unwrap_or(&self.cached_maps)
        } else {
            self.proxy_maps.as_ref().unwrap_or(&self.cached_maps)
        };
        let rgba = crate::renderer3d::render_scene_rgba_ex(
            &self.meshes,
            active_maps,
            &self.viewport,
            &self.viewport_options,
            &self.material_channels,
            w,
            h,
            bg,
        );
        (w, h, rgba)
    }

    fn spawn_save_screenshot_dialog(&mut self, ctx: Option<&egui::Context>) {
        let stem = sanitize_asset_name(&self.export_asset_name);
        self.dialog_runner.spawn(
            DialogRequest {
                purpose: DialogPurpose::SaveScreenshot3D,
                title: "Save 3D Viewport Screenshot".to_string(),
                default_dir: self.last_project_export_dir.clone(),
                default_name: Some(format!("{stem}_3d.png")),
                filters: vec![
                    ("PNG Image".to_string(), vec!["png".to_string()]),
                    ("JPEG Image".to_string(), vec!["jpg".to_string(), "jpeg".to_string()]),
                    ("BMP Image".to_string(), vec!["bmp".to_string()]),
                ],
                pick_folder: false,
                save_dialog: true,
            },
            ctx,
        );
    }

    pub fn trigger_screenshot_3d(&mut self, ctx: Option<&egui::Context>) {
        let hw_visible = self.uses_hardware_3d_path()
            && self.layout_mode != WorkspaceLayoutMode::Viewport2DOnly
            && self.last_layout_report.well_3d_rect.width() >= 1.0
            && self.last_layout_report.well_3d_rect.height() >= 1.0;
        if hw_visible {
            self.gl_viewport.request_screenshot();
            self.pending_screenshot_save = true;
            if let Some(c) = ctx {
                c.request_repaint();
            }
            self.status_hint = "Capturing 3D viewport screenshot...".to_string();
        } else {
            let shot = self.capture_software_screenshot_rgba();
            self.captured_screenshot_rgba = Some(shot);
            self.pending_screenshot_save = false;
            self.spawn_save_screenshot_dialog(ctx);
        }
    }

    pub fn clear_selection_2d(&mut self) {
        self.selection_2d = None;
        self.selection_drag_start = None;
    }

    pub fn copy_selection_2d(&mut self) -> bool {
        let w = self.layers.width;
        let h = self.layers.height;
        let Some(sel) = self
            .selection_2d
            .or_else(|| SelectionRect::full_canvas(w, h))
        else {
            return false;
        };
        let clip = if let Some(layer) = self.layers.selected_layer() {
            if self.edit_mask {
                if let Some(ref mask) = layer.mask {
                    copy_mask_selection(mask, w, h, sel)
                } else {
                    None
                }
            } else if matches!(layer.kind, LayerKind::Base | LayerKind::Paint) {
                copy_selection(&layer.rgba, w, h, sel)
            } else {
                copy_selection(&self.cached_maps.diffuse, w, h, sel)
            }
        } else {
            None
        };
        if let Some(c) = clip {
            let (cw, ch) = (c.width, c.height);
            self.clipboard_2d = Some(c);
            self.status_hint = format!("Copied {cw}x{ch} selection.");
            true
        } else {
            self.status_hint = "Nothing to copy from active layer.".to_string();
            false
        }
    }

    pub fn paste_selection_2d(&mut self) -> bool {
        let Some(clip) = self.clipboard_2d.clone() else {
            self.status_hint = "Clipboard is empty (Ctrl+C first).".to_string();
            return false;
        };
        let w = self.layers.width;
        let h = self.layers.height;
        if w == 0 || h == 0 {
            return false;
        }
        let Some((is_mask, layer_idx)) = self.layers.selected_layer().and_then(|l| {
            if self.edit_mask {
                l.mask.is_some().then_some((true, self.layers.selected_index))
            } else if matches!(l.kind, LayerKind::Base | LayerKind::Paint) {
                Some((false, self.layers.selected_index))
            } else {
                None
            }
        }) else {
            self.status_hint = "Select a Base or Paint layer (or Mask) to paste.".to_string();
            return false;
        };
        let (dx, dy) = self
            .selection_2d
            .map_or((0i32, 0i32), |s| (s.x as i32, s.y as i32));
        let target = if is_mask {
            PatchTarget::Mask
        } else {
            PatchTarget::Rgba
        };
        self.history.begin_tile_patch(&self.layers, layer_idx, target);
        if let Some(layer) = self.layers.layers.get(layer_idx) {
            if self.seamless_paint {
                self.history.capture_tile_region(layer, 0, 0, w - 1, h - 1);
            } else {
                let x0 = dx.clamp(0, w as i32 - 1) as u32;
                let y0 = dy.clamp(0, h as i32 - 1) as u32;
                let x1 = (dx + clip.width as i32 - 1).clamp(0, w as i32 - 1) as u32;
                let y1 = (dy + clip.height as i32 - 1).clamp(0, h as i32 - 1) as u32;
                if x0 <= x1 && y0 <= y1 {
                    self.history.capture_tile_region(layer, x0, y0, x1, y1);
                }
            }
        }
        let lock_alpha = self.is_selected_layer_alpha_locked();
        let seamless = self.seamless_paint;
        let (dirty, layer_id) = {
            let layer = &mut self.layers.layers[layer_idx];
            let dirty = if is_mask {
                if let Some(ref mut mask) = layer.mask {
                    paste_clipboard_into_mask(mask, w, h, &clip, dx, dy, seamless)
                } else {
                    None
                }
            } else {
                paste_clipboard_into(&mut layer.rgba, w, h, &clip, dx, dy, seamless, lock_alpha)
            };
            if dirty.is_some() {
                notify_layer_mutated(layer);
            }
            (dirty, layer.id)
        };
        if let Some(rect) = dirty {
            self.history.bump_layer_epoch(layer_id);
            let _ = self.history.commit_tile_patch();
            self.selection_2d = SelectionRect::from_points_clamped(
                [dx, dy],
                [dx + clip.width as i32 - 1, dy + clip.height as i32 - 1],
                w,
                h,
            );
            self.mark_project_dirty();
            self.mark_maps_dirty_rect(rect);
            self.status_hint = format!("Pasted {}x{} selection.", clip.width, clip.height);
            true
        } else {
            self.history.discard_tile_patch();
            false
        }
    }

    pub fn nudge_selection_2d(&mut self, dx: i32, dy: i32) -> bool {
        if dx == 0 && dy == 0 {
            return false;
        }
        let Some(sel) = self.selection_2d else {
            return false;
        };
        let w = self.layers.width;
        let h = self.layers.height;
        if w == 0 || h == 0 {
            return false;
        }
        let Some((is_mask, layer_idx)) = self.layers.selected_layer().and_then(|l| {
            if self.edit_mask {
                l.mask.is_some().then_some((true, self.layers.selected_index))
            } else if matches!(l.kind, LayerKind::Base | LayerKind::Paint) {
                Some((false, self.layers.selected_index))
            } else {
                None
            }
        }) else {
            self.status_hint = "Select a Base or Paint layer (or Mask) to nudge.".to_string();
            return false;
        };
        let target = if is_mask {
            PatchTarget::Mask
        } else {
            PatchTarget::Rgba
        };
        self.history.begin_tile_patch(&self.layers, layer_idx, target);
        if let Some(layer) = self.layers.layers.get(layer_idx) {
            self.history.capture_tile_region(layer, 0, 0, w - 1, h - 1);
        }
        let seamless = self.seamless_paint;
        let (updated_sel, dirty, layer_id) = {
            let layer = &mut self.layers.layers[layer_idx];
            let (u, d) = if is_mask {
                if let Some(ref mut mask) = layer.mask {
                    nudge_mask_pixels(mask, w, h, sel, dx, dy, seamless)
                } else {
                    (Some(sel), None)
                }
            } else {
                nudge_selection_pixels(&mut layer.rgba, w, h, sel, dx, dy, seamless)
            };
            if d.is_some() {
                notify_layer_mutated(layer);
            }
            (u, d, layer.id)
        };
        if let Some(rect) = dirty {
            self.history.bump_layer_epoch(layer_id);
            let _ = self.history.commit_tile_patch();
            self.selection_2d = updated_sel;
            self.mark_project_dirty();
            self.mark_maps_dirty_rect(rect);
            self.status_hint = format!("Nudged selection by ({dx}, {dy}).");
            true
        } else {
            self.history.discard_tile_patch();
            false
        }
    }

    fn flip_selection_or_layer(&mut self, horizontal: bool) -> bool {
        let w = self.layers.width;
        let h = self.layers.height;
        let Some(region) = self
            .selection_2d
            .or_else(|| SelectionRect::full_canvas(w, h))
        else {
            return false;
        };
        let Some((is_mask, layer_idx)) = self.layers.selected_layer().and_then(|l| {
            if self.edit_mask {
                l.mask.is_some().then_some((true, self.layers.selected_index))
            } else if matches!(l.kind, LayerKind::Base | LayerKind::Paint) {
                Some((false, self.layers.selected_index))
            } else {
                None
            }
        }) else {
            self.status_hint = "Select a Base or Paint layer (or Mask) to flip.".to_string();
            return false;
        };
        let target = if is_mask {
            PatchTarget::Mask
        } else {
            PatchTarget::Rgba
        };
        self.history.begin_tile_patch(&self.layers, layer_idx, target);
        if let Some(layer) = self.layers.layers.get(layer_idx) {
            if let Some(r) = region.clamped_to_canvas(w, h) {
                self.history
                    .capture_tile_region(layer, r.x, r.y, r.x + r.w - 1, r.y + r.h - 1);
            }
        }
        let (dirty, layer_id) = {
            let layer = &mut self.layers.layers[layer_idx];
            let d = if is_mask {
                if let Some(ref mut mask) = layer.mask {
                    if horizontal {
                        flip_mask_horizontal(mask, w, h, region)
                    } else {
                        flip_mask_vertical(mask, w, h, region)
                    }
                } else {
                    None
                }
            } else if horizontal {
                flip_region_horizontal(&mut layer.rgba, w, h, region)
            } else {
                flip_region_vertical(&mut layer.rgba, w, h, region)
            };
            if d.is_some() {
                notify_layer_mutated(layer);
            }
            (d, layer.id)
        };
        if let Some(rect) = dirty {
            self.history.bump_layer_epoch(layer_id);
            let _ = self.history.commit_tile_patch();
            self.mark_project_dirty();
            self.mark_maps_dirty_rect(rect);
            self.status_hint = if horizontal {
                "Flipped horizontally.".to_string()
            } else {
                "Flipped vertically.".to_string()
            };
            true
        } else {
            self.history.discard_tile_patch();
            false
        }
    }

    pub fn flip_selection_or_layer_horizontal(&mut self) -> bool {
        self.flip_selection_or_layer(true)
    }

    pub fn flip_selection_or_layer_vertical(&mut self) -> bool {
        self.flip_selection_or_layer(false)
    }

    pub fn rotate_selection_or_layer_90(&mut self, cw: bool) -> bool {
        let w = self.layers.width;
        let h = self.layers.height;
        let Some(region) = self
            .selection_2d
            .or_else(|| SelectionRect::full_canvas(w, h))
        else {
            return false;
        };
        let Some((is_mask, layer_idx)) = self.layers.selected_layer().and_then(|l| {
            if self.edit_mask {
                l.mask.is_some().then_some((true, self.layers.selected_index))
            } else if matches!(l.kind, LayerKind::Base | LayerKind::Paint) {
                Some((false, self.layers.selected_index))
            } else {
                None
            }
        }) else {
            self.status_hint = "Select a Base or Paint layer (or Mask) to rotate.".to_string();
            return false;
        };
        let target = if is_mask {
            PatchTarget::Mask
        } else {
            PatchTarget::Rgba
        };
        self.history.begin_tile_patch(&self.layers, layer_idx, target);
        if let Some(layer) = self.layers.layers.get(layer_idx) {
            self.history.capture_tile_region(layer, 0, 0, w - 1, h - 1);
        }
        let (new_rect, dirty, layer_id) = {
            let layer = &mut self.layers.layers[layer_idx];
            let (nr, d) = if is_mask {
                if let Some(ref mut mask) = layer.mask {
                    if cw {
                        rotate_mask_90_cw(mask, w, h, region)
                    } else {
                        rotate_mask_90_ccw(mask, w, h, region)
                    }
                } else {
                    (region, None)
                }
            } else if cw {
                rotate_region_90_cw(&mut layer.rgba, w, h, region)
            } else {
                rotate_region_90_ccw(&mut layer.rgba, w, h, region)
            };
            if d.is_some() {
                notify_layer_mutated(layer);
            }
            (nr, d, layer.id)
        };
        if let Some(rect) = dirty {
            self.history.bump_layer_epoch(layer_id);
            let _ = self.history.commit_tile_patch();
            if self.selection_2d.is_some() {
                self.selection_2d = Some(new_rect);
            }
            self.mark_project_dirty();
            self.mark_maps_dirty_rect(rect);
            self.status_hint = if cw {
                "Rotated 90° CW.".to_string()
            } else {
                "Rotated 90° CCW.".to_string()
            };
            true
        } else {
            self.history.discard_tile_patch();
            false
        }
    }

    pub fn extract_palette_from_canvas(&mut self, count: usize) -> Option<usize> {
        let rgba = if !self.cached_maps.diffuse.is_empty() {
            self.cached_maps.diffuse.clone()
        } else if let Some(l) = self.layers.selected_layer() {
            l.rgba.clone()
        } else {
            return None;
        };
        if rgba.is_empty() {
            return None;
        }
        let name = format!("Extracted ({count} colors)");
        let idx = self
            .palette_library
            .extract_and_add_palette(name, &rgba, count);
        let pal_name = self.palette_library.palettes[idx].name.clone();
        let actual_count = self.palette_library.palettes[idx].colors.len();
        self.palette_ui.selected_swatch = None;
        self.palette_ui.rename_active = false;
        self.mark_project_dirty();
        if self.extended_filters.use_active_palette_for_dither
            || self.extended_filters.dither_palette_id.is_some()
        {
            self.sync_dither_palette_from_library();
            self.mark_maps_dirty();
        }
        self.status_hint = format!("Extracted palette '{pal_name}' ({actual_count} colors).");
        Some(idx)
    }

    pub fn paint_3d_stroke_screen_segment(
        &mut self,
        p0: [f32; 2],
        p1: [f32; 2],
        viewport_rect: [f32; 4],
        raw_pressure: f32,
    ) -> Option<[u32; 4]> {
        let w = self.layers.width;
        let h = self.layers.height;
        if w == 0 || h == 0 || viewport_rect[2] <= 0.0 || viewport_rect[3] <= 0.0 {
            return None;
        }
        let tool = self.active_tool;
        let is_mask = self.edit_mask || tool == BrushTool::Mask;
        let layer_idx = self.layers.selected_index;
        let can_paint = self.layers.layers.get(layer_idx).is_some_and(|l| {
            if l.locked {
                return false;
            }
            if is_mask {
                l.mask.is_some()
            } else {
                matches!(l.kind, LayerKind::Base | LayerKind::Paint)
            }
        });
        if !can_paint {
            return None;
        }

        let aspect = (viewport_rect[2] / viewport_rect[3].max(1.0)).max(1e-4);
        let double_sided = self
            .meshes
            .iter()
            .all(crate::gl_viewport::is_mesh_double_sided);
        let eff_size = self.tablet.effective_size(self.brush_size, raw_pressure);
        let eff_opacity = self.tablet.effective_opacity(self.brush_opacity, raw_pressure);
        if eff_opacity <= 0.0 {
            return None;
        }
        let hardness = self.brush_options.hardness.clamp(0.05, 1.0);
        let lock_alpha = self.is_selected_layer_alpha_locked();
        let fg = self.paint_material.color;
        let dx = p1[0] - p0[0];
        let dy = p1[1] - p0[1];
        let dist = (dx * dx + dy * dy).sqrt();
        let steps = (dist / 2.0).ceil().clamp(1.0, 64.0) as usize;

        let mut all_samples: Vec<SeamTexelSample> = Vec::new();
        for s in 0..=steps {
            let t = if steps == 0 {
                0.0
            } else {
                s as f32 / steps as f32
            };
            let sp = [p0[0] + dx * t, p0[1] + dy * t];
            let Some((origin, dir)) =
                screen_point_to_ray(sp, viewport_rect, &self.viewport.camera, aspect)
            else {
                continue;
            };
            let Some(hit) =
                raycast_scene_ex(origin, dir, &self.meshes, self.viewport.tiling, double_sided)
            else {
                continue;
            };
            let world_radius = compute_hit_world_radius(
                &self.meshes[hit.mesh_index],
                hit.tri_index,
                eff_size,
                w,
                h,
                self.viewport.tiling,
            );
            let mut seam_samples = collect_3d_seam_texels(
                &self.meshes,
                &hit,
                world_radius,
                w,
                h,
                self.viewport.tiling,
            );
            if seam_samples.is_empty() {
                let px = ((hit.uv[0] * w as f32).floor() as i32).rem_euclid(w as i32) as u32;
                let py = ((hit.uv[1] * h as f32).floor() as i32).rem_euclid(h as i32) as u32;
                seam_samples.push(SeamTexelSample {
                    px,
                    py,
                    norm_dist: 0.0,
                });
            }
            all_samples.extend(seam_samples);
        }

        if all_samples.is_empty() {
            return None;
        }

        let mut min_x = u32::MAX;
        let mut min_y = u32::MAX;
        let mut max_x = 0u32;
        let mut max_y = 0u32;
        let mut mutated = false;
        let expected_mask = (w as usize) * (h as usize);
        let expected_rgba = expected_mask * 4;

        let layer_id = {
            let layer = &self.layers.layers[layer_idx];
            for sample in &all_samples {
                if sample.px < w && sample.py < h {
                    self.history
                        .capture_tile_region(layer, sample.px, sample.py, sample.px, sample.py);
                }
            }
            layer.id
        };

        let layer = &mut self.layers.layers[layer_idx];
        if !is_mask && layer.rgba.len() < expected_rgba {
            layer.rgba.resize(expected_rgba, 0);
        }
        if is_mask {
            if let Some(ref mut mask) = layer.mask {
                if mask.len() < expected_mask {
                    mask.resize(expected_mask, 255);
                }
            }
        }

        for sample in all_samples {
            if sample.px >= w || sample.py >= h {
                continue;
            }
            let wt = if tool == BrushTool::PixelHard || hardness >= 0.999 {
                1.0
            } else {
                let d = sample.norm_dist.clamp(0.0, 1.0);
                let exp = 1.0 + 2.0 * (1.0 - hardness);
                let floor = 0.15 * hardness;
                (1.0 - d).clamp(0.0, 1.0).powf(exp).max(floor)
            };
            let a = (eff_opacity * wt).clamp(0.0, 1.0);
            if a <= 0.0 {
                continue;
            }

            if is_mask {
                if let Some(ref mut mask) = layer.mask {
                    let idx = (sample.py as usize) * (w as usize) + (sample.px as usize);
                    let target_val = if tool == BrushTool::Eraser {
                        0.0
                    } else {
                        0.299 * fg[0] as f32 + 0.587 * fg[1] as f32 + 0.114 * fg[2] as f32
                    };
                    let cur = mask[idx] as f32;
                    mask[idx] = (cur + (target_val - cur) * a).clamp(0.0, 255.0).round() as u8;
                    min_x = min_x.min(sample.px);
                    min_y = min_y.min(sample.py);
                    max_x = max_x.max(sample.px);
                    max_y = max_y.max(sample.py);
                    mutated = true;
                }
            } else {
                let p = ((sample.py as usize) * (w as usize) + (sample.px as usize)) * 4;
                if tool == BrushTool::Eraser {
                    if !lock_alpha {
                        let dst_a = layer.rgba[p + 3] as f32;
                        layer.rgba[p + 3] = (dst_a * (1.0 - a)).clamp(0.0, 255.0).round() as u8;
                        min_x = min_x.min(sample.px);
                        min_y = min_y.min(sample.py);
                        max_x = max_x.max(sample.px);
                        max_y = max_y.max(sample.py);
                        mutated = true;
                    }
                } else {
                    let src_a = ((fg[3] as f32 / 255.0) * a).clamp(0.0, 1.0);
                    if src_a > 0.0 {
                        let sr = fg[0] as f32 / 255.0;
                        let sg = fg[1] as f32 / 255.0;
                        let sb = fg[2] as f32 / 255.0;
                        if lock_alpha {
                            if layer.rgba[p + 3] > 0 {
                                let dr = layer.rgba[p] as f32 / 255.0;
                                let dg = layer.rgba[p + 1] as f32 / 255.0;
                                let db = layer.rgba[p + 2] as f32 / 255.0;
                                layer.rgba[p] = ((dr + (sr - dr) * src_a).clamp(0.0, 1.0) * 255.0).round() as u8;
                                layer.rgba[p + 1] = ((dg + (sg - dg) * src_a).clamp(0.0, 1.0) * 255.0).round() as u8;
                                layer.rgba[p + 2] = ((db + (sb - db) * src_a).clamp(0.0, 1.0) * 255.0).round() as u8;
                                min_x = min_x.min(sample.px);
                                min_y = min_y.min(sample.py);
                                max_x = max_x.max(sample.px);
                                max_y = max_y.max(sample.py);
                                mutated = true;
                            }
                        } else {
                            let da = layer.rgba[p + 3] as f32 / 255.0;
                            let out_a = src_a + da * (1.0 - src_a);
                            if out_a > 1e-6 {
                                let dr = layer.rgba[p] as f32 / 255.0;
                                let dg = layer.rgba[p + 1] as f32 / 255.0;
                                let db = layer.rgba[p + 2] as f32 / 255.0;
                                let inv = 1.0 - src_a;
                                let or = (sr * src_a + dr * da * inv) / out_a;
                                let og = (sg * src_a + dg * da * inv) / out_a;
                                let ob = (sb * src_a + db * da * inv) / out_a;
                                layer.rgba[p] = (or.clamp(0.0, 1.0) * 255.0).round() as u8;
                                layer.rgba[p + 1] = (og.clamp(0.0, 1.0) * 255.0).round() as u8;
                                layer.rgba[p + 2] = (ob.clamp(0.0, 1.0) * 255.0).round() as u8;
                                layer.rgba[p + 3] = (out_a.clamp(0.0, 1.0) * 255.0).round() as u8;
                                min_x = min_x.min(sample.px);
                                min_y = min_y.min(sample.py);
                                max_x = max_x.max(sample.px);
                                max_y = max_y.max(sample.py);
                                mutated = true;
                            }
                        }
                    }
                }
            }
        }

        if mutated {
            notify_layer_mutated(layer);
            self.history.bump_layer_epoch(layer_id);
            let rect = [min_x, min_y, max_x - min_x + 1, max_y - min_y + 1];
            self.mark_project_dirty();
            self.mark_maps_dirty_rect(rect);
            Some(rect)
        } else {
            None
        }
    }

    fn raycast_3d_screen_to_texel(&self, pos: Pos2, well_rect: Rect) -> Option<[f32; 2]> {
        let w = self.layers.width;
        let h = self.layers.height;
        if w == 0 || h == 0 || well_rect.width() <= 0.0 || well_rect.height() <= 0.0 {
            return None;
        }
        let vr = [
            well_rect.min.x,
            well_rect.min.y,
            well_rect.width(),
            well_rect.height(),
        ];
        let aspect = (vr[2] / vr[3].max(1.0)).max(1e-4);
        let double_sided = self
            .meshes
            .iter()
            .all(crate::gl_viewport::is_mesh_double_sided);
        let (origin, dir) = screen_point_to_ray([pos.x, pos.y], vr, &self.viewport.camera, aspect)?;
        let hit = raycast_scene_ex(origin, dir, &self.meshes, self.viewport.tiling, double_sided)?;
        let u = hit.uv[0].rem_euclid(1.0);
        let v = hit.uv[1].rem_euclid(1.0);
        Some([u * w as f32, v * h as f32])
    }

    fn tool_uses_2d_3d_paint_bridge(&self) -> bool {
        matches!(
            self.active_tool,
            BrushTool::Eyedropper
                | BrushTool::AlphaStamp
                | BrushTool::Smudge
                | BrushTool::CloneStamp
        ) || self.brush_options.symmetry_x
            || self.brush_options.symmetry_y
            || self.brush_options.symmetry_radial > 1
    }

    fn begin_3d_paint_stroke(&mut self, pos: Pos2, well_rect: Rect, raw_pressure: f32) {
        self.finish_active_stroke();
        let tool = self.active_tool;

        if tool == BrushTool::Eyedropper {
            if let Some([tx, ty]) = self.raycast_3d_screen_to_texel(pos, well_rect) {
                let c = self.pick_visible_color(tx.floor() as i32, ty.floor() as i32);
                self.set_fg_color(c);
                self.status_hint = format!(
                    "Picked 3D surface color #{:02X}{:02X}{:02X}.",
                    c[0], c[1], c[2]
                );
            }
            return;
        }

        let is_mask = self.edit_mask || tool == BrushTool::Mask;
        let selected = self.layers.selected_layer();
        if selected.is_some_and(|l| l.locked) {
            self.status_hint = "Selected layer is locked (unlock in Layers tab to paint).".to_string();
            return;
        }
        let can_paint = selected.is_some_and(|l| {
            if is_mask {
                l.mask.is_some()
            } else {
                matches!(l.kind, LayerKind::Base | LayerKind::Paint)
            }
        });
        if !can_paint {
            self.status_hint = if is_mask {
                "Selected layer has no mask (+Mask in Layers tab first).".to_string()
            } else {
                "Select a Base or Paint layer to paint in 3D.".to_string()
            };
            return;
        }

        if self.tool_uses_2d_3d_paint_bridge() {
            if let Some([tx, ty]) = self.raycast_3d_screen_to_texel(pos, well_rect) {
                if tool == BrushTool::CloneStamp && self.clone_source.is_none() {
                    self.clone_source = Some([tx, ty]);
                    self.status_hint = format!(
                        "Clone source set on 3D surface at ({:.0}, {:.0}). Paint to clone.",
                        tx, ty
                    );
                    return;
                }
                self.painting_3d_active = true;
                self.painting_3d_uses_2d_bridge = true;
                self.handle_2d_press(tx, ty, raw_pressure);
            }
            return;
        }

        self.painting_3d_uses_2d_bridge = false;
        let target = if is_mask {
            PatchTarget::Mask
        } else {
            PatchTarget::Rgba
        };
        self.history
            .begin_tile_patch(&self.layers, self.layers.selected_index, target);
        self.painting_3d_active = true;
        let p = [pos.x, pos.y];
        self.last_paint_3d_screen_pos = Some(p);
        let vr = [
            well_rect.min.x,
            well_rect.min.y,
            well_rect.width(),
            well_rect.height(),
        ];
        let _ = self.paint_3d_stroke_screen_segment(p, p, vr, raw_pressure);
    }

    fn drag_3d_paint_stroke(&mut self, pos: Pos2, well_rect: Rect, raw_pressure: f32) {
        if !self.painting_3d_active {
            return;
        }
        if self.painting_3d_uses_2d_bridge {
            if let Some([tx, ty]) = self.raycast_3d_screen_to_texel(pos, well_rect) {
                self.handle_2d_drag(tx, ty, raw_pressure);
            }
            return;
        }
        let p1 = [pos.x, pos.y];
        let p0 = self.last_paint_3d_screen_pos.unwrap_or(p1);
        self.last_paint_3d_screen_pos = Some(p1);
        let vr = [
            well_rect.min.x,
            well_rect.min.y,
            well_rect.width(),
            well_rect.height(),
        ];
        let _ = self.paint_3d_stroke_screen_segment(p0, p1, vr, raw_pressure);
    }

    fn finish_3d_paint_stroke(&mut self) {
        if self.painting_3d_active {
            let used_bridge = self.painting_3d_uses_2d_bridge;
            self.painting_3d_active = false;
            self.painting_3d_uses_2d_bridge = false;
            self.last_paint_3d_screen_pos = None;
            if used_bridge {
                self.handle_2d_release(self.last_raw_pressure);
            } else {
                let _ = self.history.commit_tile_patch();
            }
        }
    }

    fn current_raw_pressure(&mut self, ctx: &egui::Context) -> f32 {
        #[cfg(windows)]
        if let Some(p) = win_pointer::active_pen_pressure() {
            self.last_raw_pressure = p;
            return p;
        }
        let touch_force = ctx.input(|i| {
            i.events.iter().rev().find_map(|ev| match ev {
                egui::Event::Touch {
                    force: Some(f), ..
                } => Some(f.clamp(0.0, 1.0)),
                _ => None,
            })
        });
        if let Some(f) = touch_force {
            self.last_raw_pressure = f;
            return f;
        }
        self.last_raw_pressure = 1.0;
        1.0
    }

    /// Context-aware viewport recenter (`F`): frames 2D canvas if hovering 2D well,
    /// frames 3D mesh if hovering 3D well, or frames both if outside both wells.
    pub fn recenter_viewport(&mut self, pointer_pos: Option<Pos2>) {
        let in_2d = pointer_pos.is_some_and(|p| {
            let r = self.last_layout_report.well_2d_rect;
            r.width() > 0.0 && r.height() > 0.0 && r.contains(p)
        });
        let in_3d = pointer_pos.is_some_and(|p| {
            let r = self.last_layout_report.well_3d_rect;
            r.width() > 0.0 && r.height() > 0.0 && r.contains(p)
        });

        let recenter_3d = |app: &mut Self| {
            if let Some((min_v, max_v)) = compute_scene_bounds(&app.meshes) {
                app.viewport.camera.frame_bounds(min_v, max_v);
            } else {
                app.viewport.camera.reset();
            }
            app.dirty_3d_tex = true;
        };

        if in_2d {
            self.zoom_2d = 1.0;
            self.pan_2d = [0.0, 0.0];
            self.status_hint = "2D viewport recentered (F).".to_string();
        } else if in_3d {
            recenter_3d(self);
            self.status_hint = "3D viewport recentered on mesh (F).".to_string();
        } else {
            recenter_3d(self);
            self.zoom_2d = 1.0;
            self.pan_2d = [0.0, 0.0];
            self.status_hint = "3D & 2D viewports recentered (F).".to_string();
        }
    }

    fn handle_global_shortcuts(&mut self, ctx: &egui::Context) {
        if self.tour.active || self.hub_ui.open {
            return;
        }
        // Handle modal key capture first
        if let Some(target_action) = self.capturing_action {
            let captured = ctx.input(|i| {
                if i.key_pressed(Key::Escape) {
                    return Some(Err(()));
                }
                for ev in &i.events {
                    if let egui::Event::Key {
                        key,
                        pressed: true,
                        repeat: false,
                        modifiers,
                        ..
                    } = ev
                    {
                        if let Some(code) = key_from_egui(*key) {
                            return Some(Ok(KeyBinding::with_mods(
                                code,
                                modifiers.ctrl || modifiers.command,
                                modifiers.shift,
                                modifiers.alt,
                            )));
                        }
                    }
                }
                None
            });
            match captured {
                Some(Err(())) => {
                    self.capturing_action = None;
                    self.status_hint = "Key rebind cancelled.".to_string();
                }
                Some(Ok(kb)) => {
                    self.controls.rebind(target_action, kb);
                    self.preferences.controls = self.controls.clone();
                    let pref_target = self
                        .preferences_path
                        .clone()
                        .unwrap_or_else(Preferences::default_config_path);
                    let pref_res = self.preferences.save_to_file(&pref_target);
                    let legacy_res = if self.preferences_path.is_none() {
                        self.controls
                            .save_to_file(&ControlBindings::default_config_path())
                    } else {
                        Ok(())
                    };
                    match (pref_res, legacy_res) {
                        (Ok(()), _) => {
                            self.status_hint = format!(
                                "Rebound {} -> {} (saved).",
                                action_label(target_action),
                                format_binding(kb)
                            );
                        }
                        (Err(e), _) => {
                            self.status_hint = format!("Rebound, but failed to save: {e}");
                        }
                    }
                    self.capturing_action = None;
                }
                None => {}
            }
            return;
        }

        if ctx.wants_keyboard_input() {
            return;
        }

        if ctx.input(|i| i.key_pressed(Key::Escape)) {
            if self.line_rect_start.is_some() || self.line_rect_cur.is_some() {
                self.line_rect_start = None;
                self.line_rect_cur = None;
                self.last_smoothed_pt = None;
                self.status_hint = "Cancelled Line/Rect preview.".to_string();
            } else if self.selection_2d.is_some() {
                self.clear_selection_2d();
                self.status_hint = "Cleared 2D selection.".to_string();
            } else if self.picking_rule_color_idx.is_some() {
                self.picking_rule_color_idx = None;
                self.status_hint = "Cancelled color rule pick.".to_string();
            }
        }

        let (pressed_bindings, pointer_hover): (Vec<(KeyBinding, bool)>, Option<Pos2>) =
            ctx.input(|i| {
                let mut out = Vec::new();
                for ev in &i.events {
                    if let egui::Event::Key {
                        key,
                        pressed: true,
                        repeat,
                        modifiers,
                        ..
                    } = ev
                    {
                        if let Some(code) = key_from_egui(*key) {
                            out.push((
                                KeyBinding::with_mods(
                                    code,
                                    modifiers.ctrl || modifiers.command,
                                    modifiers.shift,
                                    modifiers.alt,
                                ),
                                *repeat,
                            ));
                        }
                    }
                }
                (out, i.pointer.hover_pos().or_else(|| i.pointer.latest_pos()))
            });

        let pointer_in_2d = pointer_hover.is_some_and(|p| {
            let r = self.last_layout_report.well_2d_rect;
            r.width() > 0.0 && r.height() > 0.0 && r.contains(p)
        });
        let arrow_nudge_active = self.selection_2d.is_some()
            && (self.active_tool == BrushTool::SelectRect || pointer_in_2d);

        let fly_active = self.viewport.camera.nav_mode == NavMode::Fly || self.rmb_held_3d;
        for (kb, is_repeat) in pressed_bindings {
            if !is_repeat && kb == KeyBinding::new(KeyCode::F1) {
                if let Some(doc_id) = self.help_ui.hovered_doc_id_this_frame {
                    self.help_ui.open_doc(doc_id);
                    self.show_overview_modal = true;
                } else {
                    self.show_overview_modal = !self.show_overview_modal;
                }
                continue;
            }
            if arrow_nudge_active
                && !kb.ctrl
                && !kb.alt
                && matches!(
                    kb.key,
                    KeyCode::Left | KeyCode::Right | KeyCode::Up | KeyCode::Down
                )
            {
                let step = if kb.shift { 4 } else { 1 };
                let (dx, dy) = match kb.key {
                    KeyCode::Left => (-step, 0),
                    KeyCode::Right => (step, 0),
                    KeyCode::Up => (0, -step),
                    KeyCode::Down => (0, step),
                    _ => (0, 0),
                };
                self.nudge_selection_2d(dx, dy);
            }

            for action in self.controls.actions_for_key(kb) {
                let repeatable = matches!(
                    action,
                    ControlAction::BrushSizeUp
                        | ControlAction::BrushSizeDown
                        | ControlAction::BrushOpacityUp
                        | ControlAction::BrushOpacityDown
                        | ControlAction::BrushHardnessUp
                        | ControlAction::BrushHardnessDown
                        | ControlAction::BrushAngleCw
                        | ControlAction::BrushAngleCcw
                        | ControlAction::LightAzimPlus
                        | ControlAction::LightAzimMinus
                        | ControlAction::LightElevPlus
                        | ControlAction::LightElevMinus
                );
                if is_repeat && !repeatable {
                    continue;
                }
                if arrow_nudge_active
                    && matches!(
                        action,
                        ControlAction::LightAzimPlus
                            | ControlAction::LightAzimMinus
                            | ControlAction::LightElevPlus
                            | ControlAction::LightElevMinus
                    )
                {
                    continue;
                }
                if fly_active
                    && matches!(
                        action,
                        ControlAction::ToolPixel
                            | ControlAction::ToolSoft
                            | ControlAction::ToolAlpha
                            | ControlAction::ToolEraser
                            | ControlAction::ToolMask
                            | ControlAction::ToolFill
                            | ControlAction::ToolPicker
                            | ControlAction::QuickColorPick
                            | ControlAction::ToolLine
                            | ControlAction::ToolRect
                            | ControlAction::ToolEllipse
                            | ControlAction::ToolSmudge
                            | ControlAction::ToolGradient
                            | ControlAction::ToolSelectRect
                            | ControlAction::ToolCloneStamp
                    )
                {
                    continue;
                }
                match action {
                    ControlAction::Undo => self.undo(),
                    ControlAction::Redo => self.redo(),
                    ControlAction::SaveProject => self.action_save_project(false, Some(ctx)),
                    ControlAction::SaveProjectAs => self.action_save_project(true, Some(ctx)),
                    ControlAction::QuickReExport => self.quick_re_export_with_ctx(Some(ctx)),
                    ControlAction::CopySelection => {
                        self.copy_selection_2d();
                    }
                    ControlAction::PasteSelection => {
                        self.paste_selection_2d();
                    }
                    ControlAction::ClearSelection => {
                        self.clear_selection_2d();
                        self.status_hint = "Cleared 2D selection.".to_string();
                    }
                    ControlAction::CaptureScreenshot3D => {
                        self.trigger_screenshot_3d(Some(ctx));
                    }
                    ControlAction::SoloFinal => self.set_solo(ChannelId::Final),
                    ControlAction::SoloDiffuse => self.set_solo(ChannelId::Diffuse),
                    ControlAction::SoloHeight => self.set_solo(ChannelId::Height),
                    ControlAction::SoloNormal => self.set_solo(ChannelId::Normal),
                    ControlAction::SoloRoughness => self.set_solo(ChannelId::Roughness),
                    ControlAction::SoloMetallic => self.set_solo(ChannelId::Metallic),
                    ControlAction::SoloAo => self.set_solo(ChannelId::Ao),
                    ControlAction::SoloEmission => self.set_solo(ChannelId::Emission),
                    ControlAction::ToolPixel => {
                        self.finish_active_stroke();
                        self.active_tool = BrushTool::PixelHard;
                    }
                    ControlAction::ToolSoft => {
                        self.finish_active_stroke();
                        self.active_tool = BrushTool::Soft;
                    }
                    ControlAction::ToolAlpha => {
                        self.finish_active_stroke();
                        self.active_tool = BrushTool::AlphaStamp;
                    }
                    ControlAction::ToolEraser => {
                        self.finish_active_stroke();
                        self.active_tool = BrushTool::Eraser;
                    }
                    ControlAction::ToolMask => {
                        self.finish_active_stroke();
                        self.active_tool = BrushTool::Mask;
                    }
                    ControlAction::ToolFill => {
                        self.finish_active_stroke();
                        self.active_tool = BrushTool::FloodFill;
                    }
                    ControlAction::ToolPicker | ControlAction::QuickColorPick => {
                        self.finish_active_stroke();
                        self.active_tool = BrushTool::Eyedropper;
                    }
                    ControlAction::ToolLine => {
                        self.finish_active_stroke();
                        self.active_tool = BrushTool::Line;
                    }
                    ControlAction::ToolRect => {
                        self.finish_active_stroke();
                        self.active_tool = BrushTool::Rect;
                    }
                    ControlAction::ToolEllipse => {
                        self.finish_active_stroke();
                        self.active_tool = BrushTool::Ellipse;
                    }
                    ControlAction::ToolSmudge => {
                        self.finish_active_stroke();
                        self.active_tool = BrushTool::Smudge;
                    }
                    ControlAction::ToolGradient => {
                        self.finish_active_stroke();
                        self.active_tool = BrushTool::Gradient;
                    }
                    ControlAction::ToolSelectRect => {
                        self.finish_active_stroke();
                        self.active_tool = BrushTool::SelectRect;
                    }
                    ControlAction::ToolCloneStamp => {
                        self.finish_active_stroke();
                        self.active_tool = BrushTool::CloneStamp;
                    }
                    ControlAction::BrushSizeUp => {
                        let s = self.brush_size;
                        let step = if s < 16.0 {
                            1.0
                        } else if s < 64.0 {
                            4.0
                        } else {
                            (s * 0.15).round().max(8.0)
                        };
                        self.brush_size = (s + step).clamp(1.0, 512.0);
                        self.status_hint = format!("Brush Size: {:.0}px", self.brush_size);
                    }
                    ControlAction::BrushSizeDown => {
                        let s = self.brush_size;
                        let step = if s <= 16.0 {
                            1.0
                        } else if s <= 64.0 {
                            4.0
                        } else {
                            (s * 0.15).round().max(8.0)
                        };
                        self.brush_size = (s - step).clamp(1.0, 512.0);
                        self.status_hint = format!("Brush Size: {:.0}px", self.brush_size);
                    }
                    ControlAction::BrushOpacityUp => {
                        self.brush_opacity = (self.brush_opacity + 0.10).clamp(0.05, 1.0);
                        self.status_hint =
                            format!("Brush Flow / Opacity: {:.0}%", self.brush_opacity * 100.0);
                    }
                    ControlAction::BrushOpacityDown => {
                        self.brush_opacity = (self.brush_opacity - 0.10).clamp(0.05, 1.0);
                        self.status_hint =
                            format!("Brush Flow / Opacity: {:.0}%", self.brush_opacity * 100.0);
                    }
                    ControlAction::BrushHardnessUp => {
                        self.brush_options.hardness =
                            (self.brush_options.hardness + 0.10).clamp(0.05, 1.0);
                        self.status_hint = format!(
                            "Brush Hardness: {:.0}%",
                            self.brush_options.hardness * 100.0
                        );
                    }
                    ControlAction::BrushHardnessDown => {
                        self.brush_options.hardness =
                            (self.brush_options.hardness - 0.10).clamp(0.05, 1.0);
                        self.status_hint = format!(
                            "Brush Hardness: {:.0}%",
                            self.brush_options.hardness * 100.0
                        );
                    }
                    ControlAction::BrushAngleCw => {
                        self.brush_options.alpha_rotation_deg =
                            wrap_angle_deg(self.brush_options.alpha_rotation_deg + 15.0);
                        self.status_hint = format!(
                            "Brush Angle: {:.0} deg",
                            self.brush_options.alpha_rotation_deg
                        );
                    }
                    ControlAction::BrushAngleCcw => {
                        self.brush_options.alpha_rotation_deg =
                            wrap_angle_deg(self.brush_options.alpha_rotation_deg - 15.0);
                        self.status_hint = format!(
                            "Brush Angle: {:.0} deg",
                            self.brush_options.alpha_rotation_deg
                        );
                    }
                    ControlAction::ToggleSymmetryX => {
                        self.brush_options.symmetry_x = !self.brush_options.symmetry_x;
                        self.status_hint = format!(
                            "Symmetry X: {}",
                            if self.brush_options.symmetry_x { "ON" } else { "OFF" }
                        );
                    }
                    ControlAction::SwapColors => self.swap_fg_bg(),
                    ControlAction::ToggleNavMode => {
                        self.viewport.camera.toggle_nav_mode();
                        self.dirty_3d_tex = true;
                        self.status_hint =
                            format!("Camera mode: {:?}.", self.viewport.camera.nav_mode);
                    }
                    ControlAction::ResetCamera => {
                        self.viewport.camera.reset();
                        self.dirty_3d_tex = true;
                        self.status_hint = "Camera reset.".to_string();
                    }
                    ControlAction::FocusViewport => {
                        self.recenter_viewport(pointer_hover);
                    }
                    ControlAction::ToggleFullscreen => {
                        self.toggle_fullscreen(ctx);
                    }
                    ControlAction::LightAzimPlus => {
                        self.viewport.rotate_light(0.15, 0.0);
                        self.dirty_3d_tex = true;
                    }
                    ControlAction::LightAzimMinus => {
                        self.viewport.rotate_light(-0.15, 0.0);
                        self.dirty_3d_tex = true;
                    }
                    ControlAction::LightElevPlus => {
                        self.viewport.rotate_light(0.0, 0.12);
                        self.dirty_3d_tex = true;
                    }
                    ControlAction::LightElevMinus => {
                        self.viewport.rotate_light(0.0, -0.12);
                        self.dirty_3d_tex = true;
                    }
                    _ => {}
                }
            }
        }

        // Continuous Fly navigation (when in Fly mode or holding RMB over 3D viewport)
        if self.viewport.camera.nav_mode == NavMode::Fly || self.rmb_held_3d {
            let is_down = |act: ControlAction| -> bool {
                let b = self.controls.binding_for(act);
                if let Some(ek) = egui_key_from_code(b.key) {
                    ctx.input(|i| {
                        i.key_down(ek)
                            && (i.modifiers.ctrl || i.modifiers.command) == b.ctrl
                            && i.modifiers.shift == b.shift
                            && i.modifiers.alt == b.alt
                    })
                } else {
                    false
                }
            };
            let fwd = (if is_down(ControlAction::FlyForward) {
                1.0
            } else {
                0.0
            }) - (if is_down(ControlAction::FlyBackward) {
                1.0
            } else {
                0.0
            });
            let right = (if is_down(ControlAction::FlyRight) {
                1.0
            } else {
                0.0
            }) - (if is_down(ControlAction::FlyLeft) {
                1.0
            } else {
                0.0
            });
            let up = (if is_down(ControlAction::FlyUp) {
                1.0
            } else {
                0.0
            }) - (if is_down(ControlAction::FlyDown) {
                1.0
            } else {
                0.0
            });

            if fwd != 0.0 || right != 0.0 || up != 0.0 {
                if self.viewport.camera.nav_mode != NavMode::Fly {
                    self.viewport.camera.toggle_nav_mode();
                }
                let dt = ctx.input(|i| i.stable_dt).clamp(0.001, 0.05);
                self.viewport.camera.fly_step(fwd, right, up, dt);
                self.dirty_3d_tex = true;
                ctx.request_repaint();
            }
        }
    }

    fn ensure_2d_texture(&mut self, ctx: &egui::Context) {
        if !self.dirty_2d_tex && self.tex_2d.is_some() {
            return;
        }
        let is_proxy = self.proxy_maps.is_some();
        let active_maps = self.proxy_maps.as_ref().unwrap_or(&self.cached_maps);
        let w = active_maps.width as usize;
        let h = active_maps.height as usize;
        let opts = if self.viewport.nearest_filter {
            TextureOptions::NEAREST
        } else {
            TextureOptions::LINEAR
        };

        let can_partial = self.tex_2d.is_some()
            && self.dirty_2d_rect.is_some()
            && self.last_2d_tex_size == [w as u32, h as u32]
            && self.last_2d_solo == self.viewport.solo
            && self.last_2d_was_proxy == is_proxy;

        if can_partial {
            if let (Some(tex), Some(rect)) = (&mut self.tex_2d, self.dirty_2d_rect) {
                if w > 0 && h > 0 && rect[2] > 0 && rect[3] > 0 {
                    let x0 = rect[0].min((w as u32) - 1);
                    let y0 = rect[1].min((h as u32) - 1);
                    let x1 = rect[0].saturating_add(rect[2]).min(w as u32);
                    let y1 = rect[1].saturating_add(rect[3]).min(h as u32);
                    let rw = x1.saturating_sub(x0) as usize;
                    let rh = y1.saturating_sub(y0) as usize;
                    if rw > 0 && rh > 0 {
                        let sub_rgba =
                            crate::pbr::solo_channel_rect(active_maps, self.viewport.solo, rect);
                        let img = ColorImage::from_rgba_unmultiplied([rw, rh], &sub_rgba);
                        tex.set_partial(
                            [x0 as usize, y0 as usize],
                            ImageData::Color(std::sync::Arc::new(img)),
                            opts,
                        );
                        self.dirty_2d_tex = false;
                        self.dirty_2d_rect = None;
                        return;
                    }
                }
            }
        }

        let rgba = solo_channel_rgba(active_maps, self.viewport.solo);
        let img = ColorImage::from_rgba_unmultiplied([w, h], &rgba);
        match &mut self.tex_2d {
            Some(tex) => tex.set(ImageData::Color(std::sync::Arc::new(img)), opts),
            None => {
                self.tex_2d = Some(ctx.load_texture("viewport_2d", img, opts));
            }
        }
        self.last_2d_tex_size = [w as u32, h as u32];
        self.last_2d_solo = self.viewport.solo;
        self.last_2d_was_proxy = is_proxy;
        self.dirty_2d_tex = false;
        self.dirty_2d_rect = None;
    }

    fn ensure_2d_compare_texture(&mut self, ctx: &egui::Context, channel: ChannelId) {
        let active_maps = self.proxy_maps.as_ref().unwrap_or(&self.cached_maps);
        let w = active_maps.width as usize;
        let h = active_maps.height as usize;
        let needs = self.tex_2d_compare.is_none()
            || self.last_2d_compare_ch != Some(channel)
            || self
                .tex_2d_compare
                .as_ref()
                .map(|t| t.size() != [w, h])
                .unwrap_or(true)
            || self.dirty_2d_tex;
        if !needs {
            return;
        }
        let rgba = solo_channel_rgba(active_maps, channel);
        let img = ColorImage::from_rgba_unmultiplied([w, h], &rgba);
        let opts = if self.viewport.nearest_filter {
            TextureOptions::NEAREST
        } else {
            TextureOptions::LINEAR
        };
        match &mut self.tex_2d_compare {
            Some(tex) => tex.set(ImageData::Color(std::sync::Arc::new(img)), opts),
            None => {
                self.tex_2d_compare = Some(ctx.load_texture("viewport_2d_compare", img, opts));
            }
        }
        self.last_2d_compare_ch = Some(channel);
    }

    fn ensure_uv_checker_maps(&mut self) -> &PbrMaps {
        let w = self.cached_maps.width.max(64);
        let h = self.cached_maps.height.max(64);
        let needs_rebuild = self
            .uv_checker_maps
            .as_ref()
            .map(|m| m.width != w || m.height != h)
            .unwrap_or(true);
        if needs_rebuild {
            let n = (w as usize) * (h as usize);
            let mut diffuse = Vec::with_capacity(n * 4);
            let tile = (w.min(h) / 16).max(4);
            for y in 0..h {
                for x in 0..w {
                    let gx = x / tile;
                    let gy = y / tile;
                    let dark = ((gx + gy) & 1) == 0;
                    let border = (x % tile == 0) || (y % tile == 0);
                    let (r, g, b) = if border {
                        (40u8, 180u8, 220u8)
                    } else if dark {
                        (52, 56, 66)
                    } else {
                        (212, 214, 222)
                    };
                    diffuse.extend_from_slice(&[r, g, b, 255]);
                }
            }
            self.uv_checker_maps = Some(PbrMaps {
                width: w,
                height: h,
                diffuse,
                height_map: vec![0.5; n],
                normal: vec![[0.0, 0.0, 1.0]; n],
                roughness: vec![0.82; n],
                metallic: vec![0.0; n],
                ao: vec![1.0; n],
                emission: vec![[0.0, 0.0, 0.0]; n],
            });
        }
        self.uv_checker_maps.as_ref().unwrap()
    }

    fn ensure_3d_texture(&mut self, ctx: &egui::Context, target_w: u32, target_h: u32) {
        let rw = target_w.clamp(1, 2048);
        let rh = target_h.clamp(1, 2048);
        if !self.dirty_3d_tex
            && self.tex_3d.is_some()
            && self.last_3d_render_size == [rw, rh]
        {
            return;
        }
        let bg = self.effective_3d_bg_rgb();
        let use_checker = self.viewport_options.uv_checker_overlay;
        if use_checker {
            let _ = self.ensure_uv_checker_maps();
        }
        let active_maps: &PbrMaps = if use_checker {
            self.uv_checker_maps.as_ref().unwrap()
        } else {
            self.proxy_maps.as_ref().unwrap_or(&self.cached_maps)
        };
        let rgba = crate::renderer3d::render_scene_rgba_ex(
            &self.meshes,
            active_maps,
            &self.viewport,
            &self.viewport_options,
            &self.material_channels,
            rw,
            rh,
            bg,
        );
        self.cpu_3d_rasterize_count += 1;
        let img = ColorImage::from_rgba_unmultiplied([rw as usize, rh as usize], &rgba);
        let opts = TextureOptions {
            magnification: if self.viewport.nearest_filter {
                TextureFilter::Nearest
            } else {
                TextureFilter::Linear
            },
            minification: TextureFilter::Linear,
            ..Default::default()
        };
        match &mut self.tex_3d {
            Some(tex) => tex.set(ImageData::Color(std::sync::Arc::new(img)), opts),
            None => {
                self.tex_3d = Some(ctx.load_texture("viewport_3d", img, opts));
            }
        }
        self.last_3d_render_size = [rw, rh];
        self.dirty_3d_tex = false;
    }

    fn ensure_alpha_thumb(&mut self, ctx: &egui::Context, idx: usize) -> Option<TextureHandle> {
        if idx >= self.alphas.len() {
            return None;
        }
        if self.alpha_thumbs.len() < self.alphas.len() {
            self.alpha_thumbs.resize(self.alphas.len(), None);
        }
        if self.alpha_thumbs[idx].is_none() {
            let alpha = &self.alphas[idx];
            let mut rgba = Vec::with_capacity((alpha.width * alpha.height * 4) as usize);
            for &v in &alpha.mask {
                let b = (v.clamp(0.0, 1.0) * 255.0).round() as u8;
                rgba.extend_from_slice(&[b, b, b, 255]);
            }
            let img = ColorImage::from_rgba_unmultiplied(
                [alpha.width as usize, alpha.height as usize],
                &rgba,
            );
            let tex = ctx.load_texture(
                format!("alpha_thumb_{idx}"),
                img,
                TextureOptions::NEAREST,
            );
            self.alpha_thumbs[idx] = Some(tex);
        }
        self.alpha_thumbs[idx].clone()
    }

    fn ensure_alpha_mask_thumb(&mut self, ctx: &egui::Context, idx: usize) -> Option<TextureHandle> {
        if idx >= self.alphas.len() {
            return None;
        }
        if self.alpha_mask_thumbs.len() < self.alphas.len() {
            self.alpha_mask_thumbs.resize(self.alphas.len(), None);
        }
        if self.alpha_mask_thumbs[idx].is_none() {
            let alpha = &self.alphas[idx];
            let mut rgba = Vec::with_capacity((alpha.width * alpha.height * 4) as usize);
            for &v in &alpha.mask {
                let a = (v.clamp(0.0, 1.0) * 255.0).round() as u8;
                rgba.extend_from_slice(&[255, 255, 255, a]);
            }
            let img = ColorImage::from_rgba_unmultiplied(
                [alpha.width as usize, alpha.height as usize],
                &rgba,
            );
            let tex = ctx.load_texture(
                format!("alpha_mask_thumb_{idx}"),
                img,
                TextureOptions::LINEAR,
            );
            self.alpha_mask_thumbs[idx] = Some(tex);
        }
        self.alpha_mask_thumbs[idx].clone()
    }

    fn active_brush_alpha(&self, tool: BrushTool) -> Option<BrushAlpha> {
        if tool == BrushTool::AlphaStamp {
            self.alphas.get(self.selected_alpha).cloned()
        } else {
            None
        }
    }

    fn pick_visible_color(&self, x: i32, y: i32) -> [u8; 4] {
        let w = self.cached_maps.width as i32;
        let h = self.cached_maps.height as i32;
        if w <= 0 || h <= 0 {
            return self.layers.pick_color(x, y, self.seamless_paint);
        }
        let (px, py) = if self.seamless_paint {
            (x.rem_euclid(w) as usize, y.rem_euclid(h) as usize)
        } else {
            (x.clamp(0, w - 1) as usize, y.clamp(0, h - 1) as usize)
        };
        let idx = (py * (w as usize) + px) * 4;
        let rgba = match self.viewport.solo {
            ChannelId::Final | ChannelId::Diffuse => &self.cached_maps.diffuse,
            other => return {
                let solo = solo_channel_rgba(&self.cached_maps, other);
                if idx + 3 < solo.len() {
                    [solo[idx], solo[idx + 1], solo[idx + 2], solo[idx + 3]]
                } else {
                    self.layers.pick_color(x, y, self.seamless_paint)
                }
            },
        };
        if idx + 3 < rgba.len() {
            [rgba[idx], rgba[idx + 1], rgba[idx + 2], rgba[idx + 3]]
        } else {
            self.layers.pick_color(x, y, self.seamless_paint)
        }
    }

    fn set_layout_mode(&mut self, mode: WorkspaceLayoutMode) {
        self.layout_mode = mode;
        if self.preferences.general.remember_layout {
            self.preferences.general.layout_mode = mode;
            self.persist_preferences_if_configured();
        }
        self.status_hint = format!("Layout mode: {mode:?}.");
    }

    fn render_menu_and_context_bars(&mut self, ctx: &egui::Context, pal: &ThemePalette) {
        let narrow_win = ctx.screen_rect().width() < 600.0;
        let top_chrome_resp = egui::TopBottomPanel::top("top_chrome")
            .frame(
                egui::Frame::none()
                    .fill(pal.bg_panel)
                    .inner_margin(egui::Margin::symmetric(6.0, 3.0)),
            )
            .show(ctx, |ui| {
                if narrow_win {
                    ui.spacing_mut().slider_width = 54.0;
                    ui.spacing_mut().combo_width = 76.0;
                }
                // Title / Theme Row
                let render_title_row = |ui: &mut egui::Ui, app: &mut PbrBuddyApp| {
                    ui.label(
                        egui::RichText::new("PB")
                            .monospace()
                            .strong()
                            .color(pal.accent)
                            .background_color(pal.bg_deep),
                    );
                    ui.label(
                        egui::RichText::new(format!(
                            "PBRBuddy — {}{}.pbrb",
                            app.project_name,
                            if app.dirty_project { "*" } else { "" }
                        ))
                        .strong()
                        .color(pal.text_main),
                    );
                    ui.label(
                        egui::RichText::new(format!(
                            "{}x{} | R16 | {}",
                            app.layers.width,
                            app.layers.height,
                            if app.viewport.nearest_filter {
                                "Nearest"
                            } else {
                                "Linear"
                            }
                        ))
                        .monospace()
                        .color(pal.accent)
                        .background_color(pal.bg_well),
                    );

                    ui.separator();
                    ui.label(egui::RichText::new("Theme:").color(pal.text_muted));
                    egui::ComboBox::from_id_salt("theme_selector")
                        .selected_text(theme_label(app.theme))
                        .show_ui(ui, |ui| {
                            for t in all_themes() {
                                if ui
                                    .selectable_label(app.theme == t, theme_label(t))
                                    .clicked()
                                {
                                    app.set_theme(t);
                                    app.sync_vgui_style(ctx);
                                }
                            }
                        });

                    let mut neutral = app.neutral_surround;
                    if ui
                        .checkbox(&mut neutral, "Neutral (#505050)")
                        .on_hover_text("Force mid-gray #505050 viewport surround for color accuracy")
                        .changed()
                    {
                        app.neutral_surround = neutral;
                        app.preferences.ui.neutral_surround = neutral;
                        app.dirty_3d_tex = true;
                        app.persist_preferences_if_configured();
                        app.status_hint = if neutral {
                            "Neutral #505050 viewport surround enabled.".to_string()
                        } else {
                            "Theme viewport surround restored.".to_string()
                        };
                    }
                };
                if narrow_win {
                    egui::ScrollArea::horizontal()
                        .id_salt("top_title_scroll")
                        .min_scrolled_width(0.0)
                        .scroll_bar_visibility(egui::scroll_area::ScrollBarVisibility::AlwaysHidden)
                        .show(ui, |ui| {
                            ui.horizontal(|ui| render_title_row(ui, self));
                        });
                } else {
                    ui.horizontal_wrapped(|ui| render_title_row(ui, self));
                }

                ui.separator();

                // Menu Bar
                let menu_bar_resp = egui::menu::bar(ui, |ui| {
                    ui.menu_button("File", |ui| {
                        if ui.button("Project Hub...").clicked() {
                            self.hub_ui.invalidate_cache();
                            self.hub_ui.open = true;
                            ui.close_menu();
                        }
                        if ui.button("New Project").clicked() {
                            self.request_new_project_with_guard();
                            ui.close_menu();
                        }
                        if ui.button("Open .pbrb...").clicked() {
                            self.action_open_project(ctx);
                            ui.close_menu();
                        }
                        let recents = self.preferences.general.recent_projects.clone();
                        ui.menu_button("Recent Projects", |ui| {
                            if recents.is_empty() {
                                ui.label(
                                    egui::RichText::new("(No recent projects)")
                                        .small()
                                        .color(pal.text_muted),
                                );
                            } else {
                                for p in &recents {
                                    let label = p
                                        .file_name()
                                        .map(|s| s.to_string_lossy().to_string())
                                        .unwrap_or_else(|| p.display().to_string());
                                    if ui
                                        .button(label)
                                        .on_hover_text(p.display().to_string())
                                        .clicked()
                                    {
                                        if let Err(e) = self.load_project_from_path(p, Some(ctx)) {
                                            self.status_hint = format!("Open error: {e}");
                                        }
                                        ui.close_menu();
                                    }
                                }
                                ui.separator();
                                if ui.button("Clear Recent").clicked() {
                                    self.preferences.general.recent_projects.clear();
                                    self.persist_preferences_if_configured();
                                    ui.close_menu();
                                }
                            }
                        });
                        if menu_button_with_shortcut(
                            ui,
                            "Save .pbrb",
                            format_binding(self.controls.binding_for(ControlAction::SaveProject)),
                        )
                        .clicked()
                        {
                            self.action_save_project(false, Some(ctx));
                            ui.close_menu();
                        }
                        if menu_button_with_shortcut(
                            ui,
                            "Save .pbrb As...",
                            format_binding(self.controls.binding_for(ControlAction::SaveProjectAs)),
                        )
                        .clicked()
                        {
                            self.action_save_project(true, Some(ctx));
                            ui.close_menu();
                        }
                        ui.separator();
                        if ui.button("Import Base Texture...").clicked() {
                            self.action_import_base_texture(false, Some(ctx));
                            ui.close_menu();
                        }
                        if ui.button("Add Base Layer from Image...").clicked() {
                            self.action_import_base_texture(true, Some(ctx));
                            ui.close_menu();
                        }
                        if ui.button("Generate Procedural Texture...").clicked() {
                            self.show_generator_modal = true;
                            ui.close_menu();
                        }
                        ui.separator();
                        if menu_button_with_shortcut(
                            ui,
                            "Quick Re-Export",
                            format_binding(
                                self.controls.binding_for(ControlAction::QuickReExport),
                            ),
                        )
                        .clicked()
                        {
                            self.quick_re_export_with_ctx(Some(ctx));
                            ui.close_menu();
                        }
                        if ui.button("Go to Export Tab").clicked() {
                            self.inspector_tab = InspectorTab::Export;
                            ui.close_menu();
                        }
                    });

                    ui.menu_button("Edit", |ui| {
                        if ui
                            .add_enabled(
                                self.history.can_undo(),
                                egui::Button::new("Undo").shortcut_text(format_binding(
                                    self.controls.binding_for(ControlAction::Undo),
                                )),
                            )
                            .clicked()
                        {
                            self.undo();
                            ui.close_menu();
                        }
                        if ui
                            .add_enabled(
                                self.history.can_redo(),
                                egui::Button::new("Redo").shortcut_text(format_binding(
                                    self.controls.binding_for(ControlAction::Redo),
                                )),
                            )
                            .clicked()
                        {
                            self.redo();
                            ui.close_menu();
                        }
                        ui.separator();
                        if ui.button("Preferences...").clicked() {
                            self.show_preferences_modal = true;
                            ui.close_menu();
                        }
                        if ui.button("Controls Config (Rebind)...").clicked() {
                            self.show_controls_modal = true;
                            ui.close_menu();
                        }
                    });

                    ui.menu_button("View", |ui| {
                        ui.menu_button("Layout", |ui| {
                            for (mode, lbl) in [
                                (WorkspaceLayoutMode::SplitHorizontal, "Split Horizontal"),
                                (WorkspaceLayoutMode::SplitVertical, "Split Vertical"),
                                (WorkspaceLayoutMode::Viewport3DOnly, "3D Viewport Only"),
                                (WorkspaceLayoutMode::Viewport2DOnly, "2D Canvas Only"),
                            ] {
                                if ui.selectable_label(self.layout_mode == mode, lbl).clicked() {
                                    self.set_layout_mode(mode);
                                    ui.close_menu();
                                }
                            }
                        });
                        ui.menu_button("Theme", |ui| {
                            for t in all_themes() {
                                if ui
                                    .selectable_label(self.theme == t, theme_label(t))
                                    .clicked()
                                {
                                    self.set_theme(t);
                                    self.sync_vgui_style(ctx);
                                    ui.close_menu();
                                }
                            }
                        });
                        if ui
                            .checkbox(&mut self.neutral_surround, "Color Neutrality (#505050)")
                            .clicked()
                        {
                            self.preferences.ui.neutral_surround = self.neutral_surround;
                            self.dirty_3d_tex = true;
                            self.persist_preferences_if_configured();
                            ui.close_menu();
                        }
                        if menu_button_with_shortcut(
                            ui,
                            "Frame 3D Mesh",
                            format_binding(
                                self.controls.binding_for(ControlAction::FocusViewport),
                            ),
                        )
                        .clicked()
                        {
                            if let Some((min_v, max_v)) = compute_scene_bounds(&self.meshes) {
                                self.viewport.camera.frame_bounds(min_v, max_v);
                                self.dirty_3d_tex = true;
                            }
                            ui.close_menu();
                        }
                        if menu_button_with_shortcut(
                            ui,
                            "Reset 3D Camera",
                            format_binding(
                                self.controls.binding_for(ControlAction::ResetCamera),
                            ),
                        )
                        .clicked()
                        {
                            self.viewport.camera.reset();
                            self.dirty_3d_tex = true;
                            ui.close_menu();
                        }
                        if ui
                            .add(
                                egui::Button::new("Fullscreen")
                                    .selected(self.is_fullscreen)
                                    .shortcut_text(format_binding(
                                        self.controls.binding_for(ControlAction::ToggleFullscreen),
                                    )),
                            )
                            .clicked()
                        {
                            self.toggle_fullscreen(ctx);
                            ui.close_menu();
                        }
                        if menu_button_with_shortcut(ui, "Overview & Workflow", "F1").clicked() {
                            self.show_overview_modal = true;
                            ui.close_menu();
                        }
                        ui.separator();
                        ui.menu_button("Panels & Docking", |ui| {
                            ui.label(egui::RichText::new("Tools & Palette").strong());
                            for (mode, label) in [
                                (PanelDockMode::DockLeft, "Dock Left"),
                                (PanelDockMode::DockRight, "Dock Right"),
                                (PanelDockMode::Floating, "Float Window"),
                                (PanelDockMode::Hidden, "Hide"),
                            ] {
                                if ui
                                    .selectable_label(self.tools_panel_dock == mode, label)
                                    .clicked()
                                {
                                    self.set_tools_panel_dock(mode);
                                    ui.close_menu();
                                }
                            }
                            ui.separator();
                            ui.label(egui::RichText::new("Inspector").strong());
                            for (mode, label) in [
                                (PanelDockMode::DockRight, "Dock Right"),
                                (PanelDockMode::DockLeft, "Dock Left"),
                                (PanelDockMode::Floating, "Float Window"),
                                (PanelDockMode::Hidden, "Hide"),
                            ] {
                                if ui
                                    .selectable_label(self.inspector_panel_dock == mode, label)
                                    .clicked()
                                {
                                    self.set_inspector_panel_dock(mode);
                                    ui.close_menu();
                                }
                            }
                            ui.separator();
                            if ui.button("Swap Side Panels").clicked() {
                                self.swap_side_panels();
                                ui.close_menu();
                            }
                            if ui.button("Reset Dock Layout").clicked() {
                                self.reset_dock_layout();
                                ui.close_menu();
                            }
                        });
                    });

                    ui.menu_button("Mesh", |ui| {
                        for (prim, label) in [
                            (MeshPrimitive::Cube, "Primitive: Cube"),
                            (MeshPrimitive::Sphere, "Primitive: Sphere"),
                            (MeshPrimitive::Plane, "Primitive: Plane"),
                            (MeshPrimitive::Cylinder, "Primitive: Cylinder"),
                            (MeshPrimitive::Torus, "Primitive: Torus"),
                        ] {
                            let active = self.custom_mesh_name.is_none()
                                && self.viewport.mesh_primitive == prim;
                            if ui.selectable_label(active, label).clicked() {
                                self.select_primitive(prim);
                                ui.close_menu();
                            }
                        }
                        ui.separator();
                        if ui.button("Import .obj / .glb / .gltf...").clicked() {
                            self.action_import_model(Some(ctx));
                            ui.close_menu();
                        }
                    });

                    ui.menu_button("Help", |ui| {
                        use crate::ui_help::HelpTopic;
                        if ui.button("Take the Tour").clicked() {
                            self.start_tour();
                            ui.close_menu();
                        }
                        ui.separator();
                        if menu_button_with_shortcut(ui, "Quick Start Guide", "F1").clicked() {
                            self.open_help_topic(HelpTopic::QuickStart);
                            ui.close_menu();
                        }
                        if ui.button("PBR & Color-Mask Rules").clicked() {
                            self.open_help_topic(HelpTopic::PbrAndRules);
                            ui.close_menu();
                        }
                        if ui.button("2D / 3D Painting & Seamless").clicked() {
                            self.open_help_topic(HelpTopic::PaintingAndSeamless);
                            ui.close_menu();
                        }
                        if ui.button("Retro Filters & Palettes").clicked() {
                            self.open_help_topic(HelpTopic::RetroAndPalettes);
                            ui.close_menu();
                        }
                        if ui.button("3D Viewport, POM & Lighting").clicked() {
                            self.open_help_topic(HelpTopic::Viewport3D);
                            ui.close_menu();
                        }
                        if ui.button("Exporting (Godot, Blender, Batch)").clicked() {
                            self.open_help_topic(HelpTopic::Exporting);
                            ui.close_menu();
                        }
                        ui.separator();
                        if ui.button("Keyboard Shortcuts & Controls").clicked() {
                            self.open_help_topic(HelpTopic::Shortcuts);
                            ui.close_menu();
                        }
                        if ui.button("About & CC0 Attributions").clicked() {
                            self.open_help_topic(HelpTopic::About);
                            ui.close_menu();
                        }
                    });
                });
                self.tour_rects.menu_bar = menu_bar_resp.response.rect;

                ui.separator();

                // Context Toolbar
                let render_context_toolbar = |ui: &mut egui::Ui, app: &mut PbrBuddyApp| {
                    let undo_lbl = format!("Undo ({})", app.history.undo_stack.len());
                    if ui
                        .add_enabled(app.history.can_undo(), egui::Button::new(undo_lbl))
                        .clicked()
                    {
                        app.undo();
                    }
                    let redo_lbl = format!("Redo ({})", app.history.redo_stack.len());
                    if ui
                        .add_enabled(app.history.can_redo(), egui::Button::new(redo_lbl))
                        .clicked()
                    {
                        app.redo();
                    }
                    ui.separator();

                    let load_base_resp = crate::ui_help::with_doc_tooltip(
                        vgui_button(ui, "Load Base", false, pal),
                        "quick_start",
                        &app.controls,
                        &mut app.help_ui,
                        pal,
                    );
                    if load_base_resp.clicked() {
                        app.action_import_base_texture(false, Some(ctx));
                    }
                    ui.separator();

                    ui.label(egui::RichText::new("Size").color(pal.text_muted));
                    ui.add(
                        egui::Slider::new(&mut app.brush_size, 1.0..=512.0)
                            .logarithmic(true)
                            .step_by(1.0)
                            .show_value(false),
                    );
                    ui.label(
                        egui::RichText::new(format!("{}px", app.brush_size as i32))
                            .monospace()
                            .color(pal.accent),
                    );

                    ui.label(egui::RichText::new("Opacity").color(pal.text_muted));
                    ui.add(
                        egui::Slider::new(&mut app.brush_opacity, 0.05..=1.0).show_value(false),
                    );
                    ui.label(
                        egui::RichText::new(format!(
                            "{}%",
                            (app.brush_opacity * 100.0).round() as i32
                        ))
                        .monospace()
                        .color(pal.accent),
                    );

                    ui.separator();
                    let seamless_resp = crate::ui_help::with_doc_tooltip(
                        vgui_button(ui, "Seamless", app.seamless_paint, pal),
                        "tool_symmetry_seamless",
                        &app.controls,
                        &mut app.help_ui,
                        pal,
                    );
                    if seamless_resp.clicked() {
                        app.seamless_paint = !app.seamless_paint;
                        app.channel_params.seamless = app.seamless_paint;
                        app.mark_maps_dirty();
                    }

                    let filt_lbl = if app.viewport.nearest_filter {
                        "Nearest"
                    } else {
                        "Linear"
                    };
                    if vgui_button(ui, filt_lbl, app.viewport.nearest_filter, pal)
                        .on_hover_text("Toggle Nearest-Neighbor (retro) vs Linear filtering")
                        .clicked()
                    {
                        app.viewport.nearest_filter = !app.viewport.nearest_filter;
                        app.dirty_2d_tex = true;
                        app.dirty_3d_tex = true;
                    }

                    let tile_lbl = format!(
                        "Tile: {}x{}",
                        app.viewport.tiling as i32, app.viewport.tiling as i32
                    );
                    if vgui_button(ui, &tile_lbl, app.viewport.tiling > 1.0, pal).clicked() {
                        app.viewport.tiling = if app.viewport.tiling >= 4.0 {
                            1.0
                        } else {
                            (app.viewport.tiling.floor() + 1.0).clamp(1.0, 4.0)
                        };
                        app.dirty_3d_tex = true;
                    }

                    ui.separator();
                    ui.label(egui::RichText::new("Layout:").color(pal.text_muted));
                    let layout_lbl = match app.layout_mode {
                        WorkspaceLayoutMode::SplitHorizontal => "Split H",
                        WorkspaceLayoutMode::SplitVertical => "Split V",
                        WorkspaceLayoutMode::Viewport3DOnly => "3D",
                        WorkspaceLayoutMode::Viewport2DOnly => "2D",
                    };
                    egui::ComboBox::from_id_salt("top_layout_combo")
                        .selected_text(layout_lbl)
                        .width(68.0)
                        .show_ui(ui, |ui| {
                            for (mode, lbl) in [
                                (WorkspaceLayoutMode::SplitHorizontal, "Split H"),
                                (WorkspaceLayoutMode::SplitVertical, "Split V"),
                                (WorkspaceLayoutMode::Viewport3DOnly, "3D"),
                                (WorkspaceLayoutMode::Viewport2DOnly, "2D"),
                            ] {
                                if ui.selectable_label(app.layout_mode == mode, lbl).clicked() {
                                    app.set_layout_mode(mode);
                                }
                            }
                        });

                    if app.tools_panel_dock == PanelDockMode::Hidden {
                        if vgui_button(ui, "+ Tools", false, pal)
                            .on_hover_text("Restore Tools & Palette side panel")
                            .clicked()
                        {
                            app.set_tools_panel_dock(PanelDockMode::DockLeft);
                        }
                    }
                    if app.inspector_panel_dock == PanelDockMode::Hidden {
                        if vgui_button(ui, "+ Inspector", false, pal)
                            .on_hover_text("Restore Inspector side panel")
                            .clicked()
                        {
                            app.set_inspector_panel_dock(PanelDockMode::DockRight);
                        }
                    }

                    if !app.preferences.general.auto_recompute_pbr {
                        ui.separator();
                        let recompute_lbl = if app.dirty_maps {
                            "Recompute PBR*"
                        } else {
                            "Recompute PBR"
                        };
                        if vgui_button(ui, recompute_lbl, app.dirty_maps, pal).clicked() {
                            app.recompute_maps_now();
                            app.status_hint = "PBR maps recomputed.".to_string();
                        }
                    }

                    ui.separator();
                    if vgui_button(ui, "Prefs", app.show_preferences_modal, pal).clicked() {
                        app.show_preferences_modal = !app.show_preferences_modal;
                    }

                    ui.separator();
                    ui.label(egui::RichText::new("Solo:").color(pal.text_muted));
                    let solo_options = [
                        (ChannelId::Final, "1:Final"),
                        (ChannelId::Diffuse, "2:Diff"),
                        (ChannelId::Height, "3:Hgt"),
                        (ChannelId::Normal, "4:Nrm"),
                        (ChannelId::Roughness, "5:Rgh"),
                        (ChannelId::Metallic, "6:Met"),
                        (ChannelId::Ao, "7:AO"),
                        (ChannelId::Emission, "8:Emi"),
                    ];
                    let active_solo_lbl = solo_options
                        .iter()
                        .find(|(ch, _)| *ch == app.viewport.solo)
                        .map(|(_, l)| *l)
                        .unwrap_or("1:Final");
                    egui::ComboBox::from_id_salt("top_solo_combo")
                        .selected_text(active_solo_lbl)
                        .width(74.0)
                        .show_ui(ui, |ui| {
                            for (ch, lbl) in solo_options {
                                if ui.selectable_label(app.viewport.solo == ch, lbl).clicked() {
                                    app.set_solo(ch);
                                }
                            }
                        });
                };
                if narrow_win {
                    egui::ScrollArea::horizontal()
                        .id_salt("top_toolbar_scroll")
                        .min_scrolled_width(0.0)
                        .scroll_bar_visibility(egui::scroll_area::ScrollBarVisibility::AlwaysHidden)
                        .show(ui, |ui| {
                            ui.horizontal(|ui| render_context_toolbar(ui, self));
                        });
                } else {
                    ui.horizontal_wrapped(|ui| render_context_toolbar(ui, self));
                }
            });
        self.tour_rects.top_bar = top_chrome_resp.response.rect;
    }

    fn render_panel_dock_header(
        ui: &mut egui::Ui,
        pal: &ThemePalette,
        title: &str,
        current_mode: PanelDockMode,
    ) -> Option<PanelDockMode> {
        let mut next_mode = None;
        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new(title)
                    .small()
                    .strong()
                    .color(pal.accent),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.menu_button("Dock ▾", |ui| {
                    for (mode, lbl) in [
                        (PanelDockMode::DockLeft, "Dock Left"),
                        (PanelDockMode::DockRight, "Dock Right"),
                        (PanelDockMode::Floating, "Float Window"),
                        (PanelDockMode::Hidden, "Hide Panel"),
                    ] {
                        if mode == PanelDockMode::Floating && current_mode == PanelDockMode::Floating
                        {
                            continue;
                        }
                        if ui.selectable_label(current_mode == mode, lbl).clicked() {
                            next_mode = Some(mode);
                            ui.close_menu();
                        }
                    }
                });
            });
        });
        ui.separator();
        next_mode
    }

    fn render_docked_panel(
        &mut self,
        ctx: &egui::Context,
        pal: &ThemePalette,
        is_tools: bool,
        side_left: bool,
        dock_id: egui::Id,
        width: f32,
        min_w: f32,
        max_w: f32,
        reset_panel_state: bool,
    ) -> Rect {
        let resize_id = dock_id.with("__resize");
        if reset_panel_state {
            ctx.data_mut(|d| {
                d.remove::<egui::panel::PanelState>(dock_id);
            });
        }

        let window_w = ctx.screen_rect().width();
        let range_min = if window_w < 520.0 || width < min_w {
            0.0
        } else {
            min_w.min(width)
        };
        let range_max = max_w.max(width);
        let builder = if side_left {
            egui::SidePanel::left(dock_id)
        } else {
            egui::SidePanel::right(dock_id)
        };
        let mut next_dock_mode: Option<PanelDockMode> = None;
        let current_mode = if is_tools {
            self.tools_panel_dock
        } else {
            self.inspector_panel_dock
        };
        let title = if is_tools { "TOOLS" } else { "INSPECTOR" };

        let resp = builder
            .resizable(true)
            .default_width(width)
            .width_range(range_min..=range_max)
            .frame(vgui_panel_frame(pal, false))
            .show(ctx, |ui| {
                let panel_rect = ui.max_rect();
                ui.set_clip_rect(panel_rect);
                let inner_max_w = panel_rect.width().max(1.0);
                let inner_max_h = panel_rect.height().max(1.0);
                ui.spacing_mut().slider_width = (inner_max_w * 0.34).clamp(24.0, 96.0);
                ui.spacing_mut().combo_width = (inner_max_w * 0.45).clamp(32.0, 120.0);
                next_dock_mode = Self::render_panel_dock_header(ui, pal, title, current_mode);
                let rem_h = ui.available_height().max(1.0);
                let bar_vis = if inner_max_w < 24.0 || inner_max_h < 24.0 {
                    egui::scroll_area::ScrollBarVisibility::AlwaysHidden
                } else {
                    egui::scroll_area::ScrollBarVisibility::VisibleWhenNeeded
                };
                egui::ScrollArea::both()
                    .auto_shrink([false, false])
                    .min_scrolled_width(0.0)
                    .min_scrolled_height(0.0)
                    .max_width(inner_max_w)
                    .max_height(rem_h)
                    .scroll_bar_visibility(bar_vis)
                    .show(ui, |ui| {
                        if is_tools {
                            self.render_tools_panel_contents(ui, pal);
                        } else {
                            self.render_inspector_panel_contents(ui, pal);
                        }
                    });
            });

        if let Some(mode) = next_dock_mode {
            if is_tools {
                self.set_tools_panel_dock(mode);
            } else {
                self.set_inspector_panel_dock(mode);
            }
        }

        if let Some(r) = ctx.read_response(resize_id) {
            if r.dragged() || r.drag_stopped() {
                let actual_w = resp.response.rect.width();
                if is_tools {
                    self.left_dock_width = actual_w.clamp(140.0, 560.0);
                    if self.preferences.general.remember_layout {
                        self.preferences.general.left_dock_width = self.left_dock_width;
                    }
                } else {
                    self.right_dock_width = actual_w.clamp(180.0, 640.0);
                    if self.preferences.general.remember_layout {
                        self.preferences.general.right_dock_width = self.right_dock_width;
                    }
                }
            }
            if r.drag_stopped() && self.preferences.general.remember_layout {
                self.persist_preferences_if_configured();
            }
        }

        if is_tools {
            self.tour_rects.tools = resp.response.rect;
        } else {
            self.tour_rects.inspector = resp.response.rect;
        }
        resp.response.rect
    }

    fn render_floating_panel(&mut self, ctx: &egui::Context, pal: &ThemePalette, is_tools: bool) {
        let screen = ctx.screen_rect();
        let max_w = (screen.width() - 24.0).max(200.0);
        let max_h = (screen.height() - 48.0).max(180.0);
        let (title, win_id, def_w, def_pos) = if is_tools {
            (
                "Tools & Palette (Floating)",
                egui::Id::new("floating_tools_panel"),
                self.left_dock_width.clamp(180.0, 520.0).min(max_w),
                Pos2::new(screen.min.x + 16.0, screen.min.y + 64.0),
            )
        } else {
            (
                "Inspector (Floating)",
                egui::Id::new("floating_inspector_panel"),
                self.right_dock_width.clamp(220.0, 580.0).min(max_w),
                Pos2::new((screen.max.x - 360.0).max(screen.min.x + 24.0), screen.min.y + 64.0),
            )
        };

        let mut next_mode: Option<PanelDockMode> = None;
        let mut win_open = true;
        let win_resp = egui::Window::new(title)
            .id(win_id)
            .open(&mut win_open)
            .resizable(true)
            .movable(true)
            .collapsible(true)
            .default_pos(def_pos)
            .default_size(Vec2::new(def_w, 520.0_f32.min(max_h)))
            .min_width(180.0_f32.min(max_w))
            .max_width(max_w)
            .max_height(max_h)
            .frame(vgui_panel_frame(pal, false))
            .show(ctx, |ui| {
                next_mode = Self::render_panel_dock_header(
                    ui,
                    pal,
                    if is_tools { "TOOLS" } else { "INSPECTOR" },
                    PanelDockMode::Floating,
                );
                let avail_w = ui.available_width().max(120.0);
                ui.spacing_mut().slider_width = (avail_w * 0.34).clamp(24.0, 96.0);
                ui.spacing_mut().combo_width = (avail_w * 0.45).clamp(32.0, 120.0);
                egui::ScrollArea::both()
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        if is_tools {
                            self.render_tools_panel_contents(ui, pal);
                        } else {
                            self.render_inspector_panel_contents(ui, pal);
                        }
                    });
            });

        if !win_open {
            next_mode = Some(PanelDockMode::Hidden);
        }
        if let Some(mode) = next_mode {
            if is_tools {
                self.set_tools_panel_dock(mode);
            } else {
                self.set_inspector_panel_dock(mode);
            }
        } else if let Some(inner) = win_resp {
            if inner.response.dragged() || inner.response.drag_stopped() {
                let w = inner.response.rect.width();
                if is_tools {
                    self.left_dock_width = w.clamp(140.0, 560.0);
                    if self.preferences.general.remember_layout {
                        self.preferences.general.left_dock_width = self.left_dock_width;
                    }
                } else {
                    self.right_dock_width = w.clamp(180.0, 640.0);
                    if self.preferences.general.remember_layout {
                        self.preferences.general.right_dock_width = self.right_dock_width;
                    }
                }
            }
        }
    }

    fn render_tools_panel_contents(&mut self, ui: &mut egui::Ui, pal: &ThemePalette) {
        let ctx_owned = ui.ctx().clone();
        let ctx = &ctx_owned;
                    // 1. Tools Grid
                    let tools_grid_resp = vgui_panel_frame(pal, true).show(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(egui::RichText::new("TOOLS").strong().color(pal.accent));
                            ui.label(
                                egui::RichText::new("Aseprite Kit")
                                    .monospace()
                                    .small()
                                    .color(pal.text_muted),
                            );
                            crate::ui_help::doc_help_button(
                                ui,
                                "tool_brushes",
                                &mut self.help_ui,
                                pal,
                            );
                        });
                        ui.separator();

                        let tools = [
                            (BrushTool::PixelHard, "Pixel", "Pixel Brush (B)"),
                            (BrushTool::Soft, "Soft", "Soft Airbrush (S)"),
                            (BrushTool::AlphaStamp, "Alpha", "Alpha Stamp (A)"),
                            (BrushTool::Eraser, "Eraser", "Eraser (E)"),
                            (BrushTool::Mask, "Mask", "Mask Brush (M)"),
                            (BrushTool::FloodFill, "Fill", "Flood Fill Bucket (G)"),
                            (BrushTool::Eyedropper, "Picker", "Eyedropper (I / Alt+Click)"),
                            (BrushTool::Smudge, "Smudge", "Smudge Blend (J)"),
                            (BrushTool::SelectRect, "Select", "Rectangular Marquee Selection (T)"),
                            (BrushTool::CloneStamp, "Clone", "Clone Stamp (C, Alt+Click source)"),
                        ];
                        let (cols, _cell_w) =
                            adaptive_grid_columns(ui.available_width(), 44.0, 4, 3.0);
                        egui::Grid::new("tool_grid")
                            .num_columns(cols)
                            .min_col_width(0.0)
                            .spacing(Vec2::new(3.0, 3.0))
                            .show(ui, |ui| {
                                for (idx, (tool, lbl, tip)) in tools.iter().enumerate() {
                                    if vgui_button(ui, lbl, self.active_tool == *tool, pal)
                                        .on_hover_text(*tip)
                                        .clicked()
                                    {
                                        self.finish_active_stroke();
                                        self.active_tool = *tool;
                                    }
                                    if idx % cols == cols - 1 {
                                        ui.end_row();
                                    }
                                }
                                let shape_lbl = match self.active_tool {
                                    BrushTool::Line => "Line ▾",
                                    BrushTool::Rect => "Rect ▾",
                                    BrushTool::Ellipse => "Ellipse ▾",
                                    BrushTool::Gradient => "Grad ▾",
                                    _ => "Shapes ▾",
                                };
                                ui.menu_button(shape_lbl, |ui| {
                                    for (tool, lbl) in [
                                        (BrushTool::Line, "Straight Line (L)"),
                                        (BrushTool::Rect, "Rectangle (U)"),
                                        (BrushTool::Ellipse, "Ellipse (O)"),
                                        (BrushTool::Gradient, "Linear Gradient (K)"),
                                    ] {
                                        if ui
                                            .selectable_label(self.active_tool == tool, lbl)
                                            .clicked()
                                        {
                                            self.finish_active_stroke();
                                            self.active_tool = tool;
                                            ui.close_menu();
                                        }
                                    }
                                });
                            });
                    });
                    self.tour_rects.tools_grid = tools_grid_resp.response.rect;

                    ui.add_space(4.0);

                    // 1b. Brush Dynamics & Symmetry (collapsible, collapsed by default to keep Color & Palette above the fold)
                    vgui_panel_frame(pal, true).show(ui, |ui| {
                        let dyn_id = ui.make_persistent_id("left_brush_dynamics_sec");
                        let mut dyn_state =
                            egui::collapsing_header::CollapsingState::load_with_default_open(
                                ui.ctx(),
                                dyn_id,
                                false,
                            );
                        ui.horizontal(|ui| {
                            let glyph = if dyn_state.is_open() { "[-]" } else { "[+]" };
                            if vgui_button(ui, glyph, false, pal).clicked() {
                                dyn_state.toggle(ui);
                            }
                            if ui
                                .add(
                                    egui::Label::new(
                                        egui::RichText::new("BRUSH DYNAMICS")
                                            .strong()
                                            .color(pal.accent),
                                    )
                                    .sense(egui::Sense::click()),
                                )
                                .clicked()
                            {
                                dyn_state.toggle(ui);
                            }
                            if !dyn_state.is_open() {
                                let mut summary = format!("H:{:.0}%", self.brush_options.hardness * 100.0);
                                if self.brush_options.symmetry_x {
                                    summary.push_str(" | SymX");
                                }
                                if self.brush_options.symmetry_y {
                                    summary.push_str(" | SymY");
                                }
                                if self.brush_options.symmetry_radial > 1 {
                                    summary.push_str(&format!(
                                        " | R{}",
                                        self.brush_options.symmetry_radial
                                    ));
                                }
                                ui.label(
                                    egui::RichText::new(summary)
                                        .monospace()
                                        .small()
                                        .color(pal.text_muted),
                                );
                            }
                        });
                        dyn_state.show_body_unindented(ui, |ui| {
                            ui.separator();
                            ui.horizontal(|ui| {
                                ui.label("Hard");
                                ui.add(egui::Slider::new(
                                    &mut self.brush_options.hardness,
                                    0.05..=1.0,
                                ));
                            });
                            ui.horizontal(|ui| {
                                ui.label("Space");
                                ui.add(egui::Slider::new(
                                    &mut self.brush_options.spacing,
                                    0.1..=2.0,
                                ));
                            });
                            ui.horizontal(|ui| {
                                ui.label("JitPos");
                                ui.add(egui::Slider::new(
                                    &mut self.brush_options.jitter_pos,
                                    0.0..=2.0,
                                ));
                            });
                            ui.horizontal(|ui| {
                                ui.label("JitSz");
                                ui.add(egui::Slider::new(
                                    &mut self.brush_options.jitter_size,
                                    0.0..=1.0,
                                ));
                            });
                            ui.horizontal(|ui| {
                                ui.label("Angle");
                                ui.add(
                                    egui::Slider::new(
                                        &mut self.brush_options.alpha_rotation_deg,
                                        -180.0..=180.0,
                                    )
                                    .suffix("°"),
                                );
                            });
                            ui.horizontal_wrapped(|ui| {
                                ui.checkbox(&mut self.brush_options.follow_stroke, "Follow Stroke");
                                ui.checkbox(&mut self.brush_options.shape_filled, "Filled Shape");
                            });
                            ui.horizontal_wrapped(|ui| {
                                ui.checkbox(&mut self.brush_options.symmetry_x, "Sym X");
                                ui.checkbox(&mut self.brush_options.symmetry_y, "Sym Y");
                                ui.label("Rad");
                                ui.add(
                                    egui::DragValue::new(&mut self.brush_options.symmetry_radial)
                                        .range(1..=16),
                                );
                            });
                        });
                    });

                    ui.add_space(4.0);

                    // 2. Color & Tag-Based Palette Library
                    let palette_resp = vgui_panel_frame(pal, true).show(ui, |ui| {
                        let fg_hex = format!(
                            "#{:02X}{:02X}{:02X}",
                            self.fg_color[0], self.fg_color[1], self.fg_color[2]
                        );
                        ui.horizontal_wrapped(|ui| {
                            ui.label(
                                egui::RichText::new("COLOR & PALETTE")
                                    .strong()
                                    .color(pal.accent),
                            );
                            if ui
                                .add(
                                    egui::Label::new(
                                        egui::RichText::new(&fg_hex)
                                            .monospace()
                                            .color(pal.text_main),
                                    )
                                    .sense(egui::Sense::click()),
                                )
                                .on_hover_text("Click to copy FG hex")
                                .clicked()
                            {
                                ui.ctx().copy_text(fg_hex.clone());
                                self.status_hint = format!("Copied {fg_hex} to clipboard.");
                            }
                        });
                        ui.separator();

                        ui.horizontal_wrapped(|ui| {
                            let mut fg_c = Color32::from_rgba_unmultiplied(
                                self.fg_color[0],
                                self.fg_color[1],
                                self.fg_color[2],
                                self.fg_color[3],
                            );
                            if ui.color_edit_button_srgba(&mut fg_c).changed() {
                                self.set_fg_color([fg_c.r(), fg_c.g(), fg_c.b(), fg_c.a()]);
                            }
                            let mut bg_c = Color32::from_rgba_unmultiplied(
                                self.bg_color[0],
                                self.bg_color[1],
                                self.bg_color[2],
                                self.bg_color[3],
                            );
                            if ui.color_edit_button_srgba(&mut bg_c).changed() {
                                self.bg_color = [bg_c.r(), bg_c.g(), bg_c.b(), bg_c.a()];
                            }
                            if vgui_button(ui, "Swap", false, pal)
                                .on_hover_text("Swap FG / BG Colors (X)")
                                .clicked()
                            {
                                self.swap_fg_bg();
                            }
                        });

                        if !self.recent_colors.is_empty() {
                            ui.add_space(2.0);
                            let recent_snap = self.recent_colors.clone();
                            ui.horizontal(|ui| {
                                ui.label(
                                    egui::RichText::new("Recent:")
                                        .small()
                                        .color(pal.text_muted),
                                );
                                for rc in recent_snap {
                                    let (rr, rresp) =
                                        ui.allocate_exact_size(Vec2::splat(13.0), Sense::click());
                                    ui.painter().rect_filled(
                                        rr,
                                        Rounding::ZERO,
                                        Color32::from_rgb(rc[0], rc[1], rc[2]),
                                    );
                                    let border_c = if self.fg_color[0..3] == rc[0..3] {
                                        pal.accent_bright
                                    } else if rresp.hovered() {
                                        pal.bevel_light
                                    } else {
                                        pal.bevel_dark
                                    };
                                    ui.painter().rect_stroke(
                                        rr,
                                        Rounding::ZERO,
                                        Stroke::new(1.0_f32, border_c),
                                    );
                                    if rresp.clicked() {
                                        self.set_fg_color(rc);
                                    }
                                    if rresp.middle_clicked() || rresp.secondary_clicked() {
                                        self.bg_color = rc;
                                    }
                                    rresp.on_hover_text(format!(
                                        "Recent #{:02X}{:02X}{:02X} (LMB: FG, RMB: BG)",
                                        rc[0], rc[1], rc[2]
                                    ));
                                }
                            });
                        }

                        ui.add_space(3.0);
                        let outcome = crate::ui_palette::render_palette_panel(
                            ui,
                            pal,
                            &mut self.palette_library,
                            &mut self.palette_ui,
                            self.fg_color,
                            self.bg_color,
                            Some(&mut self.dialog_runner),
                            Some(ctx),
                        );
                        if let Some(fg) = outcome.set_fg {
                            self.set_fg_color(fg);
                        }
                        if let Some(bg) = outcome.set_bg {
                            self.bg_color = bg;
                        }
                        if outcome.palette_changed {
                            self.mark_project_dirty();
                            if self.extended_filters.use_active_palette_for_dither
                                || self.extended_filters.dither_palette_id.is_some()
                            {
                                self.sync_dither_palette_from_library();
                                self.mark_maps_dirty();
                            }
                        }
                        if let Some(count) = outcome.extract_requested {
                            let _ = self.extract_palette_from_canvas(count);
                        }
                    });
                    self.tour_rects.palette = palette_resp.response.rect;

                    ui.add_space(4.0);

                    // 3. Brush Alphas (6 CC0 + Import PNG, collapsible)
                    vgui_panel_frame(pal, true).show(ui, |ui| {
                        let alpha_id = ui.make_persistent_id("left_brush_alphas_sec");
                        let mut alpha_state =
                            egui::collapsing_header::CollapsingState::load_with_default_open(
                                ui.ctx(),
                                alpha_id,
                                true,
                            );
                        ui.horizontal_wrapped(|ui| {
                            let glyph = if alpha_state.is_open() { "[-]" } else { "[+]" };
                            if vgui_button(ui, glyph, false, pal).clicked() {
                                alpha_state.toggle(ui);
                            }
                            if ui
                                .add(
                                    egui::Label::new(
                                        egui::RichText::new("BRUSH ALPHAS")
                                            .strong()
                                            .color(pal.accent),
                                    )
                                    .sense(egui::Sense::click()),
                                )
                                .clicked()
                            {
                                alpha_state.toggle(ui);
                            }
                            if vgui_button(ui, "Import PNG", false, pal).clicked() {
                                self.action_import_alpha_png(Some(ctx));
                            }
                        });
                        alpha_state.show_body_unindented(ui, |ui| {
                            ui.separator();

                            for i in 0..self.alphas.len() {
                                self.ensure_alpha_thumb(ctx, i);
                            }

                            let (acols, acell_w) =
                                adaptive_grid_columns(ui.available_width(), 52.0, 4, 3.0);
                            let card_w = acell_w.max(1.0);
                            egui::Grid::new("alpha_grid")
                                .num_columns(acols)
                                .min_col_width(0.0)
                                .spacing(Vec2::new(3.0, 3.0))
                                .show(ui, |ui| {
                                    for i in 0..self.alphas.len() {
                                        let selected = self.selected_alpha == i;
                                        let name = self.alphas[i].name.clone();
                                        let thumb = self.alpha_thumbs.get(i).and_then(|t| t.clone());
                                        let (rect, resp) = ui.allocate_exact_size(
                                            Vec2::new(card_w, 40.0),
                                            Sense::click(),
                                        );
                                        let fill = if selected {
                                            pal.bg_well
                                        } else if resp.hovered() {
                                            pal.bg_hover
                                        } else {
                                            pal.bg_panel
                                        };
                                        ui.painter().rect_filled(rect, Rounding::ZERO, fill);
                                        if selected {
                                            paint_sunken_bevel(ui.painter(), rect, pal);
                                        } else {
                                            paint_raised_bevel(ui.painter(), rect, pal);
                                        }
                                        if let Some(tex) = thumb {
                                            let img_rect = Rect::from_center_size(
                                                Pos2::new(rect.center().x, rect.min.y + 14.0),
                                                Vec2::splat(20.0),
                                            );
                                            ui.painter().image(
                                                tex.id(),
                                                img_rect,
                                                Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                                                Color32::WHITE,
                                            );
                                        }
                                        ui.painter().with_clip_rect(rect).text(
                                            Pos2::new(rect.center().x, rect.max.y - 3.0),
                                            egui::Align2::CENTER_BOTTOM,
                                            name,
                                            egui::FontId::proportional(9.0),
                                            if selected { pal.accent } else { pal.text_main },
                                        );
                                        if resp.clicked() {
                                            self.selected_alpha = i;
                                            if i != 0
                                                && matches!(
                                                    self.active_tool,
                                                    BrushTool::PixelHard | BrushTool::Soft
                                                )
                                            {
                                                self.finish_active_stroke();
                                                self.active_tool = BrushTool::AlphaStamp;
                                            }
                                        }
                                        if i % acols == acols - 1 {
                                            ui.end_row();
                                        }
                                    }
                                });

                            ui.add_space(2.0);
                            ui.label(
                                egui::RichText::new(BUNDLED_ALPHA_ATTRIBUTION)
                                    .small()
                                    .color(pal.text_muted),
                            );
                        });
                    });

                    ui.add_space(4.0);

                    // 4. Tablet / Pen Pressure Settings (collapsible, collapsed by default)
                    vgui_panel_frame(pal, true).show(ui, |ui| {
                        let tab_id = ui.make_persistent_id("left_tablet_pressure_sec");
                        let mut tab_state =
                            egui::collapsing_header::CollapsingState::load_with_default_open(
                                ui.ctx(),
                                tab_id,
                                false,
                            );
                        ui.horizontal(|ui| {
                            let glyph = if tab_state.is_open() { "[-]" } else { "[+]" };
                            if vgui_button(ui, glyph, false, pal).clicked() {
                                tab_state.toggle(ui);
                            }
                            if ui
                                .add(
                                    egui::Label::new(
                                        egui::RichText::new("TABLET PRESSURE")
                                            .strong()
                                            .color(pal.accent),
                                    )
                                    .sense(egui::Sense::click()),
                                )
                                .clicked()
                            {
                                tab_state.toggle(ui);
                            }
                            let eff = self.tablet.effective_pressure(self.last_raw_pressure);
                            ui.label(
                                egui::RichText::new(format!("P:{eff:.2}"))
                                    .monospace()
                                    .small()
                                    .color(pal.accent),
                            );
                        });
                        tab_state.show_body_unindented(ui, |ui| {
                            ui.separator();

                            // Live pressure curve plot (responsive width)
                            let curve_w = ui.available_width().max(1.0);
                            let (curve_rect, _) =
                                ui.allocate_exact_size(Vec2::new(curve_w, 44.0), Sense::hover());
                            ui.painter()
                                .rect_filled(curve_rect, Rounding::ZERO, pal.bg_deep);
                            paint_sunken_bevel(ui.painter(), curve_rect, pal);
                            let steps = 20;
                            let mut pts = Vec::with_capacity(steps + 1);
                            for s in 0..=steps {
                                let t = s as f32 / steps as f32;
                                let y_val = t.powf(self.tablet.curve_gamma.clamp(0.1, 4.0));
                                let px = curve_rect.min.x + 4.0 + t * (curve_rect.width() - 8.0);
                                let py =
                                    curve_rect.max.y - 4.0 - y_val * (curve_rect.height() - 8.0);
                                pts.push(Pos2::new(px, py));
                            }
                            ui.painter()
                                .add(egui::Shape::line(pts, Stroke::new(1.5_f32, pal.accent)));

                            ui.checkbox(&mut self.tablet.pressure_to_size, "Pressure -> Size");
                            if self.tablet.pressure_to_size {
                                ui.horizontal(|ui| {
                                    ui.label("Min Size");
                                    ui.add(egui::Slider::new(
                                        &mut self.tablet.min_size_scale,
                                        0.05..=1.0,
                                    ));
                                });
                            }
                            ui.checkbox(
                                &mut self.tablet.pressure_to_opacity,
                                "Pressure -> Opacity",
                            );
                            if self.tablet.pressure_to_opacity {
                                ui.horizontal(|ui| {
                                    ui.label("Min Opac");
                                    ui.add(egui::Slider::new(
                                        &mut self.tablet.min_opacity_scale,
                                        0.05..=1.0,
                                    ));
                                });
                            }
                            ui.horizontal(|ui| {
                                ui.label("Smooth");
                                ui.add(egui::Slider::new(&mut self.tablet.smoothing, 0.0..=0.95));
                            });
                            ui.horizontal(|ui| {
                                ui.label("Gamma");
                                ui.add(egui::Slider::new(
                                    &mut self.tablet.curve_gamma,
                                    0.2..=3.0,
                                ));
                            });

                            let mut override_on = self.tablet.manual_pressure_override.is_some();
                            if ui
                                .checkbox(&mut override_on, "Manual Pressure Test")
                                .changed()
                            {
                                self.tablet.manual_pressure_override =
                                    if override_on { Some(0.65) } else { None };
                            }
                            if let Some(ref mut ov) = self.tablet.manual_pressure_override {
                                ui.add(egui::Slider::new(ov, 0.0..=1.0).text("Pressure"));
                            }
                        });
                    });
    }

    fn render_inspector_panel_contents(&mut self, ui: &mut egui::Ui, pal: &ThemePalette) {
                        // 4-tab strip (wrapping cleanly for narrow docks) + contextual [?] doc button
                        ui.horizontal_wrapped(|ui| {
                            for (tab, label, doc_id) in [
                                (InspectorTab::PbrGen, "PBR Gen", "channel_height"),
                                (InspectorTab::Layers, "Layers", "layer_stack"),
                                (InspectorTab::RetroFilter, "Retro Filter", "filter_pixelizer_posterize"),
                                (InspectorTab::Export, "Export", "export_formats_packing"),
                            ] {
                                let resp = crate::ui_help::with_doc_tooltip(
                                    vgui_button(ui, label, self.inspector_tab == tab, pal),
                                    doc_id,
                                    &self.controls,
                                    &mut self.help_ui,
                                    pal,
                                );
                                if resp.clicked() {
                                    self.inspector_tab = tab;
                                }
                            }
                            let cur_doc = match self.inspector_tab {
                                InspectorTab::PbrGen => "channel_height",
                                InspectorTab::Layers => "layer_stack",
                                InspectorTab::RetroFilter => "filter_pixelizer_posterize",
                                InspectorTab::Export => "export_formats_packing",
                            };
                            crate::ui_help::doc_help_button(ui, cur_doc, &mut self.help_ui, pal);
                        });
                        ui.separator();

                        match self.inspector_tab {
                            InspectorTab::PbrGen => self.render_tab_pbr_gen(ui, pal),
                            InspectorTab::Layers => self.render_tab_layers(ui, pal),
                            InspectorTab::RetroFilter => self.render_tab_retro_filter(ui, pal),
                            InspectorTab::Export => self.render_tab_export(ui, pal),
                        }
    }

    fn render_tab_pbr_gen(&mut self, ui: &mut egui::Ui, pal: &ThemePalette) {
        if !self.preferences.general.auto_recompute_pbr {
            vgui_panel_frame(pal, true).show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    if self.dirty_maps {
                        ui.label(
                            egui::RichText::new("PBR maps out of date")
                                .strong()
                                .color(pal.accent_bright),
                        );
                    } else {
                        ui.label(
                            egui::RichText::new("PBR maps up to date")
                                .small()
                                .color(pal.ok),
                        );
                    }
                    if vgui_button(ui, "Recompute PBR", self.dirty_maps, pal).clicked() {
                        self.recompute_maps_full_now();
                        self.status_hint = "PBR maps recomputed.".to_string();
                    }
                });
            });
            ui.add_space(4.0);
        }

        let neural_snapshot = crate::ui_pbr::NeuralUiSnapshot::from_runtime(&self.neural_runtime);
        let outcome = crate::ui_pbr::render_pbr_gen_tab_with_rules_and_neural(
            ui,
            &mut self.channel_params,
            &mut self.pbr_options,
            &mut self.material_channels,
            &mut self.color_mask_rules,
            &self.available_presets,
            &mut self.pbr_rules_ui,
            self.picking_rule_color_idx,
            Some(&mut self.viewport.solo),
            Some(&neural_snapshot),
            pal,
        );
        if let Some(kind) = outcome.base.browse_neural_model {
            let ctx = ui.ctx().clone();
            self.action_browse_neural_model(kind, Some(&ctx));
        }
        if let Some(kind) = outcome.base.clear_neural_model {
            self.set_neural_model_path(kind, None);
        }
        if let Some(kind) = outcome.base.retry_neural_model {
            self.trigger_neural_generate(kind);
        }
        if let Some(kind) = outcome.base.bake_neural_to_base {
            self.bake_cached_neural_to_base(kind);
        }
        if let Some(dim) = outcome.base.set_neural_dim {
            self.neural_runtime.set_inference_dim(dim);
            self.status_hint = format!(
                "ONNX inference size set to {dim}px (click Generate ONNX / Regenerate to apply)."
            );
        }
        if outcome.base.open_models_folder {
            self.action_open_models_folder();
        }
        if outcome.base.params_changed {
            self.seamless_paint = self.channel_params.seamless;
        }
        if outcome.base.solo_changed {
            self.dirty_2d_tex = true;
            self.dirty_2d_rect = None;
            self.dirty_3d_tex = true;
            self.dirty_3d_rect = None;
            self.status_hint = format!("Solo channel: {}", solo_label(self.viewport.solo));
        }
        self.dragging_slider |= outcome.base.dragging_slider;
        if let Some(idx) = outcome.pick_rule_color_idx {
            if self.picking_rule_color_idx == Some(idx) {
                self.picking_rule_color_idx = None;
                self.status_hint = "Cancelled color rule pick.".to_string();
            } else {
                self.picking_rule_color_idx = Some(idx);
                self.status_hint = format!(
                    "Click on the 2D canvas to pick target color for Rule {}.",
                    idx + 1
                );
            }
        }
        if outcome.save_preset_requested {
            let ctx = ui.ctx().clone();
            self.action_save_material_preset(Some(&ctx));
        }
        if outcome.load_preset_requested {
            let ctx = ui.ctx().clone();
            self.action_load_material_preset(Some(&ctx));
        }
        if let Some(preset) = outcome.apply_preset {
            self.apply_material_preset(&preset);
        } else if outcome.rules_changed
            || outcome.base.params_changed
            || outcome.base.options_changed
            || outcome.base.channels_changed
        {
            self.mark_project_dirty();
            self.mark_maps_dirty();
        }
    }

    fn render_tab_layers(&mut self, ui: &mut egui::Ui, pal: &ThemePalette) {
        let mut stack_changed = false;

        // Layer action bar (compact dropdowns)
        ui.horizontal_wrapped(|ui| {
            ui.menu_button("+ Add ▾", |ui| {
                if ui.button("Paint Layer").clicked() {
                    self.history.push_snapshot(&self.layers);
                    let n = self.layers.layers.len() + 1;
                    self.layers
                        .add_paint_layer(format!("Paint Layer {n}"), ChannelMask::all());
                    self.sync_selection_after_layer_change();
                    stack_changed = true;
                    ui.close_menu();
                }
                if ui.button("Fill Material Layer").clicked() {
                    self.history.push_snapshot(&self.layers);
                    let mat = self.paint_material.clone();
                    self.layers
                        .add_fill_layer("Fill Material", mat, ChannelMask::all());
                    self.sync_selection_after_layer_change();
                    stack_changed = true;
                    ui.close_menu();
                }
                if ui.button("Retro Filter Pass").clicked() {
                    self.history.push_snapshot(&self.layers);
                    self.layers.add_filter_layer(
                        "Retro Filter Pass",
                        self.retro_filters.clone(),
                        ChannelMask::all(),
                    );
                    self.sync_selection_after_layer_change();
                    stack_changed = true;
                    ui.close_menu();
                }
                ui.separator();
                if ui.button("Base Layer from Image...").clicked() {
                    let ctx = ui.ctx().clone();
                    self.action_import_base_texture(true, Some(&ctx));
                    ui.close_menu();
                }
                if ui.button("Procedural Layer...").clicked() {
                    self.show_generator_modal = true;
                    ui.close_menu();
                }
            });

            let has_mask = self
                .layers
                .selected_layer()
                .map(|l| l.mask.is_some())
                .unwrap_or(false);
            ui.menu_button("Mask ▾", |ui| {
                if has_mask {
                    if ui.button("Remove Mask").clicked() {
                        self.history.push_snapshot(&self.layers);
                        self.layers.remove_mask(self.layers.selected_index);
                        self.edit_mask = false;
                        stack_changed = true;
                        ui.close_menu();
                    }
                } else if ui.button("Add White Mask").clicked() {
                    self.history.push_snapshot(&self.layers);
                    self.layers.add_mask(self.layers.selected_index, 255);
                    stack_changed = true;
                    ui.close_menu();
                }
                ui.separator();
                for (src, lbl) in [
                    (crate::types::MaskSourceChannel::Luma, "Fill Mask from Luma"),
                    (crate::types::MaskSourceChannel::Height, "Fill Mask from Height"),
                    (crate::types::MaskSourceChannel::Ao, "Fill Mask from AO"),
                    (crate::types::MaskSourceChannel::Curvature, "Fill Mask from Curvature"),
                ] {
                    if ui.button(lbl).clicked() {
                        self.history.push_snapshot(&self.layers);
                        if self.layers.fill_mask_from_channel(
                            self.layers.selected_index,
                            src,
                            &self.cached_maps,
                        ) {
                            stack_changed = true;
                        } else {
                            self.history.undo_stack.pop();
                        }
                        ui.close_menu();
                    }
                }
            });

            let can_clear = self
                .layers
                .selected_layer()
                .is_some_and(|l| l.kind == LayerKind::Paint);
            let idx = self.layers.selected_index;
            let can_merge = idx > 0
                && idx < self.layers.layers.len()
                && matches!(
                    self.layers.layers[idx].kind,
                    LayerKind::Paint | LayerKind::Fill
                )
                && matches!(
                    self.layers.layers[idx - 1].kind,
                    LayerKind::Paint | LayerKind::Base
                );
            ui.menu_button("Ops ▾", |ui| {
                if ui.button("Duplicate Layer").clicked() {
                    self.history.push_snapshot(&self.layers);
                    self.layers.duplicate_layer(self.layers.selected_index);
                    self.sync_selection_after_layer_change();
                    stack_changed = true;
                    ui.close_menu();
                }
                if ui
                    .add_enabled(can_clear, egui::Button::new("Clear Paint Layer"))
                    .clicked()
                {
                    self.history.push_snapshot(&self.layers);
                    if self.layers.clear_paint_layer(self.layers.selected_index) {
                        stack_changed = true;
                    } else {
                        self.history.undo_stack.pop();
                    }
                    ui.close_menu();
                }
                if ui
                    .add_enabled(can_merge, egui::Button::new("Merge Down"))
                    .clicked()
                {
                    self.history.push_snapshot(&self.layers);
                    if self.layers.merge_down(idx) {
                        self.sync_selection_after_layer_change();
                        stack_changed = true;
                    } else {
                        self.history.undo_stack.pop();
                    }
                    ui.close_menu();
                }
                ui.separator();
                if ui.button("Solo Selected Layer").clicked() {
                    self.history.push_snapshot(&self.layers);
                    self.layers.solo_layer(self.layers.selected_index);
                    stack_changed = true;
                    ui.close_menu();
                }
                if ui.button("Show All Layers").clicked() {
                    self.history.push_snapshot(&self.layers);
                    self.layers.show_all_layers();
                    stack_changed = true;
                    ui.close_menu();
                }
                if ui
                    .add_enabled(
                        self.layers.layers.len() > 1,
                        egui::Button::new("Flatten Visible"),
                    )
                    .clicked()
                {
                    self.history.push_snapshot(&self.layers);
                    if self.layers.flatten_visible(&self.channel_params) {
                        self.sync_selection_after_layer_change();
                        stack_changed = true;
                    } else {
                        self.history.undo_stack.pop();
                    }
                    ui.close_menu();
                }
            });

            if ui
                .add_enabled(self.layers.layers.len() > 1, egui::Button::new("Del"))
                .clicked()
            {
                self.history.push_snapshot(&self.layers);
                self.layers.remove_layer(self.layers.selected_index);
                self.sync_selection_after_layer_change();
                stack_changed = true;
            }
        });

        ui.add_space(4.0);

        // Selected layer blend & opacity & rename & edit mask toggle
        if let Some(sel) = self.layers.layers.get(self.layers.selected_index).cloned() {
            vgui_panel_frame(pal, true).show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    let mut mode = sel.blend_mode;
                    egui::ComboBox::from_id_salt("layer_blend_combo")
                        .selected_text(format!("Blend: {mode:?}"))
                        .show_ui(ui, |ui| {
                            for m in [
                                BlendMode::Normal,
                                BlendMode::Multiply,
                                BlendMode::Add,
                                BlendMode::Overlay,
                                BlendMode::Screen,
                                BlendMode::Darken,
                                BlendMode::Lighten,
                            ] {
                                if ui.selectable_label(mode == m, format!("{m:?}")).clicked() {
                                    mode = m;
                                    self.history.push_snapshot(&self.layers);
                                    self.layers.set_blend_mode(self.layers.selected_index, m);
                                    stack_changed = true;
                                }
                            }
                        });

                    if matches!(sel.kind, LayerKind::Base | LayerKind::Paint) {
                        let locked = self.is_selected_layer_alpha_locked();
                        if vgui_button(ui, "Lock Alpha", locked, pal)
                            .on_hover_text("Preserve existing alpha while painting")
                            .clicked()
                        {
                            self.set_layer_alpha_locked(sel.id, !locked);
                        }
                    }

                    if sel.mask.is_some()
                        && vgui_button(ui, "Edit Mask", self.edit_mask, pal).clicked()
                    {
                        self.edit_mask = !self.edit_mask;
                    }

                    if vgui_button(
                        ui,
                        "Rename",
                        self.renaming_layer_idx == Some(self.layers.selected_index),
                        pal,
                    )
                    .clicked()
                    {
                        if self.renaming_layer_idx == Some(self.layers.selected_index) {
                            self.renaming_layer_idx = None;
                        } else {
                            self.renaming_layer_idx = Some(self.layers.selected_index);
                            self.rename_layer_buf = sel.name.clone();
                        }
                    }
                });

                if self.renaming_layer_idx == Some(self.layers.selected_index) {
                    ui.horizontal(|ui| {
                        let edit_resp = ui.text_edit_singleline(&mut self.rename_layer_buf);
                        let enter =
                            edit_resp.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter));
                        if vgui_button(ui, "Apply", true, pal).clicked() || enter {
                            self.history.push_snapshot(&self.layers);
                            if !self
                                .layers
                                .rename_layer(self.layers.selected_index, self.rename_layer_buf.clone())
                            {
                                self.history.undo_stack.pop();
                            }
                            self.renaming_layer_idx = None;
                        }
                        if vgui_button(ui, "Cancel", false, pal).clicked() {
                            self.renaming_layer_idx = None;
                        }
                    });
                }

                let mut op = sel.opacity;
                let op_resp = ui.add(egui::Slider::new(&mut op, 0.0..=1.0).text("Opacity"));
                if op_resp.drag_started() {
                    self.history.push_snapshot(&self.layers);
                    self.opacity_drag_pushed = true;
                }
                if op_resp.changed() {
                    if !self.opacity_drag_pushed {
                        self.history.push_snapshot(&self.layers);
                        self.opacity_drag_pushed = true;
                    }
                    self.layers.set_opacity(self.layers.selected_index, op);
                    stack_changed = true;
                }
                if op_resp.drag_stopped() {
                    self.opacity_drag_pushed = false;
                }

                // Reorder Up / Down & Mask/Bake Ops
                ui.horizontal_wrapped(|ui| {
                    let idx = self.layers.selected_index;
                    let len = self.layers.layers.len();
                    if ui
                        .add_enabled(idx + 1 < len, egui::Button::new("Move Up"))
                        .clicked()
                    {
                        self.history.push_snapshot(&self.layers);
                        self.layers.move_layer(idx, idx + 1);
                        self.sync_selection_after_layer_change();
                        stack_changed = true;
                    }
                    if ui
                        .add_enabled(idx > 0, egui::Button::new("Move Down"))
                        .clicked()
                    {
                        self.history.push_snapshot(&self.layers);
                        self.layers.move_layer(idx, idx - 1);
                        self.sync_selection_after_layer_change();
                        stack_changed = true;
                    }
                    if sel.mask.is_some() {
                        if vgui_button(ui, "Inv Mask", false, pal).clicked() {
                            self.history.push_snapshot(&self.layers);
                            self.layers.invert_mask(idx);
                            stack_changed = true;
                        }
                        if vgui_button(ui, "Clr 0", false, pal).clicked() {
                            self.history.push_snapshot(&self.layers);
                            self.layers.clear_mask(idx, 0);
                            stack_changed = true;
                        }
                        if vgui_button(ui, "Clr 255", false, pal).clicked() {
                            self.history.push_snapshot(&self.layers);
                            self.layers.clear_mask(idx, 255);
                            stack_changed = true;
                        }
                    }
                    if matches!(sel.kind, LayerKind::Base | LayerKind::Paint) {
                        if vgui_button(ui, "Mask=Luma", false, pal).clicked() {
                            self.history.push_snapshot(&self.layers);
                            self.layers.fill_mask_from_luma(idx);
                            stack_changed = true;
                        }
                        if vgui_button(ui, "Bake Retro", false, pal).clicked() {
                            self.history.push_snapshot(&self.layers);
                            if self.layers.apply_filter_to_layer(idx, &self.retro_filters) {
                                stack_changed = true;
                            } else {
                                self.history.undo_stack.pop();
                            }
                        }
                    }
                });
            });
        }

        ui.add_space(4.0);

        // Layer stack list (rendered top-to-bottom)
        vgui_panel_frame(pal, true).show(ui, |ui| {
            let count = self.layers.layers.len();
            for rev_i in (0..count).rev() {
                let selected = rev_i == self.layers.selected_index;
                let layer = self.layers.layers[rev_i].clone();

                let row_frame = egui::Frame::none()
                    .fill(if selected { pal.bg_hover } else { pal.bg_panel })
                    .inner_margin(egui::Margin::same(4.0))
                    .stroke(Stroke::new(
                        1.0_f32,
                        if selected { pal.accent } else { pal.bevel_dark },
                    ));

                row_frame.show(ui, |ui| {
                    ui.horizontal(|ui| {
                        let vis_lbl = if layer.visible { "V" } else { "-" };
                        if vgui_button(ui, vis_lbl, layer.visible, pal)
                            .on_hover_text("Toggle layer visibility")
                            .clicked()
                        {
                            self.history.push_snapshot(&self.layers);
                            self.layers.set_visibility(rev_i, !layer.visible);
                            stack_changed = true;
                        }
                        let lock_lbl = if layer.locked { "L" } else { "·" };
                        if vgui_button(ui, lock_lbl, layer.locked, pal)
                            .on_hover_text("Toggle full layer edit lock")
                            .clicked()
                        {
                            self.history.push_snapshot(&self.layers);
                            self.layers.toggle_locked(rev_i);
                            stack_changed = true;
                        }

                        let tag = match layer.kind {
                            LayerKind::Base => "BASE",
                            LayerKind::Fill => "FILL",
                            LayerKind::Paint => "PAINT",
                            LayerKind::Filter => "FILTER",
                        };
                        let alpha_locked = self.locked_alpha_layer_ids.contains(&layer.id);
                        let mut name_text = layer.name.clone();
                        if layer.mask.is_some() {
                            name_text.push_str(" [M]");
                        }
                        if layer.locked {
                            name_text.push_str(" [LOCK]");
                        }
                        if alpha_locked {
                            name_text.push_str(" [α]");
                        }
                        if ui
                            .selectable_label(
                                selected,
                                egui::RichText::new(name_text).strong(),
                            )
                            .clicked()
                        {
                            self.layers.selected_index = rev_i;
                            self.sync_selection_after_layer_change();
                        }

                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.label(
                                egui::RichText::new(tag)
                                    .monospace()
                                    .small()
                                    .color(pal.accent)
                                    .background_color(pal.bg_deep),
                            );
                        });
                    });

                    ui.horizontal_wrapped(|ui| {
                        for (ch, lbl) in [
                            (ChannelId::Diffuse, "D"),
                            (ChannelId::Height, "H"),
                            (ChannelId::Normal, "N"),
                            (ChannelId::Roughness, "R"),
                            (ChannelId::Metallic, "M"),
                            (ChannelId::Ao, "A"),
                            (ChannelId::Emission, "E"),
                        ] {
                            let on = layer.channels.is_enabled(ch);
                            if vgui_button(ui, lbl, on, pal).clicked() {
                                self.history.push_snapshot(&self.layers);
                                self.layers.toggle_channel(rev_i, ch);
                                stack_changed = true;
                            }
                        }
                    });
                });
                ui.add_space(2.0);
            }
        });

        ui.add_space(4.0);

        // Base Layer Channel Overrides Inspector (when a Base layer is selected)
        if let Some(sel) = self.layers.layers.get(self.layers.selected_index).cloned() {
            if sel.kind == LayerKind::Base {
                let ov = sel.base_overrides.clone().unwrap_or_default();
                let active_count = [
                    ov.height.is_some(),
                    ov.normal.is_some(),
                    ov.orm.is_some(),
                    ov.emission.is_some(),
                ]
                .into_iter()
                .filter(|&b| b)
                .count();
                vgui_panel_frame(pal, true).show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            egui::RichText::new(format!("BASE OVERRIDES ({active_count})"))
                                .strong()
                                .color(pal.accent),
                        );
                        if let Some(ref watched) = self.watched_base_image.clone() {
                            if vgui_button(ui, "Auto-Detect", false, pal)
                                .on_hover_text(
                                    "Scan base texture folder for sibling _normal, _height, _orm, _roughness, _metallic, _ao, _emission maps",
                                )
                                .clicked()
                            {
                                let det = crate::export::detect_companion_maps(watched);
                                if det.is_empty() {
                                    self.status_hint =
                                        "No companion PBR maps found next to base texture."
                                            .to_string();
                                } else if let Ok((loaded_ov, n)) =
                                    crate::export::load_companion_overrides(
                                        &det,
                                        self.layers.width,
                                        self.layers.height,
                                    )
                                {
                                    self.history.push_snapshot(&self.layers);
                                    if let Some(l) =
                                        self.layers.layers.get_mut(self.layers.selected_index)
                                    {
                                        l.base_overrides = Some(loaded_ov);
                                        notify_layer_mutated(l);
                                        stack_changed = true;
                                        self.status_hint =
                                            format!("Attached {n} companion PBR map(s) to Base layer.");
                                    }
                                }
                            }
                        }
                        if active_count > 0 && vgui_button(ui, "Clear All", false, pal).clicked() {
                            self.history.push_snapshot(&self.layers);
                            if let Some(l) = self.layers.layers.get_mut(self.layers.selected_index)
                            {
                                l.base_overrides = None;
                                notify_layer_mutated(l);
                                stack_changed = true;
                            }
                        }
                    });
                    if active_count == 0 {
                        ui.label(
                            egui::RichText::new(
                                "No overrides active (channels are derived procedurally).",
                            )
                            .small()
                            .color(pal.text_muted),
                        );
                    } else {
                        ui.horizontal_wrapped(|ui| {
                            for (present, lbl, ch) in [
                                (ov.height.is_some(), "Height", crate::types::BaseOverrideChannel::Height),
                                (ov.normal.is_some(), "Normal", crate::types::BaseOverrideChannel::Normal),
                                (ov.orm.is_some(), "ORM", crate::types::BaseOverrideChannel::Orm),
                                (ov.emission.is_some(), "Emission", crate::types::BaseOverrideChannel::Emission),
                            ] {
                                if present {
                                    if vgui_button(ui, &format!("{lbl} ×"), true, pal)
                                        .on_hover_text(format!("Clear {lbl} override"))
                                        .clicked()
                                    {
                                        self.history.push_snapshot(&self.layers);
                                        if self
                                            .layers
                                            .clear_base_override(self.layers.selected_index, ch)
                                        {
                                            stack_changed = true;
                                        }
                                    }
                                }
                            }
                        });
                    }
                });
                ui.add_space(4.0);
            }
        }

        // Filter Layer Inspector (when a Filter layer is selected)
        if let Some(sel) = self.layers.layers.get(self.layers.selected_index).cloned() {
            if sel.kind == LayerKind::Filter {
                let mut flt = sel.filter.clone().unwrap_or_default();
                let mut flt_changed = false;
                let mut flt_slider_drag_started = false;
                let mut flt_slider_drag_stopped = false;
                let mut flt_slider_changed = false;
                vgui_panel_frame(pal, true).show(ui, |ui| {
                    ui.label(
                        egui::RichText::new("FILTER LAYER SETTINGS")
                            .strong()
                            .color(pal.accent),
                    );
                    flt_changed |= ui
                        .checkbox(&mut flt.pixelizer_enabled, "Enable Pixelizer")
                        .changed();
                    ui.horizontal_wrapped(|ui| {
                        ui.label("Grid:");
                        for sz in [16u32, 32, 64, 96, 128] {
                            if vgui_button(ui, &format!("{sz}"), flt.pixel_size == sz, pal).clicked()
                            {
                                flt.pixel_size = sz;
                                flt_changed = true;
                            }
                        }
                    });
                    ui.horizontal_wrapped(|ui| {
                        ui.label("Sample:");
                        egui::ComboBox::from_id_salt("filter_layer_pixelizer_mode_combo")
                            .selected_text(match flt.pixelizer_mode {
                                crate::types::PixelizerMode::TopLeft => "Top-Left",
                                crate::types::PixelizerMode::BlockAverage => "Block Average",
                            })
                            .show_ui(ui, |ui| {
                                if ui
                                    .selectable_label(
                                        flt.pixelizer_mode == crate::types::PixelizerMode::TopLeft,
                                        "Top-Left (Crisp)",
                                    )
                                    .clicked()
                                {
                                    flt.pixelizer_mode = crate::types::PixelizerMode::TopLeft;
                                    flt_changed = true;
                                }
                                if ui
                                    .selectable_label(
                                        flt.pixelizer_mode
                                            == crate::types::PixelizerMode::BlockAverage,
                                        "Block Average (Smooth)",
                                    )
                                    .clicked()
                                {
                                    flt.pixelizer_mode = crate::types::PixelizerMode::BlockAverage;
                                    flt_changed = true;
                                }
                            });
                    });
                    ui.horizontal_wrapped(|ui| {
                        ui.label("Posterize:");
                        for (lvl, lbl) in [(0u8, "Off"), (16u8, "RGB444"), (32u8, "RGB555")] {
                            if vgui_button(ui, lbl, flt.posterize_levels == lvl, pal).clicked() {
                                flt.posterize_levels = lvl;
                                flt_changed = true;
                            }
                        }
                    });
                    flt_changed |= ui
                        .checkbox(&mut flt.dither_enabled, "Enable Indexed Dither")
                        .changed();
                    flt_changed |=
                        render_dither_channel_checkboxes(ui, &mut flt.dither_channels, pal);
                    ui.horizontal_wrapped(|ui| {
                        ui.label("Palette:");
                        let pal_name = match &flt.palette {
                            PalettePreset::Hl1 => "HL1 (16)",
                            PalettePreset::Ps1 => "PS1 (32)",
                            PalettePreset::Pico8 => "PICO-8 (16)",
                            PalettePreset::GameBoy => "GameBoy (4)",
                            PalettePreset::Custom(_) => "Custom",
                        };
                        egui::ComboBox::from_id_salt("filter_layer_palette_combo")
                            .selected_text(pal_name)
                            .show_ui(ui, |ui| {
                                for (preset, lbl) in [
                                    (PalettePreset::Hl1, "HL1 Industrial (16)"),
                                    (PalettePreset::Ps1, "PS1 Warm (32)"),
                                    (PalettePreset::Pico8, "PICO-8 (16)"),
                                    (PalettePreset::GameBoy, "GameBoy Olive (4)"),
                                ] {
                                    if ui.selectable_label(flt.palette == preset, lbl).clicked() {
                                        flt.palette = preset;
                                        flt_changed = true;
                                    }
                                }
                            });
                    });
                    ui.horizontal_wrapped(|ui| {
                        ui.label("Dither:");
                        egui::ComboBox::from_id_salt("filter_layer_dither_combo")
                            .selected_text(format!("{:?}", flt.dither_mode))
                            .show_ui(ui, |ui| {
                                for mode in [
                                    DitherMode::None,
                                    DitherMode::Bayer2x2,
                                    DitherMode::Bayer4x4,
                                    DitherMode::Bayer8x8,
                                    DitherMode::FloydSteinberg,
                                    DitherMode::Atkinson,
                                    DitherMode::BlueNoiseOrdered,
                                ] {
                                    if ui
                                        .selectable_label(
                                            flt.dither_mode == mode,
                                            format!("{mode:?}"),
                                        )
                                        .clicked()
                                    {
                                        flt.dither_mode = mode;
                                        flt_changed = true;
                                    }
                                }
                            });
                    });
                    let str_resp = ui.add(
                        egui::Slider::new(&mut flt.dither_strength, 0.0..=1.5).text("Strength"),
                    );
                    flt_slider_drag_started |= str_resp.drag_started();
                    flt_slider_drag_stopped |= str_resp.drag_stopped();
                    flt_slider_changed |= str_resp.changed();
                    self.dragging_slider |= str_resp.dragged();

                    flt_changed |= ui
                        .checkbox(&mut flt.seamless_wrap, "Seamless Wrap")
                        .changed();
                    flt_changed |= ui
                        .checkbox(&mut flt.dither_seamless_wrap, "Seamless Error-Diffusion Wrap")
                        .changed();
                    flt_changed |= ui
                        .checkbox(&mut flt.uv_dilation_enabled, "UV Dilation")
                        .changed();
                    if flt.uv_dilation_enabled {
                        let dil_resp = ui.add(
                            egui::Slider::new(&mut flt.uv_dilation_px, 0..=32).text("Radius (px)"),
                        );
                        flt_slider_drag_started |= dil_resp.drag_started();
                        flt_slider_drag_stopped |= dil_resp.drag_stopped();
                        flt_slider_changed |= dil_resp.changed();
                        self.dragging_slider |= dil_resp.dragged();
                    }

                    ui.separator();
                    let mut ext_opt = sel.extended_filters.clone();
                    let mut ext_enabled = ext_opt.is_some();
                    if ui
                        .checkbox(&mut ext_enabled, "Per-Layer Extended Filters (HSL/Levels/Blur/Emboss)")
                        .changed()
                    {
                        ext_opt = if ext_enabled {
                            Some(ExtendedFilterOptions::default())
                        } else {
                            None
                        };
                        self.history.push_snapshot(&self.layers);
                        self.layers.layers[self.layers.selected_index].extended_filters =
                            ext_opt.clone();
                        notify_layer_mutated(&mut self.layers.layers[self.layers.selected_index]);
                        stack_changed = true;
                    }
                    if let Some(mut ext) = ext_opt {
                        let mut ext_changed = false;
                        ext_changed |= ui.checkbox(&mut ext.hsl_enabled, "HSL Adjust").changed();
                        if ext.hsl_enabled {
                            ext_changed |= ui
                                .add(egui::Slider::new(&mut ext.hue_deg, -180.0..=180.0).text("Hue°"))
                                .changed();
                            ext_changed |= ui
                                .add(egui::Slider::new(&mut ext.sat_mul, 0.0..=2.0).text("Sat"))
                                .changed();
                            ext_changed |= ui
                                .add(egui::Slider::new(&mut ext.light_offset, -1.0..=1.0).text("Light"))
                                .changed();
                        }
                        ext_changed |= ui.checkbox(&mut ext.blur_enabled, "Blur").changed();
                        if ext.blur_enabled {
                            ext_changed |= ui
                                .add(egui::Slider::new(&mut ext.blur_radius, 0..=16).text("Radius"))
                                .changed();
                        }
                        ext_changed |= ui.checkbox(&mut ext.sharpen_enabled, "Sharpen").changed();
                        if ext.sharpen_enabled {
                            ext_changed |= ui
                                .add(egui::Slider::new(&mut ext.sharpen_amount, 0.0..=2.0).text("Amt"))
                                .changed();
                        }
                        ext_changed |= ui.checkbox(&mut ext.emboss_enabled, "Emboss").changed();
                        if ext.emboss_enabled {
                            ext_changed |= ui
                                .add(egui::Slider::new(&mut ext.emboss_strength, 0.0..=2.0).text("Str"))
                                .changed();
                            ext_changed |= ui
                                .add(egui::Slider::new(&mut ext.emboss_angle_deg, 0.0..=360.0).text("Angle°"))
                                .changed();
                        }
                        ext_changed |= ui.checkbox(&mut ext.noise_enabled, "Grain / Noise").changed();
                        if ext.noise_enabled {
                            ext_changed |= ui
                                .add(egui::Slider::new(&mut ext.noise_amount, 0.0..=0.5).text("Amt"))
                                .changed();
                            ui.horizontal(|ui| {
                                ui.label("Seed:");
                                ext_changed |=
                                    ui.add(egui::DragValue::new(&mut ext.noise_seed)).changed();
                            });
                        }
                        if ext_changed {
                            ext.sanitize_finite();
                            self.layers.layers[self.layers.selected_index].extended_filters =
                                Some(ext);
                            notify_layer_mutated(&mut self.layers.layers[self.layers.selected_index]);
                            stack_changed = true;
                        }
                    }
                });
                if flt_slider_drag_started && !self.filter_drag_pushed {
                    self.history.push_snapshot(&self.layers);
                    self.filter_drag_pushed = true;
                }
                if flt_changed || flt_slider_changed {
                    if flt_changed || !self.filter_drag_pushed {
                        self.history.push_snapshot(&self.layers);
                        if flt_slider_changed && !flt_changed {
                            self.filter_drag_pushed = true;
                        }
                    }
                    flt.sanitize_finite();
                    self.layers.layers[self.layers.selected_index].filter = Some(flt);
                    stack_changed = true;
                }
                if flt_slider_drag_stopped {
                    self.filter_drag_pushed = false;
                }
                ui.add_space(4.0);
            }
        }

        // Paint/Fill Material Properties
        vgui_panel_frame(pal, true).show(ui, |ui| {
            ui.label(
                egui::RichText::new("BRUSH / FILL MATERIAL")
                    .strong()
                    .color(pal.accent),
            );
            ui.add(
                egui::Slider::new(&mut self.paint_material.height, 0.0..=1.0).text("Height"),
            );
            ui.add(
                egui::Slider::new(&mut self.paint_material.roughness, 0.04..=1.0).text("Roughness"),
            );
            ui.add(
                egui::Slider::new(&mut self.paint_material.metallic, 0.0..=1.0).text("Metallic"),
            );
            ui.add(egui::Slider::new(&mut self.paint_material.ao, 0.0..=1.0).text("AO"));
            let mut emi_c = Color32::from_rgb(
                (self.paint_material.emission[0].clamp(0.0, 1.0) * 255.0) as u8,
                (self.paint_material.emission[1].clamp(0.0, 1.0) * 255.0) as u8,
                (self.paint_material.emission[2].clamp(0.0, 1.0) * 255.0) as u8,
            );
            ui.horizontal(|ui| {
                ui.label("Emission:");
                if ui.color_edit_button_srgba(&mut emi_c).changed() {
                    self.paint_material.emission = [
                        emi_c.r() as f32 / 255.0,
                        emi_c.g() as f32 / 255.0,
                        emi_c.b() as f32 / 255.0,
                    ];
                }
            });
            if let Some(sel) = self.layers.layers.get(self.layers.selected_index) {
                if sel.kind == LayerKind::Fill
                    && vgui_button(ui, "Apply Material to Fill Layer", false, pal).clicked()
                {
                    self.history.push_snapshot(&self.layers);
                    let mut mat = self.paint_material.clone();
                    mat.sanitize_finite();
                    let layer = &mut self.layers.layers[self.layers.selected_index];
                    layer.material = mat.clone();
                    let px_count = (self.layers.width.max(1) as usize)
                        .saturating_mul(self.layers.height.max(1) as usize);
                    layer.rgba.resize(px_count * 4, 0);
                    for px in layer.rgba.chunks_exact_mut(4) {
                        px.copy_from_slice(&mat.color);
                    }
                    stack_changed = true;
                }
            }
        });

        if stack_changed {
            self.mark_project_dirty();
            self.mark_maps_dirty();
        }
    }

    fn render_tab_retro_filter(&mut self, ui: &mut egui::Ui, pal: &ThemePalette) {
        let mut changed = false;

        vgui_panel_frame(pal, true).show(ui, |ui| {
            ui.label(
                egui::RichText::new("PIXELIZER")
                    .strong()
                    .color(pal.accent),
            );
            changed |= ui
                .checkbox(&mut self.retro_filters.pixelizer_enabled, "Enable Pixelizer")
                .changed();
            ui.horizontal_wrapped(|ui| {
                ui.label("Grid:");
                egui::ComboBox::from_id_salt("retro_pixelizer_grid_combo")
                    .selected_text(format!("{}x{}", self.retro_filters.pixel_size, self.retro_filters.pixel_size))
                    .width(72.0)
                    .show_ui(ui, |ui| {
                        for sz in [16u32, 32, 64, 96, 128] {
                            if ui
                                .selectable_label(self.retro_filters.pixel_size == sz, format!("{sz}x{sz}"))
                                .clicked()
                            {
                                self.retro_filters.pixel_size = sz;
                                changed = true;
                            }
                        }
                    });
                ui.label("Mode:");
                egui::ComboBox::from_id_salt("retro_pixelizer_mode_combo")
                    .selected_text(match self.retro_filters.pixelizer_mode {
                        crate::types::PixelizerMode::TopLeft => "Top-Left",
                        crate::types::PixelizerMode::BlockAverage => "Block Avg",
                    })
                    .width(84.0)
                    .show_ui(ui, |ui| {
                        if ui
                            .selectable_label(
                                self.retro_filters.pixelizer_mode
                                    == crate::types::PixelizerMode::TopLeft,
                                "Top-Left (Crisp)",
                            )
                            .clicked()
                        {
                            self.retro_filters.pixelizer_mode =
                                crate::types::PixelizerMode::TopLeft;
                            changed = true;
                        }
                        if ui
                            .selectable_label(
                                self.retro_filters.pixelizer_mode
                                    == crate::types::PixelizerMode::BlockAverage,
                                "Block Average",
                            )
                            .clicked()
                        {
                            self.retro_filters.pixelizer_mode =
                                crate::types::PixelizerMode::BlockAverage;
                            changed = true;
                        }
                    });
            });
            ui.add_space(2.0);
            ui.horizontal_wrapped(|ui| {
                ui.label("Posterize:");
                for (lvl, lbl) in [(0u8, "Off"), (16u8, "RGB444"), (32u8, "RGB555")] {
                    if vgui_button(ui, lbl, self.retro_filters.posterize_levels == lvl, pal)
                        .clicked()
                    {
                        self.retro_filters.posterize_levels = lvl;
                        changed = true;
                    }
                }
            });
            let mut post_lvl = self.retro_filters.posterize_levels;
            let post_resp = ui.add(
                egui::Slider::new(&mut post_lvl, 0..=64)
                    .text("Levels (0=Off)"),
            );
            if post_resp.changed() {
                self.retro_filters.posterize_levels = if post_lvl == 1 { 2 } else { post_lvl };
                changed = true;
            }
            self.dragging_slider |= post_resp.dragged();
        });

        ui.add_space(4.0);
        vgui_panel_frame(pal, true).show(ui, |ui| {
            ui.label(
                egui::RichText::new("INDEXED PALETTE + DITHER")
                    .strong()
                    .color(pal.accent),
            );
            changed |= ui
                .checkbox(&mut self.retro_filters.dither_enabled, "Enable Indexed Dither")
                .changed();
            changed |= render_dither_channel_checkboxes(
                ui,
                &mut self.retro_filters.dither_channels,
                pal,
            );

            if ui
                .checkbox(
                    &mut self.extended_filters.use_active_palette_for_dither,
                    "Follow Active Paint Palette",
                )
                .changed()
            {
                if self.extended_filters.use_active_palette_for_dither {
                    self.extended_filters.dither_palette_id = None;
                    self.sync_dither_palette_from_library();
                }
                changed = true;
            }

            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Find:").small().color(pal.text_muted));
                ui.add(
                    egui::TextEdit::singleline(&mut self.dither_palette_search)
                        .desired_width((ui.available_width() - 60.0).max(60.0))
                        .hint_text("name or tag..."),
                );
                if !self.dither_palette_search.is_empty()
                    && vgui_button(ui, "×", false, pal).clicked()
                {
                    self.dither_palette_search.clear();
                }
            });

            let pal_name: String = if self.extended_filters.use_active_palette_for_dither {
                let ap = self.palette_library.active_palette();
                format!("Active: {} ({})", ap.name, ap.colors.len())
            } else if let Some(ref pid) = self.extended_filters.dither_palette_id {
                if let Some(lp) = self.palette_library.palette_by_id(pid) {
                    format!("{} ({})", lp.name, lp.colors.len())
                } else {
                    "Custom / Active".to_string()
                }
            } else {
                match &self.retro_filters.palette {
                    PalettePreset::Hl1 => "HL1 Industrial (16)".to_string(),
                    PalettePreset::Ps1 => "PS1 Warm (32)".to_string(),
                    PalettePreset::Pico8 => "PICO-8 (16)".to_string(),
                    PalettePreset::GameBoy => "GameBoy Olive (4)".to_string(),
                    PalettePreset::Custom(c) => format!("Custom ({})", c.len()),
                }
            };

            let filtered_lib: Vec<(String, String, usize)> = self
                .palette_library
                .filter(&self.dither_palette_search, &[])
                .into_iter()
                .map(|p| (p.id.clone(), p.name.clone(), p.colors.len()))
                .collect();

            ui.horizontal_wrapped(|ui| {
                ui.label("Palette:");
                egui::ComboBox::from_id_salt("retro_palette_combo")
                    .selected_text(&pal_name)
                    .show_ui(ui, |ui| {
                        ui.label(
                            egui::RichText::new("Classic Retro Presets")
                                .small()
                                .strong()
                                .color(pal.text_muted),
                        );
                        for (preset, lbl) in [
                            (PalettePreset::Hl1, "HL1 Industrial (16)"),
                            (PalettePreset::Ps1, "PS1 Warm (32)"),
                            (PalettePreset::Pico8, "PICO-8 (16)"),
                            (PalettePreset::GameBoy, "GameBoy Olive (4)"),
                        ] {
                            let is_sel = !self.extended_filters.use_active_palette_for_dither
                                && self.extended_filters.dither_palette_id.is_none()
                                && self.retro_filters.palette == preset;
                            if ui.selectable_label(is_sel, lbl).clicked() {
                                self.extended_filters.use_active_palette_for_dither = false;
                                self.extended_filters.dither_palette_id = None;
                                self.retro_filters.palette = preset;
                                changed = true;
                            }
                        }

                        ui.separator();
                        ui.label(
                            egui::RichText::new(format!(
                                "Library Palettes ({})",
                                filtered_lib.len()
                            ))
                            .small()
                            .strong()
                            .color(pal.accent),
                        );
                        if filtered_lib.is_empty() {
                            ui.label(
                                egui::RichText::new("(No matching palettes)")
                                    .small()
                                    .color(pal.text_muted),
                            );
                        }
                        for (pid, pname, pcount) in &filtered_lib {
                            let is_sel = !self.extended_filters.use_active_palette_for_dither
                                && self.extended_filters.dither_palette_id.as_deref()
                                    == Some(pid.as_str());
                            if ui
                                .selectable_label(is_sel, format!("{pname} ({pcount})"))
                                .clicked()
                            {
                                self.extended_filters.use_active_palette_for_dither = false;
                                self.extended_filters.dither_palette_id = Some(pid.clone());
                                self.sync_dither_palette_from_library();
                                changed = true;
                            }
                        }
                    });

                if !self.extended_filters.use_active_palette_for_dither {
                    if let Some(ref pid) = self.extended_filters.dither_palette_id.clone() {
                        if vgui_button(ui, "Use in Paint", false, pal)
                            .on_hover_text("Select this palette in the left Color & Palette panel")
                            .clicked()
                            && self.palette_library.select_palette(pid)
                        {
                            self.palette_ui.selected_swatch = None;
                            self.palette_ui.rename_active = false;
                            self.mark_project_dirty();
                        }
                    }
                }
            });

            ui.horizontal_wrapped(|ui| {
                ui.label("Dither:");
                egui::ComboBox::from_id_salt("retro_dither_combo")
                    .selected_text(format!("{:?}", self.retro_filters.dither_mode))
                    .show_ui(ui, |ui| {
                        for mode in [
                            DitherMode::None,
                            DitherMode::Bayer2x2,
                            DitherMode::Bayer4x4,
                            DitherMode::Bayer8x8,
                            DitherMode::FloydSteinberg,
                            DitherMode::Atkinson,
                            DitherMode::BlueNoiseOrdered,
                        ] {
                            if ui
                                .selectable_label(
                                    self.retro_filters.dither_mode == mode,
                                    format!("{mode:?}"),
                                )
                                .clicked()
                            {
                                self.retro_filters.dither_mode = mode;
                                changed = true;
                            }
                        }
                    });
            });

            let dither_resp = ui.add(
                egui::Slider::new(&mut self.retro_filters.dither_strength, 0.0..=1.5)
                    .text("Strength"),
            );
            changed |= dither_resp.changed();
            self.dragging_slider |= dither_resp.dragged();
            changed |= ui
                .checkbox(
                    &mut self.retro_filters.dither_seamless_wrap,
                    "Seamless Horizontal Wrap (Error Diffusion)",
                )
                .changed();

            let preview_colors = self
                .resolve_dither_palette_colors()
                .unwrap_or_else(|| palette_colors(&self.retro_filters.palette));
            ui.horizontal_wrapped(|ui| {
                for c in preview_colors.iter().take(32) {
                    let (r, _) = ui.allocate_exact_size(Vec2::splat(11.0), Sense::hover());
                    ui.painter().rect_filled(
                        r,
                        Rounding::ZERO,
                        Color32::from_rgb(c[0], c[1], c[2]),
                    );
                }
                if preview_colors.len() > 32 {
                    ui.label(
                        egui::RichText::new(format!("+{}", preview_colors.len() - 32))
                            .monospace()
                            .small()
                            .color(pal.text_muted),
                    );
                }
            });
        });

        ui.add_space(4.0);
        vgui_panel_frame(pal, true).show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    egui::RichText::new("EXTENDED FILTERS")
                        .strong()
                        .color(pal.accent),
                );
                if vgui_button(ui, "Reset", false, pal).clicked() {
                    let keep_pal = self.extended_filters.use_active_palette_for_dither;
                    self.extended_filters = ExtendedFilterOptions::default();
                    self.extended_filters.use_active_palette_for_dither = keep_pal;
                    changed = true;
                }
            });

            changed |= ui
                .checkbox(&mut self.extended_filters.tileable_enabled, "Make Tileable (Seamless Blend)")
                .changed();
            if self.extended_filters.tileable_enabled {
                let r = ui.add(
                    egui::Slider::new(&mut self.extended_filters.tileable_blend_width, 0.02..=0.5)
                        .text("Blend Width"),
                );
                changed |= r.changed();
                self.dragging_slider |= r.dragged();
            }

            changed |= ui
                .checkbox(&mut self.extended_filters.hsl_enabled, "Hue / Sat / Lightness")
                .changed();
            if self.extended_filters.hsl_enabled {
                let r1 = ui.add(
                    egui::Slider::new(&mut self.extended_filters.hue_deg, -180.0..=180.0)
                        .text("Hue°"),
                );
                let r2 = ui.add(
                    egui::Slider::new(&mut self.extended_filters.sat_mul, 0.0..=2.0)
                        .text("Saturation"),
                );
                let r3 = ui.add(
                    egui::Slider::new(&mut self.extended_filters.light_offset, -1.0..=1.0)
                        .text("Lightness"),
                );
                changed |= r1.changed() || r2.changed() || r3.changed();
                self.dragging_slider |= r1.dragged() || r2.dragged() || r3.dragged();
            }

            changed |= ui
                .checkbox(&mut self.extended_filters.levels_enabled, "Levels")
                .changed();
            if self.extended_filters.levels_enabled {
                let r1 = ui.add(
                    egui::Slider::new(&mut self.extended_filters.in_black, 0.0..=0.95)
                        .text("In Black"),
                );
                let r2 = ui.add(
                    egui::Slider::new(&mut self.extended_filters.gamma, 0.1..=4.0)
                        .text("Gamma"),
                );
                let r3 = ui.add(
                    egui::Slider::new(&mut self.extended_filters.in_white, 0.02..=1.0)
                        .text("In White"),
                );
                changed |= r1.changed() || r2.changed() || r3.changed();
                self.dragging_slider |= r1.dragged() || r2.dragged() || r3.dragged();
            }

            changed |= ui
                .checkbox(&mut self.extended_filters.blur_enabled, "Gaussian Blur")
                .changed();
            if self.extended_filters.blur_enabled {
                let r = ui.add(
                    egui::Slider::new(&mut self.extended_filters.blur_radius, 0..=16)
                        .text("Radius"),
                );
                changed |= r.changed();
                self.dragging_slider |= r.dragged();
            }

            changed |= ui
                .checkbox(&mut self.extended_filters.sharpen_enabled, "Sharpen")
                .changed();
            if self.extended_filters.sharpen_enabled {
                let r = ui.add(
                    egui::Slider::new(&mut self.extended_filters.sharpen_amount, 0.0..=2.0)
                        .text("Amount"),
                );
                changed |= r.changed();
                self.dragging_slider |= r.dragged();
            }

            changed |= ui
                .checkbox(&mut self.extended_filters.emboss_enabled, "Emboss")
                .changed();
            if self.extended_filters.emboss_enabled {
                let r = ui.add(
                    egui::Slider::new(&mut self.extended_filters.emboss_strength, 0.0..=2.0)
                        .text("Strength"),
                );
                let r_ang = ui.add(
                    egui::Slider::new(&mut self.extended_filters.emboss_angle_deg, 0.0..=360.0)
                        .text("Angle°"),
                );
                changed |= r.changed() || r_ang.changed();
                self.dragging_slider |= r.dragged() || r_ang.dragged();
            }

            changed |= ui
                .checkbox(&mut self.extended_filters.noise_enabled, "Grain / Noise")
                .changed();
            if self.extended_filters.noise_enabled {
                let r = ui.add(
                    egui::Slider::new(&mut self.extended_filters.noise_amount, 0.0..=0.5)
                        .text("Amount"),
                );
                changed |= r.changed();
                self.dragging_slider |= r.dragged();
                ui.horizontal(|ui| {
                    changed |= ui
                        .checkbox(&mut self.extended_filters.noise_monochrome, "Monochrome")
                        .changed();
                    ui.label("Seed:");
                    changed |= ui
                        .add(egui::DragValue::new(&mut self.extended_filters.noise_seed).speed(1))
                        .changed();
                });
            }

            let can_bake = self
                .layers
                .selected_layer()
                .is_some_and(|l| matches!(l.kind, LayerKind::Base | LayerKind::Paint));
            if ui
                .add_enabled(can_bake, egui::Button::new("Bake Extended Filters to Layer"))
                .clicked()
            {
                self.history.push_snapshot(&self.layers);
                let idx = self.layers.selected_index;
                let w = self.layers.width;
                let h = self.layers.height;
                let seamless = self.seamless_paint;
                if let Some(layer) = self.layers.layers.get_mut(idx) {
                    layer.rgba = apply_extended_filters(
                        &layer.rgba,
                        w,
                        h,
                        &self.extended_filters,
                        seamless,
                    );
                    crate::history::notify_layer_mutated(layer);
                    self.history.bump_layer_epoch(layer.id);
                    changed = true;
                    self.status_hint = "Baked extended filters onto selected layer.".to_string();
                } else {
                    self.history.undo_stack.pop();
                }
            }
        });

        ui.add_space(4.0);
        vgui_panel_frame(pal, true).show(ui, |ui| {
            ui.label(
                egui::RichText::new("TEXTURE SIZE CONVERTER")
                    .strong()
                    .color(pal.accent),
            );
            ui.horizontal_wrapped(|ui| {
                for sz in [64u32, 128, 256, 512, 1024, 2048, 4096] {
                    if vgui_button(
                        ui,
                        &format!("{sz}"),
                        self.resize_target_w == sz && self.resize_target_h == sz,
                        pal,
                    )
                    .clicked()
                    {
                        self.resize_target_w = sz;
                        self.resize_target_h = sz;
                    }
                }
            });
            ui.horizontal(|ui| {
                ui.label("W:");
                ui.add(egui::DragValue::new(&mut self.resize_target_w).range(1..=4096));
                ui.label("H:");
                ui.add(egui::DragValue::new(&mut self.resize_target_h).range(1..=4096));
            });
            ui.horizontal_wrapped(|ui| {
                ui.label("Filter:");
                if vgui_button(
                    ui,
                    "Nearest",
                    self.resize_filter == ResizeFilter::Nearest,
                    pal,
                )
                .clicked()
                {
                    self.resize_filter = ResizeFilter::Nearest;
                }
                if vgui_button(
                    ui,
                    "Bilinear",
                    self.resize_filter == ResizeFilter::Bilinear,
                    pal,
                )
                .clicked()
                {
                    self.resize_filter = ResizeFilter::Bilinear;
                }
            });
            if vgui_button(
                ui,
                &format!(
                    "Apply Stack Resize ({}x{})",
                    self.resize_target_w, self.resize_target_h
                ),
                false,
                pal,
            )
            .clicked()
            {
                self.history.push_snapshot(&self.layers);
                self.layers
                    .resize(self.resize_target_w, self.resize_target_h, self.resize_filter);
                self.mark_project_dirty();
                self.mark_maps_dirty();
                self.status_hint = format!(
                    "Resized LayerStack to {}x{} ({:?}).",
                    self.resize_target_w, self.resize_target_h, self.resize_filter
                );
            }
        });

        ui.add_space(4.0);
        vgui_panel_frame(pal, true).show(ui, |ui| {
            ui.label(
                egui::RichText::new("UV SEAM DILATION")
                    .strong()
                    .color(pal.accent),
            );
            changed |= ui
                .checkbox(&mut self.retro_filters.uv_dilation_enabled, "Enable UV Dilation")
                .changed();
            let dil_resp = ui.add(
                egui::Slider::new(&mut self.retro_filters.uv_dilation_px, 0..=32)
                    .text("Radius (px)"),
            );
            changed |= dil_resp.changed();
            self.dragging_slider |= dil_resp.dragged();
        });

        if changed {
            self.mark_project_dirty();
            self.mark_maps_dirty();
        }
    }

    fn render_tab_export(&mut self, ui: &mut egui::Ui, pal: &ThemePalette) {
        if self.dirty_maps || self.proxy_maps.is_some() {
            self.recompute_maps_full_now();
        }

        self.export_ui.sync_pack_template(&mut self.export_options);
        let snap_opt = if self.preferences.export.include_pbrb_in_pack {
            Some(self.build_project_snapshot())
        } else {
            None
        };
        let outcome = crate::ui_export::render_export_tab_ex(
            ui,
            &mut self.export_ui,
            &mut self.dialog_runner,
            &mut self.export_asset_name,
            &mut self.godot_res_prefix,
            &mut self.export_format,
            self.viewport.nearest_filter,
            &mut self.export_options,
            &self.material_channels,
            &self.cached_maps,
            &self.channel_params,
            &self.meshes,
            snap_opt.as_ref(),
            &self.available_presets,
            pal,
        );
        if outcome.pack_template_changed {
            self.export_ui.sync_pack_template(&mut self.export_options);
            self.mark_project_dirty();
        }
        if outcome.options_changed {
            self.mark_project_dirty();
        }
        if let Some(dir) = outcome.export_dir_changed {
            self.last_project_export_dir = Some(dir.clone());
            self.mark_project_dirty();
            self.preferences.export.last_export_dir = Some(dir);
            self.persist_preferences_if_configured();
        }
        if outcome.export_report.is_some() {
            if let Some(dir) = self.export_ui.export_dir_path() {
                self.last_project_export_dir = Some(dir);
            }
            if let Some(t) = self.export_ui.last_export_target {
                self.last_export_target = Some(t);
            }
            self.mark_project_dirty();
        }
        if let Some(msg) = outcome.status_message {
            self.status_hint = msg;
        }
        if let Some(err) = outcome.error {
            self.status_hint = format!("Export error: {err}");
        }
        if outcome.quick_re_export_requested {
            let ctx = ui.ctx().clone();
            self.quick_re_export_with_ctx(Some(&ctx));
        }
        if outcome.batch_convert_requested {
            self.run_batch_convert_from_ui();
        }

        ui.add_space(4.0);
        vgui_panel_frame(pal, true).show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    egui::RichText::new("LIVE OUTPUT PREVIEW")
                        .strong()
                        .color(pal.accent),
                );
                let preview_text = self.current_export_preview_text();
                if vgui_button(ui, "Copy", false, pal).clicked() {
                    ui.ctx().copy_text(preview_text);
                    self.status_hint = "Copied export preview script to clipboard.".to_string();
                }
            });

            ui.horizontal_wrapped(|ui| {
                if vgui_button(
                    ui,
                    "Blender .py",
                    self.export_preview_mode == ExportPreviewMode::Blender,
                    pal,
                )
                .clicked()
                {
                    self.export_preview_mode = ExportPreviewMode::Blender;
                }
                if vgui_button(
                    ui,
                    "Godot .tres",
                    self.export_preview_mode == ExportPreviewMode::Godot,
                    pal,
                )
                .clicked()
                {
                    self.export_preview_mode = ExportPreviewMode::Godot;
                }
                if vgui_button(
                    ui,
                    ".pbrb Manifest",
                    self.export_preview_mode == ExportPreviewMode::Pbrb,
                    pal,
                )
                .clicked()
                {
                    self.export_preview_mode = ExportPreviewMode::Pbrb;
                }
            });

            let code = self.current_export_preview_text();
            egui::Frame::none()
                .fill(pal.bg_deep)
                .stroke(Stroke::new(1.0_f32, pal.bevel_dark))
                .inner_margin(egui::Margin::same(6.0))
                .show(ui, |ui| {
                    egui::ScrollArea::both()
                        .max_height(260.0)
                        .show(ui, |ui| {
                            ui.label(
                                egui::RichText::new(code)
                                    .monospace()
                                    .color(pal.text_main),
                            );
                        });
                });
        });
    }

    fn current_export_preview_text(&self) -> String {
        match self.export_preview_mode {
            ExportPreviewMode::Blender => crate::export::generate_blender_py_with_mask(
                &self.export_asset_name,
                &self.channel_params,
                self.export_format,
                self.viewport.nearest_filter,
                &self.material_channels,
                &self.export_options,
            ),
            ExportPreviewMode::Godot => {
                let effective_prefix = if self.export_options.godot.auto_detect_paths {
                    self.export_ui
                        .export_dir_path()
                        .map(|d| {
                            crate::export::resolve_godot_export_prefix(
                                &d,
                                &self.godot_res_prefix,
                                true,
                            )
                        })
                        .unwrap_or_default()
                } else {
                    self.godot_res_prefix.clone()
                };
                crate::export::generate_godot_tres_with_mask(
                    &self.export_asset_name,
                    &self.channel_params,
                    self.export_format,
                    self.viewport.nearest_filter,
                    &effective_prefix,
                    &self.material_channels,
                    &self.export_options,
                )
            }
            ExportPreviewMode::Pbrb => {
                let manifest = serde_json::json!({
                    "format": "PBRB0001",
                    "project": format!("{}.pbrb", self.project_name),
                    "resolution": [self.layers.width, self.layers.height],
                    "normal_convention": if self.channel_params.normal_flip_y { "DirectX_-Y" } else { "OpenGL_+Y" },
                    "seamless": self.seamless_paint,
                    "layers": self.layers.layers.iter().map(|l| serde_json::json!({
                        "id": l.id,
                        "name": l.name,
                        "kind": format!("{:?}", l.kind),
                        "visible": l.visible,
                        "has_mask": l.mask.is_some(),
                    })).collect::<Vec<_>>(),
                });
                serde_json::to_string_pretty(&manifest).unwrap_or_default()
            }
        }
    }

    fn render_center_split(&mut self, ctx: &egui::Context, pal: &ThemePalette) {
        egui::CentralPanel::default()
            .frame(vgui_panel_frame(pal, false))
            .show(ctx, |ui| {
                let avail = ui.available_rect_before_wrap();
                self.last_layout_report.center_rect = avail;

                let split = solve_split_rects(avail, self.split_ratio, self.layout_mode);
                match split.effective_mode {
                    WorkspaceLayoutMode::Viewport3DOnly => {
                        self.last_layout_report.pane_3d_rect = split.left_rect;
                        self.last_layout_report.pane_2d_rect = Rect::ZERO;
                        self.last_layout_report.well_2d_rect = Rect::ZERO;
                        self.last_layout_report.hud_2d_top_rect = None;
                        self.last_layout_report.hud_2d_bot_rect = None;

                        ui.allocate_new_ui(egui::UiBuilder::new().max_rect(split.left_rect), |ui| {
                            ui.set_clip_rect(split.left_rect);
                            self.render_3d_pane(ui, ctx, pal);
                        });
                    }
                    WorkspaceLayoutMode::Viewport2DOnly => {
                        self.last_layout_report.pane_3d_rect = Rect::ZERO;
                        self.last_layout_report.well_3d_rect = Rect::ZERO;
                        self.last_layout_report.hud_3d_top_rect = None;
                        self.last_layout_report.hud_3d_bot_rect = None;
                        self.last_layout_report.pane_2d_rect = split.right_rect;

                        ui.allocate_new_ui(egui::UiBuilder::new().max_rect(split.right_rect), |ui| {
                            ui.set_clip_rect(split.right_rect);
                            self.render_2d_pane(ui, ctx, pal);
                        });
                    }
                    WorkspaceLayoutMode::SplitHorizontal | WorkspaceLayoutMode::SplitVertical => {
                        self.last_layout_report.pane_3d_rect = split.left_rect;
                        self.last_layout_report.pane_2d_rect = split.right_rect;

                        // First Pane: 3D PBR Viewport
                        ui.allocate_new_ui(
                            egui::UiBuilder::new().max_rect(split.left_rect),
                            |ui| {
                                ui.set_clip_rect(split.left_rect);
                                self.render_3d_pane(ui, ctx, pal);
                            },
                        );

                        // Draggable Splitter
                        if split.splitter_rect.width() > 0.0 && split.splitter_rect.height() > 0.0 {
                            let split_resp = ui.interact(
                                split.splitter_rect,
                                ui.id().with("center_split_drag"),
                                Sense::click_and_drag(),
                            );
                            if split_resp.hovered() || split_resp.dragged() {
                                ctx.set_cursor_icon(if split.is_vertical {
                                    egui::CursorIcon::ResizeVertical
                                } else {
                                    egui::CursorIcon::ResizeHorizontal
                                });
                            }
                            if split_resp.dragged() {
                                if split.is_vertical {
                                    let usable =
                                        (avail.height() - split.splitter_rect.height()).max(1.0);
                                    let delta = split_resp.drag_delta().y;
                                    self.split_ratio =
                                        ((split.left_rect.height() + delta) / usable)
                                            .clamp(0.20, 0.80);
                                } else {
                                    let usable =
                                        (avail.width() - split.splitter_rect.width()).max(1.0);
                                    let delta = split_resp.drag_delta().x;
                                    self.split_ratio =
                                        ((split.left_rect.width() + delta) / usable)
                                            .clamp(0.20, 0.80);
                                }
                                if self.preferences.general.remember_layout {
                                    self.preferences.general.default_split_ratio = self.split_ratio;
                                }
                            }
                            if split_resp.drag_stopped() && self.preferences.general.remember_layout
                            {
                                self.preferences.general.default_split_ratio = self.split_ratio;
                                self.persist_preferences_if_configured();
                            }
                            ui.painter().rect_filled(
                                split.splitter_rect,
                                Rounding::ZERO,
                                if split_resp.hovered() {
                                    pal.bg_hover
                                } else {
                                    pal.bg_panel
                                },
                            );
                            paint_raised_bevel(ui.painter(), split.splitter_rect, pal);
                        }

                        // Second Pane: 2D UV / Texture Canvas
                        ui.allocate_new_ui(
                            egui::UiBuilder::new().max_rect(split.right_rect),
                            |ui| {
                                ui.set_clip_rect(split.right_rect);
                                self.render_2d_pane(ui, ctx, pal);
                            },
                        );
                    }
                }
            });
    }

    fn render_3d_pane(&mut self, ui: &mut egui::Ui, ctx: &egui::Context, pal: &ThemePalette) {
        let pane_rect = ui.max_rect();
        ui.vertical(|ui| {
            ui.spacing_mut().slider_width = (pane_rect.width() * 0.28).clamp(36.0, 96.0);
            let combo_w = (pane_rect.width() * 0.34).clamp(48.0, 92.0);
            let narrow_3d = pane_rect.width() < 520.0;
            // Compact single-row 3D viewport header
            let render_3d_header = |ui: &mut egui::Ui, app: &mut PbrBuddyApp| {
                ui.label(
                    egui::RichText::new("3D PBR")
                        .strong()
                        .color(pal.accent),
                );
                crate::ui_help::doc_help_button(ui, "viewport_3d_pom", &mut app.help_ui, pal);

                let mesh_lbl = app
                    .custom_mesh_name
                    .clone()
                    .unwrap_or_else(|| format!("{:?}", app.viewport.mesh_primitive));
                egui::ComboBox::from_id_salt("mesh_combo")
                    .selected_text(mesh_lbl)
                    .width(combo_w.min(84.0))
                    .show_ui(ui, |ui| {
                        for prim in [
                            MeshPrimitive::Cube,
                            MeshPrimitive::Sphere,
                            MeshPrimitive::Plane,
                            MeshPrimitive::Cylinder,
                            MeshPrimitive::Torus,
                        ] {
                            let active = app.custom_mesh_name.is_none()
                                && app.viewport.mesh_primitive == prim;
                            if ui
                                .selectable_label(active, format!("{prim:?}"))
                                .clicked()
                            {
                                app.select_primitive(prim);
                            }
                        }
                        ui.separator();
                        if ui.button("Import .obj / .glb / .gltf...").clicked() {
                            app.action_import_model(Some(ctx));
                        }
                    });

                ui.menu_button("Camera ▾", |ui| {
                    if ui.button("Frame Mesh (F)").clicked() {
                        if let Some((min_v, max_v)) = compute_scene_bounds(&app.meshes) {
                            app.viewport.camera.frame_bounds(min_v, max_v);
                            app.dirty_3d_tex = true;
                            app.status_hint = "Framed 3D mesh.".to_string();
                        }
                        ui.close_menu();
                    }
                    if ui.button("Reset Camera (R)").clicked() {
                        app.viewport.camera.reset();
                        app.dirty_3d_tex = true;
                        ui.close_menu();
                    }
                    let proj_lbl = match app.viewport.camera.projection {
                        ProjectionMode::Perspective => "Projection: Perspective (switch to Ortho)",
                        ProjectionMode::Orthographic => "Projection: Ortho (switch to Persp)",
                    };
                    if ui.button(proj_lbl).clicked() {
                        app.viewport.camera.projection = match app.viewport.camera.projection {
                            ProjectionMode::Perspective => ProjectionMode::Orthographic,
                            ProjectionMode::Orthographic => ProjectionMode::Perspective,
                        };
                        app.dirty_3d_tex = true;
                    }
                    let nav_lbl = match app.viewport.camera.nav_mode {
                        NavMode::Orbit => "Nav: Orbit (switch to Fly)",
                        NavMode::Fly => "Nav: Fly (switch to Orbit)",
                    };
                    if ui.button(nav_lbl).clicked() {
                        app.viewport.camera.toggle_nav_mode();
                        app.dirty_3d_tex = true;
                    }
                    if ui.checkbox(&mut app.viewport.auto_rotate, "Auto-Spin").changed() {}
                    if app.viewport.auto_rotate {
                        ui.add(
                            egui::Slider::new(
                                &mut app.viewport_options.auto_rotate_speed,
                                -3.0..=3.0,
                            )
                            .text("Spin Speed"),
                        );
                    }
                    if app.viewport.camera.projection == ProjectionMode::Perspective {
                        if ui
                            .add(
                                egui::Slider::new(&mut app.viewport.camera.fov_deg, 20.0..=110.0)
                                    .text("FOV")
                                    .suffix("°"),
                            )
                            .changed()
                        {
                            app.dirty_3d_tex = true;
                        }
                    } else if ui
                        .add(
                            egui::Slider::new(&mut app.viewport.camera.ortho_scale, 0.25..=10.0)
                                .text("Ortho Scale"),
                        )
                        .changed()
                    {
                        app.dirty_3d_tex = true;
                    }
                    ui.separator();
                    ui.label(egui::RichText::new("View Presets").small().color(pal.text_muted));
                    ui.horizontal_wrapped(|ui| {
                        for preset in crate::camera::CameraPreset::ALL {
                            if vgui_button(ui, preset.label(), false, pal).clicked() {
                                app.viewport.camera.apply_preset(preset);
                                app.dirty_3d_tex = true;
                            }
                        }
                    });
                });

                ui.menu_button("Lighting ▾", |ui| {
                    ui.horizontal(|ui| {
                        ui.label("Light:");
                        egui::ComboBox::from_id_salt("light_combo")
                            .selected_text(format!("{:?}", app.viewport.light_preset))
                            .show_ui(ui, |ui| {
                                for preset in [
                                    LightPreset::Studio,
                                    LightPreset::Hl2Warm,
                                    LightPreset::IndustrialCool,
                                    LightPreset::Unlit,
                                    LightPreset::Custom,
                                ] {
                                    if ui
                                        .selectable_label(
                                            app.viewport.light_preset == preset,
                                            format!("{preset:?}"),
                                        )
                                        .clicked()
                                    {
                                        app.viewport.apply_light_preset(preset);
                                        app.dirty_3d_tex = true;
                                    }
                                }
                            });
                    });
                    ui.horizontal(|ui| {
                        ui.label("Env:");
                        egui::ComboBox::from_id_salt("env_preset_combo")
                            .selected_text(app.viewport.env_preset.label())
                            .show_ui(ui, |ui| {
                                for preset in EnvironmentPreset::ALL {
                                    if ui
                                        .selectable_label(
                                            app.viewport.env_preset == preset,
                                            preset.label(),
                                        )
                                        .clicked()
                                    {
                                        app.apply_environment_preset(preset);
                                    }
                                }
                            });
                    });
                    if ui
                        .add(
                            egui::Slider::new(&mut app.viewport_options.exposure, 0.2..=4.0)
                                .text("Exposure"),
                        )
                        .changed()
                    {
                        app.dirty_3d_tex = true;
                    }
                    if ui
                        .add(
                            egui::Slider::new(
                                &mut app.viewport_options.ambient_strength,
                                0.0..=1.5,
                            )
                            .text("Ambient"),
                        )
                        .changed()
                    {
                        app.dirty_3d_tex = true;
                    }
                    if ui
                        .add(
                            egui::Slider::new(
                                &mut app.viewport_options.env_rotation,
                                -std::f32::consts::PI..=std::f32::consts::PI,
                            )
                            .text("Env Rot"),
                        )
                        .changed()
                    {
                        app.dirty_3d_tex = true;
                    }
                    if ui
                        .add(
                            egui::Slider::new(
                                &mut app.viewport.light_azimuth,
                                -std::f32::consts::PI..=std::f32::consts::PI,
                            )
                            .text("Azimuth"),
                        )
                        .changed()
                    {
                        if app.viewport.light_preset != LightPreset::Unlit {
                            app.viewport.light_preset = LightPreset::Custom;
                        }
                        app.dirty_3d_tex = true;
                    }
                    if ui
                        .add(
                            egui::Slider::new(&mut app.viewport.light_elevation, -1.45..=1.45)
                                .text("Elevation"),
                        )
                        .changed()
                    {
                        if app.viewport.light_preset != LightPreset::Unlit {
                            app.viewport.light_preset = LightPreset::Custom;
                        }
                        app.dirty_3d_tex = true;
                    }
                });

                ui.menu_button("Display ▾", |ui| {
                    if ui.checkbox(&mut app.viewport.show_wireframe, "Wireframe").changed() {
                        app.dirty_3d_tex = true;
                    }
                    if ui
                        .checkbox(&mut app.viewport_options.uv_checker_overlay, "UV Checker")
                        .changed()
                    {
                        app.dirty_3d_tex = true;
                    }
                    if ui
                        .checkbox(&mut app.viewport.parallax_enabled, "POM (Parallax)")
                        .changed()
                    {
                        app.dirty_3d_tex = true;
                        app.mark_project_dirty();
                    }
                    if app.viewport.parallax_enabled {
                        if ui
                            .add(
                                egui::Slider::new(&mut app.viewport.parallax_scale, 0.0..=0.15)
                                    .step_by(0.005)
                                    .text("POM Depth"),
                            )
                            .changed()
                        {
                            app.dirty_3d_tex = true;
                            app.mark_project_dirty();
                        }
                        if ui
                            .add(
                                egui::Slider::new(&mut app.viewport.parallax_steps, 4..=32)
                                    .text("POM Layers"),
                            )
                            .changed()
                        {
                            app.dirty_3d_tex = true;
                            app.mark_project_dirty();
                        }
                    }
                    if ui
                        .add(
                            egui::Slider::new(&mut app.viewport.tiling, 1.0..=4.0)
                                .step_by(1.0)
                                .text("UV Tile"),
                        )
                        .changed()
                    {
                        app.dirty_3d_tex = true;
                        app.mark_project_dirty();
                    }
                });

                if vgui_button(ui, "POM", app.viewport.parallax_enabled, pal)
                    .on_hover_text("Toggle Godot-style Deep Height Parallax (POM)")
                    .clicked()
                {
                    app.viewport.parallax_enabled = !app.viewport.parallax_enabled;
                    app.dirty_3d_tex = true;
                    app.mark_project_dirty();
                }

                if vgui_button(ui, "Paint 3D", app.paint_3d_enabled, pal)
                    .on_hover_text("Paint directly on 3D mesh with LMB (Alt+LMB/MMB/RMB orbits)")
                    .clicked()
                {
                    app.paint_3d_enabled = !app.paint_3d_enabled;
                    app.status_hint = if app.paint_3d_enabled {
                        "3D Mesh Painting ON (LMB paints, MMB/RMB/Alt+LMB orbits).".to_string()
                    } else {
                        "3D Mesh Painting OFF (LMB orbits).".to_string()
                    };
                }
                if vgui_button(ui, "Screenshot", false, pal)
                    .on_hover_text("Save 3D viewport screenshot (F12)")
                    .clicked()
                {
                    app.trigger_screenshot_3d(Some(ctx));
                }
                if !app.last_mesh_warnings.is_empty() {
                    ui.label(
                        egui::RichText::new(format!("UV! ({})", app.last_mesh_warnings.len()))
                            .small()
                            .strong()
                            .color(pal.accent_bright),
                    )
                    .on_hover_text(app.last_mesh_warnings.join("\n"));
                }
            };
            if narrow_3d {
                egui::ScrollArea::horizontal()
                    .id_salt("pane_3d_row1_scroll")
                    .min_scrolled_width(0.0)
                    .scroll_bar_visibility(egui::scroll_area::ScrollBarVisibility::AlwaysHidden)
                    .show(ui, |ui| {
                        ui.horizontal(|ui| render_3d_header(ui, self));
                    });
            } else {
                ui.horizontal_wrapped(|ui| render_3d_header(ui, self));
            }

            // 3D Viewport Well (strictly bounded to pane_rect)
            let cursor_min = ui.cursor().min;
            let origin = Pos2::new(
                cursor_min.x.clamp(pane_rect.min.x, pane_rect.max.x),
                cursor_min.y.clamp(pane_rect.min.y, pane_rect.max.y),
            );
            let bounded_avail = Vec2::new(
                (pane_rect.max.x - origin.x).max(0.0),
                (pane_rect.max.y - origin.y).max(0.0),
            );
            let planned_well = well_rect_for_avail(bounded_avail, origin);
            let (allocated_well, resp) =
                ui.allocate_exact_size(planned_well.size(), Sense::click_and_drag());
            let well_rect = if allocated_well.intersects(pane_rect) {
                allocated_well.intersect(pane_rect)
            } else {
                Rect::from_min_size(origin, Vec2::ZERO)
            };

            let metrics = compute_viewport_metrics(
                well_rect.width(),
                well_rect.height(),
                ctx.pixels_per_point(),
                self.preferences.viewport.render_scale,
            );
            let hw_active = self.uses_hardware_3d_path();
            self.last_layout_report.well_3d_rect = well_rect;
            self.last_layout_report.viewport_3d_metrics = metrics;
            self.last_layout_report.hardware_3d_active = hw_active;

            let bg_rgb = self.effective_3d_bg_rgb();
            let surround = Color32::from_rgb(bg_rgb[0], bg_rgb[1], bg_rgb[2]);
            ui.painter().rect_filled(well_rect, Rounding::ZERO, surround);

            if self.viewport.auto_rotate {
                let dt = ctx.input(|i| i.stable_dt).clamp(0.001, 0.05);
                self.viewport
                    .camera
                    .step_turntable(dt, self.viewport_options.auto_rotate_speed);
                self.dirty_3d_tex = true;
                ctx.request_repaint();
            }

            if hw_active {
                let bg = bg_rgb;
                let use_checker = self.viewport_options.uv_checker_overlay;
                if use_checker {
                    let _ = self.ensure_uv_checker_maps();
                }
                let active_3d_maps: &PbrMaps = if use_checker {
                    self.uv_checker_maps.as_ref().unwrap()
                } else {
                    self.proxy_maps.as_ref().unwrap_or(&self.cached_maps)
                };
                let effective_ver = if use_checker {
                    self.maps_version ^ 0x4000_0000_0000_0000
                } else if self.proxy_maps.is_some() {
                    self.maps_version ^ 0x2000_0000_0000_0000
                } else {
                    self.maps_version
                };
                let upload_rect = if use_checker || self.proxy_maps.is_some() {
                    None
                } else {
                    self.dirty_3d_rect
                };
                self.gl_viewport.sync_scene_partial(
                    &self.meshes,
                    self.mesh_version,
                    active_3d_maps,
                    effective_ver,
                    upload_rect,
                    &self.viewport,
                    &self.viewport_options,
                    &self.material_channels,
                    bg,
                    self.preferences.viewport.render_scale,
                );
                self.dirty_3d_tex = false;
                self.dirty_3d_rect = None;
                if well_rect.width() >= 1.0 && well_rect.height() >= 1.0 {
                    ui.painter().add(self.gl_viewport.paint_callback(well_rect));
                }
            } else {
                self.ensure_3d_texture(ctx, metrics.physical_width, metrics.physical_height);
                if let Some(tex) = &self.tex_3d {
                    ui.painter().with_clip_rect(well_rect).image(
                        tex.id(),
                        well_rect,
                        Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                        Color32::WHITE,
                    );
                }
            }
            paint_sunken_bevel(ui.painter(), well_rect, pal);

            // Interactions over 3D well
            let (shift, alt, lmb_pressed, lmb_down, lmb_released, rmb_down, mmb_down, scroll_y) =
                ctx.input(|i| {
                    (
                        i.modifiers.shift,
                        i.modifiers.alt,
                        i.pointer.button_pressed(egui::PointerButton::Primary),
                        i.pointer.button_down(egui::PointerButton::Primary),
                        i.pointer.button_released(egui::PointerButton::Primary),
                        i.pointer.button_down(egui::PointerButton::Secondary),
                        i.pointer.button_down(egui::PointerButton::Middle),
                        i.smooth_scroll_delta.y,
                    )
                });
            self.rmb_held_3d = (resp.hovered() || resp.dragged()) && rmb_down && !shift;

            let paint_3d_lmb = self.paint_3d_enabled && !alt && !rmb_down && !mmb_down;
            if paint_3d_lmb {
                let raw_pressure = self.current_raw_pressure(ctx);
                if lmb_pressed && resp.hovered() {
                    if let Some(pos) = resp
                        .hover_pos()
                        .or_else(|| ctx.input(|i| i.pointer.interact_pos()))
                    {
                        self.begin_3d_paint_stroke(pos, well_rect, raw_pressure);
                    }
                } else if lmb_down && self.painting_3d_active {
                    if let Some(pos) = ctx.input(|i| i.pointer.interact_pos()) {
                        self.drag_3d_paint_stroke(pos, well_rect, raw_pressure);
                    }
                }
                if lmb_released || !lmb_down {
                    self.finish_3d_paint_stroke();
                }
            } else if self.painting_3d_active {
                self.finish_3d_paint_stroke();
            }

            let is_orbit_or_cam_drag = resp.dragged()
                && ((rmb_down && shift)
                    || (mmb_down && shift)
                    || !self.paint_3d_enabled
                    || alt
                    || mmb_down
                    || rmb_down);
            if is_orbit_or_cam_drag {
                if !self.orbit_cursor_locked {
                    self.orbit_cursor_locked = true;
                    ctx.send_viewport_cmd(egui::ViewportCommand::CursorGrab(
                        egui::CursorGrab::Locked,
                    ));
                    ctx.send_viewport_cmd(egui::ViewportCommand::CursorVisible(false));
                }
                let raw_motion: Vec2 = ctx.input(|i| {
                    let mut sum = Vec2::ZERO;
                    for ev in &i.events {
                        if let egui::Event::MouseMoved(d) = ev {
                            sum += *d;
                        }
                    }
                    sum
                });
                let delta = if raw_motion != Vec2::ZERO {
                    raw_motion
                } else {
                    resp.drag_delta()
                };
                if rmb_down && shift {
                    self.viewport.rotate_light(delta.x * 0.012, -delta.y * 0.012);
                    self.dirty_3d_tex = true;
                } else if mmb_down && shift {
                    self.viewport.camera.pan_drag(delta.x, delta.y);
                    self.dirty_3d_tex = true;
                } else if !self.paint_3d_enabled || alt || mmb_down || rmb_down {
                    self.viewport.camera.orbit_drag(delta.x, delta.y);
                    self.dirty_3d_tex = true;
                }
            } else if self.orbit_cursor_locked {
                self.orbit_cursor_locked = false;
                ctx.send_viewport_cmd(egui::ViewportCommand::CursorGrab(egui::CursorGrab::None));
                ctx.send_viewport_cmd(egui::ViewportCommand::CursorVisible(true));
            }

            if resp.hovered() && scroll_y.abs() > 0.01 {
                let units = scroll_y / 32.0;
                if rmb_down {
                    self.viewport.camera.adjust_fly_speed(units * 0.5);
                } else {
                    self.viewport.camera.zoom_scroll(units);
                    self.dirty_3d_tex = true;
                }
            }

            // Clipped HUD overlays
            if self.preferences.ui.show_viewport_hud {
                let disabled_badge = if self.viewport.solo != ChannelId::Final
                    && !self.material_channels.is_enabled(self.viewport.solo)
                {
                    " [DISABLED]"
                } else {
                    ""
                };
                let top_hud = format!(
                    "Mesh: {} | Solo: {}{} | {:?} | {}",
                    self.custom_mesh_name
                        .as_deref()
                        .unwrap_or(match self.viewport.mesh_primitive {
                            MeshPrimitive::Cube => "Cube",
                            MeshPrimitive::Sphere => "Sphere",
                            MeshPrimitive::Plane => "Plane",
                            MeshPrimitive::Cylinder => "Cylinder",
                            MeshPrimitive::Torus => "Torus",
                        }),
                    solo_label(self.viewport.solo),
                    disabled_badge,
                    self.viewport.camera.projection,
                    if hw_active { "GL" } else { "SW" },
                );
                let bot_hud = format!(
                    "LMB: Orbit | Shift+RMB: Light | RMB+WASD/QE: Fly ({:.1} m/s) | F: Recenter",
                    self.viewport.camera.fly_speed
                );
                let top_needed_w = (top_hud.len() as f32 * 6.2 + 12.0).max(40.0);
                let bot_needed_w = (bot_hud.len() as f32 * 6.2 + 12.0).max(40.0);
                let hud = solve_hud_badges(well_rect, top_needed_w, bot_needed_w, 18.0);
                if let Some(r) = hud.top_rect {
                    paint_hud_badge_clipped(
                        ui.painter(),
                        well_rect,
                        r,
                        &top_hud,
                        pal.text_main,
                        pal,
                    );
                }
                if let Some(r) = hud.bot_rect {
                    paint_hud_badge_clipped(
                        ui.painter(),
                        well_rect,
                        r,
                        &bot_hud,
                        pal.accent,
                        pal,
                    );
                }
                self.last_layout_report.hud_3d_top_rect = hud.top_rect;
                self.last_layout_report.hud_3d_bot_rect = hud.bot_rect;
            } else {
                self.last_layout_report.hud_3d_top_rect = None;
                self.last_layout_report.hud_3d_bot_rect = None;
            }
        });
    }

    fn render_2d_pane(&mut self, ui: &mut egui::Ui, ctx: &egui::Context, pal: &ThemePalette) {
        let pane_rect = ui.max_rect();
        ui.vertical(|ui| {
            let narrow_2d = pane_rect.width() < 520.0;
            // Header row
            let render_2d_header = |ui: &mut egui::Ui, app: &mut PbrBuddyApp| {
                ui.label(
                    egui::RichText::new("2D UV")
                        .strong()
                        .color(pal.accent),
                );
                crate::ui_help::doc_help_button(ui, "viewport_2d_seamless", &mut app.help_ui, pal);
                ui.menu_button("View ▾", |ui| {
                    ui.checkbox(&mut app.show_grid_2d, "Pixel Grid");
                    ui.checkbox(&mut app.show_uv_2d, "UV Wireframe Overlay");
                    if ui.checkbox(&mut app.watch_base_image_enabled, "Watch Base Image").changed() {
                        app.last_watched_meta = app
                            .watched_base_image
                            .as_deref()
                            .and_then(Self::read_file_meta);
                        app.mark_project_dirty();
                        app.status_hint = if app.watch_base_image_enabled {
                            "Watch Base Image enabled.".to_string()
                        } else {
                            "Watch Base Image disabled.".to_string()
                        };
                    }
                    ui.separator();
                    ui.label(egui::RichText::new("Tiling Preview").small().color(pal.text_muted));
                    ui.horizontal(|ui| {
                        for (mode, lbl) in [(1u32, "1x1"), (2, "2x2"), (3, "3x3")] {
                            if vgui_button(
                                ui,
                                lbl,
                                app.viewport_options.tiling_preview_2d == mode,
                                pal,
                            )
                            .clicked()
                            {
                                app.viewport_options.tiling_preview_2d = mode;
                            }
                        }
                    });
                    ui.separator();
                    if ui.button("Fit Canvas (F)").clicked() {
                        app.zoom_2d = 1.0;
                        app.pan_2d = [0.0, 0.0];
                        ui.close_menu();
                    }
                    if ui.button("Zoom 1:1 Native").clicked() {
                        let pane_w = (pane_rect.width() - 24.0).max(16.0);
                        let pane_h = (pane_rect.height() - 72.0).max(16.0);
                        let tw = app.layers.width.max(1) as f32;
                        let th = app.layers.height.max(1) as f32;
                        let fit_s = (pane_w / tw).min(pane_h / th).max(0.1);
                        app.zoom_2d = (1.0 / fit_s).clamp(0.25, 12.0);
                        app.pan_2d = [0.0, 0.0];
                        ui.close_menu();
                    }
                    ui.separator();
                    if ui.button("Load Base Texture...").clicked() {
                        app.action_import_base_texture(false, Some(ctx));
                        ui.close_menu();
                    }
                    if ui.button("Reset Sample Project").clicked() {
                        app.request_new_project_with_guard();
                        ui.close_menu();
                    }
                });

                ui.menu_button("Transform ▾", |ui| {
                    if ui.button("Offset Half-Canvas (W/2, H/2)").clicked() {
                        let _ = app.apply_offset_half_canvas(false);
                        ui.close_menu();
                    }
                    if ui.button("Un-Offset (-W/2, -H/2)").clicked() {
                        let _ = app.apply_offset_half_canvas(true);
                        ui.close_menu();
                    }
                    ui.separator();
                    if ui.button("Flip Horizontal").clicked() {
                        let _ = app.flip_selection_or_layer_horizontal();
                        ui.close_menu();
                    }
                    if ui.button("Flip Vertical").clicked() {
                        let _ = app.flip_selection_or_layer_vertical();
                        ui.close_menu();
                    }
                    if ui.button("Rotate 90° CW").clicked() {
                        let _ = app.rotate_selection_or_layer_90(true);
                        ui.close_menu();
                    }
                    if ui.button("Rotate 90° CCW").clicked() {
                        let _ = app.rotate_selection_or_layer_90(false);
                        ui.close_menu();
                    }
                });

                if app.selection_2d.is_some()
                    && vgui_button(ui, "Clear Sel", false, pal)
                        .on_hover_text("Clear 2D marquee selection (Ctrl+D / Esc)")
                        .clicked()
                {
                    app.clear_selection_2d();
                }
                if app.active_tool == BrushTool::CloneStamp {
                    if vgui_button(ui, "Pick Source", app.clone_picking, pal)
                        .on_hover_text("Click 2D canvas to set Clone Stamp source (or Alt+Click)")
                        .clicked()
                    {
                        app.clone_picking = !app.clone_picking;
                    }
                    let src_lbl = match app.clone_source {
                        Some([sx, sy]) => format!("Src:({},{})", sx as i32, sy as i32),
                        None => "Src:None".to_string(),
                    };
                    ui.label(
                        egui::RichText::new(src_lbl)
                            .monospace()
                            .small()
                            .color(pal.text_muted),
                    );
                }
                let cmp_lbl = app
                    .viewport_options
                    .compare_channel
                    .map(solo_label)
                    .unwrap_or("Off");
                egui::ComboBox::from_id_salt("compare_2d_combo")
                    .selected_text(format!("Cmp:{cmp_lbl}"))
                    .width(86.0)
                    .show_ui(ui, |ui| {
                        if ui
                            .selectable_label(app.viewport_options.compare_channel.is_none(), "Off")
                            .clicked()
                        {
                            app.viewport_options.compare_channel = None;
                        }
                        for ch in [
                            ChannelId::Diffuse,
                            ChannelId::Height,
                            ChannelId::Normal,
                            ChannelId::Roughness,
                            ChannelId::Metallic,
                            ChannelId::Ao,
                            ChannelId::Emission,
                        ] {
                            if ui
                                .selectable_label(
                                    app.viewport_options.compare_channel == Some(ch),
                                    solo_label(ch),
                                )
                                .clicked()
                            {
                                app.viewport_options.compare_channel = Some(ch);
                            }
                        }
                    });
                if app.viewport_options.compare_channel.is_some() {
                    ui.add(
                        egui::Slider::new(&mut app.viewport_options.compare_split, 0.0..=1.0)
                            .show_value(false),
                    );
                }
                if vgui_button(ui, "Fit", false, pal)
                    .on_hover_text("Fit canvas to 2D pane (F)")
                    .clicked()
                {
                    app.zoom_2d = 1.0;
                    app.pan_2d = [0.0, 0.0];
                }
                ui.label(
                    egui::RichText::new(format!("{:.0}%", app.zoom_2d * 100.0))
                        .monospace()
                        .small()
                        .color(pal.text_muted),
                );
            };
            if narrow_2d {
                egui::ScrollArea::horizontal()
                    .id_salt("pane_2d_header_scroll")
                    .min_scrolled_width(0.0)
                    .scroll_bar_visibility(egui::scroll_area::ScrollBarVisibility::AlwaysHidden)
                    .show(ui, |ui| {
                        ui.horizontal(|ui| render_2d_header(ui, self));
                    });
            } else {
                ui.horizontal_wrapped(|ui| render_2d_header(ui, self));
            }

            // 2D Canvas Well (strictly bounded to pane_rect)
            let cursor_min = ui.cursor().min;
            let origin = Pos2::new(
                cursor_min.x.clamp(pane_rect.min.x, pane_rect.max.x),
                cursor_min.y.clamp(pane_rect.min.y, pane_rect.max.y),
            );
            let bounded_avail = Vec2::new(
                (pane_rect.max.x - origin.x).max(0.0),
                (pane_rect.max.y - origin.y).max(0.0),
            );
            let planned_well = well_rect_for_avail(bounded_avail, origin);
            let (allocated_well, resp) =
                ui.allocate_exact_size(planned_well.size(), Sense::click_and_drag());
            let well_rect = if allocated_well.intersects(pane_rect) {
                allocated_well.intersect(pane_rect)
            } else {
                Rect::from_min_size(origin, Vec2::ZERO)
            };
            self.last_layout_report.well_2d_rect = well_rect;

            let surround = viewport_surround_color(self.theme, self.neutral_surround);
            ui.painter().rect_filled(well_rect, Rounding::ZERO, surround);

            if let Some(cmp_ch) = self.viewport_options.compare_channel {
                self.ensure_2d_compare_texture(ctx, cmp_ch);
            }
            self.ensure_2d_texture(ctx);

            let tex_w = self.layers.width.max(1) as f32;
            let tex_h = self.layers.height.max(1) as f32;
            let fit_scale = ((well_rect.width() - 24.0) / tex_w)
                .min((well_rect.height() - 48.0) / tex_h)
                .max(0.1);

            // Cursor-anchored Zoom & Pan on 2D canvas
            let (mmb_down, scroll_y) = ctx.input(|i| {
                (
                    i.pointer.button_down(egui::PointerButton::Middle),
                    i.smooth_scroll_delta.y,
                )
            });
            if resp.hovered() && scroll_y.abs() > 0.01 {
                let factor = (1.0 + scroll_y * 0.002).clamp(0.8, 1.25);
                let old_center = Pos2::new(
                    well_rect.center().x + self.pan_2d[0],
                    well_rect.center().y + self.pan_2d[1],
                );
                let anchor = resp.hover_pos().unwrap_or(well_rect.center());
                let rel = anchor - old_center;
                let new_zoom = (self.zoom_2d * factor).clamp(0.25, 12.0);
                let ratio = new_zoom / self.zoom_2d.max(1e-4);
                let new_center = anchor - rel * ratio;
                self.pan_2d[0] = new_center.x - well_rect.center().x;
                self.pan_2d[1] = new_center.y - well_rect.center().y;
                self.zoom_2d = new_zoom;
            }
            if resp.dragged() && mmb_down {
                let d = resp.drag_delta();
                self.pan_2d[0] += d.x;
                self.pan_2d[1] += d.y;
            }

            let disp_w = (tex_w * fit_scale * self.zoom_2d).max(1.0);
            let disp_h = (tex_h * fit_scale * self.zoom_2d).max(1.0);
            let max_pan_x = (well_rect.width() * 0.5 + disp_w * 0.5 - 16.0).max(0.0);
            let max_pan_y = (well_rect.height() * 0.5 + disp_h * 0.5 - 16.0).max(0.0);
            self.pan_2d[0] = self.pan_2d[0].clamp(-max_pan_x, max_pan_x);
            self.pan_2d[1] = self.pan_2d[1].clamp(-max_pan_y, max_pan_y);

            let center = Pos2::new(
                well_rect.center().x + self.pan_2d[0],
                well_rect.center().y + self.pan_2d[1],
            );
            let canvas_rect = Rect::from_center_size(center, Vec2::new(disp_w, disp_h));

            let clip_painter = ui.painter().with_clip_rect(well_rect);

            // Alpha checkerboard backdrop behind canvas_rect
            let visible_canvas = canvas_rect.intersect(well_rect);
            if visible_canvas.width() > 0.0 && visible_canvas.height() > 0.0 {
                let cb_painter = ui.painter().with_clip_rect(visible_canvas);
                cb_painter.rect_filled(
                    visible_canvas,
                    Rounding::ZERO,
                    Color32::from_rgb(46, 48, 52),
                );
                let cell = 12.0_f32;
                let gx0 = ((visible_canvas.min.x - canvas_rect.min.x) / cell).floor() as i32;
                let gx1 = ((visible_canvas.max.x - canvas_rect.min.x) / cell).ceil() as i32;
                let gy0 = ((visible_canvas.min.y - canvas_rect.min.y) / cell).floor() as i32;
                let gy1 = ((visible_canvas.max.y - canvas_rect.min.y) / cell).ceil() as i32;
                if (gx1 - gx0) <= 256 && (gy1 - gy0) <= 256 {
                    let light_c = Color32::from_rgb(66, 68, 74);
                    for gy in gy0..gy1 {
                        for gx in gx0..gx1 {
                            if ((gx + gy) & 1) == 0 {
                                let r = Rect::from_min_size(
                                    Pos2::new(
                                        canvas_rect.min.x + gx as f32 * cell,
                                        canvas_rect.min.y + gy as f32 * cell,
                                    ),
                                    Vec2::splat(cell),
                                );
                                cb_painter.rect_filled(r, Rounding::ZERO, light_c);
                            }
                        }
                    }
                }
            }

            // Texture display + optional 2x2/3x3 tiling + split-screen channel compare
            if let Some(tex) = &self.tex_2d {
                let tiles = self.viewport_options.tiling_preview_2d.clamp(1, 3);
                let tile_range: std::ops::RangeInclusive<i32> = match tiles {
                    2 => 0..=1,
                    3 => -1..=1,
                    _ => 0..=0,
                };
                for ty in tile_range.clone() {
                    for tx in tile_range.clone() {
                        let r = canvas_rect.translate(Vec2::new(tx as f32 * disp_w, ty as f32 * disp_h));
                        if !r.intersects(well_rect) {
                            continue;
                        }
                        let tint = if tx == 0 && ty == 0 {
                            Color32::WHITE
                        } else {
                            Color32::from_rgba_unmultiplied(255, 255, 255, 195)
                        };
                        clip_painter.image(
                            tex.id(),
                            r,
                            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                            tint,
                        );
                    }
                }

                if let (Some(_cmp_ch), Some(cmp_tex)) =
                    (self.viewport_options.compare_channel, &self.tex_2d_compare)
                {
                    let split = self.viewport_options.compare_split.clamp(0.0, 1.0);
                    let split_x = canvas_rect.min.x + disp_w * split;
                    let right_clip = Rect::from_min_max(
                        Pos2::new(split_x, canvas_rect.min.y),
                        canvas_rect.max,
                    )
                    .intersect(well_rect);
                    if right_clip.width() > 0.0 && right_clip.height() > 0.0 {
                        ui.painter().with_clip_rect(right_clip).image(
                            cmp_tex.id(),
                            canvas_rect,
                            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                            Color32::WHITE,
                        );
                    }
                    clip_painter.line_segment(
                        [
                            Pos2::new(split_x, canvas_rect.min.y),
                            Pos2::new(split_x, canvas_rect.max.y),
                        ],
                        Stroke::new(2.0_f32, pal.accent_bright),
                    );
                    let handle_y = canvas_rect
                        .center()
                        .y
                        .clamp(well_rect.min.y + 18.0, well_rect.max.y - 18.0);
                    let grab_rect =
                        Rect::from_center_size(Pos2::new(split_x, handle_y), Vec2::new(10.0, 28.0));
                    clip_painter.rect_filled(grab_rect, Rounding::same(2.0), pal.accent);
                    clip_painter.rect_stroke(
                        grab_rect,
                        Rounding::same(2.0),
                        Stroke::new(1.0_f32, pal.accent_bright),
                    );
                }
            }
            clip_painter.rect_stroke(
                canvas_rect,
                Rounding::ZERO,
                Stroke::new(1.0_f32, pal.bevel_dark),
            );

            // Culled pixel grid overlay (only lines intersecting well_rect ∩ canvas_rect)
            if self.show_grid_2d && visible_canvas.width() > 0.0 && visible_canvas.height() > 0.0 {
                let step_px = if disp_w / tex_w >= 6.0 {
                    1
                } else {
                    (self.layers.width / 16).max(1)
                };
                let grid_stroke =
                    Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(255, 255, 255, 22));

                let x_min_px = (((visible_canvas.min.x - canvas_rect.min.x) / disp_w) * tex_w)
                    .floor()
                    .max(0.0) as u32;
                let x_max_px = (((visible_canvas.max.x - canvas_rect.min.x) / disp_w) * tex_w)
                    .ceil()
                    .min(tex_w) as u32;
                let first_x = ((x_min_px / step_px) + 1) * step_px;
                let mut x = first_x;
                while x < self.layers.width && x <= x_max_px {
                    let sx = canvas_rect.min.x + (x as f32 / tex_w) * disp_w;
                    clip_painter.line_segment(
                        [
                            Pos2::new(sx, visible_canvas.min.y),
                            Pos2::new(sx, visible_canvas.max.y),
                        ],
                        grid_stroke,
                    );
                    x += step_px;
                }

                let y_min_px = (((visible_canvas.min.y - canvas_rect.min.y) / disp_h) * tex_h)
                    .floor()
                    .max(0.0) as u32;
                let y_max_px = (((visible_canvas.max.y - canvas_rect.min.y) / disp_h) * tex_h)
                    .ceil()
                    .min(tex_h) as u32;
                let first_y = ((y_min_px / step_px) + 1) * step_px;
                let mut y = first_y;
                while y < self.layers.height && y <= y_max_px {
                    let sy = canvas_rect.min.y + (y as f32 / tex_h) * disp_h;
                    clip_painter.line_segment(
                        [
                            Pos2::new(visible_canvas.min.x, sy),
                            Pos2::new(visible_canvas.max.x, sy),
                        ],
                        grid_stroke,
                    );
                    y += step_px;
                }
            }

            // Symmetry axis guides
            if self.brush_options.symmetry_x {
                let cx = canvas_rect.center().x;
                clip_painter.line_segment(
                    [
                        Pos2::new(cx, canvas_rect.min.y),
                        Pos2::new(cx, canvas_rect.max.y),
                    ],
                    Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(90, 210, 255, 110)),
                );
            }
            if self.brush_options.symmetry_y {
                let cy = canvas_rect.center().y;
                clip_painter.line_segment(
                    [
                        Pos2::new(canvas_rect.min.x, cy),
                        Pos2::new(canvas_rect.max.x, cy),
                    ],
                    Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(90, 210, 255, 110)),
                );
            }

            // UV wireframe overlay from active meshes (preserving 1.0 boundary edges)
            if self.show_uv_2d {
                let uv_stroke =
                    Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(196, 181, 80, 165));
                for mesh in &self.meshes {
                    for tri in mesh.indices.chunks_exact(3).take(16_384) {
                        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                        if i0 < mesh.vertices.len()
                            && i1 < mesh.vertices.len()
                            && i2 < mesh.vertices.len()
                        {
                            let uv0 = mesh.vertices[i0].uv;
                            let uv1 = mesh.vertices[i1].uv;
                            let uv2 = mesh.vertices[i2].uv;
                            let all_in_unit = [uv0, uv1, uv2]
                                .iter()
                                .all(|uv| uv[0] >= 0.0 && uv[0] <= 1.0 && uv[1] >= 0.0 && uv[1] <= 1.0);
                            let (su, sv) = if all_in_unit {
                                (0.0, 0.0)
                            } else {
                                let cu = (uv0[0] + uv1[0] + uv2[0]) / 3.0;
                                let cv = (uv0[1] + uv1[1] + uv2[1]) / 3.0;
                                (cu.floor(), cv.floor())
                            };
                            let uv_to_screen = |uv: [f32; 2]| -> Pos2 {
                                Pos2::new(
                                    canvas_rect.min.x + (uv[0] - su) * disp_w,
                                    canvas_rect.min.y + (uv[1] - sv) * disp_h,
                                )
                            };
                            let p0 = uv_to_screen(uv0);
                            let p1 = uv_to_screen(uv1);
                            let p2 = uv_to_screen(uv2);
                            clip_painter.line_segment([p0, p1], uv_stroke);
                            clip_painter.line_segment([p1, p2], uv_stroke);
                            clip_painter.line_segment([p2, p0], uv_stroke);
                        }
                    }
                }
            }

            // 2D Selection marquee & Clone Stamp source marker
            if let Some(sel) = self.selection_2d {
                let x0 = canvas_rect.min.x + (sel.x as f32 / tex_w) * disp_w;
                let y0 = canvas_rect.min.y + (sel.y as f32 / tex_h) * disp_h;
                let x1 = canvas_rect.min.x + ((sel.x + sel.w) as f32 / tex_w) * disp_w;
                let y1 = canvas_rect.min.y + ((sel.y + sel.h) as f32 / tex_h) * disp_h;
                let corners = [
                    Pos2::new(x0, y0),
                    Pos2::new(x1, y0),
                    Pos2::new(x1, y1),
                    Pos2::new(x0, y1),
                    Pos2::new(x0, y0),
                ];
                clip_painter.add(egui::Shape::line(
                    corners.to_vec(),
                    Stroke::new(2.0_f32, Color32::from_rgba_unmultiplied(15, 15, 18, 200)),
                ));
                clip_painter.add(egui::Shape::dashed_line(
                    &corners,
                    Stroke::new(1.5_f32, pal.accent_bright),
                    5.0,
                    4.0,
                ));
            }
            if self.active_tool == BrushTool::CloneStamp {
                if let Some([sx, sy]) = self.clone_source {
                    let sp = Pos2::new(
                        canvas_rect.min.x + ((sx + 0.5) / tex_w) * disp_w,
                        canvas_rect.min.y + ((sy + 0.5) / tex_h) * disp_h,
                    );
                    let sc = Color32::from_rgb(90, 235, 255);
                    clip_painter.circle_stroke(sp, 6.0, Stroke::new(1.5_f32, sc));
                    clip_painter.line_segment(
                        [Pos2::new(sp.x - 9.0, sp.y), Pos2::new(sp.x + 9.0, sp.y)],
                        Stroke::new(1.2_f32, sc),
                    );
                    clip_painter.line_segment(
                        [Pos2::new(sp.x, sp.y - 9.0), Pos2::new(sp.x, sp.y + 9.0)],
                        Stroke::new(1.2_f32, sc),
                    );
                }
            }

            // Live 2D Brush Preview & Hover Cursor Tracking
            let tiles_2d = self.viewport_options.tiling_preview_2d.clamp(1, 3);
            let (tile_min, tile_max) = match tiles_2d {
                2 => (0.0f32, 2.0f32),
                3 => (-1.0f32, 2.0f32),
                _ => (0.0f32, 1.0f32),
            };
            let in_tile_grid = |tx_f: f32, ty_f: f32| -> bool {
                tx_f >= tile_min * tex_w
                    && tx_f < tile_max * tex_w
                    && ty_f >= tile_min * tex_h
                    && ty_f < tile_max * tex_h
            };

            let raw_pressure = self.current_raw_pressure(ctx);
            let hover_pos = resp.hover_pos();
            if let Some(pos) = hover_pos {
                let tx_f = ((pos.x - canvas_rect.min.x) / disp_w) * tex_w;
                let ty_f = ((pos.y - canvas_rect.min.y) / disp_h) * tex_h;
                let ix = (tx_f.floor() as i32).rem_euclid(self.layers.width as i32);
                let iy = (ty_f.floor() as i32).rem_euclid(self.layers.height as i32);
                self.cursor_2d = [ix, iy];

                if in_tile_grid(tx_f, ty_f) {
                    let eff_sz = self.tablet.effective_size(self.brush_size, raw_pressure);
                    let px_scale = disp_w / tex_w;
                    let sampled = if self.active_tool == BrushTool::Eyedropper {
                        Some(self.pick_visible_color(ix, iy))
                    } else {
                        None
                    };
                    let geom = build_brush_preview_geometry(
                        [tx_f, ty_f],
                        self.active_tool,
                        eff_sz,
                        self.brush_options.hardness,
                        px_scale,
                        self.layers.width,
                        self.layers.height,
                        self.seamless_paint,
                        &self.brush_options,
                        self.line_rect_start,
                        self.line_rect_cur,
                        self.last_paint_pt,
                        self.fg_color,
                        sampled,
                        self.flood_tolerance,
                        self.last_stroke_angle_rad,
                    );

                    let to_screen = |c: [f32; 2]| -> Pos2 {
                        Pos2::new(
                            canvas_rect.min.x + c[0] * px_scale,
                            canvas_rect.min.y + c[1] * px_scale,
                        )
                    };

                    // Pixel footprint cells when zoomed in
                    if !geom.footprint_cells.is_empty() {
                        let tint = if geom.is_eraser {
                            Color32::from_rgba_unmultiplied(230, 90, 90, 48)
                        } else {
                            Color32::from_rgba_unmultiplied(
                                geom.primary_color[0],
                                geom.primary_color[1],
                                geom.primary_color[2],
                                52,
                            )
                        };
                        let cell_stroke = Stroke::new(
                            1.0_f32,
                            Color32::from_rgba_unmultiplied(255, 255, 255, 110),
                        );
                        for cell in &geom.footprint_cells {
                            let r = Rect::from_min_size(
                                Pos2::new(
                                    canvas_rect.min.x + cell[0] as f32 * px_scale,
                                    canvas_rect.min.y + cell[1] as f32 * px_scale,
                                ),
                                Vec2::splat(px_scale.max(2.0)),
                            );
                            clip_painter.rect_filled(r, Rounding::ZERO, tint);
                            clip_painter.rect_stroke(r, Rounding::ZERO, cell_stroke);
                        }
                    }

                    // AlphaStamp tinted cursor preview (rotated quad matching alpha_rotation_rad)
                    if self.active_tool == BrushTool::AlphaStamp {
                        if let Some(aq) = geom.alpha_quad {
                            if let Some(mask_tex) =
                                self.ensure_alpha_mask_thumb(ctx, self.selected_alpha)
                            {
                                let r = Rect::from_min_max(
                                    to_screen([aq[0], aq[1]]),
                                    to_screen([aq[2], aq[3]]),
                                );
                                let tint = Color32::from_rgba_unmultiplied(
                                    geom.primary_color[0],
                                    geom.primary_color[1],
                                    geom.primary_color[2],
                                    140,
                                );
                                let c = r.center();
                                let hw = r.width() * 0.5;
                                let hh = r.height() * 0.5;
                                let (sin_a, cos_a) = geom.alpha_rotation_rad.sin_cos();
                                let rot = |dx: f32, dy: f32| -> Pos2 {
                                    Pos2::new(
                                        c.x + dx * cos_a - dy * sin_a,
                                        c.y + dx * sin_a + dy * cos_a,
                                    )
                                };
                                let corners = [
                                    rot(-hw, -hh),
                                    rot(hw, -hh),
                                    rot(hw, hh),
                                    rot(-hw, hh),
                                ];
                                let uvs = [
                                    Pos2::new(0.0, 0.0),
                                    Pos2::new(1.0, 0.0),
                                    Pos2::new(1.0, 1.0),
                                    Pos2::new(0.0, 1.0),
                                ];
                                let mut mesh = egui::Mesh::with_texture(mask_tex.id());
                                for (pos_v, uv) in corners.iter().zip(uvs.iter()) {
                                    mesh.vertices.push(egui::epaint::Vertex {
                                        pos: *pos_v,
                                        uv: *uv,
                                        color: tint,
                                    });
                                }
                                mesh.add_triangle(0, 1, 2);
                                mesh.add_triangle(0, 2, 3);
                                clip_painter.add(egui::Shape::mesh(mesh));
                                clip_painter.add(egui::Shape::closed_line(
                                    corners.to_vec(),
                                    Stroke::new(1.0_f32, pal.accent_bright),
                                ));
                            }
                        }
                    }

                    // Primary + Symmetry outlines
                    for pt in &geom.points {
                        let sc = to_screen(pt.canvas_pos);
                        let stroke_c = if pt.is_mirror {
                            Color32::from_rgba_unmultiplied(90, 210, 255, 190)
                        } else if geom.is_eraser {
                            Color32::from_rgb(240, 100, 100)
                        } else if geom.is_mask {
                            Color32::from_rgb(220, 220, 255)
                        } else {
                            pal.accent_bright
                        };
                        if geom.tool == BrushTool::PixelHard && geom.eff_size <= 1.25 {
                            let r = Rect::from_center_size(sc, Vec2::splat(px_scale.max(3.0)));
                            clip_painter.rect_stroke(
                                r,
                                Rounding::ZERO,
                                Stroke::new(1.2_f32, stroke_c),
                            );
                        } else {
                            let sr = ((geom.radius_px + 0.5) * px_scale).max(2.5);
                            clip_painter.circle_stroke(sc, sr, Stroke::new(1.2_f32, stroke_c));
                            if !pt.is_mirror {
                                if let Some(inner_r) = geom.soft_inner_radius {
                                    let isr = (inner_r * px_scale).max(1.5);
                                    clip_painter.circle_stroke(
                                        sc,
                                        isr,
                                        Stroke::new(
                                            1.0_f32,
                                            Color32::from_rgba_unmultiplied(255, 255, 255, 120),
                                        ),
                                    );
                                }
                            }
                        }
                    }

                    // Seamless wrap-around ghost outlines
                    for gc in &geom.wrap_ghost_centers {
                        let sc = to_screen(*gc);
                        let sr = ((geom.radius_px + 0.5) * px_scale).max(2.5);
                        clip_painter.circle_stroke(
                            sc,
                            sr,
                            Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(255, 200, 90, 150)),
                        );
                    }

                    // Smudge vector indicator
                    if let Some(sv) = geom.smudge_vector {
                        let p0 = to_screen([sv[0], sv[1]]);
                        let p1 = to_screen([sv[2], sv[3]]);
                        clip_painter.line_segment(
                            [p0, p1],
                            Stroke::new(1.5_f32, Color32::from_rgb(130, 230, 255)),
                        );
                        clip_painter.circle_filled(p1, 2.5, Color32::from_rgb(130, 230, 255));
                    }

                    // Eyedropper swatch / FloodFill tolerance badge
                    if let Some(scol) = geom.sampled_color {
                        let c = Color32::from_rgb(scol[0], scol[1], scol[2]);
                        let sw = Rect::from_min_size(pos + Vec2::new(12.0, -24.0), Vec2::splat(16.0));
                        clip_painter.rect_filled(sw, Rounding::ZERO, c);
                        clip_painter.rect_stroke(sw, Rounding::ZERO, Stroke::new(1.0_f32, Color32::WHITE));
                    }
                    if let Some(tol) = geom.fill_tolerance_badge {
                        clip_painter.text(
                            pos + Vec2::new(10.0, 10.0),
                            egui::Align2::LEFT_TOP,
                            format!("Fill ±{tol}"),
                            egui::FontId::monospace(10.0),
                            pal.accent_bright,
                        );
                    }
                }
            }

            let space_pan = !ctx.wants_keyboard_input() && ctx.input(|i| i.key_down(Key::Space));
            let (
                ctrl_down,
                shift_down,
                alt_down,
                lmb_pressed,
                lmb_down,
                lmb_released,
                rmb_pressed,
                rmb_down,
                rmb_released,
                ptr_delta,
            ) = ctx.input(|i| {
                (
                    i.modifiers.ctrl || i.modifiers.command,
                    i.modifiers.shift,
                    i.modifiers.alt,
                    i.pointer.button_pressed(egui::PointerButton::Primary),
                    i.pointer.button_down(egui::PointerButton::Primary),
                    i.pointer.button_released(egui::PointerButton::Primary),
                    i.pointer.button_pressed(egui::PointerButton::Secondary),
                    i.pointer.button_down(egui::PointerButton::Secondary),
                    i.pointer.button_released(egui::PointerButton::Secondary),
                    i.pointer.delta(),
                )
            });

            // Interactive 2D Compare-Split drag handle
            if !lmb_down || self.viewport_options.compare_channel.is_none() || disp_w <= 1.0 {
                self.dragging_compare_split = false;
            } else if self.dragging_compare_split {
                if let Some(pos) = ctx.input(|i| i.pointer.interact_pos()) {
                    self.viewport_options.compare_split =
                        ((pos.x - canvas_rect.min.x) / disp_w).clamp(0.0, 1.0);
                }
                ctx.set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
            } else if self.viewport_options.compare_channel.is_some()
                && resp.hovered()
                && !ctrl_down
                && !alt_down
                && !space_pan
                && !mmb_down
            {
                if let Some(pos) = hover_pos {
                    let split_x =
                        canvas_rect.min.x + disp_w * self.viewport_options.compare_split.clamp(0.0, 1.0);
                    if (pos.x - split_x).abs() <= 8.0 && canvas_rect.contains(pos) {
                        ctx.set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
                        if lmb_pressed {
                            self.finish_active_stroke();
                            self.dragging_compare_split = true;
                        }
                    }
                }
            }

            // Space + LMB drag 2D pan (standard 2D editor navigation without accidental brush dabs)
            if !self.dragging_compare_split && self.brush_adjust_drag.is_none() && space_pan {
                if lmb_down && (resp.dragged() || resp.hovered()) {
                    self.pan_2d[0] += ptr_delta.x;
                    self.pan_2d[1] += ptr_delta.y;
                    ctx.set_cursor_icon(egui::CursorIcon::Grabbing);
                } else if resp.hovered() {
                    ctx.set_cursor_icon(egui::CursorIcon::Grab);
                }
            }

            let block_paint = self.dragging_compare_split || space_pan || mmb_down;

            // Substance Painter on-canvas brush adjust drags:
            // - Ctrl + RMB drag: Horizontal = Size, Vertical = Hardness
            // - Ctrl + LMB drag: Horizontal = Flow/Opacity, Vertical = Alpha Angle
            if !block_paint && self.brush_adjust_drag.is_none() && resp.hovered() && ctrl_down {
                if let Some(pos) = hover_pos {
                    if rmb_pressed {
                        self.finish_active_stroke();
                        self.brush_adjust_drag = Some(BrushAdjustDrag {
                            mode: BrushDragMode::SizeAndHardness,
                            anchor_screen: pos,
                        });
                    } else if lmb_pressed {
                        self.finish_active_stroke();
                        self.brush_adjust_drag = Some(BrushAdjustDrag {
                            mode: BrushDragMode::OpacityAndAngle,
                            anchor_screen: pos,
                        });
                    }
                }
            }

            if let Some(drag) = self.brush_adjust_drag {
                let keep = match drag.mode {
                    BrushDragMode::SizeAndHardness => rmb_down && !rmb_released,
                    BrushDragMode::OpacityAndAngle => lmb_down && !lmb_released,
                };
                if keep {
                    match drag.mode {
                        BrushDragMode::SizeAndHardness => {
                            apply_substance_size_hardness_drag(
                                &mut self.brush_size,
                                &mut self.brush_options.hardness,
                                ptr_delta.x,
                                ptr_delta.y,
                            );
                            let px_scale = disp_w / tex_w;
                            let r_vis = (self.brush_size * 0.5 * px_scale).clamp(3.0, 220.0);
                            let inner_r =
                                (r_vis * self.brush_options.hardness.clamp(0.05, 1.0)).max(1.5);
                            clip_painter.circle_stroke(
                                drag.anchor_screen,
                                r_vis,
                                Stroke::new(1.5_f32, pal.accent_bright),
                            );
                            clip_painter.circle_stroke(
                                drag.anchor_screen,
                                inner_r,
                                Stroke::new(
                                    1.0_f32,
                                    Color32::from_rgba_unmultiplied(255, 255, 255, 160),
                                ),
                            );
                            let label = format!(
                                "Size: {:.0}px | Hardness: {:.0}%",
                                self.brush_size,
                                self.brush_options.hardness * 100.0
                            );
                            self.status_hint = label.clone();
                            paint_hud_badge_clipped(
                                &clip_painter,
                                well_rect,
                                Rect::from_min_size(
                                    drag.anchor_screen + Vec2::new(14.0, -24.0),
                                    Vec2::new(210.0, 18.0),
                                ),
                                &label,
                                pal.accent_bright,
                                pal,
                            );
                        }
                        BrushDragMode::OpacityAndAngle => {
                            apply_substance_opacity_angle_drag(
                                &mut self.brush_opacity,
                                &mut self.brush_options.alpha_rotation_deg,
                                ptr_delta.x,
                                ptr_delta.y,
                            );
                            let px_scale = disp_w / tex_w;
                            let r_vis = (self.brush_size * 0.5 * px_scale).clamp(12.0, 140.0);
                            let ang = self.brush_options.alpha_rotation_deg.to_radians();
                            let spoke = Pos2::new(
                                drag.anchor_screen.x + r_vis * ang.cos(),
                                drag.anchor_screen.y + r_vis * ang.sin(),
                            );
                            clip_painter.circle_stroke(
                                drag.anchor_screen,
                                r_vis,
                                Stroke::new(1.5_f32, pal.accent_bright),
                            );
                            clip_painter.line_segment(
                                [drag.anchor_screen, spoke],
                                Stroke::new(1.5_f32, Color32::WHITE),
                            );
                            let label = format!(
                                "Flow: {:.0}% | Angle: {:.0}°",
                                self.brush_opacity * 100.0,
                                self.brush_options.alpha_rotation_deg
                            );
                            self.status_hint = label.clone();
                            paint_hud_badge_clipped(
                                &clip_painter,
                                well_rect,
                                Rect::from_min_size(
                                    drag.anchor_screen + Vec2::new(14.0, -24.0),
                                    Vec2::new(210.0, 18.0),
                                ),
                                &label,
                                pal.accent_bright,
                                pal,
                            );
                        }
                    }
                } else {
                    self.brush_adjust_drag = None;
                }
            }

            // Shift + Hover straight-line preview from last brush endpoint
            if self.brush_adjust_drag.is_none()
                && !ctrl_down
                && !alt_down
                && shift_down
                && !self.stroke_snapshot_pushed
                && self.line_rect_start.is_none()
                && matches!(
                    self.active_tool,
                    BrushTool::PixelHard
                        | BrushTool::Soft
                        | BrushTool::AlphaStamp
                        | BrushTool::Eraser
                        | BrushTool::Mask
                        | BrushTool::Smudge
                )
            {
                if let (Some(prev), Some(pos)) = (self.last_stroke_end_pt, hover_pos) {
                    if canvas_rect.contains(pos) {
                        let p0 = Pos2::new(
                            canvas_rect.min.x + ((prev[0] + 0.5) / tex_w) * disp_w,
                            canvas_rect.min.y + ((prev[1] + 0.5) / tex_h) * disp_h,
                        );
                        clip_painter.line_segment(
                            [p0, pos],
                            Stroke::new(1.25_f32, Color32::from_rgba_unmultiplied(196, 181, 80, 190)),
                        );
                    }
                }
            }

            if !block_paint && self.brush_adjust_drag.is_none() && lmb_pressed && resp.hovered() {
                if let Some(pos) = hover_pos {
                    let tx_f = ((pos.x - canvas_rect.min.x) / disp_w) * tex_w;
                    let ty_f = ((pos.y - canvas_rect.min.y) / disp_h) * tex_h;
                    if in_tile_grid(tx_f, ty_f) {
                        let fx = tx_f.floor().rem_euclid(tex_w);
                        let fy = ty_f.floor().rem_euclid(tex_h);
                        let tile_ox = (tx_f / tex_w).floor() * tex_w;
                        let tile_oy = (ty_f / tex_h).floor() * tex_h;
                        if let Some(rule_idx) = self.picking_rule_color_idx.take() {
                            let c = self.pick_visible_color(fx as i32, fy as i32);
                            if let Some(rule) = self.color_mask_rules.get_mut(rule_idx) {
                                rule.target_rgb = [c[0], c[1], c[2]];
                                self.mark_project_dirty();
                                self.mark_maps_dirty();
                                self.status_hint = format!(
                                    "Picked Rule {} color #{:02X}{:02X}{:02X}.",
                                    rule_idx + 1,
                                    c[0],
                                    c[1],
                                    c[2]
                                );
                            }
                        } else if self.active_tool == BrushTool::CloneStamp
                            && (alt_down || self.clone_picking)
                        {
                            self.clone_source = Some([fx, fy]);
                            self.clone_picking = false;
                            self.status_hint = format!(
                                "Clone source set to ({}, {}).",
                                fx as i32, fy as i32
                            );
                        } else if alt_down {
                            let c = self.pick_visible_color(fx as i32, fy as i32);
                            self.set_fg_color(c);
                            self.status_hint = format!(
                                "Picked color #{:02X}{:02X}{:02X} (Alt+Click).",
                                c[0], c[1], c[2]
                            );
                        } else if !ctrl_down && self.active_tool == BrushTool::SelectRect {
                            self.drag_tile_offset_2d = [tile_ox, tile_oy];
                            let p = [fx as i32, fy as i32];
                            self.selection_drag_start = Some(p);
                            self.selection_2d = SelectionRect::from_points_clamped(
                                p,
                                p,
                                self.layers.width,
                                self.layers.height,
                            );
                        } else if !ctrl_down
                            && shift_down
                            && self.last_stroke_end_pt.is_some()
                            && matches!(
                                self.active_tool,
                                BrushTool::PixelHard
                                    | BrushTool::Soft
                                    | BrushTool::AlphaStamp
                                    | BrushTool::Eraser
                                    | BrushTool::Mask
                                    | BrushTool::Smudge
                            )
                        {
                            self.paint_straight_line_from_last(fx, fy, raw_pressure);
                        } else if !ctrl_down {
                            self.drag_tile_offset_2d = [tile_ox, tile_oy];
                            self.handle_2d_press(fx, fy, raw_pressure);
                        }
                    }
                }
            } else if !block_paint
                && self.brush_adjust_drag.is_none()
                && !ctrl_down
                && lmb_down
                && (self.selection_drag_start.is_some()
                    || self.stroke_snapshot_pushed
                    || self.line_rect_start.is_some())
            {
                if let Some(pos) = ctx.input(|i| i.pointer.interact_pos()) {
                    let tx_f = ((pos.x - canvas_rect.min.x) / disp_w) * tex_w
                        - self.drag_tile_offset_2d[0];
                    let ty_f = ((pos.y - canvas_rect.min.y) / disp_h) * tex_h
                        - self.drag_tile_offset_2d[1];
                    if let Some(start) = self.selection_drag_start {
                        let cx = (tx_f.floor() as i32).clamp(0, self.layers.width as i32 - 1);
                        let cy = (ty_f.floor() as i32).clamp(0, self.layers.height as i32 - 1);
                        self.selection_2d = SelectionRect::from_points_clamped(
                            start,
                            [cx, cy],
                            self.layers.width,
                            self.layers.height,
                        );
                    } else {
                        self.handle_2d_drag(tx_f.floor(), ty_f.floor(), raw_pressure);
                    }
                }
            }

            // Live shape / gradient preview during drag
            if let (Some(start), Some(cur)) = (self.line_rect_start, self.line_rect_cur) {
                let p0 = Pos2::new(
                    canvas_rect.min.x + ((start[0] + 0.5) / tex_w) * disp_w,
                    canvas_rect.min.y + ((start[1] + 0.5) / tex_h) * disp_h,
                );
                let p1 = Pos2::new(
                    canvas_rect.min.x + ((cur[0] + 0.5) / tex_w) * disp_w,
                    canvas_rect.min.y + ((cur[1] + 0.5) / tex_h) * disp_h,
                );
                let shape_stroke = Stroke::new(1.5_f32, pal.accent_bright);
                match self.active_tool {
                    BrushTool::Line | BrushTool::Gradient => {
                        clip_painter.line_segment([p0, p1], shape_stroke);
                        if self.active_tool == BrushTool::Gradient {
                            clip_painter.circle_filled(
                                p0,
                                4.0,
                                Color32::from_rgb(self.fg_color[0], self.fg_color[1], self.fg_color[2]),
                            );
                            clip_painter.circle_filled(
                                p1,
                                4.0,
                                Color32::from_rgb(self.bg_color[0], self.bg_color[1], self.bg_color[2]),
                            );
                        }
                    }
                    BrushTool::Rect => {
                        let r = Rect::from_two_pos(p0, p1);
                        if self.brush_options.shape_filled {
                            clip_painter.rect_filled(
                                r,
                                Rounding::ZERO,
                                Color32::from_rgba_unmultiplied(
                                    self.fg_color[0],
                                    self.fg_color[1],
                                    self.fg_color[2],
                                    64,
                                ),
                            );
                        }
                        clip_painter.rect_stroke(r, Rounding::ZERO, shape_stroke);
                    }
                    BrushTool::Ellipse => {
                        let r = Rect::from_two_pos(p0, p1);
                        let c = r.center();
                        let rx = (r.width() * 0.5).max(1.0);
                        let ry = (r.height() * 0.5).max(1.0);
                        let mut pts = Vec::with_capacity(49);
                        for i in 0..=48 {
                            let ang = std::f32::consts::TAU * (i as f32 / 48.0);
                            pts.push(Pos2::new(c.x + rx * ang.cos(), c.y + ry * ang.sin()));
                        }
                        clip_painter.add(egui::Shape::line(pts, shape_stroke));
                    }
                    _ => {}
                }
            }

            if lmb_released {
                self.selection_drag_start = None;
                self.handle_2d_release(raw_pressure);
            } else if !lmb_down {
                self.selection_drag_start = None;
                if self.stroke_snapshot_pushed || self.line_rect_start.is_some() {
                    self.finish_active_stroke();
                }
            }

            paint_sunken_bevel(ui.painter(), well_rect, pal);

            if self.preferences.ui.show_viewport_hud {
                let disabled_badge = if self.viewport.solo != ChannelId::Final
                    && !self.material_channels.is_enabled(self.viewport.solo)
                {
                    " [DISABLED]"
                } else {
                    ""
                };
                let top_hud = format!(
                    "Viewing: {}{} | Layer: {} {}",
                    solo_label(self.viewport.solo),
                    disabled_badge,
                    self.layers
                        .selected_layer()
                        .map(|l| l.name.as_str())
                        .unwrap_or("-"),
                    if self.edit_mask { "[MASK]" } else { "" }
                );
                let bot_hud = format!(
                    "XY: ({}, {}) | {}x{} | Seamless: {}",
                    self.cursor_2d[0],
                    self.cursor_2d[1],
                    self.layers.width,
                    self.layers.height,
                    if self.seamless_paint { "ON" } else { "OFF" }
                );
                let top_needed_w = (top_hud.len() as f32 * 6.2 + 12.0).max(40.0);
                let bot_needed_w = (bot_hud.len() as f32 * 6.2 + 12.0).max(40.0);
                let hud = solve_hud_badges(well_rect, top_needed_w, bot_needed_w, 18.0);
                if let Some(r) = hud.top_rect {
                    paint_hud_badge_clipped(
                        ui.painter(),
                        well_rect,
                        r,
                        &top_hud,
                        pal.text_main,
                        pal,
                    );
                }
                if let Some(r) = hud.bot_rect {
                    paint_hud_badge_clipped(
                        ui.painter(),
                        well_rect,
                        r,
                        &bot_hud,
                        pal.accent,
                        pal,
                    );
                }
                self.last_layout_report.hud_2d_top_rect = hud.top_rect;
                self.last_layout_report.hud_2d_bot_rect = hud.bot_rect;
            } else {
                self.last_layout_report.hud_2d_top_rect = None;
                self.last_layout_report.hud_2d_bot_rect = None;
            }
        });
    }

    fn capture_wrapped_tile_box(&mut self, min_x: i64, min_y: i64, max_x: i64, max_y: i64) {
        let w = self.layers.width as i64;
        let h = self.layers.height as i64;
        if w <= 0 || h <= 0 {
            return;
        }
        let Some(layer) = self.layers.layers.get(self.layers.selected_index) else {
            return;
        };

        if !self.seamless_paint {
            if max_x < 0 || min_x >= w || max_y < 0 || min_y >= h {
                return;
            }
            let x0 = min_x.clamp(0, w - 1) as u32;
            let y0 = min_y.clamp(0, h - 1) as u32;
            let x1 = max_x.clamp(0, w - 1) as u32;
            let y1 = max_y.clamp(0, h - 1) as u32;
            self.history.capture_tile_region(layer, x0, y0, x1, y1);
            return;
        }

        let x_segs: Vec<(u32, u32)> = if max_x - min_x + 1 >= w {
            vec![(0, (w - 1) as u32)]
        } else {
            let a = min_x.rem_euclid(w) as u32;
            let b = max_x.rem_euclid(w) as u32;
            if a <= b {
                vec![(a, b)]
            } else {
                vec![(0, b), (a, (w - 1) as u32)]
            }
        };
        let y_segs: Vec<(u32, u32)> = if max_y - min_y + 1 >= h {
            vec![(0, (h - 1) as u32)]
        } else {
            let a = min_y.rem_euclid(h) as u32;
            let b = max_y.rem_euclid(h) as u32;
            if a <= b {
                vec![(a, b)]
            } else {
                vec![(0, b), (a, (h - 1) as u32)]
            }
        };

        for &(x0, x1) in &x_segs {
            for &(y0, y1) in &y_segs {
                self.history.capture_tile_region(layer, x0, y0, x1, y1);
            }
        }
    }

    fn capture_brush_footprint_with_symmetry(&mut self, x: f32, y: f32, radius_px: f32) {
        let pad = radius_px.ceil() as i64 + 1;
        let pts = symmetry_points(
            x,
            y,
            self.layers.width,
            self.layers.height,
            self.brush_options.symmetry_x,
            self.brush_options.symmetry_y,
            self.brush_options.symmetry_radial,
        );
        for p in pts {
            let cx = p[0].round() as i64;
            let cy = p[1].round() as i64;
            self.capture_wrapped_tile_box(cx - pad, cy - pad, cx + pad, cy + pad);
        }
    }

    fn next_stroke_jitter(&mut self, x: f32, y: f32, brush_size: f32) -> (f32, f32, f32) {
        if self.brush_options.jitter_pos <= 1e-4 && self.brush_options.jitter_size <= 1e-4 {
            return (x, y, brush_size);
        }
        self.stroke_step_seq = self.stroke_step_seq.wrapping_add(1);
        let mut s = (self.stroke_step_seq as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15_u64);
        s ^= s >> 30;
        s = s.wrapping_mul(0xBF58_476D_1CE4_E5B9_u64);
        s ^= s >> 27;
        s = s.wrapping_mul(0x94D0_49BB_1331_11EB_u64);
        s ^= s >> 31;
        let u0 = ((s & 0xFFFF) as f32 / 65535.0) * 2.0 - 1.0;
        let u1 = (((s >> 16) & 0xFFFF) as f32 / 65535.0) * 2.0 - 1.0;
        let u2 = (((s >> 32) & 0xFFFF) as f32 / 65535.0) * 2.0 - 1.0;
        let jpos = self.brush_options.jitter_pos.clamp(0.0, 2.0) * brush_size * 0.5;
        let jsz = self.brush_options.jitter_size.clamp(0.0, 1.0);
        let new_sz = (brush_size * (1.0 + u2 * jsz * 0.5)).clamp(1.0, 512.0);
        (x + u0 * jpos, y + u1 * jpos, new_sz)
    }

    #[inline]
    fn union_opt_dirty(a: Option<[u32; 4]>, b: Option<[u32; 4]>) -> Option<[u32; 4]> {
        match (a, b) {
            (None, r) | (r, None) => r,
            (Some(ra), Some(rb)) => Self::union_opt_rect(Some(ra), rb),
        }
    }

    pub fn finish_active_stroke(&mut self) {
        if self.line_rect_start.is_some() || self.stroke_snapshot_pushed {
            if let Some(pt) = self.last_paint_pt {
                self.last_stroke_end_pt = Some(pt);
            }
            self.line_rect_start = None;
            self.line_rect_cur = None;
            self.stroke_snapshot_pushed = false;
            self.last_paint_pt = None;
            self.last_smoothed_pt = None;
            self.line_rect_pressure = 1.0;
            self.clone_stroke_offset = None;
            self.clone_source_snapshot = None;
            let _ = self.history.commit_tile_patch();
        }
    }

    /// Substance/Photoshop-style `Shift + Click` straight brush line connecting `last_stroke_end_pt` to `(to_x, to_y)`.
    pub fn paint_straight_line_from_last(
        &mut self,
        to_x: f32,
        to_y: f32,
        raw_pressure: f32,
    ) -> bool {
        let Some(start) = self.last_stroke_end_pt else {
            return false;
        };
        if !matches!(
            self.active_tool,
            BrushTool::PixelHard
                | BrushTool::Soft
                | BrushTool::AlphaStamp
                | BrushTool::Eraser
                | BrushTool::Mask
                | BrushTool::Smudge
        ) {
            return false;
        }
        let target = if self.edit_mask || self.active_tool == BrushTool::Mask {
            PatchTarget::Mask
        } else {
            PatchTarget::Rgba
        };
        self.history
            .begin_tile_patch(&self.layers, self.layers.selected_index, target);
        let lock_alpha = self.is_selected_layer_alpha_locked();
        let pad = self
            .tablet
            .effective_size(self.brush_size, raw_pressure)
            .ceil() as i64
            + 2;
        let pts0 = symmetry_points(
            start[0],
            start[1],
            self.layers.width,
            self.layers.height,
            self.brush_options.symmetry_x,
            self.brush_options.symmetry_y,
            self.brush_options.symmetry_radial,
        );
        let pts1 = symmetry_points(
            to_x,
            to_y,
            self.layers.width,
            self.layers.height,
            self.brush_options.symmetry_x,
            self.brush_options.symmetry_y,
            self.brush_options.symmetry_radial,
        );
        let mut dirty = None;
        if self.active_tool == BrushTool::Smudge {
            for (p0, p1) in pts0.into_iter().zip(pts1.into_iter()) {
                let min_x = p0[0].min(p1[0]).floor() as i64 - pad;
                let max_x = p0[0].max(p1[0]).ceil() as i64 + pad;
                let min_y = p0[1].min(p1[1]).floor() as i64 - pad;
                let max_y = p0[1].max(p1[1]).ceil() as i64 + pad;
                self.capture_wrapped_tile_box(min_x, min_y, max_x, max_y);
                let d = self.layers.paint_smudge(
                    p0[0],
                    p0[1],
                    p1[0],
                    p1[1],
                    self.brush_size,
                    self.brush_opacity,
                    raw_pressure,
                    &self.tablet,
                    self.seamless_paint,
                    lock_alpha,
                );
                dirty = Self::union_opt_dirty(dirty, d);
            }
        } else {
            let alpha = self.active_brush_alpha(self.active_tool);
            let hardness = self.brush_options.hardness;
            let alpha_rot = self.current_alpha_rotation_rad(Some(start), [to_x, to_y]);
            for (p0, p1) in pts0.into_iter().zip(pts1.into_iter()) {
                let min_x = p0[0].min(p1[0]).floor() as i64 - pad;
                let max_x = p0[0].max(p1[0]).ceil() as i64 + pad;
                let min_y = p0[1].min(p1[1]).floor() as i64 - pad;
                let max_y = p0[1].max(p1[1]).ceil() as i64 + pad;
                self.capture_wrapped_tile_box(min_x, min_y, max_x, max_y);
                let d = self.layers.paint_line_with_dynamics(
                    p0[0],
                    p0[1],
                    p1[0],
                    p1[1],
                    self.active_tool,
                    &self.paint_material,
                    self.brush_size,
                    self.brush_opacity,
                    raw_pressure,
                    &self.tablet,
                    alpha.as_ref(),
                    self.seamless_paint,
                    self.edit_mask,
                    lock_alpha,
                    hardness,
                    alpha_rot,
                );
                dirty = Self::union_opt_dirty(dirty, d);
            }
        }

        if let Some(rect) = dirty {
            let _ = self.history.commit_tile_patch();
            self.last_stroke_end_pt = Some([to_x, to_y]);
            self.last_stroke_angle_rad = (to_y - start[1]).atan2(to_x - start[0]);
            self.mark_project_dirty();
            self.mark_maps_dirty_rect(rect);
            true
        } else {
            self.history.discard_tile_patch();
            false
        }
    }

    fn current_alpha_rotation_rad(&self, from: Option<[f32; 2]>, to: [f32; 2]) -> f32 {
        let base = self.brush_options.alpha_rotation_deg.to_radians();
        if !self.brush_options.follow_stroke {
            return base;
        }
        let tangent = if let Some(f) = from {
            let dx = to[0] - f[0];
            let dy = to[1] - f[1];
            if dx * dx + dy * dy > 1e-6 {
                dy.atan2(dx)
            } else {
                self.last_stroke_angle_rad
            }
        } else {
            self.last_stroke_angle_rad
        };
        base + tangent
    }

    fn paint_dab_with_symmetry(
        &mut self,
        x: f32,
        y: f32,
        tool: BrushTool,
        pressure: f32,
        alpha: Option<&BrushAlpha>,
    ) -> Option<[u32; 4]> {
        let (jx, jy, j_size) = self.next_stroke_jitter(x, y, self.brush_size);
        let eff_sz = self.tablet.effective_size(j_size, pressure);
        let radius_px = ((eff_sz - 1.0) * 0.5).max(0.0);
        self.capture_brush_footprint_with_symmetry(jx, jy, radius_px + 1.0);

        let lock_alpha = self.is_selected_layer_alpha_locked();
        let hardness = self.brush_options.hardness;
        let alpha_rotation_rad = self.current_alpha_rotation_rad(None, [x, y]);
        let pts = symmetry_points(
            jx,
            jy,
            self.layers.width,
            self.layers.height,
            self.brush_options.symmetry_x,
            self.brush_options.symmetry_y,
            self.brush_options.symmetry_radial,
        );
        let mut dirty = None;
        for p in pts {
            let d = self.layers.paint_dab_with_dynamics(
                p[0],
                p[1],
                tool,
                &self.paint_material,
                j_size,
                self.brush_opacity,
                pressure,
                &self.tablet,
                alpha,
                self.seamless_paint,
                self.edit_mask,
                lock_alpha,
                hardness,
                alpha_rotation_rad,
            );
            dirty = Self::union_opt_dirty(dirty, d);
        }
        dirty
    }

    pub fn handle_2d_press(&mut self, tx: f32, ty: f32, raw_pressure: f32) {
        self.finish_active_stroke();
        self.stroke_step_seq = 0;
        self.last_stroke_angle_rad = 0.0;

        match self.active_tool {
            BrushTool::Eyedropper => {
                let c = self.pick_visible_color(tx.floor() as i32, ty.floor() as i32);
                self.set_fg_color(c);
                self.status_hint = format!(
                    "Picked color #{:02X}{:02X}{:02X}.",
                    c[0], c[1], c[2]
                );
            }
            BrushTool::FloodFill => {
                let is_paint = self
                    .layers
                    .selected_layer()
                    .is_some_and(|l| l.kind == LayerKind::Paint);
                if !is_paint {
                    self.status_hint =
                        "Flood fill skipped (select a Paint layer or pick a different region)."
                            .to_string();
                    return;
                }
                self.history.begin_tile_patch(
                    &self.layers,
                    self.layers.selected_index,
                    PatchTarget::Rgba,
                );
                let fg = self.fg_color;
                let tol = self.flood_tolerance;
                let seamless = self.seamless_paint;
                let Self {
                    layers, history, ..
                } = self;
                let dirty = layers.flood_fill_with_layer_capture(
                    tx.floor() as i32,
                    ty.floor() as i32,
                    fg,
                    tol,
                    seamless,
                    |layer, x0, y0, x1, y1| {
                        history.capture_tile_region(layer, x0, y0, x1, y1);
                    },
                );
                if let Some(rect) = dirty {
                    if self.history.commit_tile_patch() {
                        self.mark_project_dirty();
                        self.mark_maps_dirty_rect(rect);
                        self.status_hint = "Flood fill applied.".to_string();
                    } else {
                        self.history.discard_tile_patch();
                    }
                } else {
                    self.history.discard_tile_patch();
                    self.status_hint =
                        "Flood fill skipped (select a Paint layer or pick a different region)."
                            .to_string();
                }
            }
            BrushTool::Line | BrushTool::Rect | BrushTool::Ellipse | BrushTool::Gradient => {
                self.line_rect_start = Some([tx, ty]);
                self.line_rect_cur = Some([tx, ty]);
                self.line_rect_pressure = raw_pressure;
            }
            BrushTool::Smudge => {
                let is_paint = self
                    .layers
                    .selected_layer()
                    .is_some_and(|l| l.kind == LayerKind::Paint);
                if !is_paint {
                    self.status_hint = "Select a Paint layer in Layers tab to smudge.".to_string();
                    return;
                }
                self.history.begin_tile_patch(
                    &self.layers,
                    self.layers.selected_index,
                    PatchTarget::Rgba,
                );
                self.stroke_snapshot_pushed = true;
                self.last_paint_pt = Some([tx, ty]);
                self.last_smoothed_pt = Some([tx, ty]);
                self.last_paint_pressure = raw_pressure;
            }
            BrushTool::SelectRect => {
                let p = [
                    (tx.floor() as i32).clamp(0, self.layers.width as i32 - 1),
                    (ty.floor() as i32).clamp(0, self.layers.height as i32 - 1),
                ];
                self.selection_drag_start = Some(p);
                self.selection_2d = SelectionRect::from_points_clamped(
                    p,
                    p,
                    self.layers.width,
                    self.layers.height,
                );
            }
            BrushTool::CloneStamp => {
                let Some(src) = self.clone_source else {
                    self.status_hint =
                        "Alt+Click (or 'Pick Source') to set Clone Stamp source first.".to_string();
                    return;
                };
                let Some((snapshot, layer_id)) = self.layers.selected_layer().and_then(|l| {
                    if self.edit_mask {
                        l.mask.clone().map(|m| (m, l.id))
                    } else if matches!(l.kind, LayerKind::Base | LayerKind::Paint) {
                        Some((l.rgba.clone(), l.id))
                    } else {
                        None
                    }
                }) else {
                    self.status_hint = if self.edit_mask {
                        "Selected layer has no mask (+Mask in Layers tab first).".to_string()
                    } else {
                        "Select a Base or Paint layer to Clone Stamp.".to_string()
                    };
                    return;
                };
                let target = if self.edit_mask {
                    PatchTarget::Mask
                } else {
                    PatchTarget::Rgba
                };
                self.history
                    .begin_tile_patch(&self.layers, self.layers.selected_index, target);
                let eff_sz = self.tablet.effective_size(self.brush_size, raw_pressure);
                let eff_op = self.tablet.effective_opacity(self.brush_opacity, raw_pressure);
                let pad = (eff_sz * 0.5).ceil() as i64 + 2;
                self.capture_wrapped_tile_box(
                    tx.floor() as i64 - pad,
                    ty.floor() as i64 - pad,
                    tx.ceil() as i64 + pad,
                    ty.ceil() as i64 + pad,
                );
                let lock_alpha = self.is_selected_layer_alpha_locked();
                let dirty = self.layers.clone_stamp_dab(
                    &snapshot,
                    tx,
                    ty,
                    src[0],
                    src[1],
                    eff_sz,
                    self.brush_options.hardness,
                    eff_op,
                    self.seamless_paint,
                    self.edit_mask,
                    lock_alpha,
                );
                self.clone_source_snapshot = Some(snapshot);
                self.clone_stroke_offset = Some([src[0] - tx, src[1] - ty]);
                self.stroke_snapshot_pushed = true;
                self.last_paint_pt = Some([tx, ty]);
                self.last_smoothed_pt = Some([tx, ty]);
                self.last_paint_pressure = raw_pressure;
                if let Some(rect) = dirty {
                    self.history.bump_layer_epoch(layer_id);
                    self.mark_project_dirty();
                    self.mark_maps_dirty_rect(rect);
                }
            }
            tool => {
                let target = if self.edit_mask || tool == BrushTool::Mask {
                    PatchTarget::Mask
                } else {
                    PatchTarget::Rgba
                };
                self.history
                    .begin_tile_patch(&self.layers, self.layers.selected_index, target);
                let alpha = self.active_brush_alpha(tool);
                let dirty = self.paint_dab_with_symmetry(tx, ty, tool, raw_pressure, alpha.as_ref());
                if let Some(rect) = dirty {
                    self.stroke_snapshot_pushed = true;
                    self.last_paint_pt = Some([tx, ty]);
                    self.last_smoothed_pt = Some([tx, ty]);
                    self.last_stroke_end_pt = Some([tx, ty]);
                    self.last_paint_pressure = raw_pressure;
                    self.mark_project_dirty();
                    self.mark_maps_dirty_rect(rect);
                } else {
                    self.history.discard_tile_patch();
                    self.status_hint = if self.edit_mask || tool == BrushTool::Mask {
                        "Selected layer has no mask (+Mask in Layers tab first).".to_string()
                    } else {
                        "Select a Paint layer in Layers tab to paint.".to_string()
                    };
                }
            }
        }
    }

    pub fn handle_2d_drag(&mut self, tx: f32, ty: f32, raw_pressure: f32) {
        if self.line_rect_start.is_some() {
            self.line_rect_cur = Some([tx, ty]);
            self.line_rect_pressure = raw_pressure;
            return;
        }
        if !self.stroke_snapshot_pushed {
            return;
        }
        let prev_stamp = self.last_paint_pt.unwrap_or([tx, ty]);
        let prev_smooth = self.last_smoothed_pt.unwrap_or(prev_stamp);
        let next_smooth = self.tablet.smooth_point(prev_smooth, [tx, ty]);
        if !next_smooth[0].is_finite() || !next_smooth[1].is_finite() {
            return;
        }
        self.last_smoothed_pt = Some(next_smooth);
        let dx = next_smooth[0] - prev_stamp[0];
        let dy = next_smooth[1] - prev_stamp[1];
        let dist = (dx * dx + dy * dy).sqrt();
        if !dist.is_finite() || dist < 0.15 {
            return;
        }
        self.last_stroke_angle_rad = dy.atan2(dx);

        if self.active_tool == BrushTool::CloneStamp {
            if let (Some(snapshot), Some(offset)) = (
                self.clone_source_snapshot.clone(),
                self.clone_stroke_offset,
            ) {
                let eff_sz = self.tablet.effective_size(self.brush_size, raw_pressure);
                let eff_op = self.tablet.effective_opacity(self.brush_opacity, raw_pressure);
                let pad = (eff_sz * 0.5).ceil() as i64 + 2;
                let min_x = prev_stamp[0].min(next_smooth[0]).floor() as i64 - pad;
                let max_x = prev_stamp[0].max(next_smooth[0]).ceil() as i64 + pad;
                let min_y = prev_stamp[1].min(next_smooth[1]).floor() as i64 - pad;
                let max_y = prev_stamp[1].max(next_smooth[1]).ceil() as i64 + pad;
                self.capture_wrapped_tile_box(min_x, min_y, max_x, max_y);
                let lock_alpha = self.is_selected_layer_alpha_locked();
                let dirty = self.layers.clone_stamp_stroke(
                    &snapshot,
                    &[prev_stamp, next_smooth],
                    prev_stamp[0] + offset[0],
                    prev_stamp[1] + offset[1],
                    eff_sz,
                    self.brush_options.hardness,
                    eff_op,
                    self.seamless_paint,
                    self.edit_mask,
                    lock_alpha,
                );
                if let Some(rect) = dirty {
                    if let Some(l) = self.layers.selected_layer() {
                        self.history.bump_layer_epoch(l.id);
                    }
                    self.last_paint_pt = Some(next_smooth);
                    self.last_paint_pressure = raw_pressure;
                    self.mark_project_dirty();
                    self.mark_maps_dirty_rect(rect);
                }
            }
            return;
        }

        if self.active_tool == BrushTool::Smudge {
            let eff_size = self.tablet.effective_size(self.brush_size, raw_pressure);
            let r_pad = ((eff_size - 1.0) * 0.5).max(0.0) + 1.0;
            let lock_alpha = self.is_selected_layer_alpha_locked();
            let pts0 = symmetry_points(
                prev_stamp[0],
                prev_stamp[1],
                self.layers.width,
                self.layers.height,
                self.brush_options.symmetry_x,
                self.brush_options.symmetry_y,
                self.brush_options.symmetry_radial,
            );
            let pts1 = symmetry_points(
                next_smooth[0],
                next_smooth[1],
                self.layers.width,
                self.layers.height,
                self.brush_options.symmetry_x,
                self.brush_options.symmetry_y,
                self.brush_options.symmetry_radial,
            );
            let mut dirty = None;
            for (p0, p1) in pts0.into_iter().zip(pts1.into_iter()) {
                let min_x = p0[0].min(p1[0]).floor() as i64 - r_pad.ceil() as i64;
                let max_x = p0[0].max(p1[0]).ceil() as i64 + r_pad.ceil() as i64;
                let min_y = p0[1].min(p1[1]).floor() as i64 - r_pad.ceil() as i64;
                let max_y = p0[1].max(p1[1]).ceil() as i64 + r_pad.ceil() as i64;
                self.capture_wrapped_tile_box(min_x, min_y, max_x, max_y);
                let d = self.layers.paint_smudge(
                    p0[0],
                    p0[1],
                    p1[0],
                    p1[1],
                    self.brush_size,
                    self.brush_opacity,
                    raw_pressure,
                    &self.tablet,
                    self.seamless_paint,
                    lock_alpha,
                );
                dirty = Self::union_opt_dirty(dirty, d);
            }
            if let Some(rect) = dirty {
                self.last_paint_pt = Some(next_smooth);
                self.last_paint_pressure = raw_pressure;
                self.mark_project_dirty();
                self.mark_maps_dirty_rect(rect);
            }
            return;
        }

        let prev_p = self.last_paint_pressure;
        let eff_size = self.tablet.effective_size(self.brush_size, raw_pressure);
        let spacing = self.brush_options.spacing.clamp(0.1, 2.0);
        let step_len = (eff_size * 0.25 * spacing).clamp(0.5, 8.0);
        let steps = (dist / step_len).ceil().max(1.0) as usize;
        let alpha = self.active_brush_alpha(self.active_tool);

        let mut dirty = None;
        for s in 1..=steps {
            let t = s as f32 / steps as f32;
            let ix = prev_stamp[0] + (next_smooth[0] - prev_stamp[0]) * t;
            let iy = prev_stamp[1] + (next_smooth[1] - prev_stamp[1]) * t;
            let ip = prev_p + (raw_pressure - prev_p) * t;
            let d = self.paint_dab_with_symmetry(ix, iy, self.active_tool, ip, alpha.as_ref());
            dirty = Self::union_opt_dirty(dirty, d);
        }
        if let Some(rect) = dirty {
            self.last_paint_pt = Some(next_smooth);
            self.last_paint_pressure = raw_pressure;
            self.mark_project_dirty();
            self.mark_maps_dirty_rect(rect);
        }
    }

    pub fn handle_2d_release(&mut self, raw_pressure: f32) {
        if let (Some(start), Some(end)) = (self.line_rect_start.take(), self.line_rect_cur.take()) {
            let use_pressure = if (raw_pressure - 1.0).abs() > 1e-4 {
                raw_pressure
            } else {
                self.line_rect_pressure
            };
            let lock_alpha = self.is_selected_layer_alpha_locked();
            if self.active_tool == BrushTool::Gradient {
                let can_grad = self.brush_opacity > 0.0
                    && self.layers.width > 0
                    && self.layers.height > 0
                    && self.layers.selected_layer().is_some_and(|l| {
                        if self.edit_mask {
                            l.mask.is_some()
                        } else {
                            l.kind == LayerKind::Paint
                        }
                    });
                if !can_grad {
                    self.status_hint =
                        "Select a Paint layer (or Mask) to draw gradients.".to_string();
                } else {
                    let target = if self.edit_mask {
                        PatchTarget::Mask
                    } else {
                        PatchTarget::Rgba
                    };
                    self.history
                        .begin_tile_patch(&self.layers, self.layers.selected_index, target);
                    let w = self.layers.width;
                    let h = self.layers.height;
                    if let Some(layer) = self.layers.layers.get(self.layers.selected_index) {
                        self.history.capture_tile_region(layer, 0, 0, w - 1, h - 1);
                    }
                    if let Some(rect) = self.layers.paint_gradient(
                        start[0],
                        start[1],
                        end[0],
                        end[1],
                        self.fg_color,
                        self.bg_color,
                        self.brush_opacity,
                        self.seamless_paint,
                        self.edit_mask,
                        lock_alpha,
                    ) {
                        if self.history.commit_tile_patch() {
                            self.mark_project_dirty();
                            self.mark_maps_dirty_rect(rect);
                        } else {
                            self.history.discard_tile_patch();
                        }
                    } else {
                        self.history.discard_tile_patch();
                        self.status_hint =
                            "Select a Paint layer (or Mask) to draw gradients.".to_string();
                    }
                }
            } else {
                let target = if self.edit_mask {
                    PatchTarget::Mask
                } else {
                    PatchTarget::Rgba
                };
                self.history
                    .begin_tile_patch(&self.layers, self.layers.selected_index, target);
                let pad = self.tablet.effective_size(self.brush_size, use_pressure).ceil() as i64 + 2;
                let pts0 = symmetry_points(
                    start[0],
                    start[1],
                    self.layers.width,
                    self.layers.height,
                    self.brush_options.symmetry_x,
                    self.brush_options.symmetry_y,
                    self.brush_options.symmetry_radial,
                );
                let pts1 = symmetry_points(
                    end[0],
                    end[1],
                    self.layers.width,
                    self.layers.height,
                    self.brush_options.symmetry_x,
                    self.brush_options.symmetry_y,
                    self.brush_options.symmetry_radial,
                );
                let alpha = self.active_brush_alpha(self.active_tool);
                let filled = self.brush_options.shape_filled;
                let hardness = self.brush_options.hardness;
                let alpha_rot = self.current_alpha_rotation_rad(Some(start), end);
                let mut dirty = None;
                for (p0, p1) in pts0.into_iter().zip(pts1.into_iter()) {
                    let min_x = p0[0].min(p1[0]).floor() as i64 - pad;
                    let max_x = p0[0].max(p1[0]).ceil() as i64 + pad;
                    let min_y = p0[1].min(p1[1]).floor() as i64 - pad;
                    let max_y = p0[1].max(p1[1]).ceil() as i64 + pad;
                    self.capture_wrapped_tile_box(min_x, min_y, max_x, max_y);
                    let d = match self.active_tool {
                        BrushTool::Line => self.layers.paint_line_with_dynamics(
                            p0[0],
                            p0[1],
                            p1[0],
                            p1[1],
                            BrushTool::Line,
                            &self.paint_material,
                            self.brush_size,
                            self.brush_opacity,
                            use_pressure,
                            &self.tablet,
                            alpha.as_ref(),
                            self.seamless_paint,
                            self.edit_mask,
                            lock_alpha,
                            hardness,
                            alpha_rot,
                        ),
                        BrushTool::Ellipse => self.layers.paint_ellipse_with_dynamics(
                            p0[0].round() as i32,
                            p0[1].round() as i32,
                            p1[0].round() as i32,
                            p1[1].round() as i32,
                            filled,
                            BrushTool::Ellipse,
                            &self.paint_material,
                            self.brush_size,
                            self.brush_opacity,
                            use_pressure,
                            &self.tablet,
                            alpha.as_ref(),
                            self.seamless_paint,
                            self.edit_mask,
                            lock_alpha,
                            hardness,
                            alpha_rot,
                        ),
                        _ => self.layers.paint_rect_with_dynamics(
                            p0[0].round() as i32,
                            p0[1].round() as i32,
                            p1[0].round() as i32,
                            p1[1].round() as i32,
                            filled,
                            BrushTool::Rect,
                            &self.paint_material,
                            self.brush_size,
                            self.brush_opacity,
                            use_pressure,
                            &self.tablet,
                            alpha.as_ref(),
                            self.seamless_paint,
                            self.edit_mask,
                            lock_alpha,
                            hardness,
                            alpha_rot,
                        ),
                    };
                    dirty = Self::union_opt_dirty(dirty, d);
                }
                if let Some(rect) = dirty {
                    let _ = self.history.commit_tile_patch();
                    self.mark_project_dirty();
                    self.mark_maps_dirty_rect(rect);
                } else {
                    self.history.discard_tile_patch();
                    self.status_hint =
                        "Select a Paint layer to draw lines, rectangles, or ellipses.".to_string();
                }
            }
        } else if self.stroke_snapshot_pushed {
            if let Some(pt) = self.last_paint_pt {
                self.last_stroke_end_pt = Some(pt);
            }
            let _ = self.history.commit_tile_patch();
        }
        self.clone_stroke_offset = None;
        self.clone_source_snapshot = None;
        self.stroke_snapshot_pushed = false;
        self.last_paint_pt = None;
        self.last_smoothed_pt = None;
        self.line_rect_pressure = 1.0;
    }

    fn render_status_bar(&mut self, ctx: &egui::Context, pal: &ThemePalette) {
        let narrow_win = ctx.screen_rect().width() < 600.0;
        let status_resp = egui::TopBottomPanel::bottom("status_bar")
            .frame(vgui_panel_frame(pal, false))
            .show(ctx, |ui| {
                let render_status_items = |ui: &mut egui::Ui, app: &mut PbrBuddyApp| {
                    if app.neural_runtime.is_busy() {
                        let mut active_info: Option<(&str, String, f32, f32)> = None;
                        for (kind, lbl) in [
                            (crate::neural::NeuralModelKind::Height, "ONNX Height"),
                            (crate::neural::NeuralModelKind::Normal, "ONNX Normal"),
                        ] {
                            if let crate::neural::NeuralModelStatus::Running {
                                stage,
                                fraction,
                                elapsed_secs,
                                ..
                            } = app.neural_runtime.probe_status(kind)
                            {
                                active_info = Some((lbl, stage, fraction, elapsed_secs));
                                break;
                            }
                        }
                        if let Some((lbl, stage, frac, secs)) = active_info {
                            ui.add(
                                egui::ProgressBar::new(frac.clamp(0.0, 1.0))
                                    .desired_width(210.0)
                                    .animate(true)
                                    .text(format!("{lbl}: {stage} ({secs:.1}s)")),
                            );
                            ui.separator();
                        }
                    }
                    ui.label(
                        egui::RichText::new(&app.status_hint)
                            .small()
                            .color(pal.text_main),
                    );
                    ui.separator();
                    ui.label(
                        egui::RichText::new(format!(
                            "XY: ({}, {})",
                            app.cursor_2d[0], app.cursor_2d[1]
                        ))
                        .monospace()
                        .small()
                        .color(pal.text_muted),
                    );
                    if app.cursor_2d[0] >= 0
                        && app.cursor_2d[1] >= 0
                        && (app.cursor_2d[0] as u32) < app.cached_maps.width
                        && (app.cursor_2d[1] as u32) < app.cached_maps.height
                    {
                        let p_idx = (app.cursor_2d[1] as usize)
                            * (app.cached_maps.width as usize)
                            + (app.cursor_2d[0] as usize);
                        let p4 = p_idx * 4;
                        if p4 + 3 < app.cached_maps.diffuse.len() {
                            let r = app.cached_maps.diffuse[p4];
                            let g = app.cached_maps.diffuse[p4 + 1];
                            let b = app.cached_maps.diffuse[p4 + 2];
                            let (sr, _) = ui.allocate_exact_size(Vec2::splat(10.0), Sense::hover());
                            ui.painter().rect_filled(
                                sr,
                                Rounding::ZERO,
                                Color32::from_rgb(r, g, b),
                            );
                            ui.painter().rect_stroke(
                                sr,
                                Rounding::ZERO,
                                Stroke::new(1.0_f32, pal.bevel_dark),
                            );
                            let hex = format!("#{r:02X}{g:02X}{b:02X}");
                            if ui
                                .add(
                                    egui::Label::new(
                                        egui::RichText::new(&hex)
                                            .monospace()
                                            .small()
                                            .color(pal.text_main),
                                    )
                                    .sense(egui::Sense::click()),
                                )
                                .on_hover_text("Click to copy inspected pixel hex")
                                .clicked()
                            {
                                ui.ctx().copy_text(hex.clone());
                                app.status_hint = format!("Copied pixel {hex} to clipboard.");
                            }
                            let h_v = app.cached_maps.height_map.get(p_idx).copied().unwrap_or(0.5);
                            let r_v = app.cached_maps.roughness.get(p_idx).copied().unwrap_or(0.5);
                            let m_v = app.cached_maps.metallic.get(p_idx).copied().unwrap_or(0.0);
                            let ao_v = app.cached_maps.ao.get(p_idx).copied().unwrap_or(1.0);
                            ui.label(
                                egui::RichText::new(format!(
                                    "H:{h_v:.2} R:{r_v:.2} M:{m_v:.2} AO:{ao_v:.2}"
                                ))
                                .monospace()
                                .small()
                                .color(pal.text_muted),
                            );
                        }
                    }
                    ui.separator();
                    ui.label(
                        egui::RichText::new(format!(
                            "{}x{} | {}",
                            app.layers.width,
                            app.layers.height,
                            if app.viewport.nearest_filter {
                                "Nearest"
                            } else {
                                "Linear"
                            }
                        ))
                        .monospace()
                        .small()
                        .color(pal.text_muted),
                    );
                    ui.separator();
                    ui.label(
                        egui::RichText::new(format!(
                            "Tool: {:?} | {}",
                            app.active_tool,
                            solo_label(app.viewport.solo)
                        ))
                        .monospace()
                        .small()
                        .color(pal.text_main),
                    );
                    if !app.preferences.general.auto_recompute_pbr && app.dirty_maps {
                        ui.separator();
                        if vgui_button(ui, "Recompute PBR*", true, pal).clicked() {
                            app.recompute_maps_now();
                            app.status_hint = "PBR maps recomputed.".to_string();
                        }
                    }
                    ui.separator();
                    let theme_txt = format!(
                        "Theme: {}{}",
                        theme_short_name(app.theme),
                        if app.neutral_surround { " +Neutral" } else { "" }
                    );
                    ui.label(
                        egui::RichText::new(theme_txt)
                            .monospace()
                            .small()
                            .color(pal.accent),
                    );
                };

                let perf_snap = app_perf_summary(self);
                let render_perf_items = |ui: &mut egui::Ui, reverse_order: bool| {
                    let render_backend = |ui: &mut egui::Ui| {
                        let backend_color = if perf_snap.hw_accel {
                            pal.ok
                        } else {
                            pal.text_muted
                        };
                        ui.label(
                            egui::RichText::new(&perf_snap.backend_text)
                                .monospace()
                                .small()
                                .color(backend_color),
                        )
                        .on_hover_text(&perf_snap.tooltip);
                    };
                    let render_fps = |ui: &mut egui::Ui| {
                        ui.label(
                            egui::RichText::new(&perf_snap.fps_text)
                                .monospace()
                                .small()
                                .color(perf_snap.fps_color(pal)),
                        )
                        .on_hover_text(&perf_snap.tooltip);
                    };
                    let render_pbr = |ui: &mut egui::Ui| {
                        ui.label(
                            egui::RichText::new(&perf_snap.pbr_text)
                                .monospace()
                                .small()
                                .color(pal.text_muted),
                        )
                        .on_hover_text(&perf_snap.tooltip);
                    };
                    let render_mem = |ui: &mut egui::Ui| {
                        ui.label(
                            egui::RichText::new(&perf_snap.mem_text)
                                .monospace()
                                .small()
                                .color(pal.text_main),
                        )
                        .on_hover_text(&perf_snap.tooltip);
                    };
                    if reverse_order {
                        render_mem(ui);
                        ui.separator();
                        render_pbr(ui);
                        ui.separator();
                        render_fps(ui);
                        ui.separator();
                        render_backend(ui);
                    } else {
                        render_backend(ui);
                        ui.separator();
                        render_fps(ui);
                        ui.separator();
                        render_pbr(ui);
                        ui.separator();
                        render_mem(ui);
                    }
                };

                if narrow_win {
                    egui::ScrollArea::horizontal()
                        .id_salt("status_bar_scroll")
                        .min_scrolled_width(0.0)
                        .scroll_bar_visibility(egui::scroll_area::ScrollBarVisibility::AlwaysHidden)
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                render_status_items(ui, self);
                                ui.separator();
                                render_perf_items(ui, false);
                            });
                        });
                } else {
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        render_perf_items(ui, true);
                        ui.separator();
                        ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                            egui::ScrollArea::horizontal()
                                .id_salt("status_bar_left_scroll")
                                .min_scrolled_width(0.0)
                                .scroll_bar_visibility(
                                    egui::scroll_area::ScrollBarVisibility::AlwaysHidden,
                                )
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| render_status_items(ui, self));
                                });
                        });
                    });
                }
            });
        self.tour_rects.status_bar = status_resp.response.rect;
    }

    fn render_controls_modal(&mut self, ctx: &egui::Context, pal: &ThemePalette) {
        if !self.show_controls_modal {
            return;
        }
        let mut open = self.show_controls_modal;
        let screen = ctx.screen_rect();
        let max_w = (screen.width() - 24.0).max(260.0);
        let max_h = (screen.height() - 24.0).max(220.0);
        egui::Window::new("Controls Config (Auto-Saved)")
            .open(&mut open)
            .resizable(true)
            .default_width(480.0_f32.min(max_w))
            .default_height(460.0_f32.min(max_h))
            .max_width(max_w)
            .max_height(max_h)
            .show(ctx, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        egui::RichText::new(format!(
                            "Config: {}",
                            Preferences::default_config_path().display()
                        ))
                        .monospace()
                        .small()
                        .color(pal.text_muted),
                    );
                    if vgui_button(ui, "Reset to Defaults", false, pal).clicked() {
                        self.controls.reset_to_defaults();
                        self.preferences.controls = self.controls.clone();
                        self.capturing_action = None;
                        let _ = self
                            .preferences
                            .save_to_file(&Preferences::default_config_path());
                        let _ = self
                            .controls
                            .save_to_file(&ControlBindings::default_config_path());
                        self.status_hint = "Reset all controls to defaults.".to_string();
                    }
                });
                ui.separator();

                if let Some(act) = self.capturing_action {
                    ui.label(
                        egui::RichText::new(format!(
                            "Press any key (+Ctrl/Shift/Alt) to bind '{}' — Esc to cancel",
                            action_label(act)
                        ))
                        .strong()
                        .color(pal.accent_bright),
                    );
                    ui.separator();
                }

                egui::ScrollArea::vertical()
                    .max_height((max_h - 120.0).max(100.0))
                    .show(ui, |ui| {
                        let actions: Vec<ControlAction> =
                            self.controls.bindings.keys().copied().collect();
                        egui::Grid::new("controls_grid")
                            .num_columns(3)
                            .striped(true)
                            .spacing(Vec2::new(12.0, 4.0))
                            .show(ui, |ui| {
                                for act in actions {
                                    let kb = self.controls.binding_for(act);
                                    let capturing = self.capturing_action == Some(act);
                                    ui.label(action_label(act));
                                    ui.label(
                                        egui::RichText::new(format_binding(kb))
                                            .monospace()
                                            .color(pal.accent),
                                    );
                                    let btn_lbl = if capturing { "Press key..." } else { "Rebind" };
                                    if vgui_button(ui, btn_lbl, capturing, pal).clicked() {
                                        self.capturing_action = Some(act);
                                    }
                                    ui.end_row();
                                }
                            });
                    });
            });
        self.show_controls_modal = open;
        if !open {
            self.capturing_action = None;
        }
    }

    fn render_preferences_modal_host(&mut self, ctx: &egui::Context, pal: &ThemePalette) {
        if !self.show_preferences_modal {
            return;
        }
        let prev_prefs = self.preferences.clone();
        let mut prefs_copy = prev_prefs.clone();
        let mut open = self.show_preferences_modal;
        let mut section = self.preferences_tab;
        let mut capturing = self.capturing_action;

        let outcome = render_preferences_modal(
            ctx,
            &mut prefs_copy,
            &mut section,
            &mut open,
            &mut capturing,
            pal,
        );

        self.show_preferences_modal = open;
        self.preferences_tab = section;
        self.capturing_action = capturing;

        if outcome.changed {
            self.apply_preferences_diff(&prev_prefs, prefs_copy, outcome.reset_section, outcome.reset_all, ctx);
            let save_path = self
                .preferences_path
                .clone()
                .unwrap_or_else(Preferences::default_config_path);
            match self.preferences.save_to_file(&save_path) {
                Ok(()) => {
                    if outcome.reset_all {
                        self.status_hint = "Reset all preferences to defaults.".to_string();
                    } else if let Some(sec) = outcome.reset_section {
                        self.status_hint = format!("Reset {} to defaults.", sec.short_label());
                    } else {
                        self.status_hint = "Preferences applied and saved.".to_string();
                    }
                }
                Err(e) => {
                    self.status_hint = format!("Preferences applied (save failed: {e})");
                }
            }
        }
    }

    fn apply_preferences_diff(
        &mut self,
        prev: &Preferences,
        mut next: Preferences,
        reset_section: Option<PreferencesSection>,
        reset_all: bool,
        ctx: &egui::Context,
    ) {
        if reset_all {
            self.apply_preferences(next, Some(ctx));
            return;
        }
        if let Some(sec) = reset_section {
            match sec {
                PreferencesSection::General => {
                    self.layout_mode = next.general.layout_mode;
                    self.left_dock_width = next.general.left_dock_width;
                    self.right_dock_width = next.general.right_dock_width;
                    self.split_ratio = next.general.default_split_ratio;
                    self.seamless_paint = next.general.default_seamless;
                    self.channel_params.seamless = next.general.default_seamless;
                    self.pending_dock_sync = true;
                    Self::clear_dock_panel_state(ctx);
                    self.mark_maps_dirty();
                }
                PreferencesSection::UiScalingTheme => {
                    self.theme = next.ui.theme;
                    self.neutral_surround = next.ui.neutral_surround;
                    self.dirty_3d_tex = true;
                }
                PreferencesSection::Viewport3D => {
                    self.viewport.nearest_filter = next.viewport.default_nearest_filter;
                    self.viewport.camera.projection = next.viewport.default_projection;
                    self.viewport.camera.fov_deg = next.viewport.default_fov_deg;
                    self.viewport.apply_light_preset(next.viewport.default_light_preset);
                    self.viewport.show_wireframe = next.viewport.default_wireframe;
                    self.viewport.camera.fly_speed = next.viewport.default_fly_speed;
                    self.dirty_2d_tex = true;
                    self.dirty_3d_tex = true;
                }
                PreferencesSection::PaintingTabletUndo => {
                    self.tablet = next.painting.tablet.clone();
                    self.brush_size = next.painting.default_brush_size;
                    self.brush_opacity = next.painting.default_brush_opacity;
                    self.flood_tolerance = next.painting.flood_tolerance;
                    self.history.set_max_steps(next.painting.undo_max_steps);
                    self.show_grid_2d = next.painting.show_grid_2d;
                }
                PreferencesSection::ControlsShortcuts => {
                    self.controls = next.controls.clone();
                }
                PreferencesSection::ExportDefaults => {
                    self.export_format = next.export.default_format.into();
                    self.godot_res_prefix = next.export.default_godot_prefix.clone();
                    self.export_asset_name = next.export.default_asset_name.clone();
                    self.resize_filter = next.export.default_resize_filter;
                }
            }
        } else {
            next.sanitize_finite();
            if prev.general != next.general {
                if prev.general.layout_mode != next.general.layout_mode {
                    self.layout_mode = next.general.layout_mode;
                }
                if (prev.general.left_dock_width - next.general.left_dock_width).abs() > 1e-4 {
                    self.left_dock_width = next.general.left_dock_width;
                    self.pending_dock_sync = true;
                    Self::clear_dock_panel_state(ctx);
                }
                if (prev.general.right_dock_width - next.general.right_dock_width).abs() > 1e-4 {
                    self.right_dock_width = next.general.right_dock_width;
                    self.pending_dock_sync = true;
                    Self::clear_dock_panel_state(ctx);
                }
                if (prev.general.default_split_ratio - next.general.default_split_ratio).abs() > 1e-4
                {
                    self.split_ratio = next.general.default_split_ratio;
                }
                if prev.general.default_seamless != next.general.default_seamless {
                    self.seamless_paint = next.general.default_seamless;
                    self.channel_params.seamless = next.general.default_seamless;
                    self.mark_maps_dirty();
                }
            }
            if prev.ui != next.ui {
                if prev.ui.theme != next.ui.theme {
                    self.theme = next.ui.theme;
                    self.dirty_3d_tex = true;
                }
                if prev.ui.neutral_surround != next.ui.neutral_surround {
                    self.neutral_surround = next.ui.neutral_surround;
                    self.dirty_3d_tex = true;
                }
            }
            if prev.viewport != next.viewport {
                if prev.viewport.default_nearest_filter != next.viewport.default_nearest_filter {
                    self.viewport.nearest_filter = next.viewport.default_nearest_filter;
                    self.dirty_2d_tex = true;
                    self.dirty_3d_tex = true;
                }
                if prev.viewport.default_projection != next.viewport.default_projection {
                    self.viewport.camera.projection = next.viewport.default_projection;
                    self.dirty_3d_tex = true;
                }
                if (prev.viewport.default_fov_deg - next.viewport.default_fov_deg).abs() > 1e-4 {
                    self.viewport.camera.fov_deg = next.viewport.default_fov_deg;
                    self.dirty_3d_tex = true;
                }
                if prev.viewport.default_light_preset != next.viewport.default_light_preset {
                    self.viewport
                        .apply_light_preset(next.viewport.default_light_preset);
                    self.dirty_3d_tex = true;
                }
                if prev.viewport.default_wireframe != next.viewport.default_wireframe {
                    self.viewport.show_wireframe = next.viewport.default_wireframe;
                    self.dirty_3d_tex = true;
                }
                if (prev.viewport.default_fly_speed - next.viewport.default_fly_speed).abs() > 1e-4
                {
                    self.viewport.camera.fly_speed = next.viewport.default_fly_speed;
                }
                if (prev.viewport.render_scale - next.viewport.render_scale).abs() > 1e-4
                    || prev.viewport.hardware_acceleration != next.viewport.hardware_acceleration
                {
                    self.dirty_3d_tex = true;
                }
            }
            if prev.painting != next.painting {
                if prev.painting.tablet != next.painting.tablet {
                    self.tablet = next.painting.tablet.clone();
                }
                if (prev.painting.default_brush_size - next.painting.default_brush_size).abs()
                    > 1e-4
                {
                    self.brush_size = next.painting.default_brush_size;
                }
                if (prev.painting.default_brush_opacity - next.painting.default_brush_opacity)
                    .abs()
                    > 1e-4
                {
                    self.brush_opacity = next.painting.default_brush_opacity;
                }
                if prev.painting.flood_tolerance != next.painting.flood_tolerance {
                    self.flood_tolerance = next.painting.flood_tolerance;
                }
                if prev.painting.undo_max_steps != next.painting.undo_max_steps {
                    self.history.set_max_steps(next.painting.undo_max_steps);
                }
                if prev.painting.show_grid_2d != next.painting.show_grid_2d {
                    self.show_grid_2d = next.painting.show_grid_2d;
                }
            }
            if prev.controls != next.controls {
                self.controls = next.controls.clone();
            }
            if prev.export != next.export {
                if prev.export.default_format != next.export.default_format {
                    self.export_format = next.export.default_format.into();
                }
                if prev.export.default_godot_prefix != next.export.default_godot_prefix {
                    self.godot_res_prefix = next.export.default_godot_prefix.clone();
                }
                if prev.export.default_asset_name != next.export.default_asset_name {
                    self.export_asset_name = next.export.default_asset_name.clone();
                }
                if prev.export.default_resize_filter != next.export.default_resize_filter {
                    self.resize_filter = next.export.default_resize_filter;
                }
            }
        }

        self.preferences = next;
        self.apply_ui_scale_if_needed(ctx);
        self.sync_vgui_style(ctx);
    }

    fn render_overview_modal(&mut self, ctx: &egui::Context, pal: &ThemePalette) {
        if let Some(doc_id) = self.help_ui.requested_open_doc.take() {
            self.help_ui.open_doc(doc_id);
            self.show_overview_modal = true;
        }
        if !self.show_overview_modal {
            return;
        }
        let mut open = self.show_overview_modal;
        let out = crate::ui_help::render_help_window_with_controls(
            ctx,
            &mut open,
            &mut self.help_ui,
            &self.controls,
            pal,
            &self.alphas,
        );
        self.show_overview_modal = open;
        if out.open_controls_modal {
            self.show_controls_modal = true;
        }
        if out.open_preferences_modal {
            self.show_preferences_modal = true;
        }
        if let Some(jump) = out.ui_jump {
            use crate::docs::DocUiJump;
            match jump {
                DocUiJump::PbrGenTab => {
                    self.inspector_tab = InspectorTab::PbrGen;
                    self.show_overview_modal = false;
                }
                DocUiJump::LayersTab => {
                    self.inspector_tab = InspectorTab::Layers;
                    self.show_overview_modal = false;
                }
                DocUiJump::RetroFilterTab => {
                    self.inspector_tab = InspectorTab::RetroFilter;
                    self.show_overview_modal = false;
                }
                DocUiJump::ExportTab => {
                    self.inspector_tab = InspectorTab::Export;
                    self.show_overview_modal = false;
                }
                DocUiJump::Preferences => {
                    self.show_preferences_modal = true;
                    self.show_overview_modal = false;
                }
                DocUiJump::Controls => {
                    self.preferences_tab = PreferencesSection::ControlsShortcuts;
                    self.show_preferences_modal = true;
                    self.show_overview_modal = false;
                }
                DocUiJump::GeneratorModal => {
                    self.show_generator_modal = true;
                    self.show_overview_modal = false;
                }
                DocUiJump::ProjectHub => {
                    self.hub_ui.open = true;
                    self.show_overview_modal = false;
                }
                DocUiJump::GuidedTour => {
                    self.show_overview_modal = false;
                    self.start_tour();
                }
            }
        }
    }

    fn render_splash_hub_modal(&mut self, ctx: &egui::Context, pal: &ThemePalette) {
        if !self.hub_ui.open {
            return;
        }
        let recent_paths = self.preferences.general.recent_projects.clone();
        let out = crate::ui_hub::render_splash_hub(ctx, &mut self.hub_ui, &recent_paths, pal);
        if let Some((name, size, template)) = out.create_project {
            self.create_project_from_hub(name, size, template);
        }
        if let Some(path) = out.open_recent {
            match self.load_project_from_path(&path, Some(ctx)) {
                Ok(()) => {
                    self.hub_ui.open = false;
                }
                Err(err) => {
                    self.status_hint = format!("Failed to open '{}': {err}", path.display());
                }
            }
        }
        if out.open_file_dialog {
            self.hub_ui.open = false;
            self.action_open_project(ctx);
        }
        if out.load_base_texture {
            self.hub_ui.open = false;
            self.action_import_base_texture(false, Some(ctx));
        }
        if out.start_tour {
            self.hub_ui.open = false;
            self.start_tour();
        }
        if out.clear_recent {
            self.preferences.general.recent_projects.clear();
            self.hub_ui.invalidate_cache();
            self.persist_preferences_if_configured();
        }
    }

    pub fn apply_procedural_generator(&mut self) {
        let w = self.layers.width.max(1);
        let h = self.layers.height.max(1);
        self.generator_opts.sanitize_finite();
        let gen = crate::generators::generate_procedural_pbr(w, h, &self.generator_opts);
        let label = format!("{} (Gen)", self.generator_opts.pattern.label());
        self.history.push_snapshot(&self.layers);
        if self.generator_as_base_layer {
            self.layers
                .add_base_layer(label.clone(), gen.diffuse.clone(), ChannelMask::all());
            let idx = self.layers.selected_index;
            if let Some(layer) = self.layers.layers.get_mut(idx) {
                layer.base_overrides = Some(gen.to_base_overrides());
                notify_layer_mutated(layer);
            }
        } else {
            self.layers.add_paint_layer(label.clone(), ChannelMask::all());
            let idx = self.layers.selected_index;
            if let Some(layer) = self.layers.layers.get_mut(idx) {
                layer.rgba = gen.diffuse;
                notify_layer_mutated(layer);
            }
        }
        self.sync_selection_after_layer_change();
        self.mark_project_dirty();
        self.mark_maps_dirty();
        self.status_hint = format!("Generated seamless '{label}' ({w}x{h}).");
    }

    fn render_generator_modal(&mut self, ctx: &egui::Context, pal: &ThemePalette) {
        if !self.show_generator_modal {
            return;
        }
        let mut open = self.show_generator_modal;
        let mut trigger_generate = false;
        let mut close_clicked = false;
        egui::Window::new("Procedural Seamless Texture Generator")
            .open(&mut open)
            .order(egui::Order::Foreground)
            .collapsible(false)
            .resizable(true)
            .default_width(360.0)
            .frame(vgui_panel_frame(pal, false))
            .show(ctx, |ui| {
                ui.label(
                    egui::RichText::new(
                        "Generates tileable Diffuse + Height + Roughness PBR textures.",
                    )
                    .small()
                    .color(pal.text_muted),
                );
                ui.add_space(4.0);

                ui.horizontal(|ui| {
                    ui.label("Pattern:");
                    egui::ComboBox::from_id_salt("proc_gen_pattern_combo")
                        .selected_text(self.generator_opts.pattern.label())
                        .show_ui(ui, |ui| {
                            for pat in crate::generators::ProceduralPattern::ALL {
                                ui.selectable_value(
                                    &mut self.generator_opts.pattern,
                                    pat,
                                    pat.label(),
                                );
                            }
                        });
                });

                ui.add(
                    egui::Slider::new(&mut self.generator_opts.scale, 1.0..=32.0)
                        .step_by(1.0)
                        .text("Tile Scale"),
                );
                ui.horizontal(|ui| {
                    ui.label("Seed:");
                    ui.add(egui::DragValue::new(&mut self.generator_opts.seed).speed(1));
                    if vgui_button(ui, "Random", false, pal).clicked() {
                        self.generator_opts.seed =
                            self.generator_opts.seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    }
                });

                match self.generator_opts.pattern {
                    crate::generators::ProceduralPattern::DevGrid => {
                        ui.add(
                            egui::Slider::new(&mut self.generator_opts.grid_divisions, 1..=16)
                                .text("Grid Divisions"),
                        );
                    }
                    crate::generators::ProceduralPattern::BrickTile
                    | crate::generators::ProceduralPattern::VoronoiStone => {
                        ui.add(
                            egui::Slider::new(&mut self.generator_opts.mortar_width, 0.01..=0.35)
                                .text("Mortar / Gap Width"),
                        );
                    }
                    crate::generators::ProceduralPattern::FbmNoise
                    | crate::generators::ProceduralPattern::BrushedMetal => {
                        ui.add(
                            egui::Slider::new(&mut self.generator_opts.octaves, 1..=8)
                                .text("Noise Octaves"),
                        );
                    }
                    crate::generators::ProceduralPattern::Checker => {}
                }

                ui.add(
                    egui::Slider::new(&mut self.generator_opts.height_contrast, 0.0..=1.0)
                        .text("Height Contrast"),
                );
                ui.add(
                    egui::Slider::new(&mut self.generator_opts.roughness_base, 0.04..=1.0)
                        .text("Base Roughness"),
                );
                ui.add(
                    egui::Slider::new(&mut self.generator_opts.roughness_variation, 0.0..=0.8)
                        .text("Roughness Variation"),
                );

                ui.horizontal_wrapped(|ui| {
                    let mut c1 = Color32::from_rgba_unmultiplied(
                        self.generator_opts.primary_color[0],
                        self.generator_opts.primary_color[1],
                        self.generator_opts.primary_color[2],
                        self.generator_opts.primary_color[3],
                    );
                    let mut c2 = Color32::from_rgba_unmultiplied(
                        self.generator_opts.secondary_color[0],
                        self.generator_opts.secondary_color[1],
                        self.generator_opts.secondary_color[2],
                        self.generator_opts.secondary_color[3],
                    );
                    let mut c3 = Color32::from_rgba_unmultiplied(
                        self.generator_opts.mortar_or_line_color[0],
                        self.generator_opts.mortar_or_line_color[1],
                        self.generator_opts.mortar_or_line_color[2],
                        self.generator_opts.mortar_or_line_color[3],
                    );
                    ui.label("Primary:");
                    if ui.color_edit_button_srgba(&mut c1).changed() {
                        self.generator_opts.primary_color = c1.to_array();
                    }
                    ui.label("Secondary:");
                    if ui.color_edit_button_srgba(&mut c2).changed() {
                        self.generator_opts.secondary_color = c2.to_array();
                    }
                    ui.label("Line/Mortar:");
                    if ui.color_edit_button_srgba(&mut c3).changed() {
                        self.generator_opts.mortar_or_line_color = c3.to_array();
                    }
                });

                ui.add_space(4.0);
                ui.checkbox(
                    &mut self.generator_as_base_layer,
                    "Add as Base Layer (attach generated Height & Roughness PBR overrides)",
                );
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    if vgui_button(ui, "Generate Layer", true, pal).clicked() {
                        trigger_generate = true;
                    }
                    if vgui_button(ui, "Close", false, pal).clicked() {
                        close_clicked = true;
                    }
                });
            });
        self.show_generator_modal = open && !close_clicked;
        if trigger_generate {
            self.apply_procedural_generator();
            self.show_generator_modal = false;
        }
    }

    fn render_discard_confirm_modal(&mut self, ctx: &egui::Context, pal: &ThemePalette) {
        let Some(action) = self.pending_discard_action else {
            return;
        };
        let title = match action {
            PendingDiscardAction::CloseApp => "Unsaved Changes — Exit PBRBuddy?",
            PendingDiscardAction::NewProject => "Unsaved Changes — Start New Project?",
        };
        let prompt = match action {
            PendingDiscardAction::CloseApp => {
                "This project has unsaved changes. Save before closing?"
            }
            PendingDiscardAction::NewProject => {
                "Starting a new project will discard unsaved changes. Save first?"
            }
        };
        egui::Window::new(title)
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
            .frame(vgui_panel_frame(pal, false))
            .show(ctx, |ui| {
                ui.label(prompt);
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    if vgui_button(ui, "Save", true, pal).clicked() {
                        if self.project_path.is_some() {
                            self.action_save_project(false, Some(ctx));
                            if !self.dirty_project {
                                self.pending_discard_action = None;
                                match action {
                                    PendingDiscardAction::NewProject => self.action_new_project(),
                                    PendingDiscardAction::CloseApp => {
                                        self.allow_close_without_save = true;
                                        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                                    }
                                }
                            }
                        } else {
                            self.pending_discard_action = None;
                            self.action_save_project(true, Some(ctx));
                        }
                    }
                    if vgui_button(ui, "Discard", false, pal).clicked() {
                        self.pending_discard_action = None;
                        match action {
                            PendingDiscardAction::NewProject => self.action_new_project(),
                            PendingDiscardAction::CloseApp => {
                                self.allow_close_without_save = true;
                                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                            }
                        }
                    }
                    if vgui_button(ui, "Cancel", false, pal).clicked() {
                        self.pending_discard_action = None;
                    }
                });
            });
    }

    fn update_ui(&mut self, ctx: &egui::Context) {
        let frame_start = Instant::now();
        let dt_secs = self
            .perf_stats
            .last_frame_at
            .map(|prev| frame_start.saturating_duration_since(prev).as_secs_f32());
        self.perf_stats.last_frame_at = Some(frame_start);

        self.dragging_slider = false;
        self.poll_dialogs(ctx);
        if self.pending_screenshot_save {
            if let Some((w, h, rgba)) = self.gl_viewport.take_captured_screenshot() {
                self.pending_screenshot_save = false;
                self.captured_screenshot_rgba = Some((w, h, rgba));
                self.spawn_save_screenshot_dialog(Some(ctx));
            }
        }
        if self.poll_watched_base_image(frame_start) {
            ctx.request_repaint();
        }

        // Protect against accidental window close when unsaved changes exist
        if ctx.input(|i| i.viewport().close_requested())
            && self.dirty_project
            && !self.allow_close_without_save
        {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            self.pending_discard_action = Some(PendingDiscardAction::CloseApp);
        }

        // Drag-and-drop import for textures, 3D meshes, .pbrb projects, and palettes
        let (dropped_files, has_hovered_files) = ctx.input(|i| {
            (
                i.raw.dropped_files.clone(),
                !i.raw.hovered_files.is_empty(),
            )
        });
        for df in dropped_files {
            if let Some(ref path) = df.path {
                if let Err(err) = self.import_dropped_path(path, Some(ctx)) {
                    self.status_hint = format!("Drop import failed: {err}");
                }
            }
        }

        self.apply_ui_scale_if_needed(ctx);
        let text_scale_dirty = self
            .style_applied_text_scale
            .map_or(true, |prev| (prev - self.preferences.ui.text_scale).abs() > 1e-4);
        if self.style_applied_theme != Some(self.theme)
            || self.style_applied_compact != Some(self.preferences.ui.compact_mode)
            || text_scale_dirty
        {
            self.sync_vgui_style(ctx);
        }

        self.handle_global_shortcuts(ctx);
        self.help_ui.begin_frame();

        let pal = ThemePalette::for_theme(self.theme);
        let window_rect = ctx.screen_rect();
        self.last_layout_report.window_rect = window_rect;
        self.last_layout_report.effective_ppp = ctx.pixels_per_point();

        self.tour_rects.tools = Rect::ZERO;
        self.tour_rects.inspector = Rect::ZERO;
        self.render_menu_and_context_bars(ctx, &pal);
        self.render_status_bar(ctx, &pal);

        let tools_w = self.left_dock_width.clamp(140.0, 560.0);
        let inspector_w = self.right_dock_width.clamp(180.0, 640.0);
        let tools_mode = self.tools_panel_dock;
        let insp_mode = self.inspector_panel_dock;
        let desired_left = (if tools_mode == PanelDockMode::DockLeft {
            tools_w
        } else {
            0.0
        }) + (if insp_mode == PanelDockMode::DockLeft {
            inspector_w
        } else {
            0.0
        });
        let desired_right = (if tools_mode == PanelDockMode::DockRight {
            tools_w
        } else {
            0.0
        }) + (if insp_mode == PanelDockMode::DockRight {
            inspector_w
        } else {
            0.0
        });
        let dock_bounds = solve_dock_widths(
            window_rect.width(),
            desired_left,
            desired_right,
            240.0,
        );
        let win_resized = (self.last_dock_window_w - window_rect.width()).abs() > 1.0;
        let reset_panel_state = self.pending_dock_sync || win_resized;
        self.last_dock_window_w = window_rect.width();

        let empty_dock_rect = Rect::from_min_size(window_rect.min, Vec2::ZERO);
        let mut left_dock_rect = empty_dock_rect;
        let mut right_dock_rect = empty_dock_rect;

        let scale_slot = |w: f32, sum_desired: f32, solved_total: f32| -> f32 {
            if sum_desired > 0.0 {
                w * (solved_total / sum_desired)
            } else {
                0.0
            }
        };

        if tools_mode == PanelDockMode::DockLeft {
            let w = scale_slot(tools_w, desired_left, dock_bounds.left_w);
            left_dock_rect = self.render_docked_panel(
                ctx,
                &pal,
                true,
                true,
                egui::Id::new("left_dock"),
                w,
                dock_bounds.left_min.min(w),
                dock_bounds.left_max,
                reset_panel_state,
            );
        }
        if insp_mode == PanelDockMode::DockLeft {
            let w = scale_slot(inspector_w, desired_left, dock_bounds.left_w);
            let r = self.render_docked_panel(
                ctx,
                &pal,
                false,
                true,
                egui::Id::new("inspector_dock_left"),
                w,
                dock_bounds.left_min.min(w),
                dock_bounds.left_max,
                reset_panel_state,
            );
            left_dock_rect = if left_dock_rect.width() > 0.0 {
                left_dock_rect.union(r)
            } else {
                r
            };
        }

        if insp_mode == PanelDockMode::DockRight {
            let w = scale_slot(inspector_w, desired_right, dock_bounds.right_w);
            right_dock_rect = self.render_docked_panel(
                ctx,
                &pal,
                false,
                false,
                egui::Id::new("right_dock"),
                w,
                dock_bounds.right_min.min(w),
                dock_bounds.right_max,
                reset_panel_state,
            );
        }
        if tools_mode == PanelDockMode::DockRight {
            let w = scale_slot(tools_w, desired_right, dock_bounds.right_w);
            let r = self.render_docked_panel(
                ctx,
                &pal,
                true,
                false,
                egui::Id::new("tools_dock_right"),
                w,
                dock_bounds.right_min.min(w),
                dock_bounds.right_max,
                reset_panel_state,
            );
            right_dock_rect = if right_dock_rect.width() > 0.0 {
                right_dock_rect.union(r)
            } else {
                r
            };
        }

        self.last_layout_report.left_dock_rect = left_dock_rect;
        self.last_layout_report.right_dock_rect = right_dock_rect;
        self.pending_dock_sync = false;

        if self.neural_runtime.poll_background_jobs() {
            self.composite_cache.invalidate();
            self.dirty_maps = true;
            self.dirty_maps_rect = None;
            self.recompute_maps_now();
            self.status_hint = "ONNX neural inference finished.".to_string();
        }
        if self.preferences.general.auto_recompute_pbr {
            self.recompute_maps_if_needed();
        }
        if self.pending_full_res_recompute.is_some() || self.neural_runtime.is_busy() {
            ctx.request_repaint_after(Duration::from_millis(60));
        }

        self.render_center_split(ctx, &pal);
        if self.tools_panel_dock == PanelDockMode::Floating {
            self.render_floating_panel(ctx, &pal, true);
        }
        if self.inspector_panel_dock == PanelDockMode::Floating {
            self.render_floating_panel(ctx, &pal, false);
        }
        self.render_preferences_modal_host(ctx, &pal);
        self.render_controls_modal(ctx, &pal);
        self.render_overview_modal(ctx, &pal);
        self.render_discard_confirm_modal(ctx, &pal);
        self.render_splash_hub_modal(ctx, &pal);
        self.render_generator_modal(ctx, &pal);
        self.render_tour_overlay(ctx, &pal);

        if has_hovered_files {
            let screen = ctx.screen_rect();
            let fg_painter = ctx.layer_painter(egui::LayerId::new(
                egui::Order::Foreground,
                egui::Id::new("drop_file_overlay"),
            ));
            fg_painter.rect_filled(
                screen,
                Rounding::ZERO,
                Color32::from_rgba_unmultiplied(16, 20, 16, 175),
            );
            fg_painter.rect_stroke(
                screen.shrink(14.0),
                Rounding::ZERO,
                Stroke::new(2.0_f32, pal.accent_bright),
            );
            fg_painter.text(
                screen.center(),
                egui::Align2::CENTER_CENTER,
                "DROP FILE TO IMPORT\nTexture (.png/.jpg/.bmp) • 3D Model (.obj/.glb/.gltf) • Project (.pbrb) • Palette (.gpl/.hex/.pal)",
                egui::FontId::proportional(15.0),
                pal.accent_bright,
            );
        }

        let _ = self.maybe_run_autosave();
        let desired_title = format!(
            "PBRBuddy — {}{}.pbrb",
            self.project_name,
            if self.dirty_project { "*" } else { "" }
        );
        if self.last_window_title != desired_title {
            self.last_window_title = desired_title.clone();
            ctx.send_viewport_cmd(egui::ViewportCommand::Title(desired_title));
        }
        let cpu_ms = frame_start.elapsed().as_secs_f32() * 1000.0;
        self.perf_stats.record_frame_timing(dt_secs, cpu_ms);
    }
}

impl eframe::App for PbrBuddyApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        #[cfg(windows)]
        win_pointer::try_install_hook();
        self.update_ui(ctx);
    }

    fn on_exit(&mut self, gl: Option<&eframe::glow::Context>) {
        if self.preferences.general.remember_layout {
            self.preferences.general.layout_mode = self.layout_mode;
            self.preferences.general.tools_panel_dock = self.tools_panel_dock;
            self.preferences.general.inspector_panel_dock = self.inspector_panel_dock;
            self.preferences.general.left_dock_width = self.left_dock_width;
            self.preferences.general.right_dock_width = self.right_dock_width;
            self.preferences.general.default_split_ratio = self.split_ratio;
            self.persist_preferences_if_configured();
        }
        self.gl_viewport.destroy(gl);
    }
}

#[cfg_attr(not(test), allow(dead_code))]
fn sanitize_export_asset_name(asset_name: &str) -> String {
    let trimmed = asset_name.trim();
    let mut cleaned = String::with_capacity(trimmed.len());
    for ch in trimmed.chars() {
        if matches!(ch, '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|') || ch.is_control()
        {
            cleaned.push('_');
        } else {
            cleaned.push(ch);
        }
    }
    let cleaned = cleaned.trim_matches('.').trim();
    if cleaned.is_empty() {
        "texture".to_string()
    } else {
        cleaned.to_string()
    }
}

fn solo_label(ch: ChannelId) -> &'static str {
    match ch {
        ChannelId::Final => "1:Final Lit",
        ChannelId::Diffuse => "2:Diffuse",
        ChannelId::Height => "3:Height R16",
        ChannelId::Normal => "4:Normal",
        ChannelId::Roughness => "5:Roughness",
        ChannelId::Metallic => "6:Metallic",
        ChannelId::Ao => "7:AO",
        ChannelId::Emission => "8:Emission",
    }
}

struct PerfSummary {
    hw_accel: bool,
    smoothed_fps: f32,
    backend_text: String,
    fps_text: String,
    pbr_text: String,
    mem_text: String,
    tooltip: String,
}

impl PerfSummary {
    fn fps_color(&self, pal: &ThemePalette) -> Color32 {
        if self.smoothed_fps <= 0.0 {
            pal.text_muted
        } else if self.smoothed_fps >= 50.0 {
            pal.ok
        } else if self.smoothed_fps >= 25.0 {
            pal.accent
        } else {
            pal.danger
        }
    }
}

fn app_perf_summary(app: &PbrBuddyApp) -> PerfSummary {
    let hw_accel = app.uses_hardware_3d_path();
    let backend_text = if hw_accel {
        if app.proxy_maps.is_some() {
            "GL PROXY".to_string()
        } else {
            "GL".to_string()
        }
    } else if app.proxy_maps.is_some() {
        "CPU PROXY".to_string()
    } else {
        "CPU".to_string()
    };

    let smoothed_fps = app.perf_stats.smoothed_fps;
    let fps_text = if smoothed_fps > 0.0 {
        format!("{:.0} FPS ({:.1}ms)", smoothed_fps, app.perf_stats.smoothed_cpu_ms)
    } else {
        format!("-- FPS ({:.1}ms)", app.perf_stats.smoothed_cpu_ms)
    };

    let pbr_text = format!(
        "PBR{}: {:.1}ms",
        if app.perf_stats.last_pbr_partial { "*" } else { "" },
        app.perf_stats.last_pbr_ms
    );

    let mem = app.memory_breakdown();
    let mem_text = format!("MEM {}", format_mem_bytes(mem.total_bytes()));
    let tris: usize = app.meshes.iter().map(|m| m.indices.len() / 3).sum();

    let fps_line = if smoothed_fps > 0.0 {
        format!(
            "{:.1} FPS (frame interval {:.1} ms)",
            smoothed_fps, app.perf_stats.smoothed_frame_ms
        )
    } else {
        "Idle / waiting for active frame delta".to_string()
    };
    let tooltip = format!(
        "Performance Stats\n\
         FPS: {fps_line}\n\
         UI / CPU frame: {:.2} ms (frames: {})\n\
         Last PBR recompute: {:.2} ms ({})\n\
         3D Renderer: {} ({}x{}, {tris} tris)\n\
         Memory: {} total (Layers {}, Maps {}, Undo {})",
        app.perf_stats.smoothed_cpu_ms,
        app.perf_stats.frame_count,
        app.perf_stats.last_pbr_ms,
        if app.perf_stats.last_pbr_partial {
            "partial / proxy"
        } else {
            "full canvas"
        },
        if hw_accel { "OpenGL GPU" } else { "CPU software" },
        app.last_3d_render_size[0],
        app.last_3d_render_size[1],
        format_mem_bytes(mem.total_bytes()),
        format_mem_bytes(mem.layers_bytes),
        format_mem_bytes(mem.maps_bytes),
        format_mem_bytes(mem.undo_bytes),
    );

    PerfSummary {
        hw_accel,
        smoothed_fps,
        backend_text,
        fps_text,
        pbr_text,
        mem_text,
        tooltip,
    }
}

/// Converts an `egui::Key` into PBRBuddy's UI-agnostic `KeyCode`.
pub fn key_from_egui(key: Key) -> Option<KeyCode> {
    Some(match key {
        Key::A => KeyCode::A,
        Key::B => KeyCode::B,
        Key::C => KeyCode::C,
        Key::D => KeyCode::D,
        Key::E => KeyCode::E,
        Key::F => KeyCode::F,
        Key::G => KeyCode::G,
        Key::H => KeyCode::H,
        Key::I => KeyCode::I,
        Key::J => KeyCode::J,
        Key::K => KeyCode::K,
        Key::L => KeyCode::L,
        Key::M => KeyCode::M,
        Key::N => KeyCode::N,
        Key::O => KeyCode::O,
        Key::P => KeyCode::P,
        Key::Q => KeyCode::Q,
        Key::R => KeyCode::R,
        Key::S => KeyCode::S,
        Key::T => KeyCode::T,
        Key::U => KeyCode::U,
        Key::V => KeyCode::V,
        Key::W => KeyCode::W,
        Key::X => KeyCode::X,
        Key::Y => KeyCode::Y,
        Key::Z => KeyCode::Z,
        Key::Num0 => KeyCode::Num0,
        Key::Num1 => KeyCode::Num1,
        Key::Num2 => KeyCode::Num2,
        Key::Num3 => KeyCode::Num3,
        Key::Num4 => KeyCode::Num4,
        Key::Num5 => KeyCode::Num5,
        Key::Num6 => KeyCode::Num6,
        Key::Num7 => KeyCode::Num7,
        Key::Num8 => KeyCode::Num8,
        Key::Num9 => KeyCode::Num9,
        Key::F1 => KeyCode::F1,
        Key::F2 => KeyCode::F2,
        Key::F3 => KeyCode::F3,
        Key::F4 => KeyCode::F4,
        Key::F5 => KeyCode::F5,
        Key::F6 => KeyCode::F6,
        Key::F7 => KeyCode::F7,
        Key::F8 => KeyCode::F8,
        Key::F9 => KeyCode::F9,
        Key::F10 => KeyCode::F10,
        Key::F11 => KeyCode::F11,
        Key::F12 => KeyCode::F12,
        Key::Space => KeyCode::Space,
        Key::Tab => KeyCode::Tab,
        Key::Escape => KeyCode::Escape,
        Key::ArrowUp => KeyCode::Up,
        Key::ArrowDown => KeyCode::Down,
        Key::ArrowLeft => KeyCode::Left,
        Key::ArrowRight => KeyCode::Right,
        Key::OpenBracket => KeyCode::BracketLeft,
        Key::CloseBracket => KeyCode::BracketRight,
        Key::Minus => KeyCode::Minus,
        Key::Equals => KeyCode::Equal,
        _ => return None,
    })
}

fn egui_key_from_code(code: KeyCode) -> Option<Key> {
    Some(match code {
        KeyCode::A => Key::A,
        KeyCode::B => Key::B,
        KeyCode::C => Key::C,
        KeyCode::D => Key::D,
        KeyCode::E => Key::E,
        KeyCode::F => Key::F,
        KeyCode::G => Key::G,
        KeyCode::H => Key::H,
        KeyCode::I => Key::I,
        KeyCode::J => Key::J,
        KeyCode::K => Key::K,
        KeyCode::L => Key::L,
        KeyCode::M => Key::M,
        KeyCode::N => Key::N,
        KeyCode::O => Key::O,
        KeyCode::P => Key::P,
        KeyCode::Q => Key::Q,
        KeyCode::R => Key::R,
        KeyCode::S => Key::S,
        KeyCode::T => Key::T,
        KeyCode::U => Key::U,
        KeyCode::V => Key::V,
        KeyCode::W => Key::W,
        KeyCode::X => Key::X,
        KeyCode::Y => Key::Y,
        KeyCode::Z => Key::Z,
        KeyCode::Num0 => Key::Num0,
        KeyCode::Num1 => Key::Num1,
        KeyCode::Num2 => Key::Num2,
        KeyCode::Num3 => Key::Num3,
        KeyCode::Num4 => Key::Num4,
        KeyCode::Num5 => Key::Num5,
        KeyCode::Num6 => Key::Num6,
        KeyCode::Num7 => Key::Num7,
        KeyCode::Num8 => Key::Num8,
        KeyCode::Num9 => Key::Num9,
        KeyCode::F1 => Key::F1,
        KeyCode::F2 => Key::F2,
        KeyCode::F3 => Key::F3,
        KeyCode::F4 => Key::F4,
        KeyCode::F5 => Key::F5,
        KeyCode::F6 => Key::F6,
        KeyCode::F7 => Key::F7,
        KeyCode::F8 => Key::F8,
        KeyCode::F9 => Key::F9,
        KeyCode::F10 => Key::F10,
        KeyCode::F11 => Key::F11,
        KeyCode::F12 => Key::F12,
        KeyCode::Space => Key::Space,
        KeyCode::Tab => Key::Tab,
        KeyCode::Escape => Key::Escape,
        KeyCode::Up => Key::ArrowUp,
        KeyCode::Down => Key::ArrowDown,
        KeyCode::Left => Key::ArrowLeft,
        KeyCode::Right => Key::ArrowRight,
        KeyCode::BracketLeft => Key::OpenBracket,
        KeyCode::BracketRight => Key::CloseBracket,
        KeyCode::Minus => Key::Minus,
        KeyCode::Equal => Key::Equals,
    })
}

fn menu_button_with_shortcut(
    ui: &mut egui::Ui,
    label: &str,
    shortcut: impl Into<egui::WidgetText>,
) -> egui::Response {
    ui.add(egui::Button::new(label).shortcut_text(shortcut))
}

fn render_dither_channel_checkboxes(
    ui: &mut egui::Ui,
    mask: &mut ChannelMask,
    pal: &ThemePalette,
) -> bool {
    let mut changed = false;
    ui.label(
        egui::RichText::new("Dither Channels:")
            .small()
            .color(pal.text_muted),
    );
    ui.horizontal_wrapped(|ui| {
        changed |= ui.checkbox(&mut mask.diffuse, "Diffuse").changed();
        changed |= ui.checkbox(&mut mask.height, "Height").changed();
        changed |= ui.checkbox(&mut mask.normal, "Normal").changed();
        changed |= ui.checkbox(&mut mask.roughness, "Roughness").changed();
        changed |= ui.checkbox(&mut mask.metallic, "Metallic").changed();
        changed |= ui.checkbox(&mut mask.ao, "AO").changed();
        changed |= ui.checkbox(&mut mask.emission, "Emission").changed();
    });
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{ExportFormat, UiScaleMode};

    #[test]
    fn app_initializes_cleanly_for_test_with_default_state() {
        let mut app = PbrBuddyApp::new_for_test();
        assert_eq!(app.layers.width, 128);
        assert_eq!(app.layers.height, 128);
        assert_eq!(app.layers.layers.len(), 2);
        assert_eq!(app.alphas.len(), 6);
        assert_eq!(app.meshes.len(), 1);
        assert_eq!(app.theme, ThemeId::VguiClassic);
        assert_eq!(app.viewport.solo, ChannelId::Final);
        assert_eq!(app.cached_maps.width, 128);
        assert!(app.uses_hardware_3d_path());
        assert_eq!(app.cpu_3d_rasterize_count(), 0);

        app.set_theme(ThemeId::NeutralDark);
        assert_eq!(app.theme, ThemeId::NeutralDark);

        app.set_solo(ChannelId::Normal);
        assert_eq!(app.viewport.solo, ChannelId::Normal);
        assert!(app.dirty_2d_tex);
        assert!(app.dirty_3d_tex);
    }

    #[test]
    fn key_from_egui_maps_expected_keys() {
        assert_eq!(key_from_egui(Key::A), Some(KeyCode::A));
        assert_eq!(key_from_egui(Key::Z), Some(KeyCode::Z));
        assert_eq!(key_from_egui(Key::Num1), Some(KeyCode::Num1));
        assert_eq!(key_from_egui(Key::Num8), Some(KeyCode::Num8));
        assert_eq!(key_from_egui(Key::F5), Some(KeyCode::F5));
        assert_eq!(key_from_egui(Key::Tab), Some(KeyCode::Tab));
        assert_eq!(key_from_egui(Key::ArrowUp), Some(KeyCode::Up));
        assert_eq!(key_from_egui(Key::OpenBracket), Some(KeyCode::BracketLeft));
        assert_eq!(key_from_egui(Key::CloseBracket), Some(KeyCode::BracketRight));
    }

    #[test]
    fn fly_nav_suppresses_tool_switching_and_requires_exact_modifiers() {
        let mut app = PbrBuddyApp::new_for_test();
        let send_key = |app: &mut PbrBuddyApp,
                        ctx: &egui::Context,
                        key: Key,
                        pressed: bool,
                        modifiers: egui::Modifiers| {
            let mut raw = egui::RawInput::default();
            raw.focused = true;
            raw.modifiers = modifiers;
            raw.events.push(egui::Event::Key {
                key,
                physical_key: None,
                pressed,
                repeat: false,
                modifiers,
            });
            ctx.begin_pass(raw);
            app.handle_global_shortcuts(ctx);
            let _ = ctx.end_pass();
        };

        // In Fly mode, pressing W/A/S/D/Q/E must NOT switch the active 2D tool.
        let ctx_fly = egui::Context::default();
        app.active_tool = BrushTool::PixelHard;
        app.viewport.camera.nav_mode = NavMode::Fly;
        for key in [Key::W, Key::A, Key::S, Key::D, Key::Q, Key::E] {
            send_key(&mut app, &ctx_fly, key, true, egui::Modifiers::NONE);
            send_key(&mut app, &ctx_fly, key, false, egui::Modifiers::NONE);
            assert_eq!(
                app.active_tool,
                BrushTool::PixelHard,
                "Fly mode must suppress tool switch on {key:?}"
            );
        }

        // Holding RMB over 3D viewport also suppresses 2D tool switches.
        let ctx_rmb = egui::Context::default();
        app.viewport.camera.nav_mode = NavMode::Orbit;
        app.rmb_held_3d = true;
        send_key(&mut app, &ctx_rmb, Key::S, true, egui::Modifiers::NONE);
        assert_eq!(app.active_tool, BrushTool::PixelHard);

        // In Orbit mode without RMB held, S switches to Soft brush as normal.
        let ctx_orbit = egui::Context::default();
        app.viewport.camera.nav_mode = NavMode::Orbit;
        app.rmb_held_3d = false;
        send_key(&mut app, &ctx_orbit, Key::S, true, egui::Modifiers::NONE);
        assert_eq!(app.active_tool, BrushTool::Soft);

        // Unrelated modified chord (Ctrl+S) must NOT trigger continuous Fly movement.
        let ctx_ctrl_s = egui::Context::default();
        app.viewport.camera.nav_mode = NavMode::Fly;
        let pos_before = app.viewport.camera.fly_pos;
        send_key(&mut app, &ctx_ctrl_s, Key::S, true, egui::Modifiers::CTRL);
        assert_eq!(app.viewport.camera.fly_pos, pos_before);

        // Rebound modified FlyForward (Ctrl+W) works ONLY when Ctrl is held.
        app.controls.rebind(
            ControlAction::FlyForward,
            KeyBinding::with_mods(KeyCode::W, true, false, false),
        );
        let ctx_w = egui::Context::default();
        send_key(&mut app, &ctx_w, Key::W, true, egui::Modifiers::NONE);
        assert_eq!(app.viewport.camera.fly_pos, pos_before);

        let ctx_ctrl_w = egui::Context::default();
        send_key(&mut app, &ctx_ctrl_w, Key::W, true, egui::Modifiers::CTRL);
        assert_ne!(app.viewport.camera.fly_pos, pos_before);
    }

    #[test]
    fn recompute_maps_preserves_base_overrides_with_retro_filters() {
        use crate::types::BaseChannelOverrides;

        let mut app = PbrBuddyApp::new_for_test();
        let w = 8u32;
        let h = 8u32;
        let count = (w * h) as usize;
        let mut diffuse = Vec::with_capacity(count * 4);
        for i in 0..count {
            diffuse.extend_from_slice(&[((i * 17) % 255) as u8, 120, 90, 255]);
        }

        let mut stack = LayerStack::new_with_base(w, h, "imported_base", diffuse);
        stack.layers[0].base_overrides = Some(BaseChannelOverrides {
            height: None,
            normal: Some([255, 128, 128, 255].repeat(count)),
            orm: Some([64, 200, 230, 255].repeat(count)),
            emission: Some([200, 100, 50, 255].repeat(count)),
        });
        app.layers = stack;
        app.retro_filters.dither_enabled = true;
        app.mark_maps_dirty();
        app.recompute_maps_if_needed();

        assert!((app.cached_maps.normal[0][0] - 1.0).abs() < 0.02);
        assert!((app.cached_maps.ao[0] - (64.0 / 255.0)).abs() < 0.01);
        assert!((app.cached_maps.roughness[0] - (200.0 / 255.0)).abs() < 0.01);
        assert!((app.cached_maps.metallic[0] - (230.0 / 255.0)).abs() < 0.01);
        assert!((app.cached_maps.emission[0][0] - (200.0 / 255.0)).abs() < 0.01);
    }

    #[test]
    fn retro_filters_update_non_diffuse_maps_when_paint_layer_is_empty() {
        let mut app = PbrBuddyApp::new_for_test();
        let base_normal = app.cached_maps.normal.clone();
        app.retro_filters.pixelizer_enabled = true;
        app.retro_filters.pixel_size = 16;
        app.mark_maps_dirty();
        app.recompute_maps_if_needed();
        assert_ne!(app.cached_maps.normal, base_normal);
    }

    #[test]
    fn apply_loaded_project_syncs_theme_seamless_and_primitive_mesh() {
        let mut app = PbrBuddyApp::new_for_test();
        let ctx = egui::Context::default();
        let mut proj = app.build_project_snapshot();
        proj.name = "My Crate.v1".to_string();
        proj.theme = ThemeId::HalflifeAmber;
        proj.channel_params.seamless = false;
        proj.viewport.mesh_primitive = MeshPrimitive::Sphere;
        proj.layers.selected_index = 999;

        app.edit_mask = true;
        app.line_rect_start = Some([1.0, 2.0]);
        app.apply_loaded_project(proj, None, Some(&ctx));
        assert_eq!(app.theme, ThemeId::HalflifeAmber);
        assert!(!app.seamless_paint);
        assert_eq!(app.meshes.len(), 1);
        assert_eq!(app.meshes[0].name, "Sphere");
        assert_eq!(app.export_asset_name, "My_Crate_v1");
        assert!(app.layers.selected_index < app.layers.layers.len());
        assert!(!app.edit_mask);
        assert!(app.line_rect_start.is_none());
    }

    #[test]
    fn sanitize_export_asset_name_handles_blank_and_traversal() {
        assert_eq!(sanitize_export_asset_name("   "), "texture");
        assert_eq!(sanitize_export_asset_name("../bad/name"), "_bad_name");
        assert_eq!(sanitize_export_asset_name("rust_crate"), "rust_crate");
    }

    #[test]
    fn hardware_path_emits_paint_callback_with_zero_cpu_rasterization_and_exact_aspect() {
        let mut app = PbrBuddyApp::new_for_test();
        let ctx = egui::Context::default();

        for (w, h) in [(1600.0, 400.0), (520.0, 900.0), (1360.0, 840.0)] {
            let mut raw = egui::RawInput::default();
            raw.screen_rect = Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(w, h)));
            let shapes = app.render_frame_with_input_for_test(&ctx, raw);

            assert!(app.uses_hardware_3d_path());
            assert_eq!(app.cpu_3d_rasterize_count(), 0);
            let rep = app.last_layout_report();
            assert!(rep.hardware_3d_active);
            assert!(rep.well_3d_rect.width() > 0.0 && rep.well_3d_rect.height() > 0.0);

            let has_cb = shapes.iter().any(|s| match s {
                egui::Shape::Callback(cb) => (cb.rect.width() - rep.well_3d_rect.width()).abs() < 1e-2
                    && (cb.rect.height() - rep.well_3d_rect.height()).abs() < 1e-2,
                _ => false,
            });
            assert!(has_cb, "expected PaintCallback matching well_3d_rect at {w}x{h}");

            let params = app.gl_draw_params();
            let exp_aspect =
                params.metrics.physical_width as f32 / params.metrics.physical_height as f32;
            assert!((params.metrics.aspect_ratio - exp_aspect).abs() < 1e-6);
        }

        // Software fallback increments cpu_3d_rasterize_count when hardware_acceleration == false
        app.preferences.viewport.hardware_acceleration = false;
        let mut raw = egui::RawInput::default();
        raw.screen_rect = Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1000.0, 700.0)));
        let _ = app.render_frame_with_input_for_test(&ctx, raw);
        assert!(!app.uses_hardware_3d_path());
        assert_eq!(app.cpu_3d_rasterize_count(), 1);
    }

    #[test]
    fn responsive_layout_and_manual_ui_scale_stay_bounded_without_clobbering_dock_widths() {
        let mut app = PbrBuddyApp::new_for_test();
        app.left_dock_width = 240.0;
        app.right_dock_width = 360.0;
        app.preferences.general.left_dock_width = 240.0;
        app.preferences.general.right_dock_width = 360.0;

        let ctx = egui::Context::default();

        // Shrink to narrow 640x480 window with OS native_pixels_per_point = 1.25
        let mut raw_narrow = egui::RawInput::default();
        raw_narrow.screen_rect = Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(640.0, 480.0)));
        raw_narrow
            .viewports
            .entry(egui::ViewportId::ROOT)
            .or_default()
            .native_pixels_per_point = Some(1.25);
        let _ = app.render_frame_with_input_for_test(&ctx, raw_narrow);

        {
            let rep = app.last_layout_report();
            assert!((rep.effective_ppp - 1.25).abs() < 1e-3);
            assert!(rep.window_rect.contains_rect(rep.left_dock_rect));
            assert!(rep.window_rect.contains_rect(rep.right_dock_rect));
            assert!(rep.window_rect.contains_rect(rep.center_rect));
            assert!(rep.center_rect.contains_rect(rep.pane_3d_rect));
            assert!(rep.center_rect.contains_rect(rep.pane_2d_rect));
            assert!(!rep.left_dock_rect.intersect(rep.right_dock_rect).is_positive());
            if let Some(tr) = rep.hud_3d_top_rect {
                assert!(rep.well_3d_rect.contains_rect(tr));
            }
            if let Some(br) = rep.hud_3d_bot_rect {
                assert!(rep.well_3d_rect.contains_rect(br));
            }
        }
        // Saved dock widths must NOT be clobbered by temporary narrow-window clamping
        assert!((app.left_dock_width - 240.0).abs() < 1e-3);
        assert!((app.right_dock_width - 360.0).abs() < 1e-3);

        // Expand back to wide 1440x840 and test Manual UI scaling
        let mut prefs = app.preferences.clone();
        prefs.ui.scale_mode = UiScaleMode::Manual;
        prefs.ui.manual_scale = 1.2;
        app.apply_preferences(prefs, Some(&ctx));

        let mut raw_wide = egui::RawInput::default();
        raw_wide.screen_rect = Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1440.0, 840.0)));
        raw_wide
            .viewports
            .entry(egui::ViewportId::ROOT)
            .or_default()
            .native_pixels_per_point = Some(1.25);
        let _ = app.render_frame_with_input_for_test(&ctx, raw_wide);
        // Second frame verifies steady scale and exact logical screen_rect
        let mut raw_wide2 = egui::RawInput::default();
        raw_wide2.screen_rect = Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1440.0, 840.0)));
        raw_wide2
            .viewports
            .entry(egui::ViewportId::ROOT)
            .or_default()
            .native_pixels_per_point = Some(1.25);
        let _ = app.render_frame_with_input_for_test(&ctx, raw_wide2);
        let rep = app.last_layout_report();
        assert!((rep.effective_ppp - (1.25 * 1.2)).abs() < 1e-3);
        assert!(
            (rep.left_dock_rect.width() - 240.0).abs() < 2.0,
            "left_dock_rect={:?}, right_dock_rect={:?}, window_rect={:?}",
            rep.left_dock_rect,
            rep.right_dock_rect,
            rep.window_rect
        );
        assert!(
            (rep.right_dock_rect.width() - 360.0).abs() < 2.0,
            "right_dock_rect={:?}",
            rep.right_dock_rect
        );
    }

    #[test]
    fn preferences_apply_save_load_and_manual_pbr_recompute() {
        let dir = tempfile::tempdir().expect("tempdir");
        let pref_path = dir.path().join("prefs.json");

        let mut app = PbrBuddyApp::new_for_test();
        let ctx = egui::Context::default();
        let mut prefs = Preferences::default();
        prefs.general.auto_recompute_pbr = false;
        prefs.ui.theme = ThemeId::CobaltSlate;
        prefs.ui.neutral_surround = true;
        prefs.viewport.default_fov_deg = 68.0;
        prefs.viewport.default_fly_speed = 11.5;
        prefs.painting.undo_max_steps = 45;
        prefs.export.default_format = ExportFormat::Bmp;
        prefs.export.default_godot_prefix = "res://custom".to_string();

        app.apply_preferences(prefs.clone(), Some(&ctx));
        app.save_preferences_to(&pref_path).expect("save prefs");

        let mut app2 = PbrBuddyApp::new_for_test();
        app2.load_preferences_from(&pref_path, Some(&ctx))
            .expect("load prefs");
        assert_eq!(app2.theme, ThemeId::CobaltSlate);
        assert!(app2.neutral_surround);
        assert!((app2.viewport.camera.fov_deg - 68.0).abs() < 1e-5);
        assert!((app2.viewport.camera.fly_speed - 11.5).abs() < 1e-5);
        assert_eq!(app2.history.max_steps, 45);
        assert_eq!(app2.export_format, ImageExportFormat::Bmp);
        assert_eq!(app2.godot_res_prefix, "res://custom");

        // When auto_recompute_pbr is false, render_frame_for_test leaves dirty_maps = true until recompute_maps_now()
        let v_before = app2.maps_version();
        app2.channel_params.normal_strength = 4.5;
        app2.mark_maps_dirty();
        let _ = app2.render_frame_for_test(&ctx);
        assert!(app2.dirty_maps);
        assert_eq!(app2.maps_version(), v_before);

        app2.recompute_maps_now();
        assert!(!app2.dirty_maps);
        assert_eq!(app2.maps_version(), v_before + 1);
    }

    #[test]
    fn workflow_fixes_alpha_isolation_drag_no_double_stamp_and_edit_mask_reset() {
        let mut app = PbrBuddyApp::new_for_test();

        // 1. Alpha Stamp isolation: PixelHard ignores non-square selected_alpha
        app.selected_alpha = 2; // non-square alpha
        app.active_tool = BrushTool::PixelHard;
        assert!(app.active_brush_alpha(app.active_tool).is_none());
        app.active_tool = BrushTool::AlphaStamp;
        assert!(app.active_brush_alpha(app.active_tool).is_some());

        // 2. Stationary drag does not double-stamp low-opacity Soft brush
        app.active_tool = BrushTool::Soft;
        app.brush_size = 5.0;
        app.brush_opacity = 0.25;
        app.handle_2d_press(32.0, 32.0, 1.0);
        let alpha_after_press = {
            let l = &app.layers.layers[app.layers.selected_index];
            l.rgba[(32 * app.layers.width as usize + 32) * 4 + 3]
        };
        assert!(alpha_after_press > 0);
        app.handle_2d_drag(32.0, 32.0, 1.0);
        app.handle_2d_drag(32.0, 32.0, 1.0);
        let alpha_after_stationary = {
            let l = &app.layers.layers[app.layers.selected_index];
            l.rgba[(32 * app.layers.width as usize + 32) * 4 + 3]
        };
        assert_eq!(alpha_after_press, alpha_after_stationary);
        app.handle_2d_release(1.0);

        // 3. Stale edit_mask resets on Undo when mask disappears
        let idx = app.layers.selected_index;
        app.history.push_snapshot(&app.layers);
        app.layers.add_mask(idx, 255);
        app.edit_mask = true;
        app.undo();
        assert!(!app.edit_mask);

        // 4. Line/Rect pressure preserved across release
        app.active_tool = BrushTool::Line;
        app.handle_2d_press(10.0, 10.0, 0.35);
        app.handle_2d_drag(20.0, 10.0, 0.35);
        assert!((app.line_rect_pressure - 0.35).abs() < 1e-6);
        app.handle_2d_release(1.0); // simulated WM_POINTERUP reset to 1.0
        assert!(!app.layers.layers[app.layers.selected_index].rgba.iter().all(|&b| b == 0));

        // 5. High tablet smoothing (0.90) does not stall on 1px drag
        app.active_tool = BrushTool::PixelHard;
        app.brush_size = 1.0;
        app.brush_opacity = 1.0;
        app.tablet.smoothing = 0.90;
        app.handle_2d_press(50.0, 50.0, 1.0);
        for _ in 0..30 {
            app.handle_2d_drag(51.0, 50.0, 1.0);
        }
        app.handle_2d_release(1.0);
        let p_idx = app.layers.selected_index;
        let alpha_51_50 = app.layers.layers[p_idx].rgba[(50 * app.layers.width as usize + 51) * 4 + 3];
        assert_eq!(alpha_51_50, 255);
    }

    #[test]
    fn remembered_layout_and_theme_persist_via_configured_path() {
        use eframe::App as _;

        let dir = tempfile::tempdir().expect("tempdir");
        let pref_path = dir.path().join("prefs.json");

        let mut app = PbrBuddyApp::new_for_test();
        app.set_preferences_path_for_test(Some(pref_path.clone()));
        app.set_theme(ThemeId::CobaltSlate);
        app.set_layout_mode(WorkspaceLayoutMode::SplitVertical);

        let loaded = Preferences::load_from_file(&pref_path).expect("load persisted prefs");
        assert_eq!(loaded.ui.theme, ThemeId::CobaltSlate);
        assert_eq!(loaded.general.layout_mode, WorkspaceLayoutMode::SplitVertical);

        // on_exit persists current layout when remember_layout == true
        app.left_dock_width = 275.0;
        app.right_dock_width = 395.0;
        app.split_ratio = 0.61;
        app.on_exit(None);

        let loaded2 = Preferences::load_from_file(&pref_path).expect("load on_exit prefs");
        assert!((loaded2.general.left_dock_width - 275.0).abs() < 1e-3);
        assert!((loaded2.general.right_dock_width - 395.0).abs() < 1e-3);
        assert!((loaded2.general.default_split_ratio - 0.61).abs() < 1e-3);

        // When remember_layout == false, on_exit and set_layout_mode do NOT overwrite stored layout
        app.preferences.general.remember_layout = false;
        app.save_preferences_to(&pref_path).expect("save with remember_layout=false");
        app.set_layout_mode(WorkspaceLayoutMode::Viewport2DOnly);
        app.left_dock_width = 180.0;
        app.on_exit(None);
        let loaded3 = Preferences::load_from_file(&pref_path).expect("load after remember=false");
        assert_eq!(loaded3.general.layout_mode, WorkspaceLayoutMode::SplitVertical);
        assert!((loaded3.general.left_dock_width - 275.0).abs() < 1e-3);
    }

    #[test]
    fn ultra_narrow_window_320x240_and_520x380_docks_stay_contained() {
        let ctx = egui::Context::default();
        for (w, h) in [(520.0, 380.0), (380.0, 1400.0), (320.0, 240.0)] {
            let mut app = PbrBuddyApp::new_for_test();
            for _ in 0..3 {
                let mut raw = egui::RawInput::default();
                raw.screen_rect = Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(w, h)));
                raw.focused = true;
                let _ = app.render_frame_with_input_for_test(&ctx, raw);
            }
            let rep = app.last_layout_report();
            let eps = 0.5;
            assert!(
                rep.left_dock_rect.min.x >= rep.window_rect.min.x - eps
                    && rep.left_dock_rect.min.y >= rep.window_rect.min.y - eps
                    && rep.left_dock_rect.max.x <= rep.window_rect.max.x + eps
                    && rep.left_dock_rect.max.y <= rep.window_rect.max.y + eps,
                "at {w}x{h} left_dock_rect {:?} escaped window_rect {:?}",
                rep.left_dock_rect,
                rep.window_rect
            );
            assert!(
                rep.right_dock_rect.min.x >= rep.window_rect.min.x - eps
                    && rep.right_dock_rect.min.y >= rep.window_rect.min.y - eps
                    && rep.right_dock_rect.max.x <= rep.window_rect.max.x + eps
                    && rep.right_dock_rect.max.y <= rep.window_rect.max.y + eps,
                "at {w}x{h} right_dock_rect {:?} escaped window_rect {:?}",
                rep.right_dock_rect,
                rep.window_rect
            );
            assert!(
                rep.center_rect.min.x >= rep.window_rect.min.x - eps
                    && rep.center_rect.max.x <= rep.window_rect.max.x + eps
                    && rep.center_rect.min.y >= rep.window_rect.min.y - eps
                    && rep.center_rect.max.y <= rep.window_rect.max.y + eps,
                "at {w}x{h} center_rect {:?} escaped window_rect {:?}",
                rep.center_rect,
                rep.window_rect
            );
        }
    }

    #[test]
    fn focus_viewport_f_recenters_active_or_both_viewports() {
        let ctx = egui::Context::default();
        let mut app = PbrBuddyApp::new_for_test();
        for _ in 0..2 {
            let mut raw = egui::RawInput::default();
            raw.screen_rect = Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1360.0, 840.0)));
            raw.focused = true;
            let _ = app.render_frame_with_input_for_test(&ctx, raw);
        }
        let rep = app.last_layout_report().clone();
        assert!(rep.well_3d_rect.width() > 20.0);
        assert!(rep.well_2d_rect.width() > 20.0);

        // 1. Hovering 2D well resets 2D pan/zoom without altering panned 3D camera
        app.zoom_2d = 3.5;
        app.pan_2d = [42.0, -28.0];
        app.viewport.camera.target = crate::math::Vec3::new(9.0, -4.0, 3.0);
        app.viewport.camera.orbit_distance = 18.0;

        let mut raw_2d = egui::RawInput::default();
        raw_2d.screen_rect = Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1360.0, 840.0)));
        raw_2d.focused = true;
        raw_2d.events.push(egui::Event::PointerMoved(rep.well_2d_rect.center()));
        raw_2d.events.push(egui::Event::Key {
            key: Key::F,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        });
        let _ = app.render_frame_with_input_for_test(&ctx, raw_2d);
        assert!((app.zoom_2d - 1.0).abs() < 1e-5);
        assert_eq!(app.pan_2d, [0.0, 0.0]);
        assert!((app.viewport.camera.orbit_distance - 18.0).abs() < 1e-4);

        // Release Key::F so the next press isn't treated as a held repeat
        let mut raw_rel = egui::RawInput::default();
        raw_rel.screen_rect = Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1360.0, 840.0)));
        raw_rel.focused = true;
        raw_rel.events.push(egui::Event::Key {
            key: Key::F,
            physical_key: None,
            pressed: false,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        });
        let _ = app.render_frame_with_input_for_test(&ctx, raw_rel);

        // 2. Hovering 3D well frames 3D mesh without altering 2D pan/zoom
        app.zoom_2d = 2.25;
        app.pan_2d = [15.0, -10.0];
        let mut raw_3d = egui::RawInput::default();
        raw_3d.screen_rect = Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1360.0, 840.0)));
        raw_3d.focused = true;
        raw_3d.events.push(egui::Event::PointerMoved(rep.well_3d_rect.center()));
        raw_3d.events.push(egui::Event::Key {
            key: Key::F,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        });
        let _ = app.render_frame_with_input_for_test(&ctx, raw_3d);
        assert!((app.zoom_2d - 2.25).abs() < 1e-5);
        assert_eq!(app.pan_2d, [15.0, -10.0]);
        assert!(app.viewport.camera.orbit_distance < 10.0);
        assert!(app.viewport.camera.target.length() < 0.1);

        // 3. Pointer outside both wells recenters both 3D and 2D
        app.viewport.camera.target = crate::math::Vec3::new(5.0, 5.0, 5.0);
        app.recenter_viewport(None);
        assert!((app.zoom_2d - 1.0).abs() < 1e-5);
        assert_eq!(app.pan_2d, [0.0, 0.0]);
        assert!(app.viewport.camera.target.length() < 0.1);
    }

    #[test]
    fn substance_brush_shortcuts_and_shift_straight_line_work() {
        let ctx = egui::Context::default();
        let mut app = PbrBuddyApp::new_for_test();
        let send_key = |app: &mut PbrBuddyApp,
                        ctx: &egui::Context,
                        key: Key,
                        pressed: bool,
                        modifiers: egui::Modifiers| {
            let mut raw = egui::RawInput::default();
            raw.focused = true;
            raw.modifiers = modifiers;
            raw.events.push(egui::Event::Key {
                key,
                physical_key: None,
                pressed,
                repeat: false,
                modifiers,
            });
            let _ = ctx.run(raw, |c| {
                app.handle_global_shortcuts(c);
            });
        };
        app.brush_opacity = 0.5;
        app.brush_options.hardness = 0.5;
        app.brush_options.alpha_rotation_deg = 170.0;
        app.brush_options.symmetry_x = false;

        // Ctrl+] / Ctrl+[ -> Flow/Opacity
        send_key(&mut app, &ctx, Key::CloseBracket, true, egui::Modifiers::CTRL);
        assert!((app.brush_opacity - 0.6).abs() < 1e-4);
        send_key(&mut app, &ctx, Key::OpenBracket, true, egui::Modifiers::CTRL);
        assert!((app.brush_opacity - 0.5).abs() < 1e-4);

        // Shift+] / Shift+[ -> Hardness
        send_key(&mut app, &ctx, Key::CloseBracket, true, egui::Modifiers::SHIFT);
        assert!((app.brush_options.hardness - 0.6).abs() < 1e-4);
        send_key(&mut app, &ctx, Key::OpenBracket, true, egui::Modifiers::SHIFT);
        assert!((app.brush_options.hardness - 0.5).abs() < 1e-4);

        // Alt+] wraps 170 -> -175, Alt+[ wraps back to 170
        send_key(&mut app, &ctx, Key::CloseBracket, true, egui::Modifiers::ALT);
        assert!((app.brush_options.alpha_rotation_deg - (-175.0)).abs() < 1e-4);
        send_key(&mut app, &ctx, Key::OpenBracket, true, egui::Modifiers::ALT);
        assert!((app.brush_options.alpha_rotation_deg - 170.0).abs() < 1e-4);

        // V -> Toggle Symmetry X; P -> QuickColorPick; O/J/K -> Ellipse/Smudge/Gradient
        send_key(&mut app, &ctx, Key::V, true, egui::Modifiers::NONE);
        assert!(app.brush_options.symmetry_x);
        app.brush_options.symmetry_x = false;
        send_key(&mut app, &ctx, Key::P, true, egui::Modifiers::NONE);
        assert_eq!(app.active_tool, BrushTool::Eyedropper);
        send_key(&mut app, &ctx, Key::O, true, egui::Modifiers::NONE);
        assert_eq!(app.active_tool, BrushTool::Ellipse);
        send_key(&mut app, &ctx, Key::J, true, egui::Modifiers::NONE);
        assert_eq!(app.active_tool, BrushTool::Smudge);
        send_key(&mut app, &ctx, Key::K, true, egui::Modifiers::NONE);
        assert_eq!(app.active_tool, BrushTool::Gradient);

        // Substance drag math helpers
        let mut sz = 10.0;
        let mut hard = 0.5;
        apply_substance_size_hardness_drag(&mut sz, &mut hard, 50.0, -50.0);
        assert!(sz > 10.0 && hard > 0.5);

        let mut op = 0.5;
        let mut ang = 175.0;
        apply_substance_opacity_angle_drag(&mut op, &mut ang, 50.0, -30.0);
        assert!(op > 0.5 && ang < 0.0);

        // Shift+Click straight line connects previous dab to target
        app.active_tool = BrushTool::PixelHard;
        app.brush_size = 1.0;
        app.brush_opacity = 1.0;
        app.handle_2d_press(10.0, 20.0, 1.0);
        app.handle_2d_release(1.0);
        assert!(app.paint_straight_line_from_last(30.0, 20.0, 1.0));
        let p_idx = app.layers.selected_index;
        let mid_alpha = app.layers.layers[p_idx].rgba[(20 * app.layers.width as usize + 20) * 4 + 3];
        assert_eq!(mid_alpha, 255);
    }

    #[test]
    fn f11_fullscreen_and_startup_pbrb_open_work() {
        let ctx = egui::Context::default();
        let mut app = PbrBuddyApp::new_for_test();
        assert!(!app.is_fullscreen);

        let mut raw = egui::RawInput::default();
        raw.focused = true;
        raw.events.push(egui::Event::Key {
            key: Key::F11,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        });
        let _ = ctx.run(raw, |c| app.handle_global_shortcuts(c));
        assert!(app.is_fullscreen);

        let mut raw2 = egui::RawInput::default();
        raw2.focused = true;
        raw2.events.push(egui::Event::Key {
            key: Key::F11,
            physical_key: None,
            pressed: false,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        });
        let _ = ctx.run(raw2, |c| app.handle_global_shortcuts(c));
        let mut raw3 = egui::RawInput::default();
        raw3.focused = true;
        raw3.events.push(egui::Event::Key {
            key: Key::F11,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        });
        let _ = ctx.run(raw3, |c| app.handle_global_shortcuts(c));
        assert!(!app.is_fullscreen);

        // Startup .pbrb path opens project cleanly
        let dir = tempfile::tempdir().expect("tempdir");
        let pbrb_path = dir.path().join("startup_test.pbrb");
        let mut snap = app.build_project_snapshot();
        snap.name = "Startup Loaded".to_string();
        save_project(&pbrb_path, &snap).expect("save startup pbrb");

        let mut app2 = PbrBuddyApp::new_for_test();
        app2.open_startup_path(&pbrb_path, Some(&ctx));
        assert_eq!(app2.project_name, "Startup Loaded");
        assert_eq!(app2.project_path.as_deref(), Some(pbrb_path.as_path()));
    }

    #[test]
    fn resolve_autosave_dir_falls_back_to_linux_home_local_share() {
        let exe = Path::new("/usr/bin");
        assert_eq!(
            PbrBuddyApp::resolve_autosave_dir(
                None,
                None,
                Some(std::ffi::OsStr::new("/home/artist")),
                Some(exe),
            ),
            PathBuf::from("/home/artist")
                .join(".local")
                .join("share")
                .join("PBRBuddy")
                .join("autosave")
        );
        assert_eq!(
            PbrBuddyApp::resolve_autosave_dir(
                None,
                Some(std::ffi::OsStr::new("/mnt/xdg-data")),
                Some(std::ffi::OsStr::new("/home/artist")),
                Some(exe),
            ),
            PathBuf::from("/mnt/xdg-data")
                .join("PBRBuddy")
                .join("autosave")
        );
    }

    #[test]
    fn dither_palette_can_select_any_library_palette_and_live_syncs() {
        let mut app = PbrBuddyApp::new_for_test();
        let custom_id = app.palette_library.create_palette(
            "Cyber Duo",
            vec!["modern".to_string()],
            vec![[10, 20, 30], [230, 240, 120]],
        );
        // Active paint palette stays untouched while ditherer picks the custom library palette
        let orig_active_id = app.palette_library.active_palette_id.clone();
        assert_ne!(orig_active_id, custom_id);

        app.retro_filters.dither_enabled = true;
        app.retro_filters.dither_mode = DitherMode::None;
        app.extended_filters.use_active_palette_for_dither = false;
        app.extended_filters.dither_palette_id = Some(custom_id.clone());
        app.sync_dither_palette_from_library();

        assert_eq!(
            app.retro_filters.palette,
            PalettePreset::Custom(vec![[10, 20, 30], [230, 240, 120]])
        );
        app.recompute_maps_now();
        for px in app.cached_maps.diffuse.chunks_exact(4) {
            let rgb = [px[0], px[1], px[2]];
            assert!(
                rgb == [10, 20, 30] || rgb == [230, 240, 120],
                "unexpected dither color {rgb:?}"
            );
        }

        // Editing a swatch in the selected library palette live-updates global dither output
        assert!(app.palette_library.set_color(&custom_id, 0, [50, 60, 70]));
        app.sync_dither_palette_from_library();
        app.recompute_maps_now();
        for px in app.cached_maps.diffuse.chunks_exact(4) {
            let rgb = [px[0], px[1], px[2]];
            assert!(
                rgb == [50, 60, 70] || rgb == [230, 240, 120],
                "expected updated library swatch, got {rgb:?}"
            );
        }

        // Round-trip via .pbrb preserves dither_palette_id
        let dir = tempfile::tempdir().expect("tempdir");
        let pbrb_path = dir.path().join("dither_lib.pbrb");
        let snap = app.build_project_snapshot();
        assert_eq!(snap.extended_filters.dither_palette_id, Some(custom_id.clone()));
        save_project(&pbrb_path, &snap).expect("save pbrb");

        let mut app2 = PbrBuddyApp::new_for_test();
        app2.load_project_from_path(&pbrb_path, None)
            .expect("load pbrb");
        assert_eq!(app2.extended_filters.dither_palette_id, Some(custom_id.clone()));
        assert_eq!(
            app2.retro_filters.palette,
            PalettePreset::Custom(vec![[50, 60, 70], [230, 240, 120]])
        );

        // Deleting referenced palette falls back cleanly
        assert!(app2.palette_library.delete_palette(&custom_id));
        app2.sync_dither_palette_from_library();
        assert_eq!(app2.extended_filters.dither_palette_id, None);
        assert_eq!(app2.retro_filters.palette, PalettePreset::Hl1);
    }

    #[test]
    fn recent_colors_dedupes_caps_at_8_and_dropped_file_routing_works() {
        let mut app = PbrBuddyApp::new_for_test();
        for i in 0u8..12 {
            app.set_fg_color([i * 15, i * 10, i * 5, 255]);
        }
        assert_eq!(app.recent_colors.len(), 8);
        assert_eq!(app.recent_colors[0], [11 * 15, 11 * 10, 11 * 5, 255]);

        // Re-selecting an older color moves it to front without duplicating
        let moved = app.recent_colors[4];
        app.set_fg_color(moved);
        assert_eq!(app.recent_colors.len(), 8);
        assert_eq!(app.recent_colors[0], moved);

        // Dropped .hex palette imports and selects cleanly
        let dir = tempfile::tempdir().expect("tempdir");
        let hex_path = dir.path().join("dropped_test.hex");
        std::fs::write(&hex_path, "112233\n445566\nAABBCC\n").expect("write hex");
        app.import_dropped_path(&hex_path, None)
            .expect("import dropped hex");
        assert_eq!(app.palette_library.active_palette().name, "dropped_test");
        assert_eq!(
            app.palette_library.active_palette().colors,
            vec![[0x11, 0x22, 0x33], [0x44, 0x55, 0x66], [0xAA, 0xBB, 0xCC]]
        );

        // Dropped .png image imports as base layer
        let img = image::RgbaImage::from_pixel(16, 16, image::Rgba([90, 140, 200, 255]));
        let png_path = dir.path().join("dropped_tex.png");
        img.save(&png_path).expect("save png");
        app.import_dropped_path(&png_path, None)
            .expect("import dropped png");
        assert_eq!(app.layers.width, 16);
        assert_eq!(app.layers.height, 16);

        // Dirty project guard blocks immediate wipe on New Project
        app.dirty_project = true;
        app.request_new_project_with_guard();
        assert_eq!(
            app.pending_discard_action,
            Some(PendingDiscardAction::NewProject)
        );
        assert_eq!(app.layers.width, 16);
    }

    #[test]
    fn perf_stats_smoothing_idle_guard_memory_and_status_bar_render() {
        let mut stats = PerfStats::default();
        stats.record_frame_timing(None, 2.5);
        assert_eq!(stats.frame_count, 1);
        assert_eq!(stats.smoothed_fps, 0.0);
        assert!((stats.smoothed_cpu_ms - 2.5).abs() < 1e-4);

        for _ in 0..24 {
            stats.record_frame_timing(Some(1.0 / 60.0), 2.0);
        }
        assert!(
            (stats.smoothed_fps - 60.0).abs() < 1.0,
            "expected smoothed_fps ~60, got {}",
            stats.smoothed_fps
        );
        assert!(
            (stats.smoothed_frame_ms - 16.6667).abs() < 0.5,
            "expected smoothed_frame_ms ~16.67, got {}",
            stats.smoothed_frame_ms
        );

        // Idle gap (>= 0.25s) and non-finite/negative inputs must not ruin FPS
        let prev_fps = stats.smoothed_fps;
        stats.record_frame_timing(Some(3.5), 1.0);
        assert_eq!(stats.smoothed_fps, prev_fps);
        stats.record_frame_timing(Some(f32::NAN), f32::NAN);
        stats.record_frame_timing(Some(-1.0), -2.0);
        assert!(stats.smoothed_fps.is_finite());
        assert!(stats.smoothed_cpu_ms.is_finite());
        assert_eq!(stats.smoothed_fps, prev_fps);

        stats.record_pbr_ms(4.25, true);
        assert!((stats.last_pbr_ms - 4.25).abs() < 1e-4);
        assert!(stats.last_pbr_partial);
        stats.record_pbr_ms(f32::NAN, false);
        assert!((stats.last_pbr_ms - 4.25).abs() < 1e-4);

        assert_eq!(format_mem_bytes(512), "512B");
        assert_eq!(format_mem_bytes(2048), "2KB");
        assert_eq!(format_mem_bytes(5 * 1024 * 1024), "5.0MB");

        let mut app = PbrBuddyApp::new_for_test();
        assert!(app.memory_breakdown().total_bytes() > 0);
        app.recompute_maps_now();
        assert!(app.perf_stats.last_pbr_ms >= 0.0);

        let ctx = egui::Context::default();
        for (w, h) in [(1280.0, 720.0), (520.0, 380.0)] {
            let mut app_win = PbrBuddyApp::new_for_test();
            for _ in 0..3 {
                let mut raw = egui::RawInput::default();
                raw.screen_rect = Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(w, h)));
                raw.focused = true;
                let _ = app_win.render_frame_with_input_for_test(&ctx, raw);
            }
            assert!(
                app_win.perf_stats.frame_count >= 3
                    && app_win.perf_stats.smoothed_cpu_ms.is_finite()
            );
            let rep = app_win.last_layout_report();
            let eps = 0.5;
            assert!(
                rep.center_rect.min.x >= rep.window_rect.min.x - eps
                    && rep.center_rect.max.x <= rep.window_rect.max.x + eps
                    && rep.center_rect.min.y >= rep.window_rect.min.y - eps
                    && rep.center_rect.max.y <= rep.window_rect.max.y + eps,
                "at {w}x{h} center_rect {:?} escaped window_rect {:?}",
                rep.center_rect,
                rep.window_rect
            );
        }
    }

    #[test]
    fn side_panels_dock_modes_swap_float_hide_and_resize_persist() {
        let mut app = PbrBuddyApp::new_for_test();
        assert_eq!(app.tools_panel_dock, PanelDockMode::DockLeft);
        assert_eq!(app.inspector_panel_dock, PanelDockMode::DockRight);

        let ctx = egui::Context::default();
        let step = |app: &mut PbrBuddyApp| {
            for _ in 0..2 {
                let mut raw = egui::RawInput::default();
                raw.screen_rect = Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0)));
                raw.focused = true;
                let _ = app.render_frame_with_input_for_test(&ctx, raw);
            }
        };

        step(&mut app);
        let docked_center_w = app.last_layout_report().center_rect.width();

        // Floating both panels expands center viewport and renders cleanly
        app.set_tools_panel_dock(PanelDockMode::Floating);
        app.set_inspector_panel_dock(PanelDockMode::Floating);
        step(&mut app);
        assert!(app.last_layout_report().center_rect.width() > docked_center_w + 200.0);

        // Swapping and hiding works cleanly
        app.set_tools_panel_dock(PanelDockMode::DockLeft);
        app.set_inspector_panel_dock(PanelDockMode::DockRight);
        app.swap_side_panels();
        assert_eq!(app.tools_panel_dock, PanelDockMode::DockRight);
        assert_eq!(app.inspector_panel_dock, PanelDockMode::DockLeft);
        step(&mut app);

        app.set_tools_panel_dock(PanelDockMode::Hidden);
        app.set_inspector_panel_dock(PanelDockMode::Hidden);
        step(&mut app);
        assert!(app.last_layout_report().center_rect.width() > docked_center_w + 200.0);

        app.reset_dock_layout();
        assert_eq!(app.tools_panel_dock, PanelDockMode::DockLeft);
        assert_eq!(app.inspector_panel_dock, PanelDockMode::DockRight);
        assert!((app.left_dock_width - 220.0).abs() < 1e-3);
        assert!((app.right_dock_width - 336.0).abs() < 1e-3);

        // Preferences serialization round-trip & legacy fallback
        let json = serde_json::to_string(&app.preferences.general).unwrap();
        let parsed: crate::preferences::GeneralPreferences = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed.tools_panel_dock, PanelDockMode::DockLeft);
        assert_eq!(parsed.inspector_panel_dock, PanelDockMode::DockRight);

        let legacy_json = r#"{"default_canvas_size":[128,128]}"#;
        let legacy: crate::preferences::GeneralPreferences =
            serde_json::from_str(legacy_json).unwrap();
        assert_eq!(legacy.tools_panel_dock, PanelDockMode::DockLeft);
        assert_eq!(legacy.inspector_panel_dock, PanelDockMode::DockRight);
    }

    #[test]
    fn dither_channels_mask_restricts_dither_to_checked_channels() {
        let mut app = PbrBuddyApp::new_for_test();
        app.retro_filters.dither_enabled = false;
        app.mark_maps_dirty();
        app.recompute_maps_if_needed();
        let base_maps = app.cached_maps.clone();

        app.retro_filters.dither_enabled = true;
        app.retro_filters.palette = PalettePreset::GameBoy;
        app.retro_filters.dither_mode = DitherMode::Bayer4x4;
        app.retro_filters.dither_channels = ChannelMask::diffuse_only();
        app.mark_maps_dirty();
        app.recompute_maps_if_needed();

        assert_ne!(
            app.cached_maps.diffuse, base_maps.diffuse,
            "Diffuse should be dithered when Diffuse is checked"
        );
        assert_eq!(
            app.cached_maps.height_map, base_maps.height_map,
            "Height should remain undithered when Height is unchecked"
        );
        assert_eq!(
            app.cached_maps.normal, base_maps.normal,
            "Normal should remain undithered when Normal is unchecked"
        );
        assert_eq!(
            app.cached_maps.roughness, base_maps.roughness,
            "Roughness should remain undithered when Roughness is unchecked"
        );
    }

    #[test]
    fn guided_tour_walks_every_step_and_all_targets_resolve() {
        use crate::ui_tour::{TourState, TOUR_STEPS};
        let mut app = PbrBuddyApp::new_for_test();
        let ctx = egui::Context::default();
        let frame = |app: &mut PbrBuddyApp, ctx: &egui::Context| {
            let mut raw = egui::RawInput::default();
            raw.screen_rect = Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1360.0, 840.0)));
            raw.focused = true;
            let _ = app.render_frame_with_input_for_test(ctx, raw);
        };
        // Warm-up so the layout report and panel rects exist.
        frame(&mut app, &ctx);
        frame(&mut app, &ctx);

        app.start_tour();
        assert!(app.tour.active);
        for step_idx in 0..TourState::step_count() {
            assert_eq!(app.tour.step, step_idx);
            // Two frames: first applies the inspector-tab action, second renders its contents.
            frame(&mut app, &ctx);
            frame(&mut app, &ctx);
            let step = &TOUR_STEPS[step_idx];
            if step.target != crate::ui_tour::TourTarget::None {
                assert!(
                    app.tour_rects.get(step.target).is_some(),
                    "step {step_idx} ('{}') target {:?} has no on-screen rect",
                    step.title,
                    step.target
                );
            }
            // Tour keys must not leak to the app (e.g. Space/Enter/arrows must not switch tools).
            let tool_before = app.active_tool;
            app.tour.next();
            assert_eq!(app.active_tool, tool_before);
            if !app.tour.active {
                assert_eq!(step_idx + 1, TourState::step_count());
            }
        }
        assert!(!app.tour.active);
        // Inactive tour renders nothing and shortcuts work again.
        frame(&mut app, &ctx);
    }

    #[test]
    fn tour_blocks_global_shortcuts_while_active() {
        let mut app = PbrBuddyApp::new_for_test();
        let ctx = egui::Context::default();
        app.active_tool = BrushTool::PixelHard;
        app.start_tour();
        let mut raw = egui::RawInput::default();
        raw.focused = true;
        raw.events.push(egui::Event::Key {
            key: Key::S,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        });
        ctx.begin_pass(raw);
        app.handle_global_shortcuts(&ctx);
        let _ = ctx.end_pass();
        assert_eq!(app.active_tool, BrushTool::PixelHard);
        app.tour.finish();
    }

    #[test]
    fn ctrl_s_and_ctrl_shift_s_shortcuts_save_and_save_as() {
        let mut app = PbrBuddyApp::new_for_test();
        app.dialog_runner = crate::ui_export::DialogRunner::new_dry_run();
        let send_ctrl_s = |app: &mut PbrBuddyApp, shift: bool| {
            let ctx = egui::Context::default();
            let mut raw = egui::RawInput::default();
            let modifiers = egui::Modifiers {
                ctrl: true,
                shift,
                ..Default::default()
            };
            raw.focused = true;
            raw.modifiers = modifiers;
            raw.events.push(egui::Event::Key {
                key: Key::S,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers,
            });
            ctx.begin_pass(raw);
            app.handle_global_shortcuts(&ctx);
            let _ = ctx.end_pass();
        };

        // Without an existing project_path, Ctrl+S prompts Save As.
        send_ctrl_s(&mut app, false);
        let reqs = app.dialog_runner.take_recorded_requests();
        assert_eq!(reqs.len(), 1);
        assert_eq!(reqs[0].purpose, DialogPurpose::SaveProjectAs);

        // With an existing project_path, Ctrl+S saves directly without spawning a dialog,
        // while Ctrl+Shift+S always opens Save As.
        let tmp = tempfile::tempdir().unwrap();
        let save_path = tmp.path().join("shortcut_test.pbrb");
        app.project_path = Some(save_path.clone());

        send_ctrl_s(&mut app, false);
        assert!(app.dialog_runner.take_recorded_requests().is_empty());
        assert!(save_path.is_file(), "Ctrl+S must save project to project_path");

        send_ctrl_s(&mut app, true);
        let reqs_as = app.dialog_runner.take_recorded_requests();
        assert_eq!(reqs_as.len(), 1);
        assert_eq!(reqs_as[0].purpose, DialogPurpose::SaveProjectAs);
    }

    #[test]
    fn hub_create_project_and_render_smoke() {
        let mut app = PbrBuddyApp::new_for_test();
        let ctx = egui::Context::default();
        app.hub_ui.open = true;

        // Render a frame with Hub open (exercises both top-bar Load Base and Splash Hub modal).
        let _ = app.render_frame_for_test(&ctx);

        app.create_project_from_hub(
            "stone_bricks".to_string(),
            64,
            crate::ui_hub::HubStarterTemplate::BrickTile,
        );
        assert!(!app.hub_ui.open);
        assert_eq!(app.project_name, "stone_bricks");
        assert_eq!(app.layers.width, 64);
        assert_eq!(app.layers.height, 64);
        assert_eq!(app.layers.layers[0].name, "brick_base.png");
        assert_eq!(
            app.layers.composite(&app.channel_params).diffuse.len(),
            64 * 64 * 4
        );

        // Render a frame after closing Hub (verifies Load Base + Tour overlay paths).
        let _ = app.render_frame_for_test(&ctx);
    }

    #[test]
    fn procedural_generator_and_contextual_f1_docs_work() {
        let mut app = PbrBuddyApp::new_for_test();
        let ctx = egui::Context::default();

        // 1. Procedural generator modal + apply creates a Base layer with Height/ORM overrides
        app.show_generator_modal = true;
        app.generator_opts.pattern = crate::generators::ProceduralPattern::VoronoiStone;
        app.generator_as_base_layer = true;
        let _ = app.render_frame_for_test(&ctx);

        let before = app.layers.layers.len();
        app.apply_procedural_generator();
        assert_eq!(app.layers.layers.len(), before + 1);
        let gen_layer = app.layers.selected_layer().unwrap();
        assert_eq!(gen_layer.kind, LayerKind::Base);
        let ov = gen_layer.base_overrides.as_ref().expect("procedural base overrides");
        assert!(ov.height.is_some());
        assert!(ov.orm.is_some());

        // 2. Contextual F1 opens hovered doc entry directly
        app.help_ui.hovered_doc_id_this_frame = Some("channel_neural_onnx");
        let mut raw = egui::RawInput::default();
        raw.focused = true;
        raw.events.push(egui::Event::Key {
            key: Key::F1,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        });
        ctx.begin_pass(raw);
        app.handle_global_shortcuts(&ctx);
        let _ = ctx.end_pass();
        assert!(app.show_overview_modal);
        assert_eq!(app.help_ui.active_doc_id, "channel_neural_onnx");

        // Render a frame with Godot-style Doc Browser open
        let _ = app.render_frame_for_test(&ctx);
    }

    #[test]
    fn height_normal_algorithms_and_neural_runtime_wiring_work() {
        let mut app = PbrBuddyApp::new_for_test();
        let tmp = tempfile::tempdir().unwrap();
        app.neural_runtime =
            crate::neural::NeuralRuntime::with_search_dirs_only(vec![tmp.path().to_path_buf()]);

        app.pbr_options.height_algorithm = crate::types::HeightAlgorithm::Luminance;
        app.recompute_maps_now();
        let h_luma = app.cached_maps.height_map.clone();

        app.pbr_options.height_algorithm = crate::types::HeightAlgorithm::MultiScaleRelief;
        app.recompute_maps_now();
        let h_msr = app.cached_maps.height_map.clone();
        assert_ne!(h_luma, h_msr, "MultiScaleRelief must differ from Luminance");

        app.pbr_options.height_algorithm = crate::types::HeightAlgorithm::NormalToHeight;
        app.recompute_maps_now();
        let h_n2h = app.cached_maps.height_map.clone();
        assert_ne!(h_luma, h_n2h, "NormalToHeight must differ from Luminance");

        // Pointing NeuralOnnx at an invalid file must be attempted by neural_runtime and report LoadError
        let bad_onnx = tmp.path().join("broken.onnx");
        std::fs::write(&bad_onnx, b"not a valid onnx protobuf").unwrap();
        app.pbr_options.height_algorithm = crate::types::HeightAlgorithm::NeuralOnnx;
        app.set_neural_model_path(crate::neural::NeuralModelKind::Height, Some(bad_onnx));
        assert!(
            matches!(
                app.neural_runtime
                    .last_status(crate::neural::NeuralModelKind::Height),
                crate::neural::NeuralModelStatus::LoadError(_)
            ),
            "NeuralRuntime must actually attempt loading the ONNX model during app recompute, got: {:?}",
            app.neural_runtime
                .last_status(crate::neural::NeuralModelKind::Height)
        );
        // Graceful fallback still produces a valid finite height map
        assert_eq!(
            app.cached_maps.height_map.len(),
            (app.layers.width * app.layers.height) as usize
        );
        assert!(app.cached_maps.height_map.iter().all(|v| v.is_finite()));

        // Render PBR Gen tab with NeuralOnnx selected (verifies Browse/Open/Retry/Clear UI)
        let ctx = egui::Context::default();
        app.inspector_tab = InspectorTab::PbrGen;
        let _ = app.render_frame_for_test(&ctx);

        // Verify manual-only GUI mode + async background dispatch never blocks UI and caches across slider tweaks
        let models_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models");
        if models_dir.join("1x-PBRify_NormalV3.onnx").is_file() {
            let mut async_app = PbrBuddyApp::new_for_test();
            async_app.neural_runtime =
                crate::neural::NeuralRuntime::with_search_dirs_only(vec![models_dir]);
            async_app.neural_runtime.set_async_mode(true);
            async_app.neural_runtime.set_manual_only(true);
            async_app.pbr_options.normal_algorithm = crate::types::NormalAlgorithm::NeuralOnnx;

            // Selecting NeuralOnnx in manual mode must NOT auto-run inference
            async_app.composite_cache.invalidate();
            async_app.recompute_maps_now();
            assert!(!async_app.neural_runtime.is_busy());
            assert_eq!(async_app.neural_runtime.inference_runs(), 0);

            // Explicit Generate ONNX dispatches asynchronously without blocking UI
            let t0 = Instant::now();
            async_app.trigger_neural_generate(crate::neural::NeuralModelKind::Normal);
            assert!(
                t0.elapsed().as_millis() < 250,
                "Async ONNX dispatch should not block UI thread (took {} ms)",
                t0.elapsed().as_millis()
            );
            assert!(async_app.neural_runtime.is_busy());

            // Render a frame while Running to verify both PBR panel & status bar ProgressBars
            let _ = async_app.render_frame_for_test(&ctx);

            // Wait for background worker to finish
            let deadline = Instant::now() + Duration::from_secs(15);
            while async_app.neural_runtime.is_busy() && Instant::now() < deadline {
                if async_app.neural_runtime.poll_background_jobs() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            assert!(
                !async_app.neural_runtime.is_busy(),
                "Async ONNX job timed out"
            );
            assert!(async_app
                .neural_runtime
                .has_cached_result(crate::neural::NeuralModelKind::Normal));
            let runs_after_gen = async_app.neural_runtime.inference_runs();

            // Tweaking normal parameters must reuse sticky cache with ZERO additional ONNX runs
            async_app.channel_params.normal_strength = 3.5;
            async_app.channel_params.normal_flip_y = true;
            async_app.recompute_maps_now();
            assert_eq!(async_app.neural_runtime.inference_runs(), runs_after_gen);
            assert!(!async_app.neural_runtime.is_busy());
        }
    }
}
