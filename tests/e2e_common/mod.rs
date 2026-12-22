#![allow(dead_code)]

use std::io::Read as _;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::time::{Duration, Instant};

use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;
use flate2::Compression;
use image::{ImageBuffer, ImageFormat, Luma, Rgb, Rgba};
use pbrbuddy::app::PbrBuddyApp;
use pbrbuddy::layout::ViewportLayoutReport;
use pbrbuddy::project::{save_project, PbrProject, PBRB_MAGIC};
use pbrbuddy::types::{LayerStack, WorkspaceLayoutMode};

// ============================================================================
// HeadlessAppDriver
// ============================================================================

pub struct HeadlessAppDriver {
    pub app: PbrBuddyApp,
    pub ctx: egui::Context,
    pub width: f32,
    pub height: f32,
    time: f64,
    last_shapes: Vec<egui::Shape>,
    last_click_double_clicked: bool,
}

impl HeadlessAppDriver {
    pub fn new(width: f32, height: f32) -> Self {
        let app = PbrBuddyApp::new_for_test();
        let ctx = egui::Context::default();
        let mut driver = Self {
            app,
            ctx,
            width: width.max(1.0),
            height: height.max(1.0),
            time: 0.0,
            last_shapes: Vec::new(),
            last_click_double_clicked: false,
        };
        driver.step_frames(2);
        driver
    }

    pub fn set_size(&mut self, width: f32, height: f32) {
        self.width = width.max(1.0);
        self.height = height.max(1.0);
        self.step_frames(2);
    }

    pub fn last_shapes(&self) -> &[egui::Shape] {
        &self.last_shapes
    }

    pub fn last_click_double_clicked(&self) -> bool {
        self.last_click_double_clicked
    }

    fn run_frame(
        &mut self,
        dt: f64,
        modifiers: egui::Modifiers,
        events: Vec<egui::Event>,
    ) -> Vec<egui::Shape> {
        self.time += dt.max(1e-4);
        let raw = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::Vec2::new(self.width, self.height),
            )),
            focused: true,
            time: Some(self.time),
            modifiers,
            events,
            ..Default::default()
        };
        let shapes = self.app.render_frame_with_input_for_test(&self.ctx, raw);
        self.last_shapes = shapes.clone();
        shapes
    }

    pub fn step_frame(&mut self) -> Vec<egui::Shape> {
        self.run_frame(1.0 / 60.0, egui::Modifiers::NONE, Vec::new())
    }

    pub fn step_frames(&mut self, n: usize) -> Vec<egui::Shape> {
        if n == 0 {
            return self.last_shapes.clone();
        }
        let mut shapes = Vec::new();
        for _ in 0..n {
            shapes = self.step_frame();
        }
        shapes
    }

    fn prepare_and_press_primary(&mut self, pos: egui::Pos2, move_dt: f64) {
        // Pre-press PointerMoved frame clears stale tooltips on adjacent widgets before press.
        self.run_frame(
            move_dt,
            egui::Modifiers::NONE,
            vec![egui::Event::PointerMoved(pos)],
        );

        let non_interactive_tooltip_at_pos = match self.ctx.layer_id_at(pos) {
            Some(layer_id) if layer_id.order == egui::Order::Tooltip => self.ctx.viewport(|vp| {
                !vp.prev_pass
                    .widgets
                    .get_layer(layer_id)
                    .any(|w| w.enabled && w.sense.interactive())
            }),
            _ => false,
        };

        if non_interactive_tooltip_at_pos {
            self.run_frame(
                1.0 / 60.0,
                egui::Modifiers::NONE,
                vec![egui::Event::PointerGone],
            );
            self.run_frame(
                1.0 / 60.0,
                egui::Modifiers::NONE,
                vec![
                    egui::Event::PointerMoved(pos),
                    egui::Event::PointerButton {
                        pos,
                        button: egui::PointerButton::Primary,
                        pressed: true,
                        modifiers: egui::Modifiers::NONE,
                    },
                ],
            );
        } else {
            self.run_frame(
                1.0 / 60.0,
                egui::Modifiers::NONE,
                vec![egui::Event::PointerButton {
                    pos,
                    button: egui::PointerButton::Primary,
                    pressed: true,
                    modifiers: egui::Modifiers::NONE,
                }],
            );
        }
    }

    pub fn click_pos(&mut self, pos: egui::Pos2) {
        // Advance >= 0.35s before press so consecutive click_pos calls exceed egui's 0.3s
        // max_double_click_delay and never trigger unintended double_clicked().
        self.prepare_and_press_primary(pos, 0.35);
        self.run_frame(
            1.0 / 60.0,
            egui::Modifiers::NONE,
            vec![egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed: false,
                modifiers: egui::Modifiers::NONE,
            }],
        );
        self.last_click_double_clicked = self
            .ctx
            .input(|i| i.pointer.button_double_clicked(egui::PointerButton::Primary));
        self.step_frame();
    }

    pub fn hover_pos(&mut self, pos: egui::Pos2) {
        let (prev_delay, prev_only_when_still) = {
            let style = self.ctx.style();
            (
                style.interaction.tooltip_delay,
                style.interaction.show_tooltips_only_when_still,
            )
        };
        self.ctx.style_mut(|s| {
            s.interaction.tooltip_delay = 0.0;
            s.interaction.show_tooltips_only_when_still = false;
        });
        let dx = if pos.x >= 2.0 { -1.0 } else { 1.0 };
        // Advance past egui's 0.1s post-click tooltip suppression window and populate
        // >= 3 pointer position samples over > 0.01s so PointerState::last_move_time updates.
        self.run_frame(
            0.12,
            egui::Modifiers::NONE,
            vec![egui::Event::PointerMoved(egui::Pos2::new(
                pos.x + 2.0 * dx,
                pos.y,
            ))],
        );
        self.run_frame(
            0.015,
            egui::Modifiers::NONE,
            vec![egui::Event::PointerMoved(egui::Pos2::new(
                pos.x + 1.0 * dx,
                pos.y,
            ))],
        );
        self.run_frame(
            0.015,
            egui::Modifiers::NONE,
            vec![egui::Event::PointerMoved(pos)],
        );
        // Settle frame so PointerState flushes velocity (is_still == true) and tooltip renders.
        self.run_frame(0.12, egui::Modifiers::NONE, Vec::new());
        self.ctx.style_mut(|s| {
            s.interaction.tooltip_delay = prev_delay;
            s.interaction.show_tooltips_only_when_still = prev_only_when_still;
        });
    }

    pub fn drag(&mut self, from: egui::Pos2, to: egui::Pos2, steps: usize) {
        let steps = steps.max(1);
        self.prepare_and_press_primary(from, 1.0 / 60.0);
        for i in 1..=steps {
            let t = i as f32 / steps as f32;
            let p = from.lerp(to, t);
            self.run_frame(
                1.0 / 60.0,
                egui::Modifiers::NONE,
                vec![egui::Event::PointerMoved(p)],
            );
        }
        self.run_frame(
            1.0 / 60.0,
            egui::Modifiers::NONE,
            vec![egui::Event::PointerButton {
                pos: to,
                button: egui::PointerButton::Primary,
                pressed: false,
                modifiers: egui::Modifiers::NONE,
            }],
        );
        self.step_frame();
    }

    pub fn press_key(&mut self, key: egui::Key, mut modifiers: egui::Modifiers) {
        if modifiers.ctrl && !modifiers.mac_cmd {
            modifiers.command = true;
        }
        self.run_frame(
            1.0 / 60.0,
            modifiers,
            vec![egui::Event::Key {
                key,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers,
            }],
        );
        self.run_frame(
            1.0 / 60.0,
            egui::Modifiers::NONE,
            vec![egui::Event::Key {
                key,
                physical_key: None,
                pressed: false,
                repeat: false,
                modifiers: egui::Modifiers::NONE,
            }],
        );
    }

    pub fn type_text(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        let normalized = text.replace("\r\n", "\n");
        let parts: Vec<&str> = normalized.split('\n').collect();
        for (idx, part) in parts.iter().enumerate() {
            if !part.is_empty() {
                self.run_frame(
                    1.0 / 60.0,
                    egui::Modifiers::NONE,
                    vec![egui::Event::Text((*part).to_string())],
                );
            }
            if idx + 1 < parts.len() {
                self.press_key(egui::Key::Enter, egui::Modifiers::NONE);
            }
        }
    }

    pub fn canvas_pixel_to_screen_2d(&self, px: f32, py: f32) -> Option<egui::Pos2> {
        let rep = self.app.last_layout_report();
        let well_rect = rep.well_2d_rect;
        if well_rect.width() <= 0.0 || well_rect.height() <= 0.0 {
            return None;
        }
        let tex_w = self.app.layers.width.max(1) as f32;
        let tex_h = self.app.layers.height.max(1) as f32;
        let fit_scale = ((well_rect.width() - 24.0) / tex_w)
            .min((well_rect.height() - 48.0) / tex_h)
            .max(0.1);
        let disp_w = (tex_w * fit_scale * self.app.zoom_2d).max(1.0);
        let disp_h = (tex_h * fit_scale * self.app.zoom_2d).max(1.0);
        let max_pan_x = (well_rect.width() * 0.5 + disp_w * 0.5 - 16.0).max(0.0);
        let max_pan_y = (well_rect.height() * 0.5 + disp_h * 0.5 - 16.0).max(0.0);
        let pan_x = self.app.pan_2d[0].clamp(-max_pan_x, max_pan_x);
        let pan_y = self.app.pan_2d[1].clamp(-max_pan_y, max_pan_y);
        let center = egui::Pos2::new(well_rect.center().x + pan_x, well_rect.center().y + pan_y);
        let canvas_rect =
            egui::Rect::from_center_size(center, egui::Vec2::new(disp_w, disp_h));
        let u = (px + 0.5) / tex_w;
        let v = (py + 0.5) / tex_h;
        Some(egui::Pos2::new(
            canvas_rect.min.x + u * canvas_rect.width(),
            canvas_rect.min.y + v * canvas_rect.height(),
        ))
    }

    pub fn collect_texts(shapes: &[egui::Shape]) -> Vec<(String, egui::Rect)> {
        fn visit(shape: &egui::Shape, out: &mut Vec<(String, egui::Rect)>) {
            match shape {
                egui::Shape::Text(ts) => {
                    let s = ts.galley.text();
                    if !s.is_empty() {
                        let r = ts.visual_bounding_rect();
                        let rect = if r.is_positive()
                            && r.min.x.is_finite()
                            && r.max.x.is_finite()
                            && r.min.y.is_finite()
                            && r.max.y.is_finite()
                        {
                            r
                        } else {
                            egui::Rect::from_min_size(ts.pos, ts.galley.size())
                        };
                        out.push((s.to_string(), rect));
                    }
                }
                egui::Shape::Vec(vec) => {
                    for child in vec {
                        visit(child, out);
                    }
                }
                _ => {}
            }
        }
        let mut out = Vec::new();
        for shape in shapes {
            visit(shape, &mut out);
        }
        out
    }

    pub fn find_text_rect(shapes: &[egui::Shape], needle: &str) -> Option<egui::Rect> {
        if needle.is_empty() {
            return None;
        }
        let texts = Self::collect_texts(shapes);
        if let Some((_, rect)) = texts.iter().find(|(t, _)| t.trim() == needle) {
            return Some(*rect);
        }
        texts
            .iter()
            .find(|(t, _)| t.contains(needle))
            .map(|(_, rect)| *rect)
    }

    pub fn click_text(&mut self, needle: &str) -> bool {
        let shapes = self.step_frame();
        if let Some(rect) = Self::find_text_rect(&shapes, needle) {
            self.click_pos(rect.center());
            true
        } else {
            false
        }
    }

    pub fn count_texts_in_rect(shapes: &[egui::Shape], rect: egui::Rect) -> usize {
        Self::collect_texts(shapes)
            .into_iter()
            .filter(|(t, r)| !t.trim().is_empty() && rect.contains(r.center()))
            .count()
    }

    pub fn assert_layout_invariants(&self) {
        let rep: &ViewportLayoutReport = self.app.last_layout_report();
        let mode = self.app.layout_mode;

        assert_rect_finite_non_neg(rep.window_rect, "window_rect");
        assert!(
            rep.window_rect.width() > 0.0 && rep.window_rect.height() > 0.0,
            "window_rect must have positive area: {:?}",
            rep.window_rect
        );
        assert_rect_finite_non_neg(rep.left_dock_rect, "left_dock_rect");
        assert_rect_finite_non_neg(rep.right_dock_rect, "right_dock_rect");
        assert_rect_finite_non_neg(rep.center_rect, "center_rect");
        assert_rect_finite_non_neg(rep.pane_3d_rect, "pane_3d_rect");
        assert_rect_finite_non_neg(rep.well_3d_rect, "well_3d_rect");
        assert_rect_finite_non_neg(rep.pane_2d_rect, "pane_2d_rect");
        assert_rect_finite_non_neg(rep.well_2d_rect, "well_2d_rect");

        assert_rect_contained(rep.window_rect, rep.left_dock_rect, "left_dock");
        assert_rect_contained(rep.window_rect, rep.right_dock_rect, "right_dock");
        assert_rect_contained(rep.window_rect, rep.center_rect, "center");

        assert_no_positive_overlap(rep.left_dock_rect, rep.right_dock_rect, "left vs right dock");
        assert_no_positive_overlap(rep.left_dock_rect, rep.center_rect, "left_dock vs center");
        assert_no_positive_overlap(rep.right_dock_rect, rep.center_rect, "right_dock vs center");

        let check_hud = |well: egui::Rect, top: Option<egui::Rect>, bot: Option<egui::Rect>, tag: &str| {
            if let Some(tr) = top {
                assert_rect_finite_non_neg(tr, &format!("{tag}_hud_top"));
                assert_rect_contained(well, tr, &format!("{tag}_hud_top"));
            }
            if let Some(br) = bot {
                assert_rect_finite_non_neg(br, &format!("{tag}_hud_bot"));
                assert_rect_contained(well, br, &format!("{tag}_hud_bot"));
            }
            if let (Some(tr), Some(br)) = (top, bot) {
                assert!(
                    tr.max.y <= br.min.y + 0.5,
                    "{tag} HUD overlap: top={tr:?}, bot={br:?}"
                );
            }
        };

        if mode != WorkspaceLayoutMode::Viewport2DOnly {
            assert_rect_contained(rep.center_rect, rep.pane_3d_rect, "pane_3d");
            assert_rect_contained(rep.pane_3d_rect, rep.well_3d_rect, "well_3d");
            assert!(
                rep.well_3d_rect.width() > 0.0 && rep.well_3d_rect.height() > 0.0,
                "well_3d_rect must be non-zero in mode {mode:?}: {:?}",
                rep.well_3d_rect
            );
            check_hud(rep.well_3d_rect, rep.hud_3d_top_rect, rep.hud_3d_bot_rect, "3d");
        } else {
            assert_eq!(rep.pane_3d_rect, egui::Rect::ZERO, "pane_3d_rect must be ZERO in 2D-only");
            assert_eq!(rep.well_3d_rect, egui::Rect::ZERO, "well_3d_rect must be ZERO in 2D-only");
            assert!(rep.hud_3d_top_rect.is_none(), "hud_3d_top_rect must be None in 2D-only");
            assert!(rep.hud_3d_bot_rect.is_none(), "hud_3d_bot_rect must be None in 2D-only");
        }

        if mode != WorkspaceLayoutMode::Viewport3DOnly {
            assert_rect_contained(rep.center_rect, rep.pane_2d_rect, "pane_2d");
            assert_rect_contained(rep.pane_2d_rect, rep.well_2d_rect, "well_2d");
            assert!(
                rep.well_2d_rect.width() > 0.0 && rep.well_2d_rect.height() > 0.0,
                "well_2d_rect must be non-zero in mode {mode:?}: {:?}",
                rep.well_2d_rect
            );
            check_hud(rep.well_2d_rect, rep.hud_2d_top_rect, rep.hud_2d_bot_rect, "2d");
        } else {
            assert_eq!(rep.pane_2d_rect, egui::Rect::ZERO, "pane_2d_rect must be ZERO in 3D-only");
            assert_eq!(rep.well_2d_rect, egui::Rect::ZERO, "well_2d_rect must be ZERO in 3D-only");
            assert!(rep.hud_2d_top_rect.is_none(), "hud_2d_top_rect must be None in 3D-only");
            assert!(rep.hud_2d_bot_rect.is_none(), "hud_2d_bot_rect must be None in 3D-only");
        }

        if matches!(
            mode,
            WorkspaceLayoutMode::SplitHorizontal | WorkspaceLayoutMode::SplitVertical
        ) {
            assert_no_positive_overlap(rep.pane_3d_rect, rep.pane_2d_rect, "pane_3d vs pane_2d");
            assert_no_positive_overlap(rep.well_3d_rect, rep.well_2d_rect, "well_3d vs well_2d");
        }

        assert!(
            rep.effective_ppp.is_finite() && rep.effective_ppp > 0.0,
            "effective_ppp invalid: {}",
            rep.effective_ppp
        );
        assert!(
            rep.viewport_3d_metrics.aspect_ratio.is_finite()
                && rep.viewport_3d_metrics.aspect_ratio > 0.0,
            "viewport_3d_metrics.aspect_ratio invalid: {}",
            rep.viewport_3d_metrics.aspect_ratio
        );
    }
}

fn assert_rect_finite_non_neg(r: egui::Rect, label: &str) {
    assert!(
        r.min.x.is_finite()
            && r.min.y.is_finite()
            && r.max.x.is_finite()
            && r.max.y.is_finite(),
        "{label} has non-finite coords: {r:?}"
    );
    assert!(
        r.width() >= -1e-4 && r.height() >= -1e-4,
        "{label} has negative size: {r:?}"
    );
}

fn assert_rect_contained(outer: egui::Rect, inner: egui::Rect, label: &str) {
    let eps = 0.5;
    assert!(
        inner.min.x >= outer.min.x - eps
            && inner.min.y >= outer.min.y - eps
            && inner.max.x <= outer.max.x + eps
            && inner.max.y <= outer.max.y + eps,
        "{label} ({inner:?}) escapes outer ({outer:?})"
    );
}

fn assert_no_positive_overlap(a: egui::Rect, b: egui::Rect, label: &str) {
    let inter = a.intersect(b);
    assert!(
        inter.width() <= 0.5 || inter.height() <= 0.5,
        "{label} overlap: a={a:?}, b={b:?}, inter={inter:?}"
    );
}

// ============================================================================
// CliDriver
// ============================================================================

pub struct CliDriver;

impl CliDriver {
    pub fn bin_path() -> &'static str {
        env!("CARGO_BIN_EXE_pbrbuddy")
    }

    pub fn run(args: &[&str]) -> Output {
        Self::run_with_env(args, &[])
    }

    pub fn run_with_env(args: &[&str], extra_env: &[(&str, &str)]) -> Output {
        let cfg_dir = tempfile::tempdir().expect("create isolated cli config dir");
        let mut cmd = Command::new(Self::bin_path());
        cmd.args(args)
            .env_remove("DISPLAY")
            .env_remove("WAYLAND_DISPLAY")
            .env_remove("WAYLAND_SOCKET")
            .env("XDG_CONFIG_HOME", cfg_dir.path())
            .env("APPDATA", cfg_dir.path())
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        for &(k, v) in extra_env {
            cmd.env(k, v);
        }
        Self::wait_with_timeout(cmd, Duration::from_secs(30))
    }

    fn wait_with_timeout(mut cmd: Command, timeout: Duration) -> Output {
        let mut child = cmd.spawn().expect("spawn pbrbuddy binary");
        let mut stdout_pipe = child.stdout.take().expect("take stdout pipe");
        let mut stderr_pipe = child.stderr.take().expect("take stderr pipe");

        std::thread::scope(|scope| {
            let stdout_handle = scope.spawn(move || {
                let mut buf = Vec::new();
                let _ = stdout_pipe.read_to_end(&mut buf);
                buf
            });
            let stderr_handle = scope.spawn(move || {
                let mut buf = Vec::new();
                let _ = stderr_pipe.read_to_end(&mut buf);
                buf
            });

            let deadline = Instant::now() + timeout;
            let status = loop {
                match child.try_wait() {
                    Ok(Some(st)) => break st,
                    Ok(None) => {
                        if Instant::now() >= deadline {
                            let _ = child.kill();
                            let _ = child.wait();
                            panic!(
                                "CliDriver timed out after {:?} waiting for {}",
                                timeout,
                                Self::bin_path()
                            );
                        }
                        std::thread::sleep(Duration::from_millis(10));
                    }
                    Err(e) => {
                        let _ = child.kill();
                        let _ = child.wait();
                        panic!("CliDriver try_wait failed: {e}");
                    }
                }
            };

            let stdout = stdout_handle.join().unwrap_or_default();
            let stderr = stderr_handle.join().unwrap_or_default();
            Output {
                status,
                stdout,
                stderr,
            }
        })
    }
}

// ============================================================================
// FixtureFactory
// ============================================================================

pub struct FixtureWorkspace {
    pub dir: tempfile::TempDir,
}

impl FixtureWorkspace {
    pub fn new() -> Self {
        Self {
            dir: tempfile::tempdir().expect("create FixtureWorkspace tempdir"),
        }
    }

    pub fn path(&self) -> &Path {
        self.dir.path()
    }

    pub fn join(&self, rel: &str) -> PathBuf {
        self.dir.path().join(rel)
    }
}

#[derive(Debug, Clone)]
pub struct CompanionMapPaths {
    pub dir: PathBuf,
    pub stem: String,
    pub albedo: PathBuf,
    pub normal: PathBuf,
    pub roughness: PathBuf,
    pub height: PathBuf,
    pub ao: PathBuf,
}

#[derive(Debug, Clone)]
pub struct DecodedImage {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    pub is_l16: bool,
}

pub struct FixtureFactory;

impl FixtureFactory {
    // ------------------------------------------------------------------------
    // Deterministic RGBA Generators
    // ------------------------------------------------------------------------

    pub fn checkerboard_rgba(w: u32, h: u32, cell: u32) -> Vec<u8> {
        if w == 0 || h == 0 {
            return Vec::new();
        }
        let cell = cell.max(1);
        let mut out = Vec::with_capacity((w as usize) * (h as usize) * 4);
        for y in 0..h {
            for x in 0..w {
                let even = ((x / cell) + (y / cell)) % 2 == 0;
                if even {
                    out.extend_from_slice(&[24, 28, 34, 255]);
                } else {
                    out.extend_from_slice(&[228, 224, 212, 255]);
                }
            }
        }
        out
    }

    pub fn gradient_rgba(w: u32, h: u32) -> Vec<u8> {
        if w == 0 || h == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity((w as usize) * (h as usize) * 4);
        let wm = (w.saturating_sub(1)).max(1);
        let hm = (h.saturating_sub(1)).max(1);
        let diag_m = (w + h).saturating_sub(2).max(1);
        for y in 0..h {
            for x in 0..w {
                let r = ((x * 255) / wm) as u8;
                let g = ((y * 255) / hm) as u8;
                let b = (((x + y) * 255) / diag_m) as u8;
                out.extend_from_slice(&[r, g, b, 255]);
            }
        }
        out
    }

    pub fn brick_rgba(w: u32, h: u32) -> Vec<u8> {
        if w == 0 || h == 0 {
            return Vec::new();
        }
        let row_h = (h / 4).max(4);
        let brick_w = row_h * 2;
        let mortar = 2u32;
        let mut out = Vec::with_capacity((w as usize) * (h as usize) * 4);
        for y in 0..h {
            let row = y / row_h;
            let ry = y % row_h;
            let x_off = if row % 2 == 1 { brick_w / 2 } else { 0 };
            for x in 0..w {
                let bx_total = (x + x_off) % w.max(1);
                let col = bx_total / brick_w;
                let rx = bx_total % brick_w;
                if ry < mortar || rx < mortar {
                    out.extend_from_slice(&[54, 50, 48, 255]);
                } else {
                    let hval = splitmix32(row.wrapping_mul(73856093) ^ col.wrapping_mul(19349663));
                    let var = (hval & 0x1F) as u8;
                    let r = 172u8.saturating_add(var);
                    let g = 82u8.saturating_add(var / 2);
                    let b = 60u8.saturating_add(var / 3);
                    out.extend_from_slice(&[r, g, b, 255]);
                }
            }
        }
        out
    }

    pub fn noisy_photo_rgba(w: u32, h: u32, seed: u32) -> Vec<u8> {
        if w == 0 || h == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity((w as usize) * (h as usize) * 4);
        for y in 0..h {
            for x in 0..w {
                let u = x as f32 / w.max(1) as f32;
                let v = y as f32 / h.max(1) as f32;
                let n0 = value_noise_2d(u * 4.0, v * 4.0, seed);
                let n1 = value_noise_2d(u * 8.0, v * 8.0, seed.wrapping_add(101));
                let n2 = value_noise_2d(u * 16.0, v * 16.0, seed.wrapping_add(211));
                let fbm = (0.55 * n0 + 0.30 * n1 + 0.15 * n2).clamp(0.0, 1.0);
                let warm = value_noise_2d(u * 2.0, v * 2.0, seed.wrapping_add(409));
                let r = (45.0 + fbm * 155.0 + warm * 35.0).clamp(40.0, 235.0) as u8;
                let g = (50.0 + fbm * 145.0 + (1.0 - warm) * 20.0).clamp(40.0, 235.0) as u8;
                let b = (45.0 + fbm * 130.0 + (1.0 - warm) * 45.0).clamp(40.0, 235.0) as u8;
                out.extend_from_slice(&[r, g, b, 255]);
            }
        }
        out
    }

    pub fn alpha_island_rgba(w: u32, h: u32) -> Vec<u8> {
        if w == 0 || h == 0 {
            return Vec::new();
        }
        let cx = (w as f32 - 1.0) * 0.5;
        let cy = (h as f32 - 1.0) * 0.5;
        let rad = 0.35 * (w.min(h) as f32);
        let mut out = Vec::with_capacity((w as usize) * (h as usize) * 4);
        for y in 0..h {
            for x in 0..w {
                let dx = x as f32 - cx;
                let dy = y as f32 - cy;
                let dist = (dx * dx + dy * dy).sqrt();
                if dist <= rad {
                    let tx = ((x * 200) / w.max(1)).min(200) as u8;
                    let ty = ((y * 200) / h.max(1)).min(200) as u8;
                    out.extend_from_slice(&[45u8.saturating_add(tx), 75u8.saturating_add(ty / 2), 185, 255]);
                } else {
                    out.extend_from_slice(&[0, 0, 0, 0]);
                }
            }
        }
        out
    }

    pub fn seamless_tile_rgba(w: u32, h: u32) -> Vec<u8> {
        if w == 0 || h == 0 {
            return Vec::new();
        }
        let tau = std::f32::consts::TAU;
        let mut out = Vec::with_capacity((w as usize) * (h as usize) * 4);
        for y in 0..h {
            let v = y as f32 / h as f32;
            for x in 0..w {
                let u = x as f32 / w as f32;
                let r = (128.0
                    + 70.0 * (tau * u).sin() * (tau * v).cos()
                    + 25.0 * (2.0 * tau * (u + v)).cos())
                .clamp(0.0, 255.0) as u8;
                let g = (128.0
                    + 60.0 * (tau * u).cos() * (tau * v).sin()
                    + 20.0 * (2.0 * tau * u).sin())
                .clamp(0.0, 255.0) as u8;
                let b = (128.0 + 65.0 * (tau * (u - v)).sin()).clamp(0.0, 255.0) as u8;
                out.extend_from_slice(&[r, g, b, 255]);
            }
        }
        out
    }

    // ------------------------------------------------------------------------
    // Image Writers & Companion Map Creator
    // ------------------------------------------------------------------------

    pub fn write_image_rgba(path: &Path, w: u32, h: u32, rgba: &[u8]) -> Result<(), String> {
        let expected = (w as usize) * (h as usize) * 4;
        if rgba.len() != expected {
            return Err(format!(
                "write_image_rgba length mismatch: got {}, expected {}",
                rgba.len(),
                expected
            ));
        }
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("create_dir_all '{}': {e}", parent.display()))?;
            }
        }
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        match ext.as_str() {
            "png" => {
                let buf = ImageBuffer::<Rgba<u8>, _>::from_raw(w, h, rgba.to_vec())
                    .ok_or_else(|| "failed to build RGBA PNG buffer".to_string())?;
                buf.save_with_format(path, ImageFormat::Png)
                    .map_err(|e| format!("save PNG '{}': {e}", path.display()))
            }
            "bmp" => {
                let buf = ImageBuffer::<Rgba<u8>, _>::from_raw(w, h, rgba.to_vec())
                    .ok_or_else(|| "failed to build RGBA BMP buffer".to_string())?;
                buf.save_with_format(path, ImageFormat::Bmp)
                    .map_err(|e| format!("save BMP '{}': {e}", path.display()))
            }
            "jpg" | "jpeg" => {
                let mut rgb = Vec::with_capacity((w as usize) * (h as usize) * 3);
                for px in rgba.chunks_exact(4) {
                    rgb.extend_from_slice(&px[..3]);
                }
                let buf = ImageBuffer::<Rgb<u8>, _>::from_raw(w, h, rgb)
                    .ok_or_else(|| "failed to build RGB JPG buffer".to_string())?;
                buf.save_with_format(path, ImageFormat::Jpeg)
                    .map_err(|e| format!("save JPG '{}': {e}", path.display()))
            }
            "tga" => {
                let tga = encode_tga_bgra32_top_down(w, h, rgba)?;
                std::fs::write(path, tga)
                    .map_err(|e| format!("write TGA '{}': {e}", path.display()))
            }
            _ => Err(format!("unsupported image extension '{ext}' for '{}'", path.display())),
        }
    }

    pub fn write_image_luma8(path: &Path, w: u32, h: u32, gray: &[u8]) -> Result<(), String> {
        let expected = (w as usize) * (h as usize);
        if gray.len() != expected {
            return Err(format!(
                "write_image_luma8 length mismatch: got {}, expected {}",
                gray.len(),
                expected
            ));
        }
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("create_dir_all '{}': {e}", parent.display()))?;
            }
        }
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        match ext.as_str() {
            "png" => {
                let buf = ImageBuffer::<Luma<u8>, _>::from_raw(w, h, gray.to_vec())
                    .ok_or_else(|| "failed to build Luma8 PNG buffer".to_string())?;
                buf.save_with_format(path, ImageFormat::Png)
                    .map_err(|e| format!("save PNG '{}': {e}", path.display()))
            }
            "bmp" => {
                let buf = ImageBuffer::<Luma<u8>, _>::from_raw(w, h, gray.to_vec())
                    .ok_or_else(|| "failed to build Luma8 BMP buffer".to_string())?;
                buf.save_with_format(path, ImageFormat::Bmp)
                    .map_err(|e| format!("save BMP '{}': {e}", path.display()))
            }
            "jpg" | "jpeg" => {
                let buf = ImageBuffer::<Luma<u8>, _>::from_raw(w, h, gray.to_vec())
                    .ok_or_else(|| "failed to build Luma8 JPG buffer".to_string())?;
                buf.save_with_format(path, ImageFormat::Jpeg)
                    .map_err(|e| format!("save JPG '{}': {e}", path.display()))
            }
            "tga" => {
                let tga = encode_tga_gray8_top_down(w, h, gray)?;
                std::fs::write(path, tga)
                    .map_err(|e| format!("write TGA '{}': {e}", path.display()))
            }
            _ => Err(format!("unsupported image extension '{ext}' for '{}'", path.display())),
        }
    }

    pub fn create_companion_maps(
        dir: &Path,
        stem: &str,
        w: u32,
        h: u32,
        ext: &str,
    ) -> Result<CompanionMapPaths, String> {
        std::fs::create_dir_all(dir)
            .map_err(|e| format!("create_dir_all '{}': {e}", dir.display()))?;
        let ext_clean = ext.trim_start_matches('.').to_ascii_lowercase();

        let albedo_path = dir.join(format!("{stem}_albedo.{ext_clean}"));
        let normal_path = dir.join(format!("{stem}_normal.{ext_clean}"));
        let roughness_path = dir.join(format!("{stem}_roughness.{ext_clean}"));
        let height_path = dir.join(format!("{stem}_height.{ext_clean}"));
        let ao_path = dir.join(format!("{stem}_ao.{ext_clean}"));

        let albedo = Self::brick_rgba(w, h);
        Self::write_image_rgba(&albedo_path, w, h, &albedo)?;

        let n_px = (w as usize) * (h as usize);
        let mut height_f = vec![0.0_f32; n_px];
        let mut height_u8 = vec![0_u8; n_px];
        let mut height_u16 = vec![0_u16; n_px];
        let mut roughness = vec![0_u8; n_px];
        let mut ao = vec![0_u8; n_px];

        for i in 0..n_px {
            let r = albedo[i * 4] as f32;
            let g = albedo[i * 4 + 1] as f32;
            let b = albedo[i * 4 + 2] as f32;
            let lum = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0;
            height_f[i] = lum;
            height_u8[i] = (lum * 255.0).round().clamp(0.0, 255.0) as u8;
            height_u16[i] = (lum * 65535.0).round().clamp(0.0, 65535.0) as u16;
            roughness[i] = (60.0 + (1.0 - lum) * 160.0).round().clamp(60.0, 220.0) as u8;
            ao[i] = (110.0 + lum * 145.0).round().clamp(110.0, 255.0) as u8;
        }

        let mut normal_rgba = Vec::with_capacity(n_px * 4);
        for y in 0..h {
            let ym = if y == 0 { h - 1 } else { y - 1 };
            let yp = if y + 1 >= h { 0 } else { y + 1 };
            for x in 0..w {
                let xm = if x == 0 { w - 1 } else { x - 1 };
                let xp = if x + 1 >= w { 0 } else { x + 1 };
                let dx = height_f[(y * w + xp) as usize] - height_f[(y * w + xm) as usize];
                let dy = height_f[(yp * w + x) as usize] - height_f[(ym * w + x) as usize];
                let nx = -dx * 2.5;
                let ny = -dy * 2.5;
                let nz = 1.0_f32;
                let len = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-6);
                let nr = ((nx / len) * 127.0 + 128.0).clamp(0.0, 255.0) as u8;
                let ng = ((ny / len) * 127.0 + 128.0).clamp(0.0, 255.0) as u8;
                let nb = ((nz / len) * 127.0 + 128.0).clamp(0.0, 255.0) as u8;
                normal_rgba.extend_from_slice(&[nr, ng, nb, 255]);
            }
        }
        Self::write_image_rgba(&normal_path, w, h, &normal_rgba)?;
        Self::write_image_luma8(&roughness_path, w, h, &roughness)?;
        Self::write_image_luma8(&ao_path, w, h, &ao)?;

        if ext_clean == "png" {
            let buf = ImageBuffer::<Luma<u16>, _>::from_raw(w, h, height_u16)
                .ok_or_else(|| "failed to build Luma16 PNG buffer".to_string())?;
            buf.save_with_format(&height_path, ImageFormat::Png)
                .map_err(|e| format!("save PNG '{}': {e}", height_path.display()))?;
        } else {
            Self::write_image_luma8(&height_path, w, h, &height_u8)?;
        }

        Ok(CompanionMapPaths {
            dir: dir.to_path_buf(),
            stem: stem.to_string(),
            albedo: albedo_path,
            normal: normal_path,
            roughness: roughness_path,
            height: height_path,
            ao: ao_path,
        })
    }

    // ------------------------------------------------------------------------
    // .pbrb Project Builder & Opaque JSON Patcher
    // ------------------------------------------------------------------------

    pub fn build_pbrb_project(
        path: &Path,
        name: &str,
        w: u32,
        h: u32,
        rgba: Vec<u8>,
    ) -> Result<(), String> {
        let stack = LayerStack::new_with_base(w, h, "Base", rgba);
        let proj = PbrProject::new(name, w, h, stack);
        save_project(path, &proj)
    }

    pub fn read_pbrb_json(path: &Path) -> Result<serde_json::Value, String> {
        let bytes = std::fs::read(path)
            .map_err(|e| format!("read .pbrb '{}': {e}", path.display()))?;
        if bytes.len() < PBRB_MAGIC.len() || &bytes[..PBRB_MAGIC.len()] != PBRB_MAGIC {
            return Err(format!(
                "invalid .pbrb magic in '{}' (expected PBRB0001)",
                path.display()
            ));
        }
        let mut decoder = ZlibDecoder::new(&bytes[PBRB_MAGIC.len()..]);
        let mut json_bytes = Vec::new();
        decoder
            .read_to_end(&mut json_bytes)
            .map_err(|e| format!("decompress .pbrb '{}': {e}", path.display()))?;
        serde_json::from_slice(&json_bytes)
            .map_err(|e| format!("parse .pbrb JSON '{}': {e}", path.display()))
    }

    pub fn write_pbrb_json(path: &Path, val: &serde_json::Value) -> Result<(), String> {
        let json_bytes = serde_json::to_vec(val)
            .map_err(|e| format!("serialize .pbrb JSON: {e}"))?;
        let mut encoder = ZlibEncoder::new(Vec::new(), Compression::new(3));
        encoder
            .write_all(&json_bytes)
            .map_err(|e| format!("compress .pbrb JSON: {e}"))?;
        let compressed = encoder
            .finish()
            .map_err(|e| format!("finish .pbrb zlib stream: {e}"))?;

        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("create_dir_all '{}': {e}", parent.display()))?;
            }
        }

        let mut out = Vec::with_capacity(PBRB_MAGIC.len() + compressed.len());
        out.extend_from_slice(PBRB_MAGIC);
        out.extend_from_slice(&compressed);

        let file_stem = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("project.pbrb");
        let tmp_path = path.with_file_name(format!("{file_stem}.tmp"));
        if let Err(e) = std::fs::write(&tmp_path, &out) {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(format!("write temp .pbrb '{}': {e}", tmp_path.display()));
        }
        if let Err(e) = std::fs::rename(&tmp_path, path) {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(format!("rename .pbrb '{}': {e}", path.display()));
        }
        Ok(())
    }

    pub fn patch_pbrb_json(
        path: &Path,
        patch: impl FnOnce(&mut serde_json::Value),
    ) -> Result<(), String> {
        let mut val = Self::read_pbrb_json(path)?;
        patch(&mut val);
        Self::write_pbrb_json(path, &val)
    }

    // ------------------------------------------------------------------------
    // Image & Pure-Rust TGA Validators
    // ------------------------------------------------------------------------

    pub fn validate_png(path: &Path, exp_w: u32, exp_h: u32) -> Result<DecodedImage, String> {
        let bytes = std::fs::read(path)
            .map_err(|e| format!("read PNG '{}': {e}", path.display()))?;
        const PNG_MAGIC: [u8; 8] = [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A];
        if bytes.len() < PNG_MAGIC.len() || bytes[..8] != PNG_MAGIC {
            return Err(format!("invalid PNG magic in '{}'", path.display()));
        }
        let img = image::load_from_memory_with_format(&bytes, ImageFormat::Png)
            .map_err(|e| format!("decode PNG '{}': {e}", path.display()))?;
        let (w, h) = (img.width(), img.height());
        if w != exp_w || h != exp_h {
            return Err(format!(
                "PNG '{}' dimension mismatch: got {w}x{h}, expected {exp_w}x{exp_h}",
                path.display()
            ));
        }
        let is_l16 = matches!(img.color(), image::ColorType::L16 | image::ColorType::La16);
        Ok(DecodedImage {
            width: w,
            height: h,
            rgba: img.to_rgba8().into_raw(),
            is_l16,
        })
    }

    pub fn validate_jpg(path: &Path, exp_w: u32, exp_h: u32) -> Result<DecodedImage, String> {
        let bytes = std::fs::read(path)
            .map_err(|e| format!("read JPG '{}': {e}", path.display()))?;
        if bytes.len() < 3 || bytes[..3] != [0xFF, 0xD8, 0xFF] {
            return Err(format!("invalid JPG magic in '{}'", path.display()));
        }
        let img = image::load_from_memory_with_format(&bytes, ImageFormat::Jpeg)
            .map_err(|e| format!("decode JPG '{}': {e}", path.display()))?;
        let (w, h) = (img.width(), img.height());
        if w != exp_w || h != exp_h {
            return Err(format!(
                "JPG '{}' dimension mismatch: got {w}x{h}, expected {exp_w}x{exp_h}",
                path.display()
            ));
        }
        Ok(DecodedImage {
            width: w,
            height: h,
            rgba: img.to_rgba8().into_raw(),
            is_l16: false,
        })
    }

    pub fn validate_bmp(path: &Path, exp_w: u32, exp_h: u32) -> Result<DecodedImage, String> {
        let bytes = std::fs::read(path)
            .map_err(|e| format!("read BMP '{}': {e}", path.display()))?;
        if bytes.len() < 2 || &bytes[..2] != b"BM" {
            return Err(format!("invalid BMP magic in '{}'", path.display()));
        }
        let img = image::load_from_memory_with_format(&bytes, ImageFormat::Bmp)
            .map_err(|e| format!("decode BMP '{}': {e}", path.display()))?;
        let (w, h) = (img.width(), img.height());
        if w != exp_w || h != exp_h {
            return Err(format!(
                "BMP '{}' dimension mismatch: got {w}x{h}, expected {exp_w}x{exp_h}",
                path.display()
            ));
        }
        Ok(DecodedImage {
            width: w,
            height: h,
            rgba: img.to_rgba8().into_raw(),
            is_l16: false,
        })
    }

    pub fn validate_tga(path: &Path, exp_w: u32, exp_h: u32) -> Result<DecodedImage, String> {
        let bytes = std::fs::read(path)
            .map_err(|e| format!("read TGA '{}': {e}", path.display()))?;
        Self::validate_tga_bytes(&bytes, exp_w, exp_h)
            .map_err(|e| format!("TGA '{}': {e}", path.display()))
    }

    pub fn validate_tga_bytes(
        bytes: &[u8],
        exp_w: u32,
        exp_h: u32,
    ) -> Result<DecodedImage, String> {
        if bytes.len() < 18 {
            return Err(format!("TGA too short ({} bytes < 18)", bytes.len()));
        }
        let id_len = bytes[0] as usize;
        let cmap_type = bytes[1];
        if cmap_type > 1 {
            return Err(format!("unsupported TGA color_map_type {cmap_type}"));
        }
        let image_type = bytes[2];
        if !matches!(image_type, 2 | 3 | 10 | 11) {
            return Err(format!("unsupported TGA image_type {image_type}"));
        }
        let cmap_len = u16::from_le_bytes([bytes[5], bytes[6]]) as usize;
        let cmap_entry_bits = bytes[7] as usize;
        let width = u16::from_le_bytes([bytes[12], bytes[13]]) as u32;
        let height = u16::from_le_bytes([bytes[14], bytes[15]]) as u32;
        let bpp_bits = bytes[16];
        let descriptor = bytes[17];

        if width == 0 || height == 0 {
            return Err(format!("invalid TGA zero dimensions {width}x{height}"));
        }
        if width != exp_w || height != exp_h {
            return Err(format!(
                "TGA dimension mismatch: got {width}x{height}, expected {exp_w}x{exp_h}"
            ));
        }
        let is_gray = matches!(image_type, 3 | 11);
        if is_gray {
            if !matches!(bpp_bits, 8 | 16) {
                return Err(format!(
                    "unsupported grayscale TGA pixel depth {bpp_bits} for image_type {image_type}"
                ));
            }
        } else if !matches!(bpp_bits, 16 | 24 | 32) {
            return Err(format!(
                "unsupported true-color TGA pixel depth {bpp_bits} for image_type {image_type}"
            ));
        }
        let is_rle = matches!(image_type, 10 | 11);
        let bytes_per_px = (bpp_bits / 8) as usize;
        let cmap_bytes = if cmap_type == 1 {
            cmap_len * cmap_entry_bits.div_ceil(8)
        } else {
            0
        };
        let pixel_offset = 18 + id_len + cmap_bytes;
        if bytes.len() < pixel_offset {
            return Err("TGA header/colormap exceeds file size".to_string());
        }

        let total_pixels = (width as usize) * (height as usize);
        let mut raw_pixels = Vec::with_capacity(total_pixels * 4);
        let payload = &bytes[pixel_offset..];
        let mut cursor = 0usize;

        if !is_rle {
            let needed = total_pixels * bytes_per_px;
            if payload.len() < needed {
                return Err(format!(
                    "uncompressed TGA payload truncated: {} < {}",
                    payload.len(),
                    needed
                ));
            }
            for chunk in payload[..needed].chunks_exact(bytes_per_px) {
                raw_pixels.extend_from_slice(&decode_tga_pixel(chunk, is_gray, descriptor)?);
            }
        } else {
            let mut count_decoded = 0usize;
            while count_decoded < total_pixels {
                if cursor >= payload.len() {
                    return Err("RLE TGA payload truncated at packet header".to_string());
                }
                let hdr = payload[cursor];
                cursor += 1;
                let run_len = (hdr & 0x7F) as usize + 1;
                if count_decoded + run_len > total_pixels {
                    return Err("RLE TGA packet overflows pixel count".to_string());
                }
                if (hdr & 0x80) != 0 {
                    if cursor + bytes_per_px > payload.len() {
                        return Err("RLE TGA run packet truncated".to_string());
                    }
                    let px = decode_tga_pixel(
                        &payload[cursor..cursor + bytes_per_px],
                        is_gray,
                        descriptor,
                    )?;
                    cursor += bytes_per_px;
                    for _ in 0..run_len {
                        raw_pixels.extend_from_slice(&px);
                    }
                } else {
                    let needed = run_len * bytes_per_px;
                    if cursor + needed > payload.len() {
                        return Err("RLE TGA raw packet truncated".to_string());
                    }
                    for chunk in payload[cursor..cursor + needed].chunks_exact(bytes_per_px) {
                        raw_pixels.extend_from_slice(&decode_tga_pixel(chunk, is_gray, descriptor)?);
                    }
                    cursor += needed;
                }
                count_decoded += run_len;
            }
        }

        let top_to_bottom = (descriptor & 0x20) != 0;
        let right_to_left = (descriptor & 0x10) != 0;
        let mut rgba = vec![0u8; total_pixels * 4];
        let w_us = width as usize;
        let h_us = height as usize;
        for y in 0..h_us {
            let dst_y = if top_to_bottom { y } else { h_us - 1 - y };
            for x in 0..w_us {
                let dst_x = if right_to_left { w_us - 1 - x } else { x };
                let src_idx = (y * w_us + x) * 4;
                let dst_idx = (dst_y * w_us + dst_x) * 4;
                rgba[dst_idx..dst_idx + 4].copy_from_slice(&raw_pixels[src_idx..src_idx + 4]);
            }
        }

        Ok(DecodedImage {
            width,
            height,
            rgba,
            is_l16: false,
        })
    }

    pub fn validate_image_auto(
        path: &Path,
        exp_w: u32,
        exp_h: u32,
    ) -> Result<DecodedImage, String> {
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        match ext.as_str() {
            "png" => Self::validate_png(path, exp_w, exp_h),
            "jpg" | "jpeg" => Self::validate_jpg(path, exp_w, exp_h),
            "bmp" => Self::validate_bmp(path, exp_w, exp_h),
            "tga" => Self::validate_tga(path, exp_w, exp_h),
            _ => Err(format!(
                "unsupported image extension '{ext}' for '{}'",
                path.display()
            )),
        }
    }

    pub fn assert_nontrivial_variance(rgba: &[u8], min_rgb_span: u8) {
        assert!(
            rgba.len() >= 4 && rgba.len() % 4 == 0,
            "assert_nontrivial_variance requires non-empty RGBA buffer"
        );
        let (mut min_r, mut max_r) = (u8::MAX, u8::MIN);
        let (mut min_g, mut max_g) = (u8::MAX, u8::MIN);
        let (mut min_b, mut max_b) = (u8::MAX, u8::MIN);
        for px in rgba.chunks_exact(4) {
            min_r = min_r.min(px[0]);
            max_r = max_r.max(px[0]);
            min_g = min_g.min(px[1]);
            max_g = max_g.max(px[1]);
            min_b = min_b.min(px[2]);
            max_b = max_b.max(px[2]);
        }
        let span_r = max_r.saturating_sub(min_r);
        let span_g = max_g.saturating_sub(min_g);
        let span_b = max_b.saturating_sub(min_b);
        let max_span = span_r.max(span_g).max(span_b);
        assert!(
            max_span >= min_rgb_span,
            "expected nontrivial RGB span >= {min_rgb_span}, got max_span={max_span} (R:{span_r}, G:{span_g}, B:{span_b})"
        );
    }

    pub fn assert_edge_wrap_continuity(rgba: &[u8], w: u32, h: u32, max_mean_delta: f32) {
        assert!(w > 1 && h > 1, "edge wrap check requires w,h > 1");
        assert_eq!(
            rgba.len(),
            (w as usize) * (h as usize) * 4,
            "RGBA buffer length mismatch"
        );
        let w_us = w as usize;
        let h_us = h as usize;

        let mut sum_h = 0.0_f64;
        for y in 0..h_us {
            let a = &rgba[(y * w_us) * 4..][..3];
            let b = &rgba[(y * w_us + (w_us - 1)) * 4..][..3];
            sum_h += ((a[0] as f64 - b[0] as f64).abs()
                + (a[1] as f64 - b[1] as f64).abs()
                + (a[2] as f64 - b[2] as f64).abs())
                / 3.0;
        }
        let mean_h = (sum_h / h_us as f64) as f32;

        let mut sum_v = 0.0_f64;
        for x in 0..w_us {
            let a = &rgba[x * 4..][..3];
            let b = &rgba[((h_us - 1) * w_us + x) * 4..][..3];
            sum_v += ((a[0] as f64 - b[0] as f64).abs()
                + (a[1] as f64 - b[1] as f64).abs()
                + (a[2] as f64 - b[2] as f64).abs())
                / 3.0;
        }
        let mean_v = (sum_v / w_us as f64) as f32;

        assert!(
            mean_h <= max_mean_delta && mean_v <= max_mean_delta,
            "edge wrap seam delta too high: mean_h={mean_h:.2}, mean_v={mean_v:.2}, max={max_mean_delta:.2}"
        );
    }
}

fn splitmix32(mut x: u32) -> u32 {
    x = x.wrapping_add(0x9E37_79B9);
    let mut z = x;
    z = (z ^ (z >> 16)).wrapping_mul(0x85EB_CA6B);
    z = (z ^ (z >> 13)).wrapping_mul(0xC2B2_AE35);
    z ^ (z >> 16)
}

fn hash_2d(ix: i32, iy: i32, seed: u32) -> f32 {
    let h = splitmix32(
        (ix as u32)
            .wrapping_mul(374_761_393)
            .wrapping_add((iy as u32).wrapping_mul(668_265_263))
            ^ seed,
    );
    (h & 0x00FF_FFFF) as f32 / 16_777_215.0
}

fn value_noise_2d(x: f32, y: f32, seed: u32) -> f32 {
    let x0 = x.floor() as i32;
    let y0 = y.floor() as i32;
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;
    let sx = fx * fx * (3.0 - 2.0 * fx);
    let sy = fy * fy * (3.0 - 2.0 * fy);

    let v00 = hash_2d(x0, y0, seed);
    let v10 = hash_2d(x0 + 1, y0, seed);
    let v01 = hash_2d(x0, y0 + 1, seed);
    let v11 = hash_2d(x0 + 1, y0 + 1, seed);

    let ix0 = v00 + sx * (v10 - v00);
    let ix1 = v01 + sx * (v11 - v01);
    ix0 + sy * (ix1 - ix0)
}

fn encode_tga_bgra32_top_down(w: u32, h: u32, rgba: &[u8]) -> Result<Vec<u8>, String> {
    if w == 0 || h == 0 || w > u16::MAX as u32 || h > u16::MAX as u32 {
        return Err(format!("TGA dimensions out of 16-bit range: {w}x{h}"));
    }
    let mut out = Vec::with_capacity(18 + rgba.len());
    out.extend_from_slice(&[
        0,    // id_length
        0,    // color_map_type
        2,    // image_type: uncompressed true-color
        0, 0, // color_map_first_entry
        0, 0, // color_map_length
        0,    // color_map_entry_size
        0, 0, // x_origin
        0, 0, // y_origin
    ]);
    out.extend_from_slice(&(w as u16).to_le_bytes());
    out.extend_from_slice(&(h as u16).to_le_bytes());
    out.push(32); // pixel_depth
    out.push(0x28); // top-down (0x20) + 8-bit alpha (0x08)
    for px in rgba.chunks_exact(4) {
        out.extend_from_slice(&[px[2], px[1], px[0], px[3]]);
    }
    Ok(out)
}

fn encode_tga_gray8_top_down(w: u32, h: u32, gray: &[u8]) -> Result<Vec<u8>, String> {
    if w == 0 || h == 0 || w > u16::MAX as u32 || h > u16::MAX as u32 {
        return Err(format!("TGA dimensions out of 16-bit range: {w}x{h}"));
    }
    let mut out = Vec::with_capacity(18 + gray.len());
    out.extend_from_slice(&[
        0, 0, 3, // uncompressed grayscale
        0, 0, 0, 0, 0, 0, 0, 0, 0,
    ]);
    out.extend_from_slice(&(w as u16).to_le_bytes());
    out.extend_from_slice(&(h as u16).to_le_bytes());
    out.push(8); // pixel_depth
    out.push(0x20); // top-down
    out.extend_from_slice(gray);
    Ok(out)
}

fn decode_tga_pixel(px: &[u8], is_gray: bool, descriptor: u8) -> Result<[u8; 4], String> {
    match px.len() {
        1 => Ok([px[0], px[0], px[0], 255]),
        2 => {
            if is_gray {
                let alpha_bits = descriptor & 0x0F;
                if alpha_bits == 8 {
                    Ok([px[0], px[0], px[0], px[1]])
                } else {
                    let v = px[1];
                    Ok([v, v, v, 255])
                }
            } else {
                let val = u16::from_le_bytes([px[0], px[1]]);
                let b5 = (val & 0x1F) as u8;
                let g5 = ((val >> 5) & 0x1F) as u8;
                let r5 = ((val >> 10) & 0x1F) as u8;
                let a_bit = (val >> 15) & 1;
                let alpha_bits = descriptor & 0x0F;
                let a = if alpha_bits == 0 || a_bit != 0 { 255 } else { 0 };
                Ok([
                    (r5 << 3) | (r5 >> 2),
                    (g5 << 3) | (g5 >> 2),
                    (b5 << 3) | (b5 >> 2),
                    a,
                ])
            }
        }
        3 => Ok([px[2], px[1], px[0], 255]),
        4 => Ok([px[2], px[1], px[0], px[3]]),
        other => Err(format!("invalid TGA pixel byte width {other}")),
    }
}
