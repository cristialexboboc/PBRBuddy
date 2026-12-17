use std::path::Path;

use image::ImageFormat;

use crate::math::clamp;
use crate::types::{BrushAlpha, TabletSettings};

pub const BUNDLED_ALPHA_ATTRIBUTION: &str =
    "Bundled Procedural Brush Alphas: PBRBuddy Built-in Procedural Pack (CC0 1.0 Universal Public Domain Dedication)";

#[inline]
fn hash2d(x: u32, y: u32, seed: u32) -> f32 {
    let mut n = x
        .wrapping_mul(374_761_393)
        .wrapping_add(y.wrapping_mul(668_265_263))
        .wrapping_add(seed.wrapping_mul(1_442_695_041));
    n = (n ^ (n >> 13)).wrapping_mul(1_274_126_177);
    n ^= n >> 16;
    (n & 0x00FF_FFFF) as f32 / 16_777_215.0
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = clamp((x - edge0) / (edge1 - edge0).max(1e-6), 0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn sanitize_id(name: &str) -> String {
    let mut id = String::with_capacity(name.len());
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() {
            id.push(ch.to_ascii_lowercase());
        } else if (ch == ' ' || ch == '-' || ch == '_') && !id.ends_with('_') {
            id.push('_');
        }
    }
    let trimmed = id.trim_matches('_').to_string();
    if trimmed.is_empty() {
        "custom_alpha".to_string()
    } else {
        trimmed
    }
}

pub fn bundled_alphas() -> Vec<BrushAlpha> {
    let size = 32u32;
    let count = (size * size) as usize;
    let center = (size as f32 - 1.0) * 0.5;
    let max_r = size as f32 * 0.5;
    let attr = BUNDLED_ALPHA_ATTRIBUTION.to_string();

    // 1. pixel_square: crisp full-coverage square
    let pixel_square = BrushAlpha {
        id: "pixel_square".to_string(),
        name: "Pixel Square".to_string(),
        width: size,
        height: size,
        mask: vec![1.0; count],
        attribution: attr.clone(),
    };

    // 2. soft_round: smooth radial falloff
    let mut soft_mask = Vec::with_capacity(count);
    for y in 0..size {
        for x in 0..size {
            let dx = x as f32 - center;
            let dy = y as f32 - center;
            let dist = (dx * dx + dy * dy).sqrt() / max_r;
            let v = 1.0 - smoothstep(0.15, 1.0, dist);
            soft_mask.push(v);
        }
    }
    let soft_round = BrushAlpha {
        id: "soft_round".to_string(),
        name: "Soft Round".to_string(),
        width: size,
        height: size,
        mask: soft_mask,
        attribution: attr.clone(),
    };

    // 3. grunge_speckle: deterministic porous/grunge speckle inside radial envelope
    let mut grunge_mask = Vec::with_capacity(count);
    for y in 0..size {
        for x in 0..size {
            let dx = x as f32 - center;
            let dy = y as f32 - center;
            let dist = (dx * dx + dy * dy).sqrt() / max_r;
            let env = 1.0 - smoothstep(0.35, 1.0, dist);
            let n1 = hash2d(x, y, 17);
            let n2 = hash2d(x / 2, y / 2, 53);
            let grain = (n1 * 0.65 + n2 * 0.35 - 0.28) * 1.45;
            grunge_mask.push(clamp(env * grain, 0.0, 1.0));
        }
    }
    let grunge_speckle = BrushAlpha {
        id: "grunge_speckle".to_string(),
        name: "Grunge Speckle".to_string(),
        width: size,
        height: size,
        mask: grunge_mask,
        attribution: attr.clone(),
    };

    // 4. splatter: deterministic multi-droplet paint splatter
    let droplets: &[(f32, f32, f32)] = &[
        (0.0, 0.0, 0.34),
        (-0.28, -0.18, 0.20),
        (0.32, -0.14, 0.17),
        (-0.15, 0.34, 0.19),
        (0.24, 0.28, 0.22),
        (-0.56, 0.08, 0.12),
        (0.58, -0.36, 0.11),
        (-0.42, -0.52, 0.10),
        (0.45, 0.54, 0.12),
        (0.08, -0.60, 0.10),
        (-0.66, -0.24, 0.08),
        (0.66, 0.16, 0.09),
    ];
    let mut splatter_mask = Vec::with_capacity(count);
    for y in 0..size {
        for x in 0..size {
            let nx = (x as f32 - center) / max_r;
            let ny = (y as f32 - center) / max_r;
            let mut val = 0.0f32;
            for &(cx, cy, rad) in droplets {
                let d = ((nx - cx) * (nx - cx) + (ny - cy) * (ny - cy)).sqrt();
                let drop = 1.0 - smoothstep(rad * 0.55, rad, d);
                val = val.max(drop);
            }
            let speckle = hash2d(x, y, 91);
            if val < 0.1 && speckle > 0.93 && (nx * nx + ny * ny) < 0.92 {
                val = 0.65;
            }
            splatter_mask.push(clamp(val, 0.0, 1.0));
        }
    }
    let splatter = BrushAlpha {
        id: "splatter".to_string(),
        name: "Splatter".to_string(),
        width: size,
        height: size,
        mask: splatter_mask,
        attribution: attr.clone(),
    };

    // 5. scratch_lines: diagonal directional scratch strokes
    let mut scratch_mask = Vec::with_capacity(count);
    for y in 0..size {
        for x in 0..size {
            let nx = (x as f32 - center) / max_r;
            let ny = (y as f32 - center) / max_r;
            let env = 1.0 - smoothstep(0.45, 1.0, (nx * nx + ny * ny).sqrt());
            let u = nx * 0.7071 + ny * 0.7071;
            let v = -nx * 0.7071 + ny * 0.7071;
            let band1 = (1.0 - smoothstep(0.03, 0.10, (v - 0.38).abs()))
                * (1.0 - smoothstep(0.55, 0.88, u.abs()));
            let band2 = (1.0 - smoothstep(0.03, 0.11, (v + 0.04).abs()))
                * (1.0 - smoothstep(0.65, 0.95, u.abs()));
            let band3 = (1.0 - smoothstep(0.025, 0.09, (v + 0.42).abs()))
                * (1.0 - smoothstep(0.45, 0.80, u.abs()));
            let band4 = (1.0 - smoothstep(0.02, 0.075, (v - 0.18).abs()))
                * (1.0 - smoothstep(0.40, 0.75, (u - 0.12).abs()));
            let line = band1.max(band2).max(band3).max(band4);
            let jitter = 0.75 + 0.25 * hash2d(x, y, 131);
            scratch_mask.push(clamp(line * env * jitter, 0.0, 1.0));
        }
    }
    let scratch_lines = BrushAlpha {
        id: "scratch_lines".to_string(),
        name: "Scratch Lines".to_string(),
        width: size,
        height: size,
        mask: scratch_mask,
        attribution: attr.clone(),
    };

    // 6. chisel: angled rectangular chisel nib
    let mut chisel_mask = Vec::with_capacity(count);
    let cos_a = 0.866_025_4f32; // 30 deg
    let sin_a = 0.5f32;
    for y in 0..size {
        for x in 0..size {
            let nx = (x as f32 - center) / max_r;
            let ny = (y as f32 - center) / max_r;
            let rx = nx * cos_a - ny * sin_a;
            let ry = nx * sin_a + ny * cos_a;
            let wx = 1.0 - smoothstep(0.72, 0.88, rx.abs());
            let wy = 1.0 - smoothstep(0.18, 0.30, ry.abs());
            chisel_mask.push(clamp(wx * wy, 0.0, 1.0));
        }
    }
    let chisel = BrushAlpha {
        id: "chisel".to_string(),
        name: "Chisel".to_string(),
        width: size,
        height: size,
        mask: chisel_mask,
        attribution: attr,
    };

    vec![
        pixel_square,
        soft_round,
        grunge_speckle,
        splatter,
        scratch_lines,
        chisel,
    ]
}

impl BrushAlpha {
    pub fn sample(&self, u: f32, v: f32) -> f32 {
        if self.width == 0 || self.height == 0 || self.mask.is_empty() {
            return 0.0;
        }
        let u = clamp(u, 0.0, 1.0);
        let v = clamp(v, 0.0, 1.0);
        let fx = u * (self.width - 1) as f32;
        let fy = v * (self.height - 1) as f32;
        let x0 = (fx.floor() as u32).min(self.width - 1);
        let y0 = (fy.floor() as u32).min(self.height - 1);
        let x1 = (x0 + 1).min(self.width - 1);
        let y1 = (y0 + 1).min(self.height - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;

        let idx = |x: u32, y: u32| -> f32 {
            self.mask
                .get((y * self.width + x) as usize)
                .copied()
                .unwrap_or(0.0)
        };
        let c00 = idx(x0, y0);
        let c10 = idx(x1, y0);
        let c01 = idx(x0, y1);
        let c11 = idx(x1, y1);
        let a = c00 + (c10 - c00) * tx;
        let b = c01 + (c11 - c01) * tx;
        clamp(a + (b - a) * ty, 0.0, 1.0)
    }

    pub fn from_png_bytes(name: &str, bytes: &[u8], attribution: &str) -> Result<BrushAlpha, String> {
        let dyn_img = image::load_from_memory_with_format(bytes, ImageFormat::Png)
            .map_err(|e| format!("Failed to decode PNG brush alpha '{name}': {e}"))?;
        let rgba = dyn_img.to_rgba8();
        let (width, height) = rgba.dimensions();
        if width == 0 || height == 0 {
            return Err(format!("Brush alpha '{name}' has zero dimensions"));
        }

        let raw = rgba.as_raw();
        let pixel_count = (width as usize) * (height as usize);
        let mut min_a = 255u8;
        let mut max_rgb = 0u8;
        for px in raw.chunks_exact(4) {
            min_a = min_a.min(px[3]);
            max_rgb = max_rgb.max(px[0]).max(px[1]).max(px[2]);
        }

        let has_alpha_mask = min_a < 255;
        let mut mask = Vec::with_capacity(pixel_count);
        for px in raw.chunks_exact(4) {
            let a = px[3] as f32 / 255.0;
            let luma = (0.299 * px[0] as f32 + 0.587 * px[1] as f32 + 0.114 * px[2] as f32) / 255.0;
            let value = if has_alpha_mask {
                if max_rgb == 0 {
                    a
                } else {
                    luma * a
                }
            } else {
                luma
            };
            mask.push(clamp(value, 0.0, 1.0));
        }

        let clean_name = if name.trim().is_empty() {
            "Custom Alpha".to_string()
        } else {
            name.trim().to_string()
        };
        let clean_attr = if attribution.trim().is_empty() {
            "Imported PNG Alpha".to_string()
        } else {
            attribution.trim().to_string()
        };

        Ok(BrushAlpha {
            id: sanitize_id(&clean_name),
            name: clean_name,
            width,
            height,
            mask,
            attribution: clean_attr,
        })
    }

    pub fn from_png_file(path: &Path) -> Result<BrushAlpha, String> {
        let bytes = std::fs::read(path)
            .map_err(|e| format!("Failed to read brush alpha '{}': {e}", path.display()))?;
        let name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("custom_alpha");
        Self::from_png_bytes(name, &bytes, "User Imported PNG")
    }
}

impl TabletSettings {
    pub fn effective_pressure(&self, raw_pressure: f32) -> f32 {
        let raw = self.manual_pressure_override.unwrap_or(raw_pressure);
        let p = if raw.is_finite() {
            raw.clamp(0.0, 1.0)
        } else {
            1.0
        };
        let gamma = if self.curve_gamma.is_finite() && self.curve_gamma > 0.0 {
            self.curve_gamma.clamp(0.1, 4.0)
        } else {
            1.0
        };
        clamp(p.powf(gamma), 0.0, 1.0)
    }

    pub fn effective_size(&self, base_size: f32, raw_pressure: f32) -> f32 {
        let base = if base_size.is_finite() {
            base_size.max(1.0)
        } else {
            1.0
        };
        if !self.pressure_to_size {
            return base;
        }
        let p = self.effective_pressure(raw_pressure);
        let min_s = clamp(self.min_size_scale, 0.0, 1.0);
        let scale = min_s + (1.0 - min_s) * p;
        (base * scale).max(1.0)
    }

    pub fn effective_opacity(&self, base_opacity: f32, raw_pressure: f32) -> f32 {
        let base = clamp(base_opacity, 0.0, 1.0);
        if !self.pressure_to_opacity {
            return base;
        }
        let p = self.effective_pressure(raw_pressure);
        let min_o = clamp(self.min_opacity_scale, 0.0, 1.0);
        let scale = min_o + (1.0 - min_o) * p;
        clamp(base * scale, 0.0, 1.0)
    }

    pub fn smooth_point(&self, prev: [f32; 2], next: [f32; 2]) -> [f32; 2] {
        let s = clamp(self.smoothing, 0.0, 0.98);
        let px = if prev[0].is_finite() { prev[0] } else { next[0] };
        let py = if prev[1].is_finite() { prev[1] } else { next[1] };
        let nx = if next[0].is_finite() { next[0] } else { px };
        let ny = if next[1].is_finite() { next[1] } else { py };
        [px * s + nx * (1.0 - s), py * s + ny * (1.0 - s)]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{ImageBuffer, Rgba};

    #[test]
    fn bundled_alphas_has_all_six_cc0_packs() {
        let alphas = bundled_alphas();
        assert_eq!(alphas.len(), 6);
        let ids: Vec<&str> = alphas.iter().map(|a| a.id.as_str()).collect();
        assert_eq!(
            ids,
            vec![
                "pixel_square",
                "soft_round",
                "grunge_speckle",
                "splatter",
                "scratch_lines",
                "chisel"
            ]
        );
        for alpha in &alphas {
            assert_eq!(alpha.attribution, BUNDLED_ALPHA_ATTRIBUTION);
            assert_eq!(alpha.mask.len(), (alpha.width * alpha.height) as usize);
            assert!(alpha.mask.iter().all(|&v| v.is_finite() && (0.0..=1.0).contains(&v)));
            assert!(alpha.mask.iter().any(|&v| v > 0.5));
        }
    }

    #[test]
    fn png_alpha_import_round_trip() {
        let img = ImageBuffer::from_fn(8, 8, |x, y| {
            let v = if (2..=5).contains(&x) && (2..=5).contains(&y) {
                255
            } else {
                0
            };
            Rgba([v, v, v, 255])
        });
        let mut bytes = Vec::new();
        image::DynamicImage::ImageRgba8(img)
            .write_to(&mut std::io::Cursor::new(&mut bytes), ImageFormat::Png)
            .unwrap();

        let alpha = BrushAlpha::from_png_bytes("Test Stamp!", &bytes, "CC0 Test").unwrap();
        assert_eq!(alpha.id, "test_stamp");
        assert_eq!(alpha.width, 8);
        assert_eq!(alpha.height, 8);
        assert!(alpha.sample(0.5, 0.5) > 0.9);
        assert!(alpha.sample(0.0, 0.0) < 0.1);
    }

    #[test]
    fn tablet_pressure_and_smoothing() {
        let mut tablet = TabletSettings::default();
        tablet.curve_gamma = 2.0;
        assert!((tablet.effective_pressure(0.5) - 0.25).abs() < 1e-5);
        assert!(tablet.effective_size(10.0, 0.25) < tablet.effective_size(10.0, 1.0));
        assert!(tablet.effective_opacity(1.0, 0.25) < tablet.effective_opacity(1.0, 1.0));

        tablet.manual_pressure_override = Some(0.8);
        assert!((tablet.effective_pressure(0.1) - 0.64).abs() < 1e-5);

        let p = tablet.smooth_point([0.0, 0.0], [10.0, 20.0]);
        assert!(p[0] > 0.0 && p[0] < 10.0);
        assert!(p[1] > 0.0 && p[1] < 20.0);
    }
}
