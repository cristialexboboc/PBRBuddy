use serde::{Deserialize, Serialize};

use crate::math::{clamp, lerp, sanitize_f32};
use crate::types::BaseChannelOverrides;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum ProceduralPattern {
    #[default]
    DevGrid,
    BrickTile,
    FbmNoise,
    VoronoiStone,
    Checker,
    BrushedMetal,
}

impl ProceduralPattern {
    pub const ALL: [Self; 6] = [
        Self::DevGrid,
        Self::BrickTile,
        Self::FbmNoise,
        Self::VoronoiStone,
        Self::Checker,
        Self::BrushedMetal,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::DevGrid => "Dev Grid",
            Self::BrickTile => "Brick / Stone Tile",
            Self::FbmNoise => "FBM Noise",
            Self::VoronoiStone => "Voronoi Stone",
            Self::Checker => "Checker",
            Self::BrushedMetal => "Brushed Metal",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ProceduralGenOptions {
    pub pattern: ProceduralPattern,
    pub seed: u32,
    pub scale: f32,
    pub grid_divisions: u32,
    pub octaves: u32,
    pub mortar_width: f32,
    pub primary_color: [u8; 4],
    pub secondary_color: [u8; 4],
    pub mortar_or_line_color: [u8; 4],
    pub roughness_base: f32,
    pub roughness_variation: f32,
    pub height_contrast: f32,
}

impl Default for ProceduralGenOptions {
    fn default() -> Self {
        Self {
            pattern: ProceduralPattern::DevGrid,
            seed: 1337,
            scale: 4.0,
            grid_divisions: 4,
            octaves: 4,
            mortar_width: 0.08,
            primary_color: [148, 152, 158, 255],
            secondary_color: [108, 114, 122, 255],
            mortar_or_line_color: [224, 176, 56, 255],
            roughness_base: 0.55,
            roughness_variation: 0.20,
            height_contrast: 0.85,
        }
    }
}

impl ProceduralGenOptions {
    pub fn sanitize_finite(&mut self) {
        let d = Self::default();
        self.scale = sanitize_f32(self.scale, d.scale, 1.0, 64.0);
        self.grid_divisions = self.grid_divisions.clamp(1, 32);
        self.octaves = self.octaves.clamp(1, 8);
        self.mortar_width = sanitize_f32(self.mortar_width, d.mortar_width, 0.01, 0.40);
        self.roughness_base = sanitize_f32(self.roughness_base, d.roughness_base, 0.04, 1.0);
        self.roughness_variation =
            sanitize_f32(self.roughness_variation, d.roughness_variation, 0.0, 0.96);
        self.height_contrast = sanitize_f32(self.height_contrast, d.height_contrast, 0.0, 1.0);
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct GeneratedPattern {
    pub diffuse: Vec<u8>,
    pub height: Vec<f32>,
    pub roughness: Vec<f32>,
}

impl GeneratedPattern {
    /// Packs generated height (16-bit R16 LE, `count * 2` bytes) and roughness (ORM G-channel,
    /// AO=255, Metallic=0) for direct assignment to a Base layer's `base_overrides`.
    pub fn to_base_overrides(&self) -> BaseChannelOverrides {
        let count = self.height.len();
        if count == 0 || self.roughness.len() != count {
            return BaseChannelOverrides::default();
        }
        let mut h_bytes = Vec::with_capacity(count * 2);
        let mut orm_bytes = Vec::with_capacity(count * 4);
        for i in 0..count {
            let hq = (clamp(self.height[i], 0.0, 1.0) * 65535.0).round() as u16;
            h_bytes.extend_from_slice(&hq.to_le_bytes());
            let r8 = (clamp(self.roughness[i], 0.04, 1.0) * 255.0).round() as u8;
            orm_bytes.extend_from_slice(&[255, r8, 0, 255]);
        }
        BaseChannelOverrides {
            height: Some(h_bytes),
            normal: None,
            orm: Some(orm_bytes),
            emission: None,
        }
    }
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    if (edge1 - edge0).abs() <= 1e-6 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn quintic(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline]
fn hash_u32(x: i32, y: i32, period_x: i32, period_y: i32, seed: u32) -> f32 {
    let px = period_x.max(1);
    let py = period_y.max(1);
    let wx = x.rem_euclid(px) as u32;
    let wy = y.rem_euclid(py) as u32;
    let mut h = wx
        .wrapping_mul(374_761_393)
        .wrapping_add(wy.wrapping_mul(668_265_263))
        .wrapping_add((seed ^ 0x9E37_79B9).wrapping_mul(2_246_822_519));
    h ^= 0x85EB_CA6B;
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    h ^= h >> 16;
    (h & 0x00FF_FFFF) as f32 / 16_777_215.0
}

#[inline]
fn periodic_value_noise(u: f32, v: f32, px: i32, py: i32, seed: u32) -> f32 {
    let p_x = px.max(1);
    let p_y = py.max(1);
    let fx = u * p_x as f32;
    let fy = v * p_y as f32;
    let ix = fx.floor() as i32;
    let iy = fy.floor() as i32;
    let tx = quintic(fx - ix as f32);
    let ty = quintic(fy - iy as f32);

    let v00 = hash_u32(ix, iy, p_x, p_y, seed);
    let v10 = hash_u32(ix + 1, iy, p_x, p_y, seed);
    let v01 = hash_u32(ix, iy + 1, p_x, p_y, seed);
    let v11 = hash_u32(ix + 1, iy + 1, p_x, p_y, seed);

    let top = lerp(v00, v10, tx);
    let bot = lerp(v01, v11, tx);
    lerp(top, bot, ty)
}

#[inline]
fn lerp_rgba(a: [u8; 4], b: [u8; 4], t: f32) -> [u8; 4] {
    let tc = clamp(t, 0.0, 1.0);
    [
        lerp(a[0] as f32, b[0] as f32, tc).round().clamp(0.0, 255.0) as u8,
        lerp(a[1] as f32, b[1] as f32, tc).round().clamp(0.0, 255.0) as u8,
        lerp(a[2] as f32, b[2] as f32, tc).round().clamp(0.0, 255.0) as u8,
        lerp(a[3] as f32, b[3] as f32, tc).round().clamp(0.0, 255.0) as u8,
    ]
}

/// Generates a deterministic, mathematically seamless procedural PBR texture set
/// (`diffuse` RGBA8, `height` `[0.0, 1.0]`, `roughness` `[0.04, 1.0]`).
pub fn generate_procedural_pbr(
    width: u32,
    height: u32,
    opts: &ProceduralGenOptions,
) -> GeneratedPattern {
    if width == 0 || height == 0 {
        return GeneratedPattern {
            diffuse: Vec::new(),
            height: Vec::new(),
            roughness: Vec::new(),
        };
    }

    let mut o = opts.clone();
    o.sanitize_finite();

    let count = (width as usize).saturating_mul(height as usize);
    let mut diffuse = vec![0u8; count * 4];
    let mut height_map = vec![0.5f32; count];
    let mut roughness = vec![o.roughness_base; count];

    let inv_w = 1.0 / width as f32;
    let inv_h = 1.0 / height as f32;

    match o.pattern {
        ProceduralPattern::DevGrid => {
            let divs = o.grid_divisions.max(1) as f32;
            let sub = divs * 2.0;
            let maj_half = (o.mortar_width * 0.5).max(0.015);
            let min_half = (o.mortar_width * 0.22).max(0.006);

            for y in 0..height {
                let v = y as f32 * inv_h;
                let dv = (v * divs).fract();
                let dist_maj_v = dv.min(1.0 - dv);
                let sdv = (v * sub).fract();
                let dist_min_v = sdv.min(1.0 - sdv);
                let cv = (v * sub).floor() as i32;

                for x in 0..width {
                    let u = x as f32 * inv_w;
                    let du = (u * divs).fract();
                    let dist_maj = du.min(1.0 - du).min(dist_maj_v);
                    let sdu = (u * sub).fract();
                    let dist_min = sdu.min(1.0 - sdu).min(dist_min_v);
                    let cu = (u * sub).floor() as i32;
                    let is_a = (cu + cv).rem_euclid(2) == 0;

                    let maj_w = 1.0 - smoothstep(maj_half * 0.5, maj_half, dist_maj);
                    let min_w = (1.0 - smoothstep(min_half * 0.5, min_half, dist_min)) * (1.0 - maj_w);

                    let cell_col = if is_a {
                        o.primary_color
                    } else {
                        o.secondary_color
                    };
                    let with_min = lerp_rgba(cell_col, o.mortar_or_line_color, min_w * 0.55);
                    let final_col = lerp_rgba(with_min, o.mortar_or_line_color, maj_w);

                    let idx = (y as usize) * (width as usize) + (x as usize);
                    diffuse[idx * 4..idx * 4 + 4].copy_from_slice(&final_col);

                    let groove = maj_w.max(min_w * 0.5);
                    let tile_h = if is_a { 0.80 } else { 0.70 };
                    let raw_h = lerp(tile_h, 0.15, groove);
                    height_map[idx] =
                        clamp(0.5 + (raw_h - 0.5) * o.height_contrast, 0.0, 1.0);
                    roughness[idx] = clamp(
                        o.roughness_base + (groove * 0.45 - 0.15) * o.roughness_variation,
                        0.04,
                        1.0,
                    );
                }
            }
        }
        ProceduralPattern::BrickTile => {
            let cols = o.grid_divisions.max(1) as i32;
            let rows = cols * 2;
            let mw_u = (o.mortar_width * 0.5).max(0.01);
            let mw_v = o.mortar_width.max(0.02);
            let micro_px = (cols * 4).min(512);
            let micro_py = (rows * 4).min(512);

            for y in 0..height {
                let v = y as f32 * inv_h;
                let vy = v * rows as f32;
                let ry = vy.floor() as i32;
                let ry_w = ry.rem_euclid(rows);
                let stag = if ry.rem_euclid(2) == 1 { 0.5 } else { 0.0 };
                let lv = vy.fract();
                let dv = lv.min(1.0 - lv);

                for x in 0..width {
                    let u = x as f32 * inv_w;
                    let ux = u * cols as f32 + stag;
                    let rx = (ux.floor() as i32).rem_euclid(cols);
                    let lu = ux.fract();
                    let du = lu.min(1.0 - lu);

                    let edge_ratio = (du / mw_u).min(dv / mw_v);
                    let brick_mask = smoothstep(0.35, 1.0, edge_ratio);

                    let bh = hash_u32(rx, ry_w, cols, rows, o.seed);
                    let micro = periodic_value_noise(
                        u,
                        v,
                        micro_px,
                        micro_py,
                        o.seed ^ 0xA5A5_1234,
                    );
                    let brick_col = lerp_rgba(
                        o.primary_color,
                        o.secondary_color,
                        clamp(bh * 0.8 + micro * 0.2, 0.0, 1.0),
                    );
                    let final_col = lerp_rgba(o.mortar_or_line_color, brick_col, brick_mask);

                    let idx = (y as usize) * (width as usize) + (x as usize);
                    diffuse[idx * 4..idx * 4 + 4].copy_from_slice(&final_col);

                    let brick_h = 0.68 + (bh - 0.5) * 0.22 + (micro - 0.5) * 0.12;
                    let raw_h = lerp(0.15, brick_h, brick_mask);
                    height_map[idx] =
                        clamp(0.5 + (raw_h - 0.5) * o.height_contrast, 0.0, 1.0);
                    roughness[idx] = clamp(
                        o.roughness_base
                            + ((1.0 - brick_mask) * 0.45 + (micro - 0.5) * 0.35)
                                * o.roughness_variation,
                        0.04,
                        1.0,
                    );
                }
            }
        }
        ProceduralPattern::FbmNoise => {
            let base_freq = o.scale.round().clamp(1.0, 64.0) as i32;
            let octaves = o.octaves.clamp(1, 8);

            for y in 0..height {
                let v = y as f32 * inv_h;
                for x in 0..width {
                    let u = x as f32 * inv_w;
                    let mut sum = 0.0f32;
                    let mut amp = 1.0f32;
                    let mut amp_total = 0.0f32;
                    for oct in 0..octaves {
                        let freq = base_freq.saturating_mul(1 << oct).min(1024);
                        let n = periodic_value_noise(
                            u,
                            v,
                            freq,
                            freq,
                            o.seed.wrapping_add(oct.wrapping_mul(1013)),
                        );
                        sum += n * amp;
                        amp_total += amp;
                        amp *= 0.5;
                    }
                    let val = clamp(sum / amp_total.max(1e-6), 0.0, 1.0);
                    let final_col = lerp_rgba(o.secondary_color, o.primary_color, val);

                    let idx = (y as usize) * (width as usize) + (x as usize);
                    diffuse[idx * 4..idx * 4 + 4].copy_from_slice(&final_col);
                    height_map[idx] = clamp(0.5 + (val - 0.5) * o.height_contrast, 0.0, 1.0);
                    roughness[idx] = clamp(
                        o.roughness_base + (0.5 - val) * o.roughness_variation,
                        0.04,
                        1.0,
                    );
                }
            }
        }
        ProceduralPattern::VoronoiStone => {
            let cells = o.scale.round().clamp(1.0, 32.0) as i32;
            let grain_freq = (cells * 4).min(512);

            for y in 0..height {
                let v = y as f32 * inv_h;
                let py = v * cells as f32;
                let iy = py.floor() as i32;

                for x in 0..width {
                    let u = x as f32 * inv_w;
                    let px = u * cells as f32;
                    let ix = px.floor() as i32;

                    let mut d1 = f32::INFINITY;
                    let mut d2 = f32::INFINITY;
                    let mut best_cx = 0i32;
                    let mut best_cy = 0i32;

                    let range = if cells >= 3 { 2 } else { 1 };
                    for dy in -range..=range {
                        let cy = iy + dy;
                        let wcy = cy.rem_euclid(cells);
                        for dx in -range..=range {
                            let cx = ix + dx;
                            let wcx = cx.rem_euclid(cells);
                            let jx = hash_u32(wcx, wcy, cells, cells, o.seed);
                            let jy = hash_u32(wcx, wcy, cells, cells, o.seed ^ 0x6A09_E667);
                            let fx = cx as f32 + 0.15 + 0.7 * jx;
                            let fy = cy as f32 + 0.15 + 0.7 * jy;
                            let dist = ((fx - px) * (fx - px) + (fy - py) * (fy - py)).sqrt();
                            if dist < d1 {
                                d2 = d1;
                                d1 = dist;
                                best_cx = wcx;
                                best_cy = wcy;
                            } else if dist < d2 {
                                d2 = dist;
                            }
                        }
                    }

                    let edge = (d2 - d1).max(0.0);
                    let stone_mask =
                        smoothstep(o.mortar_width * 0.35, o.mortar_width * 1.15, edge);
                    let cell_h =
                        hash_u32(best_cx, best_cy, cells, cells, o.seed ^ 0x517C_C1B7);
                    let grain = periodic_value_noise(
                        u,
                        v,
                        grain_freq,
                        grain_freq,
                        o.seed ^ 0x3C6E_F372,
                    );
                    let stone_col = lerp_rgba(
                        o.secondary_color,
                        o.primary_color,
                        clamp(cell_h * 0.75 + grain * 0.25, 0.0, 1.0),
                    );
                    let final_col = lerp_rgba(o.mortar_or_line_color, stone_col, stone_mask);

                    let idx = (y as usize) * (width as usize) + (x as usize);
                    diffuse[idx * 4..idx * 4 + 4].copy_from_slice(&final_col);

                    let dome = (1.0 - clamp(d1 / 0.85, 0.0, 1.0)) * 0.15;
                    let raw_h = lerp(
                        0.15,
                        0.60 + (cell_h - 0.5) * 0.22 + dome + (grain - 0.5) * 0.10,
                        stone_mask,
                    );
                    height_map[idx] =
                        clamp(0.5 + (raw_h - 0.5) * o.height_contrast, 0.0, 1.0);
                    roughness[idx] = clamp(
                        o.roughness_base
                            + ((1.0 - stone_mask) * 0.45 + (grain - 0.5) * 0.30)
                                * o.roughness_variation,
                        0.04,
                        1.0,
                    );
                }
            }
        }
        ProceduralPattern::Checker => {
            let cells = (o.grid_divisions.max(1) * 2) as f32;
            let bevel_w = (o.mortar_width * 0.5).max(0.02);

            for y in 0..height {
                let v = y as f32 * inv_h;
                let vy = v * cells;
                let cv = vy.floor() as i32;
                let lv = vy.fract();
                let dv = lv.min(1.0 - lv);

                for x in 0..width {
                    let u = x as f32 * inv_w;
                    let ux = u * cells;
                    let cu = ux.floor() as i32;
                    let lu = ux.fract();
                    let du = lu.min(1.0 - lu);

                    let is_a = (cu + cv).rem_euclid(2) == 0;
                    let bevel = smoothstep(0.0, bevel_w, du.min(dv));
                    let tile_col = if is_a {
                        o.primary_color
                    } else {
                        o.secondary_color
                    };
                    let final_col =
                        lerp_rgba(tile_col, o.mortar_or_line_color, (1.0 - bevel) * 0.35);

                    let idx = (y as usize) * (width as usize) + (x as usize);
                    diffuse[idx * 4..idx * 4 + 4].copy_from_slice(&final_col);

                    let raw_h = if is_a { 0.78 } else { 0.38 } - (1.0 - bevel) * 0.18;
                    height_map[idx] =
                        clamp(0.5 + (raw_h - 0.5) * o.height_contrast, 0.0, 1.0);
                    roughness[idx] = clamp(
                        o.roughness_base
                            + (if is_a { -0.25 } else { 0.25 } + (1.0 - bevel) * 0.20)
                                * o.roughness_variation,
                        0.04,
                        1.0,
                    );
                }
            }
        }
        ProceduralPattern::BrushedMetal => {
            let fx = o.scale.round().clamp(1.0, 16.0) as i32;
            let fy = (fx * 16).clamp(16, 512);
            let fy_half = (fy / 2).max(1);

            for y in 0..height {
                let v = y as f32 * inv_h;
                for x in 0..width {
                    let u = x as f32 * inv_w;
                    let n1 = periodic_value_noise(u, v, fx, fy, o.seed);
                    let n2 = periodic_value_noise(u, v, fx, fy_half, o.seed.wrapping_add(77));
                    let harm = (std::f32::consts::TAU * fy as f32 * v + 3.0 * n2).sin() * 0.5 + 0.5;
                    let val = clamp(0.65 * n1 + 0.35 * harm, 0.0, 1.0);
                    let final_col = lerp_rgba(o.secondary_color, o.primary_color, val);

                    let idx = (y as usize) * (width as usize) + (x as usize);
                    diffuse[idx * 4..idx * 4 + 4].copy_from_slice(&final_col);
                    height_map[idx] =
                        clamp(0.5 + (val - 0.5) * 0.6 * o.height_contrast, 0.0, 1.0);
                    roughness[idx] = clamp(
                        o.roughness_base + (val - 0.5) * o.roughness_variation,
                        0.04,
                        1.0,
                    );
                }
            }
        }
    }

    GeneratedPattern {
        diffuse,
        height: height_map,
        roughness,
    }
}
