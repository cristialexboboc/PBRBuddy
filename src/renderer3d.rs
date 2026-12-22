use std::path::Path;

use crate::math::{clamp, lerp, Vec3, Vec4};
use crate::types::{
    ChannelId, ChannelMask, EnvironmentLightingSpec, LightPreset, MeshData, PbrMaps,
    ProjectionMode, Viewport3DState, ViewportOptions,
};
pub use crate::types::{compute_viewport_metrics, ViewportMetrics};

#[derive(Clone, Copy)]
struct ClipVert {
    clip: Vec4,
    world_pos: Vec3,
    normal: Vec3,
    tangent: Vec4,
    uv: [f32; 2],
}

#[derive(Clone, Copy)]
struct SampledPbr {
    diffuse: [f32; 3],
    height: f32,
    normal: [f32; 3],
    roughness: f32,
    metallic: f32,
    ao: f32,
    emission: [f32; 3],
}

impl ClipVert {
    #[inline]
    fn lerp(self, other: Self, t: f32) -> Self {
        Self {
            clip: Vec4::new(
                lerp(self.clip.x, other.clip.x, t),
                lerp(self.clip.y, other.clip.y, t),
                lerp(self.clip.z, other.clip.z, t),
                lerp(self.clip.w, other.clip.w, t),
            ),
            world_pos: self.world_pos.lerp(other.world_pos, t),
            normal: self.normal.lerp(other.normal, t),
            tangent: Vec4::new(
                lerp(self.tangent.x, other.tangent.x, t),
                lerp(self.tangent.y, other.tangent.y, t),
                lerp(self.tangent.z, other.tangent.z, t),
                self.tangent.w,
            ),
            uv: [
                lerp(self.uv[0], other.uv[0], t),
                lerp(self.uv[1], other.uv[1], t),
            ],
        }
    }
}

/// Clips a triangle against `clip.z + clip.w >= 0` and `clip.w >= 1e-4`
/// (Sutherland-Hodgman against the near plane), returning 0, 1, or 2 triangles.
fn clip_triangle_near(v0: ClipVert, v1: ClipVert, v2: ClipVert) -> ([ [ClipVert; 3]; 2 ], usize) {
    let dist = |v: &ClipVert| -> f32 { (v.clip.z + v.clip.w).min(v.clip.w - 1e-4) };
    let input = [v0, v1, v2];
    let mut poly = [v0; 4];
    let mut count = 0usize;

    for i in 0..3 {
        let a = input[i];
        let b = input[(i + 1) % 3];
        let da = dist(&a);
        let db = dist(&b);
        let a_in = da >= 0.0;
        let b_in = db >= 0.0;

        if a_in && b_in {
            if count < 4 {
                poly[count] = b;
                count += 1;
            }
        } else if a_in && !b_in {
            let denom = da - db;
            let t = if denom.abs() > 1e-8 { (da / denom).clamp(0.0, 1.0) } else { 0.0 };
            if count < 4 {
                poly[count] = a.lerp(b, t);
                count += 1;
            }
        } else if !a_in && b_in {
            let denom = da - db;
            let t = if denom.abs() > 1e-8 { (da / denom).clamp(0.0, 1.0) } else { 0.0 };
            if count < 4 {
                poly[count] = a.lerp(b, t);
                count += 1;
            }
            if count < 4 {
                poly[count] = b;
                count += 1;
            }
        }
    }

    let mut tris = [[v0; 3]; 2];
    if count < 3 {
        return (tris, 0);
    }
    tris[0] = [poly[0], poly[1], poly[2]];
    if count == 4 {
        tris[1] = [poly[0], poly[2], poly[3]];
        (tris, 2)
    } else {
        (tris, 1)
    }
}

#[inline]
fn sample_texel(maps: &PbrMaps, x: usize, y: usize) -> SampledPbr {
    let w = maps.width as usize;
    let idx = y * w + x;
    let p = idx * 4;

    let diffuse = if p + 2 < maps.diffuse.len() {
        [
            maps.diffuse[p] as f32 / 255.0,
            maps.diffuse[p + 1] as f32 / 255.0,
            maps.diffuse[p + 2] as f32 / 255.0,
        ]
    } else {
        [0.5, 0.5, 0.5]
    };

    let height = maps.height_map.get(idx).copied().unwrap_or(0.5);
    let normal = maps.normal.get(idx).copied().unwrap_or([0.0, 0.0, 1.0]);
    let roughness = maps.roughness.get(idx).copied().unwrap_or(0.5);
    let metallic = maps.metallic.get(idx).copied().unwrap_or(0.0);
    let ao = maps.ao.get(idx).copied().unwrap_or(1.0);
    let emission = maps.emission.get(idx).copied().unwrap_or([0.0, 0.0, 0.0]);

    SampledPbr {
        diffuse,
        height,
        normal,
        roughness,
        metallic,
        ao,
        emission,
    }
}

fn sample_height_tiled(
    maps: &PbrMaps,
    mask: &ChannelMask,
    tu_raw: f32,
    tv_raw: f32,
    nearest: bool,
) -> f32 {
    if !mask.height {
        return 0.5;
    }
    let w = maps.width as usize;
    let h = maps.height as usize;
    if w == 0 || h == 0 || !tu_raw.is_finite() || !tv_raw.is_finite() {
        return 0.5;
    }

    let tu = tu_raw.rem_euclid(1.0);
    let tv = tv_raw.rem_euclid(1.0);
    if nearest || (w == 1 && h == 1) {
        let tx = ((tu * w as f32).floor() as usize).min(w - 1);
        let ty = ((tv * h as f32).floor() as usize).min(h - 1);
        maps.height_map.get(ty * w + tx).copied().unwrap_or(0.5)
    } else {
        let fx = tu * w as f32 - 0.5;
        let fy = tv * h as f32 - 0.5;
        let x0f = fx.floor();
        let y0f = fy.floor();
        let tx = fx - x0f;
        let ty = fy - y0f;

        let x0 = (x0f as isize).rem_euclid(w as isize) as usize;
        let y0 = (y0f as isize).rem_euclid(h as isize) as usize;
        let x1 = (x0 + 1) % w;
        let y1 = (y0 + 1) % h;

        let h00 = maps.height_map.get(y0 * w + x0).copied().unwrap_or(0.5);
        let h10 = maps.height_map.get(y0 * w + x1).copied().unwrap_or(0.5);
        let h01 = maps.height_map.get(y1 * w + x0).copied().unwrap_or(0.5);
        let h11 = maps.height_map.get(y1 * w + x1).copied().unwrap_or(0.5);
        lerp(lerp(h00, h10, tx), lerp(h01, h11, tx), ty)
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_parallax_uv(
    maps: &PbrMaps,
    mask: &ChannelMask,
    tu_raw: f32,
    tv_raw: f32,
    nearest: bool,
    view_ts: [f32; 3],
    scale: f32,
    steps: u32,
) -> (f32, f32) {
    if !mask.height || !scale.is_finite() || scale <= 0.0001 {
        return (tu_raw, tv_raw);
    }
    let ts_len = (view_ts[0] * view_ts[0] + view_ts[1] * view_ts[1] + view_ts[2] * view_ts[2]).sqrt();
    let (vx, vy, vnz) = if ts_len > 1e-6 {
        (view_ts[0] / ts_len, view_ts[1] / ts_len, view_ts[2] / ts_len)
    } else {
        (0.0, 0.0, 1.0)
    };
    let vz = vnz.max(0.15);
    let safe_steps = steps.clamp(4, 32);
    let min_layers = (safe_steps / 2).max(4) as f32;
    let max_layers = safe_steps as f32;
    let num_layers = lerp(max_layers, min_layers, vnz.abs().clamp(0.0, 1.0));
    let layer_depth = 1.0 / num_layers;
    let p_x = (vx / vz) * scale;
    let p_y = (vy / vz) * scale;
    let dx = p_x * layer_depth;
    let dy = p_y * layer_depth;

    let mut cur_u = tu_raw;
    let mut cur_v = tv_raw;
    let mut cur_layer = 0.0f32;
    let mut cur_depth = 1.0 - sample_height_tiled(maps, mask, cur_u, cur_v, nearest);
    let max_iter = num_layers.ceil() as u32;

    for _ in 0..max_iter.min(safe_steps) {
        if cur_layer >= cur_depth {
            break;
        }
        cur_u -= dx;
        cur_v -= dy;
        cur_layer += layer_depth;
        cur_depth = 1.0 - sample_height_tiled(maps, mask, cur_u, cur_v, nearest);
    }

    // Godot-style Deep Parallax binary search refinement (6 iterations)
    let mut half_dx = dx * 0.5;
    let mut half_dy = dy * 0.5;
    let mut half_layer = layer_depth * 0.5;
    cur_u += half_dx;
    cur_v += half_dy;
    cur_layer -= half_layer;
    for _ in 0..6 {
        half_dx *= 0.5;
        half_dy *= 0.5;
        half_layer *= 0.5;
        cur_depth = 1.0 - sample_height_tiled(maps, mask, cur_u, cur_v, nearest);
        if cur_depth > cur_layer {
            cur_u -= half_dx;
            cur_v -= half_dy;
            cur_layer += half_layer;
        } else {
            cur_u += half_dx;
            cur_v += half_dy;
            cur_layer -= half_layer;
        }
    }
    (cur_u, cur_v)
}

fn sample_maps_tiled(
    maps: &PbrMaps,
    mask: &ChannelMask,
    tu_raw: f32,
    tv_raw: f32,
    nearest: bool,
) -> SampledPbr {
    let w = maps.width as usize;
    let h = maps.height as usize;
    if w == 0 || h == 0 || !tu_raw.is_finite() || !tv_raw.is_finite() {
        return SampledPbr {
            diffuse: [0.5, 0.5, 0.5],
            height: 0.5,
            normal: [0.0, 0.0, 1.0],
            roughness: 0.5,
            metallic: 0.0,
            ao: 1.0,
            emission: [0.0, 0.0, 0.0],
        };
    }

    let tu = tu_raw.rem_euclid(1.0);
    let tv = tv_raw.rem_euclid(1.0);

    let mut out = if nearest || (w == 1 && h == 1) {
        let tx = ((tu * w as f32).floor() as usize).min(w - 1);
        let ty = ((tv * h as f32).floor() as usize).min(h - 1);
        sample_texel(maps, tx, ty)
    } else {
        let fx = tu * w as f32 - 0.5;
        let fy = tv * h as f32 - 0.5;
        let x0f = fx.floor();
        let y0f = fy.floor();
        let tx = fx - x0f;
        let ty = fy - y0f;

        let x0 = (x0f as isize).rem_euclid(w as isize) as usize;
        let y0 = (y0f as isize).rem_euclid(h as isize) as usize;
        let x1 = (x0 + 1) % w;
        let y1 = (y0 + 1) % h;

        let s00 = sample_texel(maps, x0, y0);
        let s10 = sample_texel(maps, x1, y0);
        let s01 = sample_texel(maps, x0, y1);
        let s11 = sample_texel(maps, x1, y1);

        let bilerp = |a: f32, b: f32, c: f32, d: f32| -> f32 {
            lerp(lerp(a, b, tx), lerp(c, d, tx), ty)
        };

        let nx = bilerp(s00.normal[0], s10.normal[0], s01.normal[0], s11.normal[0]);
        let ny = bilerp(s00.normal[1], s10.normal[1], s01.normal[1], s11.normal[1]);
        let nz = bilerp(s00.normal[2], s10.normal[2], s01.normal[2], s11.normal[2]);
        let n_len = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-6);

        SampledPbr {
            diffuse: [
                bilerp(s00.diffuse[0], s10.diffuse[0], s01.diffuse[0], s11.diffuse[0]),
                bilerp(s00.diffuse[1], s10.diffuse[1], s01.diffuse[1], s11.diffuse[1]),
                bilerp(s00.diffuse[2], s10.diffuse[2], s01.diffuse[2], s11.diffuse[2]),
            ],
            height: bilerp(s00.height, s10.height, s01.height, s11.height),
            normal: [nx / n_len, ny / n_len, nz / n_len],
            roughness: bilerp(s00.roughness, s10.roughness, s01.roughness, s11.roughness),
            metallic: bilerp(s00.metallic, s10.metallic, s01.metallic, s11.metallic),
            ao: bilerp(s00.ao, s10.ao, s01.ao, s11.ao),
            emission: [
                bilerp(s00.emission[0], s10.emission[0], s01.emission[0], s11.emission[0]),
                bilerp(s00.emission[1], s10.emission[1], s01.emission[1], s11.emission[1]),
                bilerp(s00.emission[2], s10.emission[2], s01.emission[2], s11.emission[2]),
            ],
        }
    };

    if !mask.diffuse {
        out.diffuse = [0.5, 0.5, 0.5];
    }
    if !mask.height {
        out.height = 0.5;
    }
    if !mask.normal {
        out.normal = [0.0, 0.0, 1.0];
    }
    if !mask.roughness {
        out.roughness = 0.5;
    }
    if !mask.metallic {
        out.metallic = 0.0;
    }
    if !mask.ao {
        out.ao = 1.0;
    }
    if !mask.emission {
        out.emission = [0.0, 0.0, 0.0];
    }
    out
}

#[inline]
fn to_u8(v: f32) -> u8 {
    clamp(v * 255.0, 0.0, 255.0).round() as u8
}

#[inline]
fn srgb_to_linear_f32(c: f32) -> f32 {
    let clamped = c.clamp(0.0, 1.0);
    if clamped <= 0.04045 {
        clamped / 12.92
    } else {
        ((clamped + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn linear_to_srgb_f32(c: f32) -> f32 {
    let x = c.max(0.0);
    if x <= 0.0031308 {
        (x * 12.92).clamp(0.0, 1.0)
    } else {
        (1.055 * x.powf(1.0 / 2.4) - 0.055).clamp(0.0, 1.0)
    }
}

#[inline]
fn aces_tonemap_f32(v: f32) -> f32 {
    let x = v.max(0.0);
    ((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)).clamp(0.0, 1.0)
}

#[inline]
fn env_brdf_approx(roughness: f32, ndotv: f32) -> [f32; 2] {
    let r0 = roughness * -1.0 + 1.0;
    let r1 = roughness * -0.0275 + 0.0425;
    let r2 = roughness * -0.572 + 1.04;
    let r3 = roughness * 0.022 - 0.04;
    let a004 = (r0 * r0).min((-9.28 * ndotv).exp2()) * r0 + r1;
    [-1.04 * a004 + r2, 1.04 * a004 + r3]
}

fn sample_godot_sky_linear(
    dir: Vec3,
    rough: f32,
    env_rot: f32,
    light_dir: Vec3,
    lc: [f32; 3],
    l_int: f32,
    env_spec: &EnvironmentLightingSpec,
) -> [f32; 3] {
    let (sn, cs) = env_rot.sin_cos();
    let rd = Vec3::new(dir.x * cs - dir.z * sn, dir.y, dir.x * sn + dir.z * cs).normalize_or(dir);

    let sky_top = env_spec.sky_top;
    let sky_horizon = env_spec.sky_horizon;
    let gnd_bottom = env_spec.ground_bottom;

    let sharp = if rd.y >= 0.0 {
        let t = rd.y.max(1e-5).powf(0.15);
        [
            lerp(sky_horizon[0], sky_top[0], t),
            lerp(sky_horizon[1], sky_top[1], t),
            lerp(sky_horizon[2], sky_top[2], t),
        ]
    } else {
        let t = (-rd.y).max(1e-5).powf(0.20);
        [
            lerp(sky_horizon[0], gnd_bottom[0], t),
            lerp(sky_horizon[1], gnd_bottom[1], t),
            lerp(sky_horizon[2], gnd_bottom[2], t),
        ]
    };

    let h_t = (rd.y * 0.5 + 0.5).clamp(0.0, 1.0);
    let hemi = [
        lerp(env_spec.hemi_low[0], env_spec.hemi_high[0], h_t),
        lerp(env_spec.hemi_low[1], env_spec.hemi_high[1], h_t),
        lerp(env_spec.hemi_low[2], env_spec.hemi_high[2], h_t),
    ];
    let az = lerp(
        (0.92 + 0.12 * rd.x + 0.08 * rd.z).clamp(0.78, 1.12),
        1.0,
        rough,
    );

    let sun_dot = dir.dot(light_dir).max(0.0);
    let sun_exp = lerp(96.0, 3.0, rough);
    let sun_glow = sun_dot.max(1e-5).powf(sun_exp) * lerp(0.55, 0.04, rough) * l_int;

    [
        lerp(sharp[0], hemi[0], rough * 0.70) * az + lc[0] * sun_glow,
        lerp(sharp[1], hemi[1], rough * 0.70) * az + lc[1] * sun_glow,
        lerp(sharp[2], hemi[2], rough * 0.70) * az + lc[2] * sun_glow,
    ]
}

#[inline]
fn compute_tbn(surf_n: Vec3, surf_t: Vec4) -> (Vec3, Vec3, Vec3) {
    let n = surf_n.normalize_or(Vec3::Y);
    let raw_t = surf_t.xyz();
    let t = (raw_t - n * n.dot(raw_t)).normalize_or(if n.x.abs() < 0.9 {
        Vec3::X
    } else {
        Vec3::Z
    });
    let b = n.cross(t) * if surf_t.w < 0.0 { -1.0 } else { 1.0 };
    (t, b, n)
}

#[inline]
fn shade_pixel(
    sampled: SampledPbr,
    surf_n: Vec3,
    surf_t: Vec4,
    view_dir: Vec3,
    light_dir: Vec3,
    state: &Viewport3DState,
    opts: &ViewportOptions,
) -> [u8; 3] {
    match state.solo {
        ChannelId::Diffuse => {
            return [
                to_u8(sampled.diffuse[0]),
                to_u8(sampled.diffuse[1]),
                to_u8(sampled.diffuse[2]),
            ];
        }
        ChannelId::Height => {
            let v = to_u8(sampled.height);
            return [v, v, v];
        }
        ChannelId::Normal => {
            return [
                to_u8(sampled.normal[0] * 0.5 + 0.5),
                to_u8(sampled.normal[1] * 0.5 + 0.5),
                to_u8(sampled.normal[2] * 0.5 + 0.5),
            ];
        }
        ChannelId::Roughness => {
            let v = to_u8(sampled.roughness);
            return [v, v, v];
        }
        ChannelId::Metallic => {
            let v = to_u8(sampled.metallic);
            return [v, v, v];
        }
        ChannelId::Ao => {
            let v = to_u8(sampled.ao);
            return [v, v, v];
        }
        ChannelId::Emission => {
            return [
                to_u8(sampled.emission[0]),
                to_u8(sampled.emission[1]),
                to_u8(sampled.emission[2]),
            ];
        }
        ChannelId::Final => {}
    }

    if state.light_preset == LightPreset::Unlit {
        return [
            to_u8(sampled.diffuse[0]),
            to_u8(sampled.diffuse[1]),
            to_u8(sampled.diffuse[2]),
        ];
    }

    // Tangent-space normal perturbation
    let (t, b, n) = compute_tbn(surf_n, surf_t);

    let world_n = (t * sampled.normal[0] + b * sampled.normal[1] + n * sampled.normal[2])
        .normalize_or(n);

    let rough = sampled.roughness.clamp(0.04, 1.0);
    let metal = sampled.metallic.clamp(0.0, 1.0);
    let ao = sampled.ao.clamp(0.0, 1.0);

    let albedo_lin = [
        srgb_to_linear_f32(sampled.diffuse[0]),
        srgb_to_linear_f32(sampled.diffuse[1]),
        srgb_to_linear_f32(sampled.diffuse[2]),
    ];
    let emi_lin = [
        srgb_to_linear_f32(sampled.emission[0]),
        srgb_to_linear_f32(sampled.emission[1]),
        srgb_to_linear_f32(sampled.emission[2]),
    ];
    let intensity = state.light_intensity.max(0.0);
    let lc = [
        srgb_to_linear_f32(state.light_color[0].clamp(0.0, 1.0)) * state.light_color[0].max(1.0),
        srgb_to_linear_f32(state.light_color[1].clamp(0.0, 1.0)) * state.light_color[1].max(1.0),
        srgb_to_linear_f32(state.light_color[2].clamp(0.0, 1.0)) * state.light_color[2].max(1.0),
    ];

    let ndotl = world_n.dot(light_dir).max(0.0);
    let ndotv = world_n.dot(view_dir).max(0.001);
    let h_vec = (light_dir + view_dir).normalize_or(world_n);
    let ndoth = world_n.dot(h_vec).max(0.0);
    let vdoth = view_dir.dot(h_vec).max(0.0);

    let pi = std::f32::consts::PI;
    let a = rough * rough;
    let a2 = (a * a).max(0.0001);
    let denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    let d_term = a2 / (pi * denom * denom).max(1e-6);

    let ggx_v = ndotl * (ndotv * ndotv * (1.0 - a2) + a2).sqrt();
    let ggx_l = ndotv * (ndotl * ndotl * (1.0 - a2) + a2).sqrt();
    let vis = 0.5 / (ggx_v + ggx_l).max(1e-5);

    let fresnel_pow = (1.0 - vdoth).max(0.0).powf(5.0);
    let f0 = [
        lerp(0.04, albedo_lin[0], metal),
        lerp(0.04, albedo_lin[1], metal),
        lerp(0.04, albedo_lin[2], metal),
    ];
    let f = [
        f0[0] + (1.0 - f0[0]) * fresnel_pow,
        f0[1] + (1.0 - f0[1]) * fresnel_pow,
        f0[2] + (1.0 - f0[2]) * fresnel_pow,
    ];
    let direct_scale = intensity * pi * ndotl;
    let dv = d_term * vis;
    let direct = [
        (((1.0 - f[0]) * (1.0 - metal) * albedo_lin[0] / pi) + dv * f[0]) * lc[0] * direct_scale,
        (((1.0 - f[1]) * (1.0 - metal) * albedo_lin[1] / pi) + dv * f[1]) * lc[1] * direct_scale,
        (((1.0 - f[2]) * (1.0 - metal) * albedo_lin[2] / pi) + dv * f[2]) * lc[2] * direct_scale,
    ];

    let refl_dir = (world_n * (2.0 * world_n.dot(view_dir)) - view_dir).normalize_or(world_n);
    let env_rot = if opts.env_rotation.is_finite() {
        opts.env_rotation
    } else {
        0.0
    };
    let env_spec = state.env_preset.spec();
    let spec_env = sample_godot_sky_linear(
        refl_dir,
        rough,
        env_rot,
        light_dir,
        lc,
        intensity,
        &env_spec,
    );
    let diff_env = sample_godot_sky_linear(
        world_n,
        1.0,
        env_rot,
        light_dir,
        lc,
        intensity,
        &env_spec,
    );

    let brdf_ab = env_brdf_approx(rough, ndotv);
    let spec_ao = ((ndotv + ao).max(1e-5).powf((-16.0 * rough - 1.0).exp2()) - 1.0 + ao).clamp(0.0, 1.0);
    let ibl_f_pow = (1.0 - ndotv).max(0.0).powf(5.0);
    let amb_base = if opts.ambient_strength.is_finite() {
        opts.ambient_strength.clamp(0.0, 1.5)
    } else {
        0.24
    };
    let env_energy = amb_base * (1.0 / 0.24);
    let exposure = if opts.exposure.is_finite() {
        opts.exposure.clamp(0.1, 4.0)
    } else {
        1.0
    };

    let mut out_rgb = [0u8; 3];
    for c in 0..3 {
        let spec_ibl = spec_env[c] * (f0[c] * brdf_ab[0] + brdf_ab[1]) * spec_ao;
        let f_ibl = f0[c] + ((1.0 - rough).max(f0[c]) - f0[c]) * ibl_f_pow;
        let diff_ibl = (1.0 - f_ibl) * (1.0 - metal) * albedo_lin[c] * diff_env[c] * ao;
        let hdr = (direct[c] + (diff_ibl + spec_ibl) * env_energy + emi_lin[c]) * exposure;
        out_rgb[c] = to_u8(linear_to_srgb_f32(aces_tonemap_f32(hdr)));
    }
    out_rgb
}

fn draw_wireframe_line(
    rgba: &mut [u8],
    z_buf: &[f32],
    w: usize,
    h: usize,
    p0: [f32; 3],
    p1: [f32; 3],
    color: [u8; 3],
) {
    let mut x0 = p0[0].round() as isize;
    let mut y0 = p0[1].round() as isize;
    let x1 = p1[0].round() as isize;
    let y1 = p1[1].round() as isize;

    let dx = (x1 - x0).abs();
    let dy = -(y1 - y0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;

    let total_steps = dx.max(-dy).max(1) as f32;
    let mut step = 0usize;
    let max_steps = (w + h) * 2;

    loop {
        if x0 >= 0 && x0 < w as isize && y0 >= 0 && y0 < h as isize {
            let t = (step as f32 / total_steps).clamp(0.0, 1.0);
            let z = lerp(p0[2], p1[2], t);
            let idx = (y0 as usize) * w + (x0 as usize);
            if z <= z_buf[idx] + 0.015 {
                let p = idx * 4;
                rgba[p] = ((rgba[p] as u16 + color[0] as u16 * 3) / 4) as u8;
                rgba[p + 1] = ((rgba[p + 1] as u16 + color[1] as u16 * 3) / 4) as u8;
                rgba[p + 2] = ((rgba[p + 2] as u16 + color[2] as u16 * 3) / 4) as u8;
            }
        }
        if x0 == x1 && y0 == y1 || step >= max_steps {
            break;
        }
        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            x0 += sx;
        }
        if e2 <= dx {
            err += dx;
            y0 += sy;
        }
        step += 1;
    }
}

/// Renders one or more `MeshData` meshes into an RGBA8 buffer (`width * height * 4`)
/// using a pure-Rust software PBR rasterizer.
pub fn render_scene_rgba(
    meshes: &[MeshData],
    maps: &PbrMaps,
    state: &Viewport3DState,
    width: u32,
    height: u32,
    bg_rgb: [u8; 3],
) -> Vec<u8> {
    render_scene_rgba_ex(
        meshes,
        maps,
        state,
        &ViewportOptions::default(),
        &ChannelMask::all(),
        width,
        height,
        bg_rgb,
    )
}

/// Extended software PBR rasterizer supporting `ViewportOptions` (exposure, ambient, env rotation)
/// and per-material `ChannelMask` neutral fallbacks.
#[allow(clippy::too_many_arguments)]
pub fn render_scene_rgba_ex(
    meshes: &[MeshData],
    maps: &PbrMaps,
    state: &Viewport3DState,
    viewport_opts: &ViewportOptions,
    material_channels: &ChannelMask,
    width: u32,
    height: u32,
    bg_rgb: [u8; 3],
) -> Vec<u8> {
    if width == 0 || height == 0 {
        return Vec::new();
    }
    let w = width as usize;
    let h = height as usize;
    let pixel_count = w * h;

    let mut rgba = Vec::with_capacity(pixel_count * 4);
    for _ in 0..pixel_count {
        rgba.extend_from_slice(&[bg_rgb[0], bg_rgb[1], bg_rgb[2], 255]);
    }
    let mut z_buf = vec![f32::INFINITY; pixel_count];

    let aspect = w as f32 / h as f32;
    let view = state.camera.view_matrix();
    let proj = state.camera.proj_matrix(aspect);
    let vp = proj.mul_mat4(&view);

    let eye_pos = state.camera.eye_position();
    let ortho_view_dir = -state.camera.forward_dir();
    let is_ortho = state.camera.projection == ProjectionMode::Orthographic;
    let light_dir = state.light_direction();
    let tiling = state.tiling.max(0.01);
    let nearest = state.nearest_filter;

    let mut wire_edges: Vec<([f32; 3], [f32; 3])> = Vec::new();
    let wf = w as f32;
    let hf = h as f32;

    for mesh in meshes {
        let double_sided = mesh.name.eq_ignore_ascii_case("Plane") || mesh.indices.len() <= 6;
        for tri in mesh.indices.chunks_exact(3) {
            let i0 = tri[0] as usize;
            let i1 = tri[1] as usize;
            let i2 = tri[2] as usize;
            if i0 >= mesh.vertices.len() || i1 >= mesh.vertices.len() || i2 >= mesh.vertices.len() {
                continue;
            }

            let make_cv = |v: &crate::types::Vertex| -> ClipVert {
                let wp = Vec3::from_array(v.position);
                ClipVert {
                    clip: vp.mul_vec4(Vec4::from_vec3(wp, 1.0)),
                    world_pos: wp,
                    normal: Vec3::from_array(v.normal),
                    tangent: Vec4::new(v.tangent[0], v.tangent[1], v.tangent[2], v.tangent[3]),
                    uv: v.uv,
                }
            };

            let (clipped_tris, tri_count) = clip_triangle_near(
                make_cv(&mesh.vertices[i0]),
                make_cv(&mesh.vertices[i1]),
                make_cv(&mesh.vertices[i2]),
            );

            for t_idx in 0..tri_count {
                let cv = &clipped_tris[t_idx];
                let inv_w = [1.0 / cv[0].clip.w, 1.0 / cv[1].clip.w, 1.0 / cv[2].clip.w];

                let mut sx = [0.0f32; 3];
                let mut sy = [0.0f32; 3];
                let mut sz = [0.0f32; 3];
                for k in 0..3 {
                    let nx = cv[k].clip.x * inv_w[k];
                    let ny = cv[k].clip.y * inv_w[k];
                    let nz = cv[k].clip.z * inv_w[k];
                    sx[k] = (nx * 0.5 + 0.5) * wf;
                    sy[k] = (0.5 - ny * 0.5) * hf;
                    sz[k] = nz;
                }

                let area = (sx[1] - sx[0]) * (sy[2] - sy[0]) - (sy[1] - sy[0]) * (sx[2] - sx[0]);
                if !area.is_finite() || area.abs() < 1e-4 {
                    continue;
                }
                if !double_sided && area > 0.0 {
                    continue;
                }
                let face_sign = if area > 0.0 { -1.0 } else { 1.0 };

                if state.show_wireframe {
                    wire_edges.push(([sx[0], sy[0], sz[0]], [sx[1], sy[1], sz[1]]));
                    wire_edges.push(([sx[1], sy[1], sz[1]], [sx[2], sy[2], sz[2]]));
                    wire_edges.push(([sx[2], sy[2], sz[2]], [sx[0], sy[0], sz[0]]));
                }

                let min_x = (sx[0].min(sx[1]).min(sx[2]).floor() as isize).max(0) as usize;
                let max_x =
                    (sx[0].max(sx[1]).max(sx[2]).ceil() as isize).min((w - 1) as isize);
                let min_y = (sy[0].min(sy[1]).min(sy[2]).floor() as isize).max(0) as usize;
                let max_y =
                    (sy[0].max(sy[1]).max(sy[2]).ceil() as isize).min((h - 1) as isize);

                if max_x < min_x as isize || max_y < min_y as isize {
                    continue;
                }
                let max_x = max_x as usize;
                let max_y = max_y as usize;

                let inv_area = 1.0 / area;

                // Pre-divide attributes by clip.w for perspective-correct interpolation
                let u_w = [cv[0].uv[0] * inv_w[0], cv[1].uv[0] * inv_w[1], cv[2].uv[0] * inv_w[2]];
                let v_w = [cv[0].uv[1] * inv_w[0], cv[1].uv[1] * inv_w[1], cv[2].uv[1] * inv_w[2]];
                let wp_w = [
                    cv[0].world_pos * inv_w[0],
                    cv[1].world_pos * inv_w[1],
                    cv[2].world_pos * inv_w[2],
                ];
                let n_w = [
                    cv[0].normal * inv_w[0],
                    cv[1].normal * inv_w[1],
                    cv[2].normal * inv_w[2],
                ];
                let t_w = [
                    cv[0].tangent.xyz() * inv_w[0],
                    cv[1].tangent.xyz() * inv_w[1],
                    cv[2].tangent.xyz() * inv_w[2],
                ];
                let t_hand = cv[0].tangent.w;

                for py in min_y..=max_y {
                    let cy = py as f32 + 0.5;
                    for px in min_x..=max_x {
                        let cx = px as f32 + 0.5;
                        let b0 = ((sx[1] - cx) * (sy[2] - cy) - (sy[1] - cy) * (sx[2] - cx))
                            * inv_area;
                        let b1 = ((sx[2] - cx) * (sy[0] - cy) - (sy[2] - cy) * (sx[0] - cx))
                            * inv_area;
                        let b2 = 1.0 - b0 - b1;

                        if b0 < -1e-4 || b1 < -1e-4 || b2 < -1e-4 {
                            continue;
                        }

                        let z_ndc = b0 * sz[0] + b1 * sz[1] + b2 * sz[2];
                        if !z_ndc.is_finite() || z_ndc < -1.0 || z_ndc > 1.0 {
                            continue;
                        }

                        let pix_idx = py * w + px;
                        if z_ndc >= z_buf[pix_idx] {
                            continue;
                        }

                        let iw = b0 * inv_w[0] + b1 * inv_w[1] + b2 * inv_w[2];
                        if !iw.is_finite() || iw <= 1e-8 {
                            continue;
                        }
                        let corr_w = 1.0 / iw;

                        z_buf[pix_idx] = z_ndc;

                        let u = (b0 * u_w[0] + b1 * u_w[1] + b2 * u_w[2]) * corr_w;
                        let v = (b0 * v_w[0] + b1 * v_w[1] + b2 * v_w[2]) * corr_w;
                        let world_pos = (wp_w[0] * b0 + wp_w[1] * b1 + wp_w[2] * b2) * corr_w;
                        let surf_n = (n_w[0] * b0 + n_w[1] * b1 + n_w[2] * b2) * (corr_w * face_sign);
                        let surf_t_xyz = (t_w[0] * b0 + t_w[1] * b1 + t_w[2] * b2) * corr_w;
                        let surf_t = Vec4::from_vec3(surf_t_xyz, t_hand);

                        let view_dir = if is_ortho {
                            ortho_view_dir
                        } else {
                            (eye_pos - world_pos).normalize_or(ortho_view_dir)
                        };

                        let (mut tu, mut tv) = (u * tiling, v * tiling);
                        if state.parallax_enabled
                            && state.parallax_scale.is_finite()
                            && state.parallax_scale > 0.0001
                        {
                            let (t, b, n) = compute_tbn(surf_n, surf_t);
                            let scale = state.parallax_scale.clamp(0.0, 0.15);
                            let (pu, pv) = apply_parallax_uv(
                                maps,
                                material_channels,
                                tu,
                                tv,
                                nearest,
                                [view_dir.dot(t), view_dir.dot(b), view_dir.dot(n)],
                                scale,
                                state.parallax_steps,
                            );
                            tu = pu;
                            tv = pv;
                        }

                        let sampled =
                            sample_maps_tiled(maps, material_channels, tu, tv, nearest);
                        let rgb = shade_pixel(
                            sampled,
                            surf_n,
                            surf_t,
                            view_dir,
                            light_dir,
                            state,
                            viewport_opts,
                        );

                        let d = pix_idx * 4;
                        rgba[d] = rgb[0];
                        rgba[d + 1] = rgb[1];
                        rgba[d + 2] = rgb[2];
                        rgba[d + 3] = 255;
                    }
                }
            }
        }
    }

    if state.show_wireframe {
        for (p0, p1) in wire_edges {
            draw_wireframe_line(&mut rgba, &z_buf, w, h, p0, p1, [196, 181, 80]);
        }
    }

    rgba
}

#[allow(clippy::too_many_arguments)]
pub fn capture_software_screenshot_rgba(
    meshes: &[MeshData],
    maps: &PbrMaps,
    state: &Viewport3DState,
    viewport_opts: &ViewportOptions,
    material_channels: &ChannelMask,
    width: u32,
    height: u32,
    bg_rgb: [u8; 3],
) -> Vec<u8> {
    let w = width.max(1);
    let h = height.max(1);
    render_scene_rgba_ex(
        meshes,
        maps,
        state,
        viewport_opts,
        material_channels,
        w,
        h,
        bg_rgb,
    )
}

pub fn encode_and_save_rgba(path: &Path, rgba: &[u8], w: u32, h: u32) -> Result<(), String> {
    if w == 0 || h == 0 {
        return Err("Screenshot dimensions must be non-zero".to_string());
    }
    let expected_len = (w as usize)
        .checked_mul(h as usize)
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| "Screenshot dimensions overflow".to_string())?;
    if rgba.len() != expected_len {
        return Err(format!(
            "Invalid RGBA buffer length: expected {expected_len}, got {}",
            rgba.len()
        ));
    }

    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    let fmt = match ext.as_str() {
        "png" => image::ImageFormat::Png,
        "jpg" | "jpeg" => image::ImageFormat::Jpeg,
        "bmp" => image::ImageFormat::Bmp,
        _ => {
            return Err(format!(
                "Unsupported screenshot image format '.{ext}' (expected .png, .jpg, .jpeg, or .bmp)"
            ));
        }
    };

    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| {
                format!("Failed to create directory {}: {e}", parent.display())
            })?;
        }
    }

    match fmt {
        image::ImageFormat::Png | image::ImageFormat::Bmp => {
            let img =
                image::ImageBuffer::<image::Rgba<u8>, Vec<u8>>::from_raw(w, h, rgba.to_vec())
                    .ok_or_else(|| "Invalid RGBA buffer for image encoding".to_string())?;
            img.save_with_format(path, fmt)
                .map_err(|e| format!("Failed to save screenshot {}: {e}", path.display()))
        }
        image::ImageFormat::Jpeg => {
            let mut rgb = Vec::with_capacity((w as usize) * (h as usize) * 3);
            for px in rgba.chunks_exact(4) {
                rgb.push(px[0]);
                rgb.push(px[1]);
                rgb.push(px[2]);
            }
            let img = image::ImageBuffer::<image::Rgb<u8>, Vec<u8>>::from_raw(w, h, rgb)
                .ok_or_else(|| "Invalid RGB buffer for JPEG encoding".to_string())?;
            img.save_with_format(path, image::ImageFormat::Jpeg)
                .map_err(|e| format!("Failed to save screenshot {}: {e}", path.display()))
        }
        _ => unreachable!(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::create_primitive;
    use crate::types::MeshPrimitive;

    fn make_test_maps() -> PbrMaps {
        let w = 16u32;
        let h = 16u32;
        let count = (w * h) as usize;
        let mut maps = PbrMaps::neutral(w, h);
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) as usize;
                let checker = ((x / 4 + y / 4) % 2) == 0;
                maps.diffuse[i * 4] = if checker { 200 } else { 60 };
                maps.diffuse[i * 4 + 1] = if checker { 120 } else { 90 };
                maps.diffuse[i * 4 + 2] = if checker { 50 } else { 140 };
                maps.diffuse[i * 4 + 3] = 255;
                maps.height_map[i] = if checker { 0.8 } else { 0.2 };
                maps.roughness[i] = if checker { 0.3 } else { 0.85 };
                maps.metallic[i] = if checker { 0.9 } else { 0.1 };
                maps.ao[i] = if checker { 1.0 } else { 0.4 };
            }
        }
        assert_eq!(maps.height_map.len(), count);
        maps
    }

    fn count_non_bg(buf: &[u8], bg: [u8; 3]) -> usize {
        buf.chunks_exact(4)
            .filter(|px| px[0] != bg[0] || px[1] != bg[1] || px[2] != bg[2])
            .count()
    }

    #[test]
    fn all_primitives_render_non_background_pixels() {
        let maps = make_test_maps();
        let state = Viewport3DState::default();
        let bg = [18, 20, 16];

        for prim in [
            MeshPrimitive::Cube,
            MeshPrimitive::Sphere,
            MeshPrimitive::Plane,
            MeshPrimitive::Cylinder,
            MeshPrimitive::Torus,
        ] {
            let mesh = create_primitive(prim);
            let img = render_scene_rgba(&[mesh], &maps, &state, 96, 96, bg);
            assert_eq!(img.len(), 96 * 96 * 4);
            let hits = count_non_bg(&img, bg);
            assert!(hits > 200, "{prim:?} only rasterized {hits} pixels");
        }
    }

    #[test]
    fn perspective_fov_and_ortho_scale_change_pixel_coverage() {
        let mesh = create_primitive(MeshPrimitive::Cube);
        let maps = make_test_maps();
        let bg = [10, 10, 10];

        let mut s_narrow = Viewport3DState::default();
        s_narrow.camera.fov_deg = 25.0;
        let mut s_wide = Viewport3DState::default();
        s_wide.camera.fov_deg = 95.0;

        let cov_narrow = count_non_bg(
            &render_scene_rgba(std::slice::from_ref(&mesh), &maps, &s_narrow, 96, 96, bg),
            bg,
        );
        let cov_wide = count_non_bg(
            &render_scene_rgba(std::slice::from_ref(&mesh), &maps, &s_wide, 96, 96, bg),
            bg,
        );
        assert!(cov_narrow > cov_wide);

        let mut s_ortho_close = Viewport3DState::default();
        s_ortho_close.camera.projection = ProjectionMode::Orthographic;
        s_ortho_close.camera.ortho_scale = 1.0;
        let mut s_ortho_far = Viewport3DState::default();
        s_ortho_far.camera.projection = ProjectionMode::Orthographic;
        s_ortho_far.camera.ortho_scale = 3.0;

        let o_close = count_non_bg(
            &render_scene_rgba(std::slice::from_ref(&mesh), &maps, &s_ortho_close, 96, 96, bg),
            bg,
        );
        let o_far = count_non_bg(
            &render_scene_rgba(&[mesh], &maps, &s_ortho_far, 96, 96, bg),
            bg,
        );
        assert!(o_close > o_far);
    }

    #[test]
    fn light_rotation_and_solo_modes_change_rendered_output() {
        let mesh = create_primitive(MeshPrimitive::Sphere);
        let maps = make_test_maps();
        let bg = [0, 0, 0];

        let s0 = Viewport3DState::default();
        let mut s1 = Viewport3DState::default();
        s1.rotate_light(1.8, -0.9);

        let r0 = render_scene_rgba(std::slice::from_ref(&mesh), &maps, &s0, 64, 64, bg);
        let r1 = render_scene_rgba(std::slice::from_ref(&mesh), &maps, &s1, 64, 64, bg);
        assert_ne!(r0, r1);

        let mut s_norm = Viewport3DState::default();
        s_norm.solo = ChannelId::Normal;
        let r_norm = render_scene_rgba(&[mesh], &maps, &s_norm, 64, 64, bg);
        assert_ne!(r0, r_norm);
    }

    #[test]
    fn wireframe_bilinear_and_tiling_affect_output() {
        let mesh = create_primitive(MeshPrimitive::Cube);
        let maps = make_test_maps();
        let bg = [20, 20, 20];

        let base_state = Viewport3DState::default();
        let base_img = render_scene_rgba(std::slice::from_ref(&mesh), &maps, &base_state, 64, 64, bg);

        let mut wire_state = base_state.clone();
        wire_state.show_wireframe = true;
        let wire_img = render_scene_rgba(std::slice::from_ref(&mesh), &maps, &wire_state, 64, 64, bg);
        assert_ne!(base_img, wire_img);

        let mut bilin_state = base_state.clone();
        bilin_state.nearest_filter = false;
        let bilin_img = render_scene_rgba(std::slice::from_ref(&mesh), &maps, &bilin_state, 64, 64, bg);
        assert_ne!(base_img, bilin_img);

        let mut tile_state = base_state;
        tile_state.tiling = 3.0;
        let tile_img = render_scene_rgba(&[mesh], &maps, &tile_state, 64, 64, bg);
        assert_ne!(base_img, tile_img);
    }

    #[test]
    fn pbr_ggx_roughness_metallic_and_ibl_behave_physically() {
        let state = Viewport3DState::default();
        let opts = ViewportOptions::default();
        let surf_n = Vec3::Y;
        let surf_t = Vec4::new(1.0, 0.0, 0.0, 1.0);
        let light_dir = state.light_direction();
        // View pointing near the half-vector so specular reflection is strong
        let view_dir = Vec3::new(0.0, 0.85, 0.52).normalize_or(Vec3::Y);

        let mk_sample = |roughness: f32, metallic: f32, ao: f32| SampledPbr {
            diffuse: [0.85, 0.85, 0.85],
            height: 0.5,
            normal: [0.0, 0.0, 1.0],
            roughness,
            metallic,
            ao,
            emission: [0.0, 0.0, 0.0],
        };

        // 1. Glossy (rough=0.1) vs Matte (rough=0.9) on specular grazing angle differs cleanly
        let glossy = shade_pixel(
            mk_sample(0.10, 0.0, 1.0),
            surf_n,
            surf_t,
            view_dir,
            light_dir,
            &state,
            &opts,
        );
        let matte = shade_pixel(
            mk_sample(0.90, 0.0, 1.0),
            surf_n,
            surf_t,
            view_dir,
            light_dir,
            &state,
            &opts,
        );
        assert_ne!(glossy, matte);

        // 2. Pure metal on shadow side reflects Godot ProceduralSky IBL (non-black!) & responds to env_rotation & AO
        let shadow_light = Vec3::new(0.0, -1.0, 0.0);
        let metal_lit_ibl = shade_pixel(
            mk_sample(0.20, 1.0, 1.0),
            Vec3::new(0.7, 0.7, 0.0).normalize_or(Vec3::Y),
            Vec4::new(0.0, 0.0, 1.0, 1.0),
            Vec3::new(-0.7, 0.7, 0.0).normalize_or(Vec3::Y),
            shadow_light,
            &state,
            &opts,
        );
        assert!(
            metal_lit_ibl[0] > 20 || metal_lit_ibl[1] > 20 || metal_lit_ibl[2] > 20,
            "pure metal should reflect sky IBL even when direct light is behind: {metal_lit_ibl:?}"
        );

        let mut opts_rot = opts.clone();
        opts_rot.env_rotation = 2.2;
        let metal_rot = shade_pixel(
            mk_sample(0.20, 1.0, 1.0),
            Vec3::new(0.7, 0.7, 0.0).normalize_or(Vec3::Y),
            Vec4::new(0.0, 0.0, 1.0, 1.0),
            Vec3::new(-0.7, 0.7, 0.0).normalize_or(Vec3::Y),
            shadow_light,
            &state,
            &opts_rot,
        );
        assert_ne!(metal_lit_ibl, metal_rot);

        let metal_occluded = shade_pixel(
            mk_sample(0.20, 1.0, 0.2),
            Vec3::new(0.7, 0.7, 0.0).normalize_or(Vec3::Y),
            Vec4::new(0.0, 0.0, 1.0, 1.0),
            Vec3::new(-0.7, 0.7, 0.0).normalize_or(Vec3::Y),
            shadow_light,
            &state,
            &opts,
        );
        assert!(metal_occluded[0] < metal_lit_ibl[0]);
    }
}
