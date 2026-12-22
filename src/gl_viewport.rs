use std::collections::HashSet;
use std::sync::{Arc, Mutex};

use eframe::egui_glow;
use eframe::glow::{self, HasContext as _};

use crate::math::Mat4;
use crate::types::{
    compute_viewport_metrics, ChannelId, ChannelMask, EnvironmentPreset, LightPreset, MeshData,
    PbrMaps, ProjectionMode, Viewport3DState, ViewportMetrics, ViewportOptions,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GlSubMeshMeta {
    pub name: String,
    pub index_count: usize,
    pub is_double_sided: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GlDrawParams {
    pub metrics: ViewportMetrics,
    pub view: Mat4,
    pub proj: Mat4,
    pub mvp: Mat4,
    pub view_cols: [f32; 16],
    pub proj_cols: [f32; 16],
    pub mvp_cols: [f32; 16],
    pub eye_pos: [f32; 3],
    pub ortho_view_dir: [f32; 3],
    pub is_ortho: bool,
    pub light_dir: [f32; 3],
    pub light_color: [f32; 3],
    pub light_intensity: f32,
    pub exposure: f32,
    pub ambient_strength: f32,
    pub env_rotation: f32,
    pub is_unlit: bool,
    pub solo_mode: i32,
    pub tiling: f32,
    pub nearest_filter: bool,
    pub show_wireframe: bool,
    pub env_preset: EnvironmentPreset,
    pub parallax_enabled: bool,
    pub parallax_scale: f32,
    pub parallax_steps: u32,
    pub bg_rgba: [f32; 4],
    pub submeshes: Vec<GlSubMeshMeta>,
}

#[inline]
pub fn channel_to_solo_mode(ch: ChannelId) -> i32 {
    match ch {
        ChannelId::Final => 0,
        ChannelId::Diffuse => 1,
        ChannelId::Height => 2,
        ChannelId::Normal => 3,
        ChannelId::Roughness => 4,
        ChannelId::Metallic => 5,
        ChannelId::Ao => 6,
        ChannelId::Emission => 7,
    }
}

#[inline]
pub fn is_mesh_double_sided(mesh: &MeshData) -> bool {
    mesh.name.eq_ignore_ascii_case("Plane") || mesh.indices.len() <= 6
}

pub fn build_gl_draw_params_ex(
    meshes: &[MeshData],
    viewport: &Viewport3DState,
    viewport_opts: &ViewportOptions,
    metrics: ViewportMetrics,
    bg_rgb: [u8; 3],
) -> GlDrawParams {
    let view = viewport.camera.view_matrix();
    let proj = viewport.camera.proj_matrix(metrics.aspect_ratio);
    let mvp = proj.mul_mat4(&view);

    let submeshes = meshes
        .iter()
        .map(|m| GlSubMeshMeta {
            name: m.name.clone(),
            index_count: m.indices.len(),
            is_double_sided: is_mesh_double_sided(m),
        })
        .collect();

    GlDrawParams {
        metrics,
        view,
        proj,
        mvp,
        view_cols: view.to_cols_array(),
        proj_cols: proj.to_cols_array(),
        mvp_cols: mvp.to_cols_array(),
        eye_pos: viewport.camera.eye_position().to_array(),
        ortho_view_dir: (-viewport.camera.forward_dir()).to_array(),
        is_ortho: viewport.camera.projection == ProjectionMode::Orthographic,
        light_dir: viewport.light_direction().to_array(),
        light_color: viewport.light_color,
        light_intensity: viewport.light_intensity.max(0.0),
        exposure: if viewport_opts.exposure.is_finite() {
            viewport_opts.exposure.clamp(0.1, 4.0)
        } else {
            1.0
        },
        ambient_strength: if viewport_opts.ambient_strength.is_finite() {
            viewport_opts.ambient_strength.clamp(0.0, 1.5)
        } else {
            0.24
        },
        env_rotation: if viewport_opts.env_rotation.is_finite() {
            viewport_opts.env_rotation
        } else {
            0.0
        },
        is_unlit: viewport.light_preset == LightPreset::Unlit,
        solo_mode: channel_to_solo_mode(viewport.solo),
        tiling: viewport.tiling.max(0.01),
        nearest_filter: viewport.nearest_filter,
        show_wireframe: viewport.show_wireframe,
        env_preset: viewport.env_preset,
        parallax_enabled: viewport.parallax_enabled,
        parallax_scale: if viewport.parallax_scale.is_finite() {
            viewport.parallax_scale.clamp(0.0, 0.15)
        } else {
            0.04
        },
        parallax_steps: viewport.parallax_steps.clamp(4, 32),
        bg_rgba: [
            bg_rgb[0] as f32 / 255.0,
            bg_rgb[1] as f32 / 255.0,
            bg_rgb[2] as f32 / 255.0,
            1.0,
        ],
        submeshes,
    }
}

pub fn build_gl_draw_params(
    meshes: &[MeshData],
    viewport: &Viewport3DState,
    metrics: ViewportMetrics,
    bg_rgb: [u8; 3],
) -> GlDrawParams {
    build_gl_draw_params_ex(meshes, viewport, &ViewportOptions::default(), metrics, bg_rgb)
}

#[derive(Debug, Clone, PartialEq)]
pub struct PackedGlSubMesh {
    pub name: String,
    /// Interleaved floats per vertex: `[pos(3), normal(3), uv(2), tangent(4)]` = 12 floats (48 bytes).
    pub vertices: Vec<f32>,
    pub vertex_count: usize,
    pub indices: Vec<u32>,
    pub wire_indices: Vec<u32>,
    pub is_double_sided: bool,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct PackedGlMeshes {
    pub submeshes: Vec<PackedGlSubMesh>,
    pub total_vertices: usize,
    pub total_triangles: usize,
    pub total_wire_edges: usize,
}

/// Extracts unique undirected wireframe edge pairs `(a.min(b), a.max(b))` for `GL_LINES`.
pub fn pack_wireframe_edges(indices: &[u32]) -> Vec<u32> {
    let mut seen = HashSet::with_capacity(indices.len());
    let mut edges = Vec::with_capacity(indices.len() * 2);
    for tri in indices.chunks_exact(3) {
        let pairs = [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])];
        for (a, b) in pairs {
            if a == b {
                continue;
            }
            let key = (a.min(b), a.max(b));
            if seen.insert(key) {
                edges.push(key.0);
                edges.push(key.1);
            }
        }
    }
    edges
}

#[inline]
fn finite_or(v: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        v
    } else {
        fallback
    }
}

/// Packs one or more `MeshData` meshes into interleaved vertex/index/wireframe buffers.
pub fn pack_mesh_buffers(meshes: &[MeshData]) -> PackedGlMeshes {
    let mut out = PackedGlMeshes::default();
    for mesh in meshes {
        let v_len = mesh.vertices.len();
        let mut verts = Vec::with_capacity(v_len * 12);
        for v in &mesh.vertices {
            verts.push(finite_or(v.position[0], 0.0));
            verts.push(finite_or(v.position[1], 0.0));
            verts.push(finite_or(v.position[2], 0.0));
            verts.push(finite_or(v.normal[0], 0.0));
            verts.push(finite_or(v.normal[1], 1.0));
            verts.push(finite_or(v.normal[2], 0.0));
            verts.push(finite_or(v.uv[0], 0.0));
            verts.push(finite_or(v.uv[1], 0.0));
            verts.push(finite_or(v.tangent[0], 1.0));
            verts.push(finite_or(v.tangent[1], 0.0));
            verts.push(finite_or(v.tangent[2], 0.0));
            verts.push(finite_or(v.tangent[3], 1.0));
        }

        let mut tri_indices = Vec::with_capacity(mesh.indices.len());
        for tri in mesh.indices.chunks_exact(3) {
            if (tri[0] as usize) < v_len
                && (tri[1] as usize) < v_len
                && (tri[2] as usize) < v_len
            {
                tri_indices.push(tri[0]);
                tri_indices.push(tri[1]);
                tri_indices.push(tri[2]);
            }
        }

        let wire_indices = pack_wireframe_edges(&tri_indices);
        out.total_vertices += v_len;
        out.total_triangles += tri_indices.len() / 3;
        out.total_wire_edges += wire_indices.len() / 2;

        out.submeshes.push(PackedGlSubMesh {
            name: mesh.name.clone(),
            vertices: verts,
            vertex_count: v_len,
            indices: tri_indices,
            wire_indices,
            is_double_sided: is_mesh_double_sided(mesh),
        });
    }
    out
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackedGlTextures {
    pub width: u32,
    pub height: u32,
    pub diffuse: Vec<u8>,
    pub normal: Vec<u8>,
    pub ormh: Vec<u8>,
    pub emission: Vec<u8>,
}

#[inline]
fn f32_to_u8(v: f32) -> u8 {
    if !v.is_finite() {
        return 0;
    }
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Packs `PbrMaps` into 4 RGBA8 textures: `diffuse`, `normal`, `ormh` (`[ao, roughness, metallic, height]`), `emission`.
pub fn pack_pbr_textures(maps: &PbrMaps) -> PackedGlTextures {
    pack_pbr_textures_with_mask(maps, &ChannelMask::all())
}

/// Packs `PbrMaps` with `ChannelMask` neutral fallbacks applied for disabled channels.
pub fn pack_pbr_textures_with_mask(maps: &PbrMaps, mask: &ChannelMask) -> PackedGlTextures {
    if maps.width == 0 || maps.height == 0 {
        return PackedGlTextures {
            width: 1,
            height: 1,
            diffuse: vec![128, 128, 128, 255],
            normal: vec![128, 128, 255, 255],
            ormh: vec![255, 128, 0, 128],
            emission: vec![0, 0, 0, 255],
        };
    }

    pack_pbr_textures_rect_with_mask(maps, [0, 0, maps.width, maps.height], mask)
}

/// Packs only a sub-rectangle `[x0, y0, rw, rh]` of `PbrMaps` into 4 RGBA8 textures.
pub fn pack_pbr_textures_rect(maps: &PbrMaps, rect: [u32; 4]) -> PackedGlTextures {
    pack_pbr_textures_rect_with_mask(maps, rect, &ChannelMask::all())
}

/// Packs only a sub-rectangle `[x0, y0, rw, rh]` of `PbrMaps` with `ChannelMask` neutral fallbacks.
pub fn pack_pbr_textures_rect_with_mask(
    maps: &PbrMaps,
    rect: [u32; 4],
    mask: &ChannelMask,
) -> PackedGlTextures {
    if maps.width == 0 || maps.height == 0 || rect[2] == 0 || rect[3] == 0 {
        return PackedGlTextures {
            width: 1,
            height: 1,
            diffuse: vec![128, 128, 128, 255],
            normal: vec![128, 128, 255, 255],
            ormh: vec![255, 128, 0, 128],
            emission: vec![0, 0, 0, 255],
        };
    }

    let x0 = rect[0].min(maps.width - 1);
    let y0 = rect[1].min(maps.height - 1);
    let x1 = rect[0].saturating_add(rect[2]).min(maps.width);
    let y1 = rect[1].saturating_add(rect[3]).min(maps.height);
    let rw = x1.saturating_sub(x0).max(1);
    let rh = y1.saturating_sub(y0).max(1);
    let count = (rw as usize).saturating_mul(rh as usize);
    let byte_len = count * 4;
    let w_u = maps.width as usize;

    let mut diffuse = Vec::with_capacity(byte_len);
    let mut normal = Vec::with_capacity(byte_len);
    let mut ormh = Vec::with_capacity(byte_len);
    let mut emission = Vec::with_capacity(byte_len);

    for py in y0..y0 + rh {
        let row_base = (py as usize) * w_u;
        for px in x0..x0 + rw {
            let i = row_base + (px as usize);
            let p = i * 4;
            if mask.diffuse && p + 3 < maps.diffuse.len() {
                diffuse.extend_from_slice(&maps.diffuse[p..p + 4]);
            } else {
                diffuse.extend_from_slice(&[128, 128, 128, 255]);
            }

            if mask.normal {
                let n = maps.normal.get(i).copied().unwrap_or([0.0, 0.0, 1.0]);
                let nx = finite_or(n[0], 0.0);
                let ny = finite_or(n[1], 0.0);
                let nz = finite_or(n[2], 1.0);
                normal.push(f32_to_u8(nx * 0.5 + 0.5));
                normal.push(f32_to_u8(ny * 0.5 + 0.5));
                normal.push(f32_to_u8(nz * 0.5 + 0.5));
                normal.push(255);
            } else {
                normal.extend_from_slice(&[128, 128, 255, 255]);
            }

            let ao = if mask.ao {
                finite_or(maps.ao.get(i).copied().unwrap_or(1.0), 1.0)
            } else {
                1.0
            };
            let rough = if mask.roughness {
                finite_or(maps.roughness.get(i).copied().unwrap_or(0.5), 0.5)
            } else {
                0.5
            };
            let metal = if mask.metallic {
                finite_or(maps.metallic.get(i).copied().unwrap_or(0.0), 0.0)
            } else {
                0.0
            };
            let height = if mask.height {
                finite_or(maps.height_map.get(i).copied().unwrap_or(0.5), 0.5)
            } else {
                0.5
            };
            ormh.push(f32_to_u8(ao));
            ormh.push(f32_to_u8(rough));
            ormh.push(f32_to_u8(metal));
            ormh.push(f32_to_u8(height));

            if mask.emission {
                let e = maps.emission.get(i).copied().unwrap_or([0.0, 0.0, 0.0]);
                emission.push(f32_to_u8(e[0]));
                emission.push(f32_to_u8(e[1]));
                emission.push(f32_to_u8(e[2]));
                emission.push(255);
            } else {
                emission.extend_from_slice(&[0, 0, 0, 255]);
            }
        }
    }

    PackedGlTextures {
        width: rw,
        height: rh,
        diffuse,
        normal,
        ormh,
        emission,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GlShaderSources {
    pub header: String,
    pub is_es: bool,
    pub glsl_ver: u32,
    pub mesh_vert: String,
    pub mesh_frag: String,
    pub wire_vert: String,
    pub wire_frag: String,
    pub blit_vert: String,
    pub blit_frag: String,
}

pub fn gl_shader_sources_for_version(is_es: bool, glsl_ver: u32) -> GlShaderSources {
    let header = if is_es {
        "#version 300 es\nprecision highp float;\n".to_string()
    } else if glsl_ver >= 330 {
        "#version 330 core\n".to_string()
    } else {
        "#version 140\n".to_string()
    };

    let mesh_vert = format!(
        "{header}\
in vec3 a_pos;
in vec3 a_normal;
in vec2 a_uv;
in vec4 a_tangent;

uniform mat4 u_mvp;

out vec3 v_world_pos;
out vec3 v_normal;
out vec2 v_uv;
out vec4 v_tangent;

void main() {{
    gl_Position = u_mvp * vec4(a_pos, 1.0);
    v_world_pos = a_pos;
    v_normal = a_normal;
    v_uv = a_uv;
    v_tangent = a_tangent;
}}
"
    );

    let mesh_frag = format!(
        "{header}\
in vec3 v_world_pos;
in vec3 v_normal;
in vec2 v_uv;
in vec4 v_tangent;

uniform sampler2D u_diffuse;
uniform sampler2D u_normal;
uniform sampler2D u_ormh;
uniform sampler2D u_emission;

uniform vec3 u_eye_pos;
uniform vec3 u_ortho_view_dir;
uniform int u_is_ortho;
uniform vec3 u_light_dir;
uniform vec3 u_light_color;
uniform float u_light_intensity;
uniform float u_exposure;
uniform float u_ambient_strength;
uniform float u_env_rotation;
uniform int u_is_unlit;
uniform int u_solo_mode;
uniform float u_tiling;
uniform int u_double_sided;
uniform int u_parallax_enabled;
uniform float u_parallax_scale;
uniform int u_parallax_steps;
uniform vec3 u_sky_top;
uniform vec3 u_sky_horizon;
uniform vec3 u_ground_bottom;
uniform vec3 u_hemi_low;
uniform vec3 u_hemi_high;

out vec4 frag_color;

vec3 srgb_to_linear(vec3 c) {{
    vec3 clamped = clamp(c, 0.0, 1.0);
    vec3 lo = clamped / 12.92;
    vec3 hi = pow((max(clamped, vec3(0.04045)) + 0.055) / 1.055, vec3(2.4));
    vec3 sel = step(vec3(0.04045), clamped);
    return mix(lo, hi, sel);
}}

vec3 linear_to_srgb(vec3 c) {{
    vec3 x = max(c, vec3(0.0));
    vec3 lo = x * 12.92;
    vec3 hi = 1.055 * pow(max(x, vec3(0.0031308)), vec3(1.0 / 2.4)) - 0.055;
    vec3 sel = step(vec3(0.0031308), x);
    return clamp(mix(lo, hi, sel), 0.0, 1.0);
}}

vec3 aces_tonemap(vec3 x) {{
    vec3 v = max(x, vec3(0.0));
    return clamp((v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14), 0.0, 1.0);
}}

vec2 env_brdf_approx(float roughness, float ndotv) {{
    vec4 c0 = vec4(-1.0, -0.0275, -0.572, 0.022);
    vec4 c1 = vec4(1.0, 0.0425, 1.04, -0.04);
    vec4 r = roughness * c0 + c1;
    float a004 = min(r.x * r.x, exp2(-9.28 * ndotv)) * r.x + r.y;
    return vec2(-1.04, 1.04) * a004 + r.zw;
}}

vec3 sample_godot_sky(vec3 dir, float rough, float env_rot, vec3 light_dir, vec3 lc, float l_int) {{
    float cs = cos(env_rot);
    float sn = sin(env_rot);
    vec3 rd = normalize(vec3(dir.x * cs - dir.z * sn, dir.y, dir.x * sn + dir.z * cs));

    vec3 sky_top = u_sky_top;
    vec3 sky_horizon = u_sky_horizon;
    vec3 gnd_bottom = u_ground_bottom;

    vec3 upper = mix(sky_horizon, sky_top, pow(max(rd.y, 1e-5), 0.15));
    vec3 lower = mix(sky_horizon, gnd_bottom, pow(max(-rd.y, 1e-5), 0.20));
    float upper_sel = step(0.0, rd.y);
    vec3 sharp_sky = mix(lower, upper, upper_sel);

    vec3 hemi_sky = mix(u_hemi_low, u_hemi_high, clamp(rd.y * 0.5 + 0.5, 0.0, 1.0));
    float az = mix(clamp(0.92 + 0.12 * rd.x + 0.08 * rd.z, 0.78, 1.12), 1.0, rough);
    vec3 sky_col = mix(sharp_sky, hemi_sky, rough * 0.70) * az;

    float sun_dot = max(dot(dir, light_dir), 0.0);
    float sun_exp = mix(96.0, 3.0, rough);
    float sun_glow = pow(max(sun_dot, 1e-5), sun_exp) * mix(0.55, 0.04, rough) * l_int;
    return sky_col + lc * sun_glow;
}}

void main() {{
    vec3 raw_n = v_normal;
    if (u_double_sided != 0 && !gl_FrontFacing) {{
        raw_n = -raw_n;
    }}
    float n_len = length(raw_n);
    vec3 n = (n_len > 1e-6) ? (raw_n / n_len) : vec3(0.0, 1.0, 0.0);

    vec3 raw_t = v_tangent.xyz - n * dot(n, v_tangent.xyz);
    float t_len = length(raw_t);
    vec3 t;
    if (t_len > 1e-6) {{
        t = raw_t / t_len;
    }} else {{
        vec3 fallback = (abs(n.x) < 0.9) ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 0.0, 1.0);
        vec3 f_ortho = fallback - n * dot(n, fallback);
        float f_len = length(f_ortho);
        t = (f_len > 1e-6) ? (f_ortho / f_len) : vec3(1.0, 0.0, 0.0);
    }}
    float hand = (v_tangent.w < 0.0) ? -1.0 : 1.0;
    vec3 b = cross(n, t) * hand;

    vec3 view_dir;
    if (u_is_ortho != 0) {{
        view_dir = u_ortho_view_dir;
    }} else {{
        vec3 to_eye = u_eye_pos - v_world_pos;
        float ve_len = length(to_eye);
        view_dir = (ve_len > 1e-6) ? (to_eye / ve_len) : u_ortho_view_dir;
    }}

    vec2 uv = v_uv * u_tiling;
    if (u_parallax_enabled != 0 && u_parallax_scale > 0.0001) {{
        vec3 raw_ts = vec3(dot(view_dir, t), dot(view_dir, b), dot(view_dir, n));
        float ts_len = length(raw_ts);
        vec3 view_ts = (ts_len > 1e-6) ? (raw_ts / ts_len) : vec3(0.0, 0.0, 1.0);
        float vz = max(view_ts.z, 0.15);
        int safe_steps = clamp(u_parallax_steps, 4, 32);
        float min_layers = float(max(4, safe_steps / 2));
        float max_layers = float(safe_steps);
        float num_layers = mix(max_layers, min_layers, clamp(abs(view_ts.z), 0.0, 1.0));
        float layer_depth = 1.0 / num_layers;
        vec2 p_dir = (view_ts.xy / vz) * u_parallax_scale;
        vec2 delta_uv = p_dir * layer_depth;

        vec2 cur_uv = uv;
        float cur_layer = 0.0;
        float cur_depth = 1.0 - textureLod(u_ormh, cur_uv, 0.0).a;
        int max_iter = int(ceil(num_layers));

        for (int i = 0; i < 32; i++) {{
            if (i >= u_parallax_steps || i >= max_iter) {{
                break;
            }}
            if (cur_layer >= cur_depth) {{
                break;
            }}
            cur_uv -= delta_uv;
            cur_layer += layer_depth;
            cur_depth = 1.0 - textureLod(u_ormh, cur_uv, 0.0).a;
        }}

        // Godot-style Deep Parallax binary search refinement (6 iterations)
        vec2 half_delta = delta_uv * 0.5;
        float half_layer = layer_depth * 0.5;
        cur_uv += half_delta;
        cur_layer -= half_layer;
        for (int j = 0; j < 6; j++) {{
            half_delta *= 0.5;
            half_layer *= 0.5;
            cur_depth = 1.0 - textureLod(u_ormh, cur_uv, 0.0).a;
            if (cur_depth > cur_layer) {{
                cur_uv -= half_delta;
                cur_layer += half_layer;
            }} else {{
                cur_uv += half_delta;
                cur_layer -= half_layer;
            }}
        }}
        uv = cur_uv;
    }}

    vec3 diff = texture(u_diffuse, uv).rgb;
    vec3 n_ts = texture(u_normal, uv).xyz * 2.0 - 1.0;
    vec4 ormh = texture(u_ormh, uv);
    float ao = clamp(ormh.r, 0.0, 1.0);
    float rough = clamp(ormh.g, 0.04, 1.0);
    float metal = clamp(ormh.b, 0.0, 1.0);
    float height = ormh.a;
    vec3 emi = texture(u_emission, uv).rgb;

    if (u_solo_mode == 1) {{
        frag_color = vec4(diff, 1.0);
        return;
    }} else if (u_solo_mode == 2) {{
        frag_color = vec4(vec3(height), 1.0);
        return;
    }} else if (u_solo_mode == 3) {{
        frag_color = vec4(clamp(n_ts * 0.5 + 0.5, 0.0, 1.0), 1.0);
        return;
    }} else if (u_solo_mode == 4) {{
        frag_color = vec4(vec3(ormh.g), 1.0);
        return;
    }} else if (u_solo_mode == 5) {{
        frag_color = vec4(vec3(metal), 1.0);
        return;
    }} else if (u_solo_mode == 6) {{
        frag_color = vec4(vec3(ao), 1.0);
        return;
    }} else if (u_solo_mode == 7) {{
        frag_color = vec4(emi, 1.0);
        return;
    }}

    if (u_is_unlit != 0) {{
        frag_color = vec4(diff, 1.0);
        return;
    }}

    vec3 world_n_raw = t * n_ts.x + b * n_ts.y + n * n_ts.z;
    float wn_len = length(world_n_raw);
    vec3 world_n = (wn_len > 1e-6) ? (world_n_raw / wn_len) : n;

    vec3 albedo_lin = srgb_to_linear(diff);
    vec3 emi_lin = srgb_to_linear(emi);
    float intensity = max(u_light_intensity, 0.0);
    vec3 lc = srgb_to_linear(clamp(u_light_color, 0.0, 1.0)) * max(u_light_color, vec3(1.0));

    float ndotl = max(dot(world_n, u_light_dir), 0.0);
    float ndotv = max(dot(world_n, view_dir), 0.001);
    vec3 h_raw = u_light_dir + view_dir;
    float h_len = length(h_raw);
    vec3 h_vec = (h_len > 1e-6) ? (h_raw / h_len) : world_n;
    float ndoth = max(dot(world_n, h_vec), 0.0);
    float vdoth = max(dot(view_dir, h_vec), 0.0);

    float pi = 3.14159265;
    float a = rough * rough;
    float a2 = max(a * a, 0.0001);
    float denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    float d_term = a2 / max(pi * denom * denom, 1e-6);

    float ggx_v = ndotl * sqrt(ndotv * ndotv * (1.0 - a2) + a2);
    float ggx_l = ndotv * sqrt(ndotl * ndotl * (1.0 - a2) + a2);
    float vis = 0.5 / max(ggx_v + ggx_l, 1e-5);

    vec3 f0 = mix(vec3(0.04), albedo_lin, metal);
    vec3 fresnel = f0 + (1.0 - f0) * pow(max(1.0 - vdoth, 0.0), 5.0);
    vec3 k_d = (1.0 - fresnel) * (1.0 - metal);

    vec3 direct_brdf = k_d * (albedo_lin / pi) + vec3(d_term * vis) * fresnel;
    vec3 direct_lit = direct_brdf * lc * (intensity * pi) * ndotl;

    vec3 refl_dir = reflect(-view_dir, world_n);
    vec3 spec_env = sample_godot_sky(refl_dir, rough, u_env_rotation, u_light_dir, lc, intensity);
    vec3 diff_env = sample_godot_sky(world_n, 1.0, u_env_rotation, u_light_dir, lc, intensity);

    vec2 brdf_ab = env_brdf_approx(rough, ndotv);
    float spec_ao = clamp(pow(max(ndotv + ao, 1e-5), exp2(-16.0 * rough - 1.0)) - 1.0 + ao, 0.0, 1.0);
    vec3 spec_ibl = spec_env * (f0 * brdf_ab.x + brdf_ab.y) * spec_ao;

    vec3 f_ibl = f0 + (max(vec3(1.0 - rough), f0) - f0) * pow(max(1.0 - ndotv, 0.0), 5.0);
    vec3 kd_ibl = (1.0 - f_ibl) * (1.0 - metal);
    vec3 diff_ibl = kd_ibl * albedo_lin * diff_env * ao;

    float env_energy = max(u_ambient_strength, 0.0) * (1.0 / 0.24);
    vec3 hdr = (direct_lit + (diff_ibl + spec_ibl) * env_energy + emi_lin) * max(u_exposure, 0.05);
    vec3 mapped = linear_to_srgb(aces_tonemap(hdr));
    frag_color = vec4(mapped, 1.0);
}}
"
    );

    let wire_vert = format!(
        "{header}\
in vec3 a_pos;

uniform mat4 u_mvp;

void main() {{
    vec4 pos = u_mvp * vec4(a_pos, 1.0);
    pos.z -= 0.0005 * pos.w;
    gl_Position = pos;
}}
"
    );

    let wire_frag = format!(
        "{header}\
uniform vec4 u_wire_color;
out vec4 frag_color;

void main() {{
    frag_color = u_wire_color;
}}
"
    );

    let blit_vert = format!(
        "{header}\
in vec2 a_pos;
in vec2 a_uv;

out vec2 v_uv;

void main() {{
    v_uv = a_uv;
    gl_Position = vec4(a_pos, 0.0, 1.0);
}}
"
    );

    let blit_frag = format!(
        "{header}\
in vec2 v_uv;

uniform sampler2D u_tex;
out vec4 frag_color;

void main() {{
    frag_color = vec4(texture(u_tex, v_uv).rgb, 1.0);
}}
"
    );

    GlShaderSources {
        header,
        is_es,
        glsl_ver,
        mesh_vert,
        mesh_frag,
        wire_vert,
        wire_frag,
        blit_vert,
        blit_frag,
    }
}

fn parse_glsl_version_str(glsl_ver: &str) -> (bool, u32) {
    let Some(start) = glsl_ver.find(|c: char| c.is_ascii_digit()) else {
        return (false, 140);
    };
    let es = glsl_ver[..start].contains(" ES ");
    let ver_tok = glsl_ver[start..]
        .split_once(' ')
        .map_or(&glsl_ver[start..], |(v, _)| v);
    let mut parts = ver_tok.split('.');
    let maj: u32 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(1);
    let min: u32 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0);
    let num = if min < 10 && ver_tok.split('.').nth(1).is_some_and(|m| m.len() == 1) {
        maj * 100 + min * 10
    } else {
        maj * 100 + min
    };
    (es, num)
}

pub fn gl_shader_sources(gl: &glow::Context) -> GlShaderSources {
    let shader_ver = egui_glow::ShaderVersion::get(gl);
    let raw_lang = unsafe { gl.get_parameter_string(glow::SHADING_LANGUAGE_VERSION) };
    let (parsed_es, parsed_num) = parse_glsl_version_str(&raw_lang);
    let is_es = shader_ver.is_embedded() || parsed_es;
    let glsl_ver = if is_es { 300 } else { parsed_num };
    gl_shader_sources_for_version(is_es, glsl_ver)
}

#[inline]
unsafe fn as_u8_slice<T>(slice: &[T]) -> &[u8] {
    std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), std::mem::size_of_val(slice))
}

unsafe fn compile_gl_shader(
    gl: &glow::Context,
    shader_type: u32,
    src: &str,
) -> Result<glow::Shader, String> {
    let shader = gl.create_shader(shader_type)?;
    gl.shader_source(shader, src);
    gl.compile_shader(shader);
    if gl.get_shader_compile_status(shader) {
        Ok(shader)
    } else {
        let log = gl.get_shader_info_log(shader);
        gl.delete_shader(shader);
        Err(format!("Shader compile failed: {log}"))
    }
}

unsafe fn link_gl_program(
    gl: &glow::Context,
    vert_src: &str,
    frag_src: &str,
    attribs: &[(u32, &str)],
) -> Result<glow::Program, String> {
    let vs = compile_gl_shader(gl, glow::VERTEX_SHADER, vert_src)?;
    let fs = match compile_gl_shader(gl, glow::FRAGMENT_SHADER, frag_src) {
        Ok(s) => s,
        Err(e) => {
            gl.delete_shader(vs);
            return Err(e);
        }
    };

    let program = match gl.create_program() {
        Ok(p) => p,
        Err(e) => {
            gl.delete_shader(vs);
            gl.delete_shader(fs);
            return Err(e);
        }
    };

    gl.attach_shader(program, vs);
    gl.attach_shader(program, fs);
    for &(loc, name) in attribs {
        gl.bind_attrib_location(program, loc, name);
    }
    gl.link_program(program);

    gl.detach_shader(program, vs);
    gl.detach_shader(program, fs);
    gl.delete_shader(vs);
    gl.delete_shader(fs);

    if gl.get_program_link_status(program) {
        Ok(program)
    } else {
        let log = gl.get_program_info_log(program);
        gl.delete_program(program);
        Err(format!("Program link failed: {log}"))
    }
}

struct GlSubMeshGpu {
    vao: glow::VertexArray,
    vbo: glow::Buffer,
    ebo: glow::Buffer,
    wire_ebo: glow::Buffer,
    index_count: i32,
    wire_index_count: i32,
    is_double_sided: bool,
}

impl GlSubMeshGpu {
    unsafe fn destroy(&self, gl: &glow::Context) {
        gl.delete_vertex_array(self.vao);
        gl.delete_buffer(self.vbo);
        gl.delete_buffer(self.ebo);
        gl.delete_buffer(self.wire_ebo);
    }
}

struct GlGpuResources {
    is_es: bool,
    mesh_program: glow::Program,
    u_mvp: Option<glow::UniformLocation>,
    u_diffuse: Option<glow::UniformLocation>,
    u_normal: Option<glow::UniformLocation>,
    u_ormh: Option<glow::UniformLocation>,
    u_emission: Option<glow::UniformLocation>,
    u_eye_pos: Option<glow::UniformLocation>,
    u_ortho_view_dir: Option<glow::UniformLocation>,
    u_is_ortho: Option<glow::UniformLocation>,
    u_light_dir: Option<glow::UniformLocation>,
    u_light_color: Option<glow::UniformLocation>,
    u_light_intensity: Option<glow::UniformLocation>,
    u_exposure: Option<glow::UniformLocation>,
    u_ambient_strength: Option<glow::UniformLocation>,
    u_env_rotation: Option<glow::UniformLocation>,
    u_is_unlit: Option<glow::UniformLocation>,
    u_solo_mode: Option<glow::UniformLocation>,
    u_tiling: Option<glow::UniformLocation>,
    u_double_sided: Option<glow::UniformLocation>,
    u_parallax_enabled: Option<glow::UniformLocation>,
    u_parallax_scale: Option<glow::UniformLocation>,
    u_parallax_steps: Option<glow::UniformLocation>,
    u_sky_top: Option<glow::UniformLocation>,
    u_sky_horizon: Option<glow::UniformLocation>,
    u_ground_bottom: Option<glow::UniformLocation>,
    u_hemi_low: Option<glow::UniformLocation>,
    u_hemi_high: Option<glow::UniformLocation>,

    wire_program: glow::Program,
    wire_u_mvp: Option<glow::UniformLocation>,
    wire_u_color: Option<glow::UniformLocation>,

    blit_program: glow::Program,
    blit_u_tex: Option<glow::UniformLocation>,
    blit_vao: glow::VertexArray,
    blit_vbo: glow::Buffer,

    fbo: glow::Framebuffer,
    fbo_color_tex: glow::Texture,
    fbo_depth_rbo: glow::Renderbuffer,
    fbo_width: u32,
    fbo_height: u32,

    tex_diffuse: glow::Texture,
    tex_normal: glow::Texture,
    tex_ormh: glow::Texture,
    tex_emission: glow::Texture,

    submeshes: Vec<GlSubMeshGpu>,
    uploaded_mesh_version: Option<u64>,
    uploaded_maps_version: Option<u64>,
    uploaded_tex_size: Option<(u32, u32)>,
    uploaded_channels: ChannelMask,
}

impl GlGpuResources {
    unsafe fn init(gl: &glow::Context) -> Result<Self, String> {
        let sources = gl_shader_sources(gl);
        let mesh_attribs = [
            (0, "a_pos"),
            (1, "a_normal"),
            (2, "a_uv"),
            (3, "a_tangent"),
        ];
        let mesh_program =
            link_gl_program(gl, &sources.mesh_vert, &sources.mesh_frag, &mesh_attribs)?;

        let wire_program = match link_gl_program(
            gl,
            &sources.wire_vert,
            &sources.wire_frag,
            &[(0, "a_pos")],
        ) {
            Ok(p) => p,
            Err(e) => {
                gl.delete_program(mesh_program);
                return Err(e);
            }
        };

        let blit_program = match link_gl_program(
            gl,
            &sources.blit_vert,
            &sources.blit_frag,
            &[(0, "a_pos"), (1, "a_uv")],
        ) {
            Ok(p) => p,
            Err(e) => {
                gl.delete_program(mesh_program);
                gl.delete_program(wire_program);
                return Err(e);
            }
        };

        let blit_vao = gl.create_vertex_array()?;
        let blit_vbo = gl.create_buffer()?;
        #[rustfmt::skip]
        let quad: [f32; 24] = [
            -1.0, -1.0, 0.0, 0.0,
             1.0, -1.0, 1.0, 0.0,
             1.0,  1.0, 1.0, 1.0,
            -1.0, -1.0, 0.0, 0.0,
             1.0,  1.0, 1.0, 1.0,
            -1.0,  1.0, 0.0, 1.0,
        ];
        gl.bind_vertex_array(Some(blit_vao));
        gl.bind_buffer(glow::ARRAY_BUFFER, Some(blit_vbo));
        gl.buffer_data_u8_slice(glow::ARRAY_BUFFER, as_u8_slice(&quad), glow::STATIC_DRAW);
        let stride = 4 * std::mem::size_of::<f32>() as i32;
        gl.vertex_attrib_pointer_f32(0, 2, glow::FLOAT, false, stride, 0);
        gl.enable_vertex_attrib_array(0);
        gl.vertex_attrib_pointer_f32(
            1,
            2,
            glow::FLOAT,
            false,
            stride,
            2 * std::mem::size_of::<f32>() as i32,
        );
        gl.enable_vertex_attrib_array(1);
        gl.bind_vertex_array(None);

        let fbo = gl.create_framebuffer()?;
        let fbo_color_tex = gl.create_texture()?;
        let fbo_depth_rbo = gl.create_renderbuffer()?;

        let tex_diffuse = gl.create_texture()?;
        let tex_normal = gl.create_texture()?;
        let tex_ormh = gl.create_texture()?;
        let tex_emission = gl.create_texture()?;

        Ok(Self {
            is_es: sources.is_es,
            u_mvp: gl.get_uniform_location(mesh_program, "u_mvp"),
            u_diffuse: gl.get_uniform_location(mesh_program, "u_diffuse"),
            u_normal: gl.get_uniform_location(mesh_program, "u_normal"),
            u_ormh: gl.get_uniform_location(mesh_program, "u_ormh"),
            u_emission: gl.get_uniform_location(mesh_program, "u_emission"),
            u_eye_pos: gl.get_uniform_location(mesh_program, "u_eye_pos"),
            u_ortho_view_dir: gl.get_uniform_location(mesh_program, "u_ortho_view_dir"),
            u_is_ortho: gl.get_uniform_location(mesh_program, "u_is_ortho"),
            u_light_dir: gl.get_uniform_location(mesh_program, "u_light_dir"),
            u_light_color: gl.get_uniform_location(mesh_program, "u_light_color"),
            u_light_intensity: gl.get_uniform_location(mesh_program, "u_light_intensity"),
            u_exposure: gl.get_uniform_location(mesh_program, "u_exposure"),
            u_ambient_strength: gl.get_uniform_location(mesh_program, "u_ambient_strength"),
            u_env_rotation: gl.get_uniform_location(mesh_program, "u_env_rotation"),
            u_is_unlit: gl.get_uniform_location(mesh_program, "u_is_unlit"),
            u_solo_mode: gl.get_uniform_location(mesh_program, "u_solo_mode"),
            u_tiling: gl.get_uniform_location(mesh_program, "u_tiling"),
            u_double_sided: gl.get_uniform_location(mesh_program, "u_double_sided"),
            u_parallax_enabled: gl.get_uniform_location(mesh_program, "u_parallax_enabled"),
            u_parallax_scale: gl.get_uniform_location(mesh_program, "u_parallax_scale"),
            u_parallax_steps: gl.get_uniform_location(mesh_program, "u_parallax_steps"),
            u_sky_top: gl.get_uniform_location(mesh_program, "u_sky_top"),
            u_sky_horizon: gl.get_uniform_location(mesh_program, "u_sky_horizon"),
            u_ground_bottom: gl.get_uniform_location(mesh_program, "u_ground_bottom"),
            u_hemi_low: gl.get_uniform_location(mesh_program, "u_hemi_low"),
            u_hemi_high: gl.get_uniform_location(mesh_program, "u_hemi_high"),
            mesh_program,

            wire_u_mvp: gl.get_uniform_location(wire_program, "u_mvp"),
            wire_u_color: gl.get_uniform_location(wire_program, "u_wire_color"),
            wire_program,

            blit_u_tex: gl.get_uniform_location(blit_program, "u_tex"),
            blit_program,
            blit_vao,
            blit_vbo,

            fbo,
            fbo_color_tex,
            fbo_depth_rbo,
            fbo_width: 0,
            fbo_height: 0,

            tex_diffuse,
            tex_normal,
            tex_ormh,
            tex_emission,

            submeshes: Vec::new(),
            uploaded_mesh_version: None,
            uploaded_maps_version: None,
            uploaded_tex_size: None,
            uploaded_channels: ChannelMask::all(),
        })
    }

    unsafe fn ensure_fbo_size(
        &mut self,
        gl: &glow::Context,
        w: u32,
        h: u32,
    ) -> Result<(), String> {
        if self.fbo_width == w && self.fbo_height == h {
            return Ok(());
        }
        gl.bind_texture(glow::TEXTURE_2D, Some(self.fbo_color_tex));
        gl.tex_parameter_i32(
            glow::TEXTURE_2D,
            glow::TEXTURE_MIN_FILTER,
            glow::LINEAR as i32,
        );
        gl.tex_parameter_i32(
            glow::TEXTURE_2D,
            glow::TEXTURE_MAG_FILTER,
            glow::LINEAR as i32,
        );
        gl.tex_parameter_i32(
            glow::TEXTURE_2D,
            glow::TEXTURE_WRAP_S,
            glow::CLAMP_TO_EDGE as i32,
        );
        gl.tex_parameter_i32(
            glow::TEXTURE_2D,
            glow::TEXTURE_WRAP_T,
            glow::CLAMP_TO_EDGE as i32,
        );
        gl.tex_image_2d(
            glow::TEXTURE_2D,
            0,
            glow::RGBA8 as i32,
            w as i32,
            h as i32,
            0,
            glow::RGBA,
            glow::UNSIGNED_BYTE,
            None,
        );

        gl.bind_renderbuffer(glow::RENDERBUFFER, Some(self.fbo_depth_rbo));
        gl.renderbuffer_storage(
            glow::RENDERBUFFER,
            glow::DEPTH_COMPONENT24,
            w as i32,
            h as i32,
        );

        gl.bind_framebuffer(glow::FRAMEBUFFER, Some(self.fbo));
        gl.framebuffer_texture_2d(
            glow::FRAMEBUFFER,
            glow::COLOR_ATTACHMENT0,
            glow::TEXTURE_2D,
            Some(self.fbo_color_tex),
            0,
        );
        gl.framebuffer_renderbuffer(
            glow::FRAMEBUFFER,
            glow::DEPTH_ATTACHMENT,
            glow::RENDERBUFFER,
            Some(self.fbo_depth_rbo),
        );

        let status = gl.check_framebuffer_status(glow::FRAMEBUFFER);
        if status != glow::FRAMEBUFFER_COMPLETE {
            return Err(format!("Incomplete offscreen FBO (status 0x{status:X})"));
        }

        self.fbo_width = w;
        self.fbo_height = h;
        Ok(())
    }

    unsafe fn upload_meshes(
        &mut self,
        gl: &glow::Context,
        meshes: &[MeshData],
        mesh_version: u64,
    ) -> Result<(), String> {
        if self.uploaded_mesh_version == Some(mesh_version) {
            return Ok(());
        }
        let packed = pack_mesh_buffers(meshes);
        for old in self.submeshes.drain(..) {
            old.destroy(gl);
        }

        let stride = 12 * std::mem::size_of::<f32>() as i32;
        for sub in packed.submeshes {
            let vao = gl.create_vertex_array()?;
            let vbo = gl.create_buffer()?;
            let ebo = gl.create_buffer()?;
            let wire_ebo = gl.create_buffer()?;

            gl.bind_vertex_array(Some(vao));
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(vbo));
            gl.buffer_data_u8_slice(
                glow::ARRAY_BUFFER,
                as_u8_slice(&sub.vertices),
                glow::STATIC_DRAW,
            );

            gl.vertex_attrib_pointer_f32(0, 3, glow::FLOAT, false, stride, 0);
            gl.enable_vertex_attrib_array(0);
            gl.vertex_attrib_pointer_f32(
                1,
                3,
                glow::FLOAT,
                false,
                stride,
                3 * std::mem::size_of::<f32>() as i32,
            );
            gl.enable_vertex_attrib_array(1);
            gl.vertex_attrib_pointer_f32(
                2,
                2,
                glow::FLOAT,
                false,
                stride,
                6 * std::mem::size_of::<f32>() as i32,
            );
            gl.enable_vertex_attrib_array(2);
            gl.vertex_attrib_pointer_f32(
                3,
                4,
                glow::FLOAT,
                false,
                stride,
                8 * std::mem::size_of::<f32>() as i32,
            );
            gl.enable_vertex_attrib_array(3);

            gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(ebo));
            gl.buffer_data_u8_slice(
                glow::ELEMENT_ARRAY_BUFFER,
                as_u8_slice(&sub.indices),
                glow::STATIC_DRAW,
            );
            gl.bind_vertex_array(None);

            gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(wire_ebo));
            gl.buffer_data_u8_slice(
                glow::ELEMENT_ARRAY_BUFFER,
                as_u8_slice(&sub.wire_indices),
                glow::STATIC_DRAW,
            );
            gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, None);

            self.submeshes.push(GlSubMeshGpu {
                vao,
                vbo,
                ebo,
                wire_ebo,
                index_count: sub.indices.len() as i32,
                wire_index_count: sub.wire_indices.len() as i32,
                is_double_sided: sub.is_double_sided,
            });
        }

        self.uploaded_mesh_version = Some(mesh_version);
        Ok(())
    }

    unsafe fn upload_maps(
        &mut self,
        gl: &glow::Context,
        maps: &PbrMaps,
        maps_version: u64,
        dirty_rect: Option<[u32; 4]>,
        pending_full_upload: bool,
        material_channels: &ChannelMask,
    ) {
        if self.uploaded_maps_version == Some(maps_version) && self.uploaded_channels == *material_channels {
            return;
        }
        let target_dims = (maps.width.max(1), maps.height.max(1));
        let can_sub_upload = !pending_full_upload
            && self.uploaded_tex_size == Some(target_dims)
            && self.uploaded_channels == *material_channels
            && self.uploaded_maps_version.is_some()
            && maps.width > 0
            && maps.height > 0
            && dirty_rect.is_some_and(|r| r[2] > 0 && r[3] > 0);

        gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 1);

        if can_sub_upload {
            let rect = dirty_rect.expect("checked above");
            let x0 = rect[0].min(maps.width - 1);
            let y0 = rect[1].min(maps.height - 1);
            let rw = rect[2].min(maps.width - x0).max(1);
            let rh = rect[3].min(maps.height - y0).max(1);
            let packed = pack_pbr_textures_rect_with_mask(maps, [x0, y0, rw, rh], material_channels);
            for (tex, data) in [
                (self.tex_diffuse, &packed.diffuse),
                (self.tex_normal, &packed.normal),
                (self.tex_ormh, &packed.ormh),
                (self.tex_emission, &packed.emission),
            ] {
                gl.bind_texture(glow::TEXTURE_2D, Some(tex));
                gl.tex_sub_image_2d(
                    glow::TEXTURE_2D,
                    0,
                    x0 as i32,
                    y0 as i32,
                    packed.width as i32,
                    packed.height as i32,
                    glow::RGBA,
                    glow::UNSIGNED_BYTE,
                    glow::PixelUnpackData::Slice(data.as_slice()),
                );
            }
        } else {
            let packed = pack_pbr_textures_with_mask(maps, material_channels);
            for (tex, data) in [
                (self.tex_diffuse, &packed.diffuse),
                (self.tex_normal, &packed.normal),
                (self.tex_ormh, &packed.ormh),
                (self.tex_emission, &packed.emission),
            ] {
                gl.bind_texture(glow::TEXTURE_2D, Some(tex));
                gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_WRAP_S, glow::REPEAT as i32);
                gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_WRAP_T, glow::REPEAT as i32);
                gl.tex_image_2d(
                    glow::TEXTURE_2D,
                    0,
                    glow::RGBA8 as i32,
                    packed.width as i32,
                    packed.height as i32,
                    0,
                    glow::RGBA,
                    glow::UNSIGNED_BYTE,
                    Some(data.as_slice()),
                );
            }
            self.uploaded_tex_size = Some((packed.width, packed.height));
        }

        self.uploaded_maps_version = Some(maps_version);
        self.uploaded_channels = *material_channels;
    }

    unsafe fn destroy(&self, gl: &glow::Context) {
        for sub in &self.submeshes {
            sub.destroy(gl);
        }
        gl.delete_program(self.mesh_program);
        gl.delete_program(self.wire_program);
        gl.delete_program(self.blit_program);
        gl.delete_vertex_array(self.blit_vao);
        gl.delete_buffer(self.blit_vbo);
        gl.delete_framebuffer(self.fbo);
        gl.delete_texture(self.fbo_color_tex);
        gl.delete_renderbuffer(self.fbo_depth_rbo);
        gl.delete_texture(self.tex_diffuse);
        gl.delete_texture(self.tex_normal);
        gl.delete_texture(self.tex_ormh);
        gl.delete_texture(self.tex_emission);
    }
}

struct SavedGlState {
    prev_fbo: Option<glow::Framebuffer>,
    prev_program: Option<glow::Program>,
    prev_vao: Option<glow::VertexArray>,
    prev_array_buf: Option<glow::Buffer>,
    prev_elem_buf: Option<glow::Buffer>,
    prev_active_tex: u32,
    prev_tex0: Option<glow::Texture>,
    prev_viewport: [i32; 4],
    prev_scissor_box: [i32; 4],
    prev_blend: bool,
    prev_depth_test: bool,
    prev_cull_face: bool,
    prev_scissor_test: bool,
    prev_poly_offset: bool,
}

impl SavedGlState {
    unsafe fn capture(gl: &glow::Context) -> Self {
        let mut prev_viewport = [0i32; 4];
        gl.get_parameter_i32_slice(glow::VIEWPORT, &mut prev_viewport);
        let mut prev_scissor_box = [0i32; 4];
        gl.get_parameter_i32_slice(glow::SCISSOR_BOX, &mut prev_scissor_box);

        let prev_active_tex = gl.get_parameter_i32(glow::ACTIVE_TEXTURE) as u32;
        gl.active_texture(glow::TEXTURE0);
        let prev_tex0 = gl.get_parameter_texture(glow::TEXTURE_BINDING_2D);
        gl.active_texture(prev_active_tex);

        Self {
            prev_fbo: gl.get_parameter_framebuffer(glow::DRAW_FRAMEBUFFER_BINDING),
            prev_program: gl.get_parameter_program(glow::CURRENT_PROGRAM),
            prev_vao: gl.get_parameter_vertex_array(glow::VERTEX_ARRAY_BINDING),
            prev_array_buf: gl.get_parameter_buffer(glow::ARRAY_BUFFER_BINDING),
            prev_elem_buf: gl.get_parameter_buffer(glow::ELEMENT_ARRAY_BUFFER_BINDING),
            prev_active_tex,
            prev_tex0,
            prev_viewport,
            prev_scissor_box,
            prev_blend: gl.is_enabled(glow::BLEND),
            prev_depth_test: gl.is_enabled(glow::DEPTH_TEST),
            prev_cull_face: gl.is_enabled(glow::CULL_FACE),
            prev_scissor_test: gl.is_enabled(glow::SCISSOR_TEST),
            prev_poly_offset: gl.is_enabled(glow::POLYGON_OFFSET_FILL),
        }
    }

    unsafe fn restore(&self, gl: &glow::Context) {
        gl.bind_framebuffer(glow::FRAMEBUFFER, self.prev_fbo);
        gl.bind_vertex_array(self.prev_vao);
        gl.bind_buffer(glow::ARRAY_BUFFER, self.prev_array_buf);
        gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, self.prev_elem_buf);
        gl.use_program(self.prev_program);

        gl.active_texture(glow::TEXTURE0);
        gl.bind_texture(glow::TEXTURE_2D, self.prev_tex0);
        gl.active_texture(self.prev_active_tex);

        gl.viewport(
            self.prev_viewport[0],
            self.prev_viewport[1],
            self.prev_viewport[2],
            self.prev_viewport[3],
        );
        gl.scissor(
            self.prev_scissor_box[0],
            self.prev_scissor_box[1],
            self.prev_scissor_box[2],
            self.prev_scissor_box[3],
        );

        let set_cap = |cap: u32, enabled: bool| {
            if enabled {
                gl.enable(cap);
            } else {
                gl.disable(cap);
            }
        };
        set_cap(glow::BLEND, self.prev_blend);
        set_cap(glow::DEPTH_TEST, self.prev_depth_test);
        set_cap(glow::CULL_FACE, self.prev_cull_face);
        set_cap(glow::SCISSOR_TEST, self.prev_scissor_test);
        set_cap(glow::POLYGON_OFFSET_FILL, self.prev_poly_offset);
        gl.front_face(glow::CCW);
        gl.cull_face(glow::BACK);
        gl.depth_mask(true);
    }
}

#[inline]
fn union_gl_rect(a: Option<[u32; 4]>, b: [u32; 4]) -> Option<[u32; 4]> {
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

fn copy_maps_rect_into(dst: &mut PbrMaps, src: &PbrMaps, rect: [u32; 4]) {
    if src.width == 0 || src.height == 0 || rect[2] == 0 || rect[3] == 0 {
        return;
    }
    let x0 = rect[0].min(src.width - 1);
    let y0 = rect[1].min(src.height - 1);
    let x1 = rect[0].saturating_add(rect[2]).min(src.width);
    let y1 = rect[1].saturating_add(rect[3]).min(src.height);
    if x1 <= x0 || y1 <= y0 {
        return;
    }
    let w_u = src.width as usize;
    let row_px = (x1 - x0) as usize;
    for py in y0..y1 {
        let start = (py as usize) * w_u + (x0 as usize);
        let end = start + row_px;
        let d_start = start * 4;
        let d_end = end * 4;
        if d_end <= dst.diffuse.len() && d_end <= src.diffuse.len() {
            dst.diffuse[d_start..d_end].copy_from_slice(&src.diffuse[d_start..d_end]);
        }
        if end <= dst.height_map.len() && end <= src.height_map.len() {
            dst.height_map[start..end].copy_from_slice(&src.height_map[start..end]);
        }
        if end <= dst.normal.len() && end <= src.normal.len() {
            dst.normal[start..end].copy_from_slice(&src.normal[start..end]);
        }
        if end <= dst.roughness.len() && end <= src.roughness.len() {
            dst.roughness[start..end].copy_from_slice(&src.roughness[start..end]);
        }
        if end <= dst.metallic.len() && end <= src.metallic.len() {
            dst.metallic[start..end].copy_from_slice(&src.metallic[start..end]);
        }
        if end <= dst.ao.len() && end <= src.ao.len() {
            dst.ao[start..end].copy_from_slice(&src.ao[start..end]);
        }
        if end <= dst.emission.len() && end <= src.emission.len() {
            dst.emission[start..end].copy_from_slice(&src.emission[start..end]);
        }
    }
}

struct GlViewportState {
    meshes: Vec<MeshData>,
    synced_mesh_version: Option<u64>,
    maps: PbrMaps,
    synced_maps_version: Option<u64>,
    pending_dirty_rect: Option<[u32; 4]>,
    pending_full_upload: bool,
    material_channels: ChannelMask,
    viewport: Viewport3DState,
    viewport_opts: ViewportOptions,
    bg_rgb: [u8; 3],
    render_scale: f32,
    last_metrics: Option<ViewportMetrics>,
    gl_error: Option<String>,
    gl_active: bool,
    gpu: Option<GlGpuResources>,
}

impl Default for GlViewportState {
    fn default() -> Self {
        Self {
            meshes: Vec::new(),
            synced_mesh_version: None,
            maps: PbrMaps::neutral(1, 1),
            synced_maps_version: None,
            pending_dirty_rect: None,
            pending_full_upload: true,
            material_channels: ChannelMask::all(),
            viewport: Viewport3DState::default(),
            viewport_opts: ViewportOptions::default(),
            bg_rgb: [18, 20, 16],
            render_scale: 1.0,
            last_metrics: None,
            gl_error: None,
            gl_active: true,
            gpu: None,
        }
    }
}

#[derive(Debug, Default)]
pub struct GlScreenshotState {
    pub pending: bool,
    pub captured: Option<(u32, u32, Vec<u8>)>,
}

#[derive(Clone, Default)]
pub struct GlViewportScene {
    state: Arc<Mutex<GlViewportState>>,
    screenshot: Arc<Mutex<GlScreenshotState>>,
}

impl GlViewportScene {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn request_screenshot(&self) {
        let mut ss = self.screenshot.lock().unwrap_or_else(|e| e.into_inner());
        ss.pending = true;
        ss.captured = None;
    }

    pub fn is_screenshot_pending(&self) -> bool {
        self.screenshot
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pending
    }

    pub fn take_captured_screenshot(&self) -> Option<(u32, u32, Vec<u8>)> {
        self.screenshot
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .captured
            .take()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sync_scene_partial(
        &self,
        meshes: &[MeshData],
        mesh_version: u64,
        maps: &PbrMaps,
        maps_version: u64,
        dirty_rect: Option<[u32; 4]>,
        viewport: &Viewport3DState,
        viewport_opts: &ViewportOptions,
        material_channels: &ChannelMask,
        bg_rgb: [u8; 3],
        render_scale: f32,
    ) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.synced_mesh_version != Some(mesh_version) {
            st.meshes = meshes.to_vec();
            st.synced_mesh_version = Some(mesh_version);
        }

        let channels_changed = st.material_channels != *material_channels;
        if st.synced_maps_version != Some(maps_version) {
            let dims_match = st.maps.width == maps.width
                && st.maps.height == maps.height
                && maps.width > 0
                && maps.height > 0
                && st.maps.diffuse.len() == maps.diffuse.len();
            let version_contiguous = st
                .synced_maps_version
                .is_some_and(|v| v.saturating_add(1) == maps_version);

            if dims_match
                && !channels_changed
                && version_contiguous
                && !st.pending_full_upload
            {
                if let Some(rect) = dirty_rect {
                    if rect[2] > 0 && rect[3] > 0 {
                        copy_maps_rect_into(&mut st.maps, maps, rect);
                        st.pending_dirty_rect = union_gl_rect(st.pending_dirty_rect, rect);
                    }
                } else {
                    st.maps = maps.clone();
                    st.pending_dirty_rect = None;
                    st.pending_full_upload = true;
                }
            } else {
                st.maps = maps.clone();
                st.pending_dirty_rect = None;
                st.pending_full_upload = true;
            }
            st.synced_maps_version = Some(maps_version);
            st.material_channels = *material_channels;
        } else if channels_changed {
            st.material_channels = *material_channels;
            st.pending_dirty_rect = None;
            st.pending_full_upload = true;
        }

        st.viewport = viewport.clone();
        st.viewport_opts = viewport_opts.clone();
        st.bg_rgb = bg_rgb;
        st.render_scale = if render_scale.is_finite() {
            render_scale.clamp(0.25, 4.0)
        } else {
            1.0
        };
    }

    pub fn sync_scene(
        &self,
        meshes: &[MeshData],
        mesh_version: u64,
        maps: &PbrMaps,
        maps_version: u64,
        viewport: &Viewport3DState,
        bg_rgb: [u8; 3],
        render_scale: f32,
    ) {
        self.sync_scene_partial(
            meshes,
            mesh_version,
            maps,
            maps_version,
            None,
            viewport,
            &ViewportOptions::default(),
            &ChannelMask::all(),
            bg_rgb,
            render_scale,
        );
    }

    pub fn pending_dirty_rect(&self) -> Option<[u32; 4]> {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pending_dirty_rect
    }

    pub fn pending_full_upload(&self) -> bool {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pending_full_upload
    }

    /// Simulates an OpenGL render having consumed pending map uploads (for headless unit/integration tests).
    pub fn mark_uploaded_for_test(&self) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.pending_dirty_rect = None;
        st.pending_full_upload = false;
    }

    pub fn paint_callback(&self, rect: egui::Rect) -> egui::PaintCallback {
        let scene = self.clone();
        egui::PaintCallback {
            rect,
            callback: Arc::new(egui_glow::CallbackFn::new(move |info, painter| {
                scene.render_gl(&info, painter.gl());
            })),
        }
    }

    pub fn destroy(&self, gl: Option<&glow::Context>) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(gpu) = st.gpu.take() {
            if let Some(gl) = gl {
                unsafe { gpu.destroy(gl) };
            }
        }
    }

    pub fn last_metrics(&self) -> Option<ViewportMetrics> {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .last_metrics
    }

    pub fn is_gl_active(&self) -> bool {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.gl_active && st.gl_error.is_none()
    }

    pub fn gl_error(&self) -> Option<String> {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .gl_error
            .clone()
    }

    pub fn current_draw_params(&self) -> GlDrawParams {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let metrics = st
            .last_metrics
            .unwrap_or_else(|| compute_viewport_metrics(1.0, 1.0, 1.0, st.render_scale));
        build_gl_draw_params_ex(
            &st.meshes,
            &st.viewport,
            &st.viewport_opts,
            metrics,
            st.bg_rgb,
        )
    }

    fn render_gl(&self, info: &egui::PaintCallbackInfo, gl: &glow::Context) {
        let vp = info.viewport_in_pixels();
        let clip = info.clip_rect_in_pixels();
        if vp.width_px <= 0 || vp.height_px <= 0 || clip.width_px <= 0 || clip.height_px <= 0 {
            return;
        }

        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !st.gl_active || st.gl_error.is_some() {
            return;
        }

        let rs = st.render_scale;
        let fb_w = ((vp.width_px as f32) * rs).round().max(1.0) as u32;
        let fb_h = ((vp.height_px as f32) * rs).round().max(1.0) as u32;
        let metrics = ViewportMetrics {
            logical_width: info.viewport.width().max(1.0),
            logical_height: info.viewport.height().max(1.0),
            pixels_per_point: info.pixels_per_point,
            render_scale: rs,
            physical_width: fb_w,
            physical_height: fb_h,
            aspect_ratio: fb_w as f32 / fb_h as f32,
        };
        st.last_metrics = Some(metrics);

        let mesh_version = st.synced_mesh_version.unwrap_or(0);
        let maps_version = st.synced_maps_version.unwrap_or(0);
        let params = build_gl_draw_params_ex(
            &st.meshes,
            &st.viewport,
            &st.viewport_opts,
            metrics,
            st.bg_rgb,
        );

        let vp_px = [vp.left_px, vp.from_bottom_px, vp.width_px, vp.height_px];
        let clip_px = [clip.left_px, clip.from_bottom_px, clip.width_px, clip.height_px];

        let capture_screenshot = self
            .screenshot
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pending;
        let mut captured_out: Option<(u32, u32, Vec<u8>)> = None;

        let saved = unsafe { SavedGlState::capture(gl) };
        let res = unsafe {
            Self::render_gl_inner(
                gl,
                &mut st,
                saved.prev_fbo,
                vp_px,
                clip_px,
                fb_w,
                fb_h,
                mesh_version,
                maps_version,
                &params,
                capture_screenshot,
                &mut captured_out,
            )
        };
        unsafe { saved.restore(gl) };

        if let Some(shot) = captured_out {
            let mut ss = self.screenshot.lock().unwrap_or_else(|e| e.into_inner());
            ss.pending = false;
            ss.captured = Some(shot);
        }

        if let Err(err) = res {
            st.gl_error = Some(err);
            st.gl_active = false;
            if let Some(gpu) = st.gpu.take() {
                unsafe { gpu.destroy(gl) };
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn render_gl_inner(
        gl: &glow::Context,
        st: &mut GlViewportState,
        prev_fbo: Option<glow::Framebuffer>,
        vp_px: [i32; 4],
        clip_px: [i32; 4],
        fb_w: u32,
        fb_h: u32,
        mesh_version: u64,
        maps_version: u64,
        params: &GlDrawParams,
        capture_screenshot: bool,
        captured_out: &mut Option<(u32, u32, Vec<u8>)>,
    ) -> Result<(), String> {
        if st.gpu.is_none() {
            st.gpu = Some(GlGpuResources::init(gl)?);
        }

        // Borrow split: borrow meshes/maps out of `st` alongside `st.gpu`.
        let GlViewportState {
            ref meshes,
            ref maps,
            ref mut pending_dirty_rect,
            ref mut pending_full_upload,
            ref material_channels,
            ref mut gpu,
            ..
        } = *st;
        let gpu = gpu.as_mut().expect("gpu initialized");

        if !gpu.is_es {
            gl.disable(glow::FRAMEBUFFER_SRGB);
        }

        gpu.ensure_fbo_size(gl, fb_w, fb_h)?;
        gpu.upload_meshes(gl, meshes, mesh_version)?;
        gpu.upload_maps(
            gl,
            maps,
            maps_version,
            *pending_dirty_rect,
            *pending_full_upload,
            material_channels,
        );
        *pending_dirty_rect = None;
        *pending_full_upload = false;

        let filter = if params.nearest_filter {
            glow::NEAREST
        } else {
            glow::LINEAR
        } as i32;
        for tex in [
            gpu.tex_diffuse,
            gpu.tex_normal,
            gpu.tex_ormh,
            gpu.tex_emission,
        ] {
            gl.bind_texture(glow::TEXTURE_2D, Some(tex));
            gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MIN_FILTER, filter);
            gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MAG_FILTER, filter);
        }

        // 1. Render 3D scene into offscreen RGBA8 + DEPTH24 FBO
        gl.bind_framebuffer(glow::FRAMEBUFFER, Some(gpu.fbo));
        gl.viewport(0, 0, fb_w as i32, fb_h as i32);
        gl.disable(glow::SCISSOR_TEST);
        gl.disable(glow::BLEND);
        gl.color_mask(true, true, true, true);
        gl.depth_mask(true);
        gl.enable(glow::DEPTH_TEST);
        gl.depth_func(glow::LEQUAL);
        gl.clear_color(params.bg_rgba[0], params.bg_rgba[1], params.bg_rgba[2], 1.0);
        gl.clear(glow::COLOR_BUFFER_BIT | glow::DEPTH_BUFFER_BIT);

        gl.use_program(Some(gpu.mesh_program));
        gl.uniform_matrix_4_f32_slice(gpu.u_mvp.as_ref(), false, &params.mvp_cols);

        gl.active_texture(glow::TEXTURE0);
        gl.bind_texture(glow::TEXTURE_2D, Some(gpu.tex_diffuse));
        gl.uniform_1_i32(gpu.u_diffuse.as_ref(), 0);

        gl.active_texture(glow::TEXTURE1);
        gl.bind_texture(glow::TEXTURE_2D, Some(gpu.tex_normal));
        gl.uniform_1_i32(gpu.u_normal.as_ref(), 1);

        gl.active_texture(glow::TEXTURE2);
        gl.bind_texture(glow::TEXTURE_2D, Some(gpu.tex_ormh));
        gl.uniform_1_i32(gpu.u_ormh.as_ref(), 2);

        gl.active_texture(glow::TEXTURE3);
        gl.bind_texture(glow::TEXTURE_2D, Some(gpu.tex_emission));
        gl.uniform_1_i32(gpu.u_emission.as_ref(), 3);

        gl.uniform_3_f32_slice(gpu.u_eye_pos.as_ref(), &params.eye_pos);
        gl.uniform_3_f32_slice(gpu.u_ortho_view_dir.as_ref(), &params.ortho_view_dir);
        gl.uniform_1_i32(gpu.u_is_ortho.as_ref(), if params.is_ortho { 1 } else { 0 });
        gl.uniform_3_f32_slice(gpu.u_light_dir.as_ref(), &params.light_dir);
        gl.uniform_3_f32_slice(gpu.u_light_color.as_ref(), &params.light_color);
        gl.uniform_1_f32(gpu.u_light_intensity.as_ref(), params.light_intensity);
        gl.uniform_1_f32(gpu.u_exposure.as_ref(), params.exposure);
        gl.uniform_1_f32(gpu.u_ambient_strength.as_ref(), params.ambient_strength);
        gl.uniform_1_f32(gpu.u_env_rotation.as_ref(), params.env_rotation);
        gl.uniform_1_i32(gpu.u_is_unlit.as_ref(), if params.is_unlit { 1 } else { 0 });
        gl.uniform_1_i32(gpu.u_solo_mode.as_ref(), params.solo_mode);
        gl.uniform_1_f32(gpu.u_tiling.as_ref(), params.tiling);
        gl.uniform_1_i32(
            gpu.u_parallax_enabled.as_ref(),
            if params.parallax_enabled { 1 } else { 0 },
        );
        gl.uniform_1_f32(gpu.u_parallax_scale.as_ref(), params.parallax_scale);
        gl.uniform_1_i32(gpu.u_parallax_steps.as_ref(), params.parallax_steps as i32);
        let env_spec = params.env_preset.spec();
        gl.uniform_3_f32_slice(gpu.u_sky_top.as_ref(), &env_spec.sky_top);
        gl.uniform_3_f32_slice(gpu.u_sky_horizon.as_ref(), &env_spec.sky_horizon);
        gl.uniform_3_f32_slice(gpu.u_ground_bottom.as_ref(), &env_spec.ground_bottom);
        gl.uniform_3_f32_slice(gpu.u_hemi_low.as_ref(), &env_spec.hemi_low);
        gl.uniform_3_f32_slice(gpu.u_hemi_high.as_ref(), &env_spec.hemi_high);

        if params.show_wireframe {
            gl.enable(glow::POLYGON_OFFSET_FILL);
            gl.polygon_offset(1.0, 1.0);
        } else {
            gl.disable(glow::POLYGON_OFFSET_FILL);
        }

        for sub in &gpu.submeshes {
            if sub.index_count <= 0 {
                continue;
            }
            if sub.is_double_sided {
                gl.disable(glow::CULL_FACE);
                gl.uniform_1_i32(gpu.u_double_sided.as_ref(), 1);
            } else {
                gl.enable(glow::CULL_FACE);
                gl.cull_face(glow::BACK);
                gl.front_face(glow::CCW);
                gl.uniform_1_i32(gpu.u_double_sided.as_ref(), 0);
            }
            gl.bind_vertex_array(Some(sub.vao));
            gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(sub.ebo));
            gl.draw_elements(glow::TRIANGLES, sub.index_count, glow::UNSIGNED_INT, 0);
        }

        gl.disable(glow::POLYGON_OFFSET_FILL);

        // 2. Wireframe overlay pass
        if params.show_wireframe {
            gl.disable(glow::CULL_FACE);
            gl.use_program(Some(gpu.wire_program));
            gl.uniform_matrix_4_f32_slice(gpu.wire_u_mvp.as_ref(), false, &params.mvp_cols);
            gl.uniform_4_f32(
                gpu.wire_u_color.as_ref(),
                196.0 / 255.0,
                181.0 / 255.0,
                80.0 / 255.0,
                1.0,
            );
            for sub in &gpu.submeshes {
                if sub.wire_index_count <= 0 {
                    continue;
                }
                gl.bind_vertex_array(Some(sub.vao));
                gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(sub.wire_ebo));
                gl.draw_elements(glow::LINES, sub.wire_index_count, glow::UNSIGNED_INT, 0);
            }
        }

        // 2b. Optional GPU readback from offscreen FBO (zero overhead on normal frames)
        if capture_screenshot && fb_w > 0 && fb_h > 0 {
            let w = fb_w as usize;
            let h = fb_h as usize;
            let row_bytes = w * 4;
            let mut raw = vec![0u8; row_bytes * h];
            gl.pixel_store_i32(glow::PACK_ALIGNMENT, 1);
            gl.read_pixels(
                0,
                0,
                fb_w as i32,
                fb_h as i32,
                glow::RGBA,
                glow::UNSIGNED_BYTE,
                glow::PixelPackData::Slice(raw.as_mut_slice()),
            );
            let mut flipped = vec![0u8; raw.len()];
            for y in 0..h {
                let src_start = (h - 1 - y) * row_bytes;
                let dst_start = y * row_bytes;
                flipped[dst_start..dst_start + row_bytes]
                    .copy_from_slice(&raw[src_start..src_start + row_bytes]);
            }
            *captured_out = Some((fb_w, fb_h, flipped));
        }

        // 3. Blit offscreen FBO color texture to previous framebuffer over `vp`, scissored to `clip`
        for unit in [glow::TEXTURE1, glow::TEXTURE2, glow::TEXTURE3] {
            gl.active_texture(unit);
            gl.bind_texture(glow::TEXTURE_2D, None);
        }
        gl.bind_framebuffer(glow::FRAMEBUFFER, prev_fbo);
        gl.viewport(vp_px[0], vp_px[1], vp_px[2], vp_px[3]);
        gl.enable(glow::SCISSOR_TEST);
        gl.scissor(clip_px[0], clip_px[1], clip_px[2], clip_px[3]);
        gl.disable(glow::DEPTH_TEST);
        gl.disable(glow::CULL_FACE);
        gl.disable(glow::BLEND);
        gl.active_texture(glow::TEXTURE0);
        gl.bind_texture(glow::TEXTURE_2D, Some(gpu.fbo_color_tex));
        gl.use_program(Some(gpu.blit_program));
        gl.uniform_1_i32(gpu.blit_u_tex.as_ref(), 0);
        gl.bind_vertex_array(Some(gpu.blit_vao));
        gl.draw_arrays(glow::TRIANGLES, 0, 6);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::create_primitive;
    use crate::types::{MeshPrimitive, Vertex};

    #[test]
    fn viewport_metrics_and_draw_params_across_aspect_ratios_and_hidpi() {
        let cube = create_primitive(MeshPrimitive::Cube);
        let plane = create_primitive(MeshPrimitive::Plane);
        let meshes = vec![cube, plane];
        let mut vp = Viewport3DState::default();
        let bg = [18, 20, 16];

        // Wide, tall, square, and HiDPI viewports
        let cases = [
            (1600.0, 400.0, 1.0, 1.0),
            (400.0, 1200.0, 1.0, 1.0),
            (512.0, 512.0, 1.5, 1.0),
            (800.0, 600.0, 2.0, 0.75),
        ];

        for (lw, lh, ppp, rs) in cases {
            let m = compute_viewport_metrics(lw, lh, ppp, rs);
            let exp_w = (lw * ppp * rs).round() as u32;
            let exp_h = (lh * ppp * rs).round() as u32;
            assert_eq!(m.physical_width, exp_w);
            assert_eq!(m.physical_height, exp_h);
            assert!((m.aspect_ratio - (exp_w as f32 / exp_h as f32)).abs() < 1e-6);

            for proj_mode in [ProjectionMode::Perspective, ProjectionMode::Orthographic] {
                vp.camera.projection = proj_mode;
                let params = build_gl_draw_params(&meshes, &vp, m, bg);

                let expected_view = vp.camera.view_matrix();
                let expected_proj = vp.camera.proj_matrix(m.aspect_ratio);
                let expected_mvp = expected_proj.mul_mat4(&expected_view);

                assert_eq!(params.view, expected_view);
                assert_eq!(params.proj, expected_proj);
                assert_eq!(params.mvp, expected_mvp);
                assert_eq!(params.mvp_cols, expected_mvp.to_cols_array());
                assert_eq!(params.is_ortho, proj_mode == ProjectionMode::Orthographic);

                assert_eq!(params.submeshes.len(), 2);
                assert!(!params.submeshes[0].is_double_sided);
                assert!(params.submeshes[1].is_double_sided);
            }
        }
    }

    #[test]
    fn pack_mesh_buffers_and_wireframe_edges_are_valid() {
        let mut cube = create_primitive(MeshPrimitive::Cube);
        cube.vertices[0].position[0] = f32::NAN;
        let plane = create_primitive(MeshPrimitive::Plane);

        let packed = pack_mesh_buffers(&[cube, plane]);
        assert_eq!(packed.submeshes.len(), 2);
        assert_eq!(packed.submeshes[0].vertex_count, 24);
        assert_eq!(packed.submeshes[0].vertices.len(), 24 * 12);
        assert!(packed.submeshes[0].vertices.iter().all(|v| v.is_finite()));
        assert!(!packed.submeshes[0].is_double_sided);

        assert!(packed.submeshes[1].is_double_sided);
        // Plane is a quad (2 tris sharing diagonal) -> 5 unique undirected edges -> 10 indices
        assert_eq!(packed.submeshes[1].indices.len(), 6);
        assert_eq!(packed.submeshes[1].wire_indices.len(), 10);

        // Degenerate and out-of-range indices are filtered cleanly
        let bad = MeshData {
            name: "Tiny".to_string(),
            vertices: vec![Vertex::default(), Vertex::default(), Vertex::default()],
            indices: vec![0, 1, 2, 0, 1, 99, 2],
        };
        let packed_bad = pack_mesh_buffers(&[bad]);
        assert_eq!(packed_bad.submeshes[0].indices, vec![0, 1, 2]);
        assert!(!packed_bad.submeshes[0].is_double_sided);

        let single_tri = MeshData {
            name: "SingleTri".to_string(),
            vertices: vec![Vertex::default(), Vertex::default(), Vertex::default()],
            indices: vec![0, 1, 2],
        };
        let packed_single = pack_mesh_buffers(&[single_tri]);
        assert!(packed_single.submeshes[0].is_double_sided);

        // pack_wireframe_edges deduplicates undirected edges and skips self-loops
        let edges = pack_wireframe_edges(&[0, 1, 2, 2, 1, 0, 1, 1, 2]);
        assert_eq!(edges, vec![0, 1, 1, 2, 0, 2]);
    }

    #[test]
    fn pack_pbr_textures_packs_all_four_rgba8_maps() {
        let mut maps = PbrMaps::neutral(2, 2);
        maps.diffuse[0..4].copy_from_slice(&[200, 100, 50, 255]);
        maps.normal[0] = [0.0, 0.0, 1.0];
        maps.normal[1] = [-1.0, 1.0, 0.0];
        maps.ao[0] = 0.5;
        maps.roughness[0] = 0.25;
        maps.metallic[0] = 1.0;
        maps.height_map[0] = 0.75;
        maps.emission[0] = [1.0, 0.5, 0.0];

        let packed = pack_pbr_textures(&maps);
        assert_eq!(packed.width, 2);
        assert_eq!(packed.height, 2);
        assert_eq!(packed.diffuse.len(), 16);
        assert_eq!(packed.normal.len(), 16);
        assert_eq!(packed.ormh.len(), 16);
        assert_eq!(packed.emission.len(), 16);

        assert_eq!(&packed.diffuse[0..4], &[200, 100, 50, 255]);
        assert_eq!(&packed.normal[0..4], &[128, 128, 255, 255]);
        assert_eq!(&packed.normal[4..8], &[0, 255, 128, 255]);
        assert_eq!(&packed.ormh[0..4], &[128, 64, 255, 191]);
        assert_eq!(&packed.emission[0..4], &[255, 128, 0, 255]);

        // 0x0 fallback returns 1x1 valid textures
        let empty = PbrMaps::neutral(0, 0);
        let fallback = pack_pbr_textures(&empty);
        assert_eq!(fallback.width, 1);
        assert_eq!(fallback.height, 1);
        assert_eq!(fallback.diffuse.len(), 4);
    }

    #[test]
    fn shader_sources_support_140_330_and_300_es() {
        let s140 = gl_shader_sources_for_version(false, 140);
        assert!(s140.mesh_vert.starts_with("#version 140\n"));
        assert!(!s140.mesh_frag.contains("precision highp float"));
        assert!(s140.mesh_frag.contains("gl_FrontFacing"));
        assert!(s140.wire_vert.contains("0.0005"));

        let s330 = gl_shader_sources_for_version(false, 330);
        assert!(s330.mesh_vert.starts_with("#version 330 core\n"));
        assert!(!s330.mesh_frag.contains("precision highp float"));
        for solo in 1..=7 {
            assert!(s330.mesh_frag.contains(&format!("u_solo_mode == {solo}")));
        }

        let s300es = gl_shader_sources_for_version(true, 300);
        assert!(s300es
            .mesh_vert
            .starts_with("#version 300 es\nprecision highp float;\n"));
        assert!(s300es
            .mesh_frag
            .starts_with("#version 300 es\nprecision highp float;\n"));
        assert!(s300es
            .blit_frag
            .starts_with("#version 300 es\nprecision highp float;\n"));

        assert_eq!(parse_glsl_version_str("3.30 NVIDIA"), (false, 330));
        assert_eq!(parse_glsl_version_str("1.40 - Build"), (false, 140));
        assert_eq!(parse_glsl_version_str("OpenGL ES GLSL ES 3.00"), (true, 300));
    }

    #[test]
    fn gl_viewport_scene_sync_and_callback_state() {
        let scene = GlViewportScene::new();
        assert!(scene.is_gl_active());
        assert_eq!(scene.gl_error(), None);
        assert_eq!(scene.last_metrics(), None);

        let cube = create_primitive(MeshPrimitive::Cube);
        let maps = PbrMaps::neutral(8, 8);
        let mut vp = Viewport3DState::default();
        vp.solo = ChannelId::Metallic;
        vp.show_wireframe = true;

        scene.sync_scene(
            std::slice::from_ref(&cube),
            1,
            &maps,
            1,
            &vp,
            [18, 20, 16],
            1.25,
        );

        let params = scene.current_draw_params();
        assert_eq!(params.solo_mode, 5);
        assert!(params.show_wireframe);
        assert_eq!(params.submeshes.len(), 1);
        assert!((params.metrics.render_scale - 1.25).abs() < 1e-6);

        let rect = egui::Rect::from_min_size(egui::pos2(10.0, 20.0), egui::vec2(320.0, 200.0));
        let cb = scene.paint_callback(rect);
        assert_eq!(cb.rect, rect);

        scene.destroy(None);
        assert!(scene.is_gl_active());
    }

    #[test]
    fn camera_proj_matrix_equivalence_and_aspect_scaling() {
        let cube = create_primitive(MeshPrimitive::Cube);
        let mut vp = Viewport3DState::default();
        vp.camera.fov_deg = 50.0;

        let wide_m = compute_viewport_metrics(1600.0, 400.0, 1.0, 1.0);
        let tall_m = compute_viewport_metrics(400.0, 1200.0, 1.0, 1.0);

        // Perspective equivalence
        let p_wide = build_gl_draw_params(std::slice::from_ref(&cube), &vp, wide_m, [0, 0, 0]);
        let p_tall = build_gl_draw_params(std::slice::from_ref(&cube), &vp, tall_m, [0, 0, 0]);
        assert_eq!(p_wide.proj, vp.camera.proj_matrix(4.0));
        assert_eq!(p_tall.proj, vp.camera.proj_matrix(1.0 / 3.0));
        // Wide viewport scales X by 1/4 relative to square, preserving Y focal length:
        assert!((p_wide.proj.cols[1][1] - p_tall.proj.cols[1][1]).abs() < 1e-6);
        assert!((p_wide.proj.cols[0][0] * 12.0 - p_tall.proj.cols[0][0]).abs() < 1e-5);

        // Orthographic equivalence
        vp.camera.projection = ProjectionMode::Orthographic;
        vp.camera.ortho_scale = 2.0;
        let o_wide = build_gl_draw_params(std::slice::from_ref(&cube), &vp, wide_m, [0, 0, 0]);
        let expected_ortho = Mat4::orthographic_rh(-8.0, 8.0, -2.0, 2.0, 0.05, 250.0);
        for c in 0..4 {
            for r in 0..4 {
                assert!((o_wide.proj.cols[c][r] - expected_ortho.cols[c][r]).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn gl_viewport_scene_dirty_version_caching() {
        let scene = GlViewportScene::new();
        let cube = create_primitive(MeshPrimitive::Cube);
        let sphere = create_primitive(MeshPrimitive::Sphere);
        let maps = PbrMaps::neutral(4, 4);
        let vp = Viewport3DState::default();

        scene.sync_scene(std::slice::from_ref(&cube), 10, &maps, 20, &vp, [0, 0, 0], 1.0);
        assert_eq!(scene.current_draw_params().submeshes[0].name, "Cube");

        // Same mesh_version does NOT re-upload/overwrite mesh state
        scene.sync_scene(std::slice::from_ref(&sphere), 10, &maps, 20, &vp, [0, 0, 0], 1.0);
        assert_eq!(scene.current_draw_params().submeshes[0].name, "Cube");

        // Incrementing mesh_version updates meshes immediately
        scene.sync_scene(std::slice::from_ref(&sphere), 11, &maps, 20, &vp, [0, 0, 0], 1.0);
        assert_eq!(scene.current_draw_params().submeshes[0].name, "Sphere");
    }
}
