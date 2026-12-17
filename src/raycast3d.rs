use std::collections::BTreeMap;

use crate::math::{Mat4, Vec3, Vec4};
use crate::types::{Camera3D, MeshData, NavMode, ProjectionMode, Vertex};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RayHit3D {
    pub mesh_index: usize,
    pub tri_index: usize,
    pub t: f32,
    pub world_pos: Vec3,
    pub world_normal: Vec3,
    pub uv: [f32; 2],
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SeamTexelSample {
    pub px: u32,
    pub py: u32,
    /// Normalized radial distance from brush center [0.0..=1.0].
    pub norm_dist: f32,
}

/// Computes the inverse of a column-major 4x4 matrix (`Mat4::cols[col][row]`),
/// returning `None` for singular or non-finite matrices.
pub fn mat4_inverse(m: &Mat4) -> Option<Mat4> {
    let mut aug = [[0.0f64; 8]; 4];
    for r in 0..4 {
        for c in 0..4 {
            let v = m.cols[c][r] as f64;
            if !v.is_finite() {
                return None;
            }
            aug[r][c] = v;
        }
        aug[r][4 + r] = 1.0;
    }

    for col in 0..4 {
        let mut pivot_row = col;
        let mut best = aug[col][col].abs();
        for (r, row) in aug.iter().enumerate().skip(col + 1) {
            let cand = row[col].abs();
            if cand > best {
                best = cand;
                pivot_row = r;
            }
        }
        if !best.is_finite() || best <= 1e-12 {
            return None;
        }
        if pivot_row != col {
            aug.swap(col, pivot_row);
        }

        let inv_pivot = 1.0 / aug[col][col];
        for entry in &mut aug[col] {
            *entry *= inv_pivot;
        }

        let pivot_vals = aug[col];
        for (r, row) in aug.iter_mut().enumerate() {
            if r == col {
                continue;
            }
            let factor = row[col];
            if factor != 0.0 {
                for (dst, src) in row.iter_mut().zip(pivot_vals.iter()) {
                    *dst -= factor * *src;
                }
            }
        }
    }

    let mut cols = [[0.0f32; 4]; 4];
    for c in 0..4 {
        for r in 0..4 {
            let v = aug[r][4 + c] as f32;
            if !v.is_finite() {
                return None;
            }
            cols[c][r] = v;
        }
    }
    Some(Mat4 { cols })
}

/// Converts a 2D screen point inside `viewport_rect` (`[x, y, w, h]`, top-down Y)
/// into a world-space ray `(origin, normalized_dir)` for Perspective or Orthographic cameras.
pub fn screen_point_to_ray(
    screen_pos: [f32; 2],
    viewport_rect: [f32; 4],
    camera: &Camera3D,
    aspect: f32,
) -> Option<(Vec3, Vec3)> {
    let [px, py] = screen_pos;
    let [rx, ry, rw, rh] = viewport_rect;
    if !px.is_finite()
        || !py.is_finite()
        || !rx.is_finite()
        || !ry.is_finite()
        || !rw.is_finite()
        || !rh.is_finite()
        || rw <= 0.0
        || rh <= 0.0
    {
        return None;
    }

    if px < rx || px > rx + rw || py < ry || py > ry + rh {
        return None;
    }

    let eff_aspect = if aspect.is_finite() && aspect > 1e-4 {
        aspect
    } else {
        rw / rh
    };

    match camera.nav_mode {
        NavMode::Orbit => {
            if !camera.orbit_distance.is_finite()
                || camera.orbit_distance <= 1e-6
                || !camera.orbit_yaw.is_finite()
                || !camera.orbit_pitch.is_finite()
                || !camera.target.is_finite()
            {
                return None;
            }
        }
        NavMode::Fly => {
            if !camera.fly_pos.is_finite()
                || !camera.fly_yaw.is_finite()
                || !camera.fly_pitch.is_finite()
            {
                return None;
            }
        }
    }
    match camera.projection {
        ProjectionMode::Orthographic => {
            if !camera.ortho_scale.is_finite() || camera.ortho_scale <= 1e-6 {
                return None;
            }
        }
        ProjectionMode::Perspective => {
            if !camera.fov_deg.is_finite() || camera.fov_deg <= 1e-4 || camera.fov_deg >= 179.9 {
                return None;
            }
        }
    }

    let vp = camera.proj_matrix(eff_aspect).mul_mat4(&camera.view_matrix());
    let inv_vp = mat4_inverse(&vp)?;

    let ndc_x = 2.0 * (px - rx) / rw - 1.0;
    let ndc_y = 1.0 - 2.0 * (py - ry) / rh;

    let near_h = inv_vp.mul_vec4(Vec4::new(ndc_x, ndc_y, -1.0, 1.0));
    let far_h = inv_vp.mul_vec4(Vec4::new(ndc_x, ndc_y, 1.0, 1.0));

    if !near_h.w.is_finite()
        || !far_h.w.is_finite()
        || near_h.w.abs() <= 1e-7
        || far_h.w.abs() <= 1e-7
    {
        return None;
    }

    let near_world = near_h.xyz() / near_h.w;
    let far_world = far_h.xyz() / far_h.w;
    if !near_world.is_finite() || !far_world.is_finite() {
        return None;
    }

    let delta = far_world - near_world;
    if delta.length_sq() <= 1e-12 {
        return None;
    }
    Some((near_world, delta.normalized()))
}

/// Möller–Trumbore ray-triangle intersection returning `(t, uv, world_normal)`.
pub fn ray_intersect_triangle_uv(
    origin: Vec3,
    dir: Vec3,
    v0: &Vertex,
    v1: &Vertex,
    v2: &Vertex,
    double_sided: bool,
) -> Option<(f32, [f32; 2], Vec3)> {
    const BARY_EPS: f32 = 1e-5;

    let p0 = Vec3::from_array(v0.position);
    let p1 = Vec3::from_array(v1.position);
    let p2 = Vec3::from_array(v2.position);
    if !origin.is_finite()
        || !dir.is_finite()
        || !p0.is_finite()
        || !p1.is_finite()
        || !p2.is_finite()
    {
        return None;
    }

    let e1 = p1 - p0;
    let e2 = p2 - p0;
    let face_cross = e1.cross(e2);
    if face_cross.length_sq() <= 1e-16 {
        return None;
    }

    let h = dir.cross(e2);
    let a = e1.dot(h);
    if !a.is_finite() {
        return None;
    }
    if double_sided {
        if a.abs() <= 1e-8 {
            return None;
        }
    } else if a <= 1e-8 {
        return None;
    }

    let f = 1.0 / a;
    let s = origin - p0;
    let u_bary = f * s.dot(h);
    if !u_bary.is_finite() || u_bary < -BARY_EPS || u_bary > 1.0 + BARY_EPS {
        return None;
    }

    let q = s.cross(e1);
    let v_bary = f * dir.dot(q);
    if !v_bary.is_finite() || v_bary < -BARY_EPS || u_bary + v_bary > 1.0 + BARY_EPS {
        return None;
    }

    let t = f * e2.dot(q);
    if !t.is_finite() || t <= 1e-5 {
        return None;
    }

    let cu = u_bary.max(0.0);
    let cv = v_bary.max(0.0);
    let cw = (1.0 - u_bary - v_bary).max(0.0);
    let sum = cu + cv + cw;
    let (w0, w1, w2) = if sum > 1e-8 {
        (cw / sum, cu / sum, cv / sum)
    } else {
        (1.0, 0.0, 0.0)
    };

    let uv = [
        w0 * v0.uv[0] + w1 * v1.uv[0] + w2 * v2.uv[0],
        w0 * v0.uv[1] + w1 * v1.uv[1] + w2 * v2.uv[1],
    ];
    if !uv[0].is_finite() || !uv[1].is_finite() {
        return None;
    }

    let n0 = Vec3::from_array(v0.normal);
    let n1 = Vec3::from_array(v1.normal);
    let n2 = Vec3::from_array(v2.normal);
    let interp_n = n0 * w0 + n1 * w1 + n2 * w2;
    let mut world_normal = if interp_n.is_finite() && interp_n.length_sq() > 1e-12 {
        interp_n.normalized()
    } else {
        face_cross.normalized()
    };

    if double_sided && a < 0.0 {
        world_normal = -world_normal;
    }

    Some((t, uv, world_normal))
}

/// Raycasts against all triangles in `meshes` (single-sided front faces) and returns the closest hit
/// with `uv` wrapped by `(uv * tiling).rem_euclid(1.0)`.
pub fn raycast_scene(
    origin: Vec3,
    dir: Vec3,
    meshes: &[MeshData],
    tiling: f32,
) -> Option<RayHit3D> {
    raycast_scene_ex(origin, dir, meshes, tiling, false)
}

/// Extended scene raycast supporting `double_sided` triangles.
pub fn raycast_scene_ex(
    origin: Vec3,
    dir: Vec3,
    meshes: &[MeshData],
    tiling: f32,
    double_sided: bool,
) -> Option<RayHit3D> {
    if !origin.is_finite() || !dir.is_finite() {
        return None;
    }
    let dir_len_sq = dir.length_sq();
    if dir_len_sq <= 1e-12 {
        return None;
    }
    let unit_dir = dir / dir_len_sq.sqrt();
    let eff_tiling = if tiling.is_finite() {
        tiling.max(0.01)
    } else {
        1.0
    };

    let mut best: Option<RayHit3D> = None;
    let mut best_t = f32::INFINITY;

    for (mesh_index, mesh) in meshes.iter().enumerate() {
        let v_len = mesh.vertices.len();
        for (tri_index, tri) in mesh.indices.chunks_exact(3).enumerate() {
            let i0 = tri[0] as usize;
            let i1 = tri[1] as usize;
            let i2 = tri[2] as usize;
            if i0 >= v_len || i1 >= v_len || i2 >= v_len {
                continue;
            }
            if let Some((t, raw_uv, world_normal)) = ray_intersect_triangle_uv(
                origin,
                unit_dir,
                &mesh.vertices[i0],
                &mesh.vertices[i1],
                &mesh.vertices[i2],
                double_sided,
            ) {
                if t < best_t {
                    best_t = t;
                    let wrapped_uv = [
                        (raw_uv[0] * eff_tiling).rem_euclid(1.0),
                        (raw_uv[1] * eff_tiling).rem_euclid(1.0),
                    ];
                    best = Some(RayHit3D {
                        mesh_index,
                        tri_index,
                        t,
                        world_pos: origin + unit_dir * t,
                        world_normal,
                        uv: wrapped_uv,
                    });
                }
            }
        }
    }

    best
}

/// Estimates the world-space brush radius corresponding to `brush_size_px` on `mesh`'s `tri_index`.
pub fn compute_hit_world_radius(
    mesh: &MeshData,
    tri_index: usize,
    brush_size_px: f32,
    tex_w: u32,
    tex_h: u32,
    tiling: f32,
) -> f32 {
    let radius_px = if brush_size_px.is_finite() {
        (brush_size_px * 0.5).max(0.75)
    } else {
        0.75
    };
    let eff_tiling = if tiling.is_finite() {
        tiling.max(0.01)
    } else {
        1.0
    };

    if tex_w == 0 || tex_h == 0 {
        return 0.05;
    }

    let base = tri_index.saturating_mul(3);
    if base + 2 >= mesh.indices.len() {
        return 0.05;
    }
    let i0 = mesh.indices[base] as usize;
    let i1 = mesh.indices[base + 1] as usize;
    let i2 = mesh.indices[base + 2] as usize;
    if i0 >= mesh.vertices.len() || i1 >= mesh.vertices.len() || i2 >= mesh.vertices.len() {
        return 0.05;
    }

    let v0 = &mesh.vertices[i0];
    let v1 = &mesh.vertices[i1];
    let v2 = &mesh.vertices[i2];

    let p0 = Vec3::from_array(v0.position);
    let p1 = Vec3::from_array(v1.position);
    let p2 = Vec3::from_array(v2.position);
    if !p0.is_finite() || !p1.is_finite() || !p2.is_finite() {
        return 0.05;
    }

    let area_3d = 0.5 * (p1 - p0).cross(p2 - p0).length();

    let tw = tex_w as f32;
    let th = tex_h as f32;
    let du1 = (v1.uv[0] - v0.uv[0]) * eff_tiling * tw;
    let dv1 = (v1.uv[1] - v0.uv[1]) * eff_tiling * th;
    let du2 = (v2.uv[0] - v0.uv[0]) * eff_tiling * tw;
    let dv2 = (v2.uv[1] - v0.uv[1]) * eff_tiling * th;
    let area_texels = 0.5 * (du1 * dv2 - du2 * dv1).abs();

    if area_3d.is_finite() && area_texels.is_finite() && area_3d > 1e-10 && area_texels > 1e-6 {
        let world_per_texel = (area_3d / area_texels).sqrt();
        (radius_px * world_per_texel).clamp(1e-4, 100.0)
    } else {
        0.05
    }
}

#[derive(Clone, Copy)]
struct ClipVertex {
    pos: Vec3,
    suv: [f32; 2],
}

impl ClipVertex {
    #[inline]
    fn lerp(self, other: Self, t: f32) -> Self {
        Self {
            pos: self.pos.lerp(other.pos, t),
            suv: [
                self.suv[0] + (other.suv[0] - self.suv[0]) * t,
                self.suv[1] + (other.suv[1] - self.suv[1]) * t,
            ],
        }
    }
}

/// Clips a triangle against the 6 planes of an axis-aligned bounding box `[min_b, max_b]`
/// to obtain tight scaled-UV bounds for the portion of the triangle inside the brush sphere AABB.
fn clip_tri_aabb_uv_bounds(
    tri: [ClipVertex; 3],
    min_b: Vec3,
    max_b: Vec3,
) -> Option<([f32; 2], [f32; 2])> {
    let mut poly = [tri[0]; 12];
    let mut count = 3usize;
    poly[0] = tri[0];
    poly[1] = tri[1];
    poly[2] = tri[2];

    let planes: [(usize, f32, f32); 6] = [
        (0, 1.0, -min_b.x),
        (0, -1.0, max_b.x),
        (1, 1.0, -min_b.y),
        (1, -1.0, max_b.y),
        (2, 1.0, -min_b.z),
        (2, -1.0, max_b.z),
    ];

    for (axis, sign, offset) in planes {
        if count < 3 {
            return None;
        }
        let mut next = [tri[0]; 12];
        let mut next_count = 0usize;

        let eval = |p: Vec3| -> f32 {
            let coord = match axis {
                0 => p.x,
                1 => p.y,
                _ => p.z,
            };
            sign * coord + offset
        };

        for i in 0..count {
            let a = poly[i];
            let b = poly[(i + 1) % count];
            let da = eval(a.pos);
            let db = eval(b.pos);
            let a_in = da >= 0.0;
            let b_in = db >= 0.0;

            if a_in && b_in {
                if next_count < next.len() {
                    next[next_count] = b;
                    next_count += 1;
                }
            } else if a_in && !b_in {
                let denom = da - db;
                let t = if denom.abs() > 1e-12 {
                    (da / denom).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                if next_count < next.len() {
                    next[next_count] = a.lerp(b, t);
                    next_count += 1;
                }
            } else if !a_in && b_in {
                let denom = da - db;
                let t = if denom.abs() > 1e-12 {
                    (da / denom).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                if next_count < next.len() {
                    next[next_count] = a.lerp(b, t);
                    next_count += 1;
                }
                if next_count < next.len() {
                    next[next_count] = b;
                    next_count += 1;
                }
            }
        }

        poly = next;
        count = next_count;
    }

    if count < 3 {
        return None;
    }

    let mut min_uv = [f32::INFINITY, f32::INFINITY];
    let mut max_uv = [f32::NEG_INFINITY, f32::NEG_INFINITY];
    for v in &poly[..count] {
        min_uv[0] = min_uv[0].min(v.suv[0]);
        min_uv[1] = min_uv[1].min(v.suv[1]);
        max_uv[0] = max_uv[0].max(v.suv[0]);
        max_uv[1] = max_uv[1].max(v.suv[1]);
    }
    Some((min_uv, max_uv))
}

/// Collects all UV texels across `meshes` within `world_radius` of `hit.world_pos`,
/// enabling seamless 3D brush painting across arbitrary UV island seams and tiling boundaries.
pub fn collect_3d_seam_texels(
    meshes: &[MeshData],
    hit: &RayHit3D,
    world_radius: f32,
    tex_w: u32,
    tex_h: u32,
    tiling: f32,
) -> Vec<SeamTexelSample> {
    const UV_BARY_EPS: f32 = 1e-4;

    if tex_w == 0
        || tex_h == 0
        || !world_radius.is_finite()
        || world_radius <= 0.0
        || !hit.world_pos.is_finite()
        || !hit.world_normal.is_finite()
    {
        return Vec::new();
    }

    let hit_n_sq = hit.world_normal.length_sq();
    if hit_n_sq <= 1e-12 {
        return Vec::new();
    }
    let hit_n = hit.world_normal / hit_n_sq.sqrt();
    let eff_tiling = if tiling.is_finite() {
        tiling.max(0.01)
    } else {
        1.0
    };

    let pad = world_radius + 1e-4;
    let q_min = hit.world_pos - Vec3::new(pad, pad, pad);
    let q_max = hit.world_pos + Vec3::new(pad, pad, pad);
    let tw = tex_w as f32;
    let th = tex_h as f32;
    let tw_i = tex_w as i32;
    let th_i = tex_h as i32;

    let mut samples: BTreeMap<(u32, u32), f32> = BTreeMap::new();

    for mesh in meshes {
        let v_len = mesh.vertices.len();
        for tri in mesh.indices.chunks_exact(3) {
            let i0 = tri[0] as usize;
            let i1 = tri[1] as usize;
            let i2 = tri[2] as usize;
            if i0 >= v_len || i1 >= v_len || i2 >= v_len {
                continue;
            }

            let v0 = &mesh.vertices[i0];
            let v1 = &mesh.vertices[i1];
            let v2 = &mesh.vertices[i2];

            let p0 = Vec3::from_array(v0.position);
            let p1 = Vec3::from_array(v1.position);
            let p2 = Vec3::from_array(v2.position);
            if !p0.is_finite() || !p1.is_finite() || !p2.is_finite() {
                continue;
            }

            let tri_min = p0.min(p1).min(p2);
            let tri_max = p0.max(p1).max(p2);
            if tri_max.x < q_min.x
                || tri_min.x > q_max.x
                || tri_max.y < q_min.y
                || tri_min.y > q_max.y
                || tri_max.z < q_min.z
                || tri_min.z > q_max.z
            {
                continue;
            }

            let face_cross = (p1 - p0).cross(p2 - p0);
            let face_len_sq = face_cross.length_sq();
            if face_len_sq <= 1e-16 {
                continue;
            }
            let tri_normal = face_cross / face_len_sq.sqrt();
            if tri_normal.dot(hit_n) <= -0.1 {
                continue;
            }

            let suv0 = [v0.uv[0] * eff_tiling, v0.uv[1] * eff_tiling];
            let suv1 = [v1.uv[0] * eff_tiling, v1.uv[1] * eff_tiling];
            let suv2 = [v2.uv[0] * eff_tiling, v2.uv[1] * eff_tiling];
            if !suv0[0].is_finite()
                || !suv0[1].is_finite()
                || !suv1[0].is_finite()
                || !suv1[1].is_finite()
                || !suv2[0].is_finite()
                || !suv2[1].is_finite()
            {
                continue;
            }

            let e_uv1_x = suv1[0] - suv0[0];
            let e_uv1_y = suv1[1] - suv0[1];
            let e_uv2_x = suv2[0] - suv0[0];
            let e_uv2_y = suv2[1] - suv0[1];
            let det = e_uv1_x * e_uv2_y - e_uv2_x * e_uv1_y;
            if det.abs() <= 1e-12 {
                continue;
            }
            let inv_det = 1.0 / det;

            let Some((min_uv, max_uv)) = clip_tri_aabb_uv_bounds(
                [
                    ClipVertex { pos: p0, suv: suv0 },
                    ClipVertex { pos: p1, suv: suv1 },
                    ClipVertex { pos: p2, suv: suv2 },
                ],
                q_min,
                q_max,
            ) else {
                continue;
            };

            let min_ix = (min_uv[0] * tw - 1.0).floor() as i32;
            let max_ix = (max_uv[0] * tw + 1.0).ceil() as i32;
            let min_iy = (min_uv[1] * th - 1.0).floor() as i32;
            let max_iy = (max_uv[1] * th + 1.0).ceil() as i32;

            for iy in min_iy..=max_iy {
                let cv = (iy as f32 + 0.5) / th;
                let dv = cv - suv0[1];
                for ix in min_ix..=max_ix {
                    let cu = (ix as f32 + 0.5) / tw;
                    let du = cu - suv0[0];

                    let b1 = (du * e_uv2_y - e_uv2_x * dv) * inv_det;
                    if b1 < -UV_BARY_EPS || b1 > 1.0 + UV_BARY_EPS {
                        continue;
                    }
                    let b2 = (e_uv1_x * dv - du * e_uv1_y) * inv_det;
                    if b2 < -UV_BARY_EPS || b1 + b2 > 1.0 + UV_BARY_EPS {
                        continue;
                    }
                    let b0 = 1.0 - b1 - b2;
                    if b0 < -UV_BARY_EPS {
                        continue;
                    }

                    let cb0 = b0.max(0.0);
                    let cb1 = b1.max(0.0);
                    let cb2 = b2.max(0.0);
                    let sum = cb0 + cb1 + cb2;
                    if sum <= 1e-8 {
                        continue;
                    }
                    let (w0, w1, w2) = (cb0 / sum, cb1 / sum, cb2 / sum);
                    let world_p = p0 * w0 + p1 * w1 + p2 * w2;
                    let dist = (world_p - hit.world_pos).length();
                    if dist <= world_radius {
                        let norm_dist = (dist / world_radius).clamp(0.0, 1.0);
                        let px = ix.rem_euclid(tw_i) as u32;
                        let py = iy.rem_euclid(th_i) as u32;
                        samples
                            .entry((px, py))
                            .and_modify(|prev| {
                                if norm_dist < *prev {
                                    *prev = norm_dist;
                                }
                            })
                            .or_insert(norm_dist);
                    }
                }
            }
        }
    }

    samples
        .into_iter()
        .map(|((px, py), norm_dist)| SeamTexelSample { px, py, norm_dist })
        .collect()
}
