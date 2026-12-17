use std::io::Cursor;
use std::path::Path;

use crate::math::{Mat4, Vec2, Vec3, Vec4};
use crate::types::{ImportedScene, ImportedTexture, MeshData, MeshPrimitive, Vertex};

/// Computes the axis-aligned `(min, max)` bounds across all finite vertex positions in `meshes`.
/// Returns `None` if `meshes` has no finite vertices.
pub fn compute_scene_bounds(meshes: &[MeshData]) -> Option<(Vec3, Vec3)> {
    let mut min_v = Vec3::new(f32::INFINITY, f32::INFINITY, f32::INFINITY);
    let mut max_v = Vec3::new(f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
    let mut any = false;

    for mesh in meshes {
        for v in &mesh.vertices {
            let p = Vec3::from_array(v.position);
            if p.is_finite() {
                min_v = min_v.min(p);
                max_v = max_v.max(p);
                any = true;
            }
        }
    }

    if any {
        Some((min_v, max_v))
    } else {
        None
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct UvBoundsStats {
    pub vertex_count: usize,
    pub min_u: f32,
    pub max_u: f32,
    pub min_v: f32,
    pub max_v: f32,
    pub out_of_range_count: usize,
    pub non_finite_count: usize,
}

impl UvBoundsStats {
    pub fn has_issues(&self) -> bool {
        self.out_of_range_count > 0 || self.non_finite_count > 0
    }

    pub fn all_in_unit_square(&self) -> bool {
        self.vertex_count > 0 && !self.has_issues()
    }
}

/// Computes UV min/max bounds and counts out-of-`[0, 1]` or non-finite UV coordinates for `mesh`.
pub fn uv_bounds_stats(mesh: &MeshData) -> UvBoundsStats {
    let mut min_u = f32::INFINITY;
    let mut max_u = f32::NEG_INFINITY;
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    let mut any_finite = false;
    let mut out_of_range_count = 0usize;
    let mut non_finite_count = 0usize;

    for v in &mesh.vertices {
        let [u, vv] = v.uv;
        if !u.is_finite() || !vv.is_finite() {
            non_finite_count += 1;
            continue;
        }
        any_finite = true;
        min_u = min_u.min(u);
        max_u = max_u.max(u);
        min_v = min_v.min(vv);
        max_v = max_v.max(vv);
        if u < 0.0 || u > 1.0 || vv < 0.0 || vv > 1.0 {
            out_of_range_count += 1;
        }
    }

    if !any_finite {
        min_u = 0.0;
        max_u = 0.0;
        min_v = 0.0;
        max_v = 0.0;
    }

    UvBoundsStats {
        vertex_count: mesh.vertices.len(),
        min_u,
        max_u,
        min_v,
        max_v,
        out_of_range_count,
        non_finite_count,
    }
}

/// Audits all meshes in `scene` for empty geometry, non-finite UVs, and out-of-`[0, 1]` UVs.
pub fn validate_mesh_uvs(scene: &ImportedScene) -> Vec<String> {
    let mut warnings = Vec::new();
    if scene.meshes.is_empty() {
        warnings.push("Scene contains no meshes.".to_string());
        return warnings;
    }
    for (idx, mesh) in scene.meshes.iter().enumerate() {
        let label = if mesh.name.trim().is_empty() {
            format!("Mesh #{idx}")
        } else {
            mesh.name.clone()
        };
        if mesh.vertices.is_empty() {
            warnings.push(format!("Mesh '{label}' has no vertices."));
            continue;
        }
        let stats = uv_bounds_stats(mesh);
        if stats.non_finite_count > 0 {
            warnings.push(format!(
                "Mesh '{label}' has {} vertices with non-finite UV coordinates.",
                stats.non_finite_count
            ));
        }
        if stats.out_of_range_count > 0 {
            warnings.push(format!(
                "Mesh '{label}' has {} vertices with UVs outside [0, 1] (U: [{:.3}, {:.3}], V: [{:.3}, {:.3}]).",
                stats.out_of_range_count, stats.min_u, stats.max_u, stats.min_v, stats.max_v
            ));
        }
    }
    warnings
}

/// Computes per-vertex tangent vectors (with bitangent handedness in `tangent[3]`)
/// from triangle UV gradients, with NaN-free fallbacks for missing or degenerate UVs.
pub fn compute_tangents(vertices: &mut [Vertex], indices: &[u32]) {
    if vertices.is_empty() {
        return;
    }

    let mut tan_acc = vec![Vec3::ZERO; vertices.len()];
    let mut bitan_acc = vec![Vec3::ZERO; vertices.len()];

    for tri in indices.chunks_exact(3) {
        let i0 = tri[0] as usize;
        let i1 = tri[1] as usize;
        let i2 = tri[2] as usize;
        if i0 >= vertices.len() || i1 >= vertices.len() || i2 >= vertices.len() {
            continue;
        }

        let p0 = Vec3::from_array(vertices[i0].position);
        let p1 = Vec3::from_array(vertices[i1].position);
        let p2 = Vec3::from_array(vertices[i2].position);

        let uv0 = Vec2::from_array(vertices[i0].uv);
        let uv1 = Vec2::from_array(vertices[i1].uv);
        let uv2 = Vec2::from_array(vertices[i2].uv);

        let e1 = p1 - p0;
        let e2 = p2 - p0;
        let du1 = uv1.x - uv0.x;
        let dv1 = uv1.y - uv0.y;
        let du2 = uv2.x - uv0.x;
        let dv2 = uv2.y - uv0.y;

        let det = du1 * dv2 - du2 * dv1;
        if !det.is_finite() || det.abs() <= 1e-8 {
            continue;
        }

        let inv_det = 1.0 / det;
        let t = (e1 * dv2 - e2 * dv1) * inv_det;
        let b = (e2 * du1 - e1 * du2) * inv_det;

        if t.is_finite() {
            tan_acc[i0] += t;
            tan_acc[i1] += t;
            tan_acc[i2] += t;
        }
        if b.is_finite() {
            bitan_acc[i0] += b;
            bitan_acc[i1] += b;
            bitan_acc[i2] += b;
        }
    }

    for (idx, v) in vertices.iter_mut().enumerate() {
        let mut n = Vec3::from_array(v.normal);
        if !n.is_finite() || n.length_sq() <= 1e-12 {
            n = Vec3::Y;
        } else {
            n = n.normalized();
        }
        v.normal = n.to_array();

        let t_raw = tan_acc[idx];
        let ortho = t_raw - n * n.dot(t_raw);
        if ortho.is_finite() && ortho.length() > 1e-8 {
            let t = ortho.normalized();
            let b = bitan_acc[idx];
            let handedness = if b.is_finite() && n.cross(t).dot(b) < 0.0 {
                -1.0
            } else {
                1.0
            };
            v.tangent = [t.x, t.y, t.z, handedness];
        } else {
            let fallback_axis = if n.x.abs() < 0.9 { Vec3::X } else { Vec3::Z };
            let t = (fallback_axis - n * n.dot(fallback_axis))
                .normalize_or(Vec3::X);
            v.tangent = [t.x, t.y, t.z, 1.0];
        }
    }
}

/// Computes smooth vertex normals when a model lacks normals.
fn compute_missing_normals(vertices: &mut [Vertex], indices: &[u32]) {
    let mut acc = vec![Vec3::ZERO; vertices.len()];
    for tri in indices.chunks_exact(3) {
        let i0 = tri[0] as usize;
        let i1 = tri[1] as usize;
        let i2 = tri[2] as usize;
        if i0 >= vertices.len() || i1 >= vertices.len() || i2 >= vertices.len() {
            continue;
        }
        let p0 = Vec3::from_array(vertices[i0].position);
        let p1 = Vec3::from_array(vertices[i1].position);
        let p2 = Vec3::from_array(vertices[i2].position);
        let face = (p1 - p0).cross(p2 - p0);
        if face.is_finite() {
            acc[i0] += face;
            acc[i1] += face;
            acc[i2] += face;
        }
    }
    for (i, v) in vertices.iter_mut().enumerate() {
        let n = acc[i].normalize_or(Vec3::Y);
        v.normal = n.to_array();
    }
}

/// Generates one of the 5 built-in 3D preview primitives with clean `[0, 1]` UVs,
/// outward normals, and valid orthogonal tangents.
pub fn create_primitive(kind: MeshPrimitive) -> MeshData {
    match kind {
        MeshPrimitive::Cube => build_cube(),
        MeshPrimitive::Sphere => build_sphere(32, 20),
        MeshPrimitive::Plane => build_plane(),
        MeshPrimitive::Cylinder => build_cylinder(32),
        MeshPrimitive::Torus => build_torus(36, 20, 0.68, 0.30),
    }
}

fn push_quad(
    vertices: &mut Vec<Vertex>,
    indices: &mut Vec<u32>,
    p0: [f32; 3],
    p1: [f32; 3],
    p2: [f32; 3],
    p3: [f32; 3],
    normal: [f32; 3],
) {
    let base = vertices.len() as u32;
    let uv = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    let pts = [p0, p1, p2, p3];
    for i in 0..4 {
        vertices.push(Vertex {
            position: pts[i],
            normal,
            uv: uv[i],
            tangent: [1.0, 0.0, 0.0, 1.0],
        });
    }
    // CCW winding looking against `normal`: (p0 -> p3 -> p2) and (p0 -> p2 -> p1)
    // Wait: if p0=top-left, p1=top-right, p2=bottom-right, p3=bottom-left:
    // (p3 - p0) x (p2 - p0) = (0, -2s, 0) x (2s, -2s, 0) = (0, 0, +4s^2) = +normal!
    indices.extend_from_slice(&[base, base + 3, base + 2, base, base + 2, base + 1]);
}

fn build_cube() -> MeshData {
    let s = 0.85f32;
    let mut vertices = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);

    // +Z front
    push_quad(
        &mut vertices,
        &mut indices,
        [-s, s, s],
        [s, s, s],
        [s, -s, s],
        [-s, -s, s],
        [0.0, 0.0, 1.0],
    );
    // -Z back
    push_quad(
        &mut vertices,
        &mut indices,
        [s, s, -s],
        [-s, s, -s],
        [-s, -s, -s],
        [s, -s, -s],
        [0.0, 0.0, -1.0],
    );
    // +X right
    push_quad(
        &mut vertices,
        &mut indices,
        [s, s, s],
        [s, s, -s],
        [s, -s, -s],
        [s, -s, s],
        [1.0, 0.0, 0.0],
    );
    // -X left
    push_quad(
        &mut vertices,
        &mut indices,
        [-s, s, -s],
        [-s, s, s],
        [-s, -s, s],
        [-s, -s, -s],
        [-1.0, 0.0, 0.0],
    );
    // +Y top
    push_quad(
        &mut vertices,
        &mut indices,
        [-s, s, -s],
        [s, s, -s],
        [s, s, s],
        [-s, s, s],
        [0.0, 1.0, 0.0],
    );
    // -Y bottom
    push_quad(
        &mut vertices,
        &mut indices,
        [-s, -s, s],
        [s, -s, s],
        [s, -s, -s],
        [-s, -s, -s],
        [0.0, -1.0, 0.0],
    );

    compute_tangents(&mut vertices, &indices);
    MeshData {
        name: "Cube".to_string(),
        vertices,
        indices,
    }
}

fn build_plane() -> MeshData {
    let s = 1.05f32;
    let mut vertices = Vec::with_capacity(4);
    let mut indices = Vec::with_capacity(6);
    push_quad(
        &mut vertices,
        &mut indices,
        [-s, s, 0.0],
        [s, s, 0.0],
        [s, -s, 0.0],
        [-s, -s, 0.0],
        [0.0, 0.0, 1.0],
    );
    compute_tangents(&mut vertices, &indices);
    MeshData {
        name: "Plane".to_string(),
        vertices,
        indices,
    }
}

fn build_sphere(segs: u32, rings: u32) -> MeshData {
    let radius = 0.95f32;
    let mut vertices = Vec::with_capacity(((rings + 1) * (segs + 1)) as usize);
    let mut indices = Vec::with_capacity((rings * segs * 6) as usize);

    for r in 0..=rings {
        let v = r as f32 / rings as f32;
        let phi = v * std::f32::consts::PI; // 0 (top +Y) to PI (bottom -Y)
        let sin_p = phi.sin();
        let cos_p = phi.cos();

        for s in 0..=segs {
            let u = s as f32 / segs as f32;
            let theta = u * std::f32::consts::TAU;
            let nx = sin_p * theta.sin();
            let ny = cos_p;
            let nz = sin_p * theta.cos();
            vertices.push(Vertex {
                position: [nx * radius, ny * radius, nz * radius],
                normal: [nx, ny, nz],
                uv: [u, v],
                tangent: [1.0, 0.0, 0.0, 1.0],
            });
        }
    }

    let stride = segs + 1;
    for r in 0..rings {
        for s in 0..segs {
            let i0 = r * stride + s;
            let i1 = i0 + 1;
            let i2 = i0 + stride;
            let i3 = i2 + 1;
            // Outward CCW: (i0 -> i2 -> i3) and (i0 -> i3 -> i1)
            indices.extend_from_slice(&[i0, i2, i3, i0, i3, i1]);
        }
    }

    compute_tangents(&mut vertices, &indices);
    MeshData {
        name: "Sphere".to_string(),
        vertices,
        indices,
    }
}

fn build_cylinder(segs: u32) -> MeshData {
    let radius = 0.72f32;
    let half_h = 0.92f32;
    let mut vertices = Vec::new();
    let mut indices = Vec::new();

    // Side wall
    let side_base = vertices.len() as u32;
    for row in 0..=1 {
        let y = if row == 0 { half_h } else { -half_h };
        let v = row as f32;
        for s in 0..=segs {
            let u = s as f32 / segs as f32;
            let theta = u * std::f32::consts::TAU;
            let nx = theta.sin();
            let nz = theta.cos();
            vertices.push(Vertex {
                position: [nx * radius, y, nz * radius],
                normal: [nx, 0.0, nz],
                uv: [u, v],
                tangent: [1.0, 0.0, 0.0, 1.0],
            });
        }
    }
    let stride = segs + 1;
    for s in 0..segs {
        let i0 = side_base + s;
        let i1 = i0 + 1;
        let i2 = i0 + stride;
        let i3 = i2 + 1;
        indices.extend_from_slice(&[i0, i2, i3, i0, i3, i1]);
    }

    // Top cap (+Y)
    let top_center = vertices.len() as u32;
    vertices.push(Vertex {
        position: [0.0, half_h, 0.0],
        normal: [0.0, 1.0, 0.0],
        uv: [0.5, 0.5],
        tangent: [1.0, 0.0, 0.0, 1.0],
    });
    for s in 0..=segs {
        let theta = (s as f32 / segs as f32) * std::f32::consts::TAU;
        let x = theta.sin();
        let z = theta.cos();
        vertices.push(Vertex {
            position: [x * radius, half_h, z * radius],
            normal: [0.0, 1.0, 0.0],
            uv: [0.5 + x * 0.5, 0.5 + z * 0.5],
            tangent: [1.0, 0.0, 0.0, 1.0],
        });
    }
    for s in 0..segs {
        indices.extend_from_slice(&[top_center, top_center + 1 + s, top_center + 2 + s]);
    }

    // Bottom cap (-Y)
    let bot_center = vertices.len() as u32;
    vertices.push(Vertex {
        position: [0.0, -half_h, 0.0],
        normal: [0.0, -1.0, 0.0],
        uv: [0.5, 0.5],
        tangent: [1.0, 0.0, 0.0, 1.0],
    });
    for s in 0..=segs {
        let theta = (s as f32 / segs as f32) * std::f32::consts::TAU;
        let x = theta.sin();
        let z = theta.cos();
        vertices.push(Vertex {
            position: [x * radius, -half_h, z * radius],
            normal: [0.0, -1.0, 0.0],
            uv: [0.5 + x * 0.5, 0.5 - z * 0.5],
            tangent: [1.0, 0.0, 0.0, 1.0],
        });
    }
    for s in 0..segs {
        indices.extend_from_slice(&[bot_center, bot_center + 2 + s, bot_center + 1 + s]);
    }

    compute_tangents(&mut vertices, &indices);
    MeshData {
        name: "Cylinder".to_string(),
        vertices,
        indices,
    }
}

fn build_torus(major_segs: u32, minor_segs: u32, major_r: f32, minor_r: f32) -> MeshData {
    let mut vertices = Vec::with_capacity(((major_segs + 1) * (minor_segs + 1)) as usize);
    let mut indices = Vec::with_capacity((major_segs * minor_segs * 6) as usize);

    for i in 0..=major_segs {
        let u = i as f32 / major_segs as f32;
        let theta = u * std::f32::consts::TAU;
        let cos_t = theta.cos();
        let sin_t = theta.sin();

        for j in 0..=minor_segs {
            let v = j as f32 / minor_segs as f32;
            let phi = v * std::f32::consts::TAU;
            let cos_p = phi.cos();
            let sin_p = phi.sin();

            let r = major_r + minor_r * cos_p;
            let px = r * sin_t;
            let py = minor_r * sin_p;
            let pz = r * cos_t;

            let nx = cos_p * sin_t;
            let ny = sin_p;
            let nz = cos_p * cos_t;

            vertices.push(Vertex {
                position: [px, py, pz],
                normal: [nx, ny, nz],
                uv: [u, v],
                tangent: [1.0, 0.0, 0.0, 1.0],
            });
        }
    }

    let stride = minor_segs + 1;
    for i in 0..major_segs {
        for j in 0..minor_segs {
            let i0 = i * stride + j;
            let i1 = i0 + 1;
            let i2 = i0 + stride;
            let i3 = i2 + 1;
            // Tangent along +u (theta) x +v (phi) = outward normal!
            // Let's check: d/dtheta = (r*cos_t, 0, -r*sin_t), d/dphi = (-sin_p*sin_t, cos_p, -sin_p*cos_t)*minor_r
            // Wait: d/dtheta x d/dphi:
            // x: 0 - (-r*sin_t)*cos_p = +r*cos_p*sin_t = +nx*r
            // y: -r*sin_t*(-sin_p*sin_t) - r*cos_t*(-sin_p*cos_t) = +r*sin_p = +ny*r
            // z: r*cos_t*cos_p = +nz*r
            // So (i0, i1, i3) has (i1 - i0) ~ d/dphi and (i2 - i0) ~ d/dtheta ->
            // (i2 - i0) x (i1 - i0) = +normal -> CCW is (i0, i2, i3) and (i0, i3, i1)!
            indices.extend_from_slice(&[i0, i2, i3, i0, i3, i1]);
        }
    }

    compute_tangents(&mut vertices, &indices);
    MeshData {
        name: "Torus".to_string(),
        vertices,
        indices,
    }
}

impl ImportedScene {
    /// Merges all sub-meshes into a single `MeshData` with re-based `u32` vertex indices.
    pub fn combined_mesh(&self) -> MeshData {
        let total_verts: usize = self.meshes.iter().map(|m| m.vertices.len()).sum();
        let total_inds: usize = self.meshes.iter().map(|m| m.indices.len()).sum();
        let mut vertices = Vec::with_capacity(total_verts);
        let mut indices = Vec::with_capacity(total_inds);

        for mesh in &self.meshes {
            let base = vertices.len() as u32;
            vertices.extend_from_slice(&mesh.vertices);
            let max_local = mesh.vertices.len() as u32;
            for &idx in &mesh.indices {
                if idx < max_local {
                    indices.push(base + idx);
                }
            }
        }

        MeshData {
            name: self
                .meshes
                .first()
                .map(|m| m.name.clone())
                .unwrap_or_else(|| "Combined".to_string()),
            vertices,
            indices,
        }
    }
}

fn load_image_from_path(path: &Path) -> Option<ImportedTexture> {
    let img = image::open(path).ok()?.to_rgba8();
    let (width, height) = img.dimensions();
    let name = path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "texture".to_string());
    Some(ImportedTexture {
        name,
        width,
        height,
        rgba: img.into_raw(),
    })
}

fn resolve_mtl_texture(
    tex_ref: &str,
    base_dir: Option<&Path>,
) -> Option<ImportedTexture> {
    let clean = tex_ref.trim().trim_matches('"');
    if clean.is_empty() {
        return None;
    }
    let rel = Path::new(clean);
    if rel.is_file() {
        return load_image_from_path(rel);
    }
    if let Some(dir) = base_dir {
        let joined = dir.join(rel);
        if joined.is_file() {
            return load_image_from_path(&joined);
        }
        if let Some(fname) = rel.file_name() {
            let flat = dir.join(fname);
            if flat.is_file() {
                return load_image_from_path(&flat);
            }
        }
    }
    None
}

fn parse_obj_with_tobj(
    obj_bytes: &[u8],
    mtl_bytes: Option<&[u8]>,
    base_dir: Option<&Path>,
) -> Result<ImportedScene, String> {
    let opts = tobj::LoadOptions {
        triangulate: true,
        single_index: true,
        ..Default::default()
    };

    let mut reader = Cursor::new(obj_bytes);
    let (models, materials_res) = tobj::load_obj_buf(&mut reader, &opts, |mat_path| {
        if let Some(mtl) = mtl_bytes {
            return tobj::load_mtl_buf(&mut Cursor::new(mtl));
        }
        if let Some(dir) = base_dir {
            let candidate = dir.join(mat_path);
            if candidate.is_file() {
                return tobj::load_mtl(&candidate);
            }
            if let Some(fname) = mat_path.file_name() {
                let flat = dir.join(fname);
                if flat.is_file() {
                    return tobj::load_mtl(&flat);
                }
            }
        }
        Ok((Vec::new(), Default::default()))
    })
    .map_err(|e| format!("Failed to parse OBJ: {e}"))?;

    let materials = materials_res.unwrap_or_default();

    let mut meshes = Vec::with_capacity(models.len());
    for model in models {
        let m = model.mesh;
        let vert_count = m.positions.len() / 3;
        if vert_count == 0 || m.indices.is_empty() {
            continue;
        }
        let has_normals = m.normals.len() >= vert_count * 3 && !m.normals.is_empty();
        let has_uvs = m.texcoords.len() >= vert_count * 2 && !m.texcoords.is_empty();

        let mut vertices = Vec::with_capacity(vert_count);
        for i in 0..vert_count {
            let raw_p = [
                m.positions[i * 3],
                m.positions[i * 3 + 1],
                m.positions[i * 3 + 2],
            ];
            let p = if raw_p.iter().all(|c| c.is_finite()) {
                raw_p
            } else {
                [0.0, 0.0, 0.0]
            };
            let n = if has_normals {
                let raw_n = Vec3::new(
                    m.normals[i * 3],
                    m.normals[i * 3 + 1],
                    m.normals[i * 3 + 2],
                );
                if raw_n.is_finite() && raw_n.length_sq() > 1e-12 {
                    raw_n.normalized().to_array()
                } else {
                    [0.0, 1.0, 0.0]
                }
            } else {
                [0.0, 0.0, 0.0]
            };
            let uv = if has_uvs {
                let u = m.texcoords[i * 2];
                let v = m.texcoords[i * 2 + 1];
                [
                    if u.is_finite() { u } else { 0.0 },
                    if v.is_finite() { 1.0 - v } else { 0.0 },
                ]
            } else {
                [0.0, 0.0]
            };
            vertices.push(Vertex {
                position: p,
                normal: n,
                uv,
                tangent: [1.0, 0.0, 0.0, 1.0],
            });
        }

        let indices = m.indices;

        if !has_normals {
            compute_missing_normals(&mut vertices, &indices);
        }
        compute_tangents(&mut vertices, &indices);

        meshes.push(MeshData {
            name: if model.name.is_empty() {
                "OBJ Mesh".to_string()
            } else {
                model.name
            },
            vertices,
            indices,
        });
    }

    if meshes.is_empty() {
        return Err("OBJ contained no mesh geometry".to_string());
    }

    let mut diffuse_texture = None;
    let mut normal_texture = None;
    let mut emission_texture = None;

    for mat in &materials {
        if diffuse_texture.is_none() {
            if let Some(ref tex) = mat.diffuse_texture {
                diffuse_texture = resolve_mtl_texture(tex, base_dir);
            }
        }
        if normal_texture.is_none() {
            if let Some(ref tex) = mat.normal_texture {
                normal_texture = resolve_mtl_texture(tex, base_dir);
            } else {
                for key in ["map_Bump", "map_bump", "bump", "norm"] {
                    if let Some(val) = mat.unknown_param.get(key) {
                        // Bump entries can include flags like "-bm 1.0 tex.png"; take last token.
                        let tex_name = val.split_whitespace().last().unwrap_or(val);
                        if let Some(loaded) = resolve_mtl_texture(tex_name, base_dir) {
                            normal_texture = Some(loaded);
                            break;
                        }
                    }
                }
            }
        }
        if emission_texture.is_none() {
            for key in ["map_Ke", "map_ke", "map_emissive"] {
                if let Some(val) = mat.unknown_param.get(key) {
                    let tex_name = val.split_whitespace().last().unwrap_or(val);
                    if let Some(loaded) = resolve_mtl_texture(tex_name, base_dir) {
                        emission_texture = Some(loaded);
                        break;
                    }
                }
            }
        }
    }

    Ok(ImportedScene {
        meshes,
        diffuse_texture,
        normal_texture,
        orm_texture: None,
        emission_texture,
    })
}

/// Loads a `.obj` file (and its referenced `.mtl` and textures if present on disk).
pub fn load_obj_file(path: &Path) -> Result<ImportedScene, String> {
    let bytes = std::fs::read(path)
        .map_err(|e| format!("Failed to read OBJ '{}': {e}", path.display()))?;
    parse_obj_with_tobj(&bytes, None, path.parent())
}

/// Loads a `.obj` model from in-memory bytes (with optional `.mtl` bytes and texture search dir).
pub fn load_obj_from_memory(
    obj_bytes: &[u8],
    mtl_bytes: Option<&[u8]>,
    base_dir: Option<&Path>,
) -> Result<ImportedScene, String> {
    parse_obj_with_tobj(obj_bytes, mtl_bytes, base_dir)
}

fn gltf_image_to_rgba(data: &gltf::image::Data, name: String) -> Option<ImportedTexture> {
    let pixel_count = (data.width as usize).checked_mul(data.height as usize)?;
    if pixel_count == 0 {
        return None;
    }
    let mut rgba = Vec::with_capacity(pixel_count * 4);
    use gltf::image::Format;
    match data.format {
        Format::R8 => {
            for &r in data.pixels.iter().take(pixel_count) {
                rgba.extend_from_slice(&[r, r, r, 255]);
            }
        }
        Format::R8G8 => {
            for px in data.pixels.chunks_exact(2).take(pixel_count) {
                rgba.extend_from_slice(&[px[0], px[1], 0, 255]);
            }
        }
        Format::R8G8B8 => {
            for px in data.pixels.chunks_exact(3).take(pixel_count) {
                rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
            }
        }
        Format::R8G8B8A8 => {
            rgba.extend_from_slice(&data.pixels[..pixel_count.min(data.pixels.len() / 4) * 4]);
        }
        Format::R16 => {
            for px in data.pixels.chunks_exact(2).take(pixel_count) {
                let v = px[1]; // high byte of LE u16
                rgba.extend_from_slice(&[v, v, v, 255]);
            }
        }
        Format::R16G16 => {
            for px in data.pixels.chunks_exact(4).take(pixel_count) {
                rgba.extend_from_slice(&[px[1], px[3], 0, 255]);
            }
        }
        Format::R16G16B16 => {
            for px in data.pixels.chunks_exact(6).take(pixel_count) {
                rgba.extend_from_slice(&[px[1], px[3], px[5], 255]);
            }
        }
        Format::R16G16B16A16 => {
            for px in data.pixels.chunks_exact(8).take(pixel_count) {
                rgba.extend_from_slice(&[px[1], px[3], px[5], px[7]]);
            }
        }
        Format::R32G32B32FLOAT => {
            for px in data.pixels.chunks_exact(12).take(pixel_count) {
                let r = f32::from_le_bytes([px[0], px[1], px[2], px[3]]).clamp(0.0, 1.0);
                let g = f32::from_le_bytes([px[4], px[5], px[6], px[7]]).clamp(0.0, 1.0);
                let b = f32::from_le_bytes([px[8], px[9], px[10], px[11]]).clamp(0.0, 1.0);
                rgba.extend_from_slice(&[
                    (r * 255.0).round() as u8,
                    (g * 255.0).round() as u8,
                    (b * 255.0).round() as u8,
                    255,
                ]);
            }
        }
        Format::R32G32B32A32FLOAT => {
            for px in data.pixels.chunks_exact(16).take(pixel_count) {
                let r = f32::from_le_bytes([px[0], px[1], px[2], px[3]]).clamp(0.0, 1.0);
                let g = f32::from_le_bytes([px[4], px[5], px[6], px[7]]).clamp(0.0, 1.0);
                let b = f32::from_le_bytes([px[8], px[9], px[10], px[11]]).clamp(0.0, 1.0);
                let a = f32::from_le_bytes([px[12], px[13], px[14], px[15]]).clamp(0.0, 1.0);
                rgba.extend_from_slice(&[
                    (r * 255.0).round() as u8,
                    (g * 255.0).round() as u8,
                    (b * 255.0).round() as u8,
                    (a * 255.0).round() as u8,
                ]);
            }
        }
    }

    if rgba.len() != pixel_count * 4 {
        return None;
    }

    Some(ImportedTexture {
        name,
        width: data.width,
        height: data.height,
        rgba,
    })
}

fn mat4_from_gltf(m: [[f32; 4]; 4]) -> Mat4 {
    Mat4::from_cols(m[0], m[1], m[2], m[3])
}

fn extract_gltf_scene(
    doc: &gltf::Document,
    buffers: &[gltf::buffer::Data],
    images: &[gltf::image::Data],
) -> Result<ImportedScene, String> {
    let mut meshes = Vec::new();
    let mut diffuse_texture = None;
    let mut normal_texture = None;
    let mut orm_texture = None;
    let mut emission_texture = None;

    let image_tex = |tex: gltf::Texture<'_>, fallback: &str| -> Option<ImportedTexture> {
        let img = tex.source();
        let data = images.get(img.index())?;
        let name = img
            .name()
            .or_else(|| tex.name())
            .unwrap_or(fallback)
            .to_string();
        gltf_image_to_rgba(data, name)
    };

    for mat in doc.materials() {
        let pbr = mat.pbr_metallic_roughness();
        if diffuse_texture.is_none() {
            if let Some(info) = pbr.base_color_texture() {
                diffuse_texture = image_tex(info.texture(), "diffuse");
            }
        }
        if orm_texture.is_none() {
            if let Some(info) = pbr.metallic_roughness_texture() {
                orm_texture = image_tex(info.texture(), "orm");
            } else if let Some(info) = mat.occlusion_texture() {
                orm_texture = image_tex(info.texture(), "ao");
            }
        }
        if normal_texture.is_none() {
            if let Some(info) = mat.normal_texture() {
                normal_texture = image_tex(info.texture(), "normal");
            }
        }
        if emission_texture.is_none() {
            if let Some(info) = mat.emissive_texture() {
                emission_texture = image_tex(info.texture(), "emission");
            }
        }
    }

    fn extract_gltf_mesh(
        mesh: gltf::Mesh<'_>,
        world_xform: Mat4,
        buffers: &[gltf::buffer::Data],
        meshes: &mut Vec<MeshData>,
    ) {
        let mesh_name = mesh.name().unwrap_or("glTF Mesh").to_string();
        for (prim_idx, prim) in mesh.primitives().enumerate() {
            if prim.mode() != gltf::mesh::Mode::Triangles {
                continue;
            }
            let reader = prim.reader(|buffer| buffers.get(buffer.index()).map(|b| &b.0[..]));
            let Some(positions) = reader.read_positions() else {
                continue;
            };
            let pos_vec: Vec<[f32; 3]> = positions.collect();
            if pos_vec.is_empty() {
                continue;
            }

            let normals_opt: Option<Vec<[f32; 3]>> = reader.read_normals().map(|it| it.collect());
            let uvs_opt: Option<Vec<[f32; 2]>> = reader
                .read_tex_coords(0)
                .map(|tc| tc.into_f32().collect());
            let tangents_opt: Option<Vec<[f32; 4]>> =
                reader.read_tangents().map(|it| it.collect());

            let indices: Vec<u32> = match reader.read_indices() {
                Some(idx) => idx.into_u32().collect(),
                None => (0..pos_vec.len() as u32).collect(),
            };
            if indices.is_empty() {
                continue;
            }

            let mut vertices = Vec::with_capacity(pos_vec.len());
            for (i, p) in pos_vec.iter().enumerate() {
                let clean_p = if p.iter().all(|c| c.is_finite()) {
                    *p
                } else {
                    [0.0, 0.0, 0.0]
                };
                let wp = world_xform
                    .mul_vec4(Vec4::new(clean_p[0], clean_p[1], clean_p[2], 1.0))
                    .xyz()
                    .sanitize(Vec3::ZERO);
                let n = normals_opt
                    .as_ref()
                    .and_then(|ns| ns.get(i))
                    .map(|raw_n| {
                        let v = Vec3::from_array(*raw_n);
                        if v.is_finite() && v.length_sq() > 1e-12 {
                            let wn = world_xform.transform_dir(v);
                            if wn.is_finite() && wn.length_sq() > 1e-12 {
                                wn.normalized()
                            } else {
                                Vec3::Y
                            }
                        } else {
                            Vec3::Y
                        }
                    })
                    .unwrap_or(Vec3::ZERO);
                let uv = uvs_opt
                    .as_ref()
                    .and_then(|uvs| uvs.get(i))
                    .copied()
                    .unwrap_or([0.0, 0.0]);
                let uv = [
                    if uv[0].is_finite() { uv[0] } else { 0.0 },
                    if uv[1].is_finite() { uv[1] } else { 0.0 },
                ];
                let t = tangents_opt
                    .as_ref()
                    .and_then(|ts| ts.get(i))
                    .copied()
                    .unwrap_or([0.0, 0.0, 0.0, 1.0]);
                let raw_t = Vec3::new(t[0], t[1], t[2]);
                let wt = if raw_t.is_finite() {
                    world_xform.transform_dir(raw_t).sanitize(Vec3::ZERO)
                } else {
                    Vec3::ZERO
                };
                let hand = if t[3].is_finite() && t[3] < 0.0 {
                    -1.0
                } else {
                    1.0
                };
                vertices.push(Vertex {
                    position: wp.to_array(),
                    normal: n.to_array(),
                    uv,
                    tangent: [wt.x, wt.y, wt.z, hand],
                });
            }

            if normals_opt.is_none() {
                compute_missing_normals(&mut vertices, &indices);
            }
            // Always validate/compute tangents if missing or degenerate so NaNs never appear.
            let needs_tangents = tangents_opt.is_none()
                || vertices.iter().any(|v| {
                    let t = Vec3::new(v.tangent[0], v.tangent[1], v.tangent[2]);
                    !t.is_finite() || t.length_sq() <= 1e-8 || !v.tangent[3].is_finite()
                });
            if needs_tangents {
                compute_tangents(&mut vertices, &indices);
            } else {
                for v in &mut vertices {
                    let n = Vec3::from_array(v.normal).normalize_or(Vec3::Y);
                    v.normal = n.to_array();
                    let t = Vec3::new(v.tangent[0], v.tangent[1], v.tangent[2]);
                    let ortho = (t - n * n.dot(t)).normalize_or(Vec3::X);
                    v.tangent = [ortho.x, ortho.y, ortho.z, v.tangent[3]];
                }
            }

            let name = if prim_idx == 0 {
                mesh_name.clone()
            } else {
                format!("{mesh_name}_{prim_idx}")
            };
            meshes.push(MeshData {
                name,
                vertices,
                indices,
            });
        }
    }

    fn walk_node(
        node: gltf::Node<'_>,
        parent_xf: Mat4,
        buffers: &[gltf::buffer::Data],
        meshes: &mut Vec<MeshData>,
    ) {
        let local = mat4_from_gltf(node.transform().matrix());
        let world = parent_xf.mul_mat4(&local);
        if let Some(mesh) = node.mesh() {
            extract_gltf_mesh(mesh, world, buffers, meshes);
        }
        for child in node.children() {
            walk_node(child, world, buffers, meshes);
        }
    }

    let mut walked_any = false;
    for scene in doc.scenes() {
        walked_any = true;
        for node in scene.nodes() {
            walk_node(node, Mat4::IDENTITY, buffers, &mut meshes);
        }
    }
    if !walked_any || meshes.is_empty() {
        for mesh in doc.meshes() {
            extract_gltf_mesh(mesh, Mat4::IDENTITY, buffers, &mut meshes);
        }
    }

    if meshes.is_empty() {
        return Err("glTF/GLB contained no triangle mesh geometry".to_string());
    }

    Ok(ImportedScene {
        meshes,
        diffuse_texture,
        normal_texture,
        orm_texture,
        emission_texture,
    })
}

/// Loads a `.gltf` or `.glb` file (handling embedded buffers & external URI textures).
pub fn load_gltf_file(path: &Path) -> Result<ImportedScene, String> {
    let (doc, buffers, images) =
        gltf::import(path).map_err(|e| format!("Failed to import glTF '{}': {e}", path.display()))?;
    extract_gltf_scene(&doc, &buffers, &images)
}

/// Loads a binary `.glb` from in-memory bytes.
pub fn load_glb_bytes(glb_bytes: &[u8]) -> Result<ImportedScene, String> {
    let (doc, buffers, images) =
        gltf::import_slice(glb_bytes).map_err(|e| format!("Failed to parse GLB bytes: {e}"))?;
    extract_gltf_scene(&doc, &buffers, &images)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn primitives_have_valid_geometry_and_finite_tangents() {
        for kind in [
            MeshPrimitive::Cube,
            MeshPrimitive::Sphere,
            MeshPrimitive::Plane,
            MeshPrimitive::Cylinder,
            MeshPrimitive::Torus,
        ] {
            let mesh = create_primitive(kind);
            assert!(!mesh.vertices.is_empty(), "{kind:?} has no vertices");
            assert!(!mesh.indices.is_empty(), "{kind:?} has no indices");
            assert_eq!(mesh.indices.len() % 3, 0);

            for v in &mesh.vertices {
                for f in v
                    .position
                    .iter()
                    .chain(v.normal.iter())
                    .chain(v.uv.iter())
                    .chain(v.tangent.iter())
                {
                    assert!(f.is_finite(), "{kind:?} produced non-finite float");
                }
                let n = Vec3::from_array(v.normal);
                let t = Vec3::new(v.tangent[0], v.tangent[1], v.tangent[2]);
                assert!((n.length() - 1.0).abs() < 1e-3);
                assert!((t.length() - 1.0).abs() < 1e-3);
                assert!(n.dot(t).abs() < 1e-3);
                assert!(v.uv[0] >= 0.0 && v.uv[0] <= 1.0);
                assert!(v.uv[1] >= 0.0 && v.uv[1] <= 1.0);
            }
        }
    }

    #[test]
    fn degenerate_uv_tangents_never_produce_nan() {
        let mut verts = vec![
            Vertex {
                position: [0.0, 0.0, 0.0],
                normal: [0.0, 1.0, 0.0],
                uv: [0.0, 0.0],
                tangent: [f32::NAN; 4],
            },
            Vertex {
                position: [1.0, 0.0, 0.0],
                normal: [0.0, 1.0, 0.0],
                uv: [0.0, 0.0],
                tangent: [0.0; 4],
            },
            Vertex {
                position: [0.0, 0.0, 1.0],
                normal: [0.0, 1.0, 0.0],
                uv: [0.0, 0.0],
                tangent: [0.0; 4],
            },
        ];
        compute_tangents(&mut verts, &[0, 1, 2]);
        for v in &verts {
            assert!(v.tangent.iter().all(|x| x.is_finite()));
            let t = Vec3::new(v.tangent[0], v.tangent[1], v.tangent[2]);
            let n = Vec3::from_array(v.normal);
            assert!((t.length() - 1.0).abs() < 1e-4);
            assert!(n.dot(t).abs() < 1e-4);
        }
    }

    #[test]
    fn obj_memory_without_uvs_or_normals_succeeds() {
        let obj = b"\
o Tri
v 0.0 0.0 0.0
v 1.0 0.0 0.0
v 0.0 1.0 0.0
f 1 2 3
";
        let scene = load_obj_from_memory(obj, None, None).expect("OBJ should load");
        assert_eq!(scene.meshes.len(), 1);
        assert_eq!(scene.meshes[0].vertices.len(), 3);
        assert_eq!(scene.meshes[0].indices, vec![0, 1, 2]);
        for v in &scene.meshes[0].vertices {
            assert_eq!(v.uv, [0.0, 0.0]);
            assert!(v.normal[2] > 0.9);
            assert!(v.tangent.iter().all(|x| x.is_finite()));
        }
    }

    #[test]
    fn combined_mesh_rebases_indices() {
        let a = create_primitive(MeshPrimitive::Plane);
        let b = create_primitive(MeshPrimitive::Plane);
        let scene = ImportedScene {
            meshes: vec![a.clone(), b.clone()],
            ..Default::default()
        };
        let combined = scene.combined_mesh();
        assert_eq!(combined.vertices.len(), a.vertices.len() + b.vertices.len());
        assert_eq!(combined.indices.len(), a.indices.len() + b.indices.len());
        assert_eq!(
            combined.indices[a.indices.len()],
            a.vertices.len() as u32 + b.indices[0]
        );
    }

    #[test]
    fn obj_file_loads_mtl_textures_when_present() {
        let dir = tempfile::tempdir().expect("tempdir");
        let img = image::RgbaImage::from_pixel(4, 4, image::Rgba([220, 110, 40, 255]));
        img.save(dir.path().join("diff.png")).unwrap();
        let nrm = image::RgbaImage::from_pixel(4, 4, image::Rgba([128, 128, 255, 255]));
        nrm.save(dir.path().join("nrm.png")).unwrap();
        let emi = image::RgbaImage::from_pixel(4, 4, image::Rgba([0, 255, 120, 255]));
        emi.save(dir.path().join("emi.png")).unwrap();

        std::fs::write(
            dir.path().join("crate.mtl"),
            "newmtl CrateMat\nmap_Kd diff.png\nmap_Bump nrm.png\nmap_Ke emi.png\n",
        )
        .unwrap();
        let obj_path = dir.path().join("crate.obj");
        std::fs::write(
            &obj_path,
            "mtllib crate.mtl\nusemtl CrateMat\nv -1 -1 0\nv 1 -1 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0.5 1\nf 1/1 2/2 3/3\n",
        )
        .unwrap();

        let scene = load_obj_file(&obj_path).expect("load obj file");
        assert_eq!(scene.meshes.len(), 1);
        let diff = scene.diffuse_texture.expect("diffuse texture");
        assert_eq!(diff.width, 4);
        assert_eq!(&diff.rgba[0..4], &[220, 110, 40, 255]);
        assert!(scene.normal_texture.is_some());
        assert!(scene.emission_texture.is_some());
    }

    #[test]
    fn empty_or_faceless_obj_returns_error() {
        for bytes in [
            b"".as_slice(),
            b"# comment\no Empty\n".as_slice(),
            b"v 0 0 0\nv 1 0 0\nv 0 1 0\n".as_slice(),
        ] {
            assert!(load_obj_from_memory(bytes, None, None).is_err());
        }
    }

    #[test]
    fn compute_scene_bounds_ignores_non_finite_and_handles_empty() {
        assert_eq!(compute_scene_bounds(&[]), None);
        let non_finite_mesh = MeshData {
            name: "Bad".to_string(),
            vertices: vec![Vertex {
                position: [f32::NAN, 1.0, 2.0],
                ..Default::default()
            }],
            indices: vec![0, 0, 0],
        };
        assert_eq!(compute_scene_bounds(&[non_finite_mesh]), None);

        let m1 = MeshData {
            name: "A".to_string(),
            vertices: vec![
                Vertex {
                    position: [-2.0, 0.5, 1.0],
                    ..Default::default()
                },
                Vertex {
                    position: [f32::INFINITY, 99.0, 0.0],
                    ..Default::default()
                },
            ],
            indices: vec![],
        };
        let m2 = MeshData {
            name: "B".to_string(),
            vertices: vec![Vertex {
                position: [3.0, -4.0, 5.0],
                ..Default::default()
            }],
            indices: vec![],
        };
        let (min_v, max_v) = compute_scene_bounds(&[m1, m2]).expect("finite bounds");
        assert_eq!(min_v, Vec3::new(-2.0, -4.0, 1.0));
        assert_eq!(max_v, Vec3::new(3.0, 0.5, 5.0));
    }

    #[test]
    fn obj_mtl_filename_fallback_and_nan_sanitization() {
        let dir = tempfile::tempdir().expect("tempdir");
        let img = image::RgbaImage::from_pixel(2, 2, image::Rgba([50, 180, 90, 255]));
        img.save(dir.path().join("albedo.png")).unwrap();
        std::fs::write(
            dir.path().join("crate.mtl"),
            "newmtl M\nmap_Kd nested/albedo.png\n",
        )
        .unwrap();
        let obj_path = dir.path().join("model.obj");
        std::fs::write(
            &obj_path,
            "mtllib nested/crate.mtl\nusemtl M\nv NaN 0 0\nv 1 0 0\nv 0 1 0\nvn 0 0 0\nvn 0 0 1\nvn NaN 0 0\nvt NaN 0.5\nvt 1 0\nvt 0 1\nf 1/1/1 2/2/2 3/3/3\n",
        )
        .unwrap();

        let scene = load_obj_file(&obj_path).expect("OBJ with fallback MTL and NaNs should load");
        assert!(scene.diffuse_texture.is_some());
        let m = &scene.meshes[0];
        for v in &m.vertices {
            assert!(v.position.iter().all(|c| c.is_finite()));
            assert!(v.normal.iter().all(|c| c.is_finite()));
            assert!(v.uv.iter().all(|c| c.is_finite()));
            assert!(v.tangent.iter().all(|c| c.is_finite()));
            let nlen = Vec3::from_array(v.normal).length();
            assert!((nlen - 1.0).abs() < 1e-4);
        }
        assert_eq!(m.vertices[0].position, [0.0, 0.0, 0.0]);
        assert_eq!(m.vertices[0].normal, [0.0, 1.0, 0.0]);
        assert_eq!(m.vertices[0].uv[0], 0.0);
    }

    #[test]
    fn gltf_nan_vertex_sanitization() {
        // Minimal valid GLB containing NaN vertex position, zero normal, and NaN UV
        let mut bin = Vec::new();
        let positions: [[f32; 3]; 3] = [[f32::NAN, 1.0, 2.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let normals: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [f32::INFINITY, 0.0, 0.0]];
        let uvs: [[f32; 2]; 3] = [[f32::NAN, 0.25], [1.0, 0.0], [0.0, 1.0]];
        let indices: [u32; 3] = [0, 1, 2];

        for p in &positions {
            for f in p {
                bin.extend_from_slice(&f.to_le_bytes());
            }
        }
        let nrm_off = bin.len();
        for n in &normals {
            for f in n {
                bin.extend_from_slice(&f.to_le_bytes());
            }
        }
        let uv_off = bin.len();
        for u in &uvs {
            for f in u {
                bin.extend_from_slice(&f.to_le_bytes());
            }
        }
        let idx_off = bin.len();
        for i in &indices {
            bin.extend_from_slice(&i.to_le_bytes());
        }

        let json_str = format!(
            "{{\"asset\":{{\"version\":\"2.0\"}},\"buffers\":[{{\"byteLength\":{}}}],\
            \"bufferViews\":[\
            {{\"buffer\":0,\"byteOffset\":0,\"byteLength\":36}},\
            {{\"buffer\":0,\"byteOffset\":{},\"byteLength\":36}},\
            {{\"buffer\":0,\"byteOffset\":{},\"byteLength\":24}},\
            {{\"buffer\":0,\"byteOffset\":{},\"byteLength\":12}}],\
            \"accessors\":[\
            {{\"bufferView\":0,\"componentType\":5126,\"count\":3,\"type\":\"VEC3\",\"min\":[0,0,0],\"max\":[1,1,2]}},\
            {{\"bufferView\":1,\"componentType\":5126,\"count\":3,\"type\":\"VEC3\"}},\
            {{\"bufferView\":2,\"componentType\":5126,\"count\":3,\"type\":\"VEC2\"}},\
            {{\"bufferView\":3,\"componentType\":5125,\"count\":3,\"type\":\"SCALAR\"}}],\
            \"meshes\":[{{\"primitives\":[{{\"attributes\":{{\"POSITION\":0,\"NORMAL\":1,\"TEXCOORD_0\":2}},\"indices\":3}}]}}],\
            \"nodes\":[{{\"mesh\":0}}],\"scenes\":[{{\"nodes\":[0]}}],\"scene\":0}}",
            bin.len(),
            nrm_off,
            uv_off,
            idx_off
        );
        let mut json_bytes = json_str.into_bytes();
        while json_bytes.len() % 4 != 0 {
            json_bytes.push(0x20);
        }
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        let total = 12 + 8 + json_bytes.len() + 8 + bin.len();
        let mut glb = Vec::with_capacity(total);
        glb.extend_from_slice(&0x4654_6C67u32.to_le_bytes());
        glb.extend_from_slice(&2u32.to_le_bytes());
        glb.extend_from_slice(&(total as u32).to_le_bytes());
        glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
        glb.extend_from_slice(&json_bytes);
        glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x004E_4942u32.to_le_bytes());
        glb.extend_from_slice(&bin);

        let scene = load_glb_bytes(&glb).expect("GLB with NaN vertex should sanitize and load");
        let m = &scene.meshes[0];
        for v in &m.vertices {
            assert!(v.position.iter().all(|c| c.is_finite()));
            assert!(v.normal.iter().all(|c| c.is_finite()));
            assert!(v.uv.iter().all(|c| c.is_finite()));
            assert!(v.tangent.iter().all(|c| c.is_finite()));
        }
        assert_eq!(m.vertices[0].position, [0.0, 0.0, 0.0]);
        assert_eq!(m.vertices[0].normal, [0.0, 1.0, 0.0]);
        assert_eq!(m.vertices[2].normal, [0.0, 1.0, 0.0]);
        assert_eq!(m.vertices[0].uv, [0.0, 0.25]);
    }

    #[test]
    fn uv_bounds_stats_and_validate_mesh_uvs_detect_issues_and_clean_primitives() {
        for kind in [
            MeshPrimitive::Cube,
            MeshPrimitive::Sphere,
            MeshPrimitive::Plane,
            MeshPrimitive::Cylinder,
            MeshPrimitive::Torus,
        ] {
            let mesh = create_primitive(kind);
            let stats = uv_bounds_stats(&mesh);
            assert!(stats.all_in_unit_square(), "{kind:?} UVs out of [0, 1]");
            assert!(!stats.has_issues());
            assert!(stats.min_u >= 0.0 && stats.max_u <= 1.0);
            assert!(stats.min_v >= 0.0 && stats.max_v <= 1.0);
            let scene = ImportedScene {
                meshes: vec![mesh],
                ..Default::default()
            };
            assert!(validate_mesh_uvs(&scene).is_empty());
        }

        // Empty scene & empty mesh
        assert_eq!(validate_mesh_uvs(&ImportedScene::default()).len(), 1);
        let empty_mesh = MeshData {
            name: "Empty".to_string(),
            vertices: Vec::new(),
            indices: Vec::new(),
        };
        let empty_stats = uv_bounds_stats(&empty_mesh);
        assert_eq!(empty_stats.vertex_count, 0);
        assert!(!empty_stats.all_in_unit_square());
        assert_eq!(empty_stats.min_u, 0.0);
        assert_eq!(empty_stats.max_u, 0.0);

        // Mixed finite/out-of-range/non-finite UVs
        let bad_mesh = MeshData {
            name: "BadUVs".to_string(),
            vertices: vec![
                Vertex {
                    uv: [0.25, 0.75],
                    ..Default::default()
                },
                Vertex {
                    uv: [-0.2, 1.5],
                    ..Default::default()
                },
                Vertex {
                    uv: [f32::NAN, 0.5],
                    ..Default::default()
                },
                Vertex {
                    uv: [0.5, f32::INFINITY],
                    ..Default::default()
                },
            ],
            indices: vec![],
        };
        let stats = uv_bounds_stats(&bad_mesh);
        assert_eq!(stats.vertex_count, 4);
        assert_eq!(stats.out_of_range_count, 1);
        assert_eq!(stats.non_finite_count, 2);
        assert!((stats.min_u - -0.2).abs() < 1e-6);
        assert!((stats.max_u - 0.25).abs() < 1e-6);
        assert!((stats.min_v - 0.75).abs() < 1e-6);
        assert!((stats.max_v - 1.5).abs() < 1e-6);
        assert!(stats.has_issues());

        let warnings = validate_mesh_uvs(&ImportedScene {
            meshes: vec![empty_mesh, bad_mesh],
            ..Default::default()
        });
        assert_eq!(warnings.len(), 3);
        assert!(warnings[0].contains("Empty"));
        assert!(warnings[1].contains("non-finite"));
        assert!(warnings[2].contains("outside [0, 1]"));
    }
}
