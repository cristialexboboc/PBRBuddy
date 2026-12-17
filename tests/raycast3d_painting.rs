use std::collections::HashSet;

use pbrbuddy::camera::CameraPreset;
use pbrbuddy::math::{Mat4, Vec3};
use pbrbuddy::mesh::create_primitive;
use pbrbuddy::raycast3d::{
    collect_3d_seam_texels, compute_hit_world_radius, mat4_inverse, ray_intersect_triangle_uv,
    raycast_scene, raycast_scene_ex, screen_point_to_ray, RayHit3D,
};
use pbrbuddy::types::{Camera3D, MeshData, MeshPrimitive, ProjectionMode, Vertex};

#[test]
fn mat4_inverse_roundtrips_perspective_and_ortho_and_rejects_singular() {
    let mut cam = Camera3D::default();
    let view = cam.view_matrix();
    let persp_vp = cam.proj_matrix(16.0 / 9.0).mul_mat4(&view);
    let inv_p = mat4_inverse(&persp_vp).expect("perspective VP should be invertible");
    let prod_p = persp_vp.mul_mat4(&inv_p);
    for c in 0..4 {
        for r in 0..4 {
            let expected = if c == r { 1.0 } else { 0.0 };
            assert!(
                (prod_p.cols[c][r] - expected).abs() < 1e-4,
                "persp prod[{c}][{r}] = {} vs {expected}",
                prod_p.cols[c][r]
            );
        }
    }

    cam.projection = ProjectionMode::Orthographic;
    let ortho_vp = cam.proj_matrix(1.5).mul_mat4(&view);
    let inv_o = mat4_inverse(&ortho_vp).expect("ortho VP should be invertible");
    let prod_o = ortho_vp.mul_mat4(&inv_o);
    for c in 0..4 {
        for r in 0..4 {
            let expected = if c == r { 1.0 } else { 0.0 };
            assert!(
                (prod_o.cols[c][r] - expected).abs() < 1e-4,
                "ortho prod[{c}][{r}] = {} vs {expected}",
                prod_o.cols[c][r]
            );
        }
    }

    let singular = Mat4::from_cols(
        [1.0, 0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    );
    assert!(mat4_inverse(&singular).is_none());

    let mut nan_m = Mat4::IDENTITY;
    nan_m.cols[0][0] = f32::NAN;
    assert!(mat4_inverse(&nan_m).is_none());
}

#[test]
fn screen_point_to_ray_perspective_and_ortho_hit_plane_and_cube_with_accurate_uvs() {
    let rect = [100.0, 50.0, 800.0, 600.0];
    let aspect = rect[2] / rect[3];
    let plane = create_primitive(MeshPrimitive::Plane);
    let cube = create_primitive(MeshPrimitive::Cube);

    // Out-of-rect and invalid rect return None
    assert!(screen_point_to_ray([99.0, 100.0], rect, &Camera3D::default(), aspect).is_none());
    assert!(screen_point_to_ray([901.0, 100.0], rect, &Camera3D::default(), aspect).is_none());
    assert!(screen_point_to_ray([200.0, 49.0], rect, &Camera3D::default(), aspect).is_none());
    assert!(screen_point_to_ray([200.0, 651.0], rect, &Camera3D::default(), aspect).is_none());
    assert!(
        screen_point_to_ray([100.0, 50.0], [0.0, 0.0, 0.0, 600.0], &Camera3D::default(), 1.0)
            .is_none()
    );

    // Perspective Front camera hitting Plane center
    let mut cam = Camera3D::default();
    cam.apply_preset(CameraPreset::Front);
    cam.projection = ProjectionMode::Perspective;
    let center = [rect[0] + rect[2] * 0.5, rect[1] + rect[3] * 0.5];
    let (ro, rd) = screen_point_to_ray(center, rect, &cam, aspect).expect("center ray");
    let hit = raycast_scene(ro, rd, &[plane.clone()], 1.0).expect("hit plane center");
    assert!((hit.world_pos - Vec3::ZERO).length() < 1e-4);
    assert!((hit.uv[0] - 0.5).abs() < 1e-4);
    assert!((hit.uv[1] - 0.5).abs() < 1e-4);
    assert!((hit.world_normal - Vec3::Z).length() < 1e-4);

    // Top-left quadrant of screen should map to +Y / -X in world and smaller u, smaller v on Plane
    let top_left_q = [rect[0] + rect[2] * 0.35, rect[1] + rect[3] * 0.35];
    let (ro_tl, rd_tl) = screen_point_to_ray(top_left_q, rect, &cam, aspect).expect("tl ray");
    let hit_tl = raycast_scene(ro_tl, rd_tl, &[plane.clone()], 1.0).expect("hit plane tl");
    assert!(hit_tl.world_pos.x < -0.1);
    assert!(hit_tl.world_pos.y > 0.1);
    assert!(hit_tl.uv[0] < 0.5);
    assert!(hit_tl.uv[1] < 0.5);

    // Orthographic Front camera hitting Plane and Cube
    cam.projection = ProjectionMode::Orthographic;
    cam.ortho_scale = 2.1;
    let (ro_o, rd_o) = screen_point_to_ray(center, rect, &cam, aspect).expect("ortho center ray");
    let hit_cube = raycast_scene(ro_o, rd_o, &[cube], 1.0).expect("ortho hit cube");
    assert!((hit_cube.world_pos.z - 0.85).abs() < 1e-4);
    assert!((hit_cube.uv[0] - 0.5).abs() < 1e-4);
    assert!((hit_cube.uv[1] - 0.5).abs() < 1e-4);

    // Verify exact orthographic UV offset on Plane:
    // At ortho_scale = 2.1 (half_h = 2.1), half_w = 2.1 * aspect.
    // Screen x at 0.75 of rect -> ndc_x = +0.5 -> world_x = 0.5 * half_w.
    // Screen y at 0.25 of rect (top quarter) -> ndc_y = +0.5 -> world_y = 0.5 * half_h = +1.05 = +s!
    // On Plane (s = 1.05), world_y = +s corresponds to v = 0.0!
    let top_right_q = [rect[0] + rect[2] * 0.6, rect[1] + rect[3] * 0.25];
    let (ro_oq, rd_oq) =
        screen_point_to_ray(top_right_q, rect, &cam, aspect).expect("ortho quarter ray");
    let hit_plane_oq =
        raycast_scene(ro_oq, rd_oq, &[plane], 1.0).expect("ortho hit plane top quarter");
    let expected_x = ((0.6 * 2.0) - 1.0) * (2.1 * aspect);
    let expected_u = (expected_x + 1.05) / 2.1;
    assert!((hit_plane_oq.uv[0] - expected_u).abs() < 1e-4);
    assert!(hit_plane_oq.uv[1].abs() < 1e-4);
}

#[test]
fn background_miss_returns_none_and_backface_culling_works() {
    let rect = [0.0, 0.0, 800.0, 600.0];
    let aspect = 800.0 / 600.0;
    let mut cam = Camera3D::default();
    cam.apply_preset(CameraPreset::Front);
    let cube = create_primitive(MeshPrimitive::Cube);

    // Corner of viewport misses the centered cube
    let (ro, rd) = screen_point_to_ray([10.0, 10.0], rect, &cam, aspect).expect("corner ray");
    assert!(raycast_scene(ro, rd, &[cube.clone()], 1.0).is_none());

    // Ray from behind the Plane (-Z looking toward +Z) hits backface: culled single-sided, hit double-sided
    let plane = create_primitive(MeshPrimitive::Plane);
    let back_origin = Vec3::new(0.0, 0.0, -2.0);
    let back_dir = Vec3::Z;
    assert!(raycast_scene(back_origin, back_dir, &[plane.clone()], 1.0).is_none());
    let dbl_hit = raycast_scene_ex(back_origin, back_dir, &[plane], 1.0, true)
        .expect("double-sided hit from behind");
    assert!((dbl_hit.world_normal - Vec3::new(0.0, 0.0, -1.0)).length() < 1e-4);

    // Direct triangle helper check
    let v0 = Vertex {
        position: [0.0, 0.0, 0.0],
        normal: [0.0, 0.0, 1.0],
        uv: [0.0, 0.0],
        tangent: [1.0, 0.0, 0.0, 1.0],
    };
    let v1 = Vertex {
        position: [1.0, 0.0, 0.0],
        normal: [0.0, 0.0, 1.0],
        uv: [1.0, 0.0],
        tangent: [1.0, 0.0, 0.0, 1.0],
    };
    let v2 = Vertex {
        position: [0.0, 1.0, 0.0],
        normal: [0.0, 0.0, 1.0],
        uv: [0.0, 1.0],
        tangent: [1.0, 0.0, 0.0, 1.0],
    };
    let tri_hit = ray_intersect_triangle_uv(
        Vec3::new(0.25, 0.25, 2.0),
        Vec3::new(0.0, 0.0, -1.0),
        &v0,
        &v1,
        &v2,
        false,
    )
    .expect("front tri hit");
    assert!((tri_hit.0 - 2.0).abs() < 1e-4);
    assert!((tri_hit.1[0] - 0.25).abs() < 1e-4);
    assert!((tri_hit.1[1] - 0.25).abs() < 1e-4);
}

#[test]
fn raycast_scene_tiling_two_wraps_uvs() {
    let plane = create_primitive(MeshPrimitive::Plane);
    // Plane spans [-1.05, 1.05]. At x = -1.05 * 0.25, y = +1.05 * 0.25:
    // raw uv = [0.375, 0.375]. With tiling = 2.0 -> [0.75, 0.75].
    let s = 1.05f32;
    let origin = Vec3::new(-s * 0.25, s * 0.25, 2.0);
    let hit1 = raycast_scene(origin, Vec3::new(0.0, 0.0, -1.0), &[plane.clone()], 2.0)
        .expect("hit at uv 0.375");
    assert!((hit1.uv[0] - 0.75).abs() < 1e-4);
    assert!((hit1.uv[1] - 0.75).abs() < 1e-4);

    // At x = +1.05 * 0.5, y = -1.05 * 0.5 -> raw uv = [0.75, 0.75].
    // With tiling = 2.0 -> (0.75 * 2.0) mod 1.0 = 0.5.
    let origin2 = Vec3::new(s * 0.5, -s * 0.5, 2.0);
    let hit2 = raycast_scene(origin2, Vec3::new(0.0, 0.0, -1.0), &[plane], 2.0)
        .expect("hit at uv 0.75");
    assert!((hit2.uv[0] - 0.5).abs() < 1e-4);
    assert!((hit2.uv[1] - 0.5).abs() < 1e-4);
}

#[test]
fn cube_90_degree_seam_projects_texels_onto_both_adjacent_faces() {
    let cube = create_primitive(MeshPrimitive::Cube);
    let tex_w = 64u32;
    let tex_h = 64u32;

    // Hit the +Z face near the +X seam edge (x = 0.85, z = 0.85, y = 0.0).
    let hit = raycast_scene(
        Vec3::new(0.83, 0.0, 2.5),
        Vec3::new(0.0, 0.0, -1.0),
        &[cube.clone()],
        1.0,
    )
    .expect("hit cube near +Z/+X seam");

    let world_radius = compute_hit_world_radius(&cube, hit.tri_index, 8.0, tex_w, tex_h, 1.0);
    assert!(world_radius > 0.05 && world_radius < 0.3);

    let samples = collect_3d_seam_texels(&[cube], &hit, world_radius, tex_w, tex_h, 1.0);
    assert!(!samples.is_empty());

    // Ensure deduplication and valid norm_dist bounds
    let mut seen = HashSet::new();
    for s in &samples {
        assert!(seen.insert((s.px, s.py)), "duplicate texel ({}, {})", s.px, s.py);
        assert!(s.px < tex_w && s.py < tex_h);
        assert!(s.norm_dist >= 0.0 && s.norm_dist <= 1.0);
    }

    // +Z face right edge has u near 1.0 -> px near tex_w - 1 (60..=63)
    // +X face left edge has u near 0.0 -> px near 0 (0..=3)
    let has_plus_z_edge = samples
        .iter()
        .any(|s| s.px >= tex_w - 3 && (s.py as i32 - 32).abs() <= 4);
    let has_plus_x_edge = samples
        .iter()
        .any(|s| s.px <= 2 && (s.py as i32 - 32).abs() <= 4);
    assert!(
        has_plus_z_edge && has_plus_x_edge,
        "Expected texels on BOTH +Z right edge and +X left edge, got: {:?}",
        samples
    );
}

#[test]
fn separate_uv_islands_across_shared_3d_seam_both_receive_texels_and_tiling_wraps() {
    // Two triangles sharing edge x = 0 in 3D, but mapped to disjoint UV islands:
    // Left tri UV in [0.05..0.45], Right tri UV in [0.55..0.95].
    let mesh = MeshData {
        name: "SplitSeam".to_string(),
        vertices: vec![
            // Left tri: (-1, -1, 0), (0, -1, 0), (0, 1, 0)
            Vertex {
                position: [-1.0, -1.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [0.05, 0.05],
                tangent: [1.0, 0.0, 0.0, 1.0],
            },
            Vertex {
                position: [0.0, -1.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [0.45, 0.05],
                tangent: [1.0, 0.0, 0.0, 1.0],
            },
            Vertex {
                position: [0.0, 1.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [0.45, 0.95],
                tangent: [1.0, 0.0, 0.0, 1.0],
            },
            // Right tri: (0, -1, 0), (1, -1, 0), (0, 1, 0)
            Vertex {
                position: [0.0, -1.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [0.55, 0.05],
                tangent: [1.0, 0.0, 0.0, 1.0],
            },
            Vertex {
                position: [1.0, -1.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [0.95, 0.05],
                tangent: [1.0, 0.0, 0.0, 1.0],
            },
            Vertex {
                position: [0.0, 1.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [0.55, 0.95],
                tangent: [1.0, 0.0, 0.0, 1.0],
            },
        ],
        indices: vec![0, 1, 2, 3, 4, 5],
    };

    let hit = RayHit3D {
        mesh_index: 0,
        tri_index: 0,
        t: 1.0,
        world_pos: Vec3::new(-0.02, 0.0, 0.0),
        world_normal: Vec3::Z,
        uv: [0.44, 0.5],
    };

    let samples = collect_3d_seam_texels(&[mesh], &hit, 0.15, 100, 100, 1.0);
    // Island 1 right border is u=0.45 -> px ~ 44; Island 2 left border is u=0.55 -> px ~ 55
    let has_island_1 = samples.iter().any(|s| (38..=45).contains(&s.px));
    let has_island_2 = samples.iter().any(|s| (55..=62).contains(&s.px));
    assert!(
        has_island_1 && has_island_2,
        "Expected texels on both disjoint UV islands across 3D seam"
    );

    // Tiling = 2.0 on Plane: hitting near u=0.5 (x = -0.02) crosses scaled uv = 1.0 seam
    let plane = create_primitive(MeshPrimitive::Plane);
    let hit_plane = raycast_scene(
        Vec3::new(-0.02, 0.0, 2.0),
        Vec3::new(0.0, 0.0, -1.0),
        &[plane.clone()],
        2.0,
    )
    .expect("hit plane near tiling seam");
    let r = compute_hit_world_radius(&plane, hit_plane.tri_index, 8.0, 64, 64, 2.0);
    let tiled_samples = collect_3d_seam_texels(&[plane], &hit_plane, r, 64, 64, 2.0);
    assert!(tiled_samples.iter().any(|s| s.px == 63));
    assert!(tiled_samples.iter().any(|s| s.px == 0));
}
