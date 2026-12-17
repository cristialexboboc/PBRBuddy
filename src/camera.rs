use crate::math::{deg_to_rad, sanitize_f32, Mat4, Vec3};
use crate::types::{Camera3D, LightPreset, NavMode, ProjectionMode, Viewport3DState};

pub type OrbitCamera = Camera3D;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CameraPreset {
    Front,
    Back,
    Left,
    Right,
    Top,
    Isometric,
}

impl CameraPreset {
    pub const ALL: [CameraPreset; 6] = [
        CameraPreset::Front,
        CameraPreset::Back,
        CameraPreset::Left,
        CameraPreset::Right,
        CameraPreset::Top,
        CameraPreset::Isometric,
    ];

    pub fn label(self) -> &'static str {
        match self {
            CameraPreset::Front => "Front",
            CameraPreset::Back => "Back",
            CameraPreset::Left => "Left",
            CameraPreset::Right => "Right",
            CameraPreset::Top => "Top",
            CameraPreset::Isometric => "Iso",
        }
    }
}

impl Camera3D {
    /// Applies a standard camera orientation preset around `target` and enters Orbit mode.
    pub fn apply_preset(&mut self, preset: CameraPreset) {
        self.nav_mode = NavMode::Orbit;
        self.target = self.target.sanitize(Vec3::ZERO);
        self.orbit_distance = sanitize_f32(self.orbit_distance, 3.2, 0.25, 100.0);

        let (yaw, pitch) = match preset {
            CameraPreset::Front => (0.0, 0.0),
            CameraPreset::Back => (std::f32::consts::PI, 0.0),
            CameraPreset::Left => (-std::f32::consts::FRAC_PI_2, 0.0),
            CameraPreset::Right => (std::f32::consts::FRAC_PI_2, 0.0),
            CameraPreset::Top => (0.0, 1.52),
            CameraPreset::Isometric => (std::f32::consts::FRAC_PI_4, 0.6154797),
        };
        self.orbit_yaw = yaw;
        self.orbit_pitch = pitch;

        let eye = self.eye_position();
        let dir = (self.target - eye).normalize_or(Vec3::new(0.0, 0.0, -1.0));
        self.fly_pos = eye;
        self.fly_yaw = dir.x.atan2(dir.z);
        self.fly_pitch = sanitize_f32(
            sanitize_f32(dir.y, 0.0, -1.0, 1.0).asin(),
            -0.42,
            -1.52,
            1.52,
        );
    }

    /// Advances turntable auto-rotation around `target` by `dt_secs * speed` radians.
    pub fn step_turntable(&mut self, dt_secs: f32, speed: f32) {
        if !dt_secs.is_finite() || !speed.is_finite() || dt_secs <= 0.0 || speed == 0.0 {
            return;
        }
        let delta = dt_secs * speed;
        match self.nav_mode {
            NavMode::Orbit => {
                let yaw = if self.orbit_yaw.is_finite() {
                    self.orbit_yaw
                } else {
                    0.65
                };
                let pi = std::f32::consts::PI;
                let tau = std::f32::consts::TAU;
                self.orbit_yaw = ((yaw + delta) + pi).rem_euclid(tau) - pi;
            }
            NavMode::Fly => {
                self.target = self.target.sanitize(Vec3::ZERO);
                self.fly_pos = self.fly_pos.sanitize(Vec3::new(0.0, 0.0, 3.2));
                let offset = self.fly_pos - self.target;
                let (s, c) = delta.sin_cos();
                self.fly_pos = self.target
                    + Vec3::new(
                        offset.x * c + offset.z * s,
                        offset.y,
                        -offset.x * s + offset.z * c,
                    );
                let dir = (self.target - self.fly_pos).normalize_or(self.forward_dir());
                self.fly_yaw = dir.x.atan2(dir.z);
                self.fly_pitch = sanitize_f32(
                    sanitize_f32(dir.y, 0.0, -1.0, 1.0).asin(),
                    -0.42,
                    -1.52,
                    1.52,
                );
            }
        }
    }
    /// Returns the unit forward look vector for the active navigation mode.
    pub fn forward_dir(&self) -> Vec3 {
        match self.nav_mode {
            NavMode::Orbit => (self.target - self.eye_position())
                .normalize_or(Vec3::new(0.0, 0.0, -1.0)),
            NavMode::Fly => {
                let cp = self.fly_pitch.cos();
                Vec3::new(
                    cp * self.fly_yaw.sin(),
                    self.fly_pitch.sin(),
                    cp * self.fly_yaw.cos(),
                )
                .normalize_or(Vec3::new(0.0, 0.0, -1.0))
            }
        }
    }

    /// Returns the world-space camera eye position.
    pub fn eye_position(&self) -> Vec3 {
        match self.nav_mode {
            NavMode::Orbit => {
                let cp = self.orbit_pitch.cos();
                Vec3::new(
                    self.target.x + self.orbit_distance * cp * self.orbit_yaw.sin(),
                    self.target.y + self.orbit_distance * self.orbit_pitch.sin(),
                    self.target.z + self.orbit_distance * cp * self.orbit_yaw.cos(),
                )
            }
            NavMode::Fly => self.fly_pos,
        }
    }

    /// Orbits around `target` in Orbit mode, or rotates free-look yaw/pitch in Fly mode.
    pub fn orbit_drag(&mut self, dx: f32, dy: f32) {
        if !dx.is_finite() || !dy.is_finite() {
            return;
        }
        match self.nav_mode {
            NavMode::Orbit => {
                let yaw = if self.orbit_yaw.is_finite() { self.orbit_yaw } else { 0.65 };
                let pitch = if self.orbit_pitch.is_finite() { self.orbit_pitch } else { 0.42 };
                self.orbit_yaw = yaw - dx * 0.01;
                self.orbit_pitch = sanitize_f32(pitch + dy * 0.01, 0.42, -1.52, 1.52);
            }
            NavMode::Fly => {
                let yaw = if self.fly_yaw.is_finite() { self.fly_yaw } else { 0.65 + std::f32::consts::PI };
                let pitch = if self.fly_pitch.is_finite() { self.fly_pitch } else { -0.42 };
                self.fly_yaw = yaw - dx * 0.008;
                self.fly_pitch = sanitize_f32(pitch - dy * 0.008, -0.42, -1.52, 1.52);
            }
        }
    }

    /// Pans the camera target (Orbit) or position (Fly) along view right/up axes.
    pub fn pan_drag(&mut self, dx: f32, dy: f32) {
        if !dx.is_finite() || !dy.is_finite() {
            return;
        }
        let fwd = self.forward_dir();
        let right = fwd.cross(Vec3::Y).normalize_or(Vec3::X);
        let up = right.cross(fwd).normalize_or(Vec3::Y);

        let scale = match self.projection {
            ProjectionMode::Orthographic => self.ortho_scale * 0.004,
            ProjectionMode::Perspective => match self.nav_mode {
                NavMode::Orbit => self.orbit_distance * 0.002,
                NavMode::Fly => self.fly_speed * 0.002,
            },
        };

        let offset = right * (-dx * scale) + up * (dy * scale);
        match self.nav_mode {
            NavMode::Orbit => self.target += offset,
            NavMode::Fly => self.fly_pos += offset,
        }
    }

    /// Zooms in/out (`delta > 0` zooms in): adjusts `ortho_scale` in Orthographic mode,
    /// `orbit_distance` in Orbit Perspective, or dollies `fly_pos` in Fly Perspective.
    pub fn zoom_scroll(&mut self, delta: f32) {
        if !delta.is_finite() {
            return;
        }
        let factor = sanitize_f32(1.0 - delta * 0.1, 1.0, 0.5, 2.0);
        match self.projection {
            ProjectionMode::Orthographic => {
                self.ortho_scale = sanitize_f32(self.ortho_scale * factor, 1.6, 0.15, 20.0);
            }
            ProjectionMode::Perspective => match self.nav_mode {
                NavMode::Orbit => {
                    self.orbit_distance = sanitize_f32(self.orbit_distance * factor, 3.2, 0.25, 100.0);
                }
                NavMode::Fly => {
                    let fwd = self.forward_dir();
                    let speed = sanitize_f32(self.fly_speed, 4.5, 0.5, 25.0);
                    self.fly_pos += fwd * (delta * 0.25 * speed);
                }
            },
        }
    }

    /// Adjusts Godot-like fly movement speed (clamped `0.5..=25.0` m/s).
    pub fn adjust_fly_speed(&mut self, delta: f32) {
        if !delta.is_finite() {
            return;
        }
        let base = if self.fly_speed.is_finite() { self.fly_speed } else { 4.5 };
        self.fly_speed = sanitize_f32(base + delta, 4.5, 0.5, 25.0);
    }

    /// Moves `fly_pos` along camera forward/right and world up axes by `fly_speed * dt`.
    pub fn fly_step(&mut self, forward: f32, right: f32, up: f32, dt: f32) {
        if !forward.is_finite() || !right.is_finite() || !up.is_finite() || !dt.is_finite() {
            return;
        }
        let dt = dt.max(0.0);
        let fwd = self.forward_dir();
        let right_vec = fwd.cross(Vec3::Y).normalize_or(Vec3::X);
        let move_vec = fwd * forward + right_vec * right + Vec3::Y * up;
        let len = move_vec.length();
        if len > 1e-6 {
            let dir = if len > 1.0 { move_vec / len } else { move_vec };
            self.fly_pos += dir * (self.fly_speed * dt);
        }
    }

    /// Toggles between `NavMode::Orbit` and `NavMode::Fly`, synchronizing pose cleanly
    /// so the camera eye position and look direction stay continuous.
    pub fn toggle_nav_mode(&mut self) {
        match self.nav_mode {
            NavMode::Orbit => {
                let eye = self.eye_position();
                let dir = (self.target - eye).normalize_or(Vec3::new(0.0, 0.0, -1.0));
                self.fly_pos = eye;
                self.fly_yaw = dir.x.atan2(dir.z);
                self.fly_pitch = sanitize_f32(
                    sanitize_f32(dir.y, 0.0, -1.0, 1.0).asin(),
                    -0.42,
                    -1.52,
                    1.52,
                );
                self.nav_mode = NavMode::Fly;
            }
            NavMode::Fly => {
                let fwd = self.forward_dir();
                self.orbit_distance = sanitize_f32(self.orbit_distance, 3.2, 0.25, 100.0);
                self.target = self.fly_pos + fwd * self.orbit_distance;
                let back = -fwd;
                self.orbit_yaw = back.x.atan2(back.z);
                self.orbit_pitch = sanitize_f32(
                    sanitize_f32(back.y, 0.0, -1.0, 1.0).asin(),
                    0.42,
                    -1.52,
                    1.52,
                );
                self.nav_mode = NavMode::Orbit;
            }
        }
    }

    /// Centers `target` on the bounding box `(min, max)` and adjusts `orbit_distance`
    /// and `ortho_scale` to fit the bounds cleanly. If in Fly mode, repositions
    /// `fly_pos` along the current view direction so it looks at `target` from `orbit_distance`.
    pub fn frame_bounds(&mut self, min: Vec3, max: Vec3) {
        if !min.is_finite() || !max.is_finite() {
            return;
        }
        let center = (min + max) * 0.5;
        let radius = ((max - min).length() * 0.5).max(0.25);
        let fov_deg = sanitize_f32(self.fov_deg, 45.0, 20.0, 110.0);
        let half_fov_sin = (deg_to_rad(fov_deg) * 0.5).sin().max(0.1);
        self.target = center;
        self.orbit_distance = sanitize_f32(radius / half_fov_sin * 1.15, 3.2, 0.5, 100.0);
        self.ortho_scale = sanitize_f32(radius * 1.25, 1.6, 0.15, 20.0);
        if self.nav_mode == NavMode::Fly {
            self.fly_pos = self.target - self.forward_dir() * self.orbit_distance;
        }
    }

    /// Resets the camera to its default Orbit pose while preserving projection mode.
    pub fn reset(&mut self) {
        let proj = self.projection;
        *self = Self::default();
        self.projection = proj;
    }

    /// Computes the right-handed view matrix.
    pub fn view_matrix(&self) -> Mat4 {
        let eye = self.eye_position();
        let look_target = match self.nav_mode {
            NavMode::Orbit => self.target,
            NavMode::Fly => eye + self.forward_dir(),
        };
        Mat4::look_at_rh(eye, look_target, Vec3::Y)
    }

    /// Computes the right-handed projection matrix for the given viewport aspect ratio (`w / h`).
    pub fn proj_matrix(&self, aspect: f32) -> Mat4 {
        let aspect = if aspect.is_finite() && aspect > 1e-4 {
            aspect
        } else {
            1.0
        };
        let defaults = Self::default();
        match self.projection {
            ProjectionMode::Perspective => {
                let fov_deg = sanitize_f32(self.fov_deg, defaults.fov_deg, 20.0, 110.0);
                let fov_rad = deg_to_rad(fov_deg);
                Mat4::perspective_rh(fov_rad, aspect, 0.05, 250.0)
            }
            ProjectionMode::Orthographic => {
                let half_h = sanitize_f32(self.ortho_scale, defaults.ortho_scale, 0.15, 20.0);
                let half_w = half_h * aspect;
                Mat4::orthographic_rh(-half_w, half_w, -half_h, half_h, 0.05, 250.0)
            }
        }
    }
}

impl Viewport3DState {
    /// Rotates the directional light azimuth & elevation (in radians),
    /// wrapping azimuth into `[-PI, PI]`.
    pub fn rotate_light(&mut self, d_azim: f32, d_elev: f32) {
        if d_azim.is_finite() {
            let az = if self.light_azimuth.is_finite() {
                self.light_azimuth
            } else {
                0.65
            };
            let a = az + d_azim;
            let pi = std::f32::consts::PI;
            let tau = std::f32::consts::TAU;
            self.light_azimuth = (a + pi).rem_euclid(tau) - pi;
        }
        if d_elev.is_finite() {
            let elev = if self.light_elevation.is_finite() {
                self.light_elevation
            } else {
                0.85
            };
            self.light_elevation = sanitize_f32(elev + d_elev, 0.85, -1.45, 1.45);
        }
        if self.light_preset != LightPreset::Unlit {
            self.light_preset = LightPreset::Custom;
        }
    }

    /// Returns the normalized world-space direction vector pointing toward the light.
    pub fn light_direction(&self) -> Vec3 {
        let ce = self.light_elevation.cos();
        Vec3::new(
            ce * self.light_azimuth.sin(),
            self.light_elevation.sin(),
            ce * self.light_azimuth.cos(),
        )
        .normalize_or(Vec3::new(0.46, 0.65, 0.60))
    }

    /// Applies one of the built-in lighting presets.
    pub fn apply_light_preset(&mut self, preset: LightPreset) {
        self.light_preset = preset;
        match preset {
            LightPreset::Studio => {
                self.light_azimuth = 0.65;
                self.light_elevation = 0.85;
                self.light_color = [1.0, 1.0, 1.0];
                self.light_intensity = 1.0;
            }
            LightPreset::Hl2Warm => {
                self.light_azimuth = 0.62;
                self.light_elevation = 0.80;
                self.light_color = [1.05, 0.98, 0.86];
                self.light_intensity = 1.05;
            }
            LightPreset::IndustrialCool => {
                self.light_azimuth = -0.82;
                self.light_elevation = 0.68;
                self.light_color = [0.90, 1.0, 1.08];
                self.light_intensity = 1.0;
            }
            LightPreset::Unlit => {
                self.light_color = [1.0, 1.0, 1.0];
                self.light_intensity = 1.0;
            }
            LightPreset::Custom => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn toggle_nav_mode_preserves_eye_and_direction() {
        let mut cam = Camera3D::default();
        cam.orbit_drag(25.0, -15.0);
        let eye_before = cam.eye_position();
        let dir_before = cam.forward_dir();

        cam.toggle_nav_mode();
        assert_eq!(cam.nav_mode, NavMode::Fly);
        assert!((cam.eye_position() - eye_before).length() < 1e-4);
        assert!((cam.forward_dir() - dir_before).length() < 1e-4);

        cam.toggle_nav_mode();
        assert_eq!(cam.nav_mode, NavMode::Orbit);
        assert!((cam.eye_position() - eye_before).length() < 1e-4);
        assert!((cam.forward_dir() - dir_before).length() < 1e-4);
    }

    #[test]
    fn ortho_zoom_changes_ortho_scale_and_perspective_zoom_changes_distance() {
        let mut cam = Camera3D::default();
        let d0 = cam.orbit_distance;
        cam.zoom_scroll(1.0);
        assert!(cam.orbit_distance < d0);

        cam.projection = ProjectionMode::Orthographic;
        let s0 = cam.ortho_scale;
        cam.zoom_scroll(1.0);
        assert!(cam.ortho_scale < s0);
    }

    #[test]
    fn fly_step_and_speed_adjustment_work() {
        let mut cam = Camera3D::default();
        cam.toggle_nav_mode();
        let p0 = cam.eye_position();
        cam.adjust_fly_speed(5.0);
        assert!((cam.fly_speed - 9.5).abs() < 1e-5);
        cam.fly_step(1.0, 0.0, 0.0, 1.0);
        let moved = cam.eye_position() - p0;
        assert!((moved.length() - 9.5).abs() < 1e-4);
    }

    #[test]
    fn light_rotation_updates_direction() {
        let mut vp = Viewport3DState::default();
        let d0 = vp.light_direction();
        vp.rotate_light(0.8, -0.3);
        let d1 = vp.light_direction();
        assert!((d1 - d0).length() > 0.1);
        assert!((d1.length() - 1.0).abs() < 1e-5);
    }

    #[test]
    fn rotate_light_wraps_azimuth_within_minus_pi_to_pi() {
        let mut vp = Viewport3DState::default();
        vp.light_azimuth = 3.0;
        vp.rotate_light(1.0, 0.0);
        assert!(vp.light_azimuth >= -std::f32::consts::PI && vp.light_azimuth <= std::f32::consts::PI);
        assert!((vp.light_azimuth - (4.0 - std::f32::consts::TAU)).abs() < 1e-5);

        vp.light_azimuth = -3.0;
        vp.rotate_light(-1.0, 0.0);
        assert!(vp.light_azimuth >= -std::f32::consts::PI && vp.light_azimuth <= std::f32::consts::PI);
        assert!((vp.light_azimuth - (-4.0 + std::f32::consts::TAU)).abs() < 1e-5);

        // Large multi-turn wrap
        vp.rotate_light(25.0 * std::f32::consts::PI, 0.0);
        assert!(vp.light_azimuth >= -std::f32::consts::PI && vp.light_azimuth <= std::f32::consts::PI);

        // Non-finite delta is ignored safely
        let before = vp.light_azimuth;
        vp.rotate_light(f32::NAN, f32::INFINITY);
        assert_eq!(vp.light_azimuth, before);
    }

    #[test]
    fn frame_bounds_centers_target_and_adjusts_distance_in_orbit_and_fly() {
        let mut cam = Camera3D::default();
        let min = Vec3::new(2.0, -4.0, 6.0);
        let max = Vec3::new(10.0, 4.0, 14.0);
        cam.frame_bounds(min, max);

        let expected_center = Vec3::new(6.0, 0.0, 10.0);
        assert!((cam.target - expected_center).length() < 1e-5);
        let r = (max - min).length() * 0.5;
        let expected_dist = (r / (deg_to_rad(cam.fov_deg) * 0.5).sin().max(0.1) * 1.15).clamp(0.5, 100.0);
        assert!((cam.orbit_distance - expected_dist).abs() < 1e-4);
        assert!((cam.ortho_scale - (r * 1.25).clamp(0.15, 20.0)).abs() < 1e-4);

        // Fly mode syncs fly_pos keeping fly_yaw/fly_pitch looking at target from orbit_distance
        cam.toggle_nav_mode();
        cam.fly_yaw = 1.1;
        cam.fly_pitch = -0.35;
        let fwd_before = cam.forward_dir();
        cam.frame_bounds(Vec3::new(-1.0, -1.0, -1.0), Vec3::new(3.0, 3.0, 3.0));
        assert!((cam.target - Vec3::new(1.0, 1.0, 1.0)).length() < 1e-5);
        assert!((cam.forward_dir() - fwd_before).length() < 1e-5);
        let to_target = cam.target - cam.eye_position();
        assert!((to_target.length() - cam.orbit_distance).abs() < 1e-4);
        assert!((to_target.normalized() - fwd_before).length() < 1e-4);

        // Tiny / degenerate bounds clamp safely
        cam.frame_bounds(Vec3::ZERO, Vec3::ZERO);
        assert!(cam.orbit_distance >= 0.5 && cam.ortho_scale >= 0.15);

        // Non-finite bounds are ignored
        let target_before = cam.target;
        cam.frame_bounds(Vec3::new(f32::NAN, 0.0, 0.0), Vec3::ONE);
        assert_eq!(cam.target, target_before);
    }

    #[test]
    fn proj_matrix_sanitizes_non_finite_fov_ortho_scale_and_aspect() {
        let mut cam = Camera3D::default();
        let expected_persp = cam.proj_matrix(1.5);
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            cam.fov_deg = bad;
            assert_eq!(cam.proj_matrix(1.5), expected_persp);
        }

        cam.projection = ProjectionMode::Orthographic;
        let expected_ortho = cam.proj_matrix(1.5);
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            cam.ortho_scale = bad;
            assert_eq!(cam.proj_matrix(1.5), expected_ortho);
        }

        cam = Camera3D::default();
        let expected_unit_aspect = cam.proj_matrix(1.0);
        for bad_aspect in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            assert_eq!(cam.proj_matrix(bad_aspect), expected_unit_aspect);
        }
    }

    #[test]
    fn camera_presets_orient_correctly_and_step_turntable_guards_non_finite() {
        let mut cam = Camera3D::default();
        cam.target = Vec3::new(1.0, 2.0, 3.0);
        cam.orbit_distance = 4.0;
        cam.toggle_nav_mode();
        assert_eq!(cam.nav_mode, NavMode::Fly);

        cam.apply_preset(CameraPreset::Front);
        assert_eq!(cam.nav_mode, NavMode::Orbit);
        assert!(cam.forward_dir().z < -0.99);

        cam.apply_preset(CameraPreset::Back);
        assert!(cam.forward_dir().z > 0.99);

        cam.apply_preset(CameraPreset::Left);
        assert!(cam.forward_dir().x > 0.99);

        cam.apply_preset(CameraPreset::Right);
        assert!(cam.forward_dir().x < -0.99);

        cam.apply_preset(CameraPreset::Top);
        assert!(cam.forward_dir().y < -0.99);

        cam.apply_preset(CameraPreset::Isometric);
        let fwd = cam.forward_dir();
        assert!(fwd.x < -0.3 && fwd.y < -0.3 && fwd.z < -0.3);

        // Turntable in Orbit wraps yaw in [-PI, PI] and ignores non-finite inputs
        cam.orbit_yaw = 3.0;
        cam.step_turntable(1.0, 1.0);
        assert!(cam.orbit_yaw >= -std::f32::consts::PI && cam.orbit_yaw <= std::f32::consts::PI);
        let yaw_before = cam.orbit_yaw;
        cam.step_turntable(f32::NAN, 1.0);
        cam.step_turntable(0.5, f32::INFINITY);
        cam.step_turntable(-0.5, 1.0);
        assert_eq!(cam.orbit_yaw, yaw_before);

        // Turntable in Fly orbits fly_pos around target at constant distance
        cam.toggle_nav_mode();
        let dist_before = (cam.fly_pos - cam.target).length();
        let pos_before = cam.fly_pos;
        cam.step_turntable(0.5, 1.0);
        assert!((cam.fly_pos - pos_before).length() > 0.1);
        assert!(((cam.fly_pos - cam.target).length() - dist_before).abs() < 1e-4);
    }
}
