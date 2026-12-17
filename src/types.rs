use std::collections::BTreeMap;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::math::{sanitize_f32, Vec3};

pub mod base64_bytes {
    use serde::{Deserialize, Deserializer, Serializer};

    const TABLE: &[u8; 64] =
        b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

    pub fn encode(data: &[u8]) -> String {
        let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
        for chunk in data.chunks(3) {
            let b0 = chunk[0] as u32;
            let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
            let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
            let triple = (b0 << 16) | (b1 << 8) | b2;

            out.push(TABLE[((triple >> 18) & 0x3F) as usize] as char);
            out.push(TABLE[((triple >> 12) & 0x3F) as usize] as char);
            out.push(if chunk.len() > 1 {
                TABLE[((triple >> 6) & 0x3F) as usize] as char
            } else {
                '='
            });
            out.push(if chunk.len() > 2 {
                TABLE[(triple & 0x3F) as usize] as char
            } else {
                '='
            });
        }
        out
    }

    #[inline]
    fn decode_val(b: u8) -> Result<u8, String> {
        match b {
            b'A'..=b'Z' => Ok(b - b'A'),
            b'a'..=b'z' => Ok(b - b'a' + 26),
            b'0'..=b'9' => Ok(b - b'0' + 52),
            b'+' => Ok(62),
            b'/' => Ok(63),
            _ => Err(format!("Invalid base64 byte: {b}")),
        }
    }

    pub fn decode(s: &str) -> Result<Vec<u8>, String> {
        let cleaned: Vec<u8> = s.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
        if cleaned.is_empty() {
            return Ok(Vec::new());
        }
        if cleaned.len() % 4 != 0 {
            return Err("Invalid base64 length".to_string());
        }
        let mut out = Vec::with_capacity((cleaned.len() / 4) * 3);
        for (i, chunk) in cleaned.chunks_exact(4).enumerate() {
            let is_last = (i + 1) * 4 == cleaned.len();
            let v0 = decode_val(chunk[0])? as u32;
            let v1 = decode_val(chunk[1])? as u32;
            let pad2 = chunk[2] == b'=';
            let pad3 = chunk[3] == b'=';
            if (pad2 || pad3) && !is_last {
                return Err("Unexpected base64 padding before end".to_string());
            }
            if pad2 && !pad3 {
                return Err("Invalid base64 padding".to_string());
            }
            let v2 = if pad2 { 0 } else { decode_val(chunk[2])? as u32 };
            let v3 = if pad3 { 0 } else { decode_val(chunk[3])? as u32 };
            let triple = (v0 << 18) | (v1 << 12) | (v2 << 6) | v3;
            out.push(((triple >> 16) & 0xFF) as u8);
            if !pad2 {
                out.push(((triple >> 8) & 0xFF) as u8);
            }
            if !pad3 {
                out.push((triple & 0xFF) as u8);
            }
        }
        Ok(out)
    }

    pub fn serialize<S>(bytes: &Vec<u8>, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(&encode(bytes))
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<Vec<u8>, D::Error>
    where
        D: Deserializer<'de>,
    {
        let s = String::deserialize(deserializer)?;
        decode(&s).map_err(serde::de::Error::custom)
    }
}

pub mod opt_base64_bytes {
    use serde::{Deserialize, Deserializer, Serializer};

    use super::base64_bytes;

    pub fn serialize<S>(opt: &Option<Vec<u8>>, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        match opt {
            Some(bytes) => serializer.serialize_some(&base64_bytes::encode(bytes)),
            None => serializer.serialize_none(),
        }
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<Option<Vec<u8>>, D::Error>
    where
        D: Deserializer<'de>,
    {
        let opt = Option::<String>::deserialize(deserializer)?;
        match opt {
            Some(s) => base64_bytes::decode(&s)
                .map(Some)
                .map_err(serde::de::Error::custom),
            None => Ok(None),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum ChannelId {
    #[default]
    Final,
    Diffuse,
    Height,
    Normal,
    Roughness,
    Metallic,
    Ao,
    Emission,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ChannelMask {
    pub diffuse: bool,
    pub height: bool,
    pub normal: bool,
    pub roughness: bool,
    pub metallic: bool,
    pub ao: bool,
    pub emission: bool,
}

impl Default for ChannelMask {
    fn default() -> Self {
        Self::all()
    }
}

impl ChannelMask {
    pub const fn all() -> Self {
        Self {
            diffuse: true,
            height: true,
            normal: true,
            roughness: true,
            metallic: true,
            ao: true,
            emission: true,
        }
    }

    pub const fn diffuse_only() -> Self {
        Self {
            diffuse: true,
            height: false,
            normal: false,
            roughness: false,
            metallic: false,
            ao: false,
            emission: false,
        }
    }

    pub fn is_enabled(&self, ch: ChannelId) -> bool {
        match ch {
            ChannelId::Final => true,
            ChannelId::Diffuse => self.diffuse,
            ChannelId::Height => self.height,
            ChannelId::Normal => self.normal,
            ChannelId::Roughness => self.roughness,
            ChannelId::Metallic => self.metallic,
            ChannelId::Ao => self.ao,
            ChannelId::Emission => self.emission,
        }
    }

    pub fn set(&mut self, ch: ChannelId, enabled: bool) {
        match ch {
            ChannelId::Final => {}
            ChannelId::Diffuse => self.diffuse = enabled,
            ChannelId::Height => self.height = enabled,
            ChannelId::Normal => self.normal = enabled,
            ChannelId::Roughness => self.roughness = enabled,
            ChannelId::Metallic => self.metallic = enabled,
            ChannelId::Ao => self.ao = enabled,
            ChannelId::Emission => self.emission = enabled,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum NormalKernel {
    Sobel,
    #[default]
    Scharr,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum ResizeFilter {
    #[default]
    Nearest,
    Bilinear,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum DitherMode {
    None,
    Bayer2x2,
    #[default]
    Bayer4x4,
    Bayer8x8,
    FloydSteinberg,
    Atkinson,
    BlueNoiseOrdered,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum PalettePreset {
    #[default]
    Hl1,
    Ps1,
    Pico8,
    GameBoy,
    Custom(Vec<[u8; 3]>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum ThemeId {
    #[default]
    VguiClassic,
    NeutralDark,
    NeutralLight,
    HalflifeAmber,
    CobaltSlate,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum ProjectionMode {
    #[default]
    Perspective,
    Orthographic,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum NavMode {
    #[default]
    Orbit,
    Fly,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum MeshPrimitive {
    #[default]
    Cube,
    Sphere,
    Plane,
    Cylinder,
    Torus,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum LightPreset {
    #[default]
    Studio,
    Hl2Warm,
    IndustrialCool,
    Unlit,
    Custom,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PbrMaps {
    pub width: u32,
    pub height: u32,
    pub diffuse: Vec<u8>,
    pub height_map: Vec<f32>,
    pub normal: Vec<[f32; 3]>,
    pub roughness: Vec<f32>,
    pub metallic: Vec<f32>,
    pub ao: Vec<f32>,
    pub emission: Vec<[f32; 3]>,
}

impl PbrMaps {
    pub fn neutral(width: u32, height: u32) -> Self {
        let count = (width as usize).saturating_mul(height as usize);
        let mut diffuse = Vec::with_capacity(count * 4);
        for _ in 0..count {
            diffuse.extend_from_slice(&[0, 0, 0, 255]);
        }
        Self {
            width,
            height,
            diffuse,
            height_map: vec![0.5; count],
            normal: vec![[0.0, 0.0, 1.0]; count],
            roughness: vec![0.5; count],
            metallic: vec![0.0; count],
            ao: vec![1.0; count],
            emission: vec![[0.0, 0.0, 0.0]; count],
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChannelParams {
    pub height_contrast: f32,
    pub height_detail: f32,
    pub height_invert: bool,
    pub normal_strength: f32,
    pub normal_kernel: NormalKernel,
    pub normal_flip_y: bool,
    pub roughness_base: f32,
    pub roughness_contrast: f32,
    pub roughness_invert: bool,
    pub metallic_threshold: f32,
    pub metallic_fuzz: f32,
    pub ao_intensity: f32,
    pub ao_bias: f32,
    pub emission_threshold: f32,
    pub emission_strength: f32,
    pub seamless: bool,
}

impl Default for ChannelParams {
    fn default() -> Self {
        Self {
            height_contrast: 1.15,
            height_detail: 0.70,
            height_invert: false,
            normal_strength: 2.20,
            normal_kernel: NormalKernel::Scharr,
            normal_flip_y: false,
            roughness_base: 0.55,
            roughness_contrast: 1.00,
            roughness_invert: true,
            metallic_threshold: 0.58,
            metallic_fuzz: 0.12,
            ao_intensity: 0.85,
            ao_bias: 0.25,
            emission_threshold: 0.82,
            emission_strength: 1.00,
            seamless: true,
        }
    }
}

impl ChannelParams {
    pub fn sanitize_finite(&mut self) {
        let d = Self::default();
        self.height_contrast = sanitize_f32(self.height_contrast, d.height_contrast, 0.0, 10.0);
        self.height_detail = sanitize_f32(self.height_detail, d.height_detail, 0.0, 4.0);
        self.normal_strength = sanitize_f32(self.normal_strength, d.normal_strength, 0.0, 20.0);
        self.roughness_base = sanitize_f32(self.roughness_base, d.roughness_base, 0.04, 1.0);
        self.roughness_contrast =
            sanitize_f32(self.roughness_contrast, d.roughness_contrast, 0.0, 10.0);
        self.metallic_threshold =
            sanitize_f32(self.metallic_threshold, d.metallic_threshold, 0.0, 1.0);
        self.metallic_fuzz = sanitize_f32(self.metallic_fuzz, d.metallic_fuzz, 0.0, 1.0);
        self.ao_intensity = sanitize_f32(self.ao_intensity, d.ao_intensity, 0.0, 5.0);
        self.ao_bias = sanitize_f32(self.ao_bias, d.ao_bias, 0.0, 2.0);
        self.emission_threshold =
            sanitize_f32(self.emission_threshold, d.emission_threshold, 0.0, 1.0);
        self.emission_strength =
            sanitize_f32(self.emission_strength, d.emission_strength, 0.0, 10.0);
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RetroFilterSettings {
    pub pixelizer_enabled: bool,
    pub pixel_size: u32,
    pub target_size: Option<(u32, u32)>,
    pub resize_filter: ResizeFilter,
    pub dither_enabled: bool,
    pub palette: PalettePreset,
    pub dither_mode: DitherMode,
    pub dither_strength: f32,
    pub seamless_wrap: bool,
    pub uv_dilation_enabled: bool,
    pub uv_dilation_px: u32,
}

impl Default for RetroFilterSettings {
    fn default() -> Self {
        Self {
            pixelizer_enabled: false,
            pixel_size: 64,
            target_size: None,
            resize_filter: ResizeFilter::Nearest,
            dither_enabled: false,
            palette: PalettePreset::Hl1,
            dither_mode: DitherMode::Bayer4x4,
            dither_strength: 0.65,
            seamless_wrap: true,
            uv_dilation_enabled: false,
            uv_dilation_px: 4,
        }
    }
}

impl RetroFilterSettings {
    pub fn sanitize_finite(&mut self) {
        let d = Self::default();
        self.pixel_size = self.pixel_size.max(1);
        if let Some((w, h)) = self.target_size {
            self.target_size = Some((w.max(1), h.max(1)));
        }
        self.dither_strength = sanitize_f32(self.dither_strength, d.dither_strength, 0.0, 2.0);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct Vertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub tangent: [f32; 4],
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct MeshData {
    pub name: String,
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ImportedTexture {
    pub name: String,
    pub width: u32,
    pub height: u32,
    #[serde(with = "base64_bytes")]
    pub rgba: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct ImportedScene {
    pub meshes: Vec<MeshData>,
    pub diffuse_texture: Option<ImportedTexture>,
    pub normal_texture: Option<ImportedTexture>,
    pub orm_texture: Option<ImportedTexture>,
    pub emission_texture: Option<ImportedTexture>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum BrushTool {
    #[default]
    PixelHard,
    Soft,
    AlphaStamp,
    Eraser,
    Mask,
    FloodFill,
    Eyedropper,
    Line,
    Rect,
    Ellipse,
    Smudge,
    Gradient,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BrushAlpha {
    pub id: String,
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub mask: Vec<f32>,
    pub attribution: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TabletSettings {
    pub pressure_to_size: bool,
    pub min_size_scale: f32,
    pub pressure_to_opacity: bool,
    pub min_opacity_scale: f32,
    pub smoothing: f32,
    pub curve_gamma: f32,
    pub manual_pressure_override: Option<f32>,
}

impl Default for TabletSettings {
    fn default() -> Self {
        Self {
            pressure_to_size: true,
            min_size_scale: 0.25,
            pressure_to_opacity: true,
            min_opacity_scale: 0.20,
            smoothing: 0.35,
            curve_gamma: 1.0,
            manual_pressure_override: None,
        }
    }
}

impl TabletSettings {
    pub fn sanitize_finite(&mut self) {
        let d = Self::default();
        self.min_size_scale = sanitize_f32(self.min_size_scale, d.min_size_scale, 0.0, 1.0);
        self.min_opacity_scale =
            sanitize_f32(self.min_opacity_scale, d.min_opacity_scale, 0.0, 1.0);
        self.smoothing = sanitize_f32(self.smoothing, d.smoothing, 0.0, 0.98);
        self.curve_gamma = sanitize_f32(self.curve_gamma, d.curve_gamma, 0.1, 4.0);
        self.manual_pressure_override = self
            .manual_pressure_override
            .map(|p| sanitize_f32(p, 1.0, 0.0, 1.0));
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum LayerKind {
    Base,
    Fill,
    #[default]
    Paint,
    Filter,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum BlendMode {
    #[default]
    Normal,
    Multiply,
    Add,
    Overlay,
    Screen,
    Darken,
    Lighten,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PaintMaterial {
    pub color: [u8; 4],
    pub height: f32,
    pub roughness: f32,
    pub metallic: f32,
    pub ao: f32,
    pub emission: [f32; 3],
}

impl Default for PaintMaterial {
    fn default() -> Self {
        Self {
            color: [196, 122, 58, 255],
            height: 0.55,
            roughness: 0.55,
            metallic: 0.0,
            ao: 1.0,
            emission: [0.0, 0.0, 0.0],
        }
    }
}

impl PaintMaterial {
    pub fn sanitize_finite(&mut self) {
        let d = Self::default();
        self.height = sanitize_f32(self.height, d.height, 0.0, 1.0);
        self.roughness = sanitize_f32(self.roughness, d.roughness, 0.04, 1.0);
        self.metallic = sanitize_f32(self.metallic, d.metallic, 0.0, 1.0);
        self.ao = sanitize_f32(self.ao, d.ao, 0.0, 1.0);
        for c in &mut self.emission {
            *c = sanitize_f32(*c, 0.0, 0.0, 10.0);
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct BaseChannelOverrides {
    #[serde(with = "opt_base64_bytes")]
    pub height: Option<Vec<u8>>,
    #[serde(with = "opt_base64_bytes")]
    pub normal: Option<Vec<u8>>,
    #[serde(with = "opt_base64_bytes")]
    pub orm: Option<Vec<u8>>,
    #[serde(with = "opt_base64_bytes")]
    pub emission: Option<Vec<u8>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Layer {
    pub id: u64,
    pub name: String,
    pub kind: LayerKind,
    pub visible: bool,
    pub opacity: f32,
    pub blend_mode: BlendMode,
    pub channels: ChannelMask,
    #[serde(with = "base64_bytes")]
    pub rgba: Vec<u8>,
    pub material: PaintMaterial,
    pub filter: Option<RetroFilterSettings>,
    #[serde(with = "opt_base64_bytes")]
    pub mask: Option<Vec<u8>>,
    pub base_overrides: Option<BaseChannelOverrides>,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct LayerStack {
    pub width: u32,
    pub height: u32,
    pub layers: Vec<Layer>,
    pub selected_index: usize,
    pub next_id: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Camera3D {
    pub nav_mode: NavMode,
    pub projection: ProjectionMode,
    pub fov_deg: f32,
    pub ortho_scale: f32,
    pub target: Vec3,
    pub orbit_yaw: f32,
    pub orbit_pitch: f32,
    pub orbit_distance: f32,
    pub fly_pos: Vec3,
    pub fly_yaw: f32,
    pub fly_pitch: f32,
    pub fly_speed: f32,
}

impl Default for Camera3D {
    fn default() -> Self {
        let orbit_yaw = 0.65f32;
        let orbit_pitch = 0.42f32;
        let orbit_distance = 3.2f32;
        let target = Vec3::ZERO;
        let cp = orbit_pitch.cos();
        let fly_pos = Vec3::new(
            target.x + orbit_distance * cp * orbit_yaw.sin(),
            target.y + orbit_distance * orbit_pitch.sin(),
            target.z + orbit_distance * cp * orbit_yaw.cos(),
        );
        Self {
            nav_mode: NavMode::Orbit,
            projection: ProjectionMode::Perspective,
            fov_deg: 45.0,
            ortho_scale: 1.6,
            target,
            orbit_yaw,
            orbit_pitch,
            orbit_distance,
            fly_pos,
            fly_yaw: orbit_yaw + std::f32::consts::PI,
            fly_pitch: -orbit_pitch,
            fly_speed: 4.5,
        }
    }
}

impl Camera3D {
    pub fn sanitize_finite(&mut self) {
        let d = Self::default();
        self.fov_deg = sanitize_f32(self.fov_deg, d.fov_deg, 20.0, 110.0);
        self.ortho_scale = sanitize_f32(self.ortho_scale, d.ortho_scale, 0.15, 20.0);
        self.target = self.target.sanitize(d.target);
        self.orbit_yaw = sanitize_f32(self.orbit_yaw, d.orbit_yaw, -1e6, 1e6);
        self.orbit_pitch = sanitize_f32(self.orbit_pitch, d.orbit_pitch, -1.55, 1.55);
        self.orbit_distance = sanitize_f32(self.orbit_distance, d.orbit_distance, 0.25, 100.0);
        self.fly_pos = self.fly_pos.sanitize(d.fly_pos);
        self.fly_yaw = sanitize_f32(self.fly_yaw, d.fly_yaw, -1e6, 1e6);
        self.fly_pitch = sanitize_f32(self.fly_pitch, d.fly_pitch, -1.55, 1.55);
        self.fly_speed = sanitize_f32(self.fly_speed, d.fly_speed, 0.5, 25.0);
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Viewport3DState {
    pub camera: Camera3D,
    pub mesh_primitive: MeshPrimitive,
    pub light_preset: LightPreset,
    pub light_azimuth: f32,
    pub light_elevation: f32,
    pub light_color: [f32; 3],
    pub light_intensity: f32,
    pub tiling: f32,
    pub nearest_filter: bool,
    pub show_wireframe: bool,
    pub auto_rotate: bool,
    pub solo: ChannelId,
}

impl Default for Viewport3DState {
    fn default() -> Self {
        Self {
            camera: Camera3D::default(),
            mesh_primitive: MeshPrimitive::Cube,
            light_preset: LightPreset::Studio,
            light_azimuth: 0.65,
            light_elevation: 0.85,
            light_color: [1.0, 1.0, 1.0],
            light_intensity: 1.0,
            tiling: 1.0,
            nearest_filter: true,
            show_wireframe: false,
            auto_rotate: false,
            solo: ChannelId::Final,
        }
    }
}

impl Viewport3DState {
    pub fn sanitize_finite(&mut self) {
        let d = Self::default();
        self.camera.sanitize_finite();
        self.light_azimuth = sanitize_f32(self.light_azimuth, d.light_azimuth, -1e6, 1e6);
        self.light_elevation = sanitize_f32(self.light_elevation, d.light_elevation, -1.55, 1.55);
        for c in &mut self.light_color {
            *c = sanitize_f32(*c, 1.0, 0.0, 10.0);
        }
        self.light_intensity = sanitize_f32(self.light_intensity, d.light_intensity, 0.0, 10.0);
        self.tiling = sanitize_f32(self.tiling, d.tiling, 0.25, 16.0);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum KeyCode {
    A,
    B,
    C,
    D,
    E,
    F,
    G,
    H,
    I,
    J,
    K,
    L,
    M,
    N,
    O,
    P,
    Q,
    R,
    S,
    T,
    U,
    V,
    W,
    X,
    Y,
    Z,
    Num0,
    Num1,
    Num2,
    Num3,
    Num4,
    Num5,
    Num6,
    Num7,
    Num8,
    Num9,
    F1,
    F2,
    F3,
    F4,
    F5,
    F6,
    F7,
    F8,
    F9,
    F10,
    F11,
    F12,
    Space,
    Tab,
    Escape,
    Up,
    Down,
    Left,
    Right,
    BracketLeft,
    BracketRight,
    Minus,
    Equal,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct KeyBinding {
    pub key: KeyCode,
    pub ctrl: bool,
    pub shift: bool,
    pub alt: bool,
}

impl KeyBinding {
    pub const fn new(key: KeyCode) -> Self {
        Self {
            key,
            ctrl: false,
            shift: false,
            alt: false,
        }
    }

    pub const fn with_mods(key: KeyCode, ctrl: bool, shift: bool, alt: bool) -> Self {
        Self {
            key,
            ctrl,
            shift,
            alt,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ControlAction {
    FlyForward,
    FlyBackward,
    FlyLeft,
    FlyRight,
    FlyUp,
    FlyDown,
    ToggleNavMode,
    ResetCamera,
    FocusViewport,
    ToggleFullscreen,
    LightAzimPlus,
    LightAzimMinus,
    LightElevPlus,
    LightElevMinus,
    ToolPixel,
    ToolSoft,
    ToolAlpha,
    ToolEraser,
    ToolMask,
    ToolFill,
    ToolPicker,
    QuickColorPick,
    ToolLine,
    ToolRect,
    ToolEllipse,
    ToolSmudge,
    ToolGradient,
    BrushSizeUp,
    BrushSizeDown,
    BrushOpacityUp,
    BrushOpacityDown,
    BrushHardnessUp,
    BrushHardnessDown,
    BrushAngleCw,
    BrushAngleCcw,
    ToggleSymmetryX,
    SwapColors,
    Undo,
    Redo,
    SoloFinal,
    SoloDiffuse,
    SoloHeight,
    SoloNormal,
    SoloRoughness,
    SoloMetallic,
    SoloAo,
    SoloEmission,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ControlBindings {
    pub bindings: BTreeMap<ControlAction, KeyBinding>,
}

impl Default for ControlBindings {
    fn default() -> Self {
        let mut bindings = BTreeMap::new();
        bindings.insert(ControlAction::FlyForward, KeyBinding::new(KeyCode::W));
        bindings.insert(ControlAction::FlyBackward, KeyBinding::new(KeyCode::S));
        bindings.insert(ControlAction::FlyLeft, KeyBinding::new(KeyCode::A));
        bindings.insert(ControlAction::FlyRight, KeyBinding::new(KeyCode::D));
        bindings.insert(ControlAction::FlyUp, KeyBinding::new(KeyCode::E));
        bindings.insert(ControlAction::FlyDown, KeyBinding::new(KeyCode::Q));
        bindings.insert(ControlAction::ToggleNavMode, KeyBinding::new(KeyCode::Tab));
        bindings.insert(ControlAction::ResetCamera, KeyBinding::new(KeyCode::R));
        bindings.insert(ControlAction::FocusViewport, KeyBinding::new(KeyCode::F));
        bindings.insert(ControlAction::ToggleFullscreen, KeyBinding::new(KeyCode::F11));
        bindings.insert(ControlAction::LightAzimPlus, KeyBinding::new(KeyCode::Right));
        bindings.insert(ControlAction::LightAzimMinus, KeyBinding::new(KeyCode::Left));
        bindings.insert(ControlAction::LightElevPlus, KeyBinding::new(KeyCode::Up));
        bindings.insert(ControlAction::LightElevMinus, KeyBinding::new(KeyCode::Down));
        bindings.insert(ControlAction::ToolPixel, KeyBinding::new(KeyCode::B));
        bindings.insert(ControlAction::ToolSoft, KeyBinding::new(KeyCode::S));
        bindings.insert(ControlAction::ToolAlpha, KeyBinding::new(KeyCode::A));
        bindings.insert(ControlAction::ToolEraser, KeyBinding::new(KeyCode::E));
        bindings.insert(ControlAction::ToolMask, KeyBinding::new(KeyCode::M));
        bindings.insert(ControlAction::ToolFill, KeyBinding::new(KeyCode::G));
        bindings.insert(ControlAction::ToolPicker, KeyBinding::new(KeyCode::I));
        bindings.insert(ControlAction::QuickColorPick, KeyBinding::new(KeyCode::P));
        bindings.insert(ControlAction::ToolLine, KeyBinding::new(KeyCode::L));
        bindings.insert(ControlAction::ToolRect, KeyBinding::new(KeyCode::U));
        bindings.insert(ControlAction::ToolEllipse, KeyBinding::new(KeyCode::O));
        bindings.insert(ControlAction::ToolSmudge, KeyBinding::new(KeyCode::J));
        bindings.insert(ControlAction::ToolGradient, KeyBinding::new(KeyCode::K));
        bindings.insert(
            ControlAction::BrushSizeUp,
            KeyBinding::new(KeyCode::BracketRight),
        );
        bindings.insert(
            ControlAction::BrushSizeDown,
            KeyBinding::new(KeyCode::BracketLeft),
        );
        bindings.insert(
            ControlAction::BrushOpacityUp,
            KeyBinding::with_mods(KeyCode::BracketRight, true, false, false),
        );
        bindings.insert(
            ControlAction::BrushOpacityDown,
            KeyBinding::with_mods(KeyCode::BracketLeft, true, false, false),
        );
        bindings.insert(
            ControlAction::BrushHardnessUp,
            KeyBinding::with_mods(KeyCode::BracketRight, false, true, false),
        );
        bindings.insert(
            ControlAction::BrushHardnessDown,
            KeyBinding::with_mods(KeyCode::BracketLeft, false, true, false),
        );
        bindings.insert(
            ControlAction::BrushAngleCw,
            KeyBinding::with_mods(KeyCode::BracketRight, false, false, true),
        );
        bindings.insert(
            ControlAction::BrushAngleCcw,
            KeyBinding::with_mods(KeyCode::BracketLeft, false, false, true),
        );
        bindings.insert(ControlAction::ToggleSymmetryX, KeyBinding::new(KeyCode::V));
        bindings.insert(ControlAction::SwapColors, KeyBinding::new(KeyCode::X));
        bindings.insert(
            ControlAction::Undo,
            KeyBinding::with_mods(KeyCode::Z, true, false, false),
        );
        bindings.insert(
            ControlAction::Redo,
            KeyBinding::with_mods(KeyCode::Y, true, false, false),
        );
        bindings.insert(ControlAction::SoloFinal, KeyBinding::new(KeyCode::Num1));
        bindings.insert(ControlAction::SoloDiffuse, KeyBinding::new(KeyCode::Num2));
        bindings.insert(ControlAction::SoloHeight, KeyBinding::new(KeyCode::Num3));
        bindings.insert(ControlAction::SoloNormal, KeyBinding::new(KeyCode::Num4));
        bindings.insert(ControlAction::SoloRoughness, KeyBinding::new(KeyCode::Num5));
        bindings.insert(ControlAction::SoloMetallic, KeyBinding::new(KeyCode::Num6));
        bindings.insert(ControlAction::SoloAo, KeyBinding::new(KeyCode::Num7));
        bindings.insert(ControlAction::SoloEmission, KeyBinding::new(KeyCode::Num8));
        Self { bindings }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum UiScaleMode {
    #[default]
    Auto,
    Manual,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum WorkspaceLayoutMode {
    #[default]
    SplitHorizontal,
    SplitVertical,
    Viewport3DOnly,
    Viewport2DOnly,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum ExportFormat {
    #[default]
    Png,
    Jpg,
    Bmp,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum NormalFilterKernel {
    Sobel,
    #[default]
    Scharr,
    Prewitt,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PbrGeneratorOptions {
    pub diffuse_deshadow: f32,
    pub diffuse_ao_bake: f32,
    pub diffuse_saturation: f32,
    pub diffuse_brightness: f32,
    pub diffuse_blur_radius: u32,
    pub diffuse_sharpen: f32,
    pub height_black_level: f32,
    pub height_white_level: f32,
    pub height_blur_radius: u32,
    pub height_sharpen: f32,
    pub height_highpass_mix: f32,
    pub normal_kernel_override: Option<NormalFilterKernel>,
    pub normal_detail_strength: f32,
    pub normal_detail_radius: u32,
    pub normal_blur_radius: u32,
    pub normal_sharpen: f32,
    pub roughness_slope_influence: f32,
    pub roughness_cavity_influence: f32,
    pub roughness_min: f32,
    pub roughness_max: f32,
    pub roughness_blur_radius: u32,
    pub roughness_sharpen: f32,
    pub metallic_invert: bool,
    pub metallic_sat_weight: f32,
    pub metallic_scale: f32,
    pub metallic_blur_radius: u32,
    pub metallic_sharpen: f32,
    pub ao_radius: u32,
    pub ao_power: f32,
    pub ao_blur_radius: u32,
    pub ao_sharpen: f32,
    pub emission_invert: bool,
    pub emission_tint: [f32; 3],
    pub emission_preserve_hue: bool,
    pub emission_blur_radius: u32,
    pub emission_sharpen: f32,
}

impl Default for PbrGeneratorOptions {
    fn default() -> Self {
        Self {
            diffuse_deshadow: 0.0,
            diffuse_ao_bake: 0.0,
            diffuse_saturation: 1.0,
            diffuse_brightness: 1.0,
            diffuse_blur_radius: 0,
            diffuse_sharpen: 0.0,
            height_black_level: 0.0,
            height_white_level: 1.0,
            height_blur_radius: 0,
            height_sharpen: 0.0,
            height_highpass_mix: 0.0,
            normal_kernel_override: None,
            normal_detail_strength: 0.0,
            normal_detail_radius: 1,
            normal_blur_radius: 0,
            normal_sharpen: 0.0,
            roughness_slope_influence: 0.0,
            roughness_cavity_influence: 0.0,
            roughness_min: 0.04,
            roughness_max: 1.0,
            roughness_blur_radius: 0,
            roughness_sharpen: 0.0,
            metallic_invert: false,
            metallic_sat_weight: 0.85,
            metallic_scale: 1.0,
            metallic_blur_radius: 0,
            metallic_sharpen: 0.0,
            ao_radius: 1,
            ao_power: 1.0,
            ao_blur_radius: 0,
            ao_sharpen: 0.0,
            emission_invert: false,
            emission_tint: [1.0, 1.0, 1.0],
            emission_preserve_hue: true,
            emission_blur_radius: 0,
            emission_sharpen: 0.0,
        }
    }
}

impl PbrGeneratorOptions {
    pub fn sanitize_finite(&mut self) {
        let d = Self::default();
        self.diffuse_deshadow = sanitize_f32(self.diffuse_deshadow, d.diffuse_deshadow, 0.0, 1.0);
        self.diffuse_ao_bake = sanitize_f32(self.diffuse_ao_bake, d.diffuse_ao_bake, 0.0, 1.0);
        self.diffuse_saturation =
            sanitize_f32(self.diffuse_saturation, d.diffuse_saturation, 0.0, 2.0);
        self.diffuse_brightness =
            sanitize_f32(self.diffuse_brightness, d.diffuse_brightness, 0.0, 2.0);
        self.diffuse_blur_radius = self.diffuse_blur_radius.min(16);
        self.diffuse_sharpen = sanitize_f32(self.diffuse_sharpen, d.diffuse_sharpen, 0.0, 3.0);
        self.height_black_level =
            sanitize_f32(self.height_black_level, d.height_black_level, 0.0, 0.95);
        self.height_white_level = sanitize_f32(
            self.height_white_level,
            d.height_white_level,
            (self.height_black_level + 0.05).min(1.0),
            1.0,
        );
        self.height_blur_radius = self.height_blur_radius.min(16);
        self.height_sharpen = sanitize_f32(self.height_sharpen, d.height_sharpen, 0.0, 3.0);
        self.height_highpass_mix =
            sanitize_f32(self.height_highpass_mix, d.height_highpass_mix, 0.0, 1.0);
        self.normal_detail_strength =
            sanitize_f32(self.normal_detail_strength, d.normal_detail_strength, 0.0, 4.0);
        self.normal_detail_radius = self.normal_detail_radius.clamp(1, 4);
        self.normal_blur_radius = self.normal_blur_radius.min(16);
        self.normal_sharpen = sanitize_f32(self.normal_sharpen, d.normal_sharpen, 0.0, 3.0);
        self.roughness_slope_influence = sanitize_f32(
            self.roughness_slope_influence,
            d.roughness_slope_influence,
            0.0,
            2.0,
        );
        self.roughness_cavity_influence = sanitize_f32(
            self.roughness_cavity_influence,
            d.roughness_cavity_influence,
            0.0,
            2.0,
        );
        self.roughness_min = sanitize_f32(self.roughness_min, d.roughness_min, 0.04, 0.95);
        self.roughness_max = sanitize_f32(
            self.roughness_max,
            d.roughness_max,
            (self.roughness_min + 0.01).min(1.0),
            1.0,
        );
        self.roughness_blur_radius = self.roughness_blur_radius.min(16);
        self.roughness_sharpen = sanitize_f32(self.roughness_sharpen, d.roughness_sharpen, 0.0, 3.0);
        self.metallic_sat_weight =
            sanitize_f32(self.metallic_sat_weight, d.metallic_sat_weight, 0.0, 1.0);
        self.metallic_scale = sanitize_f32(self.metallic_scale, d.metallic_scale, 0.0, 2.0);
        self.metallic_blur_radius = self.metallic_blur_radius.min(16);
        self.metallic_sharpen = sanitize_f32(self.metallic_sharpen, d.metallic_sharpen, 0.0, 3.0);
        self.ao_radius = self.ao_radius.clamp(1, 8);
        self.ao_power = sanitize_f32(self.ao_power, d.ao_power, 0.25, 4.0);
        self.ao_blur_radius = self.ao_blur_radius.min(16);
        self.ao_sharpen = sanitize_f32(self.ao_sharpen, d.ao_sharpen, 0.0, 3.0);
        for c in &mut self.emission_tint {
            *c = sanitize_f32(*c, 1.0, 0.0, 4.0);
        }
        self.emission_blur_radius = self.emission_blur_radius.min(16);
        self.emission_sharpen = sanitize_f32(self.emission_sharpen, d.emission_sharpen, 0.0, 3.0);
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ExtendedFilterOptions {
    pub tileable_enabled: bool,
    pub tileable_blend_width: f32,
    pub hsl_enabled: bool,
    pub hue_deg: f32,
    pub sat_mul: f32,
    pub light_offset: f32,
    pub levels_enabled: bool,
    pub in_black: f32,
    pub gamma: f32,
    pub in_white: f32,
    pub sharpen_enabled: bool,
    pub sharpen_amount: f32,
    pub blur_enabled: bool,
    pub blur_radius: u32,
    pub emboss_enabled: bool,
    pub emboss_strength: f32,
    pub emboss_angle_deg: f32,
    pub noise_enabled: bool,
    pub noise_amount: f32,
    pub noise_monochrome: bool,
    pub noise_seed: u32,
    pub use_active_palette_for_dither: bool,
    pub dither_palette_id: Option<String>,
}

impl Default for ExtendedFilterOptions {
    fn default() -> Self {
        Self {
            tileable_enabled: false,
            tileable_blend_width: 0.20,
            hsl_enabled: false,
            hue_deg: 0.0,
            sat_mul: 1.0,
            light_offset: 0.0,
            levels_enabled: false,
            in_black: 0.0,
            gamma: 1.0,
            in_white: 1.0,
            sharpen_enabled: false,
            sharpen_amount: 0.0,
            blur_enabled: false,
            blur_radius: 0,
            emboss_enabled: false,
            emboss_strength: 0.0,
            emboss_angle_deg: 45.0,
            noise_enabled: false,
            noise_amount: 0.0,
            noise_monochrome: true,
            noise_seed: 1,
            use_active_palette_for_dither: false,
            dither_palette_id: None,
        }
    }
}

impl ExtendedFilterOptions {
    pub fn sanitize_finite(&mut self) {
        let d = Self::default();
        self.tileable_blend_width =
            sanitize_f32(self.tileable_blend_width, d.tileable_blend_width, 0.02, 0.5);
        self.hue_deg = sanitize_f32(self.hue_deg, d.hue_deg, -180.0, 180.0);
        self.sat_mul = sanitize_f32(self.sat_mul, d.sat_mul, 0.0, 2.0);
        self.light_offset = sanitize_f32(self.light_offset, d.light_offset, -1.0, 1.0);
        self.in_black = sanitize_f32(self.in_black, d.in_black, 0.0, 0.95);
        self.gamma = sanitize_f32(self.gamma, d.gamma, 0.1, 4.0);
        self.in_white = sanitize_f32(
            self.in_white,
            d.in_white,
            (self.in_black + 0.02).min(1.0),
            1.0,
        );
        self.sharpen_amount = sanitize_f32(self.sharpen_amount, d.sharpen_amount, 0.0, 3.0);
        self.blur_radius = self.blur_radius.min(16);
        self.emboss_strength = sanitize_f32(self.emboss_strength, d.emboss_strength, 0.0, 4.0);
        self.emboss_angle_deg = sanitize_f32(self.emboss_angle_deg, d.emboss_angle_deg, -360.0, 360.0);
        self.noise_amount = sanitize_f32(self.noise_amount, d.noise_amount, 0.0, 1.0);
        if let Some(ref id) = self.dither_palette_id {
            let trimmed = id.trim();
            if trimmed.is_empty() {
                self.dither_palette_id = None;
            } else if trimmed.len() != id.len() {
                self.dither_palette_id = Some(trimmed.to_string());
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct BrushOptions {
    pub spacing: f32,
    pub hardness: f32,
    pub jitter_pos: f32,
    pub jitter_size: f32,
    pub alpha_rotation_deg: f32,
    pub follow_stroke: bool,
    pub symmetry_x: bool,
    pub symmetry_y: bool,
    pub symmetry_radial: u32,
    pub shape_filled: bool,
}

impl Default for BrushOptions {
    fn default() -> Self {
        Self {
            spacing: 0.25,
            hardness: 1.0,
            jitter_pos: 0.0,
            jitter_size: 0.0,
            alpha_rotation_deg: 0.0,
            follow_stroke: false,
            symmetry_x: false,
            symmetry_y: false,
            symmetry_radial: 1,
            shape_filled: true,
        }
    }
}

impl BrushOptions {
    pub fn sanitize_finite(&mut self) {
        let d = Self::default();
        self.spacing = sanitize_f32(self.spacing, d.spacing, 0.1, 2.0);
        self.hardness = sanitize_f32(self.hardness, d.hardness, 0.05, 1.0);
        self.jitter_pos = sanitize_f32(self.jitter_pos, d.jitter_pos, 0.0, 2.0);
        self.jitter_size = sanitize_f32(self.jitter_size, d.jitter_size, 0.0, 1.0);
        self.alpha_rotation_deg =
            sanitize_f32(self.alpha_rotation_deg, d.alpha_rotation_deg, -360.0, 360.0);
        self.symmetry_radial = self.symmetry_radial.clamp(1, 16);
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ViewportOptions {
    pub exposure: f32,
    pub ambient_strength: f32,
    pub env_rotation: f32,
    pub auto_rotate_speed: f32,
    pub uv_checker_overlay: bool,
    pub tiling_preview_2d: u32,
    pub compare_channel: Option<ChannelId>,
    pub compare_split: f32,
}

impl Default for ViewportOptions {
    fn default() -> Self {
        Self {
            exposure: 1.0,
            ambient_strength: 0.24,
            env_rotation: 0.0,
            auto_rotate_speed: 0.65,
            uv_checker_overlay: false,
            tiling_preview_2d: 1,
            compare_channel: None,
            compare_split: 0.5,
        }
    }
}

impl ViewportOptions {
    pub fn sanitize_finite(&mut self) {
        let d = Self::default();
        self.exposure = sanitize_f32(self.exposure, d.exposure, 0.1, 4.0);
        self.ambient_strength =
            sanitize_f32(self.ambient_strength, d.ambient_strength, 0.0, 1.5);
        self.env_rotation = sanitize_f32(self.env_rotation, d.env_rotation, -1e6, 1e6);
        self.auto_rotate_speed =
            sanitize_f32(self.auto_rotate_speed, d.auto_rotate_speed, -5.0, 5.0);
        self.tiling_preview_2d = self.tiling_preview_2d.clamp(1, 3);
        self.compare_split = sanitize_f32(self.compare_split, d.compare_split, 0.0, 1.0);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum ExportPresetKind {
    #[default]
    Custom,
    UnrealEngine,
    Godot4,
    UnityUrp,
    Blender4,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ExportTargetKind {
    TextureSet,
    GodotTres,
    BlenderPy,
    Glb,
    AllPack,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ExportChannelSuffixes {
    pub diffuse: String,
    pub orm: String,
    pub normal: String,
    pub height: String,
    pub roughness: String,
    pub metallic: String,
    pub ao: String,
    pub emission: String,
}

impl Default for ExportChannelSuffixes {
    fn default() -> Self {
        Self {
            diffuse: "_diffuse".to_string(),
            orm: "_orm".to_string(),
            normal: "_normal".to_string(),
            height: "_height".to_string(),
            roughness: "_roughness".to_string(),
            metallic: "_metallic".to_string(),
            ao: "_ao".to_string(),
            emission: "_emission".to_string(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum GodotCullMode {
    #[default]
    Back,
    Front,
    Disabled,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum GodotShadingMode {
    #[default]
    PerPixel,
    PerVertex,
    Unshaded,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum GodotTransparency {
    #[default]
    Disabled,
    Alpha,
    AlphaScissor,
    AlphaHash,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum GodotDiffuseMode {
    #[default]
    Burley,
    Lambert,
    LambertWrap,
    Toon,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum GodotSpecularMode {
    #[default]
    SchlickGgx,
    Toon,
    Disabled,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GodotTextureFilter {
    Nearest,
    Linear,
    NearestMipmap,
    LinearMipmap,
    NearestMipmapAniso,
    LinearMipmapAniso,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GodotMaterialSettings {
    pub use_packed_orm: bool,
    pub auto_detect_paths: bool,
    pub cull_mode: GodotCullMode,
    pub shading_mode: GodotShadingMode,
    pub transparency: GodotTransparency,
    pub alpha_scissor_threshold: f32,
    pub diffuse_mode: GodotDiffuseMode,
    pub specular_mode: GodotSpecularMode,
    pub texture_filter_override: Option<GodotTextureFilter>,
    pub texture_repeat: bool,
    pub uv1_scale: [f32; 2],
    pub uv1_triplanar: bool,
    pub uv1_world_triplanar: bool,
    pub heightmap_enabled: bool,
    pub heightmap_scale: f32,
    pub heightmap_deep_parallax: bool,
    pub ao_light_affect: f32,
    pub metallic_specular: f32,
    pub vertex_color_use_as_albedo: bool,
    pub disable_fog: bool,
    pub disable_ambient_light: bool,
}

impl Default for GodotMaterialSettings {
    fn default() -> Self {
        Self {
            use_packed_orm: true,
            auto_detect_paths: true,
            cull_mode: GodotCullMode::Back,
            shading_mode: GodotShadingMode::PerPixel,
            transparency: GodotTransparency::Disabled,
            alpha_scissor_threshold: 0.5,
            diffuse_mode: GodotDiffuseMode::Burley,
            specular_mode: GodotSpecularMode::SchlickGgx,
            texture_filter_override: None,
            texture_repeat: true,
            uv1_scale: [1.0, 1.0],
            uv1_triplanar: false,
            uv1_world_triplanar: false,
            heightmap_enabled: false,
            heightmap_scale: 5.0,
            heightmap_deep_parallax: true,
            ao_light_affect: 0.0,
            metallic_specular: 0.5,
            vertex_color_use_as_albedo: false,
            disable_fog: false,
            disable_ambient_light: false,
        }
    }
}

impl GodotMaterialSettings {
    pub fn sanitize_finite(&mut self) {
        let d = Self::default();
        self.alpha_scissor_threshold =
            sanitize_f32(self.alpha_scissor_threshold, d.alpha_scissor_threshold, 0.0, 1.0);
        self.uv1_scale[0] = sanitize_f32(self.uv1_scale[0], d.uv1_scale[0], 0.05, 64.0);
        self.uv1_scale[1] = sanitize_f32(self.uv1_scale[1], d.uv1_scale[1], 0.05, 64.0);
        self.heightmap_scale = sanitize_f32(self.heightmap_scale, d.heightmap_scale, 0.0, 20.0);
        self.ao_light_affect = sanitize_f32(self.ao_light_affect, d.ao_light_affect, 0.0, 1.0);
        self.metallic_specular =
            sanitize_f32(self.metallic_specular, d.metallic_specular, 0.0, 1.0);
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ExportOptions {
    pub preset: ExportPresetKind,
    pub resolution: Option<(u32, u32)>,
    pub resize_filter: ResizeFilter,
    pub flip_normal_y_dx: bool,
    pub suffixes: ExportChannelSuffixes,
    pub godot: GodotMaterialSettings,
}

impl Default for ExportOptions {
    fn default() -> Self {
        Self {
            preset: ExportPresetKind::Custom,
            resolution: None,
            resize_filter: ResizeFilter::Nearest,
            flip_normal_y_dx: false,
            suffixes: ExportChannelSuffixes::default(),
            godot: GodotMaterialSettings::default(),
        }
    }
}

impl ExportOptions {
    pub fn sanitize_finite(&mut self) {
        if let Some((w, h)) = self.resolution {
            self.resolution = Some((w.clamp(1, 4096), h.clamp(1, 4096)));
        }
        self.godot.sanitize_finite();
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DialogPurpose {
    ExportFolder(ExportTargetKind),
    ExportGlbSaveAs,
    OpenProject,
    SaveProjectAs,
    ImportBaseTexture { add_layer: bool },
    ImportModel,
    ImportAlphaPng,
    ImportPalette,
    ExportPalette(String),
}

#[derive(Debug, Clone)]
pub struct DialogRequest {
    pub purpose: DialogPurpose,
    pub title: String,
    pub default_dir: Option<PathBuf>,
    pub default_name: Option<String>,
    pub filters: Vec<(String, Vec<String>)>,
    pub pick_folder: bool,
    pub save_dialog: bool,
}

#[derive(Debug, Clone)]
pub struct DialogResult {
    pub purpose: DialogPurpose,
    pub outcome: Result<Option<PathBuf>, String>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ViewportMetrics {
    pub logical_width: f32,
    pub logical_height: f32,
    pub pixels_per_point: f32,
    pub render_scale: f32,
    pub physical_width: u32,
    pub physical_height: u32,
    pub aspect_ratio: f32,
}

pub fn compute_viewport_metrics(
    logical_w: f32,
    logical_h: f32,
    pixels_per_point: f32,
    render_scale: f32,
) -> ViewportMetrics {
    let lw = if logical_w.is_finite() {
        logical_w.max(1.0)
    } else {
        1.0
    };
    let lh = if logical_h.is_finite() {
        logical_h.max(1.0)
    } else {
        1.0
    };
    let ppp = if pixels_per_point.is_finite() {
        pixels_per_point.clamp(0.25, 8.0)
    } else {
        1.0
    };
    let rs = if render_scale.is_finite() {
        render_scale.clamp(0.25, 4.0)
    } else {
        1.0
    };
    let physical_width = (lw * ppp * rs).round().max(1.0) as u32;
    let physical_height = (lh * ppp * rs).round().max(1.0) as u32;
    let aspect_ratio = physical_width as f32 / physical_height as f32;
    ViewportMetrics {
        logical_width: lw,
        logical_height: lh,
        pixels_per_point: ppp,
        render_scale: rs,
        physical_width,
        physical_height,
        aspect_ratio,
    }
}
