use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};

use image::codecs::png::PngEncoder;
use image::{ImageBuffer, ImageEncoder, ImageFormat, Luma, Rgb, Rgba};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::pbr::{height_to_r16, solo_channel_rgba};
use crate::types::{
    BaseChannelOverrides, ChannelId, ChannelMask, ChannelPackSource, ChannelParams, ExportFormat,
    ExportOptions, ExportPresetKind, GodotCullMode, GodotDiffuseMode, GodotShadingMode,
    GodotSpecularMode, GodotTextureFilter, GodotTransparency, MeshData, PbrMaps, ResizeFilter,
};

pub use crate::presets::{batch_convert_folder, BatchConvertConfig, BatchConvertReport};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ImageExportFormat {
    Png,
    Jpg,
    Bmp,
    Tga,
}

impl From<ExportFormat> for ImageExportFormat {
    fn from(fmt: ExportFormat) -> Self {
        match fmt {
            ExportFormat::Png => Self::Png,
            ExportFormat::Jpg => Self::Jpg,
            ExportFormat::Bmp => Self::Bmp,
            ExportFormat::Tga => Self::Tga,
        }
    }
}

impl From<ImageExportFormat> for ExportFormat {
    fn from(fmt: ImageExportFormat) -> Self {
        match fmt {
            ImageExportFormat::Png => Self::Png,
            ImageExportFormat::Jpg => Self::Jpg,
            ImageExportFormat::Bmp => Self::Bmp,
            ImageExportFormat::Tga => Self::Tga,
        }
    }
}

impl ImageExportFormat {
    pub fn extension(&self) -> &'static str {
        match self {
            Self::Png => "png",
            Self::Jpg => "jpg",
            Self::Bmp => "bmp",
            Self::Tga => "tga",
        }
    }

    pub fn from_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "png" => Some(Self::Png),
            "jpg" | "jpeg" => Some(Self::Jpg),
            "bmp" => Some(Self::Bmp),
            "tga" => Some(Self::Tga),
            _ => None,
        }
    }

    fn image_format(&self) -> ImageFormat {
        match self {
            Self::Png => ImageFormat::Png,
            Self::Jpg => ImageFormat::Jpeg,
            Self::Bmp => ImageFormat::Bmp,
            Self::Tga => ImageFormat::Tga,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportedPaths {
    pub diffuse: PathBuf,
    pub orm: PathBuf,
    pub normal: PathBuf,
    pub height: PathBuf,
    pub roughness: PathBuf,
    pub metallic: PathBuf,
    pub ao: PathBuf,
    pub emission: PathBuf,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ExportReport {
    pub written_files: Vec<PathBuf>,
    pub skipped_channels: Vec<ChannelId>,
    pub total_bytes: u64,
}

/// Build an RGBA8 packed ORM texture (`R=AO, G=Roughness, B=Metallic, A=255`),
/// packing neutral defaults (`ao=1.0`, `roughness=0.5`, `metallic=0.0`) for disabled sub-channels.
pub fn build_packed_orm_with_mask(maps: &PbrMaps, mask: &ChannelMask) -> Vec<u8> {
    let count = (maps.width as usize).saturating_mul(maps.height as usize);
    let mut out = vec![0u8; count * 4];
    for (i, px) in out.chunks_exact_mut(4).enumerate() {
        let ao = if mask.ao {
            maps.ao.get(i).copied().unwrap_or(1.0).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let rough = if mask.roughness {
            maps.roughness
                .get(i)
                .copied()
                .unwrap_or(0.5)
                .clamp(0.0, 1.0)
        } else {
            0.5
        };
        let metal = if mask.metallic {
            maps.metallic
                .get(i)
                .copied()
                .unwrap_or(0.0)
                .clamp(0.0, 1.0)
        } else {
            0.0
        };
        px[0] = (ao * 255.0).round() as u8;
        px[1] = (rough * 255.0).round() as u8;
        px[2] = (metal * 255.0).round() as u8;
        px[3] = 255;
    }
    out
}

/// Build an RGBA8 packed ORM texture (`R=AO, G=Roughness, B=Metallic, A=255`).
pub fn build_packed_orm(maps: &PbrMaps) -> Vec<u8> {
    build_packed_orm_with_mask(maps, &ChannelMask::all())
}

#[inline]
fn normalize_normal_vec(nx: f32, ny: f32, nz: f32) -> [f32; 3] {
    let len = (nx * nx + ny * ny + nz * nz).sqrt();
    if len > 1e-8 && len.is_finite() {
        [nx / len, ny / len, nz / len]
    } else {
        [0.0, 0.0, 1.0]
    }
}

/// Resize all 7 PBR channels in `maps` to `(target_w, target_h)` using `Nearest` or `Bilinear`,
/// re-normalizing unit normals.
pub fn resize_pbr_maps(
    maps: &PbrMaps,
    target_w: u32,
    target_h: u32,
    filter: ResizeFilter,
) -> PbrMaps {
    if target_w == 0 || target_h == 0 {
        return PbrMaps::neutral(0, 0);
    }
    if maps.width == 0 || maps.height == 0 {
        return PbrMaps::neutral(target_w, target_h);
    }

    let sw = maps.width as usize;
    let sh = maps.height as usize;
    let dw = target_w as usize;
    let dh = target_h as usize;
    let dst_count = dw.saturating_mul(dh);

    if maps.width == target_w && maps.height == target_h {
        let mut out = maps.clone();
        out.diffuse.resize(dst_count * 4, 255);
        out.height_map.resize(dst_count, 0.5);
        out.normal.resize(dst_count, [0.0, 0.0, 1.0]);
        for n in &mut out.normal {
            *n = normalize_normal_vec(n[0], n[1], n[2]);
        }
        out.roughness.resize(dst_count, 0.5);
        out.metallic.resize(dst_count, 0.0);
        out.ao.resize(dst_count, 1.0);
        out.emission.resize(dst_count, [0.0, 0.0, 0.0]);
        return out;
    }

    let sample_rgba = |x: i64, y: i64| -> [f32; 4] {
        let sx = x.clamp(0, sw as i64 - 1) as usize;
        let sy = y.clamp(0, sh as i64 - 1) as usize;
        let idx = (sy * sw + sx) * 4;
        if idx + 3 < maps.diffuse.len() {
            [
                maps.diffuse[idx] as f32,
                maps.diffuse[idx + 1] as f32,
                maps.diffuse[idx + 2] as f32,
                maps.diffuse[idx + 3] as f32,
            ]
        } else {
            [0.0, 0.0, 0.0, 255.0]
        }
    };
    let sample_f32 = |buf: &[f32], default: f32, x: i64, y: i64| -> f32 {
        let sx = x.clamp(0, sw as i64 - 1) as usize;
        let sy = y.clamp(0, sh as i64 - 1) as usize;
        buf.get(sy * sw + sx).copied().unwrap_or(default)
    };
    let sample_vec3 = |buf: &[[f32; 3]], default: [f32; 3], x: i64, y: i64| -> [f32; 3] {
        let sx = x.clamp(0, sw as i64 - 1) as usize;
        let sy = y.clamp(0, sh as i64 - 1) as usize;
        buf.get(sy * sw + sx).copied().unwrap_or(default)
    };

    let mut diffuse = vec![0u8; dst_count * 4];
    let mut height_map = vec![0.5f32; dst_count];
    let mut normal = vec![[0.0f32, 0.0, 1.0]; dst_count];
    let mut roughness = vec![0.5f32; dst_count];
    let mut metallic = vec![0.0f32; dst_count];
    let mut ao = vec![1.0f32; dst_count];
    let mut emission = vec![[0.0f32, 0.0, 0.0]; dst_count];

    match filter {
        ResizeFilter::Nearest => {
            for dy in 0..dh {
                let sy = ((dy as f32 * sh as f32) / dh as f32).floor() as i64;
                for dx in 0..dw {
                    let sx = ((dx as f32 * sw as f32) / dw as f32).floor() as i64;
                    let di = dy * dw + dx;
                    let d4 = di * 4;
                    let c = sample_rgba(sx, sy);
                    diffuse[d4] = c[0].round().clamp(0.0, 255.0) as u8;
                    diffuse[d4 + 1] = c[1].round().clamp(0.0, 255.0) as u8;
                    diffuse[d4 + 2] = c[2].round().clamp(0.0, 255.0) as u8;
                    diffuse[d4 + 3] = c[3].round().clamp(0.0, 255.0) as u8;

                    height_map[di] = sample_f32(&maps.height_map, 0.5, sx, sy).clamp(0.0, 1.0);
                    let n = sample_vec3(&maps.normal, [0.0, 0.0, 1.0], sx, sy);
                    normal[di] = normalize_normal_vec(n[0], n[1], n[2]);
                    roughness[di] = sample_f32(&maps.roughness, 0.5, sx, sy).clamp(0.0, 1.0);
                    metallic[di] = sample_f32(&maps.metallic, 0.0, sx, sy).clamp(0.0, 1.0);
                    ao[di] = sample_f32(&maps.ao, 1.0, sx, sy).clamp(0.0, 1.0);
                    let e = sample_vec3(&maps.emission, [0.0, 0.0, 0.0], sx, sy);
                    emission[di] = [e[0].max(0.0), e[1].max(0.0), e[2].max(0.0)];
                }
            }
        }
        ResizeFilter::Bilinear => {
            let scale_x = sw as f32 / dw as f32;
            let scale_y = sh as f32 / dh as f32;
            for dy in 0..dh {
                let v = (dy as f32 + 0.5) * scale_y - 0.5;
                let y0 = v.floor() as i64;
                let fy = v - y0 as f32;
                for dx in 0..dw {
                    let u = (dx as f32 + 0.5) * scale_x - 0.5;
                    let x0 = u.floor() as i64;
                    let fx = u - x0 as f32;

                    let di = dy * dw + dx;
                    let d4 = di * 4;

                    let bilerp = |c00: f32, c10: f32, c01: f32, c11: f32| -> f32 {
                        let top = c00 + (c10 - c00) * fx;
                        let bot = c01 + (c11 - c01) * fx;
                        top + (bot - top) * fy
                    };

                    let c00 = sample_rgba(x0, y0);
                    let c10 = sample_rgba(x0 + 1, y0);
                    let c01 = sample_rgba(x0, y0 + 1);
                    let c11 = sample_rgba(x0 + 1, y0 + 1);
                    for ch in 0..4 {
                        diffuse[d4 + ch] = bilerp(c00[ch], c10[ch], c01[ch], c11[ch])
                            .round()
                            .clamp(0.0, 255.0) as u8;
                    }

                    height_map[di] = bilerp(
                        sample_f32(&maps.height_map, 0.5, x0, y0),
                        sample_f32(&maps.height_map, 0.5, x0 + 1, y0),
                        sample_f32(&maps.height_map, 0.5, x0, y0 + 1),
                        sample_f32(&maps.height_map, 0.5, x0 + 1, y0 + 1),
                    )
                    .clamp(0.0, 1.0);

                    let n00 = sample_vec3(&maps.normal, [0.0, 0.0, 1.0], x0, y0);
                    let n10 = sample_vec3(&maps.normal, [0.0, 0.0, 1.0], x0 + 1, y0);
                    let n01 = sample_vec3(&maps.normal, [0.0, 0.0, 1.0], x0, y0 + 1);
                    let n11 = sample_vec3(&maps.normal, [0.0, 0.0, 1.0], x0 + 1, y0 + 1);
                    normal[di] = normalize_normal_vec(
                        bilerp(n00[0], n10[0], n01[0], n11[0]),
                        bilerp(n00[1], n10[1], n01[1], n11[1]),
                        bilerp(n00[2], n10[2], n01[2], n11[2]),
                    );

                    roughness[di] = bilerp(
                        sample_f32(&maps.roughness, 0.5, x0, y0),
                        sample_f32(&maps.roughness, 0.5, x0 + 1, y0),
                        sample_f32(&maps.roughness, 0.5, x0, y0 + 1),
                        sample_f32(&maps.roughness, 0.5, x0 + 1, y0 + 1),
                    )
                    .clamp(0.0, 1.0);

                    metallic[di] = bilerp(
                        sample_f32(&maps.metallic, 0.0, x0, y0),
                        sample_f32(&maps.metallic, 0.0, x0 + 1, y0),
                        sample_f32(&maps.metallic, 0.0, x0, y0 + 1),
                        sample_f32(&maps.metallic, 0.0, x0 + 1, y0 + 1),
                    )
                    .clamp(0.0, 1.0);

                    ao[di] = bilerp(
                        sample_f32(&maps.ao, 1.0, x0, y0),
                        sample_f32(&maps.ao, 1.0, x0 + 1, y0),
                        sample_f32(&maps.ao, 1.0, x0, y0 + 1),
                        sample_f32(&maps.ao, 1.0, x0 + 1, y0 + 1),
                    )
                    .clamp(0.0, 1.0);

                    let e00 = sample_vec3(&maps.emission, [0.0, 0.0, 0.0], x0, y0);
                    let e10 = sample_vec3(&maps.emission, [0.0, 0.0, 0.0], x0 + 1, y0);
                    let e01 = sample_vec3(&maps.emission, [0.0, 0.0, 0.0], x0, y0 + 1);
                    let e11 = sample_vec3(&maps.emission, [0.0, 0.0, 0.0], x0 + 1, y0 + 1);
                    emission[di] = [
                        bilerp(e00[0], e10[0], e01[0], e11[0]).max(0.0),
                        bilerp(e00[1], e10[1], e01[1], e11[1]).max(0.0),
                        bilerp(e00[2], e10[2], e01[2], e11[2]).max(0.0),
                    ];
                }
            }
        }
    }

    PbrMaps {
        width: target_w,
        height: target_h,
        diffuse,
        height_map,
        normal,
        roughness,
        metallic,
        ao,
        emission,
    }
}

/// Returns a cloned export buffer with optional resolution override and DX `-Y` normal flip
/// applied without mutating `maps`.
pub fn prepare_maps_for_export(maps: &PbrMaps, options: &ExportOptions) -> PbrMaps {
    let mut prepared = if let Some((w, h)) = options.resolution {
        let tw = w.clamp(1, 4096);
        let th = h.clamp(1, 4096);
        if (tw, th) != (maps.width, maps.height) {
            resize_pbr_maps(maps, tw, th, options.resize_filter)
        } else {
            maps.clone()
        }
    } else {
        maps.clone()
    };

    let flip_y = options.flip_normal_y_dx || options.preset == ExportPresetKind::UnrealEngine;
    if flip_y {
        for n in &mut prepared.normal {
            n[1] = -n[1];
        }
    }

    prepared
}

fn sanitize_suffix(raw: &str, fallback: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for c in raw.chars() {
        if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
            out.push(c);
        }
    }
    if out.is_empty() {
        fallback.to_string()
    } else {
        out
    }
}

fn any_channel_enabled(mask: &ChannelMask) -> bool {
    mask.diffuse
        || mask.height
        || mask.normal
        || mask.roughness
        || mask.metallic
        || mask.ao
        || mask.emission
}

fn skipped_channels_for_mask(mask: &ChannelMask) -> Vec<ChannelId> {
    let mut skipped = Vec::new();
    for (enabled, ch) in [
        (mask.diffuse, ChannelId::Diffuse),
        (mask.height, ChannelId::Height),
        (mask.normal, ChannelId::Normal),
        (mask.roughness, ChannelId::Roughness),
        (mask.metallic, ChannelId::Metallic),
        (mask.ao, ChannelId::Ao),
        (mask.emission, ChannelId::Emission),
    ] {
        if !enabled {
            skipped.push(ch);
        }
    }
    skipped
}

fn file_size_bytes(path: &Path) -> u64 {
    fs::metadata(path).map(|m| m.len()).unwrap_or(0)
}

fn ensure_writable_dir(out_dir: &Path) -> Result<(), String> {
    if out_dir.as_os_str().is_empty() {
        return Err("Export directory cannot be empty".to_string());
    }
    if out_dir.exists() && !out_dir.is_dir() {
        return Err(format!(
            "Export path '{}' exists and is not a directory",
            out_dir.display()
        ));
    }
    fs::create_dir_all(out_dir)
        .map_err(|e| format!("Failed to create directory {}: {e}", out_dir.display()))
}

pub fn sanitize_asset_name(asset_name: &str) -> String {
    let mut out = String::with_capacity(asset_name.len());
    let mut prev_underscore = false;
    for c in asset_name.chars() {
        if c.is_ascii_alphanumeric() || c == '-' {
            out.push(c);
            prev_underscore = false;
        } else if !prev_underscore {
            out.push('_');
            prev_underscore = true;
        }
    }
    let trimmed = out.trim_matches(|c| c == '_' || c == '-');
    if trimmed.is_empty() {
        "texture".to_string()
    } else {
        trimmed.to_string()
    }
}

fn save_rgba_image(
    path: &Path,
    width: u32,
    height: u32,
    rgba: Vec<u8>,
    fmt: ImageExportFormat,
) -> Result<(), String> {
    if width == 0 || height == 0 {
        return Err("Cannot export empty 0-sized image".to_string());
    }
    match fmt {
        ImageExportFormat::Png | ImageExportFormat::Bmp | ImageExportFormat::Tga => {
            let img = ImageBuffer::<Rgba<u8>, Vec<u8>>::from_raw(width, height, rgba)
                .ok_or_else(|| "Invalid RGBA buffer size for export".to_string())?;
            img.save_with_format(path, fmt.image_format())
                .map_err(|e| format!("Failed to save {}: {e}", path.display()))
        }
        ImageExportFormat::Jpg => {
            let mut rgb = Vec::with_capacity((width as usize) * (height as usize) * 3);
            for px in rgba.chunks_exact(4) {
                rgb.push(px[0]);
                rgb.push(px[1]);
                rgb.push(px[2]);
            }
            let img = ImageBuffer::<Rgb<u8>, Vec<u8>>::from_raw(width, height, rgb)
                .ok_or_else(|| "Invalid RGB buffer size for JPEG export".to_string())?;
            img.save_with_format(path, ImageFormat::Jpeg)
                .map_err(|e| format!("Failed to save {}: {e}", path.display()))
        }
    }
}

fn save_height_image(path: &Path, maps: &PbrMaps, fmt: ImageExportFormat) -> Result<(), String> {
    if maps.width == 0 || maps.height == 0 {
        return Err("Cannot export empty 0-sized height map".to_string());
    }
    match fmt {
        ImageExportFormat::Png => {
            let r16 = height_to_r16(maps);
            let img = ImageBuffer::<Luma<u16>, Vec<u16>>::from_raw(maps.width, maps.height, r16)
                .ok_or_else(|| "Invalid R16 buffer size for height PNG".to_string())?;
            img.save_with_format(path, ImageFormat::Png)
                .map_err(|e| format!("Failed to save {}: {e}", path.display()))
        }
        ImageExportFormat::Jpg | ImageExportFormat::Bmp | ImageExportFormat::Tga => {
            let gray: Vec<u8> = maps
                .height_map
                .iter()
                .map(|&h| (h.clamp(0.0, 1.0) * 255.0).round() as u8)
                .collect();
            let img = ImageBuffer::<Luma<u8>, Vec<u8>>::from_raw(maps.width, maps.height, gray)
                .ok_or_else(|| "Invalid Luma8 buffer size for height export".to_string())?;
            img.save_with_format(path, fmt.image_format())
                .map_err(|e| format!("Failed to save {}: {e}", path.display()))
        }
    }
}

/// Export all PBR maps (diffuse, ORM, normal, height, roughness, metallic, AO, emission)
/// into `out_dir`.
pub fn export_texture_set(
    out_dir: &Path,
    asset_name: &str,
    maps: &PbrMaps,
    fmt: ImageExportFormat,
) -> Result<ExportedPaths, String> {
    fs::create_dir_all(out_dir)
        .map_err(|e| format!("Failed to create directory {}: {e}", out_dir.display()))?;

    let base = sanitize_asset_name(asset_name);
    let ext = fmt.extension();

    let paths = ExportedPaths {
        diffuse: out_dir.join(format!("{base}_diffuse.{ext}")),
        orm: out_dir.join(format!("{base}_orm.{ext}")),
        normal: out_dir.join(format!("{base}_normal.{ext}")),
        height: out_dir.join(format!("{base}_height.{ext}")),
        roughness: out_dir.join(format!("{base}_roughness.{ext}")),
        metallic: out_dir.join(format!("{base}_metallic.{ext}")),
        ao: out_dir.join(format!("{base}_ao.{ext}")),
        emission: out_dir.join(format!("{base}_emission.{ext}")),
    };

    save_rgba_image(
        &paths.diffuse,
        maps.width,
        maps.height,
        solo_channel_rgba(maps, ChannelId::Diffuse),
        fmt,
    )?;
    save_rgba_image(
        &paths.orm,
        maps.width,
        maps.height,
        build_packed_orm(maps),
        fmt,
    )?;
    save_rgba_image(
        &paths.normal,
        maps.width,
        maps.height,
        solo_channel_rgba(maps, ChannelId::Normal),
        fmt,
    )?;
    save_height_image(&paths.height, maps, fmt)?;
    save_rgba_image(
        &paths.roughness,
        maps.width,
        maps.height,
        solo_channel_rgba(maps, ChannelId::Roughness),
        fmt,
    )?;
    save_rgba_image(
        &paths.metallic,
        maps.width,
        maps.height,
        solo_channel_rgba(maps, ChannelId::Metallic),
        fmt,
    )?;
    save_rgba_image(
        &paths.ao,
        maps.width,
        maps.height,
        solo_channel_rgba(maps, ChannelId::Ao),
        fmt,
    )?;
    save_rgba_image(
        &paths.emission,
        maps.width,
        maps.height,
        solo_channel_rgba(maps, ChannelId::Emission),
        fmt,
    )?;

    Ok(paths)
}

/// Export only enabled PBR maps according to `mask` and `options` (resolution override,
/// DX `-Y` normal flip, custom channel suffixes) into `out_dir`.
pub fn export_texture_set_with_options(
    out_dir: &Path,
    asset_name: &str,
    maps: &PbrMaps,
    fmt: ImageExportFormat,
    mask: &ChannelMask,
    options: &ExportOptions,
) -> Result<ExportReport, String> {
    if asset_name.trim().is_empty() {
        return Err("Asset name cannot be empty".to_string());
    }
    if maps.width == 0 || maps.height == 0 {
        return Err("Cannot export empty 0-sized textures".to_string());
    }
    if !any_channel_enabled(mask) {
        return Err("Cannot export with all PBR channels disabled".to_string());
    }
    ensure_writable_dir(out_dir)?;

    let prepared = prepare_maps_for_export(maps, options);
    let base = sanitize_asset_name(asset_name);
    let ext = fmt.extension();
    let suf = &options.suffixes;

    let mut report = ExportReport {
        written_files: Vec::new(),
        skipped_channels: skipped_channels_for_mask(mask),
        total_bytes: 0,
    };

    let mut record = |path: PathBuf| {
        report.total_bytes = report.total_bytes.saturating_add(file_size_bytes(&path));
        report.written_files.push(path);
    };

    if mask.diffuse {
        let p = out_dir.join(format!(
            "{base}{}.{ext}",
            sanitize_suffix(&suf.diffuse, "_diffuse")
        ));
        save_rgba_image(
            &p,
            prepared.width,
            prepared.height,
            solo_channel_rgba(&prepared, ChannelId::Diffuse),
            fmt,
        )?;
        record(p);
    }

    if let Some(ref tpl) = options.pack_template {
        let active_slots = if tpl.use_alpha { 4 } else { 3 };
        let tpl_uses_enabled = tpl.slots[..active_slots].iter().any(|slot| match slot.source {
            ChannelPackSource::Ao => mask.ao,
            ChannelPackSource::Roughness | ChannelPackSource::Smoothness => mask.roughness,
            ChannelPackSource::Metallic => mask.metallic,
            ChannelPackSource::Height => mask.height,
            ChannelPackSource::DiffuseAlpha => mask.diffuse,
            ChannelPackSource::One | ChannelPackSource::Zero => false,
        });
        if mask.ao || mask.roughness || mask.metallic || tpl_uses_enabled {
            let tpl_suf = crate::export_templates::sanitize_template_suffix(&tpl.suffix);
            let p = out_dir.join(format!("{base}{tpl_suf}.{ext}"));
            let packed =
                crate::export_templates::pack_channels_with_template(&prepared, mask, tpl);
            save_rgba_image(&p, prepared.width, prepared.height, packed, fmt)?;
            record(p);
        }
    } else if mask.ao || mask.roughness || mask.metallic {
        let p = out_dir.join(format!("{base}{}.{ext}", sanitize_suffix(&suf.orm, "_orm")));
        save_rgba_image(
            &p,
            prepared.width,
            prepared.height,
            build_packed_orm_with_mask(&prepared, mask),
            fmt,
        )?;
        record(p);
    }

    if mask.normal {
        let p = out_dir.join(format!(
            "{base}{}.{ext}",
            sanitize_suffix(&suf.normal, "_normal")
        ));
        save_rgba_image(
            &p,
            prepared.width,
            prepared.height,
            solo_channel_rgba(&prepared, ChannelId::Normal),
            fmt,
        )?;
        record(p);
    }

    if mask.height {
        let p = out_dir.join(format!(
            "{base}{}.{ext}",
            sanitize_suffix(&suf.height, "_height")
        ));
        save_height_image(&p, &prepared, fmt)?;
        record(p);
    }

    if mask.roughness {
        let p = out_dir.join(format!(
            "{base}{}.{ext}",
            sanitize_suffix(&suf.roughness, "_roughness")
        ));
        save_rgba_image(
            &p,
            prepared.width,
            prepared.height,
            solo_channel_rgba(&prepared, ChannelId::Roughness),
            fmt,
        )?;
        record(p);
    }

    if mask.metallic {
        let p = out_dir.join(format!(
            "{base}{}.{ext}",
            sanitize_suffix(&suf.metallic, "_metallic")
        ));
        save_rgba_image(
            &p,
            prepared.width,
            prepared.height,
            solo_channel_rgba(&prepared, ChannelId::Metallic),
            fmt,
        )?;
        record(p);
    }

    if mask.ao {
        let p = out_dir.join(format!("{base}{}.{ext}", sanitize_suffix(&suf.ao, "_ao")));
        save_rgba_image(
            &p,
            prepared.width,
            prepared.height,
            solo_channel_rgba(&prepared, ChannelId::Ao),
            fmt,
        )?;
        record(p);
    }

    if mask.emission {
        let p = out_dir.join(format!(
            "{base}{}.{ext}",
            sanitize_suffix(&suf.emission, "_emission")
        ));
        save_rgba_image(
            &p,
            prepared.width,
            prepared.height,
            solo_channel_rgba(&prepared, ChannelId::Emission),
            fmt,
        )?;
        record(p);
    }

    Ok(report)
}

/// Convenience wrapper for `export_texture_set_with_options` using `ExportOptions::default()`.
pub fn export_texture_set_with_mask(
    out_dir: &Path,
    asset_name: &str,
    maps: &PbrMaps,
    fmt: ImageExportFormat,
    mask: &ChannelMask,
) -> Result<ExportReport, String> {
    export_texture_set_with_options(
        out_dir,
        asset_name,
        maps,
        fmt,
        mask,
        &ExportOptions::default(),
    )
}

/// Walks ancestors of `dir` for a `project.godot` marker and returns the matching `res://...`
/// resource folder prefix, or `None` when exporting outside a Godot project.
pub fn detect_godot_res_prefix(dir: &Path) -> Option<String> {
    for anc in dir.ancestors() {
        if anc.as_os_str().is_empty() {
            continue;
        }
        if anc.join("project.godot").is_file() {
            let rel = dir.strip_prefix(anc).ok()?;
            let mut parts = Vec::new();
            for comp in rel.components() {
                if let std::path::Component::Normal(s) = comp {
                    parts.push(s.to_string_lossy().into_owned());
                }
            }
            return Some(if parts.is_empty() {
                "res://".to_string()
            } else {
                format!("res://{}", parts.join("/"))
            });
        }
    }
    None
}

/// Resolves the Godot texture path prefix for `.tres` exports: uses detected `res://...` inside a
/// Godot project, empty relative paths outside a Godot project when `auto_detect` is enabled, or
/// `manual_prefix` verbatim when `auto_detect` is disabled.
pub fn resolve_godot_export_prefix(dir: &Path, manual_prefix: &str, auto_detect: bool) -> String {
    if auto_detect {
        detect_godot_res_prefix(dir).unwrap_or_default()
    } else {
        manual_prefix.to_string()
    }
}

/// Generate a strict Godot 4.4–4.8+ `StandardMaterial3D` `.tres` resource string
/// containing only enabled channels in `mask` and custom suffixes in `options`.
pub fn generate_godot_tres_with_mask(
    asset_name: &str,
    _params: &ChannelParams,
    fmt: ImageExportFormat,
    nearest_filter: bool,
    tex_res_prefix: &str,
    mask: &ChannelMask,
    options: &ExportOptions,
) -> String {
    let base = sanitize_asset_name(asset_name);
    let ext = fmt.extension();
    let clean_prefix: String = tex_res_prefix
        .chars()
        .filter(|&c| !c.is_control() && c != '"' && c != '\\' && c != ';')
        .collect();
    let prefix = clean_prefix.trim();
    let tex_path = |suffix: &str| -> String {
        if prefix.is_empty() || prefix == "." || prefix == "./" {
            format!("{base}{suffix}.{ext}")
        } else {
            let trimmed = prefix.trim_end_matches('/');
            if trimmed == "res:" {
                format!("res://{base}{suffix}.{ext}")
            } else {
                format!("{trimmed}/{base}{suffix}.{ext}")
            }
        }
    };

    let filter_mode = match options.godot.texture_filter_override {
        Some(GodotTextureFilter::Nearest) => 0,
        Some(GodotTextureFilter::Linear) => 1,
        Some(GodotTextureFilter::NearestMipmap) => 2,
        Some(GodotTextureFilter::LinearMipmap) => 3,
        Some(GodotTextureFilter::NearestMipmapAniso) => 4,
        Some(GodotTextureFilter::LinearMipmapAniso) => 5,
        None => {
            if nearest_filter {
                0
            } else {
                1
            }
        }
    };
    let mut g = options.godot.clone();
    g.sanitize_finite();

    let suf = &options.suffixes;
    let use_orm = g.use_packed_orm && (mask.ao || mask.roughness || mask.metallic);

    let mut next_id = 1usize;
    let mut ext_resources: Vec<String> = Vec::new();
    let mut resource_props: Vec<String> = vec![format!("resource_name = \"{base}\"")];

    match g.transparency {
        GodotTransparency::Disabled => {}
        GodotTransparency::Alpha => resource_props.push("transparency = 1".to_string()),
        GodotTransparency::AlphaScissor => {
            resource_props.push("transparency = 2".to_string());
            resource_props.push(format!(
                "alpha_scissor_threshold = {:.2}",
                g.alpha_scissor_threshold
            ));
        }
        GodotTransparency::AlphaHash => resource_props.push("transparency = 3".to_string()),
    }
    match g.cull_mode {
        GodotCullMode::Back => {}
        GodotCullMode::Front => resource_props.push("cull_mode = 1".to_string()),
        GodotCullMode::Disabled => resource_props.push("cull_mode = 2".to_string()),
    }
    match g.shading_mode {
        GodotShadingMode::PerPixel => {}
        GodotShadingMode::PerVertex => resource_props.push("shading_mode = 2".to_string()),
        GodotShadingMode::Unshaded => resource_props.push("shading_mode = 0".to_string()),
    }
    match g.diffuse_mode {
        GodotDiffuseMode::Burley => {}
        GodotDiffuseMode::Lambert => resource_props.push("diffuse_mode = 1".to_string()),
        GodotDiffuseMode::LambertWrap => resource_props.push("diffuse_mode = 2".to_string()),
        GodotDiffuseMode::Toon => resource_props.push("diffuse_mode = 3".to_string()),
    }
    match g.specular_mode {
        GodotSpecularMode::SchlickGgx => {}
        GodotSpecularMode::Toon => resource_props.push("specular_mode = 1".to_string()),
        GodotSpecularMode::Disabled => resource_props.push("specular_mode = 2".to_string()),
    }
    if g.vertex_color_use_as_albedo {
        resource_props.push("vertex_color_use_as_albedo = true".to_string());
    }
    if g.disable_fog {
        resource_props.push("disable_fog = true".to_string());
    }
    if g.disable_ambient_light {
        resource_props.push("disable_ambient_light = true".to_string());
    }

    if mask.diffuse {
        let id = format!("{next_id}_diff");
        next_id += 1;
        let path = tex_path(&sanitize_suffix(&suf.diffuse, "_diffuse"));
        ext_resources.push(format!(
            "[ext_resource type=\"Texture2D\" path=\"{path}\" id=\"{id}\"]"
        ));
        resource_props.push(format!("albedo_texture = ExtResource(\"{id}\")"));
    }

    if use_orm {
        let orm_id = format!("{next_id}_orm");
        next_id += 1;
        let path = tex_path(&sanitize_suffix(&suf.orm, "_orm"));
        ext_resources.push(format!(
            "[ext_resource type=\"Texture2D\" path=\"{path}\" id=\"{orm_id}\"]"
        ));
        if mask.metallic {
            resource_props.push("metallic = 1.0".to_string());
            resource_props.push(format!("metallic_texture = ExtResource(\"{orm_id}\")"));
            resource_props.push("metallic_texture_channel = 2".to_string());
        }
        if mask.roughness {
            resource_props.push("roughness = 1.0".to_string());
            resource_props.push(format!("roughness_texture = ExtResource(\"{orm_id}\")"));
            resource_props.push("roughness_texture_channel = 1".to_string());
        }
        if mask.ao {
            resource_props.push("ao_enabled = true".to_string());
            resource_props.push(format!("ao_texture = ExtResource(\"{orm_id}\")"));
            resource_props.push("ao_texture_channel = 0".to_string());
        }
    } else {
        if mask.metallic {
            let met_id = format!("{next_id}_met");
            next_id += 1;
            let path = tex_path(&sanitize_suffix(&suf.metallic, "_metallic"));
            ext_resources.push(format!(
                "[ext_resource type=\"Texture2D\" path=\"{path}\" id=\"{met_id}\"]"
            ));
            resource_props.push("metallic = 1.0".to_string());
            resource_props.push(format!("metallic_texture = ExtResource(\"{met_id}\")"));
        }
        if mask.roughness {
            let rgh_id = format!("{next_id}_rgh");
            next_id += 1;
            let path = tex_path(&sanitize_suffix(&suf.roughness, "_roughness"));
            ext_resources.push(format!(
                "[ext_resource type=\"Texture2D\" path=\"{path}\" id=\"{rgh_id}\"]"
            ));
            resource_props.push("roughness = 1.0".to_string());
            resource_props.push(format!("roughness_texture = ExtResource(\"{rgh_id}\")"));
        }
        if mask.ao {
            let ao_id = format!("{next_id}_ao");
            next_id += 1;
            let path = tex_path(&sanitize_suffix(&suf.ao, "_ao"));
            ext_resources.push(format!(
                "[ext_resource type=\"Texture2D\" path=\"{path}\" id=\"{ao_id}\"]"
            ));
            resource_props.push("ao_enabled = true".to_string());
            resource_props.push(format!("ao_texture = ExtResource(\"{ao_id}\")"));
        }
    }

    if (g.metallic_specular - 0.5).abs() > 1e-3 {
        resource_props.push(format!("metallic_specular = {:.2}", g.metallic_specular));
    }
    if mask.ao && g.ao_light_affect > 1e-3 {
        resource_props.push(format!("ao_light_affect = {:.2}", g.ao_light_affect));
    }

    if mask.normal {
        let nrm_id = format!("{next_id}_nrm");
        next_id += 1;
        let path = tex_path(&sanitize_suffix(&suf.normal, "_normal"));
        ext_resources.push(format!(
            "[ext_resource type=\"Texture2D\" path=\"{path}\" id=\"{nrm_id}\"]"
        ));
        resource_props.push("normal_enabled = true".to_string());
        // Normal strength is already baked into the exported normal map (matches GLB 1:1).
        resource_props.push("normal_scale = 1.00".to_string());
        resource_props.push(format!("normal_texture = ExtResource(\"{nrm_id}\")"));
    }

    if g.heightmap_enabled && mask.height {
        let hgt_id = format!("{next_id}_hgt");
        next_id += 1;
        let path = tex_path(&sanitize_suffix(&suf.height, "_height"));
        ext_resources.push(format!(
            "[ext_resource type=\"Texture2D\" path=\"{path}\" id=\"{hgt_id}\"]"
        ));
        resource_props.push("heightmap_enabled = true".to_string());
        resource_props.push(format!("heightmap_scale = {:.2}", g.heightmap_scale));
        if g.heightmap_deep_parallax {
            resource_props.push("heightmap_deep_parallax = true".to_string());
            resource_props.push("heightmap_min_layers = 8".to_string());
            resource_props.push("heightmap_max_layers = 32".to_string());
        }
        resource_props.push(format!("heightmap_texture = ExtResource(\"{hgt_id}\")"));
    }

    if mask.emission {
        let emi_id = format!("{next_id}_emi");
        let path = tex_path(&sanitize_suffix(&suf.emission, "_emission"));
        ext_resources.push(format!(
            "[ext_resource type=\"Texture2D\" path=\"{path}\" id=\"{emi_id}\"]"
        ));
        resource_props.push("emission_enabled = true".to_string());
        resource_props.push(format!("emission_texture = ExtResource(\"{emi_id}\")"));
        // Emission strength is already baked into the exported emission texture (matches GLB 1:1).
        resource_props.push("emission_energy_multiplier = 1.00".to_string());
    }

    if (g.uv1_scale[0] - 1.0).abs() > 1e-3 || (g.uv1_scale[1] - 1.0).abs() > 1e-3 {
        resource_props.push(format!(
            "uv1_scale = Vector3({:.2}, {:.2}, 1.00)",
            g.uv1_scale[0], g.uv1_scale[1]
        ));
    }
    if g.uv1_triplanar {
        resource_props.push("uv1_triplanar = true".to_string());
        if g.uv1_world_triplanar {
            resource_props.push("uv1_world_triplanar = true".to_string());
        }
    }

    resource_props.push(format!("texture_filter = {filter_mode}"));
    if !g.texture_repeat {
        resource_props.push("texture_repeat = false".to_string());
    }

    let load_steps = 1 + ext_resources.len();
    let mut out = format!("[gd_resource type=\"StandardMaterial3D\" load_steps={load_steps} format=3]\n\n");
    if !ext_resources.is_empty() {
        for line in &ext_resources {
            out.push_str(line);
            out.push('\n');
        }
        out.push('\n');
    }
    out.push_str("[resource]\n");
    for line in &resource_props {
        out.push_str(line);
        out.push('\n');
    }
    out
}

/// Generate a strict Godot 4.4–4.8+ `StandardMaterial3D` `.tres` resource string.
pub fn generate_godot_tres(
    asset_name: &str,
    _maps: &PbrMaps,
    params: &ChannelParams,
    fmt: ImageExportFormat,
    nearest_filter: bool,
    tex_res_prefix: &str,
) -> String {
    generate_godot_tres_with_mask(
        asset_name,
        params,
        fmt,
        nearest_filter,
        tex_res_prefix,
        &ChannelMask::all(),
        &ExportOptions::default(),
    )
}

/// Write a Godot 4.4–4.8+ `.tres` file to `out_path` respecting `mask` and `options`.
pub fn export_godot_tres_with_options(
    out_path: &Path,
    asset_name: &str,
    params: &ChannelParams,
    fmt: ImageExportFormat,
    nearest_filter: bool,
    tex_res_prefix: &str,
    mask: &ChannelMask,
    options: &ExportOptions,
) -> Result<ExportReport, String> {
    if asset_name.trim().is_empty() {
        return Err("Asset name cannot be empty".to_string());
    }
    if out_path.as_os_str().is_empty() {
        return Err("Output .tres path cannot be empty".to_string());
    }
    if !any_channel_enabled(mask) {
        return Err("Cannot export Godot .tres with all PBR channels disabled".to_string());
    }
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            ensure_writable_dir(parent)?;
        }
    }
    let content = generate_godot_tres_with_mask(
        asset_name,
        params,
        fmt,
        nearest_filter,
        tex_res_prefix,
        mask,
        options,
    );
    let len = content.len() as u64;
    fs::write(out_path, content)
        .map_err(|e| format!("Failed to write {}: {e}", out_path.display()))?;
    Ok(ExportReport {
        written_files: vec![out_path.to_path_buf()],
        skipped_channels: skipped_channels_for_mask(mask),
        total_bytes: len,
    })
}

/// Write a Godot 4.4–4.8+ `.tres` file to `out_path`.
pub fn export_godot_tres(
    out_path: &Path,
    asset_name: &str,
    maps: &PbrMaps,
    params: &ChannelParams,
    fmt: ImageExportFormat,
    nearest_filter: bool,
    tex_res_prefix: &str,
) -> Result<PathBuf, String> {
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create directory {}: {e}", parent.display()))?;
        }
    }
    let content = generate_godot_tres(
        asset_name,
        maps,
        params,
        fmt,
        nearest_filter,
        tex_res_prefix,
    );
    fs::write(out_path, content)
        .map_err(|e| format!("Failed to write {}: {e}", out_path.display()))?;
    Ok(out_path.to_path_buf())
}

/// Generate a Blender 4.4–4.8+ Python material setup script containing only enabled channels
/// in `mask` and custom suffixes in `options`, with zero dangling node links.
pub fn generate_blender_py_with_mask(
    asset_name: &str,
    _params: &ChannelParams,
    fmt: ImageExportFormat,
    nearest_filter: bool,
    mask: &ChannelMask,
    options: &ExportOptions,
) -> String {
    let base = sanitize_asset_name(asset_name);
    let ext = fmt.extension();
    let interp = if nearest_filter { "Closest" } else { "Linear" };
    let suf = &options.suffixes;
    let use_orm = mask.ao || mask.roughness || mask.metallic;
    let any_tex = mask.diffuse || use_orm || mask.normal || mask.emission;

    let mut out = format!(
        "# Generated by PBRBuddy — Blender 4.4 / 4.6 / 4.7 / 4.8+\n\
import os\n\
import bpy\n\
\n\
tex_dir = os.path.dirname(os.path.abspath(__file__))\n\
mat = bpy.data.materials.new(name=\"{base}\")\n\
mat.use_nodes = True\n\
nodes = mat.node_tree.nodes\n\
links = mat.node_tree.links\n\
bsdf = nodes.get(\"Principled BSDF\")\n"
    );

    if any_tex {
        out.push_str(&format!(
            concat!(
                "\ndef load_tex(name, colorspace=\"sRGB\"):\n",
                "    img = bpy.data.images.load(os.path.join(tex_dir, name), check_existing=True)\n",
                "    img.colorspace_settings.name = colorspace\n",
                "    node = nodes.new(\"ShaderNodeTexImage\")\n",
                "    node.image = img\n",
                "    node.interpolation = \"{interp}\"\n",
                "    return node\n\n"
            ),
            interp = interp
        ));
    }

    if mask.diffuse {
        let diff_suf = sanitize_suffix(&suf.diffuse, "_diffuse");
        out.push_str(&format!("diff = load_tex(\"{base}{diff_suf}.{ext}\", \"sRGB\")\n"));
    }
    if use_orm {
        let orm_suf = sanitize_suffix(&suf.orm, "_orm");
        out.push_str(&format!(
            "orm = load_tex(\"{base}{orm_suf}.{ext}\", \"Non-Color\")\n"
        ));
    }
    if mask.normal {
        let nrm_suf = sanitize_suffix(&suf.normal, "_normal");
        out.push_str(&format!(
            "nrm = load_tex(\"{base}{nrm_suf}.{ext}\", \"Non-Color\")\n"
        ));
    }
    if mask.emission {
        let emi_suf = sanitize_suffix(&suf.emission, "_emission");
        out.push_str(&format!(
            "emi = load_tex(\"{base}{emi_suf}.{ext}\", \"sRGB\")\n"
        ));
    }

    if any_tex {
        out.push('\n');
    }

    if use_orm {
        out.push_str(
            "# ORM channels: Red=AO, Green=Roughness, Blue=Metallic\n\
sep = nodes.new(\"ShaderNodeSeparateColor\")\n",
        );
    }

    if mask.diffuse && mask.ao {
        out.push_str(
            "ao_mix = nodes.new(\"ShaderNodeMix\")\n\
ao_mix.data_type = \"RGBA\"\n\
ao_mix.blend_type = \"MULTIPLY\"\n\
ao_mix.inputs[0].default_value = 1.0\n\n",
        );
    }

    if mask.normal {
        out.push_str(
            "nrm_map = nodes.new(\"ShaderNodeNormalMap\")\n\
nrm_map.inputs[\"Strength\"].default_value = 1.00\n\n",
        );
    }

    if mask.diffuse && mask.ao {
        out.push_str(
            "links.new(diff.outputs[\"Color\"], ao_mix.inputs[6])\n\
links.new(sep.outputs[\"Red\"], ao_mix.inputs[7])\n\
links.new(ao_mix.outputs[2], bsdf.inputs[\"Base Color\"])\n",
        );
    } else if mask.diffuse {
        out.push_str("links.new(diff.outputs[\"Color\"], bsdf.inputs[\"Base Color\"])\n");
    }

    if use_orm {
        out.push_str("links.new(orm.outputs[\"Color\"], sep.inputs[\"Color\"])\n");
        if mask.roughness {
            out.push_str("links.new(sep.outputs[\"Green\"], bsdf.inputs[\"Roughness\"])\n");
        }
        if mask.metallic {
            out.push_str("links.new(sep.outputs[\"Blue\"], bsdf.inputs[\"Metallic\"])\n");
        }
    }

    if mask.normal {
        out.push_str(
            "links.new(nrm.outputs[\"Color\"], nrm_map.inputs[\"Color\"])\n\
links.new(nrm_map.outputs[\"Normal\"], bsdf.inputs[\"Normal\"])\n",
        );
    }

    if mask.emission {
        out.push_str(
            "links.new(emi.outputs[\"Color\"], bsdf.inputs[\"Emission Color\"])\n\
bsdf.inputs[\"Emission Strength\"].default_value = 1.00\n",
        );
    }

    out
}

/// Generate a Blender 4.4–4.8+ Python material setup script.
pub fn generate_blender_py(
    asset_name: &str,
    params: &ChannelParams,
    fmt: ImageExportFormat,
    nearest_filter: bool,
) -> String {
    generate_blender_py_with_mask(
        asset_name,
        params,
        fmt,
        nearest_filter,
        &ChannelMask::all(),
        &ExportOptions::default(),
    )
}

/// Write a Blender 4.4–4.8+ `.py` material script to `out_path` respecting `mask` and `options`.
pub fn export_blender_py_with_options(
    out_path: &Path,
    asset_name: &str,
    params: &ChannelParams,
    fmt: ImageExportFormat,
    nearest_filter: bool,
    mask: &ChannelMask,
    options: &ExportOptions,
) -> Result<ExportReport, String> {
    if asset_name.trim().is_empty() {
        return Err("Asset name cannot be empty".to_string());
    }
    if out_path.as_os_str().is_empty() {
        return Err("Output .py path cannot be empty".to_string());
    }
    if !any_channel_enabled(mask) {
        return Err("Cannot export Blender .py with all PBR channels disabled".to_string());
    }
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            ensure_writable_dir(parent)?;
        }
    }
    let content =
        generate_blender_py_with_mask(asset_name, params, fmt, nearest_filter, mask, options);
    let len = content.len() as u64;
    fs::write(out_path, content)
        .map_err(|e| format!("Failed to write {}: {e}", out_path.display()))?;
    Ok(ExportReport {
        written_files: vec![out_path.to_path_buf()],
        skipped_channels: skipped_channels_for_mask(mask),
        total_bytes: len,
    })
}

/// Write a Blender 4.4–4.8+ `.py` material script to `out_path`.
pub fn export_blender_py(
    out_path: &Path,
    asset_name: &str,
    params: &ChannelParams,
    fmt: ImageExportFormat,
    nearest_filter: bool,
) -> Result<PathBuf, String> {
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create directory {}: {e}", parent.display()))?;
        }
    }
    let content = generate_blender_py(asset_name, params, fmt, nearest_filter);
    fs::write(out_path, content)
        .map_err(|e| format!("Failed to write {}: {e}", out_path.display()))?;
    Ok(out_path.to_path_buf())
}

fn encode_png_bytes(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>, String> {
    let mut cursor = Cursor::new(Vec::new());
    let encoder = PngEncoder::new(&mut cursor);
    encoder
        .write_image(rgba, width, height, image::ExtendedColorType::Rgba8)
        .map_err(|e| format!("Failed to encode embedded GLB PNG: {e}"))?;
    Ok(cursor.into_inner())
}

fn pad_to_4(buf: &mut Vec<u8>, pad_byte: u8) {
    while buf.len() % 4 != 0 {
        buf.push(pad_byte);
    }
}

fn push_bin_slice(bin: &mut Vec<u8>, data: &[u8]) -> (usize, usize) {
    pad_to_4(bin, 0x00);
    let offset = bin.len();
    bin.extend_from_slice(data);
    (offset, data.len())
}

/// Compute GLB total byte length with checked `u32` arithmetic, returning an error on overflow.
pub fn compute_glb_total_len(json_len: usize, bin_len: usize) -> Result<u32, String> {
    let json_u32 = u32::try_from(json_len)
        .map_err(|_| "GLB JSON chunk length exceeds 4 GiB u32 limit".to_string())?;
    let bin_u32 = u32::try_from(bin_len)
        .map_err(|_| "GLB BIN chunk length exceeds 4 GiB u32 limit".to_string())?;
    12u32
        .checked_add(8)
        .and_then(|v| v.checked_add(json_u32))
        .and_then(|v| v.checked_add(8))
        .and_then(|v| v.checked_add(bin_u32))
        .ok_or_else(|| "GLB total file length exceeds 4 GiB u32 limit".to_string())
}

/// Export a self-contained binary glTF 2.0 `.glb` containing all `meshes` and only the enabled
/// embedded PNG PBR textures according to `mask` and `options`.
pub fn export_glb_with_options(
    out_path: &Path,
    meshes: &[MeshData],
    maps: &PbrMaps,
    nearest_filter: bool,
    mask: &ChannelMask,
    options: &ExportOptions,
) -> Result<ExportReport, String> {
    if out_path.as_os_str().is_empty() {
        return Err("Output GLB path cannot be empty".to_string());
    }
    if meshes.is_empty() {
        return Err("Cannot export GLB with zero meshes".to_string());
    }
    if maps.width == 0 || maps.height == 0 {
        return Err("Cannot export GLB with zero-sized textures".to_string());
    }
    if !any_channel_enabled(mask) {
        return Err("At least one PBR channel must be enabled for export".to_string());
    }

    let prepared = prepare_maps_for_export(maps, options);
    let use_orm = mask.ao || mask.roughness || mask.metallic;

    let diffuse_png = if mask.diffuse {
        Some(encode_png_bytes(
            prepared.width,
            prepared.height,
            &solo_channel_rgba(&prepared, ChannelId::Diffuse),
        )?)
    } else {
        None
    };
    let orm_png = if use_orm {
        Some(encode_png_bytes(
            prepared.width,
            prepared.height,
            &build_packed_orm_with_mask(&prepared, mask),
        )?)
    } else {
        None
    };
    let normal_png = if mask.normal {
        Some(encode_png_bytes(
            prepared.width,
            prepared.height,
            &solo_channel_rgba(&prepared, ChannelId::Normal),
        )?)
    } else {
        None
    };
    let emission_png = if mask.emission {
        Some(encode_png_bytes(
            prepared.width,
            prepared.height,
            &solo_channel_rgba(&prepared, ChannelId::Emission),
        )?)
    } else {
        None
    };

    let mut bin: Vec<u8> = Vec::new();
    let mut buffer_views: Vec<Value> = Vec::new();
    let mut accessors: Vec<Value> = Vec::new();
    let mut gltf_meshes: Vec<Value> = Vec::new();
    let mut gltf_nodes: Vec<Value> = Vec::new();
    let mut scene_nodes: Vec<usize> = Vec::new();

    for (mesh_idx, mesh) in meshes.iter().enumerate() {
        if mesh.vertices.is_empty() || mesh.indices.len() < 3 {
            return Err(format!(
                "Mesh '{}' has empty vertices or fewer than 3 indices",
                mesh.name
            ));
        }
        let tri_index_count = mesh.indices.len() - (mesh.indices.len() % 3);
        let tri_indices = &mesh.indices[..tri_index_count];
        let vcount = mesh.vertices.len();
        let mut pos_bytes = Vec::with_capacity(vcount * 12);
        let mut nrm_bytes = Vec::with_capacity(vcount * 12);
        let mut uv_bytes = Vec::with_capacity(vcount * 8);
        let mut tan_bytes = Vec::with_capacity(vcount * 16);

        let mut min_p = [f32::INFINITY; 3];
        let mut max_p = [f32::NEG_INFINITY; 3];

        for v in &mesh.vertices {
            for axis in 0..3 {
                let val = if v.position[axis].is_finite() {
                    v.position[axis]
                } else {
                    0.0
                };
                min_p[axis] = min_p[axis].min(val);
                max_p[axis] = max_p[axis].max(val);
                pos_bytes.extend_from_slice(&val.to_le_bytes());

                let nval = if v.normal[axis].is_finite() {
                    v.normal[axis]
                } else if axis == 2 {
                    1.0
                } else {
                    0.0
                };
                nrm_bytes.extend_from_slice(&nval.to_le_bytes());
            }
            for axis in 0..2 {
                let uval = if v.uv[axis].is_finite() {
                    v.uv[axis]
                } else {
                    0.0
                };
                uv_bytes.extend_from_slice(&uval.to_le_bytes());
            }
            for axis in 0..4 {
                let tval = if v.tangent[axis].is_finite() {
                    v.tangent[axis]
                } else if axis == 0 || axis == 3 {
                    1.0
                } else {
                    0.0
                };
                tan_bytes.extend_from_slice(&tval.to_le_bytes());
            }
        }

        let mut idx_bytes = Vec::with_capacity(tri_index_count * 4);
        for &idx in tri_indices {
            if (idx as usize) >= vcount {
                return Err(format!(
                    "Mesh '{}' index {} out of bounds (vertices={})",
                    mesh.name, idx, vcount
                ));
            }
            idx_bytes.extend_from_slice(&idx.to_le_bytes());
        }

        let (pos_off, pos_len) = push_bin_slice(&mut bin, &pos_bytes);
        let pos_bv = buffer_views.len();
        buffer_views.push(json!({
            "buffer": 0,
            "byteOffset": pos_off,
            "byteLength": pos_len,
            "target": 34962
        }));
        let pos_acc = accessors.len();
        accessors.push(json!({
            "bufferView": pos_bv,
            "componentType": 5126,
            "count": vcount,
            "type": "VEC3",
            "min": min_p,
            "max": max_p
        }));

        let (nrm_off, nrm_len) = push_bin_slice(&mut bin, &nrm_bytes);
        let nrm_bv = buffer_views.len();
        buffer_views.push(json!({
            "buffer": 0,
            "byteOffset": nrm_off,
            "byteLength": nrm_len,
            "target": 34962
        }));
        let nrm_acc = accessors.len();
        accessors.push(json!({
            "bufferView": nrm_bv,
            "componentType": 5126,
            "count": vcount,
            "type": "VEC3"
        }));

        let (uv_off, uv_len) = push_bin_slice(&mut bin, &uv_bytes);
        let uv_bv = buffer_views.len();
        buffer_views.push(json!({
            "buffer": 0,
            "byteOffset": uv_off,
            "byteLength": uv_len,
            "target": 34962
        }));
        let uv_acc = accessors.len();
        accessors.push(json!({
            "bufferView": uv_bv,
            "componentType": 5126,
            "count": vcount,
            "type": "VEC2"
        }));

        let (tan_off, tan_len) = push_bin_slice(&mut bin, &tan_bytes);
        let tan_bv = buffer_views.len();
        buffer_views.push(json!({
            "buffer": 0,
            "byteOffset": tan_off,
            "byteLength": tan_len,
            "target": 34962
        }));
        let tan_acc = accessors.len();
        accessors.push(json!({
            "bufferView": tan_bv,
            "componentType": 5126,
            "count": vcount,
            "type": "VEC4"
        }));

        let (idx_off, idx_len) = push_bin_slice(&mut bin, &idx_bytes);
        let idx_bv = buffer_views.len();
        buffer_views.push(json!({
            "buffer": 0,
            "byteOffset": idx_off,
            "byteLength": idx_len,
            "target": 34963
        }));
        let idx_acc = accessors.len();
        accessors.push(json!({
            "bufferView": idx_bv,
            "componentType": 5125,
            "count": tri_index_count,
            "type": "SCALAR"
        }));

        let mesh_name = if mesh.name.is_empty() {
            format!("Mesh_{mesh_idx}")
        } else {
            mesh.name.clone()
        };

        gltf_meshes.push(json!({
            "name": mesh_name,
            "primitives": [{
                "attributes": {
                    "POSITION": pos_acc,
                    "NORMAL": nrm_acc,
                    "TEXCOORD_0": uv_acc,
                    "TANGENT": tan_acc
                },
                "indices": idx_acc,
                "material": 0,
                "mode": 4
            }]
        }));
        gltf_nodes.push(json!({
            "name": mesh_name,
            "mesh": mesh_idx
        }));
        scene_nodes.push(mesh_idx);
    }

    // Embed enabled PNG textures into BIN and assign contiguous image/texture indices.
    let mut gltf_images: Vec<Value> = Vec::new();
    let mut gltf_textures: Vec<Value> = Vec::new();

    let mut push_texture = |name: &str, png: Option<Vec<u8>>| -> Option<usize> {
        let bytes = png?;
        let (off, len) = push_bin_slice(&mut bin, &bytes);
        let bv = buffer_views.len();
        buffer_views.push(json!({
            "buffer": 0,
            "byteOffset": off,
            "byteLength": len
        }));
        let img_idx = gltf_images.len();
        gltf_images.push(json!({
            "name": name,
            "bufferView": bv,
            "mimeType": "image/png"
        }));
        let tex_idx = gltf_textures.len();
        gltf_textures.push(json!({
            "sampler": 0,
            "source": img_idx
        }));
        Some(tex_idx)
    };

    let diff_tex_idx = push_texture("diffuse", diffuse_png);
    let orm_tex_idx = push_texture("orm", orm_png);
    let nrm_tex_idx = push_texture("normal", normal_png);
    let emi_tex_idx = push_texture("emission", emission_png);

    pad_to_4(&mut bin, 0x00);

    let filter_code = if nearest_filter { 9728 } else { 9729 };

    let mut pbr_mr = serde_json::Map::new();
    if let Some(idx) = diff_tex_idx {
        pbr_mr.insert("baseColorTexture".to_string(), json!({ "index": idx }));
    }
    if let Some(idx) = orm_tex_idx {
        if mask.roughness || mask.metallic {
            pbr_mr.insert(
                "metallicRoughnessTexture".to_string(),
                json!({ "index": idx }),
            );
        }
    }
    pbr_mr.insert(
        "metallicFactor".to_string(),
        json!(if mask.metallic { 1.0 } else { 0.0 }),
    );
    pbr_mr.insert(
        "roughnessFactor".to_string(),
        json!(if mask.roughness || mask.metallic { 1.0 } else { 0.5 }),
    );

    let mut material_obj = serde_json::Map::new();
    material_obj.insert("name".to_string(), json!("PBRBuddyMaterial"));
    material_obj.insert("pbrMetallicRoughness".to_string(), Value::Object(pbr_mr));
    if let Some(idx) = nrm_tex_idx {
        material_obj.insert("normalTexture".to_string(), json!({ "index": idx }));
    }
    if let Some(idx) = orm_tex_idx {
        if mask.ao {
            material_obj.insert("occlusionTexture".to_string(), json!({ "index": idx }));
        }
    }
    if let Some(idx) = emi_tex_idx {
        material_obj.insert("emissiveTexture".to_string(), json!({ "index": idx }));
        material_obj.insert("emissiveFactor".to_string(), json!([1.0, 1.0, 1.0]));
    } else {
        material_obj.insert("emissiveFactor".to_string(), json!([0.0, 0.0, 0.0]));
    }

    let mut root = serde_json::Map::new();
    root.insert(
        "asset".to_string(),
        json!({
            "version": "2.0",
            "generator": "PBRBuddy"
        }),
    );
    root.insert("scene".to_string(), json!(0));
    root.insert("scenes".to_string(), json!([{ "nodes": scene_nodes }]));
    root.insert("nodes".to_string(), Value::Array(gltf_nodes));
    root.insert("meshes".to_string(), Value::Array(gltf_meshes));
    root.insert("buffers".to_string(), json!([{ "byteLength": bin.len() }]));
    root.insert("bufferViews".to_string(), Value::Array(buffer_views));
    root.insert("accessors".to_string(), Value::Array(accessors));
    if !gltf_images.is_empty() {
        root.insert(
            "samplers".to_string(),
            json!([{
                "magFilter": filter_code,
                "minFilter": filter_code,
                "wrapS": 10497,
                "wrapT": 10497
            }]),
        );
        root.insert("images".to_string(), Value::Array(gltf_images));
        root.insert("textures".to_string(), Value::Array(gltf_textures));
    }
    root.insert(
        "materials".to_string(),
        Value::Array(vec![Value::Object(material_obj)]),
    );

    let gltf_json = Value::Object(root);
    let mut json_bytes = serde_json::to_vec(&gltf_json)
        .map_err(|e| format!("Failed to serialize GLB JSON: {e}"))?;
    pad_to_4(&mut json_bytes, 0x20);

    let total_len = compute_glb_total_len(json_bytes.len(), bin.len())?;
    let mut glb = Vec::with_capacity(total_len as usize);
    // Header
    glb.extend_from_slice(&0x4654_6C67u32.to_le_bytes());
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&total_len.to_le_bytes());
    // JSON chunk
    glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    glb.extend_from_slice(&json_bytes);
    // BIN chunk
    glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x004E_4942u32.to_le_bytes());
    glb.extend_from_slice(&bin);

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            ensure_writable_dir(parent)?;
        }
    }
    let glb_bytes_len = glb.len() as u64;
    fs::write(out_path, glb)
        .map_err(|e| format!("Failed to write GLB {}: {e}", out_path.display()))?;

    Ok(ExportReport {
        written_files: vec![out_path.to_path_buf()],
        skipped_channels: skipped_channels_for_mask(mask),
        total_bytes: glb_bytes_len,
    })
}

/// Convenience wrapper for `export_glb_with_options` using `ExportOptions::default()`.
pub fn export_glb_with_mask(
    out_path: &Path,
    meshes: &[MeshData],
    maps: &PbrMaps,
    nearest_filter: bool,
    mask: &ChannelMask,
) -> Result<ExportReport, String> {
    export_glb_with_options(
        out_path,
        meshes,
        maps,
        nearest_filter,
        mask,
        &ExportOptions::default(),
    )
}

/// Export a self-contained binary glTF 2.0 `.glb` containing all `meshes` and embedded
/// PNG PBR textures (`baseColor`, `metallicRoughness` ORM, `normal`, `occlusion`, `emissive`).
pub fn export_glb(
    out_path: &Path,
    meshes: &[MeshData],
    maps: &PbrMaps,
    nearest_filter: bool,
) -> Result<(), String> {
    export_glb_with_options(
        out_path,
        meshes,
        maps,
        nearest_filter,
        &ChannelMask::all(),
        &ExportOptions::default(),
    )
    .map(|_| ())
}

/// Companion PBR texture files detected alongside an imported base/diffuse texture.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DetectedMapSet {
    pub height: Option<PathBuf>,
    pub normal: Option<PathBuf>,
    pub orm: Option<PathBuf>,
    pub roughness: Option<PathBuf>,
    pub metallic: Option<PathBuf>,
    pub ao: Option<PathBuf>,
    pub emission: Option<PathBuf>,
}

impl DetectedMapSet {
    pub fn count(&self) -> usize {
        [
            self.height.is_some(),
            self.normal.is_some(),
            self.orm.is_some(),
            self.roughness.is_some(),
            self.metallic.is_some(),
            self.ao.is_some(),
            self.emission.is_some(),
        ]
        .into_iter()
        .filter(|&b| b)
        .count()
    }

    pub fn is_empty(&self) -> bool {
        self.count() == 0
    }
}

fn strip_known_diffuse_suffix(stem: &str) -> &str {
    const DIFFUSE_SUFFIXES: &[&str] = &[
        "_diffuse",
        "_albedo",
        "_basecolor",
        "_base_color",
        "_color",
        "_diff",
        "_col",
        "_bc",
        "_d",
        "-diffuse",
        "-albedo",
        "-basecolor",
        "-color",
    ];
    let lower = stem.to_ascii_lowercase();
    for sfx in DIFFUSE_SUFFIXES {
        if lower.ends_with(sfx) && stem.len() > sfx.len() {
            return &stem[..stem.len() - sfx.len()];
        }
    }
    stem
}

fn find_companion_in_dir(dir: &Path, base_prefix: &str, suffixes: &[&str]) -> Option<PathBuf> {
    const EXTS: &[&str] = &["png", "tga", "bmp", "jpg", "jpeg"];
    let entries = fs::read_dir(dir).ok()?;
    let prefix_lower = base_prefix.to_ascii_lowercase();
    let mut candidates: Vec<PathBuf> = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
            continue;
        };
        let ext_lower = ext.to_ascii_lowercase();
        if !EXTS.contains(&ext_lower.as_str()) {
            continue;
        }
        let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        let stem_lower = stem.to_ascii_lowercase();
        for sfx in suffixes {
            if stem_lower == format!("{prefix_lower}{sfx}") {
                candidates.push(path);
                break;
            }
        }
    }
    candidates.sort();
    candidates.into_iter().next()
}

/// Inspect the directory containing `base_path` for companion PBR maps sharing the same
/// base stem (e.g. `brick_diffuse.png` -> `brick_normal.png`, `brick_height.png`, `brick_orm.png`, etc.).
pub fn detect_companion_maps(base_path: &Path) -> DetectedMapSet {
    let mut out = DetectedMapSet::default();
    let Some(dir) = base_path.parent() else {
        return out;
    };
    let Some(raw_stem) = base_path.file_stem().and_then(|s| s.to_str()) else {
        return out;
    };
    if raw_stem.is_empty() {
        return out;
    }
    let prefix = strip_known_diffuse_suffix(raw_stem);

    out.height = find_companion_in_dir(
        dir,
        prefix,
        &[
            "_height",
            "_disp",
            "_displacement",
            "_bump",
            "_hgt",
            "_h",
            "-height",
            "-disp",
        ],
    );
    out.normal = find_companion_in_dir(
        dir,
        prefix,
        &[
            "_normal",
            "_normalgl",
            "_normaldx",
            "_nrm",
            "_nor",
            "_n",
            "-normal",
            "-nrm",
        ],
    );
    out.orm = find_companion_in_dir(dir, prefix, &["_orm", "_aorm", "_rma", "-orm"]);
    out.roughness = find_companion_in_dir(
        dir,
        prefix,
        &["_roughness", "_rough", "_rgh", "_r", "-roughness", "-rough"],
    );
    out.metallic = find_companion_in_dir(
        dir,
        prefix,
        &[
            "_metallic",
            "_metalness",
            "_metal",
            "_met",
            "_m",
            "-metallic",
            "-metal",
        ],
    );
    out.ao = find_companion_in_dir(
        dir,
        prefix,
        &["_ao", "_occlusion", "_ambientocclusion", "-ao", "-occlusion"],
    );
    out.emission = find_companion_in_dir(
        dir,
        prefix,
        &["_emission", "_emissive", "_emi", "_emit", "-emission"],
    );

    // Never match the base image itself as a companion map.
    let canonical_base = fs::canonicalize(base_path).ok();
    let filter_self = |slot: &mut Option<PathBuf>| {
        if let Some(ref p) = slot {
            if p == base_path
                || canonical_base.is_some() && fs::canonicalize(p).ok() == canonical_base
            {
                *slot = None;
            }
        }
    };
    filter_self(&mut out.height);
    filter_self(&mut out.normal);
    filter_self(&mut out.orm);
    filter_self(&mut out.roughness);
    filter_self(&mut out.metallic);
    filter_self(&mut out.ao);
    filter_self(&mut out.emission);

    out
}

fn load_rgba_resized(path: &Path, width: u32, height: u32) -> Result<Vec<u8>, String> {
    let img = image::open(path)
        .map_err(|e| format!("Failed to open companion map '{}': {e}", path.display()))?;
    let rgba = img.to_rgba8();
    if rgba.width() == width && rgba.height() == height {
        Ok(rgba.into_raw())
    } else {
        Ok(crate::filters::resize_rgba(
            rgba.as_raw(),
            rgba.width(),
            rgba.height(),
            width,
            height,
            ResizeFilter::Bilinear,
            true,
        ))
    }
}

/// Load detected companion maps into a `BaseChannelOverrides` matching `(width, height)`.
/// Returns `(overrides, loaded_channel_count)`.
pub fn load_companion_overrides(
    detected: &DetectedMapSet,
    width: u32,
    height: u32,
) -> Result<(BaseChannelOverrides, usize), String> {
    let mut ov = BaseChannelOverrides::default();
    let mut loaded = 0usize;

    if let Some(ref p) = detected.height {
        ov.height = Some(load_rgba_resized(p, width, height)?);
        loaded += 1;
    }
    if let Some(ref p) = detected.normal {
        ov.normal = Some(load_rgba_resized(p, width, height)?);
        loaded += 1;
    }
    if let Some(ref p) = detected.orm {
        ov.orm = Some(load_rgba_resized(p, width, height)?);
        loaded += 1;
    } else if detected.ao.is_some() || detected.roughness.is_some() || detected.metallic.is_some() {
        let npx = (width as usize) * (height as usize);
        let mut orm = vec![0u8; npx * 4];
        for px in orm.chunks_exact_mut(4) {
            px[0] = 255; // default AO = 1.0
            px[1] = 128; // default Roughness = 0.5
            px[2] = 0;   // default Metallic = 0.0
            px[3] = 255;
        }
        if let Some(ref p) = detected.ao {
            let buf = load_rgba_resized(p, width, height)?;
            for (dst, src) in orm.chunks_exact_mut(4).zip(buf.chunks_exact(4)) {
                dst[0] = src[0];
            }
            loaded += 1;
        }
        if let Some(ref p) = detected.roughness {
            let buf = load_rgba_resized(p, width, height)?;
            for (dst, src) in orm.chunks_exact_mut(4).zip(buf.chunks_exact(4)) {
                dst[1] = src[0];
            }
            loaded += 1;
        }
        if let Some(ref p) = detected.metallic {
            let buf = load_rgba_resized(p, width, height)?;
            for (dst, src) in orm.chunks_exact_mut(4).zip(buf.chunks_exact(4)) {
                dst[2] = src[0];
            }
            loaded += 1;
        }
        ov.orm = Some(orm);
    }
    if let Some(ref p) = detected.emission {
        ov.emission = Some(load_rgba_resized(p, width, height)?);
        loaded += 1;
    }

    Ok((ov, loaded))
}

const CLI_HELP_TEXT: &str = "\
PBRBuddy Headless CLI

Usage:
  pbrbuddy [project.pbrb]
  pbrbuddy --export <project.pbrb> --out <dir> [--format png|jpg|bmp|tga] [--godot] [--blender] [--glb]
  pbrbuddy --batch-convert <in_dir> --out <out_dir> [--preset <name>] [--format png|jpg|bmp|tga] [--retro] [--godot]
  pbrbuddy --help

Options:
  --export <file>        Headless export of a .pbrb project into --out directory.
  --batch-convert <dir>  Headless batch convert all images in <dir> using a material preset.
  --out <dir>            Output directory (required for --export and --batch-convert).
  --format <fmt>         Image format: png (default), jpg, bmp, or tga.
  --preset <name>        Built-in preset name for --batch-convert (default: Rusted Metal).
  --retro                Apply preset retro filters during --batch-convert.
  --godot                Also write Godot 4.x .tres StandardMaterial3D file.
  --blender              Also write Blender 4.x Python material script (.py).
  --glb                  Also export a binary glTF (.glb) mesh with embedded textures.
  --help, -h             Print this help text and exit.
";

/// Parses and executes headless CLI commands if CLI flags are present.
/// Returns `None` when the app should launch its normal GUI (including `pbrbuddy foo.pbrb`).
pub fn try_run_cli_from_args(args: &[String]) -> Option<Result<String, String>> {
    let tail = if args.len() > 1 { &args[1..] } else { return None };
    if !tail.iter().any(|a| a.starts_with('-')) {
        return None;
    }
    if tail.iter().any(|a| a == "--help" || a == "-h") {
        return Some(Ok(CLI_HELP_TEXT.to_string()));
    }

    let mut export_proj: Option<PathBuf> = None;
    let mut batch_in: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut fmt_override: Option<ImageExportFormat> = None;
    let mut preset_name: Option<String> = None;
    let mut flag_godot = false;
    let mut flag_blender = false;
    let mut flag_glb = false;
    let mut flag_retro = false;

    let mut i = 0usize;
    while i < tail.len() {
        match tail[i].as_str() {
            "--export" => {
                let Some(val) = tail.get(i + 1) else {
                    return Some(Err("--export requires a <project.pbrb> path".to_string()));
                };
                export_proj = Some(PathBuf::from(val));
                i += 2;
            }
            "--batch-convert" => {
                let Some(val) = tail.get(i + 1) else {
                    return Some(Err("--batch-convert requires an <in_dir> path".to_string()));
                };
                batch_in = Some(PathBuf::from(val));
                i += 2;
            }
            "--out" | "-o" => {
                let Some(val) = tail.get(i + 1) else {
                    return Some(Err("--out requires an output directory path".to_string()));
                };
                out_dir = Some(PathBuf::from(val));
                i += 2;
            }
            "--format" | "-f" => {
                let Some(val) = tail.get(i + 1) else {
                    return Some(Err("--format requires png|jpg|bmp|tga".to_string()));
                };
                let Some(parsed) = ImageExportFormat::from_name(val) else {
                    return Some(Err(format!(
                        "Unsupported --format '{val}' (expected png, jpg, bmp, or tga)"
                    )));
                };
                fmt_override = Some(parsed);
                i += 2;
            }
            "--preset" => {
                let Some(val) = tail.get(i + 1) else {
                    return Some(Err("--preset requires a preset name".to_string()));
                };
                preset_name = Some(val.clone());
                i += 2;
            }
            "--godot" => {
                flag_godot = true;
                i += 1;
            }
            "--blender" => {
                flag_blender = true;
                i += 1;
            }
            "--glb" => {
                flag_glb = true;
                i += 1;
            }
            "--retro" => {
                flag_retro = true;
                i += 1;
            }
            other => {
                return Some(Err(format!(
                    "Unknown CLI argument '{other}'. Run with --help for usage."
                )));
            }
        }
    }

    if export_proj.is_some() && batch_in.is_some() {
        return Some(Err(
            "Cannot combine --export and --batch-convert in one invocation.".to_string(),
        ));
    }

    if let Some(proj_path) = export_proj {
        let Some(out) = out_dir else {
            return Some(Err("--export requires --out <dir>".to_string()));
        };
        return Some(run_cli_export_project(
            &proj_path,
            &out,
            fmt_override,
            flag_godot,
            flag_blender,
            flag_glb,
        ));
    }

    if let Some(in_dir) = batch_in {
        let Some(out) = out_dir else {
            return Some(Err("--batch-convert requires --out <dir>".to_string()));
        };
        return Some(run_cli_batch_convert(
            &in_dir,
            &out,
            preset_name.as_deref(),
            fmt_override.unwrap_or(ImageExportFormat::Png),
            flag_retro,
            flag_godot,
        ));
    }

    Some(Err(
        "No CLI command specified. Use --export, --batch-convert, or --help.".to_string(),
    ))
}

fn run_cli_export_project(
    proj_path: &Path,
    out_dir: &Path,
    fmt_override: Option<ImageExportFormat>,
    flag_godot: bool,
    flag_blender: bool,
    flag_glb: bool,
) -> Result<String, String> {
    let mut proj = crate::project::load_project(proj_path)?;
    proj.sanitize_finite();
    let mut cache = crate::layers::CompositeCache::default();
    let mut maps = PbrMaps::neutral(proj.layers.width.max(1), proj.layers.height.max(1));
    proj.layers.composite_with_cache_with_rules_into(
        &proj.channel_params,
        &proj.pbr_options,
        &proj.material_channels,
        &proj.color_mask_rules,
        &mut cache,
        &mut maps,
    );
    let asset = sanitize_asset_name(&proj.name);
    let fmt = fmt_override.unwrap_or(ImageExportFormat::Png);
    let report = export_texture_set_with_options(
        out_dir,
        &asset,
        &maps,
        fmt,
        &proj.material_channels,
        &proj.export_options,
    )?;
    let mut files = report.written_files.len();
    if flag_godot {
        let prefix = resolve_godot_export_prefix(out_dir, "res://textures", true);
        let tres_path = out_dir.join(format!("{asset}.tres"));
        export_godot_tres_with_options(
            &tres_path,
            &asset,
            &proj.channel_params,
            fmt,
            proj.viewport.nearest_filter,
            &prefix,
            &proj.material_channels,
            &proj.export_options,
        )?;
        files += 1;
    }
    if flag_blender {
        let py_path = out_dir.join(format!("{asset}_blender.py"));
        export_blender_py_with_options(
            &py_path,
            &asset,
            &proj.channel_params,
            fmt,
            proj.viewport.nearest_filter,
            &proj.material_channels,
            &proj.export_options,
        )?;
        files += 1;
    }
    if flag_glb {
        let mesh = crate::mesh::create_primitive(proj.viewport.mesh_primitive);
        let glb_path = out_dir.join(format!("{asset}.glb"));
        export_glb_with_options(
            &glb_path,
            &[mesh],
            &maps,
            proj.viewport.nearest_filter,
            &proj.material_channels,
            &proj.export_options,
        )?;
        files += 1;
    }
    Ok(format!(
        "Exported '{asset}' ({files} files) to {}",
        out_dir.display()
    ))
}

fn run_cli_batch_convert(
    in_dir: &Path,
    out_dir: &Path,
    preset_name: Option<&str>,
    fmt: ImageExportFormat,
    apply_retro: bool,
    export_godot: bool,
) -> Result<String, String> {
    let presets = crate::presets::builtin_material_presets();
    let preset = if let Some(name) = preset_name {
        let lower = name.trim().to_ascii_lowercase();
        presets
            .into_iter()
            .find(|p| p.name.to_ascii_lowercase() == lower)
            .ok_or_else(|| format!("Unknown built-in preset '{name}'"))?
    } else {
        presets.into_iter().next().unwrap_or_default()
    };

    let cfg = BatchConvertConfig {
        input_dir: in_dir.to_path_buf(),
        output_dir: out_dir.to_path_buf(),
        preset,
        apply_retro_filters: apply_retro,
        export_format: fmt,
        export_options: ExportOptions::default(),
        export_godot_tres: export_godot,
        godot_res_prefix: None,
    };
    let report = batch_convert_folder(&cfg)?;
    Ok(format!(
        "Batch converted {} images ({} failed) into {}",
        report.processed,
        report.failed.len(),
        out_dir.display()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pbr::{derive_pbr_maps, generate_sample_crate_texture};
    use crate::types::Vertex;

    fn sample_maps() -> PbrMaps {
        let tex = generate_sample_crate_texture(32, 32);
        derive_pbr_maps(&tex, 32, 32, &ChannelParams::default())
    }

    fn two_test_meshes() -> Vec<MeshData> {
        let tri1 = MeshData {
            name: "QuadA".to_string(),
            vertices: vec![
                Vertex {
                    position: [-1.0, -1.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0, 0.0],
                    tangent: [1.0, 0.0, 0.0, 1.0],
                },
                Vertex {
                    position: [1.0, -1.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [1.0, 0.0],
                    tangent: [1.0, 0.0, 0.0, 1.0],
                },
                Vertex {
                    position: [1.0, 1.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    uv: [1.0, 1.0],
                    tangent: [1.0, 0.0, 0.0, 1.0],
                },
            ],
            indices: vec![0, 1, 2],
        };
        let tri2 = MeshData {
            name: "QuadB".to_string(),
            vertices: vec![
                Vertex {
                    position: [0.0, 0.0, 1.0],
                    normal: [0.0, 1.0, 0.0],
                    uv: [0.0, 0.0],
                    tangent: [1.0, 0.0, 0.0, 1.0],
                },
                Vertex {
                    position: [2.0, 0.0, 1.0],
                    normal: [0.0, 1.0, 0.0],
                    uv: [1.0, 0.0],
                    tangent: [1.0, 0.0, 0.0, 1.0],
                },
                Vertex {
                    position: [0.0, 0.0, 2.0],
                    normal: [0.0, 1.0, 0.0],
                    uv: [0.0, 1.0],
                    tangent: [1.0, 0.0, 0.0, 1.0],
                },
            ],
            indices: vec![0, 1, 2],
        };
        vec![tri1, tri2]
    }

    #[test]
    fn orm_packing_matches_channels() {
        let mut maps = PbrMaps::neutral(2, 1);
        maps.ao = vec![0.2, 0.8];
        maps.roughness = vec![0.4, 0.6];
        maps.metallic = vec![0.0, 1.0];
        let orm = build_packed_orm(&maps);
        assert_eq!(orm, vec![51, 102, 0, 255, 204, 153, 255, 255]);
    }

    #[test]
    fn export_texture_set_supports_png_jpg_bmp() {
        let maps = sample_maps();
        let dir = tempfile::tempdir().unwrap();

        for fmt in [
            ImageExportFormat::Png,
            ImageExportFormat::Jpg,
            ImageExportFormat::Bmp,
            ImageExportFormat::Tga,
        ] {
            let sub = dir.path().join(fmt.extension());
            let paths = export_texture_set(&sub, "crate", &maps, fmt).unwrap();
            assert!(paths.diffuse.exists());
            assert!(paths.orm.exists());
            assert!(paths.normal.exists());
            assert!(paths.height.exists());
            assert!(paths.roughness.exists());
            assert!(paths.metallic.exists());
            assert!(paths.ao.exists());
            assert!(paths.emission.exists());

            // Verify height is 16-bit PNG when Png
            if fmt == ImageExportFormat::Png {
                let dyn_img = image::open(&paths.height).unwrap();
                assert_eq!(dyn_img.color(), image::ColorType::L16);
            }
            let diff_img = image::open(&paths.diffuse).unwrap();
            assert_eq!(diff_img.width(), 32);
            assert_eq!(diff_img.height(), 32);
        }
    }

    #[test]
    fn godot_tres_has_valid_strict_syntax() {
        let maps = sample_maps();
        let params = ChannelParams::default();
        let tres = generate_godot_tres(
            "rust_crate",
            &maps,
            &params,
            ImageExportFormat::Png,
            true,
            "res://textures",
        );
        assert!(tres.contains("[gd_resource type=\"StandardMaterial3D\" load_steps=5 format=3]"));
        assert!(tres.contains("texture_filter = 0\n"));
        assert!(!tres.contains(';'));
        assert!(tres.contains("metallic_texture_channel = 2"));
        assert!(tres.contains("roughness_texture_channel = 1"));
        assert!(tres.contains("ao_texture_channel = 0"));
        assert!(tres.contains("res://textures/rust_crate_orm.png"));

        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("rust_crate.tres");
        export_godot_tres(
            &out,
            "rust_crate",
            &maps,
            &params,
            ImageExportFormat::Png,
            false,
            "res://textures/",
        )
        .unwrap();
        let disk = fs::read_to_string(out).unwrap();
        assert!(disk.contains("texture_filter = 1\n"));
    }

    #[test]
    fn blender_py_contains_blender4_nodes_and_sockets() {
        let params = ChannelParams::default();
        let py = generate_blender_py("rust_crate", &params, ImageExportFormat::Png, true);
        assert!(py.contains("os.path.dirname(os.path.abspath(__file__))"));
        assert!(py.contains("\n    img = bpy.data.images.load("));
        assert!(py.contains("\n    return node\n"));
        assert!(py.contains("check_existing=True"));
        assert!(py.contains("Principled BSDF"));
        assert!(py.contains("ShaderNodeTexImage"));
        assert!(py.contains("ShaderNodeSeparateColor"));
        assert!(py.contains("ShaderNodeNormalMap"));
        assert!(py.contains("node.interpolation = \"Closest\""));
        assert!(py.contains("\"Base Color\""));
        assert!(py.contains("\"Roughness\""));
        assert!(py.contains("\"Metallic\""));
        assert!(py.contains("\"Normal\""));
        assert!(py.contains("\"Emission Color\""));
        assert!(py.contains("\"Emission Strength\""));

        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("rust_crate.py");
        export_blender_py(&out, "rust_crate", &params, ImageExportFormat::Bmp, false).unwrap();
        let disk = fs::read_to_string(out).unwrap();
        assert!(disk.contains("node.interpolation = \"Linear\""));
        assert!(disk.contains("rust_crate_diffuse.bmp"));
    }

    #[test]
    fn glb_round_trips_through_gltf_importer() {
        let maps = sample_maps();
        let meshes = two_test_meshes();
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("crate.glb");
        export_glb(&out, &meshes, &maps, true).unwrap();

        let bytes = fs::read(&out).unwrap();
        assert_eq!(&bytes[0..4], b"glTF");
        assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), 2);
        assert_eq!(
            u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize,
            bytes.len()
        );

        let (doc, buffers, images) = gltf::import_slice(&bytes).unwrap();
        assert_eq!(doc.meshes().count(), 2);
        assert_eq!(buffers.len(), 1);
        assert_eq!(images.len(), 4);

        let mat = doc.materials().next().unwrap();
        assert_eq!(mat.emissive_factor(), [1.0, 1.0, 1.0]);
        assert!(mat.pbr_metallic_roughness().base_color_texture().is_some());
        assert!(mat
            .pbr_metallic_roughness()
            .metallic_roughness_texture()
            .is_some());
        assert!(mat.normal_texture().is_some());
        assert!(mat.occlusion_texture().is_some());
        assert!(mat.emissive_texture().is_some());

        let sampler = doc.samplers().next().unwrap();
        assert_eq!(sampler.mag_filter(), Some(gltf::texture::MagFilter::Nearest));

        for mesh in doc.meshes() {
            let prim = mesh.primitives().next().unwrap();
            let pos = prim.get(&gltf::Semantic::Positions).unwrap();
            assert!(pos.min().is_some());
            assert!(pos.max().is_some());
            assert!(prim.get(&gltf::Semantic::Normals).is_some());
            assert!(prim.get(&gltf::Semantic::TexCoords(0)).is_some());
            assert!(prim.get(&gltf::Semantic::Tangents).is_some());
        }
    }

    #[test]
    fn sanitize_asset_name_handles_unsafe_and_normal_inputs() {
        assert_eq!(sanitize_asset_name("rust_crate_retro"), "rust_crate_retro");
        assert_eq!(sanitize_asset_name("crate-01"), "crate-01");
        assert_eq!(sanitize_asset_name("../escape"), "escape");
        assert_eq!(
            sanitize_asset_name("my \"quoted\" crate"),
            "my_quoted_crate"
        );
        assert_eq!(sanitize_asset_name("crate\nimport os"), "crate_import_os");
        assert_eq!(sanitize_asset_name("a:b*c?"), "a_b_c");
        assert_eq!(sanitize_asset_name(""), "texture");
        assert_eq!(sanitize_asset_name("   "), "texture");
        assert_eq!(sanitize_asset_name(".../..\\"), "texture");

        for unsafe_input in [
            "../escape",
            "my \"quoted\" crate",
            "crate\nimport os",
            "crate\r\n'injection'",
            "a:b*c?<d>|e\\f/g",
            "",
        ] {
            let s = sanitize_asset_name(unsafe_input);
            assert!(!s.is_empty());
            assert!(s
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-'));
            assert!(!s.contains(".."));
        }
    }

    #[test]
    fn godot_tres_sanitizes_tex_res_prefix_while_preserving_valid_paths() {
        let maps = sample_maps();
        let params = ChannelParams::default();

        let tres_ok = generate_godot_tres(
            "rust_crate",
            &maps,
            &params,
            ImageExportFormat::Png,
            false,
            "res://textures/",
        );
        assert!(tres_ok.contains("path=\"res://textures/rust_crate_diffuse.png\""));

        let tres_unsafe = generate_godot_tres(
            "rust_crate",
            &maps,
            &params,
            ImageExportFormat::Png,
            false,
            "res://textures/\n\"evil\";\r\\",
        );
        assert!(!tres_unsafe.contains(';'));
        for line in tres_unsafe.lines() {
            if line.starts_with("[ext_resource") {
                assert_eq!(line.matches('"').count() % 2, 0, "Malformed line: {line}");
            }
        }
        assert!(tres_unsafe.contains("path=\"res://textures/evil/rust_crate_diffuse.png\""));
    }

    #[test]
    fn image_export_format_round_trips_with_export_format_and_serde() {
        for fmt in [ExportFormat::Png, ExportFormat::Jpg, ExportFormat::Bmp] {
            let img_fmt: ImageExportFormat = fmt.into();
            let back: ExportFormat = img_fmt.into();
            assert_eq!(back, fmt);

            let json = serde_json::to_string(&img_fmt).expect("serialize");
            let de: ImageExportFormat = serde_json::from_str(&json).expect("deserialize");
            assert_eq!(de, img_fmt);
        }
    }

    #[test]
    fn export_glb_validates_and_truncates_non_multiple_of_3_indices() {
        let maps = sample_maps();
        let dir = tempfile::tempdir().unwrap();

        // Fewer than 3 indices must return Err
        let mut short_mesh = two_test_meshes()[0].clone();
        short_mesh.indices = vec![0, 1];
        assert!(export_glb(&dir.path().join("short.glb"), &[short_mesh], &maps, true).is_err());

        // 5 indices -> truncates trailing 2 indices so glTF accessor has count 3
        let mut mesh_5 = two_test_meshes()[0].clone();
        mesh_5.indices = vec![0, 1, 2, 0, 1];
        let out = dir.path().join("trunc.glb");
        export_glb(&out, &[mesh_5], &maps, true).expect("export_glb truncates trailing indices");

        let bytes = fs::read(&out).unwrap();
        let (doc, _, _) = gltf::import_slice(&bytes).unwrap();
        let prim = doc.meshes().next().unwrap().primitives().next().unwrap();
        let idx_acc = prim.indices().unwrap();
        assert_eq!(idx_acc.count(), 3);
        assert_eq!(idx_acc.count() % 3, 0);
    }

    #[test]
    fn godot_material_settings_emit_expected_tres_properties_and_load_steps() {
        use crate::types::GodotMaterialSettings;

        let params = ChannelParams::default();
        let mask = ChannelMask::all();

        let opts = ExportOptions {
            godot: GodotMaterialSettings {
                use_packed_orm: false,
                cull_mode: GodotCullMode::Disabled,
                shading_mode: GodotShadingMode::PerVertex,
                transparency: GodotTransparency::AlphaScissor,
                alpha_scissor_threshold: 0.42,
                diffuse_mode: GodotDiffuseMode::Toon,
                specular_mode: GodotSpecularMode::Toon,
                texture_filter_override: Some(GodotTextureFilter::NearestMipmapAniso),
                texture_repeat: false,
                uv1_scale: [2.0, 3.0],
                uv1_triplanar: true,
                uv1_world_triplanar: true,
                heightmap_enabled: true,
                heightmap_scale: 6.5,
                heightmap_deep_parallax: true,
                ao_light_affect: 0.75,
                metallic_specular: 0.85,
                vertex_color_use_as_albedo: true,
                disable_fog: true,
                disable_ambient_light: true,
                ..GodotMaterialSettings::default()
            },
            ..ExportOptions::default()
        };

        let tres = generate_godot_tres_with_mask(
            "foliage_brick",
            &params,
            ImageExportFormat::Png,
            false,
            "res://mats",
            &mask,
            &opts,
        );

        // 7 separate ext_resources (diffuse, metallic, roughness, ao, normal, height, emission) -> load_steps=8
        assert!(tres.starts_with("[gd_resource type=\"StandardMaterial3D\" load_steps=8 format=3]"));
        assert!(!tres.contains("_orm.png"));
        assert!(tres.contains("foliage_brick_metallic.png"));
        assert!(tres.contains("foliage_brick_roughness.png"));
        assert!(tres.contains("foliage_brick_ao.png"));
        assert!(tres.contains("foliage_brick_height.png"));
        assert!(tres.contains("transparency = 2\n"));
        assert!(tres.contains("alpha_scissor_threshold = 0.42\n"));
        assert!(tres.contains("cull_mode = 2\n"));
        assert!(tres.contains("shading_mode = 2\n"));
        assert!(tres.contains("diffuse_mode = 3\n"));
        assert!(tres.contains("specular_mode = 1\n"));
        assert!(tres.contains("vertex_color_use_as_albedo = true\n"));
        assert!(tres.contains("disable_fog = true\n"));
        assert!(tres.contains("disable_ambient_light = true\n"));
        assert!(tres.contains("metallic_specular = 0.85\n"));
        assert!(tres.contains("ao_light_affect = 0.75\n"));
        assert!(tres.contains("heightmap_enabled = true\n"));
        assert!(tres.contains("heightmap_scale = 6.50\n"));
        assert!(tres.contains("heightmap_deep_parallax = true\n"));
        assert!(tres.contains("uv1_scale = Vector3(2.00, 3.00, 1.00)\n"));
        assert!(tres.contains("uv1_triplanar = true\n"));
        assert!(tres.contains("uv1_world_triplanar = true\n"));
        assert!(tres.contains("texture_filter = 4\n"));
        assert!(tres.contains("texture_repeat = false\n"));
    }

    #[test]
    fn godot_tres_res_root_and_relative_paths_and_unit_scales() {
        let mut params = ChannelParams::default();
        params.normal_strength = 3.25;
        params.emission_strength = 2.5;

        // 1. "res://" root must keep double slash (never "res:/crate_diffuse.png")
        let res_root = generate_godot_tres_with_mask(
            "crate",
            &params,
            ImageExportFormat::Png,
            false,
            "res://",
            &ChannelMask::all(),
            &ExportOptions::default(),
        );
        assert!(res_root.contains("path=\"res://crate_diffuse.png\""));
        assert!(!res_root.contains("path=\"res:/crate"));
        assert!(res_root.contains("roughness = 1.0\n"));
        assert!(res_root.contains("normal_scale = 1.00\n"));
        assert!(res_root.contains("emission_energy_multiplier = 1.00\n"));

        // 2. Empty prefix emits clean sibling relative paths
        let rel = generate_godot_tres_with_mask(
            "crate",
            &params,
            ImageExportFormat::Png,
            true,
            "",
            &ChannelMask::all(),
            &ExportOptions::default(),
        );
        assert!(rel.contains("path=\"crate_diffuse.png\""));
        assert!(rel.contains("path=\"crate_orm.png\""));
        assert!(rel.contains("path=\"crate_normal.png\""));

        // 3. Godot project root auto-detection
        let tmp = tempfile::tempdir().unwrap();
        let outside = tmp.path().join("loose_export");
        fs::create_dir_all(&outside).unwrap();
        assert_eq!(detect_godot_res_prefix(&outside), None);
        assert_eq!(resolve_godot_export_prefix(&outside, "res://textures", true), "");
        assert_eq!(
            resolve_godot_export_prefix(&outside, "res://textures", false),
            "res://textures"
        );

        let proj_root = tmp.path().join("godot_proj");
        let nested = proj_root.join("assets").join("materials").join("crate");
        fs::create_dir_all(&nested).unwrap();
        fs::write(proj_root.join("project.godot"), "[application]\n").unwrap();
        assert_eq!(
            detect_godot_res_prefix(&proj_root),
            Some("res://".to_string())
        );
        assert_eq!(
            detect_godot_res_prefix(&nested),
            Some("res://assets/materials/crate".to_string())
        );
        assert_eq!(
            resolve_godot_export_prefix(&nested, "res://textures", true),
            "res://assets/materials/crate"
        );
    }

    #[test]
    fn detect_and_load_companion_maps_finds_sibling_pbr_maps() {
        let dir = tempfile::tempdir().unwrap();
        let px = ImageBuffer::<Rgba<u8>, Vec<u8>>::from_raw(4, 4, vec![128u8; 4 * 4 * 4]).unwrap();
        let base_path = dir.path().join("brick_diffuse.png");
        let normal_path = dir.path().join("brick_normal.png");
        let height_path = dir.path().join("brick_height.tga");
        let rough_path = dir.path().join("brick_roughness.png");
        px.save_with_format(&base_path, ImageFormat::Png).unwrap();
        px.save_with_format(&normal_path, ImageFormat::Png).unwrap();
        px.save_with_format(&height_path, ImageFormat::Tga).unwrap();
        px.save_with_format(&rough_path, ImageFormat::Png).unwrap();

        let detected = detect_companion_maps(&base_path);
        assert_eq!(detected.normal.as_deref(), Some(normal_path.as_path()));
        assert_eq!(detected.height.as_deref(), Some(height_path.as_path()));
        assert_eq!(detected.roughness.as_deref(), Some(rough_path.as_path()));
        assert!(detected.orm.is_none());
        assert_eq!(detected.count(), 3);

        let (ov, loaded) = load_companion_overrides(&detected, 4, 4).unwrap();
        assert_eq!(loaded, 3);
        assert!(ov.height.is_some());
        assert!(ov.normal.is_some());
        assert!(ov.orm.is_some());
        assert!(ov.emission.is_none());
    }

    #[test]
    fn cli_headless_export_and_batch_convert_work() {
        let dir = tempfile::tempdir().unwrap();
        // Plain GUI args return None
        assert!(try_run_cli_from_args(&["pbrbuddy".to_string()]).is_none());
        assert!(try_run_cli_from_args(&["pbrbuddy".to_string(), "foo.pbrb".to_string()]).is_none());

        // --help returns Ok
        let help = try_run_cli_from_args(&["pbrbuddy".to_string(), "--help".to_string()])
            .unwrap()
            .unwrap();
        assert!(help.contains("--export"));
        assert!(help.contains("--batch-convert"));

        // Save a project and run --export --format tga --godot
        let crate_rgba = generate_sample_crate_texture(16, 16);
        let stack = crate::types::LayerStack::new_with_base(16, 16, "base.png", crate_rgba);
        let proj = crate::project::PbrProject::new("cli_crate", 16, 16, stack);
        let pbrb_path = dir.path().join("cli_crate.pbrb");
        crate::project::save_project(&pbrb_path, &proj).unwrap();

        let out_dir = dir.path().join("out");
        let msg = try_run_cli_from_args(&[
            "pbrbuddy".to_string(),
            "--export".to_string(),
            pbrb_path.to_string_lossy().into_owned(),
            "--out".to_string(),
            out_dir.to_string_lossy().into_owned(),
            "--format".to_string(),
            "tga".to_string(),
            "--godot".to_string(),
        ])
        .unwrap()
        .unwrap();
        assert!(msg.contains("cli_crate"));
        assert!(out_dir.join("cli_crate_diffuse.tga").is_file());
        assert!(out_dir.join("cli_crate.tres").is_file());

        // Built-in presets now have 12 entries
        assert_eq!(crate::presets::builtin_material_presets().len(), 12);
    }
}
