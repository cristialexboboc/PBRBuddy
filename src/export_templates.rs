use crate::types::{ChannelMask, ChannelPackSource, ChannelPackTemplate, ChannelSlotSpec, PbrMaps};

/// Built-in channel packing templates for common game engines and workflows.
pub fn builtin_channel_pack_templates() -> Vec<ChannelPackTemplate> {
    let slot = |source: ChannelPackSource| ChannelSlotSpec {
        source,
        invert: false,
    };
    vec![
        ChannelPackTemplate {
            name: "ORM (AO / Rough / Metal)".to_string(),
            suffix: "_orm".to_string(),
            slots: [
                slot(ChannelPackSource::Ao),
                slot(ChannelPackSource::Roughness),
                slot(ChannelPackSource::Metallic),
                slot(ChannelPackSource::One),
            ],
            use_alpha: false,
        },
        ChannelPackTemplate {
            name: "Unity URP Mask Map".to_string(),
            suffix: "_maskmap".to_string(),
            slots: [
                slot(ChannelPackSource::Metallic),
                slot(ChannelPackSource::Ao),
                slot(ChannelPackSource::Height),
                slot(ChannelPackSource::Smoothness),
            ],
            use_alpha: true,
        },
        ChannelPackTemplate {
            name: "Unreal Engine (AO / R / M)".to_string(),
            suffix: "_aorm".to_string(),
            slots: [
                slot(ChannelPackSource::Ao),
                slot(ChannelPackSource::Roughness),
                slot(ChannelPackSource::Metallic),
                slot(ChannelPackSource::One),
            ],
            use_alpha: false,
        },
        ChannelPackTemplate {
            name: "RMA (Rough / Metal / AO)".to_string(),
            suffix: "_rma".to_string(),
            slots: [
                slot(ChannelPackSource::Roughness),
                slot(ChannelPackSource::Metallic),
                slot(ChannelPackSource::Ao),
                slot(ChannelPackSource::One),
            ],
            use_alpha: false,
        },
    ]
}

/// Sanitize a channel-pack filename suffix, stripping path separators and unsafe characters
/// and falling back to `"_packed"` when empty or invalid.
pub fn sanitize_template_suffix(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for c in raw.chars() {
        if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
            out.push(c);
        }
    }
    if out.is_empty() || !out.chars().any(|c| c.is_ascii_alphanumeric()) {
        "_packed".to_string()
    } else {
        out
    }
}

#[inline]
fn sanitize_unit(opt: Option<f32>, default: f32) -> f32 {
    match opt {
        Some(v) if v.is_finite() => v.clamp(0.0, 1.0),
        _ => default,
    }
}

/// Pack `PbrMaps` channels into an RGBA8 byte buffer according to `tpl` and `mask`.
///
/// Disabled channels in `mask` fall back to neutral PBR defaults (`ao = 1.0`,
/// `roughness = 0.5`, `smoothness = 0.5`, `metallic = 0.0`, `height = 0.5`,
/// `diffuse_alpha = 1.0`). When `tpl.use_alpha` is `false`, the output alpha
/// channel is forced to `255`.
pub fn pack_channels_with_template(
    maps: &PbrMaps,
    mask: &ChannelMask,
    tpl: &ChannelPackTemplate,
) -> Vec<u8> {
    let count = (maps.width as usize).saturating_mul(maps.height as usize);
    let mut out = vec![0u8; count * 4];
    for (i, px) in out.chunks_exact_mut(4).enumerate() {
        let active_channels = if tpl.use_alpha { 4 } else { 3 };
        for (c, out_byte) in px.iter_mut().enumerate().take(active_channels) {
            let slot = tpl.slots[c];
            let raw = match slot.source {
                ChannelPackSource::One => 1.0,
                ChannelPackSource::Zero => 0.0,
                ChannelPackSource::Ao => {
                    if mask.ao {
                        sanitize_unit(maps.ao.get(i).copied(), 1.0)
                    } else {
                        1.0
                    }
                }
                ChannelPackSource::Roughness => {
                    if mask.roughness {
                        sanitize_unit(maps.roughness.get(i).copied(), 0.5)
                    } else {
                        0.5
                    }
                }
                ChannelPackSource::Smoothness => {
                    let r = if mask.roughness {
                        sanitize_unit(maps.roughness.get(i).copied(), 0.5)
                    } else {
                        0.5
                    };
                    1.0 - r
                }
                ChannelPackSource::Metallic => {
                    if mask.metallic {
                        sanitize_unit(maps.metallic.get(i).copied(), 0.0)
                    } else {
                        0.0
                    }
                }
                ChannelPackSource::Height => {
                    if mask.height {
                        sanitize_unit(maps.height_map.get(i).copied(), 0.5)
                    } else {
                        0.5
                    }
                }
                ChannelPackSource::DiffuseAlpha => {
                    if mask.diffuse {
                        maps.diffuse
                            .get(i * 4 + 3)
                            .map(|&a| a as f32 / 255.0)
                            .unwrap_or(1.0)
                    } else {
                        1.0
                    }
                }
            };
            let val = if slot.invert { 1.0 - raw } else { raw }.clamp(0.0, 1.0);
            *out_byte = (val * 255.0).round() as u8;
        }
        if !tpl.use_alpha {
            px[3] = 255;
        }
    }
    out
}
