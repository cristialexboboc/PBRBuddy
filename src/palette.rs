use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::io::Cursor;
use std::path::Path;

use image::RgbaImage;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PaletteSource {
    BuiltInDefault,
    BuiltInAseprite,
    BuiltInCurated,
    Custom,
    Imported,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ColorPalette {
    pub id: String,
    pub name: String,
    pub tags: Vec<String>,
    pub colors: Vec<[u8; 3]>,
    pub source: PaletteSource,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct PaletteLibrary {
    pub palettes: Vec<ColorPalette>,
    pub active_palette_id: String,
}

pub const MS_PAINT_28_COLORS: [[u8; 3]; 28] = [
    [0, 0, 0],
    [128, 128, 128],
    [128, 0, 0],
    [128, 128, 0],
    [0, 128, 0],
    [0, 128, 128],
    [0, 0, 128],
    [128, 0, 128],
    [128, 128, 64],
    [0, 64, 64],
    [0, 128, 255],
    [0, 64, 128],
    [64, 0, 255],
    [128, 64, 0],
    [255, 255, 255],
    [192, 192, 192],
    [255, 0, 0],
    [255, 255, 0],
    [0, 255, 0],
    [0, 255, 255],
    [0, 0, 255],
    [255, 0, 255],
    [255, 255, 128],
    [0, 255, 128],
    [128, 255, 255],
    [128, 128, 255],
    [255, 0, 128],
    [255, 128, 64],
];

const fn hex_rgb(hex: u32) -> [u8; 3] {
    [
        ((hex >> 16) & 0xFF) as u8,
        ((hex >> 8) & 0xFF) as u8,
        (hex & 0xFF) as u8,
    ]
}

fn pal(
    id: &str,
    name: &str,
    tags: &[&str],
    colors: &[[u8; 3]],
    source: PaletteSource,
) -> ColorPalette {
    ColorPalette {
        id: id.to_string(),
        name: name.to_string(),
        tags: normalize_tags(tags.iter().copied()),
        colors: colors.to_vec(),
        source,
    }
}

fn lerp_u8(a: u8, b: u8, t: f32) -> u8 {
    let t = t.clamp(0.0, 1.0);
    (a as f32 + (b as f32 - a as f32) * t)
        .round()
        .clamp(0.0, 255.0) as u8
}

fn ramp_3stop(shadow: u32, mid: u32, highlight: u32, steps: usize) -> Vec<[u8; 3]> {
    if steps == 0 {
        return Vec::new();
    }
    if steps == 1 {
        return vec![hex_rgb(mid)];
    }
    let s = hex_rgb(shadow);
    let m = hex_rgb(mid);
    let h = hex_rgb(highlight);
    let denom = (steps - 1) as f32;
    let mut out = Vec::with_capacity(steps);
    for i in 0..steps {
        let t = i as f32 / denom;
        let rgb = if t <= 0.5 {
            let u = t * 2.0;
            [
                lerp_u8(s[0], m[0], u),
                lerp_u8(s[1], m[1], u),
                lerp_u8(s[2], m[2], u),
            ]
        } else {
            let u = (t - 0.5) * 2.0;
            [
                lerp_u8(m[0], h[0], u),
                lerp_u8(m[1], h[1], u),
                lerp_u8(m[2], h[2], u),
            ]
        };
        out.push(rgb);
    }
    out
}

fn build_ramps(ramps: &[(u32, u32, u32)], steps_per_ramp: usize) -> Vec<[u8; 3]> {
    let mut out = Vec::with_capacity(ramps.len() * steps_per_ramp);
    for &(s, m, h) in ramps {
        out.extend(ramp_3stop(s, m, h, steps_per_ramp));
    }
    out
}

fn build_ega_64() -> Vec<[u8; 3]> {
    const LEVELS: [u8; 4] = [0x00, 0x55, 0xAA, 0xFF];
    let mut out = Vec::with_capacity(64);
    for &r in &LEVELS {
        for &g in &LEVELS {
            for &b in &LEVELS {
                out.push([r, g, b]);
            }
        }
    }
    out
}

pub fn normalize_tag(tag: &str) -> String {
    tag.trim().to_ascii_lowercase()
}

pub fn normalize_tags<'a, I>(tags: I) -> Vec<String>
where
    I: IntoIterator<Item = &'a str>,
{
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for raw in tags {
        let norm = normalize_tag(raw);
        if !norm.is_empty() && seen.insert(norm.clone()) {
            out.push(norm);
        }
    }
    out
}

fn slugify_name(name: &str) -> String {
    let mut slug = String::new();
    let mut prev_dash = false;
    for ch in name.trim().to_ascii_lowercase().chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch);
            prev_dash = false;
        } else if !prev_dash && !slug.is_empty() {
            slug.push('-');
            prev_dash = true;
        }
    }
    while slug.ends_with('-') {
        slug.pop();
    }
    if slug.is_empty() {
        "palette".to_string()
    } else {
        slug
    }
}

fn make_unique_id(existing: &[ColorPalette], base_name: &str) -> String {
    let base = slugify_name(base_name);
    if !existing.iter().any(|p| p.id == base) {
        return base;
    }
    let mut n = 2usize;
    loop {
        let candidate = format!("{base}-{n}");
        if !existing.iter().any(|p| p.id == candidate) {
            return candidate;
        }
        n += 1;
    }
}

fn builtin_palettes() -> Vec<ColorPalette> {
    let mut list = Vec::with_capacity(61);

    // 1. Active Default: MS Paint (Classic 28)
    list.push(pal(
        "ms-paint-28",
        "MS Paint (Classic 28)",
        &["retro", "bold", "classic", "ms-paint"],
        &MS_PAINT_28_COLORS,
        PaletteSource::BuiltInDefault,
    ));

    // 2. Aseprite Bundled Palettes (20 canonical + HL1 Industrial + PS1 Warm)
    list.push(pal(
        "db16",
        "DB16",
        &["retro", "pixel-art", "aseprite", "warm"],
        &[
            hex_rgb(0x140c1c), hex_rgb(0x442434), hex_rgb(0x30346d), hex_rgb(0x4e4a4e),
            hex_rgb(0x854c30), hex_rgb(0x346524), hex_rgb(0xd04648), hex_rgb(0x757161),
            hex_rgb(0x597dce), hex_rgb(0xd27d2c), hex_rgb(0x8595a1), hex_rgb(0x6daa2c),
            hex_rgb(0xd2aa99), hex_rgb(0x6dc2ca), hex_rgb(0xdad45e), hex_rgb(0xdeeed6),
        ],
        PaletteSource::BuiltInAseprite,
    ));

    list.push(pal(
        "db32",
        "DB32",
        &["retro", "pixel-art", "aseprite", "32-color"],
        &[
            hex_rgb(0x000000), hex_rgb(0x222034), hex_rgb(0x45283c), hex_rgb(0x663931),
            hex_rgb(0x8f563b), hex_rgb(0xdf7126), hex_rgb(0xd9a066), hex_rgb(0xeec39a),
            hex_rgb(0xfbf236), hex_rgb(0x99e550), hex_rgb(0x6abe30), hex_rgb(0x37946e),
            hex_rgb(0x4b692f), hex_rgb(0x524b24), hex_rgb(0x323c39), hex_rgb(0x3f3f74),
            hex_rgb(0x306082), hex_rgb(0x5b6ee1), hex_rgb(0x639bff), hex_rgb(0x5fcde4),
            hex_rgb(0xcbdbfc), hex_rgb(0xffffff), hex_rgb(0x9badb7), hex_rgb(0x847e87),
            hex_rgb(0x696a6a), hex_rgb(0x595652), hex_rgb(0x76428a), hex_rgb(0xac3232),
            hex_rgb(0xd95763), hex_rgb(0xd77bba), hex_rgb(0x8f974a), hex_rgb(0x8a6f30),
        ],
        PaletteSource::BuiltInAseprite,
    ));

    list.push(pal(
        "pico-8",
        "PICO-8",
        &["retro", "bold", "pixel-art", "aseprite"],
        &[
            hex_rgb(0x000000), hex_rgb(0x1d2b53), hex_rgb(0x7e2553), hex_rgb(0x008751),
            hex_rgb(0xab5236), hex_rgb(0x5f574f), hex_rgb(0xc2c3c7), hex_rgb(0xfff1e8),
            hex_rgb(0xff004d), hex_rgb(0xffa300), hex_rgb(0xffec27), hex_rgb(0x00e436),
            hex_rgb(0x29adff), hex_rgb(0x83769c), hex_rgb(0xff77a8), hex_rgb(0xffccaa),
        ],
        PaletteSource::BuiltInAseprite,
    ));

    list.push(pal(
        "arne16",
        "Arne16",
        &["retro", "bold", "aseprite"],
        &[
            hex_rgb(0x000000), hex_rgb(0x9d9d9d), hex_rgb(0xffffff), hex_rgb(0xbe2633),
            hex_rgb(0xe06f8b), hex_rgb(0x493c2b), hex_rgb(0xa46422), hex_rgb(0xeb8931),
            hex_rgb(0xf7e26b), hex_rgb(0x2f484e), hex_rgb(0x44891a), hex_rgb(0xa3ce27),
            hex_rgb(0x1b2632), hex_rgb(0x005784), hex_rgb(0x31a2f2), hex_rgb(0xb2dcef),
        ],
        PaletteSource::BuiltInAseprite,
    ));

    list.push(pal(
        "arne32",
        "Arne32",
        &["retro", "aseprite", "32-color"],
        &[
            hex_rgb(0x000000), hex_rgb(0x2b2b2b), hex_rgb(0x5f5f5f), hex_rgb(0x9d9d9d),
            hex_rgb(0xd4d4d4), hex_rgb(0xffffff), hex_rgb(0xbe2633), hex_rgb(0xe06f8b),
            hex_rgb(0x7b2e26), hex_rgb(0x493c2b), hex_rgb(0xa46422), hex_rgb(0xeb8931),
            hex_rgb(0xf7e26b), hex_rgb(0xf6b69b), hex_rgb(0x2f484e), hex_rgb(0x44891a),
            hex_rgb(0xa3ce27), hex_rgb(0xc4ef78), hex_rgb(0x1b2632), hex_rgb(0x005784),
            hex_rgb(0x31a2f2), hex_rgb(0xb2dcef), hex_rgb(0x3b2059), hex_rgb(0x76389e),
            hex_rgb(0xb668d4), hex_rgb(0x40312d), hex_rgb(0x83523c), hex_rgb(0xc88a55),
            hex_rgb(0x1f3b28), hex_rgb(0x2e6e48), hex_rgb(0x46b88e), hex_rgb(0x161626),
        ],
        PaletteSource::BuiltInAseprite,
    ));

    list.push(pal(
        "endesga-32",
        "Endesga 32",
        &["modern", "bold", "aseprite", "32-color"],
        &[
            hex_rgb(0xbe4a2f), hex_rgb(0xd77643), hex_rgb(0xead4aa), hex_rgb(0xe4a672),
            hex_rgb(0xb86f50), hex_rgb(0x733e39), hex_rgb(0x3e2731), hex_rgb(0xa22633),
            hex_rgb(0xe43b44), hex_rgb(0xf77622), hex_rgb(0xfeae34), hex_rgb(0xfee761),
            hex_rgb(0x63c74d), hex_rgb(0x3e8948), hex_rgb(0x265c42), hex_rgb(0x193c3e),
            hex_rgb(0x124e89), hex_rgb(0x0099db), hex_rgb(0x2ce8f5), hex_rgb(0xffffff),
            hex_rgb(0xc0cbdc), hex_rgb(0x8b9bb4), hex_rgb(0x5a6988), hex_rgb(0x3a4466),
            hex_rgb(0x262b44), hex_rgb(0x181425), hex_rgb(0xff0044), hex_rgb(0x68386c),
            hex_rgb(0xb55088), hex_rgb(0xf6757a), hex_rgb(0xe8b796), hex_rgb(0xc28569),
        ],
        PaletteSource::BuiltInAseprite,
    ));

    list.push(pal(
        "endesga-64",
        "Endesga 64",
        &["modern", "aseprite", "64-color"],
        &[
            hex_rgb(0xff0040), hex_rgb(0x131313), hex_rgb(0x1b1b1b), hex_rgb(0x272727),
            hex_rgb(0x3d3d3d), hex_rgb(0x5d5d5d), hex_rgb(0x858585), hex_rgb(0xb4b4b4),
            hex_rgb(0xffffff), hex_rgb(0xc7cfdd), hex_rgb(0x92a1b9), hex_rgb(0x657392),
            hex_rgb(0x424c6e), hex_rgb(0x2a2f4e), hex_rgb(0x1a1932), hex_rgb(0x0e071b),
            hex_rgb(0x1c121c), hex_rgb(0x391f21), hex_rgb(0x5d2c28), hex_rgb(0x8a4836),
            hex_rgb(0xbf6f4a), hex_rgb(0xe69c69), hex_rgb(0xf6ca9f), hex_rgb(0xf9e6cf),
            hex_rgb(0xedab50), hex_rgb(0xe07438), hex_rgb(0xc64524), hex_rgb(0x8e251d),
            hex_rgb(0xff5000), hex_rgb(0xed7614), hex_rgb(0xffa214), hex_rgb(0xffc825),
            hex_rgb(0xffeb57), hex_rgb(0xd3fc7e), hex_rgb(0x99e65f), hex_rgb(0x5ac54f),
            hex_rgb(0x33984b), hex_rgb(0x1e6f50), hex_rgb(0x134c4c), hex_rgb(0x0c2e44),
            hex_rgb(0x00396d), hex_rgb(0x0069aa), hex_rgb(0x0098dc), hex_rgb(0x00cdf9),
            hex_rgb(0x0cf1ff), hex_rgb(0x94fdff), hex_rgb(0xfdd2ed), hex_rgb(0xf389f5),
            hex_rgb(0xdb3ffd), hex_rgb(0x7a09fa), hex_rgb(0x3003d9), hex_rgb(0x0c0293),
            hex_rgb(0x03193f), hex_rgb(0x3b1443), hex_rgb(0x622461), hex_rgb(0x93388f),
            hex_rgb(0xca52c9), hex_rgb(0xc85086), hex_rgb(0xf68187), hex_rgb(0xf5555d),
            hex_rgb(0xea323c), hex_rgb(0xc42430), hex_rgb(0x891e2b), hex_rgb(0x571c27),
        ],
        PaletteSource::BuiltInAseprite,
    ));

    list.push(pal(
        "aap-64",
        "AAP-64",
        &["modern", "pixel-art", "aseprite", "64-color"],
        &[
            hex_rgb(0x060608), hex_rgb(0x141013), hex_rgb(0x3b1725), hex_rgb(0x73172d),
            hex_rgb(0xb4202a), hex_rgb(0xdf3e23), hex_rgb(0xfa6a0a), hex_rgb(0xf9a31b),
            hex_rgb(0xffd541), hex_rgb(0xfffc40), hex_rgb(0xd6f264), hex_rgb(0x9cdb43),
            hex_rgb(0x59c135), hex_rgb(0x14a02e), hex_rgb(0x1a7a3e), hex_rgb(0x24523b),
            hex_rgb(0x122020), hex_rgb(0x143464), hex_rgb(0x285cc4), hex_rgb(0x249fde),
            hex_rgb(0x20d6c7), hex_rgb(0xa6fcdb), hex_rgb(0xffffff), hex_rgb(0xfef3c0),
            hex_rgb(0xfad6b8), hex_rgb(0xf5a097), hex_rgb(0xe86a73), hex_rgb(0xbc4a9b),
            hex_rgb(0x793a80), hex_rgb(0x403353), hex_rgb(0x242234), hex_rgb(0x221c1a),
            hex_rgb(0x322b28), hex_rgb(0x71413b), hex_rgb(0xbb7547), hex_rgb(0xdba463),
            hex_rgb(0xf4d29c), hex_rgb(0xdae0ea), hex_rgb(0xb3b9d1), hex_rgb(0x8b93af),
            hex_rgb(0x6d758d), hex_rgb(0x4a5462), hex_rgb(0x333941), hex_rgb(0x422433),
            hex_rgb(0x5b3138), hex_rgb(0x8e5252), hex_rgb(0xba756a), hex_rgb(0xe9b5a3),
            hex_rgb(0xe3e6ff), hex_rgb(0xb9bffb), hex_rgb(0x849be4), hex_rgb(0x588dbe),
            hex_rgb(0x477d85), hex_rgb(0x23674e), hex_rgb(0x328464), hex_rgb(0x5daf8d),
            hex_rgb(0x92dcba), hex_rgb(0xcdf7e2), hex_rgb(0xe4d2aa), hex_rgb(0xc7b08b),
            hex_rgb(0xa08662), hex_rgb(0x796755), hex_rgb(0x5a4e44), hex_rgb(0x423934),
        ],
        PaletteSource::BuiltInAseprite,
    ));

    list.push(pal(
        "sweetie-16",
        "Sweetie 16",
        &["retro", "bold", "pastel", "aseprite"],
        &[
            hex_rgb(0x1a1c2c), hex_rgb(0x5d275d), hex_rgb(0xb13e53), hex_rgb(0xef7d57),
            hex_rgb(0xffcd75), hex_rgb(0xa7f070), hex_rgb(0x38b764), hex_rgb(0x257179),
            hex_rgb(0x29366f), hex_rgb(0x3b5dc9), hex_rgb(0x41a6f6), hex_rgb(0x73eff7),
            hex_rgb(0xf4f4f4), hex_rgb(0x94b0c2), hex_rgb(0x566c86), hex_rgb(0x333c57),
        ],
        PaletteSource::BuiltInAseprite,
    ));

    list.push(pal(
        "resurrect-64",
        "Resurrect 64",
        &["modern", "bold", "aseprite", "64-color"],
        &[
            hex_rgb(0x2e222f), hex_rgb(0x3e3546), hex_rgb(0x625565), hex_rgb(0x966c6c),
            hex_rgb(0xab947a), hex_rgb(0x694f62), hex_rgb(0x7f708a), hex_rgb(0x9babb2),
            hex_rgb(0xc7dcd0), hex_rgb(0xffffff), hex_rgb(0x6e2727), hex_rgb(0xb33831),
            hex_rgb(0xea4f36), hex_rgb(0xf57d4a), hex_rgb(0xae2334), hex_rgb(0xe83b3b),
            hex_rgb(0xfb6b1d), hex_rgb(0xf79617), hex_rgb(0xf9c22b), hex_rgb(0x7a3045),
            hex_rgb(0x9e4539), hex_rgb(0xcd683d), hex_rgb(0xe6904e), hex_rgb(0xfbb954),
            hex_rgb(0x4c3e24), hex_rgb(0x676633), hex_rgb(0xa2a947), hex_rgb(0xd5e04b),
            hex_rgb(0xfbff86), hex_rgb(0x165a4c), hex_rgb(0x239063), hex_rgb(0x1ebc73),
            hex_rgb(0x91db69), hex_rgb(0xcddf6c), hex_rgb(0x313638), hex_rgb(0x374e4a),
            hex_rgb(0x547e64), hex_rgb(0x92a984), hex_rgb(0xb2ba90), hex_rgb(0x0b5e65),
            hex_rgb(0x0b8a8f), hex_rgb(0x0eaf9b), hex_rgb(0x30e1b9), hex_rgb(0x8ff8e2),
            hex_rgb(0x323353), hex_rgb(0x484a77), hex_rgb(0x4d65b4), hex_rgb(0x4d9be6),
            hex_rgb(0x8fd3ff), hex_rgb(0x45293f), hex_rgb(0x6b3e75), hex_rgb(0x905ea9),
            hex_rgb(0xa884f3), hex_rgb(0xeaaded), hex_rgb(0x753c54), hex_rgb(0xa24b6f),
            hex_rgb(0xcf657f), hex_rgb(0xed8099), hex_rgb(0x831c5d), hex_rgb(0xc32454),
            hex_rgb(0xf04f78), hex_rgb(0xf68181), hex_rgb(0xfca790), hex_rgb(0xfddbc5),
        ],
        PaletteSource::BuiltInAseprite,
    ));

    list.push(pal(
        "commodore-64",
        "Commodore 64",
        &["retro", "muted", "aseprite"],
        &[
            hex_rgb(0x000000), hex_rgb(0xffffff), hex_rgb(0x813338), hex_rgb(0x75cec8),
            hex_rgb(0x8e3c97), hex_rgb(0x56ac4d), hex_rgb(0x2e2c9b), hex_rgb(0xedf171),
            hex_rgb(0x8e5029), hex_rgb(0x553800), hex_rgb(0xc46c71), hex_rgb(0x4a4a4a),
            hex_rgb(0x7b7b7b), hex_rgb(0xa9ff9f), hex_rgb(0x706deb), hex_rgb(0xb2b2b2),
        ],
        PaletteSource::BuiltInAseprite,
    ));

    list.push(pal(
        "gameboy",
        "GameBoy",
        &["retro", "warm", "earth", "aseprite"],
        &[
            [15, 56, 15],
            [48, 98, 48],
            [139, 172, 15],
            [155, 188, 15],
        ],
        PaletteSource::BuiltInAseprite,
    ));

    list.push(pal(
        "gameboy-pocket",
        "GameBoy Pocket",
        &["retro", "grayscale", "aseprite"],
        &[
            [28, 28, 28],
            [96, 96, 96],
            [170, 170, 170],
            [238, 238, 238],
        ],
        PaletteSource::BuiltInAseprite,
    ));

    list.push(pal(
        "nes",
        "NES",
        &["retro", "bold", "aseprite"],
        &[
            hex_rgb(0x7c7c7c), hex_rgb(0x0000fc), hex_rgb(0x0000bc), hex_rgb(0x4428bc),
            hex_rgb(0x940084), hex_rgb(0xa80020), hex_rgb(0xa81000), hex_rgb(0x881400),
            hex_rgb(0x503000), hex_rgb(0x007800), hex_rgb(0x006800), hex_rgb(0x005800),
            hex_rgb(0x004058), hex_rgb(0x000000),
            hex_rgb(0xbcbcbc), hex_rgb(0x0078f8), hex_rgb(0x0058f8), hex_rgb(0x6844fc),
            hex_rgb(0xd800cc), hex_rgb(0xe40058), hex_rgb(0xf83800), hex_rgb(0xe45c10),
            hex_rgb(0xac7c00), hex_rgb(0x00b800), hex_rgb(0x00a800), hex_rgb(0x00a844),
            hex_rgb(0x008888),
            hex_rgb(0xf8f8f8), hex_rgb(0x3cbcfc), hex_rgb(0x6888fc), hex_rgb(0x9878f8),
            hex_rgb(0xf878f8), hex_rgb(0xf85898), hex_rgb(0xf87858), hex_rgb(0xfca044),
            hex_rgb(0xf8b800), hex_rgb(0xb8f818), hex_rgb(0x58d854), hex_rgb(0x58f898),
            hex_rgb(0x00e8d8), hex_rgb(0x787878),
            hex_rgb(0xfcfcfc), hex_rgb(0xa4e4fc), hex_rgb(0xb8b8f8), hex_rgb(0xd8b8f8),
            hex_rgb(0xf8b8f8), hex_rgb(0xf8a4c0), hex_rgb(0xf0d0b0), hex_rgb(0xfce0a8),
            hex_rgb(0xf8d878), hex_rgb(0xd8f878), hex_rgb(0xb8f8b8), hex_rgb(0xb8f8d8),
            hex_rgb(0x00fcfc),
        ],
        PaletteSource::BuiltInAseprite,
    ));

    list.push(pal(
        "cga",
        "CGA",
        &["retro", "bold", "aseprite"],
        &[
            hex_rgb(0x000000), hex_rgb(0x0000aa), hex_rgb(0x00aa00), hex_rgb(0x00aaaa),
            hex_rgb(0xaa0000), hex_rgb(0xaa00aa), hex_rgb(0xaa5500), hex_rgb(0xaaaaaa),
            hex_rgb(0x555555), hex_rgb(0x5555ff), hex_rgb(0x55ff55), hex_rgb(0x55ffff),
            hex_rgb(0xff5555), hex_rgb(0xff55ff), hex_rgb(0xffff55), hex_rgb(0xffffff),
        ],
        PaletteSource::BuiltInAseprite,
    ));

    list.push(pal(
        "ega",
        "EGA",
        &["retro", "bold", "aseprite"],
        &[
            hex_rgb(0x000000), hex_rgb(0x0000aa), hex_rgb(0x00aa00), hex_rgb(0x00aaaa),
            hex_rgb(0xaa0000), hex_rgb(0xaa00aa), hex_rgb(0xaa5500), hex_rgb(0xaaaaaa),
            hex_rgb(0x555555), hex_rgb(0x5555ff), hex_rgb(0x55ff55), hex_rgb(0x55ffff),
            hex_rgb(0xff5555), hex_rgb(0xff55ff), hex_rgb(0xffff55), hex_rgb(0xffffff),
        ],
        PaletteSource::BuiltInAseprite,
    ));

    list.push(pal(
        "apple-ii",
        "Apple II",
        &["retro", "aseprite"],
        &[
            hex_rgb(0x000000), hex_rgb(0x722640), hex_rgb(0x40337f), hex_rgb(0xe434fe),
            hex_rgb(0x0e5940), hex_rgb(0x808080), hex_rgb(0x1b9afe), hex_rgb(0xbfb3ff),
            hex_rgb(0x404c00), hex_rgb(0xe46501), hex_rgb(0x919191), hex_rgb(0xf1a6bf),
            hex_rgb(0x1bcb01), hex_rgb(0xbfcc80), hex_rgb(0x8fe8bf), hex_rgb(0xffffff),
        ],
        PaletteSource::BuiltInAseprite,
    ));

    list.push(pal(
        "zx-spectrum",
        "ZX Spectrum",
        &["retro", "bold", "aseprite"],
        &[
            hex_rgb(0x000000), hex_rgb(0x0000d7), hex_rgb(0xd70000), hex_rgb(0xd700d7),
            hex_rgb(0x00d700), hex_rgb(0x00d7d7), hex_rgb(0xd7d700), hex_rgb(0xd7d7d7),
            hex_rgb(0x0000ff), hex_rgb(0xff0000), hex_rgb(0xff00ff), hex_rgb(0x00ff00),
            hex_rgb(0x00ffff), hex_rgb(0xffff00), hex_rgb(0xffffff),
        ],
        PaletteSource::BuiltInAseprite,
    ));

    list.push(pal(
        "solarized",
        "Solarized",
        &["modern", "cold", "aseprite"],
        &[
            hex_rgb(0x002b36), hex_rgb(0x073642), hex_rgb(0x586e75), hex_rgb(0x657b83),
            hex_rgb(0x839496), hex_rgb(0x93a1a1), hex_rgb(0xeee8d5), hex_rgb(0xfdf6e3),
            hex_rgb(0xb58900), hex_rgb(0xcb4b16), hex_rgb(0xdc322f), hex_rgb(0xd33682),
            hex_rgb(0x6c71c4), hex_rgb(0x268bd2), hex_rgb(0x2aa198), hex_rgb(0x859900),
        ],
        PaletteSource::BuiltInAseprite,
    ));

    list.push(pal(
        "nyx8",
        "NYX8",
        &["retro", "cold", "aseprite"],
        &[
            hex_rgb(0x08141e), hex_rgb(0x0f2a3f), hex_rgb(0x20394f), hex_rgb(0x4e495f),
            hex_rgb(0x816271), hex_rgb(0x997577), hex_rgb(0xc3a38a), hex_rgb(0xf6d6bd),
        ],
        PaletteSource::BuiltInAseprite,
    ));

    list.push(pal(
        "hl1-industrial",
        "HL1 Industrial",
        &["retro", "industrial", "warm"],
        &[
            [28, 30, 25], [54, 61, 48], [90, 99, 81], [140, 148, 130],
            [94, 59, 37], [139, 88, 54], [196, 122, 58], [226, 178, 107],
            [75, 41, 34], [154, 66, 43], [209, 104, 56], [230, 210, 80],
            [47, 72, 88], [77, 115, 138], [125, 180, 181], [107, 255, 154],
        ],
        PaletteSource::BuiltInAseprite,
    ));

    list.push(pal(
        "ps1-warm",
        "PS1 Warm",
        &["retro", "industrial", "warm", "32-color"],
        &[
            [18, 16, 20], [42, 36, 40], [74, 64, 62], [118, 104, 96],
            [170, 152, 138], [224, 210, 192], [68, 36, 24], [116, 60, 36],
            [172, 96, 52], [220, 148, 88], [96, 42, 34], [164, 64, 46],
            [216, 104, 64], [240, 180, 96], [44, 58, 42], [76, 100, 66],
            [122, 150, 94], [182, 202, 126], [34, 48, 66], [58, 82, 110],
            [92, 128, 164], [144, 182, 212], [86, 62, 84], [138, 98, 128],
            [194, 148, 176], [64, 196, 144], [120, 248, 168], [248, 228, 120],
            [232, 104, 104], [104, 168, 232], [248, 248, 242], [8, 8, 10],
        ],
        PaletteSource::BuiltInAseprite,
    ));

    // 3. 20 Curated Default Palettes (BuiltInCurated)
    list.push(pal(
        "ember-forge",
        "Ember Forge",
        &["warm", "bold", "industrial"],
        &[
            hex_rgb(0x160f10), hex_rgb(0x2d1a19), hex_rgb(0x4b241c), hex_rgb(0x74301f),
            hex_rgb(0xa83e21), hex_rgb(0xd85722), hex_rgb(0xf47e28), hex_rgb(0xffae38),
            hex_rgb(0xffda63), hex_rgb(0xfff3b0), hex_rgb(0x524b4a), hex_rgb(0x887f7c),
        ],
        PaletteSource::BuiltInCurated,
    ));

    list.push(pal(
        "glacier-drift",
        "Glacier Drift",
        &["cold", "modern", "muted"],
        &[
            hex_rgb(0x0f1b24), hex_rgb(0x1d3140), hex_rgb(0x2f4d61), hex_rgb(0x466d85),
            hex_rgb(0x648fa6), hex_rgb(0x88b3c7), hex_rgb(0xb0d3e0), hex_rgb(0xd5ebf2),
            hex_rgb(0xf0f8fa), hex_rgb(0x6d7f89), hex_rgb(0x9aaab3), hex_rgb(0x41565e),
        ],
        PaletteSource::BuiltInCurated,
    ));

    list.push(pal(
        "neon-arcade",
        "Neon Arcade",
        &["bold", "neon", "retro", "modern"],
        &[
            hex_rgb(0x0d0819), hex_rgb(0x1f1137), hex_rgb(0xff1e7a), hex_rgb(0xff6b2b),
            hex_rgb(0xffe600), hex_rgb(0x2aff70), hex_rgb(0x00e5ff), hex_rgb(0x2c6dff),
            hex_rgb(0x9b3dff), hex_rgb(0xff8fe6), hex_rgb(0xa8fff9), hex_rgb(0xf7f7ff),
        ],
        PaletteSource::BuiltInCurated,
    ));

    list.push(pal(
        "terracotta-clay",
        "Terracotta Clay",
        &["warm", "earth", "retro"],
        &[
            hex_rgb(0x2c1813), hex_rgb(0x4d281e), hex_rgb(0x733c29), hex_rgb(0x9c5338),
            hex_rgb(0xc26c49), hex_rgb(0xdc8b63), hex_rgb(0xeaa984), hex_rgb(0xf4cbb0),
            hex_rgb(0x665642), hex_rgb(0x8c7b60), hex_rgb(0xb5a382), hex_rgb(0xddd0b8),
        ],
        PaletteSource::BuiltInCurated,
    ));

    list.push(pal(
        "nordic-slate",
        "Nordic Slate",
        &["cold", "modern", "stone"],
        &[
            hex_rgb(0x1b2129), hex_rgb(0x28303b), hex_rgb(0x384352), hex_rgb(0x4b586b),
            hex_rgb(0x627287), hex_rgb(0x7d8ea3), hex_rgb(0x9dadbf), hex_rgb(0xc1cedb),
            hex_rgb(0xe3eaf2), hex_rgb(0x466365), hex_rgb(0x6a8e8f), hex_rgb(0x98b8b8),
        ],
        PaletteSource::BuiltInCurated,
    ));

    list.push(pal(
        "pastel-candy",
        "Pastel Candy",
        &["pastel", "modern", "warm"],
        &[
            hex_rgb(0xffb3c6), hex_rgb(0xffd6a5), hex_rgb(0xfdffb6), hex_rgb(0xcaffbf),
            hex_rgb(0x9bf6ff), hex_rgb(0xa0c4ff), hex_rgb(0xbdb2ff), hex_rgb(0xffc6ff),
            hex_rgb(0xfff1f5), hex_rgb(0xf7a1b5), hex_rgb(0xb8e0d2), hex_rgb(0xd6eadf),
        ],
        PaletteSource::BuiltInCurated,
    ));

    list.push(pal(
        "cyber-grid",
        "Cyber Grid",
        &["cold", "neon", "sci-fi", "modern"],
        &[
            hex_rgb(0x070b14), hex_rgb(0x0f1829), hex_rgb(0x182b47), hex_rgb(0x22466e),
            hex_rgb(0x00b4d8), hex_rgb(0x00f5d4), hex_rgb(0x72efdd), hex_rgb(0x7b2cbf),
            hex_rgb(0xc77dff), hex_rgb(0xff4d8d), hex_rgb(0xa5b4cf), hex_rgb(0xeaf4ff),
        ],
        PaletteSource::BuiltInCurated,
    ));

    list.push(pal(
        "autumn-rust",
        "Autumn Rust",
        &["warm", "earth", "industrial"],
        &[
            hex_rgb(0x231610), hex_rgb(0x422416), hex_rgb(0x66341c), hex_rgb(0x8e4722),
            hex_rgb(0xb85f27), hex_rgb(0xd87f2e), hex_rgb(0xe6a83c), hex_rgb(0x524729),
            hex_rgb(0x756838), hex_rgb(0x9c8b4e), hex_rgb(0x705c53), hex_rgb(0xa89588),
        ],
        PaletteSource::BuiltInCurated,
    ));

    list.push(pal(
        "deep-abyss",
        "Deep Abyss",
        &["cold", "horror", "bold"],
        &[
            hex_rgb(0x05070c), hex_rgb(0x0c1320), hex_rgb(0x132236), hex_rgb(0x1b364d),
            hex_rgb(0x224e63), hex_rgb(0x2b6e78), hex_rgb(0x429194), hex_rgb(0x72b8b0),
            hex_rgb(0x2a1426), hex_rgb(0x521b38), hex_rgb(0x8a2444), hex_rgb(0xc4d9d5),
        ],
        PaletteSource::BuiltInCurated,
    ));

    list.push(pal(
        "brutalist-concrete",
        "Brutalist Concrete",
        &["modern", "grayscale", "stone"],
        &[
            hex_rgb(0x141516), hex_rgb(0x26282a), hex_rgb(0x3b3e42), hex_rgb(0x52565b),
            hex_rgb(0x6b7075), hex_rgb(0x868b90), hex_rgb(0xa2a7ac), hex_rgb(0xbec2c7),
            hex_rgb(0xdadce0), hex_rgb(0xf0f1f3),
        ],
        PaletteSource::BuiltInCurated,
    ));

    list.push(pal(
        "moss-and-bark",
        "Moss & Bark",
        &["earth", "foliage", "warm"],
        &[
            hex_rgb(0x1c1712), hex_rgb(0x362a1e), hex_rgb(0x54402d), hex_rgb(0x75593f),
            hex_rgb(0x967554), hex_rgb(0x24331c), hex_rgb(0x395228), hex_rgb(0x527335),
            hex_rgb(0x729647), hex_rgb(0x98b85c), hex_rgb(0xbed678), hex_rgb(0xdde8a8),
        ],
        PaletteSource::BuiltInCurated,
    ));

    list.push(pal(
        "synthwave-sunset",
        "Synthwave Sunset",
        &["warm", "bold", "retro", "neon"],
        &[
            hex_rgb(0x120824), hex_rgb(0x2c0e47), hex_rgb(0x57146e), hex_rgb(0x961b82),
            hex_rgb(0xd4267e), hex_rgb(0xff426a), hex_rgb(0xff7043), hex_rgb(0xffa62b),
            hex_rgb(0xffd93d), hex_rgb(0xfff59d), hex_rgb(0x38b6ff), hex_rgb(0x9e7bff),
        ],
        PaletteSource::BuiltInCurated,
    ));

    list.push(pal(
        "cryo-lab",
        "Cryo Lab",
        &["cold", "sci-fi", "modern"],
        &[
            hex_rgb(0x0b161f), hex_rgb(0x142938), hex_rgb(0x204259), hex_rgb(0x2e6482),
            hex_rgb(0x458fb0), hex_rgb(0x6ec1db), hex_rgb(0xa3e3f5), hex_rgb(0xdcf7ff),
            hex_rgb(0xffffff), hex_rgb(0x475c6c), hex_rgb(0x798f9e), hex_rgb(0x2bf0c8),
        ],
        PaletteSource::BuiltInCurated,
    ));

    list.push(pal(
        "studio-skin-tones",
        "Studio Skin Tones",
        &["warm", "skin", "modern"],
        &[
            hex_rgb(0x3a231c), hex_rgb(0x543328), hex_rgb(0x704535), hex_rgb(0x8e5943),
            hex_rgb(0xab6f54), hex_rgb(0xc6886a), hex_rgb(0xdca182), hex_rgb(0xebb99b),
            hex_rgb(0xf5ceb4), hex_rgb(0xfbe2cf), hex_rgb(0xb85e58), hex_rgb(0xd9847c),
        ],
        PaletteSource::BuiltInCurated,
    ));

    list.push(pal(
        "toxic-hazard",
        "Toxic Hazard",
        &["bold", "industrial", "neon"],
        &[
            hex_rgb(0x11140e), hex_rgb(0x23291b), hex_rgb(0x3d4729), hex_rgb(0x5c702d),
            hex_rgb(0x85ab2b), hex_rgb(0xb6e827), hex_rgb(0xebff4d), hex_rgb(0xffb800),
            hex_rgb(0xe86a17), hex_rgb(0x6c757d),
        ],
        PaletteSource::BuiltInCurated,
    ));

    list.push(pal(
        "parchment-ink",
        "Parchment Ink",
        &["warm", "retro", "muted"],
        &[
            hex_rgb(0x1f1916), hex_rgb(0x3b2f27), hex_rgb(0x5c4a3c), hex_rgb(0x806a56),
            hex_rgb(0xa68f77), hex_rgb(0xc7b299), hex_rgb(0xdfd0ba), hex_rgb(0xf2e7d5),
            hex_rgb(0x7d3c30), hex_rgb(0x485e58),
        ],
        PaletteSource::BuiltInCurated,
    ));

    list.push(pal(
        "arctic-aurora",
        "Arctic Aurora",
        &["cold", "bold", "pastel"],
        &[
            hex_rgb(0x0b132b), hex_rgb(0x1c2541), hex_rgb(0x3a506b), hex_rgb(0x5bc0be),
            hex_rgb(0x6fffe9), hex_rgb(0xa8f9ff), hex_rgb(0x7bf1a8), hex_rgb(0x9b5de5),
            hex_rgb(0xc77dff), hex_rgb(0xf15bb5), hex_rgb(0xdde8f8), hex_rgb(0xffffff),
        ],
        PaletteSource::BuiltInCurated,
    ));

    list.push(pal(
        "alloy-and-chrome",
        "Alloy & Chrome",
        &["cold", "metallic", "modern", "grayscale"],
        &[
            hex_rgb(0x181c22), hex_rgb(0x2a313b), hex_rgb(0x414b59), hex_rgb(0x5c687a),
            hex_rgb(0x7a889c), hex_rgb(0x9aa8bc), hex_rgb(0xbac6d6), hex_rgb(0xdbe3ed),
            hex_rgb(0xf2f6fa), hex_rgb(0x688099),
        ],
        PaletteSource::BuiltInCurated,
    ));

    list.push(pal(
        "vampire-crypt",
        "Vampire Crypt",
        &["cold", "horror", "retro", "bold"],
        &[
            hex_rgb(0x0d0910), hex_rgb(0x1e1526), hex_rgb(0x362442), hex_rgb(0x543864),
            hex_rgb(0x785687), hex_rgb(0x3b0d14), hex_rgb(0x69141f), hex_rgb(0x9e1b29),
            hex_rgb(0xd42c3c), hex_rgb(0x8c8796), hex_rgb(0xbeb9c7), hex_rgb(0xe8e3ef),
        ],
        PaletteSource::BuiltInCurated,
    ));

    list.push(pal(
        "pop-bauhaus",
        "Pop Bauhaus",
        &["bold", "modern", "warm"],
        &[
            hex_rgb(0x121212), hex_rgb(0xf4efe6), hex_rgb(0xe63946), hex_rgb(0xf4a261),
            hex_rgb(0xf6bd16), hex_rgb(0x2a9d8f), hex_rgb(0x1d3557), hex_rgb(0x457b9d),
            hex_rgb(0xe76f51), hex_rgb(0xd9d2c5),
        ],
        PaletteSource::BuiltInCurated,
    ));

    // 4. Expanded High-Count Curated Palettes (6 x 32-color, 6 x 64-color, 6 x 128-color)

    // --- 32-color curated palettes ---
    list.push(pal(
        "pico-extended-32",
        "PICO-8 Extended 32",
        &["32-color", "retro", "bold", "pixel-art"],
        &[
            hex_rgb(0x000000), hex_rgb(0x1d2b53), hex_rgb(0x7e2553), hex_rgb(0x008751),
            hex_rgb(0xab5236), hex_rgb(0x5f574f), hex_rgb(0xc2c3c7), hex_rgb(0xfff1e8),
            hex_rgb(0xff004d), hex_rgb(0xffa300), hex_rgb(0xffec27), hex_rgb(0x00e436),
            hex_rgb(0x29adff), hex_rgb(0x83769c), hex_rgb(0xff77a8), hex_rgb(0xffccaa),
            hex_rgb(0x291814), hex_rgb(0x111d35), hex_rgb(0x422136), hex_rgb(0x125359),
            hex_rgb(0x742f29), hex_rgb(0x49333b), hex_rgb(0xa28879), hex_rgb(0xf3ef7d),
            hex_rgb(0xbe1250), hex_rgb(0xff6c24), hex_rgb(0xa8e72e), hex_rgb(0x00b543),
            hex_rgb(0x065ab5), hex_rgb(0x754665), hex_rgb(0xff6e59), hex_rgb(0xff9d81),
        ],
        PaletteSource::BuiltInCurated,
    ));

    list.push(pal(
        "sweet-canyon-32",
        "Sweet Canyon 32",
        &["32-color", "warm", "retro", "earth", "pixel-art"],
        &build_ramps(
            &[
                (0x1e1318, 0x9b4d38, 0xf6ca98),
                (0x2c141d, 0xd45142, 0xffd08a),
                (0x102426, 0x2c7d74, 0xafe8ce),
                (0x1e222e, 0x6f758a, 0xebe8dc),
            ],
            8,
        ),
        PaletteSource::BuiltInCurated,
    ));

    list.push(pal(
        "source-industrial-32",
        "Source Industrial 32",
        &["32-color", "retro", "industrial", "warm", "metallic"],
        &build_ramps(
            &[
                (0x171a15, 0x5c6451, 0xc9cebe),
                (0x261612, 0xa84c2b, 0xf5b84c),
                (0x111921, 0x3b657a, 0x9ef0df),
                (0x211b17, 0x7d6552, 0xe8dec8),
            ],
            8,
        ),
        PaletteSource::BuiltInCurated,
    ));

    list.push(pal(
        "nordic-frost-32",
        "Nordic Frost 32",
        &["32-color", "cold", "modern", "muted", "stone"],
        &build_ramps(
            &[
                (0x0c1926, 0x3a7ca5, 0xddf4ff),
                (0x161c24, 0x667385, 0xd9e1eb),
                (0x0f211c, 0x366959, 0xa6dcc7),
                (0x1f1d1b, 0x94795c, 0xf7e1b5),
            ],
            8,
        ),
        PaletteSource::BuiltInCurated,
    ));

    list.push(pal(
        "gothic-dungeon-32",
        "Gothic Dungeon 32",
        &["32-color", "cold", "horror", "retro", "stone"],
        &build_ramps(
            &[
                (0x10111a, 0x565c73, 0xcfd6e6),
                (0x1c0b12, 0x8a1c2b, 0xf0929a),
                (0x1f1b13, 0x947e52, 0xf2ead0),
                (0x170f21, 0x553b70, 0xb8d4b2),
            ],
            8,
        ),
        PaletteSource::BuiltInCurated,
    ));

    list.push(pal(
        "pastel-dream-32",
        "Pastel Dream 32",
        &["32-color", "pastel", "modern", "warm"],
        &build_ramps(
            &[
                (0x6e4356, 0xe890a8, 0xffe6ee),
                (0x6e5942, 0xf0c986, 0xfff8dc),
                (0x3a615c, 0x8cd9c4, 0xe3fff7),
                (0x4b4770, 0xa89ee6, 0xf0ebff),
            ],
            8,
        ),
        PaletteSource::BuiltInCurated,
    ));

    // --- 64-color curated palettes ---
    list.push(pal(
        "ega-full-64",
        "EGA Full 64",
        &["64-color", "retro", "bold", "classic"],
        &build_ega_64(),
        PaletteSource::BuiltInCurated,
    ));

    list.push(pal(
        "retro-console-64",
        "Retro Console 64",
        &["64-color", "retro", "bold", "pixel-art"],
        &build_ramps(
            &[
                (0x12141a, 0x767d8f, 0xf5f7fa),
                (0x240b12, 0xcc2236, 0xffa6b0),
                (0x29150c, 0xe87025, 0xffd19e),
                (0x26200a, 0xe6b81c, 0xfff7a8),
                (0x0c2414, 0x28a846, 0xb2ffb8),
                (0x0a2124, 0x1ca8b8, 0xa8faff),
                (0x0d152e, 0x2962e0, 0xa8c8ff),
                (0x210d2e, 0x8f34d9, 0xe8b5ff),
            ],
            8,
        ),
        PaletteSource::BuiltInCurated,
    ));

    list.push(pal(
        "ps1-gritty-64",
        "PS1 Gritty 64",
        &["64-color", "retro", "industrial", "warm", "earth"],
        &build_ramps(
            &[
                (0x121314, 0x525558, 0xc7cacd),
                (0x211110, 0x7d362d, 0xd4968c),
                (0x24160e, 0x8f4e27, 0xdca472),
                (0x1a1e13, 0x5e6638, 0xbac292),
                (0x241d14, 0x8c6d42, 0xdfd0a8),
                (0x261d0c, 0xc48b26, 0xf5dc89),
                (0x141d26, 0x4b6a82, 0xb6cad9),
                (0x161a1f, 0x62707d, 0xd2dce6),
            ],
            8,
        ),
        PaletteSource::BuiltInCurated,
    ));

    list.push(pal(
        "material-studio-64",
        "Material Studio 64",
        &["64-color", "modern", "industrial", "metallic", "earth"],
        &build_ramps(
            &[
                (0x171b20, 0x6f7a85, 0xdbe2e8),
                (0x291e0e, 0xb88b3a, 0xfae39c),
                (0x24160e, 0x7d4c30, 0xd9a882),
                (0x1e1f1d, 0x787973, 0xdcdcd6),
                (0x291512, 0x994235, 0xe09b8d),
                (0x142112, 0x4c783c, 0xa8cf8e),
                (0x261908, 0xd67418, 0xffd27d),
                (0x0b2121, 0x1ea896, 0x9cf7e6),
            ],
            8,
        ),
        PaletteSource::BuiltInCurated,
    ));

    list.push(pal(
        "neon-synth-64",
        "Neon Synth 64",
        &["64-color", "neon", "modern", "bold", "sci-fi"],
        &build_ramps(
            &[
                (0x0d0a1a, 0x4f4873, 0xe3e0ff),
                (0x2b0722, 0xe61c8c, 0xffb3e6),
                (0x2e0b14, 0xff4252, 0xffb8b0),
                (0x2b1d07, 0xffaa1c, 0xfff599),
                (0x12290a, 0x4ce62e, 0xc7ff9e),
                (0x07242e, 0x00d4f5, 0xb3ffff),
                (0x0b1236, 0x2e6bff, 0xa6ccff),
                (0x1b0933, 0x8c2eff, 0xd9b3ff),
            ],
            8,
        ),
        PaletteSource::BuiltInCurated,
    ));

    list.push(pal(
        "botanical-earth-64",
        "Botanical Earth 64",
        &["64-color", "warm", "earth", "foliage", "muted"],
        &build_ramps(
            &[
                (0x1c140f, 0x5c3e2c, 0xb8967d),
                (0x211812, 0x735238, 0xc9af8f),
                (0x261f16, 0x9e8158, 0xebdcc0),
                (0x1b1e21, 0x626b73, 0xc5ccd1),
                (0x192412, 0x6b943e, 0xcbe396),
                (0x0e1f16, 0x2c6648, 0x8cc29e),
                (0x26160e, 0xb85828, 0xf2b579),
                (0x101f26, 0x3b768c, 0xa3d4e0),
            ],
            8,
        ),
        PaletteSource::BuiltInCurated,
    ));

    // --- 128-color curated palettes ---
    list.push(pal(
        "master-spectrum-128",
        "Master Spectrum 128",
        &["128-color", "modern", "bold", "pixel-art"],
        &build_ramps(
            &[
                (0x0e0f12, 0x787b82, 0xf4f5f7),
                (0x1a1614, 0x827870, 0xf2ece4),
                (0x26090e, 0xd41c2c, 0xffa3aa),
                (0x290e09, 0xe84a1c, 0xffb396),
                (0x2b1608, 0xf0821c, 0xffd296),
                (0x291e07, 0xf2b818, 0xffea94),
                (0x242608, 0xd9db18, 0xfcff9e),
                (0x182609, 0x8cd91e, 0xd4ff9e),
                (0x0b2410, 0x29bf3e, 0xa6ffb3),
                (0x09241a, 0x1cb87a, 0x9effda),
                (0x082424, 0x14b3b8, 0x9efaff),
                (0x081e29, 0x178ce0, 0x9edbff),
                (0x0b172e, 0x265ce6, 0xa6c4ff),
                (0x141030, 0x5c36e0, 0xc2b0ff),
                (0x210d2e, 0xa32ed9, 0xe6adff),
                (0x2b0a21, 0xe0288f, 0xffa8db),
            ],
            8,
        ),
        PaletteSource::BuiltInCurated,
    ));

    list.push(pal(
        "retro-vga-128",
        "Retro VGA 128",
        &["128-color", "retro", "classic", "bold"],
        &build_ramps(
            &[
                (0x0c0c0e, 0x5e5e64, 0xdedee4),
                (0x171a1f, 0x707b87, 0xe2eaf2),
                (0x21140c, 0x734427, 0xcfa078),
                (0x261410, 0x964532, 0xe39c88),
                (0x24110b, 0x8a381e, 0xd9875e),
                (0x24090c, 0xa61c28, 0xf2858e),
                (0x291107, 0xdb4e14, 0xffb366),
                (0x261d08, 0xc4951a, 0xfce47e),
                (0x211e12, 0x998c58, 0xe6dbb2),
                (0x181f0e, 0x597332, 0xb0cc7c),
                (0x0e1f12, 0x2c7840, 0x8cd49b),
                (0x0c211c, 0x267a6e, 0x8ad6cb),
                (0x121d24, 0x3b6a82, 0x9ec9de),
                (0x0e1226, 0x2e4594, 0x9bb0f0),
                (0x1c0e24, 0x6b328a, 0xc794e0),
                (0x291a16, 0xb07563, 0xf7d6c4),
            ],
            8,
        ),
        PaletteSource::BuiltInCurated,
    ));

    list.push(pal(
        "ps1-world-128",
        "PS1 World 128",
        &["128-color", "retro", "industrial", "warm", "earth"],
        &build_ramps(
            &[
                (0x111214, 0x45484d, 0x9fa3a8),
                (0x1c1d1b, 0x6e706a, 0xd4d6ce),
                (0x21100e, 0x7a342c, 0xc7847a),
                (0x26211c, 0x9c8e7c, 0xebe3d5),
                (0x24150d, 0x8c5432, 0xd9a67e),
                (0x1a110b, 0x543624, 0xa88268),
                (0x24140b, 0x96441d, 0xde8e59),
                (0x0e211b, 0x347d6c, 0x96d6c3),
                (0x261f0a, 0xcfa124, 0xfaea8c),
                (0x132110, 0x467332, 0x9ec77f),
                (0x1e1812, 0x5c4b39, 0xad9982),
                (0x0f1a1f, 0x2d5866, 0x85b6c2),
                (0x121f26, 0x507d94, 0xbde0f0),
                (0x290b17, 0xd4265c, 0xff9ec2),
                (0x2b1b15, 0xb57a62, 0xf5cfb8),
                (0x161a11, 0x53613c, 0xaeb88f),
            ],
            8,
        ),
        PaletteSource::BuiltInCurated,
    ));

    list.push(pal(
        "pbr-materials-128",
        "PBR Materials 128",
        &["128-color", "modern", "industrial", "metallic", "stone"],
        &build_ramps(
            &[
                (0x1f1f21, 0x7d7e80, 0xe2e3e6),
                (0x1a1e24, 0x7a8594, 0xdce4ed),
                (0x14171c, 0x4a5361, 0xa4b0bf),
                (0x29150d, 0xb86642, 0xf0b594),
                (0x29200e, 0xb5913d, 0xf2de94),
                (0x1c120c, 0x5e3b28, 0xb0846a),
                (0x261b12, 0xa67c53, 0xe6caa6),
                (0x24120f, 0x8c3b2e, 0xd48c7d),
                (0x24211b, 0x999182, 0xe6dfd3),
                (0x181c21, 0x5b6775, 0xb8c3cf),
                (0x162112, 0x4f783a, 0xa5cf8a),
                (0x111926, 0x3b587d, 0x99b3d4),
                (0x21140e, 0x78442a, 0xc79272),
                (0x291610, 0xad5839, 0xeba688),
                (0x2e1c16, 0xb87e65, 0xf7d8c6),
                (0x0a211f, 0x1eb8a3, 0x9ef7ea),
            ],
            8,
        ),
        PaletteSource::BuiltInCurated,
    ));

    list.push(pal(
        "pastel-painter-128",
        "Pastel Painter 128",
        &["128-color", "pastel", "modern", "warm"],
        &build_ramps(
            &[
                (0x5c5552, 0xbab0aa, 0xf7f2ee),
                (0x4d565e, 0xa4b3bf, 0xedf4fa),
                (0x70434e, 0xe896a6, 0xffe6eb),
                (0x734a43, 0xf0a18e, 0xffe8e0),
                (0x70533d, 0xf2b988, 0xffeedb),
                (0x6e6046, 0xedd6a6, 0xfff8e6),
                (0x6b643b, 0xf0e088, 0xfffcd6),
                (0x4e633d, 0xb7de92, 0xefffde),
                (0x425e49, 0x9ec9a6, 0xe6fae8),
                (0x3a5e58, 0x8fd6c9, 0xe0fff9),
                (0x3c586b, 0x94c9e8, 0xe3f6ff),
                (0x464e73, 0x9fb0eb, 0xe8eeff),
                (0x544670, 0xb8a3eb, 0xf0ebff),
                (0x66456e, 0xd99ee6, 0xfbe8ff),
                (0x6b475d, 0xdba1c4, 0xffe8f6),
                (0x594a47, 0xb39a94, 0xf2e6e4),
            ],
            8,
        ),
        PaletteSource::BuiltInCurated,
    ));

    list.push(pal(
        "horror-noir-128",
        "Horror Noir 128",
        &["128-color", "cold", "horror", "muted", "retro"],
        &build_ramps(
            &[
                (0x070709, 0x3b3d42, 0xa6aab2),
                (0x0d1114, 0x4b565e, 0xb8c5cf),
                (0x070b17, 0x22365c, 0x7e96bd),
                (0x0e131a, 0x3f4e61, 0x9baab8),
                (0x140b17, 0x4f2c54, 0xa37fa6),
                (0x12091c, 0x492a6e, 0x9b7cc2),
                (0x170609, 0x6b141e, 0xc76972),
                (0x1f0a0c, 0x85292d, 0xd18282),
                (0x1c0f0a, 0x733922, 0xbd7f60),
                (0x17110c, 0x59412e, 0xa3876f),
                (0x14170c, 0x4f592c, 0x9da672),
                (0x0c170f, 0x2f5436, 0x7ba381),
                (0x091617, 0x275759, 0x75a6a6),
                (0x14161a, 0x545963, 0xb0b6c2),
                (0x1a150e, 0x6e5a3e, 0xc4b08e),
                (0x1c1a16, 0x857d6e, 0xe3dccb),
            ],
            8,
        ),
        PaletteSource::BuiltInCurated,
    ));

    list
}

impl Default for PaletteLibrary {
    fn default() -> Self {
        Self {
            palettes: builtin_palettes(),
            active_palette_id: "ms-paint-28".to_string(),
        }
    }
}

impl PaletteLibrary {
    pub fn active_palette(&self) -> &ColorPalette {
        self.palettes
            .iter()
            .find(|p| p.id == self.active_palette_id)
            .unwrap_or_else(|| &self.palettes[0])
    }

    pub fn active_palette_mut(&mut self) -> &mut ColorPalette {
        if let Some(idx) = self
            .palettes
            .iter()
            .position(|p| p.id == self.active_palette_id)
        {
            &mut self.palettes[idx]
        } else {
            &mut self.palettes[0]
        }
    }

    pub fn select_palette(&mut self, id: &str) -> bool {
        if self.palettes.iter().any(|p| p.id == id) {
            self.active_palette_id = id.to_string();
            true
        } else {
            false
        }
    }

    pub fn palette_by_id(&self, id: &str) -> Option<&ColorPalette> {
        self.palettes.iter().find(|p| p.id == id)
    }

    pub fn palette_by_id_mut(&mut self, id: &str) -> Option<&mut ColorPalette> {
        self.palettes.iter_mut().find(|p| p.id == id)
    }

    pub fn create_palette(
        &mut self,
        name: &str,
        tags: Vec<String>,
        colors: Vec<[u8; 3]>,
    ) -> String {
        let clean_name = if name.trim().is_empty() {
            "Custom Palette".to_string()
        } else {
            name.trim().to_string()
        };
        let id = make_unique_id(&self.palettes, &clean_name);
        let norm_tags = normalize_tags(tags.iter().map(|s| s.as_str()));
        self.palettes.push(ColorPalette {
            id: id.clone(),
            name: clean_name,
            tags: norm_tags,
            colors,
            source: PaletteSource::Custom,
        });
        id
    }

    pub fn extract_and_add_palette(
        &mut self,
        name: impl Into<String>,
        rgba: &[u8],
        count: usize,
    ) -> usize {
        let raw_name = name.into();
        let clean_name = if raw_name.trim().is_empty() {
            "Extracted Palette".to_string()
        } else {
            raw_name.trim().to_string()
        };
        let id = make_unique_id(&self.palettes, &clean_name);
        let colors: Vec<[u8; 3]> = extract_palette_median_cut(rgba, count)
            .into_iter()
            .map(|c| [c[0], c[1], c[2]])
            .collect();
        self.palettes.push(ColorPalette {
            id: id.clone(),
            name: clean_name,
            tags: vec!["extracted".to_string()],
            colors,
            source: PaletteSource::Custom,
        });
        self.active_palette_id = id;
        self.palettes.len() - 1
    }

    pub fn add_imported_palette(&mut self, mut pal: ColorPalette) -> String {
        if pal.name.trim().is_empty() {
            pal.name = "Imported Palette".to_string();
        } else {
            pal.name = pal.name.trim().to_string();
        }
        let id = make_unique_id(&self.palettes, &pal.name);
        pal.id = id.clone();
        pal.tags = normalize_tags(pal.tags.iter().map(|s| s.as_str()));
        pal.source = PaletteSource::Imported;
        self.palettes.push(pal);
        id
    }

    pub fn duplicate_palette(&mut self, id: &str) -> Option<String> {
        let orig = self.palette_by_id(id)?.clone();
        let copy_name = format!("{} Copy", orig.name);
        let new_id = make_unique_id(&self.palettes, &copy_name);
        self.palettes.push(ColorPalette {
            id: new_id.clone(),
            name: copy_name,
            tags: orig.tags,
            colors: orig.colors,
            source: PaletteSource::Custom,
        });
        Some(new_id)
    }

    pub fn rename_palette(&mut self, id: &str, new_name: &str) -> bool {
        let trimmed = new_name.trim();
        if trimmed.is_empty() {
            return false;
        }
        if let Some(p) = self.palette_by_id_mut(id) {
            p.name = trimmed.to_string();
            true
        } else {
            false
        }
    }

    pub fn delete_palette(&mut self, id: &str) -> bool {
        if self.palettes.len() <= 1 {
            return false;
        }
        let Some(idx) = self.palettes.iter().position(|p| p.id == id) else {
            return false;
        };
        self.palettes.remove(idx);
        if self.active_palette_id == id {
            let fallback_idx = idx.min(self.palettes.len() - 1);
            self.active_palette_id = self.palettes[fallback_idx].id.clone();
        }
        true
    }

    pub fn add_color(&mut self, id: &str, rgb: [u8; 3]) -> bool {
        if let Some(p) = self.palette_by_id_mut(id) {
            p.colors.push(rgb);
            true
        } else {
            false
        }
    }

    pub fn set_color(&mut self, id: &str, index: usize, rgb: [u8; 3]) -> bool {
        if let Some(p) = self.palette_by_id_mut(id) {
            if let Some(slot) = p.colors.get_mut(index) {
                *slot = rgb;
                return true;
            }
        }
        false
    }

    pub fn remove_color(&mut self, id: &str, index: usize) -> bool {
        if let Some(p) = self.palette_by_id_mut(id) {
            if index < p.colors.len() {
                p.colors.remove(index);
                return true;
            }
        }
        false
    }

    pub fn insert_color(&mut self, id: &str, index: usize, rgb: [u8; 3]) -> bool {
        if let Some(p) = self.palette_by_id_mut(id) {
            let pos = index.min(p.colors.len());
            p.colors.insert(pos, rgb);
            return true;
        }
        false
    }

    pub fn is_builtin_palette_id(id: &str) -> bool {
        builtin_palettes().iter().any(|p| p.id == id)
    }

    pub fn reset_palette_to_default(&mut self, id: &str) -> bool {
        let Some(default_pal) = builtin_palettes().into_iter().find(|p| p.id == id) else {
            return false;
        };
        if let Some(existing) = self.palette_by_id_mut(id) {
            *existing = default_pal;
            true
        } else {
            false
        }
    }

    pub fn reset_all_to_default(&mut self) {
        *self = Self::default();
    }

    pub fn add_tag(&mut self, id: &str, tag: &str) -> bool {
        let norm = normalize_tag(tag);
        if norm.is_empty() {
            return false;
        }
        if let Some(p) = self.palette_by_id_mut(id) {
            if !p.tags.contains(&norm) {
                p.tags.push(norm);
                return true;
            }
        }
        false
    }

    pub fn remove_tag(&mut self, id: &str, tag: &str) -> bool {
        let norm = normalize_tag(tag);
        if norm.is_empty() {
            return false;
        }
        if let Some(p) = self.palette_by_id_mut(id) {
            let prev = p.tags.len();
            p.tags.retain(|t| t != &norm);
            return p.tags.len() != prev;
        }
        false
    }

    pub fn all_tags(&self) -> Vec<String> {
        let mut set = BTreeSet::new();
        for p in &self.palettes {
            for t in &p.tags {
                let norm = normalize_tag(t);
                if !norm.is_empty() {
                    set.insert(norm);
                }
            }
        }
        set.into_iter().collect()
    }

    pub fn filter(&self, search: &str, required_tags: &[String]) -> Vec<&ColorPalette> {
        let query = search.trim().to_ascii_lowercase();
        let req_tags = normalize_tags(required_tags.iter().map(|s| s.as_str()));

        self.palettes
            .iter()
            .filter(|p| {
                let tags_match = req_tags.iter().all(|req| {
                    p.tags
                        .iter()
                        .any(|pt| pt.eq_ignore_ascii_case(req))
                });
                if !tags_match {
                    return false;
                }
                if query.is_empty() {
                    return true;
                }
                p.name.to_ascii_lowercase().contains(&query)
                    || p.id.to_ascii_lowercase().contains(&query)
                    || p.tags
                        .iter()
                        .any(|t| t.to_ascii_lowercase().contains(&query))
            })
            .collect()
    }

    pub fn sanitize(&mut self) {
        if self.palettes.is_empty() {
            *self = Self::default();
            return;
        }

        let mut seen_ids = HashSet::new();
        for i in 0..self.palettes.len() {
            if self.palettes[i].name.trim().is_empty() {
                self.palettes[i].name = format!("Palette {}", i + 1);
            } else {
                self.palettes[i].name = self.palettes[i].name.trim().to_string();
            }
            self.palettes[i].tags = normalize_tags(
                self.palettes[i]
                    .tags
                    .iter()
                    .map(|s| s.as_str())
                    .collect::<Vec<_>>(),
            );

            let raw_id = self.palettes[i].id.trim().to_string();
            let base = if raw_id.is_empty() {
                slugify_name(&self.palettes[i].name)
            } else {
                raw_id
            };
            let mut candidate = base.clone();
            let mut n = 2usize;
            while seen_ids.contains(&candidate) {
                candidate = format!("{base}-{n}");
                n += 1;
            }
            seen_ids.insert(candidate.clone());
            self.palettes[i].id = candidate;
        }

        if !self.palettes.iter().any(|p| p.id == self.active_palette_id) {
            self.active_palette_id = self.palettes[0].id.clone();
        }
    }
}

// ============================================================================
// Import / Export Formats (.gpl, .hex, .pal [JASC + RIFF], .png)
// ============================================================================

pub fn parse_gpl(text: &str, fallback_name: &str) -> Result<ColorPalette, String> {
    let clean_text = text.trim_start_matches('\u{feff}');
    let mut lines = clean_text.lines();

    let first_non_empty = lines
        .by_ref()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .ok_or_else(|| "GPL file is empty".to_string())?;
    if !first_non_empty.eq_ignore_ascii_case("GIMP Palette") {
        return Err(format!(
            "Invalid .gpl header (expected 'GIMP Palette', got '{first_non_empty}')"
        ));
    }

    let mut name = if fallback_name.trim().is_empty() {
        "Imported GPL".to_string()
    } else {
        fallback_name.trim().to_string()
    };
    let mut colors = Vec::new();
    let mut in_header = true;

    for raw_line in lines {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if in_header {
            if let Some(rest) = line.strip_prefix("Name:") {
                let n = rest.trim();
                if !n.is_empty() {
                    name = n.to_string();
                }
                continue;
            }
            if line.starts_with("Columns:") {
                continue;
            }
            in_header = false;
        }

        let mut parts = line.split_whitespace();
        let r_str = parts
            .next()
            .ok_or_else(|| format!("Invalid .gpl color line '{line}'"))?;
        let g_str = parts
            .next()
            .ok_or_else(|| format!("Invalid .gpl color line '{line}'"))?;
        let b_str = parts
            .next()
            .ok_or_else(|| format!("Invalid .gpl color line '{line}'"))?;

        let r: u8 = r_str
            .parse()
            .map_err(|_| format!("Invalid red channel '{r_str}' in .gpl"))?;
        let g: u8 = g_str
            .parse()
            .map_err(|_| format!("Invalid green channel '{g_str}' in .gpl"))?;
        let b: u8 = b_str
            .parse()
            .map_err(|_| format!("Invalid blue channel '{b_str}' in .gpl"))?;
        colors.push([r, g, b]);
    }

    if colors.is_empty() {
        return Err("GPL palette contains no colors".to_string());
    }

    Ok(ColorPalette {
        id: slugify_name(&name),
        name,
        tags: vec!["imported".to_string(), "gpl".to_string()],
        colors,
        source: PaletteSource::Imported,
    })
}

pub fn export_gpl(pal: &ColorPalette) -> String {
    let mut out = String::new();
    out.push_str("GIMP Palette\n");
    out.push_str(&format!("Name: {}\n", pal.name.trim()));
    out.push_str("Columns: 8\n");
    out.push_str("# Exported by PBRBuddy\n");
    for c in &pal.colors {
        out.push_str(&format!(
            "{:>3} {:>3} {:>3}\t#{:02X}{:02X}{:02X}\n",
            c[0], c[1], c[2], c[0], c[1], c[2]
        ));
    }
    out
}

pub fn parse_hex(text: &str, name: &str) -> Result<ColorPalette, String> {
    let clean_text = text.trim_start_matches('\u{feff}');
    let mut colors = Vec::new();

    for (idx, raw_line) in clean_text.lines().enumerate() {
        let no_comment = raw_line.split("//").next().unwrap_or("").trim();
        if no_comment.is_empty() || no_comment.starts_with(';') {
            continue;
        }
        let token = no_comment.strip_prefix('#').unwrap_or(no_comment).trim();
        if !token.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(format!(
                "Invalid hex color on line {}: '{}'",
                idx + 1,
                raw_line.trim()
            ));
        }

        let rgb = match token.len() {
            3 => {
                let bytes = token.as_bytes();
                let parse_nib = |b: u8| -> Result<u8, String> {
                    let v = (b as char)
                        .to_digit(16)
                        .ok_or_else(|| "Invalid hex digit".to_string())?
                        as u8;
                    Ok(v * 17)
                };
                [
                    parse_nib(bytes[0])?,
                    parse_nib(bytes[1])?,
                    parse_nib(bytes[2])?,
                ]
            }
            6 | 8 => {
                let r = u8::from_str_radix(&token[0..2], 16)
                    .map_err(|e| format!("Invalid red hex on line {}: {e}", idx + 1))?;
                let g = u8::from_str_radix(&token[2..4], 16)
                    .map_err(|e| format!("Invalid green hex on line {}: {e}", idx + 1))?;
                let b = u8::from_str_radix(&token[4..6], 16)
                    .map_err(|e| format!("Invalid blue hex on line {}: {e}", idx + 1))?;
                [r, g, b]
            }
            _ => {
                return Err(format!(
                    "Unsupported hex length on line {}: '{}'",
                    idx + 1,
                    raw_line.trim()
                ));
            }
        };
        colors.push(rgb);
    }

    if colors.is_empty() {
        return Err("HEX palette contains no colors".to_string());
    }

    let clean_name = if name.trim().is_empty() {
        "Imported HEX".to_string()
    } else {
        name.trim().to_string()
    };

    Ok(ColorPalette {
        id: slugify_name(&clean_name),
        name: clean_name,
        tags: vec!["imported".to_string(), "hex".to_string()],
        colors,
        source: PaletteSource::Imported,
    })
}

pub fn export_hex(pal: &ColorPalette) -> String {
    let mut out = String::new();
    for c in &pal.colors {
        out.push_str(&format!("#{:02X}{:02X}{:02X}\n", c[0], c[1], c[2]));
    }
    out
}

pub fn parse_pal_bytes(bytes: &[u8], name: &str) -> Result<ColorPalette, String> {
    let clean_name = if name.trim().is_empty() {
        "Imported PAL".to_string()
    } else {
        name.trim().to_string()
    };

    // Binary Microsoft RIFF PAL
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" {
        if &bytes[8..12] != b"PAL " {
            return Err("RIFF file is not a PAL palette".to_string());
        }
        let mut pos = 12usize;
        while pos + 8 <= bytes.len() {
            let chunk_id = &bytes[pos..pos + 4];
            let chunk_size = u32::from_le_bytes(
                bytes[pos + 4..pos + 8]
                    .try_into()
                    .map_err(|_| "Truncated RIFF chunk header".to_string())?,
            ) as usize;
            let payload_start = pos + 8;
            let payload_end = payload_start
                .checked_add(chunk_size)
                .ok_or_else(|| "RIFF chunk size overflow".to_string())?;
            if payload_end > bytes.len() {
                return Err("Truncated RIFF PAL chunk payload".to_string());
            }
            if chunk_id == b"data" {
                let data = &bytes[payload_start..payload_end];
                if data.len() < 4 {
                    return Err("RIFF PAL data chunk too small".to_string());
                }
                let _pal_version = u16::from_le_bytes([data[0], data[1]]);
                let num_entries = u16::from_le_bytes([data[2], data[3]]) as usize;
                let needed = 4usize
                    .checked_add(num_entries * 4)
                    .ok_or_else(|| "RIFF PAL entry count overflow".to_string())?;
                if data.len() < needed {
                    return Err("RIFF PAL data chunk truncated before all entries".to_string());
                }
                let mut colors = Vec::with_capacity(num_entries);
                for i in 0..num_entries {
                    let off = 4 + i * 4;
                    colors.push([data[off], data[off + 1], data[off + 2]]);
                }
                if colors.is_empty() {
                    return Err("RIFF PAL palette contains no colors".to_string());
                }
                return Ok(ColorPalette {
                    id: slugify_name(&clean_name),
                    name: clean_name,
                    tags: vec!["imported".to_string(), "pal".to_string()],
                    colors,
                    source: PaletteSource::Imported,
                });
            }
            // RIFF chunks are padded to even boundaries
            pos = payload_end + (chunk_size & 1);
        }
        return Err("RIFF PAL missing 'data' chunk".to_string());
    }

    // Text JASC-PAL
    let text = std::str::from_utf8(bytes)
        .map_err(|_| "Unrecognized binary .pal file (neither RIFF PAL nor UTF-8 JASC-PAL)".to_string())?;
    let clean_text = text.trim_start_matches('\u{feff}');
    let mut lines = clean_text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty());

    let magic = lines
        .next()
        .ok_or_else(|| "Empty .pal file".to_string())?;
    if magic != "JASC-PAL" {
        return Err(format!(
            "Invalid .pal header (expected 'JASC-PAL' or RIFF PAL, got '{magic}')"
        ));
    }
    let _version = lines
        .next()
        .ok_or_else(|| "Missing JASC-PAL version line".to_string())?;
    let count_str = lines
        .next()
        .ok_or_else(|| "Missing JASC-PAL color count line".to_string())?;
    let count: usize = count_str
        .parse()
        .map_err(|_| format!("Invalid JASC-PAL color count '{count_str}'"))?;
    if count == 0 {
        return Err("JASC-PAL palette contains 0 colors".to_string());
    }

    let mut colors = Vec::with_capacity(count.min(4096));
    for line in lines.take(count) {
        let mut parts = line.split_whitespace();
        let r: u8 = parts
            .next()
            .ok_or_else(|| format!("Malformed JASC-PAL color '{line}'"))?
            .parse()
            .map_err(|_| format!("Invalid red channel in JASC-PAL '{line}'"))?;
        let g: u8 = parts
            .next()
            .ok_or_else(|| format!("Malformed JASC-PAL color '{line}'"))?
            .parse()
            .map_err(|_| format!("Invalid green channel in JASC-PAL '{line}'"))?;
        let b: u8 = parts
            .next()
            .ok_or_else(|| format!("Malformed JASC-PAL color '{line}'"))?
            .parse()
            .map_err(|_| format!("Invalid blue channel in JASC-PAL '{line}'"))?;
        colors.push([r, g, b]);
    }

    if colors.len() != count {
        return Err(format!(
            "JASC-PAL expected {count} colors but found {}",
            colors.len()
        ));
    }

    Ok(ColorPalette {
        id: slugify_name(&clean_name),
        name: clean_name,
        tags: vec!["imported".to_string(), "pal".to_string()],
        colors,
        source: PaletteSource::Imported,
    })
}

pub fn export_jasc_pal(pal: &ColorPalette) -> String {
    let mut out = String::new();
    out.push_str("JASC-PAL\n");
    out.push_str("0100\n");
    out.push_str(&format!("{}\n", pal.colors.len()));
    for c in &pal.colors {
        out.push_str(&format!("{} {} {}\n", c[0], c[1], c[2]));
    }
    out
}

pub fn parse_png_bytes(bytes: &[u8], name: &str) -> Result<ColorPalette, String> {
    let img = image::load_from_memory_with_format(bytes, image::ImageFormat::Png)
        .map_err(|e| format!("Failed to decode PNG palette: {e}"))?;
    let rgba = img.to_rgba8();

    let mut seen = HashSet::new();
    let mut colors = Vec::new();
    for px in rgba.pixels() {
        if px[3] == 0 {
            continue;
        }
        let rgb = [px[0], px[1], px[2]];
        if seen.insert(rgb) {
            colors.push(rgb);
            if colors.len() >= 1024 {
                break;
            }
        }
    }

    if colors.is_empty() {
        return Err("PNG palette contains no non-transparent colors".to_string());
    }

    let clean_name = if name.trim().is_empty() {
        "Imported PNG".to_string()
    } else {
        name.trim().to_string()
    };

    Ok(ColorPalette {
        id: slugify_name(&clean_name),
        name: clean_name,
        tags: vec!["imported".to_string(), "png".to_string()],
        colors,
        source: PaletteSource::Imported,
    })
}

pub fn export_png_bytes(pal: &ColorPalette) -> Result<Vec<u8>, String> {
    if pal.colors.is_empty() {
        return Err("Cannot export empty palette to PNG".to_string());
    }
    let width = pal.colors.len() as u32;
    let mut raw = Vec::with_capacity(pal.colors.len() * 4);
    for c in &pal.colors {
        raw.extend_from_slice(&[c[0], c[1], c[2], 255]);
    }
    let img = RgbaImage::from_raw(width, 1, raw)
        .ok_or_else(|| "Failed to construct PNG palette image buffer".to_string())?;
    let mut out = Vec::new();
    img.write_to(&mut Cursor::new(&mut out), image::ImageFormat::Png)
        .map_err(|e| format!("Failed to encode PNG palette: {e}"))?;
    Ok(out)
}

pub fn import_palette_from_path(path: &Path) -> Result<ColorPalette, String> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .ok_or_else(|| format!("Missing palette file extension for '{}'", path.display()))?;
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("Imported Palette");

    match ext.as_str() {
        "gpl" => {
            let text = std::fs::read_to_string(path)
                .map_err(|e| format!("Failed to read '{}': {e}", path.display()))?;
            parse_gpl(&text, stem)
        }
        "hex" => {
            let text = std::fs::read_to_string(path)
                .map_err(|e| format!("Failed to read '{}': {e}", path.display()))?;
            parse_hex(&text, stem)
        }
        "pal" => {
            let bytes = std::fs::read(path)
                .map_err(|e| format!("Failed to read '{}': {e}", path.display()))?;
            parse_pal_bytes(&bytes, stem)
        }
        "png" => {
            let bytes = std::fs::read(path)
                .map_err(|e| format!("Failed to read '{}': {e}", path.display()))?;
            parse_png_bytes(&bytes, stem)
        }
        other => Err(format!(
            "Unsupported palette extension '.{other}' (expected .gpl, .hex, .pal, or .png)"
        )),
    }
}

pub fn export_palette_to_path(path: &Path, pal: &ColorPalette) -> Result<(), String> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .ok_or_else(|| format!("Missing palette file extension for '{}'", path.display()))?;

    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| {
                format!(
                    "Failed to create directory '{}': {e}",
                    parent.display()
                )
            })?;
        }
    }

    match ext.as_str() {
        "gpl" => {
            let data = export_gpl(pal);
            std::fs::write(path, data.as_bytes())
                .map_err(|e| format!("Failed to write '{}': {e}", path.display()))
        }
        "hex" => {
            let data = export_hex(pal);
            std::fs::write(path, data.as_bytes())
                .map_err(|e| format!("Failed to write '{}': {e}", path.display()))
        }
        "pal" => {
            let data = export_jasc_pal(pal);
            std::fs::write(path, data.as_bytes())
                .map_err(|e| format!("Failed to write '{}': {e}", path.display()))
        }
        "png" => {
            let bytes = export_png_bytes(pal)?;
            std::fs::write(path, &bytes)
                .map_err(|e| format!("Failed to write '{}': {e}", path.display()))
        }
        other => Err(format!(
            "Unsupported palette extension '.{other}' (expected .gpl, .hex, .pal, or .png)"
        )),
    }
}

// ============================================================================
// Median-Cut Palette Extraction
// ============================================================================

#[derive(Debug, Clone)]
struct MedianCutBox {
    entries: Vec<([u8; 3], u64)>,
}

impl MedianCutBox {
    fn from_entries(entries: Vec<([u8; 3], u64)>) -> Self {
        Self { entries }
    }

    fn can_split(&self) -> bool {
        self.entries.len() > 1
    }

    fn weighted_variance(&self) -> f64 {
        if self.entries.len() <= 1 {
            return 0.0;
        }
        let mut total_w = 0.0f64;
        let mut sum_r = 0.0f64;
        let mut sum_g = 0.0f64;
        let mut sum_b = 0.0f64;
        for &(rgb, count) in &self.entries {
            let w = count as f64;
            total_w += w;
            sum_r += (rgb[0] as f64) * w;
            sum_g += (rgb[1] as f64) * w;
            sum_b += (rgb[2] as f64) * w;
        }
        if total_w <= 0.0 {
            return 0.0;
        }
        let mr = sum_r / total_w;
        let mg = sum_g / total_w;
        let mb = sum_b / total_w;
        let mut sse = 0.0f64;
        for &(rgb, count) in &self.entries {
            let w = count as f64;
            let dr = (rgb[0] as f64) - mr;
            let dg = (rgb[1] as f64) - mg;
            let db = (rgb[2] as f64) - mb;
            sse += w * (dr * dr + dg * dg + db * db);
        }
        sse
    }

    fn split(mut self) -> (Self, Self) {
        let mut min_rgb = [u8::MAX; 3];
        let mut max_rgb = [u8::MIN; 3];
        let mut total_w: u64 = 0;

        for &(rgb, count) in &self.entries {
            for ch in 0..3 {
                min_rgb[ch] = min_rgb[ch].min(rgb[ch]);
                max_rgb[ch] = max_rgb[ch].max(rgb[ch]);
            }
            total_w = total_w.saturating_add(count);
        }

        let range_r = max_rgb[0].saturating_sub(min_rgb[0]);
        let range_g = max_rgb[1].saturating_sub(min_rgb[1]);
        let range_b = max_rgb[2].saturating_sub(min_rgb[2]);
        let split_ch = if range_r >= range_g && range_r >= range_b {
            0
        } else if range_g >= range_b {
            1
        } else {
            2
        };

        self.entries
            .sort_unstable_by_key(|&(rgb, _)| (rgb[split_ch], rgb[0], rgb[1], rgb[2]));

        let len = self.entries.len();
        let half = total_w / 2;
        let mut acc: u64 = 0;
        let mut split_idx = len / 2;
        for (i, &(_, count)) in self.entries.iter().enumerate() {
            acc = acc.saturating_add(count);
            if acc >= half {
                if i == 0 {
                    split_idx = 1;
                } else {
                    let prev_acc = acc - count;
                    let diff_before = half.saturating_sub(prev_acc);
                    let diff_after = acc.saturating_sub(half);
                    split_idx = if diff_before < diff_after {
                        i
                    } else {
                        (i + 1).min(len - 1)
                    };
                }
                break;
            }
        }
        let split_idx = split_idx.clamp(1, len - 1);
        let right = self.entries.split_off(split_idx);
        (Self::from_entries(self.entries), Self::from_entries(right))
    }

    fn weighted_mean_rgba(&self) -> [u8; 4] {
        let mut total_w: u128 = 0;
        let mut sum_r: u128 = 0;
        let mut sum_g: u128 = 0;
        let mut sum_b: u128 = 0;
        for &(rgb, count) in &self.entries {
            let w = count as u128;
            total_w += w;
            sum_r += (rgb[0] as u128) * w;
            sum_g += (rgb[1] as u128) * w;
            sum_b += (rgb[2] as u128) * w;
        }
        if total_w == 0 {
            return [0, 0, 0, 255];
        }
        let half = total_w / 2;
        let r = ((sum_r + half) / total_w).min(255) as u8;
        let g = ((sum_g + half) / total_w).min(255) as u8;
        let b = ((sum_b + half) / total_w).min(255) as u8;
        [r, g, b, 255]
    }
}

pub fn extract_palette_median_cut(rgba: &[u8], target_count: usize) -> Vec<[u8; 4]> {
    if rgba.is_empty() || target_count == 0 {
        return Vec::new();
    }

    let mut hist: BTreeMap<[u8; 3], u64> = BTreeMap::new();
    for px in rgba.chunks_exact(4) {
        if px[3] > 0 {
            *hist.entry([px[0], px[1], px[2]]).or_insert(0) += 1;
        }
    }

    if hist.is_empty() {
        return Vec::new();
    }

    let effective_target = target_count.clamp(1, hist.len());
    let entries: Vec<([u8; 3], u64)> = hist.into_iter().collect();
    let mut boxes = Vec::with_capacity(effective_target);
    boxes.push(MedianCutBox::from_entries(entries));

    while boxes.len() < effective_target {
        let mut best_idx = None;
        let mut best_var = -1.0f64;
        for (i, b) in boxes.iter().enumerate() {
            if !b.can_split() {
                continue;
            }
            let var = b.weighted_variance();
            if var > best_var {
                best_var = var;
                best_idx = Some(i);
            }
        }
        let Some(idx) = best_idx else {
            break;
        };
        let box_to_split = boxes.swap_remove(idx);
        let (left, right) = box_to_split.split();
        boxes.push(left);
        boxes.push(right);
    }

    let mut colors: Vec<[u8; 4]> = boxes.iter().map(|b| b.weighted_mean_rgba()).collect();
    colors.sort_unstable_by_key(|c| {
        let luma = 299u32 * (c[0] as u32) + 587u32 * (c[1] as u32) + 114u32 * (c[2] as u32);
        (luma, c[0], c[1], c[2])
    });
    colors.dedup();
    colors
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn insert_color_and_reset_to_default_work() {
        let mut lib = PaletteLibrary::default();
        let default_ms = lib.palette_by_id("ms-paint-28").unwrap().colors.clone();
        assert!(PaletteLibrary::is_builtin_palette_id("ms-paint-28"));

        // Insert, replace, and remove colors
        assert!(lib.insert_color("ms-paint-28", 1, [11, 22, 33]));
        assert_eq!(
            lib.palette_by_id("ms-paint-28").unwrap().colors[1],
            [11, 22, 33]
        );
        assert!(lib.set_color("ms-paint-28", 0, [44, 55, 66]));
        assert_eq!(
            lib.palette_by_id("ms-paint-28").unwrap().colors[0],
            [44, 55, 66]
        );
        assert!(lib.remove_color("ms-paint-28", 2));
        assert_ne!(lib.palette_by_id("ms-paint-28").unwrap().colors, default_ms);

        // Reset active built-in palette restores exact default colors and count
        assert!(lib.reset_palette_to_default("ms-paint-28"));
        assert_eq!(lib.palette_by_id("ms-paint-28").unwrap().colors, default_ms);

        // Custom palette is not built-in and cannot reset individually
        let custom_id = lib.create_palette(
            "Studio Custom",
            vec!["custom".to_string()],
            vec![[10, 20, 30]],
        );
        assert!(!PaletteLibrary::is_builtin_palette_id(&custom_id));
        assert!(!lib.reset_palette_to_default(&custom_id));
        assert!(lib.select_palette(&custom_id));

        // Reset all restores default library state and active palette
        let default_count = PaletteLibrary::default().palettes.len();
        lib.reset_all_to_default();
        assert_eq!(lib.palettes.len(), default_count);
        assert_eq!(lib.active_palette().id, "ms-paint-28");
        assert!(lib.palette_by_id(&custom_id).is_none());
    }
}
