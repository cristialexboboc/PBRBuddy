use crate::types::{
    DitherMode, ExtendedFilterOptions, PalettePreset, PixelizerMode, PosterizeMode, ResizeFilter,
    RetroFilterSettings,
};

const BAYER2: [[u8; 2]; 2] = [[0, 2], [3, 1]];

const BAYER4: [[u8; 4]; 4] = [
    [0, 8, 2, 10],
    [12, 4, 14, 6],
    [3, 11, 1, 9],
    [15, 7, 13, 5],
];

const BAYER8: [[u8; 8]; 8] = [
    [0, 32, 8, 40, 2, 34, 10, 42],
    [48, 16, 56, 24, 50, 18, 58, 26],
    [12, 44, 4, 36, 14, 46, 6, 38],
    [60, 28, 52, 20, 62, 30, 54, 22],
    [3, 35, 11, 43, 1, 33, 9, 41],
    [51, 19, 59, 27, 49, 17, 57, 25],
    [15, 47, 7, 39, 13, 45, 5, 37],
    [63, 31, 55, 23, 61, 29, 53, 21],
];

const HL1_PALETTE: [[u8; 3]; 16] = [
    [28, 30, 25],
    [54, 61, 48],
    [90, 99, 81],
    [140, 148, 130],
    [94, 59, 37],
    [139, 88, 54],
    [196, 122, 58],
    [226, 178, 107],
    [75, 41, 34],
    [154, 66, 43],
    [209, 104, 56],
    [230, 210, 80],
    [47, 72, 88],
    [77, 115, 138],
    [125, 180, 181],
    [107, 255, 154],
];

const PS1_PALETTE: [[u8; 3]; 32] = [
    [18, 16, 20],
    [42, 36, 40],
    [74, 64, 62],
    [118, 104, 96],
    [170, 152, 138],
    [224, 210, 192],
    [68, 36, 24],
    [116, 60, 36],
    [172, 96, 52],
    [220, 148, 88],
    [96, 42, 34],
    [164, 64, 46],
    [216, 104, 64],
    [240, 180, 96],
    [44, 58, 42],
    [76, 100, 66],
    [122, 150, 94],
    [182, 202, 126],
    [34, 48, 66],
    [58, 82, 110],
    [92, 128, 164],
    [144, 182, 212],
    [86, 62, 84],
    [138, 98, 128],
    [194, 148, 176],
    [64, 196, 144],
    [120, 248, 168],
    [248, 228, 120],
    [232, 104, 104],
    [104, 168, 232],
    [248, 248, 242],
    [8, 8, 10],
];

const PICO8_PALETTE: [[u8; 3]; 16] = [
    [0, 0, 0],
    [29, 43, 83],
    [126, 37, 83],
    [0, 135, 81],
    [171, 82, 54],
    [95, 87, 79],
    [194, 195, 199],
    [255, 241, 232],
    [255, 0, 77],
    [255, 163, 0],
    [255, 236, 39],
    [0, 228, 54],
    [41, 173, 255],
    [131, 118, 156],
    [255, 119, 168],
    [255, 204, 170],
];

const GAMEBOY_PALETTE: [[u8; 3]; 4] = [
    [15, 56, 15],
    [48, 98, 48],
    [139, 172, 15],
    [155, 188, 15],
];

/// Return the RGB8 color table for a `PalettePreset`.
pub fn palette_colors(preset: &PalettePreset) -> Vec<[u8; 3]> {
    match preset {
        PalettePreset::Hl1 => HL1_PALETTE.to_vec(),
        PalettePreset::Ps1 => PS1_PALETTE.to_vec(),
        PalettePreset::Pico8 => PICO8_PALETTE.to_vec(),
        PalettePreset::GameBoy => GAMEBOY_PALETTE.to_vec(),
        PalettePreset::Custom(colors) => colors.clone(),
    }
}

fn normalized_rgba_copy(src: &[u8], width: u32, height: u32) -> Vec<u8> {
    let count = (width as usize).saturating_mul(height as usize);
    let expected = count * 4;
    let mut out = vec![0u8; expected];
    let copy_len = src.len().min(expected);
    out[..copy_len].copy_from_slice(&src[..copy_len]);
    if copy_len < expected {
        for i in (copy_len / 4)..count {
            out[i * 4 + 3] = 255;
        }
    }
    out
}

/// Resize an RGBA8 buffer from `(src_w, src_h)` to `(dst_w, dst_h)` using `Nearest` or `Bilinear`.
pub fn resize_rgba(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    filter: ResizeFilter,
    seamless: bool,
) -> Vec<u8> {
    let dst_count = (dst_w as usize).saturating_mul(dst_h as usize);
    if dst_w == 0 || dst_h == 0 {
        return Vec::new();
    }
    if src_w == 0 || src_h == 0 {
        let mut out = vec![0u8; dst_count * 4];
        for px in out.chunks_exact_mut(4) {
            px[3] = 255;
        }
        return out;
    }

    let src_buf = normalized_rgba_copy(src, src_w, src_h);
    if src_w == dst_w && src_h == dst_h {
        return src_buf;
    }

    let mut out = vec![0u8; dst_count * 4];
    let sw_i = src_w as i64;
    let sh_i = src_h as i64;

    let sample = |x: i64, y: i64| -> [f32; 4] {
        let (wx, wy) = if seamless {
            (x.rem_euclid(sw_i) as usize, y.rem_euclid(sh_i) as usize)
        } else {
            (
                x.clamp(0, sw_i - 1) as usize,
                y.clamp(0, sh_i - 1) as usize,
            )
        };
        let idx = (wy * (src_w as usize) + wx) * 4;
        [
            src_buf[idx] as f32,
            src_buf[idx + 1] as f32,
            src_buf[idx + 2] as f32,
            src_buf[idx + 3] as f32,
        ]
    };

    match filter {
        ResizeFilter::Nearest => {
            for dy in 0..dst_h {
                let sy = ((dy as f32 * src_h as f32) / dst_h as f32).floor() as i64;
                for dx in 0..dst_w {
                    let sx = ((dx as f32 * src_w as f32) / dst_w as f32).floor() as i64;
                    let c = sample(sx, sy);
                    let idx = ((dy as usize) * (dst_w as usize) + (dx as usize)) * 4;
                    out[idx] = c[0].round().clamp(0.0, 255.0) as u8;
                    out[idx + 1] = c[1].round().clamp(0.0, 255.0) as u8;
                    out[idx + 2] = c[2].round().clamp(0.0, 255.0) as u8;
                    out[idx + 3] = c[3].round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        ResizeFilter::Bilinear => {
            let scale_x = src_w as f32 / dst_w as f32;
            let scale_y = src_h as f32 / dst_h as f32;
            for dy in 0..dst_h {
                let v = (dy as f32 + 0.5) * scale_y - 0.5;
                let y0 = v.floor() as i64;
                let fy = v - y0 as f32;
                for dx in 0..dst_w {
                    let u = (dx as f32 + 0.5) * scale_x - 0.5;
                    let x0 = u.floor() as i64;
                    let fx = u - x0 as f32;

                    let c00 = sample(x0, y0);
                    let c10 = sample(x0 + 1, y0);
                    let c01 = sample(x0, y0 + 1);
                    let c11 = sample(x0 + 1, y0 + 1);

                    let idx = ((dy as usize) * (dst_w as usize) + (dx as usize)) * 4;
                    for ch in 0..4 {
                        let top = c00[ch] + (c10[ch] - c00[ch]) * fx;
                        let bot = c01[ch] + (c11[ch] - c01[ch]) * fx;
                        let val = top + (bot - top) * fy;
                        out[idx + ch] = val.round().clamp(0.0, 255.0) as u8;
                    }
                }
            }
        }
    }

    out
}

/// Snap sampling grid to `pixel_size` virtual resolution blocks using the specified sampling mode.
pub fn apply_pixelizer_with_mode(
    src: &[u8],
    width: u32,
    height: u32,
    pixel_size: u32,
    mode: PixelizerMode,
) -> Vec<u8> {
    if width == 0 || height == 0 {
        return Vec::new();
    }
    let src_buf = normalized_rgba_copy(src, width, height);
    let pix = pixel_size.max(1);
    let block_x = ((width as f32 / pix as f32).round() as u32).max(1);
    let block_y = ((height as f32 / pix as f32).round() as u32).max(1);
    if block_x == 1 && block_y == 1 {
        return src_buf;
    }

    let mut out = vec![0u8; src_buf.len()];
    match mode {
        PixelizerMode::TopLeft => {
            for y in 0..height {
                let sy = (y / block_y) * block_y;
                for x in 0..width {
                    let sx = (x / block_x) * block_x;
                    let s_idx = ((sy as usize) * (width as usize) + (sx as usize)) * 4;
                    let d_idx = ((y as usize) * (width as usize) + (x as usize)) * 4;
                    out[d_idx..d_idx + 4].copy_from_slice(&src_buf[s_idx..s_idx + 4]);
                }
            }
        }
        PixelizerMode::BlockAverage => {
            let w_u = width as usize;
            let mut by0 = 0u32;
            while by0 < height {
                let by1 = (by0 + block_y).min(height);
                let mut bx0 = 0u32;
                while bx0 < width {
                    let bx1 = (bx0 + block_x).min(width);
                    let mut sum = [0u64; 4];
                    for y in by0..by1 {
                        let row = (y as usize) * w_u;
                        for x in bx0..bx1 {
                            let idx = (row + x as usize) * 4;
                            sum[0] += src_buf[idx] as u64;
                            sum[1] += src_buf[idx + 1] as u64;
                            sum[2] += src_buf[idx + 2] as u64;
                            sum[3] += src_buf[idx + 3] as u64;
                        }
                    }
                    let n = ((bx1 - bx0) as u64) * ((by1 - by0) as u64);
                    let half = n / 2;
                    let avg = [
                        ((sum[0] + half) / n) as u8,
                        ((sum[1] + half) / n) as u8,
                        ((sum[2] + half) / n) as u8,
                        ((sum[3] + half) / n) as u8,
                    ];
                    for y in by0..by1 {
                        let row = (y as usize) * w_u;
                        for x in bx0..bx1 {
                            let idx = (row + x as usize) * 4;
                            out[idx..idx + 4].copy_from_slice(&avg);
                        }
                    }
                    bx0 = bx1;
                }
                by0 = by1;
            }
        }
    }
    out
}

/// Snap sampling grid to `pixel_size` virtual resolution blocks and fill with nearest block sample.
pub fn apply_pixelizer(src: &[u8], width: u32, height: u32, pixel_size: u32) -> Vec<u8> {
    apply_pixelizer_with_mode(src, width, height, pixel_size, PixelizerMode::TopLeft)
}

/// Quantize RGB channels to `levels` uniform steps per channel (`< 2` is identity), preserving alpha.
pub fn apply_posterize(src: &[u8], width: u32, height: u32, levels: u8) -> Vec<u8> {
    if width == 0 || height == 0 {
        return Vec::new();
    }
    let mut out = normalized_rgba_copy(src, width, height);
    if levels < 2 {
        return out;
    }
    let max_q = (levels - 1) as f32;
    let mut lut = [0u8; 256];
    for (v, slot) in lut.iter_mut().enumerate() {
        let q = (v as f32 / 255.0 * max_q).round() / max_q;
        *slot = (q * 255.0).round().clamp(0.0, 255.0) as u8;
    }
    for px in out.chunks_exact_mut(4) {
        px[0] = lut[px[0] as usize];
        px[1] = lut[px[1] as usize];
        px[2] = lut[px[2] as usize];
    }
    out
}

/// Posterize RGBA8 RGB channels according to `PosterizeMode` (`Off`, `Rgb555`, `Rgb444`, `Levels(n)`).
pub fn apply_posterize_mode(src: &[u8], width: u32, height: u32, mode: PosterizeMode) -> Vec<u8> {
    apply_posterize(src, width, height, mode.levels())
}

#[inline]
fn nearest_palette_color(r: f32, g: f32, b: f32, palette: &[[u8; 3]]) -> [u8; 3] {
    let mut best = palette[0];
    let mut best_dist = f32::INFINITY;
    for &c in palette {
        let dr = r - c[0] as f32;
        let dg = g - c[1] as f32;
        let db = b - c[2] as f32;
        let d = dr * dr + dg * dg + db * db;
        if d < best_dist {
            best_dist = d;
            best = c;
        }
    }
    best
}

const COLOR_CACHE_SIZE: usize = 8192;
const COLOR_CACHE_MASK: usize = COLOR_CACHE_SIZE - 1;

struct NearestColorCache {
    keys: Box<[u32; COLOR_CACHE_SIZE]>,
    vals: Box<[[u8; 3]; COLOR_CACHE_SIZE]>,
}

impl NearestColorCache {
    fn new() -> Self {
        let keys: Box<[u32; COLOR_CACHE_SIZE]> = vec![0u32; COLOR_CACHE_SIZE]
            .into_boxed_slice()
            .try_into()
            .expect("color cache keys size");
        let vals: Box<[[u8; 3]; COLOR_CACHE_SIZE]> = vec![[0u8; 3]; COLOR_CACHE_SIZE]
            .into_boxed_slice()
            .try_into()
            .expect("color cache vals size");
        Self { keys, vals }
    }

    #[inline]
    fn lookup_i32(&mut self, ri: i32, gi: i32, bi: i32, palette: &[[u8; 3]]) -> [u8; 3] {
        let ru = (ri + 128) as u32;
        let gu = (gi + 128) as u32;
        let bu = (bi + 128) as u32;
        let slot = ((ru.wrapping_mul(73_856_093)
            ^ gu.wrapping_mul(19_349_663)
            ^ bu.wrapping_mul(83_492_791)) as usize)
            & COLOR_CACHE_MASK;
        let key = 0x8000_0000u32 | (ru << 18) | (gu << 9) | bu;
        if self.keys[slot] == key {
            return self.vals[slot];
        }
        let c = nearest_palette_color(ri as f32, gi as f32, bi as f32, palette);
        self.keys[slot] = key;
        self.vals[slot] = c;
        c
    }

    #[inline]
    fn lookup(&mut self, r: f32, g: f32, b: f32, palette: &[[u8; 3]]) -> [u8; 3] {
        if r >= -128.0 && r <= 383.0 && g >= -128.0 && g <= 383.0 && b >= -128.0 && b <= 383.0 {
            let ri = r.round() as i32;
            let gi = g.round() as i32;
            let bi = b.round() as i32;
            let ru = (ri + 128) as u32;
            let gu = (gi + 128) as u32;
            let bu = (bi + 128) as u32;
            let slot = ((ru.wrapping_mul(73_856_093)
                ^ gu.wrapping_mul(19_349_663)
                ^ bu.wrapping_mul(83_492_791)) as usize)
                & COLOR_CACHE_MASK;
            let key = 0x8000_0000u32 | (ru << 18) | (gu << 9) | bu;
            if self.keys[slot] == key {
                return self.vals[slot];
            }
            let c = nearest_palette_color(ri as f32, gi as f32, bi as f32, palette);
            self.keys[slot] = key;
            self.vals[slot] = c;
            c
        } else {
            nearest_palette_color(r, g, b, palette)
        }
    }
}

/// Quantize and optionally dither an RGBA8 image into `palette`, preserving alpha.
pub fn apply_palette_dither(
    src: &[u8],
    width: u32,
    height: u32,
    palette: &[[u8; 3]],
    mode: DitherMode,
    strength: f32,
) -> Vec<u8> {
    apply_palette_dither_ex(src, width, height, palette, mode, strength, false)
}

/// Quantize and optionally dither an RGBA8 image into `palette`, preserving alpha, with optional
/// horizontal seamless error-diffusion wrapping for `FloydSteinberg` and `Atkinson`.
pub fn apply_palette_dither_ex(
    src: &[u8],
    width: u32,
    height: u32,
    palette: &[[u8; 3]],
    mode: DitherMode,
    strength: f32,
    seamless_wrap: bool,
) -> Vec<u8> {
    if width == 0 || height == 0 {
        return Vec::new();
    }
    let mut out = normalized_rgba_copy(src, width, height);
    if palette.is_empty() {
        return out;
    }
    let str_clamped = if strength.is_finite() {
        strength.clamp(0.0, 2.0)
    } else {
        0.65
    };

    let w = width as usize;
    let h = height as usize;
    let mut cache = NearestColorCache::new();

    match mode {
        DitherMode::FloydSteinberg | DitherMode::Atkinson => {
            let mut work = vec![0.0f32; w * h * 3];
            for i in 0..(w * h) {
                work[i * 3] = out[i * 4] as f32;
                work[i * 3 + 1] = out[i * 4 + 1] as f32;
                work[i * 3 + 2] = out[i * 4 + 2] as f32;
            }

            if seamless_wrap {
                let diffuse_wrap = |work: &mut [f32],
                                    nx: isize,
                                    ny: isize,
                                    er: f32,
                                    eg: f32,
                                    eb: f32,
                                    weight: f32| {
                    if ny < 0 || ny >= h as isize {
                        return;
                    }
                    let wx = nx.rem_euclid(w as isize) as usize;
                    let k = (ny as usize * w + wx) * 3;
                    work[k] += er * weight;
                    work[k + 1] += eg * weight;
                    work[k + 2] += eb * weight;
                };

                let warm_steps = 16usize;
                let start_x = (w - (warm_steps % w)) % w;
                let mut row_err = vec![[0.0f32; 3]; w];

                for y in 0..h {
                    let mut c1 = [0.0f32; 3];
                    let mut c2 = [0.0f32; 3];
                    for k in 0..warm_steps {
                        let sx = (start_x + k) % w;
                        let j = (y * w + sx) * 3;
                        let old_r = work[j] + c1[0];
                        let old_g = work[j + 1] + c1[1];
                        let old_b = work[j + 2] + c1[2];
                        let [nr, ng, nb] = cache.lookup(old_r, old_g, old_b, palette);
                        let er = (old_r - nr as f32) * str_clamped;
                        let eg = (old_g - ng as f32) * str_clamped;
                        let eb = (old_b - nb as f32) * str_clamped;
                        if mode == DitherMode::FloydSteinberg {
                            let wt = 7.0 / 16.0;
                            c1 = [er * wt, eg * wt, eb * wt];
                        } else {
                            let wt = 1.0 / 8.0;
                            c1 = [c2[0] + er * wt, c2[1] + eg * wt, c2[2] + eb * wt];
                            c2 = [er * wt, eg * wt, eb * wt];
                        }
                    }

                    row_err.fill([0.0f32; 3]);
                    row_err[0][0] += c1[0];
                    row_err[0][1] += c1[1];
                    row_err[0][2] += c1[2];
                    if w > 1 {
                        row_err[1][0] += c2[0];
                        row_err[1][1] += c2[1];
                        row_err[1][2] += c2[2];
                    }

                    let yi = y as isize;
                    for x in 0..w {
                        let j = (y * w + x) * 3;
                        let old_r = work[j] + row_err[x][0];
                        let old_g = work[j + 1] + row_err[x][1];
                        let old_b = work[j + 2] + row_err[x][2];
                        let [nr, ng, nb] = cache.lookup(old_r, old_g, old_b, palette);
                        let o_idx = (y * w + x) * 4;
                        out[o_idx] = nr;
                        out[o_idx + 1] = ng;
                        out[o_idx + 2] = nb;

                        let er = (old_r - nr as f32) * str_clamped;
                        let eg = (old_g - ng as f32) * str_clamped;
                        let eb = (old_b - nb as f32) * str_clamped;
                        let xi = x as isize;
                        if mode == DitherMode::FloydSteinberg {
                            if x + 1 < w {
                                let wt = 7.0 / 16.0;
                                row_err[x + 1][0] += er * wt;
                                row_err[x + 1][1] += eg * wt;
                                row_err[x + 1][2] += eb * wt;
                            }
                            diffuse_wrap(&mut work, xi - 1, yi + 1, er, eg, eb, 3.0 / 16.0);
                            diffuse_wrap(&mut work, xi, yi + 1, er, eg, eb, 5.0 / 16.0);
                            diffuse_wrap(&mut work, xi + 1, yi + 1, er, eg, eb, 1.0 / 16.0);
                        } else {
                            let wt = 1.0 / 8.0;
                            if x + 1 < w {
                                row_err[x + 1][0] += er * wt;
                                row_err[x + 1][1] += eg * wt;
                                row_err[x + 1][2] += eb * wt;
                            }
                            if x + 2 < w {
                                row_err[x + 2][0] += er * wt;
                                row_err[x + 2][1] += eg * wt;
                                row_err[x + 2][2] += eb * wt;
                            }
                            diffuse_wrap(&mut work, xi - 1, yi + 1, er, eg, eb, wt);
                            diffuse_wrap(&mut work, xi, yi + 1, er, eg, eb, wt);
                            diffuse_wrap(&mut work, xi + 1, yi + 1, er, eg, eb, wt);
                            diffuse_wrap(&mut work, xi, yi + 2, er, eg, eb, wt);
                        }
                    }
                }
            } else {
                let diffuse = |work: &mut [f32],
                               nx: isize,
                               ny: isize,
                               er: f32,
                               eg: f32,
                               eb: f32,
                               weight: f32| {
                    if nx < 0 || nx >= w as isize || ny < 0 || ny >= h as isize {
                        return;
                    }
                    let k = (ny as usize * w + nx as usize) * 3;
                    work[k] += er * weight;
                    work[k + 1] += eg * weight;
                    work[k + 2] += eb * weight;
                };

                for y in 0..h {
                    for x in 0..w {
                        let j = (y * w + x) * 3;
                        let old_r = work[j];
                        let old_g = work[j + 1];
                        let old_b = work[j + 2];
                        let [nr, ng, nb] = cache.lookup(old_r, old_g, old_b, palette);
                        let o_idx = (y * w + x) * 4;
                        out[o_idx] = nr;
                        out[o_idx + 1] = ng;
                        out[o_idx + 2] = nb;

                        let er = (old_r - nr as f32) * str_clamped;
                        let eg = (old_g - ng as f32) * str_clamped;
                        let eb = (old_b - nb as f32) * str_clamped;

                        let xi = x as isize;
                        let yi = y as isize;
                        if mode == DitherMode::FloydSteinberg {
                            diffuse(&mut work, xi + 1, yi, er, eg, eb, 7.0 / 16.0);
                            diffuse(&mut work, xi - 1, yi + 1, er, eg, eb, 3.0 / 16.0);
                            diffuse(&mut work, xi, yi + 1, er, eg, eb, 5.0 / 16.0);
                            diffuse(&mut work, xi + 1, yi + 1, er, eg, eb, 1.0 / 16.0);
                        } else {
                            let wt = 1.0 / 8.0;
                            diffuse(&mut work, xi + 1, yi, er, eg, eb, wt);
                            diffuse(&mut work, xi + 2, yi, er, eg, eb, wt);
                            diffuse(&mut work, xi - 1, yi + 1, er, eg, eb, wt);
                            diffuse(&mut work, xi, yi + 1, er, eg, eb, wt);
                            diffuse(&mut work, xi + 1, yi + 1, er, eg, eb, wt);
                            diffuse(&mut work, xi, yi + 2, er, eg, eb, wt);
                        }
                    }
                }
            }
        }
        DitherMode::None => {
            for px in out.chunks_exact_mut(4) {
                let [nr, ng, nb] =
                    cache.lookup_i32(px[0] as i32, px[1] as i32, px[2] as i32, palette);
                px[0] = nr;
                px[1] = ng;
                px[2] = nb;
            }
        }
        DitherMode::Bayer2x2 => {
            let spread = 64.0 * str_clamped;
            let mut table = [[0.0f32; 2]; 2];
            for y in 0..2 {
                for x in 0..2 {
                    table[y][x] = (BAYER2[y][x] as f32 / 4.0 - 0.5) * spread;
                }
            }
            let row_bytes = w * 4;
            for (y, row) in out.chunks_exact_mut(row_bytes).enumerate() {
                let offsets = &table[y & 1];
                for (x, px) in row.chunks_exact_mut(4).enumerate() {
                    let off = offsets[x & 1];
                    let [nr, ng, nb] = cache.lookup(
                        px[0] as f32 + off,
                        px[1] as f32 + off,
                        px[2] as f32 + off,
                        palette,
                    );
                    px[0] = nr;
                    px[1] = ng;
                    px[2] = nb;
                }
            }
        }
        DitherMode::Bayer4x4 => {
            let spread = 64.0 * str_clamped;
            let mut table = [[0.0f32; 4]; 4];
            for y in 0..4 {
                for x in 0..4 {
                    table[y][x] = (BAYER4[y][x] as f32 / 16.0 - 0.5) * spread;
                }
            }
            let row_bytes = w * 4;
            for (y, row) in out.chunks_exact_mut(row_bytes).enumerate() {
                let offsets = &table[y & 3];
                for (x, px) in row.chunks_exact_mut(4).enumerate() {
                    let off = offsets[x & 3];
                    let [nr, ng, nb] = cache.lookup(
                        px[0] as f32 + off,
                        px[1] as f32 + off,
                        px[2] as f32 + off,
                        palette,
                    );
                    px[0] = nr;
                    px[1] = ng;
                    px[2] = nb;
                }
            }
        }
        DitherMode::Bayer8x8 => {
            let spread = 64.0 * str_clamped;
            let mut table = [[0.0f32; 8]; 8];
            for y in 0..8 {
                for x in 0..8 {
                    table[y][x] = (BAYER8[y][x] as f32 / 64.0 - 0.5) * spread;
                }
            }
            let row_bytes = w * 4;
            for (y, row) in out.chunks_exact_mut(row_bytes).enumerate() {
                let offsets = &table[y & 7];
                for (x, px) in row.chunks_exact_mut(4).enumerate() {
                    let off = offsets[x & 7];
                    let [nr, ng, nb] = cache.lookup(
                        px[0] as f32 + off,
                        px[1] as f32 + off,
                        px[2] as f32 + off,
                        palette,
                    );
                    px[0] = nr;
                    px[1] = ng;
                    px[2] = nb;
                }
            }
        }
        DitherMode::BlueNoiseOrdered => {
            let spread = 64.0 * str_clamped;
            let row_bytes = w * 4;
            for (y, row) in out.chunks_exact_mut(row_bytes).enumerate() {
                let yf = 0.005_837_15f32 * y as f32;
                for (x, px) in row.chunks_exact_mut(4).enumerate() {
                    let ign = (52.982_918f32 * (0.067_110_56f32 * x as f32 + yf).fract()).fract();
                    let off = (ign - 0.5) * spread;
                    let [nr, ng, nb] = cache.lookup(
                        px[0] as f32 + off,
                        px[1] as f32 + off,
                        px[2] as f32 + off,
                        palette,
                    );
                    px[0] = nr;
                    px[1] = ng;
                    px[2] = nb;
                }
            }
        }
    }

    out
}

/// Dilate opaque (`alpha > 0`) UV islands outward into `alpha == 0` pixels for `radius_px`
/// 8-connected steps, wrapping edges when `seamless` is true.
///
/// Uses a multi-source BFS frontier with a packed bitset so complexity is `O(W*H + frontier*radius)`
/// without per-step full-buffer clones.
pub fn apply_uv_dilation(
    rgba: &[u8],
    width: u32,
    height: u32,
    radius_px: u32,
    seamless: bool,
) -> Vec<u8> {
    if width == 0 || height == 0 {
        return Vec::new();
    }
    let mut cur = normalized_rgba_copy(rgba, width, height);
    if radius_px == 0 {
        return cur;
    }

    let w_i = width as i64;
    let h_i = height as i64;
    let w_u = width as usize;
    let count = (width as usize).saturating_mul(height as usize);
    let mut queued = vec![0u64; count.div_ceil(64)];
    let mut frontier: Vec<u32> = Vec::new();

    #[inline]
    fn is_queued(bits: &[u64], idx: usize) -> bool {
        (bits[idx >> 6] & (1u64 << (idx & 63))) != 0
    }
    #[inline]
    fn set_queued(bits: &mut [u64], idx: usize) {
        bits[idx >> 6] |= 1u64 << (idx & 63);
    }

    // Seed initial frontier with transparent pixels adjacent to any opaque pixel.
    for y in 0..h_i {
        for x in 0..w_i {
            let p_idx = y as usize * w_u + x as usize;
            if cur[p_idx * 4 + 3] == 0 {
                continue;
            }
            for dy in -1..=1 {
                for dx in -1..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let nx = x + dx;
                    let ny = y + dy;
                    let (wx, wy) = if seamless {
                        (nx.rem_euclid(w_i) as usize, ny.rem_euclid(h_i) as usize)
                    } else if nx < 0 || nx >= w_i || ny < 0 || ny >= h_i {
                        continue;
                    } else {
                        (nx as usize, ny as usize)
                    };
                    let n_idx = wy * w_u + wx;
                    if cur[n_idx * 4 + 3] == 0 && !is_queued(&queued, n_idx) {
                        set_queued(&mut queued, n_idx);
                        frontier.push(n_idx as u32);
                    }
                }
            }
        }
    }

    let mut next_frontier: Vec<u32> = Vec::new();
    let mut updates: Vec<(usize, [u8; 4])> = Vec::new();

    for _step in 0..radius_px {
        if frontier.is_empty() {
            break;
        }
        next_frontier.clear();
        updates.clear();

        for &p_u32 in &frontier {
            let p_idx = p_u32 as usize;
            let x = (p_idx % w_u) as i64;
            let y = (p_idx / w_u) as i64;

            let mut sum_r = 0u32;
            let mut sum_g = 0u32;
            let mut sum_b = 0u32;
            let mut n_count = 0u32;

            for dy in -1..=1 {
                for dx in -1..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let nx = x + dx;
                    let ny = y + dy;
                    let (wx, wy) = if seamless {
                        (nx.rem_euclid(w_i) as usize, ny.rem_euclid(h_i) as usize)
                    } else if nx < 0 || nx >= w_i || ny < 0 || ny >= h_i {
                        continue;
                    } else {
                        (nx as usize, ny as usize)
                    };
                    let n_idx = wy * w_u + wx;
                    let n_off = n_idx * 4;
                    if cur[n_off + 3] > 0 {
                        sum_r += cur[n_off] as u32;
                        sum_g += cur[n_off + 1] as u32;
                        sum_b += cur[n_off + 2] as u32;
                        n_count += 1;
                    } else if !is_queued(&queued, n_idx) {
                        set_queued(&mut queued, n_idx);
                        next_frontier.push(n_idx as u32);
                    }
                }
            }

            if n_count > 0 {
                updates.push((
                    p_idx,
                    [
                        (sum_r / n_count) as u8,
                        (sum_g / n_count) as u8,
                        (sum_b / n_count) as u8,
                        255,
                    ],
                ));
            }
        }

        for &(p_idx, px) in &updates {
            let off = p_idx * 4;
            cur[off..off + 4].copy_from_slice(&px);
        }
        std::mem::swap(&mut frontier, &mut next_frontier);
    }

    cur
}

/// Cross-blend opposite edges with smooth cosine falloff so textures tile seamlessly.
pub fn make_tileable(rgba: &[u8], width: u32, height: u32, blend_width: f32) -> Vec<u8> {
    if width == 0 || height == 0 {
        return Vec::new();
    }
    let src = normalized_rgba_copy(rgba, width, height);
    let w = width as usize;
    let h = height as usize;
    if w < 2 && h < 2 {
        return src;
    }

    let bw = if blend_width.is_finite() {
        blend_width.clamp(0.02, 0.5)
    } else {
        0.2
    };

    let edge_weight = |i: usize, len: usize| -> f32 {
        if len <= 1 {
            return 0.0;
        }
        let u = i as f32 / (len - 1) as f32;
        let d = u.min(1.0 - u);
        if d >= bw {
            0.0
        } else {
            let t = d / bw;
            0.5 * (1.0 + (t * std::f32::consts::PI).cos())
        }
    };

    // Pass 1: Horizontal edge cross-blend
    let mut pass1 = vec![0u8; src.len()];
    let half_w = w / 2;
    for y in 0..h {
        for x in 0..w {
            let wt = edge_weight(x, w);
            let p0 = (y * w + x) * 4;
            if wt <= 1e-6 {
                pass1[p0..p0 + 4].copy_from_slice(&src[p0..p0 + 4]);
            } else {
                let sx = (x + half_w) % w;
                let p1 = (y * w + sx) * 4;
                for c in 0..4 {
                    let v = src[p0 + c] as f32 * (1.0 - wt) + src[p1 + c] as f32 * wt;
                    pass1[p0 + c] = v.round().clamp(0.0, 255.0) as u8;
                }
            }
        }
    }

    // Pass 2: Vertical edge cross-blend
    let mut out = vec![0u8; src.len()];
    let half_h = h / 2;
    for y in 0..h {
        let wt = edge_weight(y, h);
        for x in 0..w {
            let p0 = (y * w + x) * 4;
            if wt <= 1e-6 {
                out[p0..p0 + 4].copy_from_slice(&pass1[p0..p0 + 4]);
            } else {
                let sy = (y + half_h) % h;
                let p1 = (sy * w + x) * 4;
                for c in 0..4 {
                    let v = pass1[p0 + c] as f32 * (1.0 - wt) + pass1[p1 + c] as f32 * wt;
                    out[p0 + c] = v.round().clamp(0.0, 255.0) as u8;
                }
            }
        }
    }
    out
}

fn rgb_to_hsl(r: f32, g: f32, b: f32) -> (f32, f32, f32) {
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let l = 0.5 * (max + min);
    let d = max - min;
    if d < 1e-6 {
        return (0.0, 0.0, l);
    }
    let s = if l > 0.5 {
        d / (2.0 - max - min).max(1e-6)
    } else {
        d / (max + min).max(1e-6)
    };
    let mut h = if (max - r).abs() < 1e-6 {
        (g - b) / d + if g < b { 6.0 } else { 0.0 }
    } else if (max - g).abs() < 1e-6 {
        (b - r) / d + 2.0
    } else {
        (r - g) / d + 4.0
    };
    h /= 6.0;
    (h, s.clamp(0.0, 1.0), l.clamp(0.0, 1.0))
}

fn hue_to_rgb(p: f32, q: f32, mut t: f32) -> f32 {
    if t < 0.0 {
        t += 1.0;
    }
    if t > 1.0 {
        t -= 1.0;
    }
    if t < 1.0 / 6.0 {
        return p + (q - p) * 6.0 * t;
    }
    if t < 0.5 {
        return q;
    }
    if t < 2.0 / 3.0 {
        return p + (q - p) * (2.0 / 3.0 - t) * 6.0;
    }
    p
}

fn hsl_to_rgb(h: f32, s: f32, l: f32) -> (f32, f32, f32) {
    if s <= 1e-6 {
        return (l, l, l);
    }
    let q = if l < 0.5 {
        l * (1.0 + s)
    } else {
        l + s - l * s
    };
    let p = 2.0 * l - q;
    (
        hue_to_rgb(p, q, h + 1.0 / 3.0),
        hue_to_rgb(p, q, h),
        hue_to_rgb(p, q, h - 1.0 / 3.0),
    )
}

/// Adjust Hue (degrees), Saturation multiplier, and Lightness offset on RGBA8 pixels.
pub fn adjust_hsl(rgba: &[u8], hue_deg: f32, sat_mul: f32, light_offset: f32) -> Vec<u8> {
    let mut out = rgba.to_vec();
    let h_shift = if hue_deg.is_finite() {
        hue_deg / 360.0
    } else {
        0.0
    };
    let s_mul = if sat_mul.is_finite() {
        sat_mul.clamp(0.0, 4.0)
    } else {
        1.0
    };
    let l_off = if light_offset.is_finite() {
        light_offset.clamp(-1.0, 1.0)
    } else {
        0.0
    };
    for px in out.chunks_exact_mut(4) {
        let (h, s, l) = rgb_to_hsl(px[0] as f32 / 255.0, px[1] as f32 / 255.0, px[2] as f32 / 255.0);
        let nh = (h + h_shift).rem_euclid(1.0);
        let ns = (s * s_mul).clamp(0.0, 1.0);
        let nl = (l + l_off).clamp(0.0, 1.0);
        let (nr, ng, nb) = hsl_to_rgb(nh, ns, nl);
        px[0] = (nr.clamp(0.0, 1.0) * 255.0).round() as u8;
        px[1] = (ng.clamp(0.0, 1.0) * 255.0).round() as u8;
        px[2] = (nb.clamp(0.0, 1.0) * 255.0).round() as u8;
    }
    out
}

/// Remap tonal levels (`in_black..=in_white` and `gamma`) on RGBA8 RGB channels, preserving alpha.
pub fn apply_levels(rgba: &[u8], in_black: f32, gamma: f32, in_white: f32) -> Vec<u8> {
    let mut out = rgba.to_vec();
    let b = if in_black.is_finite() {
        in_black.clamp(0.0, 0.98)
    } else {
        0.0
    };
    let w = if in_white.is_finite() {
        in_white.clamp(b + 0.01, 1.0)
    } else {
        1.0
    };
    let g = if gamma.is_finite() {
        gamma.clamp(0.05, 5.0)
    } else {
        1.0
    };
    let inv_gamma = 1.0 / g;
    let range = (w - b).max(0.01);

    let mut lut = [0u8; 256];
    for (i, entry) in lut.iter_mut().enumerate() {
        let norm = ((i as f32 / 255.0 - b) / range).clamp(0.0, 1.0);
        let mapped = norm.powf(inv_gamma).clamp(0.0, 1.0);
        *entry = (mapped * 255.0).round() as u8;
    }

    for px in out.chunks_exact_mut(4) {
        px[0] = lut[px[0] as usize];
        px[1] = lut[px[1] as usize];
        px[2] = lut[px[2] as usize];
    }
    out
}

/// 3x3 unsharp-mask sharpen filter on RGBA8 pixels.
pub fn apply_sharpen(
    rgba: &[u8],
    width: u32,
    height: u32,
    amount: f32,
    seamless: bool,
) -> Vec<u8> {
    if width == 0 || height == 0 {
        return Vec::new();
    }
    let src = normalized_rgba_copy(rgba, width, height);
    let amt = if amount.is_finite() {
        amount.clamp(0.0, 4.0)
    } else {
        0.0
    };
    if amt <= 1e-6 {
        return src;
    }

    let w_i = width as i64;
    let h_i = height as i64;
    let w_u = width as usize;
    let mut out = src.clone();

    let sample = |x: i64, y: i64| -> [f32; 3] {
        let (wx, wy) = if seamless {
            (x.rem_euclid(w_i) as usize, y.rem_euclid(h_i) as usize)
        } else {
            (x.clamp(0, w_i - 1) as usize, y.clamp(0, h_i - 1) as usize)
        };
        let p = (wy * w_u + wx) * 4;
        [src[p] as f32, src[p + 1] as f32, src[p + 2] as f32]
    };

    for y in 0..h_i {
        for x in 0..w_i {
            let c = sample(x, y);
            let n = sample(x, y - 1);
            let s = sample(x, y + 1);
            let l = sample(x - 1, y);
            let r = sample(x + 1, y);
            let p = (y as usize * w_u + x as usize) * 4;
            for ch in 0..3 {
                let lap = c[ch] * 4.0 - (n[ch] + s[ch] + l[ch] + r[ch]);
                let v = (c[ch] + lap * amt * 0.25).clamp(0.0, 255.0);
                out[p + ch] = v.round() as u8;
            }
        }
    }
    out
}

/// Fast separable 1D Gaussian blur on RGBA8 pixels.
pub fn apply_gaussian_blur(
    rgba: &[u8],
    width: u32,
    height: u32,
    radius: u32,
    seamless: bool,
) -> Vec<u8> {
    if width == 0 || height == 0 {
        return Vec::new();
    }
    let src = normalized_rgba_copy(rgba, width, height);
    if radius == 0 {
        return src;
    }

    let r = radius.min(32) as isize;
    let sigma = (radius as f32 * 0.5).max(0.6);
    let two_sig2 = 2.0 * sigma * sigma;
    let mut kernel = Vec::with_capacity((2 * r + 1) as usize);
    let mut k_sum = 0.0f32;
    for d in -r..=r {
        let w = (-(d * d) as f32 / two_sig2).exp();
        kernel.push(w);
        k_sum += w;
    }
    for w in &mut kernel {
        *w /= k_sum;
    }

    let w_u = width as usize;
    let h_u = height as usize;
    let w_i = width as isize;
    let h_i = height as isize;

    let mut temp = vec![0.0f32; w_u * h_u * 4];
    for y in 0..h_u {
        for x in 0..w_u {
            let mut acc = [0.0f32; 4];
            for (k_i, &kw) in kernel.iter().enumerate() {
                let dx = k_i as isize - r;
                let sx = if seamless {
                    (x as isize + dx).rem_euclid(w_i) as usize
                } else {
                    (x as isize + dx).clamp(0, w_i - 1) as usize
                };
                let p = (y * w_u + sx) * 4;
                for c in 0..4 {
                    acc[c] += src[p + c] as f32 * kw;
                }
            }
            let dp = (y * w_u + x) * 4;
            temp[dp..dp + 4].copy_from_slice(&acc);
        }
    }

    let mut out = vec![0u8; w_u * h_u * 4];
    for y in 0..h_u {
        for x in 0..w_u {
            let mut acc = [0.0f32; 4];
            for (k_i, &kw) in kernel.iter().enumerate() {
                let dy = k_i as isize - r;
                let sy = if seamless {
                    (y as isize + dy).rem_euclid(h_i) as usize
                } else {
                    (y as isize + dy).clamp(0, h_i - 1) as usize
                };
                let p = (sy * w_u + x) * 4;
                for c in 0..4 {
                    acc[c] += temp[p + c] * kw;
                }
            }
            let dp = (y * w_u + x) * 4;
            for c in 0..4 {
                out[dp + c] = acc[c].round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

/// Directional emboss/bevel relief filter on RGBA8 pixels.
pub fn apply_emboss(
    rgba: &[u8],
    width: u32,
    height: u32,
    strength: f32,
    angle_deg: f32,
    seamless: bool,
) -> Vec<u8> {
    if width == 0 || height == 0 {
        return Vec::new();
    }
    let src = normalized_rgba_copy(rgba, width, height);
    let str_c = if strength.is_finite() {
        strength.clamp(0.0, 8.0)
    } else {
        0.0
    };
    if str_c <= 1e-6 {
        return src;
    }

    let ang = if angle_deg.is_finite() {
        angle_deg.to_radians()
    } else {
        45.0f32.to_radians()
    };
    let dx = ang.cos();
    let dy = ang.sin();

    let w_i = width as i64;
    let h_i = height as i64;
    let w_u = width as usize;
    let mut out = src.clone();

    let sample_luma = |x: i64, y: i64| -> f32 {
        let (wx, wy) = if seamless {
            (x.rem_euclid(w_i) as usize, y.rem_euclid(h_i) as usize)
        } else {
            (x.clamp(0, w_i - 1) as usize, y.clamp(0, h_i - 1) as usize)
        };
        let p = (wy * w_u + wx) * 4;
        0.299 * src[p] as f32 + 0.587 * src[p + 1] as f32 + 0.114 * src[p + 2] as f32
    };

    let sample_luma_bilinear = |fx: f32, fy: f32| -> f32 {
        let x0 = fx.floor() as i64;
        let y0 = fy.floor() as i64;
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let l00 = sample_luma(x0, y0);
        let l10 = sample_luma(x0 + 1, y0);
        let l01 = sample_luma(x0, y0 + 1);
        let l11 = sample_luma(x0 + 1, y0 + 1);
        let top = l00 + (l10 - l00) * tx;
        let bot = l01 + (l11 - l01) * tx;
        top + (bot - top) * ty
    };

    for y in 0..h_i {
        let yf = y as f32;
        for x in 0..w_i {
            let xf = x as f32;
            let l_pos = sample_luma_bilinear(xf + dx, yf + dy);
            let l_neg = sample_luma_bilinear(xf - dx, yf - dy);
            let relief = (l_pos - l_neg) * str_c * 0.5;
            let p = (y as usize * w_u + x as usize) * 4;
            for c in 0..3 {
                out[p + c] = (src[p + c] as f32 + relief).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

#[inline]
fn hash_noise(x: u32, y: u32, ch: u32, seed: u32) -> f32 {
    let mut n = x
        .wrapping_mul(374_761_393)
        .wrapping_add(y.wrapping_mul(668_265_263))
        .wrapping_add(ch.wrapping_mul(1_442_695_041))
        .wrapping_add((seed ^ 0x9E37_79B9).wrapping_mul(2_246_822_519));
    n ^= 0x85EB_CA6B;
    n = (n ^ (n >> 13)).wrapping_mul(1_274_126_177);
    n ^= n >> 16;
    ((n & 0x00FF_FFFF) as f32 / 16_777_215.0) * 2.0 - 1.0
}

/// Deterministic procedural film grain / noise on RGBA8 pixels.
pub fn apply_noise(
    rgba: &[u8],
    width: u32,
    height: u32,
    amount: f32,
    monochrome: bool,
    seed: u32,
) -> Vec<u8> {
    if width == 0 || height == 0 {
        return Vec::new();
    }
    let mut out = normalized_rgba_copy(rgba, width, height);
    let amt = if amount.is_finite() {
        amount.clamp(0.0, 1.0)
    } else {
        0.0
    };
    if amt <= 1e-6 {
        return out;
    }

    let amp = amt * 64.0;
    let w_u = width as usize;
    for y in 0..height {
        for x in 0..width {
            let p = (y as usize * w_u + x as usize) * 4;
            if monochrome {
                let n = hash_noise(x, y, 0, seed) * amp;
                for c in 0..3 {
                    out[p + c] = (out[p + c] as f32 + n).round().clamp(0.0, 255.0) as u8;
                }
            } else {
                for c in 0..3 {
                    let n = hash_noise(x, y, c as u32, seed) * amp;
                    out[p + c] = (out[p + c] as f32 + n).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
    }
    out
}

/// Apply all enabled `ExtendedFilterOptions` in deterministic order.
pub fn apply_extended_filters(
    rgba: &[u8],
    width: u32,
    height: u32,
    opts: &ExtendedFilterOptions,
    seamless: bool,
) -> Vec<u8> {
    if width == 0 || height == 0 {
        return Vec::new();
    }
    let mut o = opts.clone();
    o.sanitize_finite();

    let mut cur = normalized_rgba_copy(rgba, width, height);
    if o.tileable_enabled {
        cur = make_tileable(&cur, width, height, o.tileable_blend_width);
    }
    if o.hsl_enabled {
        cur = adjust_hsl(&cur, o.hue_deg, o.sat_mul, o.light_offset);
    }
    if o.levels_enabled {
        cur = apply_levels(&cur, o.in_black, o.gamma, o.in_white);
    }
    if o.blur_enabled && o.blur_radius > 0 {
        cur = apply_gaussian_blur(&cur, width, height, o.blur_radius, seamless);
    }
    if o.sharpen_enabled && o.sharpen_amount > 0.0 {
        cur = apply_sharpen(&cur, width, height, o.sharpen_amount, seamless);
    }
    if o.emboss_enabled && o.emboss_strength > 0.0 {
        cur = apply_emboss(
            &cur,
            width,
            height,
            o.emboss_strength,
            o.emboss_angle_deg,
            seamless,
        );
    }
    if o.noise_enabled && o.noise_amount > 0.0 {
        cur = apply_noise(
            &cur,
            width,
            height,
            o.noise_amount,
            o.noise_monochrome,
            o.noise_seed,
        );
    }
    cur
}

/// Apply the full retro filter pipeline in deterministic order:
/// optional resize -> pixelizer -> posterize -> palette/dither -> UV dilation.
pub fn apply_retro_filters(
    src: &[u8],
    width: u32,
    height: u32,
    settings: &RetroFilterSettings,
) -> (Vec<u8>, u32, u32) {
    let mut s = settings.clone();
    s.sanitize_finite();

    let mut cur_w = width;
    let mut cur_h = height;
    let mut cur = normalized_rgba_copy(src, cur_w, cur_h);

    if let Some((tw, th)) = s.target_size {
        if tw > 0 && th > 0 && (tw != cur_w || th != cur_h) {
            cur = resize_rgba(&cur, cur_w, cur_h, tw, th, s.resize_filter, s.seamless_wrap);
            cur_w = tw;
            cur_h = th;
        }
    }

    if s.pixelizer_enabled {
        cur = apply_pixelizer_with_mode(&cur, cur_w, cur_h, s.pixel_size, s.pixelizer_mode);
    }

    if s.posterize_levels >= 2 {
        cur = apply_posterize(&cur, cur_w, cur_h, s.posterize_levels);
    }

    if s.dither_enabled {
        let pal = palette_colors(&s.palette);
        cur = apply_palette_dither_ex(
            &cur,
            cur_w,
            cur_h,
            &pal,
            s.dither_mode,
            s.dither_strength,
            s.dither_seamless_wrap,
        );
    }

    if s.uv_dilation_enabled && s.uv_dilation_px > 0 {
        cur = apply_uv_dilation(&cur, cur_w, cur_h, s.uv_dilation_px, s.seamless_wrap);
    }

    (cur, cur_w, cur_h)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pbr::generate_sample_crate_texture;

    #[test]
    fn palettes_have_expected_sizes() {
        assert_eq!(palette_colors(&PalettePreset::Hl1).len(), 16);
        assert_eq!(palette_colors(&PalettePreset::Ps1).len(), 32);
        assert_eq!(palette_colors(&PalettePreset::Pico8).len(), 16);
        assert_eq!(palette_colors(&PalettePreset::GameBoy).len(), 4);
        let custom = vec![[1, 2, 3], [4, 5, 6]];
        assert_eq!(palette_colors(&PalettePreset::Custom(custom.clone())), custom);
    }

    #[test]
    fn resize_nearest_vs_bilinear_differs() {
        let mut src = vec![0u8; 4 * 4 * 4];
        for y in 0..4 {
            for x in 0..4 {
                let idx = (y * 4 + x) * 4;
                let v = if (x + y) % 2 == 0 { 255 } else { 0 };
                src[idx] = v;
                src[idx + 1] = v;
                src[idx + 2] = v;
                src[idx + 3] = 255;
            }
        }
        let near = resize_rgba(&src, 4, 4, 8, 8, ResizeFilter::Nearest, true);
        let bilin = resize_rgba(&src, 4, 4, 8, 8, ResizeFilter::Bilinear, true);
        assert_eq!(near.len(), 8 * 8 * 4);
        assert_eq!(bilin.len(), 8 * 8 * 4);
        assert_ne!(near, bilin);
        assert!(near.chunks_exact(4).all(|p| p[0] == 0 || p[0] == 255));
        assert!(bilin.chunks_exact(4).any(|p| p[0] > 0 && p[0] < 255));
    }

    #[test]
    fn pixelizer_quantizes_blocks() {
        let crate_tex = generate_sample_crate_texture(64, 64);
        let pix = apply_pixelizer(&crate_tex, 64, 64, 16);
        assert_eq!(pix.len(), 64 * 64 * 4);
        // Block size is 4x4, so pixels within each 4x4 block must be identical
        for by in (0..64).step_by(4) {
            for bx in (0..64).step_by(4) {
                let top_left = &pix[(by * 64 + bx) * 4..(by * 64 + bx) * 4 + 4];
                for dy in 0..4 {
                    for dx in 0..4 {
                        let p = &pix[((by + dy) * 64 + (bx + dx)) * 4
                            ..((by + dy) * 64 + (bx + dx)) * 4 + 4];
                        assert_eq!(p, top_left);
                    }
                }
            }
        }
    }

    #[test]
    fn dither_modes_restrict_to_palette_and_differ() {
        let crate_tex = generate_sample_crate_texture(64, 64);
        let pal = palette_colors(&PalettePreset::Hl1);

        let bayer = apply_palette_dither(&crate_tex, 64, 64, &pal, DitherMode::Bayer4x4, 0.75);
        let floyd =
            apply_palette_dither(&crate_tex, 64, 64, &pal, DitherMode::FloydSteinberg, 0.75);
        let atkinson = apply_palette_dither(&crate_tex, 64, 64, &pal, DitherMode::Atkinson, 0.75);
        let blue =
            apply_palette_dither(&crate_tex, 64, 64, &pal, DitherMode::BlueNoiseOrdered, 0.75);

        assert_ne!(bayer, floyd);
        assert_ne!(floyd, atkinson);
        assert_ne!(bayer, blue);

        for buf in [&bayer, &floyd, &atkinson, &blue] {
            for px in buf.chunks_exact(4) {
                let rgb = [px[0], px[1], px[2]];
                assert!(pal.contains(&rgb));
            }
        }
    }

    #[test]
    fn uv_dilation_expands_transparent_border() {
        let mut img = vec![0u8; 8 * 8 * 4];
        let center_idx = (4 * 8 + 4) * 4;
        img[center_idx] = 200;
        img[center_idx + 1] = 100;
        img[center_idx + 2] = 50;
        img[center_idx + 3] = 255;

        let dilated = apply_uv_dilation(&img, 8, 8, 2, false);
        // 2-step 8-connected dilation from (4,4) covers [2..=6, 2..=6]
        for y in 2..=6 {
            for x in 2..=6 {
                let p = &dilated[(y * 8 + x) * 4..(y * 8 + x) * 4 + 4];
                assert_eq!(p, &[200, 100, 50, 255]);
            }
        }
        // Corner (0,0) remains transparent
        assert_eq!(dilated[3], 0);
    }

    #[test]
    fn retro_pipeline_combines_steps() {
        let crate_tex = generate_sample_crate_texture(64, 64);
        let settings = RetroFilterSettings {
            pixelizer_enabled: true,
            pixel_size: 16,
            target_size: Some((32, 32)),
            resize_filter: ResizeFilter::Nearest,
            dither_enabled: true,
            palette: PalettePreset::GameBoy,
            dither_mode: DitherMode::Bayer4x4,
            dither_strength: 0.7,
            dither_channels: crate::types::ChannelMask::all(),
            seamless_wrap: true,
            uv_dilation_enabled: false,
            uv_dilation_px: 2,
            ..RetroFilterSettings::default()
        };
        let (out, w, h) = apply_retro_filters(&crate_tex, 64, 64, &settings);
        assert_eq!((w, h), (32, 32));
        assert_eq!(out.len(), 32 * 32 * 4);
        let gb = palette_colors(&PalettePreset::GameBoy);
        assert!(out
            .chunks_exact(4)
            .all(|p| gb.contains(&[p[0], p[1], p[2]])));
    }
}
