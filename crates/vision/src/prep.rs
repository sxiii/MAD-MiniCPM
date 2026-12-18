//! Image preprocessing as llama.cpp's mtmd does it for `qwen3vl_merger`
//! (`tools/mtmd/mtmd-image.cpp`: `calc_size_preserved_ratio`, `resize_pillow`; MIT, ported):
//! the "smart resize" target size, a Pillow-exact bicubic resize without padding, and the normalisation.
//!
//! Everything here is integer or exactly specified float arithmetic, so the result is bit-identical to
//! llama.cpp's for the same RGB8 input (test `prep` against the oracle's `inp_raw`).

use crate::{Config, Grid};

/// Target size in pixels, using the same f32 operations as llama.cpp. Both sides
/// are multiples of `align`. Rounding both sides up or down can put the actual
/// embedding count outside the requested range.
pub fn target_size(w: u32, h: u32, align: u32, min_tokens: u32, max_tokens: u32) -> (u32, u32) {
    assert!(w > 0 && h > 0, "empty image");
    let a = align as f32;
    let (min_px, max_px) = (min_tokens * align * align, max_tokens * align * align);
    // round half to even, as Python's round()
    let round = |x: f32| ((x / a).round_ties_even() as i32 * align as i32).max(align as i32) as u32;
    let (mut wb, mut hb) = (round(w as f32), round(h as f32));
    if hb * wb > max_px {
        let beta = (h as f32 * w as f32 / max_px as f32).sqrt();
        let floor = |x: f32| (((x / a).floor() as i32) * align as i32).max(align as i32) as u32;
        hb = floor(h as f32 / beta);
        wb = floor(w as f32 / beta);
    } else if hb * wb < min_px {
        let beta = (min_px as f32 / (h as f32 * w as f32)).sqrt();
        let ceil = |x: f32| ((x / a).ceil() as i32 * align as i32) as u32;
        hb = ceil(h as f32 * beta);
        wb = ceil(w as f32 * beta);
    }
    (wb, hb)
}

/// Keep the compatible resize whenever it fits. On overshoot, fit the original
/// aspect ratio to the maximum area in cells and round both axes down. Return
/// `None` if even a single cell on the short side would exceed the budget.
pub fn capped_target_size(
    w: u32,
    h: u32,
    align: u32,
    min_tokens: u32,
    max_tokens: u32,
) -> Option<(u32, u32)> {
    let (wo, ho) = target_size(w, h, align, min_tokens, max_tokens);
    let budget = u64::from(max_tokens);
    if u64::from(wo / align) * u64::from(ho / align) <= budget {
        return Some((wo, ho));
    }
    // nx / ny = w / h and nx * ny = budget. Integer roots avoid an extra
    // cell from floating-point rounding at an exact square.
    let axis = |a, b| (budget * u64::from(a) / u64::from(b)).isqrt() as u32;
    let (nx, ny) = (axis(w, h), axis(h, w));
    if nx == 0 || ny == 0 {
        return None;
    }
    Some((nx * align, ny * align))
}

const PRECISION_BITS: u32 = 32 - 8 - 2;

/// Pillow's bicubic kernel (a = −0.5).
fn bicubic(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

/// Filter of one axis: per output pixel the first input pixel, the count, and `ksize` fixed-point weights.
struct Taps {
    ksize: usize,
    bounds: Vec<(usize, usize)>,
    weights: Vec<i32>,
}

fn taps(n_in: usize, n_out: usize) -> Taps {
    let scale = n_in as f64 / n_out as f64;
    let filterscale = scale.max(1.0);
    let support = 2.0 * filterscale;
    let ksize = support.ceil() as usize * 2 + 1;
    let mut bounds = Vec::with_capacity(n_out);
    let mut weights = vec![0i32; n_out * ksize];
    let mut pre = vec![0f64; ksize];
    for xx in 0..n_out {
        let center = (xx as f64 + 0.5) * scale;
        let ss = 1.0 / filterscale;
        let xmin = ((center - support + 0.5) as i64).max(0) as usize;
        let xmax = ((center + support + 0.5) as i64).min(n_in as i64) as usize;
        let n = xmax - xmin;
        let mut ww = 0.0;
        for (x, p) in pre[..n].iter_mut().enumerate() {
            *p = bicubic((x as f64 + xmin as f64 - center + 0.5) * ss);
            ww += *p;
        }
        for (x, p) in pre[..n].iter().enumerate() {
            let w = if ww != 0.0 { p / ww } else { *p };
            // Pillow adds ±0.5 and truncates toward zero
            let r = w * (1u32 << PRECISION_BITS) as f64 + if w < 0.0 { -0.5 } else { 0.5 };
            weights[xx * ksize + x] = r as i32;
        }
        bounds.push((xmin, n));
    }
    Taps {
        ksize,
        bounds,
        weights,
    }
}

fn clip8(v: i32) -> u8 {
    (v >> PRECISION_BITS).clamp(0, 255) as u8
}

fn horizontal(src: &[u8], w: usize, h: usize, wo: usize) -> Vec<u8> {
    let t = taps(w, wo);
    let mut out = vec![0u8; wo * h * 3];
    for (row, orow) in src.chunks_exact(w * 3).zip(out.chunks_exact_mut(wo * 3)) {
        for (xx, o) in orow.chunks_exact_mut(3).enumerate() {
            let (xmin, n) = t.bounds[xx];
            let k = &t.weights[xx * t.ksize..][..n];
            let mut ss = [1i32 << (PRECISION_BITS - 1); 3];
            for (p, &kw) in row[xmin * 3..].chunks_exact(3).zip(k) {
                for c in 0..3 {
                    ss[c] = ss[c].wrapping_add(p[c] as i32 * kw);
                }
            }
            for c in 0..3 {
                o[c] = clip8(ss[c]);
            }
        }
    }
    debug_assert_eq!(out.len() / (wo * 3), h);
    out
}

fn vertical(src: &[u8], w: usize, h: usize, ho: usize) -> Vec<u8> {
    let t = taps(h, ho);
    let row = w * 3;
    let mut out = vec![0u8; row * ho];
    let mut acc = vec![0i32; row];
    for (yy, orow) in out.chunks_exact_mut(row).enumerate() {
        let (ymin, n) = t.bounds[yy];
        acc.fill(1 << (PRECISION_BITS - 1));
        for (y, &kw) in t.weights[yy * t.ksize..][..n].iter().enumerate() {
            for (a, &s) in acc.iter_mut().zip(&src[(ymin + y) * row..][..row]) {
                *a = a.wrapping_add(s as i32 * kw);
            }
        }
        for (o, &a) in orow.iter_mut().zip(&acc) {
            *o = clip8(a);
        }
    }
    out
}

/// Bicubic resize of an RGB8 image (`w × h`, row-major) to `wo × ho`: horizontal pass, then vertical.
pub fn resize(rgb: &[u8], w: usize, h: usize, wo: usize, ho: usize) -> Vec<u8> {
    assert_eq!(rgb.len(), w * h * 3, "RGB8 buffer size");
    match (w != wo, h != ho) {
        (false, false) => rgb.to_vec(),
        (true, false) => horizontal(rgb, w, h, wo),
        (false, true) => vertical(rgb, w, h, ho),
        (true, true) => vertical(&horizontal(rgb, w, h, wo), wo, h, ho),
    }
}

/// The tower's input: normalised pixels, `[y][x][c]` (RGB interleaved), size `32 nx × 32 ny`.
#[derive(Debug, Clone)]
pub struct Pixels {
    pub grid: Grid,
    pub w: usize,
    pub h: usize,
    pub data: Vec<f32>,
}

/// Resizes and normalises an RGB8 image for the tower.
pub fn preprocess(
    cfg: &Config,
    rgb: &[u8],
    w: u32,
    h: u32,
    min_tokens: u32,
    max_tokens: u32,
) -> Pixels {
    let (wo, ho) = target_size(w, h, cfg.align() as u32, min_tokens, max_tokens);
    preprocess_to(cfg, rgb, w, h, wo, ho)
}

/// Resizes an RGB8 image to `wo × ho` (multiples of the alignment) and normalises it.
pub fn preprocess_to(cfg: &Config, rgb: &[u8], w: u32, h: u32, wo: u32, ho: u32) -> Pixels {
    let align = cfg.align() as u32;
    assert_eq!((wo % align, ho % align), (0, 0), "target size");
    let r = resize(rgb, w as usize, h as usize, wo as usize, ho as usize);
    let mut data = vec![0f32; r.len()];
    for (o, p) in data.chunks_exact_mut(3).zip(r.chunks_exact(3)) {
        for c in 0..3 {
            o[c] = (p[c] as f32 / 255.0 - cfg.mean[c]) / cfg.std[c];
        }
    }
    Pixels {
        grid: Grid {
            nx: wo / align,
            ny: ho / align,
        },
        w: wo as usize,
        h: ho as usize,
        data,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes() {
        // no change at 48 × 48 patches
        assert_eq!(target_size(768, 768, 32, 8, 4096), (768, 768));
        // rounding to the nearest multiple; 620 / 32 = 19.375
        assert_eq!(target_size(1000, 620, 32, 8, 4096), (992, 608));
        // half to even: 16 / 32 = 0.5 → 0 → clamped to one cell; 48 / 32 = 1.5 → 2
        assert_eq!(target_size(48, 4000, 32, 1, 4096).0, 64);
        // the route's setting: exactly one megapixel budget
        assert_eq!(target_size(1920, 1080, 32, 1024, 1024), (1344, 768));
        // upscaled to the minimum
        assert_eq!(target_size(100, 60, 32, 8, 4096), (128, 96));
    }

    #[test]
    fn image_token_boundary() {
        for (w, h, regular) in [
            (1360, 768, (1376, 800)),
            (1361, 768, (1344, 768)),
            (1280, 720, (1376, 800)),
            (1920, 1080, (1344, 768)),
        ] {
            assert_eq!(target_size(w, h, 32, 1024, 1024), regular);
            assert_eq!(capped_target_size(w, h, 32, 1024, 1024), Some((1344, 768)));
            assert_eq!(capped_target_size(h, w, 32, 1024, 1024), Some((768, 1344)));
        }
    }

    #[test]
    fn strict_budget_respects_existing_grids_and_extreme_aspects() {
        assert_eq!(
            capped_target_size(1024, 1, 32, 1024, 1024),
            Some((32768, 32))
        );
        assert_eq!(capped_target_size(1025, 1, 32, 1024, 1024), None);
        assert_eq!(capped_target_size(1, 1025, 32, 1024, 1024), None);
        for max in [8, 63, 64, 65, 1023, 1024, 1025, 4096] {
            for min in [8, max] {
                for w in 1..=2048 {
                    let regular = target_size(w, 768, 32, min, max);
                    let Some((x, y)) = capped_target_size(w, 768, 32, min, max) else {
                        assert!(regular.0 / 32 * (regular.1 / 32) > max);
                        assert!(768 > w * max);
                        continue;
                    };
                    assert_eq!((x % 32, y % 32), (0, 0));
                    assert!((1..=max).contains(&(x / 32 * (y / 32))));
                    if regular.0 / 32 * (regular.1 / 32) <= max {
                        assert_eq!((x, y), regular);
                    }
                }
            }
        }
    }

    #[test]
    fn identity_and_flat() {
        let img: Vec<u8> = (0..64 * 32 * 3).map(|i| (i * 7 % 256) as u8).collect();
        assert_eq!(resize(&img, 64, 32, 64, 32), img);
        // a flat image stays flat under any resize (weights sum to one)
        let flat = vec![200u8; 50 * 30 * 3];
        assert!(resize(&flat, 50, 30, 96, 64).iter().all(|&v| v == 200));
        assert!(resize(&flat, 50, 30, 32, 32).iter().all(|&v| v == 200));
    }
}
