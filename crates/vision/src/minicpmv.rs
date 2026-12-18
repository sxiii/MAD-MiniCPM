//! MiniCPM-V 4.7 mmproj: SoViT-14 tower + unified 4× merger (`minicpmv4_7` projector),
//! `research/01-minicpmv47-spec.md` §5.
//!
//! This module holds the host-side facts: hyperparameters ([`Config47`]) and the slicing geometry
//! ([`slice_plan`]), a port of llama.cpp `tools/mtmd/mtmd-image.cpp`
//! (`mtmd_image_preprocessor_minicpmv` + the llava-uhd no-pinpoints path + `mtmd-subcontext.cpp`
//! index math constants). The fp32 tower is `reference::minicpmv_vit`; the GPU tower is `engine::vit`.
//!
//! Unlike Qwen3-VL (smart resize to one grid), MiniCPM-V slices like llava-uhd: an image whose area
//! exceeds 448² becomes one overview tile plus up to `max_slice` refined tiles on a grid chosen to
//! match the aspect ratio. Every tile is `get_best_resize`-aligned to 56 px and stretched (PAD_NONE).

use super::*;
use gguf::Model;

/// MiniCPM-V 4.7 mmproj hyperparameters. Like [`super::Config`] this refuses anything else.
#[derive(Debug, Clone, PartialEq)]
pub struct Config47 {
    pub patch: usize,      // 14
    pub image_size: usize, // 448: overview tile side, and the slicing budget
    pub width: usize,      // 1152: SoViT width
    pub ff: usize,         // 4304
    pub layers: usize,     // 27
    pub heads: usize,      // 16
    pub head_dim: usize,   // 72
    pub proj: usize,       // 2048: language-model width
    pub scale_factor: usize, // 4: total merge 2×2 (vit_merger ds) × 2×2 (final merger)
    pub max_slice: usize,  // 9
    pub insert_lid: usize, // 6: layers 0..6 before vit_merger, 7..27 after (wa_layer_indexes[0])
    pub eps: f32,          // 1e-6
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

fn floats3(m: &Model, k: &str) -> Result<[f32; 3]> {
    let a = m
        .kv(k)
        .and_then(|v| v.as_array())
        .ok_or_else(|| Error(format!("missing array {k}")))?;
    let v: Vec<f32> = a
        .iter()
        .filter_map(|v| v.as_f64())
        .map(|v| v as f32)
        .collect();
    v.try_into()
        .map_err(|_| Error(format!("{k}: expected 3 floats")))
}

impl Config47 {
    pub fn from_gguf(m: &Model) -> Result<Config47> {
        let arch = m.kv_str("general.architecture")?;
        let proj_ty = m.kv_str("clip.projector_type")?;
        if arch != "clip" || proj_ty != "minicpmv4_7" {
            return Err(Error(format!(
                "unsupported mmproj: architecture {arch}, projector {proj_ty}"
            )));
        }
        let u = |k: &str| -> Result<usize> { Ok(m.kv_u64(k)? as usize) };
        let scale = m
            .kv("clip.vision.projector.scale_factor")
            .and_then(|v| v.as_u64())
            .unwrap_or(4) as usize;
        let max_slice = m
            .kv("clip.vision.max_slice_nums")
            .and_then(|v| v.as_u64())
            .filter(|v| *v > 0)
            .unwrap_or(9) as usize;
        let insert_lid = m
            .kv("clip.vision.wa_layer_indexes")
            .and_then(|v| v.as_array().map(|a| a.first().and_then(|x| x.as_u64())))
            .flatten()
            .unwrap_or(6) as usize;
        let width = u("clip.vision.embedding_length")?;
        let heads = u("clip.vision.attention.head_count")?;
        let c = Config47 {
            patch: u("clip.vision.patch_size")?,
            image_size: u("clip.vision.image_size")?,
            width,
            ff: u("clip.vision.feed_forward_length")?,
            layers: u("clip.vision.block_count")?,
            heads,
            head_dim: width / heads,
            proj: u("clip.vision.projection_dim")?,
            scale_factor: scale,
            max_slice,
            insert_lid,
            eps: m.kv_f64("clip.vision.attention.layer_norm_epsilon")? as f32,
            mean: floats3(m, "clip.vision.image_mean")?,
            std: floats3(m, "clip.vision.image_std")?,
        };
        let gelu = m.kv("clip.use_gelu").and_then(|v| v.as_bool()) == Some(true);
        let shape = (
            c.patch, c.image_size, c.width, c.ff, c.layers, c.heads, c.proj, c.scale_factor,
        );
        if shape != (14, 448, 1152, 4304, 27, 16, 2048, 4) || !gelu || insert_lid != 6 {
            return Err(Error(format!(
                "not the MiniCPM-V 4.7 vision tower: {c:?}, gelu {gelu}"
            )));
        }
        Ok(c)
    }

    /// Pixels per embedding side: 56. Slicing aligns every tile side to a multiple of this.
    pub fn align(&self) -> usize {
        self.patch * self.scale_factor
    }

    /// Width of the projector input: the final merger concatenates `scale_factor²` SoViT rows.
    pub fn proj_in(&self) -> usize {
        self.width * self.scale_factor * self.scale_factor
    }

    /// Embedding cells (one 2048-vector each) of a tile of `w × h` pixels.
    pub fn cells(&self, w: usize, h: usize) -> (usize, usize) {
        let a = self.align();
        (w / a, h / a)
    }
}

/// A pixel extent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Size {
    pub w: usize,
    pub h: usize,
}

/// One refined tile: top-left corner and size inside the refined image (before stretching).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Slice {
    pub x: usize,
    pub y: usize,
    pub w: usize,
    pub h: usize,
}

/// What `slice_plan` decided for one image.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlicePlan {
    /// Size the overview tile is resized to (always present, first entry of the sequence).
    pub overview: Size,
    /// Refined image size; `(0, 0)` and empty `slices` for a single-tile image.
    pub refined: Size,
    /// Slice grid `(columns, rows)`; `(0, 0)` for a single tile.
    pub grid: Size,
    /// Refined tiles, row-major.
    pub slices: Vec<Slice>,
}

impl SlicePlan {
    /// Embedding cells this image contributes: overview plus every slice, suffix rows excluded.
    pub fn cells(&self, cfg: &Config47) -> usize {
        let tile = |s: Size| {
            let (cx, cy) = cfg.cells(s.w, s.h);
            cx * cy
        };
        tile(self.overview)
            + self
                .slices
                .iter()
                .map(|s| tile(Size { w: s.w, h: s.h }))
                .sum::<usize>()
    }
}

/// Python `round()`: ties to even, on the exact double `v / p`.
fn align_round(v: f64) -> usize {
    let fl = v.floor();
    let diff = v - fl;
    let r = if diff > 0.5 {
        fl + 1.0
    } else if diff < 0.5 {
        fl
    } else if (fl as i64) % 2 == 0 {
        fl
    } else {
        fl + 1.0
    };
    r as usize
}

/// Snap `length` to a multiple of `patch`, never below it (llava-uhd `ensure_divide`).
fn ensure_divide(length: usize, patch: usize) -> usize {
    align_round(length as f64 / patch as f64).max(1) * patch
}

/// llava-uhd `get_best_resize`: scale to `scale_resolution²` keeping the aspect ratio, then snap.
fn best_resize(orig: Size, scale_res: usize, patch: usize, allow_upscale: bool) -> Size {
    let (mut w, mut h) = (orig.w, orig.h);
    if w * h > scale_res * scale_res || allow_upscale {
        let r = w as f32 / h as f32;
        h = (scale_res as f32 / r.sqrt()) as usize;
        w = (h as f32 * r) as usize;
    }
    Size {
        w: ensure_divide(w, patch),
        h: ensure_divide(h, patch),
    }
}

/// llava-uhd `get_best_grid`: the factorization of `{multiple−1, multiple, multiple+1}` whose
/// `w/h` is closest to the image ratio, on the log scale; ties keep the first.
fn best_grid(max_slice: usize, multiple: usize, log_ratio: f32) -> Size {
    let mut best = Size { w: 1, h: 1 };
    let mut min_err = f32::INFINITY;
    for n in [multiple as i64 - 1, multiple as i64, multiple as i64 + 1] {
        if n < 2 || n > max_slice as i64 {
            continue;
        }
        let n = n as usize;
        for m in 1..=n {
            if n % m != 0 {
                continue;
            }
            let err = (log_ratio - (m as f32 / (n / m) as f32).ln()).abs();
            if err < min_err {
                best = Size { w: m, h: n / m };
                min_err = err;
            }
        }
    }
    best
}

/// llava-uhd `get_refine_size`: round the original to the grid, best-resize one cell, scale up.
fn refine_size(orig: Size, grid: Size, scale_res: usize, patch: usize) -> Size {
    let cell = Size {
        w: ensure_divide(orig.w, grid.w) / grid.w,
        h: ensure_divide(orig.h, grid.h) / grid.h,
    };
    let best = best_resize(cell, scale_res, patch, true);
    Size {
        w: best.w * grid.w,
        h: best.h * grid.h,
    }
}

/// The MiniCPM-V slicing decision for one image (`mtmd_image_preprocessor_minicpmv`).
///
/// Area within the 448² budget → a single overview tile (upscaled if smaller). Beyond it → an
/// overview tile plus `min(ceil(w·h/448²), max_slice)` refined tiles on the best aspect grid.
pub fn slice_plan(cfg: &Config47, orig: Size) -> SlicePlan {
    let (align, budget) = (cfg.align(), cfg.image_size);
    let ratio = orig.w as f32 * orig.h as f32 / (budget * budget) as f32;
    if ratio <= 1.0 {
        return SlicePlan {
            overview: best_resize(orig, budget, align, true),
            refined: Size::default(),
            grid: Size::default(),
            slices: Vec::new(),
        };
    }
    let overview = best_resize(orig, budget, align, false);
    let multiple = (ratio.ceil() as usize).min(cfg.max_slice);
    let log_ratio = (orig.w as f32 / orig.h as f32).ln();
    let grid = best_grid(cfg.max_slice, multiple, log_ratio);
    let refined = refine_size(orig, grid, budget, align);
    let (gw, gh) = (refined.w / grid.w, refined.h / grid.h);
    let mut slices = Vec::new();
    'y: for iy in 0..grid.h {
        for ix in 0..grid.w {
            if ix * gw >= refined.w || iy * gh >= refined.h {
                break 'y;
            }
            slices.push(Slice {
                x: ix * gw,
                y: iy * gh,
                w: gw.min(refined.w - ix * gw),
                h: gh.min(refined.h - iy * gh),
            });
        }
    }
    SlicePlan {
        overview,
        refined,
        grid,
        slices,
    }
}

/// Position index of patch `(i, j)` on a `pos_h × pos_w` patch grid (SigLIP buckets,
/// `mtmd-subcontext.cpp` for MINICPMV4_6/4_7): the learned table is 70 × 70.
pub fn position_index(i: usize, j: usize, pos_h: usize, pos_w: usize) -> usize {
    (70 * i / pos_h) * 70 + (70 * j / pos_w)
}

/// Position indices of all patches, row-major (`positions[i · pos_w + j]`).
pub fn positions(patch_h: usize, patch_w: usize) -> Vec<usize> {
    (0..patch_h)
        .flat_map(|i| (0..patch_w).map(move |j| position_index(i, j, patch_h, patch_w)))
        .collect()
}

/// The vit_merger window reorder (`mtmd-subcontext.cpp`): the `k`-th 2 × 2 window of a `patch_w`-wide
/// grid, row-major over windows, lists its four patches `(2i)·pw+2wj … (2i+1)·pw+2wj+1`.
pub fn window_idx(patch_w: usize, patch_h: usize) -> Vec<usize> {
    let mut v = Vec::with_capacity(patch_w * patch_h);
    for i in 0..patch_h / 2 {
        for j in 0..patch_w / 2 {
            let p = (2 * i) * patch_w + 2 * j;
            v.extend_from_slice(&[p, p + 1, p + patch_w, p + patch_w + 1]);
        }
    }
    v
}

/// The inverse of [`window_idx`]: `inv[t]` is where patch `t` sits in the window-major order.
pub fn inv_window_idx(patch_w: usize, patch_h: usize) -> Vec<usize> {
    let mut inv = vec![0usize; patch_w * patch_h];
    for (new, &t) in window_idx(patch_w, patch_h).iter().enumerate() {
        inv[t] = new;
    }
    inv
}

/// A 2 × 2 downsample gather (`make_ds_idx` in `mtmd-subcontext.cpp`): output cell `i · ds_w + j` of a
/// `ds_h × ds_w` grid reads input row `(2i + off_r) · stride_w + (2j + off_c)`.
pub fn ds_idx(off_r: usize, off_c: usize, ds_h: usize, ds_w: usize, stride_w: usize) -> Vec<usize> {
    (0..ds_h)
        .flat_map(|i| {
            (0..ds_w).map(move |j| (2 * i + off_r) * stride_w + 2 * j + off_c)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const P: usize = 56; // align = 14 · 4

    fn size(w: usize, h: usize) -> Size {
        Size { w, h }
    }

    #[test]
    fn half_to_even() {
        assert_eq!(align_round(0.5), 0);
        assert_eq!(align_round(1.5), 2);
        assert_eq!(align_round(2.5), 2);
        assert_eq!(align_round(3.5), 4);
        assert_eq!(align_round(2.4), 2);
        assert_eq!(align_round(2.6), 3);
        assert_eq!(ensure_divide(500, 2), 500);
        assert_eq!(ensure_divide(517, P), 392 + 112); // 9.23 → 9 cells
        assert_eq!(ensure_divide(10, P), P); // never below one patch
    }

    #[test]
    fn small_image_single_tile() {
        // 400×300: ratio 0.598 ≤ 1 → overview only, upscaled to 504×392
        // (verified against the llama.cpp dump: 9·7 = 63 cells + 1 suffix row = 64 embeddings).
        let p = slice_plan(&cfg(), size(400, 300));
        assert_eq!(p.overview, size(504, 392));
        assert!(p.slices.is_empty());
        assert_eq!(p.grid, size(0, 0));
        assert_eq!(p.cells(&cfg()), 63);
    }

    #[test]
    fn tall_image_single_tile() {
        let p = slice_plan(&cfg(), size(300, 400));
        assert_eq!(p.overview, size(392, 504));
        assert!(p.slices.is_empty());
    }

    #[test]
    fn sliced_landscape() {
        // 1000×800: ratio 3.99 → multiple 4; grid (2, 2) minimises |ln 1.25 − ln(w/h)| = 0
        // among {3, 4, 5} factorizations; refined 1008×784 → 4 tiles of 504×392.
        let p = slice_plan(&cfg(), size(1000, 800));
        assert_eq!(p.overview, size(504, 392));
        assert_eq!(p.grid, size(2, 2));
        assert_eq!(p.refined, size(1008, 784));
        assert_eq!(
            p.slices,
            vec![
                Slice { x: 0, y: 0, w: 504, h: 392 },
                Slice { x: 504, y: 0, w: 504, h: 392 },
                Slice { x: 0, y: 392, w: 504, h: 392 },
                Slice { x: 504, y: 392, w: 504, h: 392 },
            ]
        );
        // overview 63 + 4 × 63 = 315 cells (+ suffix rows)
        assert_eq!(p.cells(&cfg()), 315);
    }

    #[test]
    fn sliced_extreme_wide() {
        // 2000×200: ratio 1.99 → multiple 2 → best grid (3, 1); overview 1400×168,
        // refined 2520×224 → 3 tiles of 840×224 (15 × 4 cells each).
        let p = slice_plan(&cfg(), size(2000, 200));
        assert_eq!(p.overview, size(1400, 168));
        assert_eq!(p.grid, size(3, 1));
        assert_eq!(p.refined, size(2520, 224));
        assert_eq!(p.slices.len(), 3);
        assert!(p.slices.iter().all(|s| *s == Slice { x: 0, y: 0, w: 840, h: 224 } || s.w == 840));
        let (cx, cy) = cfg().cells(840, 224);
        assert_eq!((cx, cy), (15, 4));
    }

    #[test]
    fn capped_at_max_slice() {
        // 1344×1344 = 9.0 budget² exactly… ratio > 1 only above; 1400×1400 → ratio 9.7 →
        // multiple capped at 9, grid from {8, 9}: (3, 3).
        let p = slice_plan(&cfg(), size(1400, 1400));
        assert_eq!(p.grid, size(3, 3));
        assert_eq!(p.slices.len(), 9);
    }

    #[test]
    fn window_and_ds_indices() {
        // 6 × 4 grid: windows row-major over (wi, wj)
        // 6 wide × 4 tall → 3 × 2 windows
        assert_eq!(
            window_idx(6, 4),
            [0, 1, 6, 7, 2, 3, 8, 9, 4, 5, 10, 11, 12, 13, 18, 19, 14, 15, 20, 21, 16, 17, 22, 23]
        );
        let inv = inv_window_idx(6, 4);
        assert_eq!((inv[4], inv[10], inv[16]), (8, 10, 20));
        // 2 × 2 patches → one window
        assert_eq!(window_idx(2, 2), [0, 1, 2, 3]);
        // ds on a 6-wide row grid: cell (0,0) reads row 0; offsets shift by 1 col / 1 row
        assert_eq!(ds_idx(0, 0, 1, 1, 6), [0]);
        assert_eq!(ds_idx(0, 1, 1, 1, 6), [1]);
        assert_eq!(ds_idx(1, 0, 1, 1, 6), [6]);
        assert_eq!(ds_idx(1, 1, 1, 1, 6), [7]);
        assert_eq!(ds_idx(0, 0, 2, 2, 6), [0, 2, 12, 14]);
    }

    #[test]
    fn position_buckets() {
        // 36×28 patch grid → index in the 70×70 table
        assert_eq!(position_index(0, 0, 28, 36), 0);
        assert_eq!(position_index(27, 35, 28, 36), 67 * 70 + 68); // floor(70·27/28), floor(70·35/36)
        assert_eq!(position_index(14, 18, 28, 36), (70 * 14 / 28) * 70 + (70 * 18 / 36));
    }

    fn cfg() -> Config47 {
        Config47 {
            patch: 14,
            image_size: 448,
            width: 1152,
            ff: 4304,
            layers: 27,
            heads: 16,
            head_dim: 72,
            proj: 2048,
            scale_factor: 4,
            max_slice: 9,
            insert_lid: 6,
            eps: 1e-6,
            mean: [0.5; 3],
            std: [0.5; 3],
        }
    }
}