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
    pub patch: usize,        // 14
    pub image_size: usize,   // 448: overview tile side, and the slicing budget
    pub width: usize,        // 1152: SoViT width
    pub ff: usize,           // 4304
    pub layers: usize,       // 27
    pub heads: usize,        // 16
    pub head_dim: usize,     // 72
    pub proj: usize,         // 2048: language-model width
    pub scale_factor: usize, // 4: total merge 2×2 (vit_merger ds) × 2×2 (final merger)
    pub max_slice: usize,    // 9
    pub insert_lid: usize,   // 6: layers 0..6 before vit_merger, 7..27 after (wa_layer_indexes[0])
    pub eps: f32,            // 1e-6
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
            c.patch,
            c.image_size,
            c.width,
            c.ff,
            c.layers,
            c.heads,
            c.proj,
            c.scale_factor,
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
    } else if diff < 0.5 || (fl as i64) % 2 == 0 {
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
            if !n.is_multiple_of(m) {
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
        .flat_map(|i| (0..ds_w).map(move |j| (2 * i + off_r) * stride_w + 2 * j + off_c))
        .collect()
}

/// Separator rows appended after each tile (`mtmd_suffix_type` in `mtmd-impl.h`):
/// every variant maps to one or more learned rows of `v.tok_embd_sep`
/// (row 0 = `</image>`, 1 = `<slice>`, 2 = `</slice>`, 3 = `\n`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Suffix {
    /// Single-tile image: `</image>`.
    Ov,
    /// Overview of a sliced image: `</image><slice>`.
    OvSlice,
    /// Interior slice: `</slice><slice>`.
    Slice,
    /// Right-most slice of a non-final row: `</slice>\n<slice>`.
    RowEnd,
    /// The very last slice: `</slice>`.
    Last,
}

impl Suffix {
    /// Rows of `v.tok_embd_sep` emitted after the tile (`mtmd_suffix_rows`).
    pub fn rows(&self) -> &'static [u32] {
        match self {
            Suffix::Ov => &[0],
            Suffix::OvSlice => &[0, 1],
            Suffix::Slice => &[2, 1],
            Suffix::RowEnd => &[2, 3, 1],
            Suffix::Last => &[2],
        }
    }
}

impl SlicePlan {
    /// Separator after each entry `[overview, slices…]` in chunk order
    /// (`add_canvas_chunk` in `mtmd.cpp`).
    pub fn suffixes(&self) -> Vec<Suffix> {
        let mut v = Vec::with_capacity(self.slices.len() + 1);
        v.push(if self.slices.is_empty() {
            Suffix::Ov
        } else {
            Suffix::OvSlice
        });
        for (k, _) in self.slices.iter().enumerate() {
            let (x, y) = (k % self.grid.w, k / self.grid.w);
            v.push(if y + 1 == self.grid.h && x + 1 == self.grid.w {
                Suffix::Last
            } else if x + 1 == self.grid.w {
                Suffix::RowEnd
            } else {
                Suffix::Slice
            });
        }
        v
    }

    /// Token cells per tile (overview first), suffix rows excluded.
    pub fn tile_cells(&self, cfg: &Config47) -> Vec<usize> {
        let tile = |s: Size| {
            let (cx, cy) = cfg.cells(s.w, s.h);
            cx * cy
        };
        let mut v = vec![tile(self.overview)];
        v.extend(self.slices.iter().map(|s| tile(Size { w: s.w, h: s.h })));
        v
    }

    /// Total embedding cells the image contributes, suffix rows excluded.
    pub fn total_cells(&self, cfg: &Config47) -> usize {
        self.tile_cells(cfg).iter().sum()
    }

    /// IMAGE_PAD cells the image occupies in a prompt: the content cells plus every
    /// suffix row (`mtmd_image_tokens::n_tokens` for `MTMD_POS_TYPE_CANVAS`).
    pub fn prompt_cells(&self, cfg: &Config47) -> usize {
        self.total_cells(cfg) + self.suffixes().iter().map(|s| s.rows().len()).sum::<usize>()
    }

    /// Text positions the chunk consumes: one slot per tile plus the suffix rows.
    pub fn prompt_positions(&self) -> usize {
        1 + self.slices.len() + self.suffixes().iter().map(|s| s.rows().len()).sum::<usize>()
    }
}

/// Map a tile coordinate onto the canvas: `round(linspace(0, canvas - 1, grid))`,
/// ties break to even (`mtmd_canvas_scale`).
pub fn canvas_scale(coord: u32, grid: u32, canvas: u32) -> u32 {
    if grid <= 1 || canvas <= 1 {
        return 0;
    }
    let v = coord as f64 * (canvas - 1) as f64 / (grid - 1) as f64;
    v.round_ties_even().min((canvas - 1) as f64) as u32
}

/// M-RoPE positions of a whole canvas chunk (`mtmd_canvas_decoder_pos` + `get_n_pos`).
///
/// One chunk = the overview plus all slices row-major; `pos_0` is the position of the
/// chunk's first cell, so the `<image>` token at `pos_0 - 1` shares the spatial origin
/// (`base`). Every cell of a tile takes ONE temporal slot `t` (all three spatial slots
/// follow the tile's canvas position); the separators after tile `k` take consecutive
/// positions `t + 1 + j`. The overview is stretched over the whole canvas
/// ([`canvas_scale`]); each slice fills its own canvas cell.
///
/// Returns the per-cell positions (as `[t, y, x]`, matching the engine's M-RoPE table)
/// and the number of text positions the chunk consumes (`n_pos = Σ(1 + n_sep)`).
pub fn canvas_pos(plan: &SlicePlan, cfg: &Config47, pos_0: u32) -> (Vec<[u32; 3]>, u32) {
    assert!(pos_0 >= 1, "the <image> token position underflows");
    let tiles: Vec<Size> = std::iter::once(plan.overview)
        .chain(plan.slices.iter().map(|s| Size { w: s.w, h: s.h }))
        .collect();
    let grids: Vec<(usize, usize)> = tiles.iter().map(|t| cfg.cells(t.w, t.h)).collect();
    // token grid of the LAST entry; the other entries' grids are scaled from it
    let (nx, ny) = *grids.last().unwrap();
    let (last_w, last_h) = (tiles.last().unwrap().w, tiles.last().unwrap().h);
    let tiled = !plan.slices.is_empty();
    let canvas_w = if tiled { plan.grid.w * nx } else { nx };
    let canvas_h = if tiled { plan.grid.h * ny } else { ny };
    let base = pos_0 - 1;
    let suffixes = plan.suffixes();
    let mut pos = Vec::new();
    let mut t = pos_0;
    for (k, _) in tiles.iter().enumerate() {
        // canvas_tile_grid: entry pixels scaled to the last entry's token grid
        let (gw, gh) = (tiles[k].w * nx / last_w, tiles[k].h * ny / last_h);
        for i in 0..gw * gh {
            let (row, col) = (i / gw, i % gw);
            let (h, w) = if k == 0 {
                (
                    canvas_scale(row as u32, gh as u32, canvas_h as u32),
                    canvas_scale(col as u32, gw as u32, canvas_w as u32),
                )
            } else {
                let s = k - 1;
                (
                    ((s / plan.grid.w) * ny + row) as u32,
                    ((s % plan.grid.w) * nx + col) as u32,
                )
            };
            pos.push([t, base + h, base + w]);
        }
        let rows = suffixes[k].rows();
        for j in 0..rows.len() {
            let p = t + 1 + j as u32;
            pos.push([p; 3]);
        }
        t += 1 + rows.len() as u32;
    }
    (pos, t - pos_0)
}

/// Interleave tower tile embeddings with the suffix rows (`build_suffix` in `mtmd-graph.cpp`):
/// each tile contributes its `[cells][cfg.proj]` embeddings followed by its `v.tok_embd_sep`
/// rows. `tiles` are in chunk order (overview first, then the slices row-major), `sep` is the
/// four learned rows `[4][cfg.proj]`. Returns `[n_tokens][cfg.proj]` where
/// `n_tokens = Σ(tile cells + suffix rows)`.
pub fn canvas_rows(
    cfg: &Config47,
    tiles: &[Vec<f32>],
    suffixes: &[Suffix],
    sep: &[Vec<f32>],
) -> Vec<f32> {
    assert!(!tiles.is_empty(), "a canvas has at least the overview");
    assert_eq!(tiles.len(), suffixes.len(), "one suffix per tile");
    let p = cfg.proj;
    let mut out = Vec::new();
    for (tile, &suffix) in tiles.iter().zip(suffixes) {
        assert_eq!(tile.len() % p, 0, "tile rows are {} floats", p);
        out.extend_from_slice(tile);
        for &r in suffix.rows() {
            assert_eq!(sep[r as usize].len(), p, "sep row {} width", r);
            out.extend_from_slice(&sep[r as usize]);
        }
    }
    out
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
                Slice {
                    x: 0,
                    y: 0,
                    w: 504,
                    h: 392
                },
                Slice {
                    x: 504,
                    y: 0,
                    w: 504,
                    h: 392
                },
                Slice {
                    x: 0,
                    y: 392,
                    w: 504,
                    h: 392
                },
                Slice {
                    x: 504,
                    y: 392,
                    w: 504,
                    h: 392
                },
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
        assert!(p.slices.iter().all(|s| *s
            == Slice {
                x: 0,
                y: 0,
                w: 840,
                h: 224
            }
            || s.w == 840));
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
            [
                0, 1, 6, 7, 2, 3, 8, 9, 4, 5, 10, 11, 12, 13, 18, 19, 14, 15, 20, 21, 16, 17, 22,
                23
            ]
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
        assert_eq!(
            position_index(14, 18, 28, 36),
            (70 * 14 / 28) * 70 + (70 * 18 / 36)
        );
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

    #[test]
    fn suffix_rows_and_assignment() {
        assert_eq!(Suffix::Ov.rows(), [0u32]);
        assert_eq!(Suffix::OvSlice.rows(), [0, 1]);
        assert_eq!(Suffix::Slice.rows(), [2, 1]);
        assert_eq!(Suffix::RowEnd.rows(), [2, 3, 1]);
        assert_eq!(Suffix::Last.rows(), [2]);

        let c = cfg();
        // single tile: overview only, `</image>`
        let p = slice_plan(&c, size(400, 300));
        assert_eq!(p.suffixes(), vec![Suffix::Ov]);
        assert_eq!(p.tile_cells(&c), vec![63]);
        assert_eq!(p.total_cells(&c), 63);

        // 2×2 grid: the right column closes rows, the final slice closes the canvas
        let p = slice_plan(&c, size(1000, 800));
        assert_eq!(
            p.suffixes(),
            vec![
                Suffix::OvSlice,
                Suffix::Slice,
                Suffix::RowEnd,
                Suffix::Slice,
                Suffix::Last
            ]
        );
        assert_eq!(p.tile_cells(&c), vec![63; 5]);
        assert_eq!(p.total_cells(&c), 315);

        // 3×1 grid: one row, no RowEnd
        let p = slice_plan(&c, size(2000, 200));
        assert_eq!(
            p.suffixes(),
            vec![Suffix::OvSlice, Suffix::Slice, Suffix::Slice, Suffix::Last]
        );
        assert_eq!(p.tile_cells(&c), vec![75, 60, 60, 60]); // overview 1400×168 → 25×3
    }

    #[test]
    fn prompt_cells_and_positions() {
        let c = cfg();
        let single = slice_plan(&c, size(448, 448));
        assert_eq!(single.prompt_cells(&c), 65); // 8×8 + </image>
        assert_eq!(single.prompt_positions(), 2);
        let p = slice_plan(&c, size(1000, 800));
        assert_eq!(p.prompt_cells(&c), 325); // 5×63 + 10 suffix rows
        assert_eq!(p.prompt_positions(), 15); // 5 tiles + 10 suffix rows
    }

    #[test]
    fn canvas_rows_interleave() {
        let c = cfg();
        let plan = slice_plan(&c, size(1000, 800));
        let suffixes = plan.suffixes();
        // one row per cell, tagged with the tile / sep row index
        let tiles: Vec<Vec<f32>> = (0..5).map(|k| vec![k as f32; 63 * 2048]).collect();
        let sep: Vec<Vec<f32>> = (0..4).map(|r| vec![100.0 + r as f32; 2048]).collect();
        let rows = canvas_rows(&c, &tiles, &suffixes, &sep);
        // 5 tiles × (63 cells + their sep rows): 2+2+3+2+1 = 10 → 325 rows
        assert_eq!(rows.len(), 325 * 2048);
        // tile 0, then </image><slice>
        assert_eq!(&rows[63 * 2048..64 * 2048], &sep[0][..]);
        assert_eq!(&rows[64 * 2048..65 * 2048], &sep[1][..]);
        // tile 1 starts at row 65, followed by </slice><slice>
        assert_eq!(rows[65 * 2048], 1.0);
        assert_eq!(&rows[128 * 2048..129 * 2048], &sep[2][..]);
        assert_eq!(&rows[129 * 2048..130 * 2048], &sep[1][..]);
        // the final `</slice>` ends the canvas
        assert_eq!(&rows[rows.len() - 2048..], &sep[2][..]);
    }

    #[test]
    fn canvas_scale_ties_to_even() {
        assert_eq!(canvas_scale(0, 5, 10), 0);
        assert_eq!(canvas_scale(4, 5, 10), 9);
        assert_eq!(canvas_scale(1, 3, 4), 2); // 1.5 → 2
        assert_eq!(canvas_scale(1, 3, 6), 2); // 2.5 → 2 (ties to even)
        assert_eq!(canvas_scale(2, 3, 6), 5); // 5.0
        assert_eq!(canvas_scale(3, 2, 3), 2); // 6.0 → clamped to canvas − 1
        assert_eq!(canvas_scale(0, 1, 8), 0); // grid ≤ 1
        assert_eq!(canvas_scale(0, 4, 1), 0); // canvas ≤ 1
    }

    #[test]
    fn canvas_pos_single_tile() {
        let c = cfg();
        let plan = slice_plan(&c, size(448, 448));
        assert_eq!(plan.overview, size(448, 448));
        let (pos, n_pos) = canvas_pos(&plan, &c, 10);
        // 8×8 cells share t = 10; the spatial origin is base = 9 (<image> sits there)
        assert_eq!(pos.len(), 64 + 1); // + the `</image>` separator
        for (i, p) in pos[..64].iter().enumerate() {
            assert_eq!(*p, [10, 9 + (i / 8) as u32, 9 + (i % 8) as u32]);
        }
        assert_eq!(pos[64], [11; 3]);
        assert_eq!(n_pos, 2); // one tile slot + one separator
    }

    #[test]
    fn canvas_pos_2x2_grid() {
        let c = cfg();
        let plan = slice_plan(&c, size(1000, 800));
        let (pos, n_pos) = canvas_pos(&plan, &c, 100);
        // tiles are all 504×392 → (9, 7) cells; canvas = 2·9 × 2·7, base = 99
        // entry layout: [ov 63 + 2 sep][s0 63 + 2][s1 63 + 3][s2 63 + 2][s3 63 + 1]
        assert_eq!(n_pos, 15);
        assert_eq!(pos.len(), 63 * 5 + 2 + 2 + 3 + 2 + 1);
        // overview stretched over the whole canvas: origin cell, then the tie-to-even rows
        assert_eq!(pos[0], [100, 99, 99]);
        assert_eq!(pos[27], [100, 99 + 6, 99]); // row 3 of 7 over canvas 14 → round(6.5) = 6
        assert_eq!(pos[36], [100, 99 + 9, 99]); // row 4 → round(8.67) = 9
        assert_eq!(pos[1], [100, 99, 99 + 2]); // col 1 → round(2.125) = 2
        assert_eq!(pos[4 + 36], [100, 99 + 9, 99 + 8]); // row 4, col 4 → round(8.5) = 8 (even)
        // separators after the overview take consecutive positions
        assert_eq!(pos[63], [101; 3]);
        assert_eq!(pos[64], [102; 3]);
        // slice 0 (y0, x0) fills the top-left canvas cell at t = 103
        assert_eq!(pos[65], [103, 99, 99]);
        assert_eq!(pos[65 + 62], [103, 99 + 6, 99 + 8]); // its last cell
        // slice 3 (y1, x1) fills the bottom-right cell at t = 113
        let s3 = (63 + 2) + (63 + 2) + (63 + 3) + (63 + 2);
        assert_eq!(pos[s3], [113, 99 + 7, 99 + 9]); // s = 3: h = (3/2)·7, w = (3%2)·9
        assert_eq!(pos[s3 + 62], [113, 99 + 13, 99 + 17]); // the canvas corner
        assert_eq!(pos[pos.len() - 1], [114; 3]); // the final `</slice>`
    }
}
