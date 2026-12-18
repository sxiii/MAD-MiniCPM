//! MiniCPM-V 4.7 image → canvas chunk: the vision tower's per-tile embeddings, the
//! interleaved suffix rows and the M-RoPE positions, assembled into one [`Canvas`]
//! ready to become an `ImageCells`.
//!
//! The tower stays agnostic: `tiles` are `[cells][2048]` embeddings in chunk order
//! (overview first, then the slices row-major) — from
//! `reference::minicpmv_vit::Vit47::forward_image` (the CPU oracle) or
//! [`crate::vit47::Vit47::encode`] (the GPU tower).

use gguf::Model;
use vision::minicpmv::{Config47, SlicePlan, canvas_pos, canvas_rows};

/// The four learned separator rows `v.tok_embd_sep` (`[4][2048]`, row-major):
/// row 0 = `</image>`, 1 = `<slice>`, 2 = `</slice>`, 3 = `\n`.
pub struct Sep {
    rows: Vec<Vec<f32>>,
}

impl Sep {
    /// The four rows `[4][proj]`, row-major (for [`vision::minicpmv::canvas_rows`]).
    pub fn rows(&self) -> &[Vec<f32>] {
        &self.rows
    }
}

impl Sep {
    /// Reads `v.tok_embd_sep` (`[4][proj]`) from the mmproj GGUF.
    pub fn load(m: &Model, proj: usize) -> Sep {
        let t = m
            .tensor("v.tok_embd_sep")
            .cloned()
            .unwrap_or_else(|| panic!("mmproj: missing v.tok_embd_sep"));
        let flat = quant::dequantize_rows(m, &t, 0, t.n_rows());
        assert_eq!(
            (t.n_rows() as usize, flat.len() / t.n_rows() as usize),
            (4, proj),
            "v.tok_embd_sep is [4][{proj}]"
        );
        Sep {
            rows: flat.chunks(proj).map(|r| r.to_vec()).collect(),
        }
    }
}

/// One image as a single canvas chunk: everything the prompt layout needs.
pub struct Canvas {
    /// `[n_tokens][2048]`: the tile embeddings with the suffix rows interleaved.
    pub rows: Vec<f32>,
    /// Absolute M-RoPE positions (`[t, y, x]`), one per row of [`Self::rows`].
    pub pos: Vec<[u32; 3]>,
    /// IMAGE_PAD cells the prompt must hold (`rows.len() / 2048`).
    pub n_tokens: usize,
    /// Text positions the chunk consumes; the next text resumes at `pos_0 + n_pos`.
    pub n_pos: u32,
    /// Slice tile grid (columns, rows); `(0, 0)` for a single-tile image.
    pub grid: (usize, usize),
    /// Content id (hash of the original size and pixels).
    pub id: u64,
}

/// Assembles the chunk rows and positions from the tower's tile embeddings.
///
/// `pos_0` is the position of the chunk's first cell — the `<image>` (VISION_START)
/// token sits at `pos_0 - 1` and shares the spatial origin. `id` names the content
/// (see [`content_id`]); identical ids let the session share the prefix.
pub fn assemble(
    cfg: &Config47,
    plan: &SlicePlan,
    tiles: &[Vec<f32>],
    sep: &Sep,
    pos_0: u32,
    id: u64,
) -> Canvas {
    let suffixes = plan.suffixes();
    let rows = canvas_rows(cfg, tiles, &suffixes, &sep.rows);
    let (pos, n_pos) = canvas_pos(plan, cfg, pos_0);
    let n_tokens = rows.len() / cfg.proj;
    assert_eq!(pos.len(), n_tokens, "one position per row");
    assert_eq!(
        n_tokens,
        plan.total_cells(cfg) + suffixes.iter().map(|s| s.rows().len()).sum::<usize>(),
        "cells + suffix rows"
    );
    Canvas {
        rows,
        pos,
        n_tokens,
        n_pos,
        grid: (plan.grid.w, plan.grid.h),
        id,
    }
}

/// FNV-1a 64 over the size and the original pixels: the content id of one image.
pub fn content_id(w: usize, h: usize, px: &[u8]) -> u64 {
    const FNV: u64 = 0x0000_0100_0000_01b3;
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mut feed = |b: u64| {
        hash ^= b;
        hash = hash.wrapping_mul(FNV);
    };
    feed(w as u64);
    feed(h as u64);
    feed(px.len() as u64);
    for &b in px {
        feed(b as u64);
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::*;
    use vision::minicpmv::{Size, slice_plan};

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

    fn sep() -> Sep {
        Sep {
            rows: (0..4).map(|r| vec![100.0 + r as f32; 2048]).collect(),
        }
    }

    #[test]
    fn canvas_assembly_sliced() {
        let c = cfg();
        let plan = slice_plan(&c, Size { w: 1000, h: 800 });
        // 5 tiles of 63 cells (overview + 2×2 slices), tagged by tile index
        let tiles: Vec<Vec<f32>> = (0..5).map(|k| vec![k as f32 + 1.0; 63 * 2048]).collect();
        let id = content_id(1000, 800, &[7u8; 32]);
        let cv = assemble(&c, &plan, &tiles, &sep(), 10, id);
        // 315 content cells + 10 suffix rows
        assert_eq!(cv.n_tokens, 325);
        assert_eq!(cv.rows.len(), 325 * 2048);
        assert_eq!(cv.n_pos, 15);
        assert_eq!(cv.grid, (2, 2));
        // tile 0 then </image><slice>
        assert_eq!(cv.rows[63 * 2048], 100.0);
        assert_eq!(cv.rows[64 * 2048], 101.0);
        assert_eq!(cv.rows[65 * 2048], 2.0);
        // positions match the geometry verbatim; the origin is base = pos_0 − 1
        let (want, _) = canvas_pos(&plan, &c, 10);
        assert_eq!(cv.pos, want);
        assert_eq!(cv.pos[0], [10, 9, 9]);
        // the id is deterministic and sensitive to size and pixels
        assert_eq!(id, content_id(1000, 800, &[7u8; 32]));
        assert_ne!(id, content_id(1000, 801, &[7u8; 32]));
        assert_ne!(id, content_id(1000, 800, &[8u8; 32]));
    }

    #[test]
    fn canvas_assembly_single_tile() {
        let c = cfg();
        let plan = slice_plan(&c, Size { w: 448, h: 448 });
        let tiles = vec![vec![2.0f32; 64 * 2048]];
        let cv = assemble(
            &c,
            &plan,
            &tiles,
            &sep(),
            100,
            content_id(448, 448, &[1; 3]),
        );
        assert_eq!(cv.n_tokens, 65); // 8×8 cells + the </image> row
        assert_eq!(cv.n_pos, 2);
        assert_eq!(cv.grid, (0, 0));
        assert_eq!(cv.pos[0], [100, 99, 99]);
        assert_eq!(cv.pos[64], [101; 3]);
        assert_eq!(cv.rows[64 * 2048], 100.0); // sep row 0
    }
}
