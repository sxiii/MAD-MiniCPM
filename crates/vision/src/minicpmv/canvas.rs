//! The canvas geometry: tile coordinates onto the resized canvas (`canvas_scale`),
//! the per-patch canvas positions the tower's RoPE section reads (`canvas_pos`), and the
//! interleaved `[rows][width]` f32 rows (`canvas_rows`). Pure geometry — the engine side
//! only records what comes out.

use super::{Config47, Size, SlicePlan, Suffix};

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
