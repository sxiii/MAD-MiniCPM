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
