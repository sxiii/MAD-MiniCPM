//! What a [`super::SlicePlan`] contributes to the prompt: the separator rows
//! (`Suffix`, the `mtmd_suffix_rows` table) and the cell/position accounting the canvas
//! embedding needs.

use super::{Config47, Size, SlicePlan};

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

