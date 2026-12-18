//! The vision side of the one model this engine runs: the mmproj GGUF of Qwen4-35B-A3B (arch `clip`,
//! projector `qwen3vl_merger`), an unmodified Qwen3-VL ViT (`research/01-model-spec.md` §13).
//!
//! This crate holds what does not need a tower: the hyperparameters ([`Config`]), the preprocessing that
//! turns RGB8 pixels into the tower's input ([`prep`]) and the geometry of an image in the token sequence
//! ([`Grid`]). The fp32 tower is `reference::vit`, the GPU tower `engine::vit`.

pub use gguf;

mod config;
pub mod geom;
pub mod minicpmv;
pub mod prep;
pub mod video;
pub use config::*;

#[derive(Debug)]
pub struct Error(pub String);
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Error {}
impl From<gguf::Error> for Error {
    fn from(e: gguf::Error) -> Self {
        Error(e.to_string())
    }
}
pub type Result<T> = std::result::Result<T, Error>;

/// Token id the language model stores and hashes (PLE) for every image cell: `<|image_pad|>`.
pub const IMAGE_PAD: u32 = 248056;
pub const VISION_START: u32 = 248053;
pub const VISION_END: u32 = 248054;

/// An image as the language model sees it: `nx × ny` embeddings, row-major.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Grid {
    pub nx: u32,
    pub ny: u32,
}

impl Grid {
    /// Cells (embeddings) of the image.
    pub fn tokens(self) -> u32 {
        self.nx * self.ny
    }
    /// What the image adds to the text position: the next token after it sits at `p + advance`.
    pub fn advance(self) -> u32 {
        self.nx.max(self.ny)
    }
    /// M-RoPE position `(t, y, x)` of embedding `i` of an image whose first cell has text position `p`
    /// (llama.cpp `tools/mtmd/mtmd.cpp`, `mtmd_image_tokens_get_decoder_pos`).
    pub fn pos(self, p: u32, i: u32) -> [u32; 3] {
        [p, p + i / self.nx, p + i % self.nx]
    }
}

/// A token sequence with images laid out: what the language model is fed, cell by cell.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Layout {
    /// One id per cell; image cells hold [`IMAGE_PAD`].
    pub toks: Vec<u32>,
    /// M-RoPE position `(t, y, x)` per cell; text cells have all three equal.
    pub pos: Vec<[u32; 3]>,
    /// `(first cell, grid)` of every image, in order.
    pub images: Vec<(usize, Grid)>,
    /// Text position of the next cell.
    pub next: u32,
}

impl Layout {
    /// A layout that continues at text position `next`.
    pub fn at(next: u32) -> Layout {
        Layout {
            next,
            ..Layout::default()
        }
    }
    pub fn text(&mut self, ids: &[u32]) {
        for &id in ids {
            self.toks.push(id);
            self.pos.push([self.next; 3]);
            self.next += 1;
        }
    }
    /// The cells of one image (without `<|vision_start|>` / `<|vision_end|>`).
    pub fn image(&mut self, g: Grid) {
        self.cells(g, IMAGE_PAD);
    }
    /// The cells of one grid of embeddings that store `tok`: an image, or one frame pair of a video
    /// (placed exactly as an image; `tok` is [`IMAGE_PAD`] in llama.cpp's form, [`video::VIDEO_PAD`]
    /// upstream, `research/01` §13.4).
    pub fn cells(&mut self, g: Grid, tok: u32) {
        self.images.push((self.toks.len(), g));
        for i in 0..g.tokens() {
            self.toks.push(tok);
            self.pos.push(g.pos(self.next, i));
        }
        self.next += g.advance();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout() {
        let mut l = Layout::default();
        l.text(&[1, 2, VISION_START]);
        l.image(Grid { nx: 4, ny: 3 });
        l.text(&[VISION_END, 7]);
        assert_eq!(l.toks.len(), 3 + 12 + 2);
        assert_eq!(l.pos[2], [2, 2, 2]);
        assert_eq!(l.pos[3], [3, 3, 3]); // first image cell
        assert_eq!(l.pos[3 + 5], [3, 4, 4]); // i = 5: row 1, column 1
        assert_eq!(l.pos[3 + 11], [3, 5, 6]);
        assert_eq!(l.pos[15], [7, 7, 7]); // 3 + max(4, 3)
        assert_eq!((l.next, l.images[0].0), (9, 3));
    }
}
