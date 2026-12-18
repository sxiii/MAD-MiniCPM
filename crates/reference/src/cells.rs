//! Chunks of cells: text tokens and image embeddings with their M-RoPE positions (section 13.3).

use super::*;

/// Image embeddings standing in for token embeddings: `(first cell within the chunk, rows [n][2048])`.
pub type Images<'a> = &'a [(usize, &'a [f32])];

/// A chunk of cells: ids (`<|image_pad|>` at image cells), positions, and the image rows.
pub struct Cells<'a> {
    pub toks: &'a [u32],
    pub pos: &'a [[u32; 3]],
    /// Text position after the chunk.
    pub next_pos: u32,
    pub images: Images<'a>,
}

impl Reference<'_> {
    /// Run one chunk of text tokens that continues the sequence in `st`.
    pub fn forward(&self, st: &mut State, toks: &[u32], want: Logits, tr: &mut Trace) -> Output {
        let cells = Cells {
            toks,
            pos: &(0..toks.len() as u32)
                .map(|i| [st.next_pos + i; 3])
                .collect::<Vec<_>>(),
            next_pos: st.next_pos + toks.len() as u32,
            images: &[],
        };
        self.forward_cells(st, &cells, want, tr)
    }

    /// Token embeddings of `toks` with the rows of `images` in place of theirs.
    pub(crate) fn embed(&self, toks: &[u32], images: Images<'_>) -> Vec<f32> {
        let w = self.w;
        let mut e = Vec::with_capacity(toks.len() * D);
        for &tok in toks {
            e.extend(w.token_embd.dequant_rows(&w.model, tok as u64, 1));
        }
        for &(at, rows) in images {
            // `<|image_pad|>`, or `<|video_pad|>` in upstream's form of a video (`research/01` §13.4)
            let pad = toks[at];
            assert!(
                (pad == w.cfg.ple_image || pad == vision::video::VIDEO_PAD)
                    && toks[at..at + rows.len() / D].iter().all(|&t| t == pad),
                "image cells"
            );
            e[at * D..at * D + rows.len()].copy_from_slice(rows);
        }
        e
    }
}
