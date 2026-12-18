//! Images in a prompt (TODO V6): which cells they take, their positions, and their identity when a
//! request is compared with what the decoder holds.

use super::Session;
use crate::decode::Decoder;
use vision::video::VIDEO_PAD;
use vision::{Grid, IMAGE_PAD, Layout};

/// One image of a prompt: `grid.tokens()` cells from cell `at` on, each holding `<|image_pad|>` in the
/// prompt, with the vision tower's rows `[cells][2048]`. A frame pair of a video is the same thing
/// (`research/01` §13.4): one of these per pair, the stamps and delimiters between them as text; its
/// cells hold `<|image_pad|>` (llama.cpp's form) or `<|video_pad|>` (upstream's), one of the two
/// throughout — the token is what PLE hashes and the cell stores. `id` names the image's content (a hash of the
/// pixels and of how they were preprocessed): two requests share the state of an image's cells only if
/// their ids are equal.
#[derive(Clone, Copy)]
pub struct ImageCells<'a> {
    pub at: usize,
    pub grid: Grid,
    pub id: u64,
    pub rows: &'a [f32],
    /// MiniCPM-V 4.7 canvas layout (`crate::minicpmv_img`): the whole chunk — overview,
    /// slices and the suffix rows — is not a token grid. `None` for the qwen3vl path.
    pub canvas: Option<Canvas<'a>>,
}

/// A canvas chunk's layout: `cells` IMAGE_PAD cells with absolute M-RoPE positions
/// (`pos`, precomputed with the first cell's position as `pos_0` — the `<image>` token
/// sits one before), consuming `advance` text positions rather than `max(nx, ny)`.
/// `(grid_x, grid_y)` is the slice tile grid (`(0, 0)` for a single tile) and joins the
/// identity key.
#[derive(Clone, Copy)]
pub struct Canvas<'a> {
    pub cells: u32,
    pub pos: &'a [[u32; 3]],
    pub advance: u32,
    pub grid_x: u32,
    pub grid_y: u32,
}

impl<'a> ImageCells<'a> {
    /// Cells the image occupies in the prompt.
    fn tokens(&self) -> usize {
        match self.canvas {
            Some(c) => c.cells as usize,
            None => self.grid.tokens() as usize,
        }
    }

    /// The second identity word distinguishing one image's layout: for a canvas the
    /// cell count is the width and the tile grid packs into the height.
    fn ident(&self) -> (u32, u32) {
        match self.canvas {
            Some(c) => (c.cells, c.grid_x + 16 * c.grid_y),
            None => (self.grid.nx, self.grid.ny),
        }
    }
}

/// Ids at or above this stand for image cells in [`Plan::ident`] (the vocabulary ends far below).
const IDENT: u32 = 0x8000_0000;
/// A grid too small for the entire identity cannot contribute to a shared prefix.
const SHORT_IMAGE: u32 = 0xc000_0000;

// The first four cells carry the entire content ID, grid and pad type. The top
// nibble marks the first three as incomplete. A cancelled prefix or mismatch
// there must resume before the image, including images shorter than four cells.
pub(super) fn complete_prefix(shared: &[u32]) -> usize {
    let n = shared.len();
    match shared.last().map(|x| x >> 28) {
        Some(tag @ 9..=11) => n - (tag as usize - 8),
        _ => n,
    }
}

/// A prompt with its images laid out.
pub(super) struct Plan<'a> {
    images: &'a [ImageCells<'a>],
    /// The prompt with every image cell replaced by an id of its image: what sessions compare and keep.
    ident: Option<Vec<u32>>,
}

impl<'a> Plan<'a> {
    pub(super) fn new(prompt: &[u32], images: &'a [ImageCells<'a>]) -> Plan<'a> {
        if images.is_empty() {
            return Plan {
                images,
                ident: None,
            };
        }
        let mut ident = prompt.to_vec();
        let mut end = 0;
        for im in images {
            let n = im.tokens();
            assert!(
                im.at >= end && im.at + n < prompt.len(),
                "image cells out of order or at the prompt's end"
            );
            assert_eq!(im.rows.len(), n * 2048, "image rows");
            let pad = prompt[im.at];
            assert!(
                (pad == IMAGE_PAD || pad == VIDEO_PAD)
                    && prompt[im.at..im.at + n].iter().all(|&t| t == pad),
                "image cells must hold <|image_pad|> or <|video_pad|>"
            );
            let cells = &mut ident[im.at..im.at + n];
            cells.fill(IDENT);
            let (nx, ny) = im.ident();
            assert!(nx < 1 << 19 && ny < 1 << 28);
            let key = [
                0x9000_0000 | (im.id as u32 & 0x0fff_ffff),
                0xa000_0000 | ((im.id >> 28) as u32 & 0x0fff_ffff),
                0xb000_0000
                    | ((im.id >> 56) as u32)
                    | (u32::from(pad == VIDEO_PAD) << 8)
                    | (nx << 9),
                IDENT | ny,
            ];
            if n < key.len() {
                cells.fill(SHORT_IMAGE);
            } else {
                cells[..key.len()].copy_from_slice(&key);
            }
            end = im.at + n;
        }
        Plan {
            images,
            ident: Some(ident),
        }
    }

    pub(super) fn ident<'p>(&'p self, prompt: &'p [u32]) -> &'p [u32] {
        self.ident.as_deref().unwrap_or(prompt)
    }

    /// Writes the identity of the prompt's cells over the first cells of `seq`.
    pub(super) fn mark(&self, seq: &mut [u32]) {
        if let Some(id) = &self.ident {
            let n = id.len().min(seq.len());
            seq[..n].copy_from_slice(&id[..n]);
            // Stored and incoming markers must differ for grids too short
            // to hold a full key. Text prefixes keep the plain equality loop.
            for im in self.images {
                if im.at < n && im.tokens() < 4 {
                    seq[im.at] = SHORT_IMAGE + 1;
                }
            }
        }
    }

    pub(super) fn is_image(&self, cell: usize) -> bool {
        self.images
            .iter()
            .any(|im| (im.at..im.at + im.tokens()).contains(&cell))
    }

    /// Image rows of the chunk `[pos, pos + n)`: (first column, rows).
    pub(super) fn rows_in(&self, pos: usize, n: usize) -> Vec<(usize, &'a [f32])> {
        self.images
            .iter()
            .filter_map(|im| {
                let (a, b) = (im.at.max(pos), (im.at + im.tokens()).min(pos + n));
                (a < b).then(|| (a - pos, &im.rows[(a - im.at) * 2048..(b - im.at) * 2048]))
            })
            .collect()
    }

    /// After the resume at cell `start`: the positions of the cells from there on go to the decoder.
    pub(super) fn place(&self, dec: &mut Decoder, start: usize, np: usize, prefill: bool) {
        assert!(
            self.images.is_empty() || (dec.vision() && prefill),
            "images need vision and prefill"
        );
        if dec.vision() {
            // from the start of the block the first new cell belongs to (its pooled key)
            let (pos, next) = self.positions(np);
            dec.set_positions((start & !3) as u32, &pos[start & !3..], next);
        }
    }

    /// A cancelled prompt: the session keeps the cells before `pos` and the token at `pos` (parking a
    /// speculative sequence can need it for catch-up after a window). Inside an image no token
    /// stands for the cell at `pos` — and none is needed: image cells come from prefill chunks, which
    /// leave no catch-up behind (`ready`: with speculation the hidden row and the MTP cache are
    /// level with `pos`, [`Decoder::prefill_ready`]). The cell's identity takes the token's place,
    /// the retry goes on in the middle of the image, and the checkpoints before it stay usable.
    /// Only a state that a chunk cannot continue is given up.
    pub(super) fn keep(
        &self,
        sess: &mut Session,
        prompt: &[u32],
        pos: usize,
        spec: bool,
        ready: bool,
    ) {
        if !self.is_image(pos) || !spec || ready {
            sess.seq.extend_from_slice(&prompt[..=pos]);
            self.mark(&mut sess.seq);
            (sess.fed, sess.spec, sess.np) = (pos, spec, pos + 1);
        }
    }

    /// Whether a prompt checkpoint is due at `pos` (`every` cells after the last one at `last`) — never
    /// where the next cell is an image's: no token stands for it.
    pub(super) fn due(&self, every: usize, pos: usize, last: usize, np: usize) -> bool {
        every > 0 && pos < np - 1 && pos - last >= every && !self.is_image(pos)
    }

    /// The chunk `[pos, pos + n)`: its image rows, and whether it goes through prefill (`fits`: prefill is
    /// on and the chunk fits). Text chunks below `min` cells are left to windows and steps; image cells
    /// go through chunks only, whatever the size.
    pub(super) fn chunk(
        &self,
        pos: usize,
        n: usize,
        fits: bool,
        min: usize,
    ) -> (Vec<(usize, &'a [f32])>, bool) {
        let rows = self.rows_in(pos, n);
        let want = fits && (n >= min || !rows.is_empty());
        assert!(
            want || !self.is_image(pos),
            "image cell outside a prefill chunk"
        );
        (rows, want)
    }

    /// M-RoPE position of every prompt cell and the text position after the prompt.
    pub(super) fn positions(&self, np: usize) -> (Vec<[u32; 3]>, u32) {
        let mut l = Layout::default();
        let mut cell = 0;
        for im in self.images {
            l.pos
                .extend((0..(im.at - cell) as u32).map(|i| [l.next + i; 3]));
            l.next += (im.at - cell) as u32;
            let n = im.tokens();
            match im.canvas {
                // absolute positions, precomputed by the caller with pos_0 = l.next
                Some(c) => {
                    assert_eq!(c.pos.len(), n, "canvas positions cover the cells");
                    l.pos.extend_from_slice(c.pos);
                    l.next += c.advance;
                }
                None => {
                    l.pos.extend((0..n as u32).map(|i| im.grid.pos(l.next, i)));
                    l.next += im.grid.advance();
                }
            }
            cell = im.at + n;
        }
        l.pos
            .extend((0..(np - cell) as u32).map(|i| [l.next + i; 3]));
        (l.pos, l.next + (np - cell) as u32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan() {
        let g = Grid { nx: 4, ny: 3 };
        let rows = vec![0f32; 12 * 2048];
        let mut prompt = vec![1, 2, 3];
        prompt.extend([IMAGE_PAD; 12]);
        prompt.extend([4, 5]);
        let a = [ImageCells {
            at: 3,
            grid: g,
            id: 7,
            rows: &rows,
            canvas: None,
        }];
        let b = [ImageCells {
            at: 3,
            grid: g,
            id: 8,
            rows: &rows,
            canvas: None,
        }];
        let (pa, pb) = (Plan::new(&prompt, &a), Plan::new(&prompt, &b));
        // identity: text as it is, image cells by image
        assert_eq!(pa.ident(&prompt)[..3], [1, 2, 3]);
        assert!(pa.ident(&prompt)[3..15].iter().all(|&x| x >= IDENT));
        let high = [ImageCells {
            id: 7 | (1 << 63),
            ..a[0]
        }];
        let ph = Plan::new(&prompt, &high);
        let same = |other: &[u32]| super::super::common(pa.ident(&prompt), other);
        assert_eq!(same(ph.ident(&prompt)), 3);
        for end in 4..7 {
            assert_eq!(same(&pa.ident(&prompt)[..end]), 3);
        }
        assert_eq!(same(&pa.ident(&prompt)[..7]), 7);
        assert_ne!(pa.ident(&prompt)[3], pb.ident(&prompt)[3]);
        assert_eq!(pa.ident(&prompt)[15..], [4, 5]);
        // positions as vision::Layout
        let mut l = Layout::default();
        l.text(&[1, 2, 3]);
        l.image(g);
        l.text(&[4, 5]);
        assert_eq!(pa.positions(prompt.len()), (l.pos, l.next));
        // rows of a chunk that starts inside the image
        let r = pa.rows_in(10, 6);
        assert_eq!((r.len(), r[0].0, r[0].1.len()), (1, 0, 5 * 2048));
        assert!(pa.is_image(14) && !pa.is_image(15) && !pa.is_image(2));
        assert!(Plan::new(&prompt, &[]).rows_in(0, 17).is_empty());
    }

    /// A MiniCPM-V 4.7 canvas: absolute positions verbatim, `advance` text positions
    /// after the chunk, and the tile grid in the identity key.
    #[test]
    fn canvas_image() {
        let rows = vec![0f32; 5 * 2048];
        // text at 0..2, the canvas at 2..7: pos_0 = 2, base = 1, then advance 3
        let pos: Vec<[u32; 3]> = vec![[2, 1, 1], [2, 2, 1], [2, 1, 2], [3; 3], [4; 3]];
        let mut prompt = vec![1, 2];
        prompt.extend([IMAGE_PAD; 5]);
        prompt.extend([3]);
        let mk = |grid_y| {
            [ImageCells {
                at: 2,
                grid: Grid { nx: 5, ny: 1 },
                id: 7,
                rows: &rows,
                canvas: Some(Canvas {
                    cells: 5,
                    pos: &pos,
                    advance: 3,
                    grid_x: 2,
                    grid_y,
                }),
            }]
        };
        let a = mk(2);
        let plan = Plan::new(&prompt, &a);
        // positions: the canvas cells take theirs verbatim; text resumes at 2 + 3
        let mut l = Layout::default();
        l.text(&[1, 2]);
        l.pos.extend_from_slice(&pos);
        l.next = 5;
        l.text(&[3]);
        assert_eq!(plan.positions(prompt.len()), (l.pos, l.next));
        // identity: same id, different tile grids → different keys
        let b = mk(3);
        let other = Plan::new(&prompt, &b);
        assert_ne!(plan.ident(&prompt), other.ident(&prompt));
        let same = |o: &[u32]| super::super::common(plan.ident(&prompt), o);
        // the grids differ in the last identity word: a partial key must not be shared,
        // the divergence resumes before the image
        assert_eq!(same(other.ident(&prompt)), 2);
        // chunk plumbing sees all five cells
        let r = plan.rows_in(4, 6);
        assert_eq!((r.len(), r[0].0, r[0].1.len()), (1, 0, 3 * 2048));
        assert!(plan.is_image(6) && !plan.is_image(7));
    }

    #[test]
    fn short_image_stops_reuse_even_with_a_shared_suffix() {
        let prompt = [1, IMAGE_PAD, 2, 3];
        let im = [ImageCells {
            at: 1,
            grid: Grid { nx: 1, ny: 1 },
            id: 8,
            rows: &[0.; 2048],
            canvas: None,
        }];
        let plan = Plan::new(&prompt, &im);
        let seq = plan.ident(&prompt);
        let mut stored = prompt;
        plan.mark(&mut stored);
        assert_eq!(super::super::common(seq, &stored), 1);
    }

    /// A prompt cancelled inside an image keeps its cells (the checkpoints before the image stay
    /// usable and the retry goes on where the chunk ended).
    #[test]
    fn keep_inside_an_image() {
        let g = Grid { nx: 4, ny: 3 };
        let rows = vec![0f32; 12 * 2048];
        let mut prompt = vec![1, 2, 3];
        prompt.extend([IMAGE_PAD; 12]);
        prompt.extend([4, 5]);
        let im = [ImageCells {
            at: 3,
            grid: g,
            id: 7,
            rows: &rows,
            canvas: None,
        }];
        let plan = Plan::new(&prompt, &im);
        let kept = |pos: usize, spec: bool, ready: bool| {
            let mut sess = Session::default();
            plan.keep(&mut sess, &prompt, pos, spec, ready);
            (sess.fed, sess.np, sess.seq.len())
        };
        // text: as before, whatever the decoder's state
        assert_eq!(kept(2, true, false), (2, 3, 3));
        assert_eq!(kept(16, true, false), (16, 17, 17));
        // inside the image, after a chunk
        assert_eq!(kept(9, true, true), (9, 10, 10));
        assert_eq!(kept(9, false, false), (9, 10, 10));
        // a state no chunk continues: given up
        assert_eq!(kept(9, true, false), (0, 0, 0));
        // what is kept names the image, not the pad token
        let mut sess = Session::default();
        plan.keep(&mut sess, &prompt, 9, true, true);
        assert_eq!(sess.seq[..], plan.ident(&prompt)[..10]);
        assert!(sess.seq[9] >= IDENT);
    }

    /// A video: one grid per frame pair, text between them, `<|video_pad|>` in the cells.
    #[test]
    fn video_plan() {
        let g = Grid { nx: 5, ny: 3 };
        let n = g.tokens() as usize;
        let rows = vec![0f32; n * 2048];
        let (mut prompt, mut l, mut at) = (Vec::new(), Layout::default(), Vec::new());
        let text = |prompt: &mut Vec<u32>, l: &mut Layout, ids: &[u32]| {
            prompt.extend(ids);
            l.text(ids);
        };
        text(&mut prompt, &mut l, &[1, 2]);
        for k in 0..3u32 {
            text(
                &mut prompt,
                &mut l,
                &[27, 15 + k, 13, 18, 6283, 29, vision::VISION_START],
            );
            at.push(prompt.len());
            prompt.extend(vec![VIDEO_PAD; n]);
            l.cells(g, VIDEO_PAD);
            text(&mut prompt, &mut l, &[vision::VISION_END]);
        }
        text(&mut prompt, &mut l, &[4, 5]);
        let cells = |ids: [u64; 3]| -> Vec<ImageCells<'_>> {
            (0..3)
                .map(|k| ImageCells {
                    at: at[k],
                    grid: g,
                    id: ids[k],
                    rows: &rows,
                    canvas: None,
                })
                .collect()
        };
        let (a, b) = (cells([7, 8, 9]), cells([7, 80, 9]));
        let (pa, pb) = (Plan::new(&prompt, &a), Plan::new(&prompt, &b));
        // every pair is placed as an image: the positions of vision::Layout
        assert_eq!(pa.positions(prompt.len()), (l.pos.clone(), l.next));
        assert_eq!(l.toks, prompt);
        // another second pair: the cells up to it keep their identity, its own do not
        let (ia, ib) = (pa.ident(&prompt), pb.ident(&prompt));
        assert_eq!(ia[..at[1]], ib[..at[1]]);
        assert_ne!(ia[at[1]], ib[at[1]]);
        assert_ne!(ia[at[0]], ia[at[1]]);
        // a chunk over the end of the first pair and the start of the second
        let r = pa.rows_in(at[0] + n - 2, 2 + 8 + 3);
        assert_eq!(r.len(), 2);
        assert_eq!((r[0].0, r[0].1.len()), (0, 2 * 2048));
        assert_eq!((r[1].0, r[1].1.len()), (10, 3 * 2048));
        // a checkpoint may fall on the text between two pairs, never inside one
        assert!(pa.due(4, at[0] + n + 1, 0, prompt.len()));
        assert!(!pa.due(4, at[1] + 1, 0, prompt.len()));
    }
}
