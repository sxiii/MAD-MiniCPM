//! DSpark speculation rounds for MiniCPM-V 4.7 (phase 4): the drafter proposes, the trunk verifies a
//! window of `[anchor, p1..p(cols-1)]`, the accepted prefix commits and its feature taps feed the
//! next round's inject. The width `cols` adapts to the drafter's acceptance (item 7, see
//! [`MiniCpmSpec::window_width`]); the diagram shows the full [`WIN_COLS`] window.
//!
//! ```text
//! round:  proposals = drafter.draft(anchor, pos0)               (15, greedy Markov chain)
//!         window [anchor, p1, p2, p3] at pos0                   (trunk, one sample per column)
//!         accept: walk the columns; column i's sample t_i is taken; stop when t_i != p_{i+1} or
//!         t_i ends the generation; if every draft matched, the last column's sample is taken too
//!         accept(n): the window's first n columns join the sequence; inject their taps (from the
//!         window scratch) into the drafter's cache at pos0..pos0+n-1
//!         anchor = the last taken sample, pos0 += n
//! ```
//!
//! The anchor is the token the trunk sampled last — never forwarded yet, so its features are not
//! known; the drafter does not need them (the block runs on the anchor's embedding row and the
//! injected cache of the committed tokens). During the prompt every plain step's feature taps are
//! injected one token at a time (a 40 KB host round-trip per token — negligible next to the step).
//!
//! Greedy only for now (the sampler runs with neutral parameters; the conf-head width gate and
//! sampling with draw hand-back are tuning knobs for later).

use crate::minicpm::{MiniCpmDecoder, WIN_COLS};
use crate::minicpm_dspark::{DsparkDrafter, DsparkOut, NL};
use crate::sample::{SampleOut, SampleParams};
use gpu::Result;
use std::time::Instant;

// Item 7 (adaptive window width): a running estimate of the accepted-draft fraction picks the
// window width for the next round. The full [`WIN_COLS`] window verifies and drafts `WIN_COLS - 1`
// proposals; a wide window only pays while those proposals keep matching — on the creative prompts
// (acceptance near a third) the extra draft steps and verify columns cost more than the tokens they
// carry, so the window narrows. The estimate is an EMA over each round's accepted/drafted; it is
// width-independent enough to settle (the accept rule keeps the output the greedy reference at any
// width, so a different width never changes what is produced, only how many rounds it takes).
/// Weight of the previous estimate in the EMA.
const EMA_DECAY: f32 = 0.7;
/// At or above this acceptance the full window runs.
const WIDE_MIN: f32 = 0.55;
/// At or above this acceptance the window runs one column narrower; below, the narrowest.
const MID_MIN: f32 = 0.35;
/// The estimate a fresh engine starts with (maps to the full window — today's behaviour until the
/// acceptance proves otherwise).
const EMA_START: f32 = 0.6;

/// Outcome of one round.
#[derive(Clone, Debug)]
pub struct RoundOut {
    /// The tokens that joined the sequence (the window's columns, in order).
    pub taken: Vec<u32>,
    /// Drafts the trunk confirmed (sample equal to the draft).
    pub confirmed: usize,
    /// The drafter's output. The fast path only fills the first `cols - 1` proposals — the tail
    /// and all confidences are zero (a full chain is [`DsparkDrafter::draft_run`]).
    pub draft: DsparkOut,
    /// Wall seconds of the draft, the window and the whole round.
    pub draft_s: f64,
    pub window_s: f64,
    pub round_s: f64,
}

/// Round statistics.
#[derive(Clone, Debug, Default)]
pub struct SpecStats {
    pub rounds: u64,
    pub drafted: u64,
    pub accepted: u64,
    /// Per-position confirmation counts (position 0 = draft 1).
    pub confirmed_at: [u64; WIN_COLS as usize - 1],
    pub draft_s: f64,
    pub window_s: f64,
    pub inject_s: f64,
}

impl SpecStats {
    /// Mean tokens committed per round (the produced tokens: the anchor's column sample chain).
    pub fn mean_taken(&self) -> f64 {
        if self.rounds == 0 {
            0.0
        } else {
            (self.accepted + self.rounds as u64) as f64 / self.rounds as f64
        }
    }
}

pub struct MiniCpmSpec<'g, 'm> {
    pub dec: MiniCpmDecoder<'g, 'm>,
    pub drafter: DsparkDrafter<'g>,
    pub stats: SpecStats,
    /// End-of-generation tokens (the server's stop set; empty = only the decoder's own eos/pad).
    pub eog: Vec<u32>,
    /// Running accepted-draft estimate driving [`Self::window_width`] (item 7); persists across
    /// requests so the width follows the recent prompt mix.
    acc_ema: f32,
}

impl<'g, 'm> MiniCpmSpec<'g, 'm> {
    pub fn new(
        dec: MiniCpmDecoder<'g, 'm>,
        drafter: DsparkDrafter<'g>,
        eog: Vec<u32>,
    ) -> Self {
        MiniCpmSpec {
            dec,
            drafter,
            stats: SpecStats::default(),
            eog,
            acc_ema: EMA_START,
        }
    }

    /// The window width for the next round (item 7): full while the acceptance stays high, one
    /// column narrower in the middle band, narrowest when the drafter's proposals mostly miss.
    fn window_width(&self) -> u32 {
        if self.acc_ema >= WIDE_MIN {
            WIN_COLS
        } else if self.acc_ema >= MID_MIN {
            WIN_COLS - 1
        } else {
            WIN_COLS - 2
        }
    }

    /// A prompt token: one plain step whose feature taps go into the drafter's cache at `pos`.
    /// Returns the sampled token (the caller feeds it back as the next prompt token's id chain only
    /// if it wants the prediction; for a prompt the token itself is what matters).
    pub fn prompt_step(&mut self, tok: u32, pos: u32, prm: &SampleParams) -> Result<SampleOut> {
        let out = self.dec.step(tok, pos, prm)?;
        // the step's taps are the injected K/V context of the drafter at this position
        let feats = self.dec.dump_features()?;
        let t = Instant::now();
        self.drafter.inject_run(&feats, pos)?;
        self.stats.inject_s += t.elapsed().as_secs_f64();
        Ok(out)
    }

    /// An image canvas (phase 6): sets the M-RoPE positions of `rows.len() / 2048` cells starting
    /// at `cell0` — cell `i` rotates by `pos3[i]`, text continues at `next` — then runs one plain
    /// step per row (the tower's embeddings, [`MiniCpmDecoder::step_row`]), injecting each step's
    /// feature taps into the drafter's cache like [`MiniCpmSpec::prompt_step`]. The cells' sampled
    /// outputs are meaningless (pad cells carry no token of interest); the caller reads the first
    /// prediction from the step after the canvas.
    pub fn prompt_cells(
        &mut self,
        cell0: u32,
        rows: &[f32],
        pos3: &[[u32; 3]],
        next: u32,
        prm: &SampleParams,
    ) -> Result<()> {
        assert_eq!(rows.len(), pos3.len() * 2048, "one 2048-float row per cell");
        self.dec.set_positions(cell0, pos3, next);
        for (i, row) in rows.chunks(2048).enumerate() {
            let pos = cell0 + i as u32;
            self.dec.step_row(row, 0, pos, prm)?;
            let feats = self.dec.dump_features()?;
            let t = Instant::now();
            self.drafter.inject_run(&feats, pos)?;
            self.stats.inject_s += t.elapsed().as_secs_f64();
        }
        Ok(())
    }

    /// One speculation round: draft, verify `[anchor, p1..p(cols-1)]`, accept, inject the accepted
    /// taps. Returns the round's outcome; `anchor` sits at `pos0` (the sequence's next position).
    /// The width `cols` follows [`Self::window_width`] (item 7).
    pub fn round(
        &mut self,
        anchor: u32,
        pos0: u32,
        prm: &SampleParams,
        nctx: u32,
    ) -> Result<RoundOut> {
        let t_round = Instant::now();
        let cols = self.window_width() as usize;
        // draft: only the proposals the window verifies (cols-1); the remaining Markov slots and
        // the conf head would be full-vocab mat-vecs nothing consumes (~4 ms a round)
        let t = Instant::now();
        let draft = self
            .drafter
            .draft_run_n(anchor, pos0, nctx, (cols - 1) as u32)?;
        let draft_s = t.elapsed().as_secs_f64();
        // window [anchor, p1 .. p(cols-1)]
        let mut toks = Vec::with_capacity(cols);
        toks.push(anchor);
        toks.extend_from_slice(&draft.proposals[..cols - 1]);
        let t = Instant::now();
        let outs: Vec<SampleOut> = self.dec.window(&toks, pos0, prm)?;
        let window_s = t.elapsed().as_secs_f64();
        // the accept rule (llama.cpp's greedy-draft rule): column i's sample must equal draft i+1
        let samples: Vec<u32> = outs.iter().map(|o| o.token).collect();
        let mut taken = Vec::with_capacity(cols);
        let mut confirmed = 0usize;
        for i in 0..cols {
            taken.push(samples[i]);
            // the last column verifies no draft — its sample is the bonus token after the last
            // proposal, so it always joins the sequence (toks[i + 1] is out of bounds there)
            if i + 1 == cols {
                confirmed = i + 1;
                break;
            }
            if samples[i] != toks[i + 1] || self.eog.contains(&samples[i]) {
                if samples[i] == toks[i + 1] {
                    confirmed = i + 1;
                }
                break;
            }
            confirmed = i + 1;
        }
        // every column confirmed: the last column's sample is the bonus token
        let n_cols = taken.len() as u32;
        self.dec.accept(n_cols);
        // inject the accepted columns' taps into the drafter's cache (straight from the window scratch)
        let t = Instant::now();
        self.drafter.inject_cols_from(
            self.dec.taps_addr(),
            self.dec.taps_col_stride() as u64,
            pos0,
            n_cols,
        )?;
        self.stats.inject_s += t.elapsed().as_secs_f64();
        // stats
        self.stats.rounds += 1;
        self.stats.drafted += (cols - 1) as u64;
        self.stats.accepted += (n_cols - 1) as u64;
        for i in 0..confirmed.min(cols - 1) {
            self.stats.confirmed_at[i] += 1;
        }
        // fold this round's accepted fraction into the estimate that picks the next width
        let round_acc = (n_cols - 1) as f32 / (cols - 1) as f32;
        self.acc_ema = EMA_DECAY * self.acc_ema + (1.0 - EMA_DECAY) * round_acc;
        self.stats.draft_s += draft_s;
        self.stats.window_s += window_s;
        Ok(RoundOut {
            taken,
            confirmed,
            draft,
            draft_s,
            window_s,
            round_s: t_round.elapsed().as_secs_f64(),
        })
    }
}

/// The feature taps of one committed token (for [`MiniCpmDecoder::dump_features`] parity checks).
pub const TAP_FLOATS: usize = NL as usize * 2048;