//! The MiniCPM engine with or without the DSpark drafter: one decoder, two configurations.

use engine::minicpm::MiniCpmDecoder;
use engine::minicpm_spec::{MiniCpmSpec, RoundOut, SpecStats};
use engine::sample::{SampleOut, SampleParams};

/// The engine, with or without speculation. The variants are exclusive configurations of one
/// decoder, never live together; the size difference is the drafter's cache.
#[allow(clippy::large_enum_variant)]
pub(super) enum Driver<'g, 'm> {
    Spec(MiniCpmSpec<'g, 'm>),
    Plain(MiniCpmDecoder<'g, 'm>),
}

impl<'g, 'm> Driver<'g, 'm> {
    pub(super) fn reset(&mut self) -> gpu::Result<()> {
        match self {
            Driver::Spec(s) => s.dec.reset(),
            Driver::Plain(d) => d.reset(),
        }
    }

    /// One prompt token; the sample is the prediction for the token after it. In spec mode the
    /// step's feature taps go into the drafter's cache.
    pub(super) fn prompt_step(&mut self, tok: u32, pos: u32, prm: &SampleParams) -> gpu::Result<SampleOut> {
        match self {
            Driver::Spec(s) => s.prompt_step(tok, pos, prm),
            Driver::Plain(d) => d.step(tok, pos, prm),
        }
    }

    /// An image canvas: the M-RoPE positions of `rows.len() / 2048` cells from `cell0`, text
    /// resuming at `next`; then one step per tower row.
    pub(super) fn prompt_cells(
        &mut self,
        cell0: u32,
        rows: &[f32],
        pos3: &[[u32; 3]],
        next: u32,
        prm: &SampleParams,
    ) -> gpu::Result<()> {
        match self {
            Driver::Spec(s) => s.prompt_cells(cell0, rows, pos3, next, prm),
            Driver::Plain(d) => {
                d.set_positions(cell0, pos3, next);
                for (i, row) in rows.chunks(2048).enumerate() {
                    d.step_row(row, 0, cell0 + i as u32, prm)?;
                }
                Ok(())
            }
        }
    }

    /// One step of the generated sequence — plain mode's whole generation.
    pub(super) fn step(&mut self, tok: u32, pos: u32, prm: &SampleParams) -> gpu::Result<SampleOut> {
        match self {
            Driver::Spec(s) => s.dec.step(tok, pos, prm),
            Driver::Plain(d) => d.step(tok, pos, prm),
        }
    }

    /// One speculation round; `None` in plain mode. All four window columns share one `prm`
    /// (penalties and `rnd` do not vary within a round — correctness stays bounded by the
    /// window verify, only the draft acceptance can move).
    pub(super) fn round(
        &mut self,
        anchor: u32,
        pos0: u32,
        prm: &SampleParams,
        nctx: u32,
    ) -> gpu::Result<Option<RoundOut>> {
        match self {
            Driver::Spec(s) => s.round(anchor, pos0, prm, nctx).map(Some),
            Driver::Plain(_) => Ok(None),
        }
    }

    pub(super) fn reset_stats(&mut self) {
        if let Driver::Spec(s) = self {
            s.stats = SpecStats::default();
        }
    }

    /// Drafts offered / accepted since the last [`Self::reset_stats`].
    pub(super) fn draft_counts(&self) -> (usize, usize) {
        match self {
            Driver::Spec(s) => (s.stats.drafted as usize, s.stats.accepted as usize),
            Driver::Plain(_) => (0, 0),
        }
    }

    pub(super) fn destroy(self) {
        match self {
            Driver::Spec(MiniCpmSpec { dec, drafter, .. }) => {
                dec.destroy();
                drafter.destroy();
            }
            Driver::Plain(d) => d.destroy(),
        }
    }
}
