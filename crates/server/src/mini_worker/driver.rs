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

    /// Commits the last window's accepted columns now (the prefix-cache snapshot needs a fully
    /// committed boundary; a plain step does this by itself, a round leaves it pending).
    pub(super) fn flush(&mut self) -> gpu::Result<()> {
        match self {
            Driver::Spec(s) => s.dec.flush(),
            Driver::Plain(d) => d.flush(),
        }
    }

    // ---- batched windows (phase 8, item 9): the batch path never touches the drafter ----

    /// One batched decode round: `seqs[i]` decodes on slot `slots[i]` in one forward.
    pub(super) fn wbatch(
        &mut self,
        slots: &[usize],
        seqs: &[engine::minicpm::WBatchStep<'_>],
    ) -> gpu::Result<Vec<SampleOut>> {
        match self {
            Driver::Spec(s) => s.dec.wbatch(slots, seqs),
            Driver::Plain(d) => d.wbatch(slots, seqs),
        }
    }

    /// Zeroes a slot's GDN states (a fresh sequence in that slot).
    pub(super) fn zero_slot(&self, slot: u32) -> gpu::Result<()> {
        match self {
            Driver::Spec(s) => s.dec.zero_slot(slot),
            Driver::Plain(d) => d.zero_slot(slot),
        }
    }

    /// Copies a slot's GDN states and KV cells into another slot (the prompt migration).
    pub(super) fn copy_slot(&self, src: u32, dst: u32, cells: u32) -> gpu::Result<()> {
        match self {
            Driver::Spec(s) => s.dec.copy_slot(src, dst, cells),
            Driver::Plain(d) => d.copy_slot(src, dst, cells),
        }
    }

    /// The number of sequence slots.
    pub(super) fn seq_cap(&self) -> u32 {
        match self {
            Driver::Spec(s) => s.dec.seq_cap(),
            Driver::Plain(d) => d.seq_cap(),
        }
    }

    /// Records the GDN state download into the host staging buffer `dst` (the slot-A snapshot;
    /// the KV comes with the slot B).
    pub(super) fn save_gdn_rec(&self, r: &mut gpu::Recorder<'_>, dst: &gpu::Buffer) {
        match self {
            Driver::Spec(s) => s.dec.save_gdn_rec(r, dst),
            Driver::Plain(d) => d.save_gdn_rec(r, dst),
        }
    }

    /// Records the target KV cells `0..len` into `kv` and, in spec mode, the drafter's injected
    /// K/V into `dkv` (untouched in plain mode); the slot-B snapshot.
    pub(super) fn save_kv_rec(
        &self,
        r: &mut gpu::Recorder<'_>,
        kv: &gpu::Buffer,
        dkv: &gpu::Buffer,
        len: u32,
    ) {
        match self {
            Driver::Spec(s) => {
                s.dec.save_kv_rec(r, kv, len);
                s.drafter.save_kv_rec(r, dkv, len);
            }
            Driver::Plain(d) => d.save_kv_rec(r, kv, len),
        }
    }

    /// Records the restore from the snapshot buffers: `gdn` from the chosen slot, `kv`/`dkv` from
    /// the shared blobs (packed at `packed` cells per layer), the sequence restarting at cell `len`.
    pub(super) fn restore_rec(
        &mut self,
        r: &mut gpu::Recorder<'_>,
        gdn: &gpu::Buffer,
        kv: &gpu::Buffer,
        dkv: &gpu::Buffer,
        packed: u32,
        len: u32,
    ) {
        match self {
            Driver::Spec(s) => {
                s.dec.restore_rec(r, gdn, kv, packed, len);
                s.drafter.restore_kv_rec(r, dkv, packed, len);
            }
            Driver::Plain(d) => d.restore_rec(r, gdn, kv, packed, len),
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
