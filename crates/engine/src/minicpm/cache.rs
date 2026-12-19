//! Slot bytes, snapshots and the recording helpers the worker's prefix cache uses: GDN
//! state and KV save / restore, the tap addresses, the logits readback, the debug dumps and
//! `destroy`.

use super::*;

impl<'g, 'm> MiniCpmDecoder<'g, 'm> {
    /// The GDN state bytes of one sequence slot (the strided arena holds `seq_cap` of these).
    pub fn gdn_slot_bytes() -> u64 {
        N_LAYER as u64 / 4 * 3 * GdnState::BYTES
    }

    /// The KV bytes of one sequence slot.
    pub fn kv_slot_bytes(&self) -> u64 {
        Self::n_attn() as u64 * self.ctx as u64 * Self::KV_CELL
    }

    /// The GDN state bytes of the whole model (the worker sizes its slot-A snapshot with this).
    pub fn gdn_snapshot_bytes() -> u64 {
        N_LAYER as u64 / 4 * 3 * GdnState::BYTES
    }

    /// The attention layers (the KV planes).
    pub fn n_attn() -> usize {
        N_LAYER / 4
    }

    /// Target KV bytes of one cell of one attention layer (f16 `[2][256]` per plane).
    pub const KV_CELL: u64 = 2 * 2 * 256 * 2;

    /// Records the GDN state download into the host staging buffer `dst` (the worker's persistent
    /// slot-A buffer). One recorded pass per snapshot — no per-call temp allocation, which is what
    /// [`Gpu::download`] would do. The caller must be at a committed boundary: no window column
    /// left open or pending.
    pub fn save_gdn_rec(&self, r: &mut Recorder<'_>, dst: &Buffer) {
        assert!(
            self.commit == 0 && self.awaiting == 0,
            "save at a committed boundary"
        );
        let n = Self::gdn_snapshot_bytes();
        dst.check("gdn snapshot", 0, n);
        r.copy(&self.arena.buffer, self.states - self.base(), dst, 0, n);
    }

    /// Records the KV cells `0..len` of every attention layer into `dst`, packed per layer
    /// (`len * KV_CELL` bytes each). Same committed-boundary requirement as [`Self::save_gdn_rec`].
    pub fn save_kv_rec(&self, r: &mut Recorder<'_>, dst: &Buffer, len: u32) {
        assert!(
            self.commit == 0 && self.awaiting == 0 && len <= self.ctx,
            "save {len} cells at a committed boundary within the context"
        );
        let per = len as u64 * Self::KV_CELL;
        dst.check("kv snapshot", 0, Self::n_attn() as u64 * per);
        let buf = &self.arena.buffer;
        for i in 0..Self::n_attn() {
            let src = self.kv - self.base() + i as u64 * self.ctx as u64 * Self::KV_CELL;
            r.copy(buf, src, dst, i as u64 * per, per);
        }
    }

    /// Records the restore from a [`Self::save_gdn_rec`] buffer plus a [`Self::save_kv_rec`] blob:
    /// the KV blob is packed at `packed` cells per layer (a later boundary's blob serves an
    /// earlier restore), `len <= packed` cells come back. The sequence restarts at cell `len`;
    /// the M-RoPE table must already hold the text identity (text-only caches — images change it).
    pub fn restore_rec(
        &mut self,
        r: &mut Recorder<'_>,
        gdn: &Buffer,
        kv: &Buffer,
        packed: u32,
        len: u32,
    ) {
        assert!(len <= self.ctx && packed <= self.ctx && len <= packed, "restore bounds");
        let per = len as u64 * Self::KV_CELL;
        let packed_per = packed as u64 * Self::KV_CELL;
        let gdn_n = Self::gdn_snapshot_bytes();
        gdn.check("gdn snapshot", 0, gdn_n);
        kv.check("kv snapshot", 0, Self::n_attn() as u64 * packed_per);
        let buf = &self.arena.buffer;
        r.copy(gdn, 0, buf, self.states - self.base(), gdn_n);
        for i in 0..Self::n_attn() {
            let dst = self.kv - self.base() + i as u64 * self.ctx as u64 * Self::KV_CELL;
            r.copy(kv, i as u64 * packed_per, buf, dst, per);
        }
        self.commit = 0;
        self.awaiting = 0;
    }

    /// The DSpark feature taps of the last window: `[cols][5][2048]` f32 at this device address
    /// (column stride [`MiniCpmDecoder::taps_col_stride`] floats) — feed the accepted columns to
    /// the drafter's `inject_cols_into` straight from here.
    pub fn taps_addr(&self) -> u64 {
        self.wtaps
    }

    /// Floats between one window column's taps and the next (5 × 2048).
    pub fn taps_col_stride(&self) -> u32 {
        5 * 2048
    }

    /// The logits of the last step (before penalties, which are off).
    pub fn logits(&self) -> Result<Vec<f32>> {
        let mut b = vec![0u8; N_VOCAB as usize * 4];
        self.gpu
            .download(&self.arena.buffer, self.logits - self.base(), &mut b)?;
        Ok(b
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect())
    }

    /// Toggles the per-layer intermediate recording, re-records the step and invalidates the
    /// window recordings (the snapshot copies are baked into the recorded commands).
    pub fn set_snap(&mut self, on: bool) -> Result<()> {
        self.snap_trace = on;
        self.cmd_win = Default::default();
        self.record()
    }

    /// DSpark feature taps of the last step: the inputs of layers 4/12/20/28/36, 5 × 2048 f32.
    pub fn dump_features(&self) -> Result<Vec<f32>> {
        let mut b = vec![0u8; 5 * 2048 * 4];
        self.gpu
            .download(&self.arena.buffer, self.feat - self.base(), &mut b)?;
        Ok(b
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect())
    }

    /// Per-layer intermediates of the last step: `[layer][xn|mix|res|ffn] × 2048` f32
    /// (see [`reference::minicpm::MiniRef::step_trace`]).
    pub fn dump_snapshots(&self) -> Result<Vec<f32>> {
        let mut b = vec![0u8; N_LAYER * 4 * 2048 * 4];
        self.gpu
            .download(&self.arena.buffer, self.snap - self.base(), &mut b)?;
        Ok(b
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect())
    }

    /// Per-layer intermediates of the last window: `[layer][xn|mix|res|ffn][cols] × 2048` f32,
    /// the same slots as [`MiniCpmDecoder::dump_snapshots`]. Requires `set_snap(true)` before the
    /// window was recorded (or the first [`MiniCpmDecoder::window`] call after it).
    pub fn dump_wsnap(&self, cols: usize) -> Result<Vec<f32>> {
        let mut b = vec![0u8; N_LAYER * 4 * cols * 2048 * 4];
        self.gpu
            .download(&self.arena.buffer, self.wsnap - self.base(), &mut b)?;
        Ok(b
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect())
    }

    pub fn destroy(self) {
        for k in [
            self.prep,
            self.dense,
            self.combine,
            self.rms,
            self.axpy,
        ] {
            self.gpu.destroy_kernel(k);
        }
        self.gdn.destroy(self.gpu);
        self.moe.destroy(self.gpu);
        self.sampler.destroy(self.gpu);
        self.gpu.free(self.step);
        self.gpu.free(self.mpos);
        self.gpu.free(self.arena.buffer);
    }
}
