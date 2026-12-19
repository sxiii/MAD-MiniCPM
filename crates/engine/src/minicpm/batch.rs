//! The batched window: `WBatchStep` (one sequence's columns), `wbatch` (the graph per slot),
//! `flush_batch`, and the slot arithmetic (`zero_slot`, `copy_slot`, `copy_slot_offsets`).

use super::*;

/// One sequence of a batched round ([`MiniCpmDecoder::wbatch`]).
pub struct WBatchStep<'a> {
    /// The token to decode.
    pub tok: u32,
    /// Its position: the slot's KV cell, the RoPE and the conv window land there.
    pub pos: u32,
    /// Columns of this slot's stores to commit into its state before this round (0 for a slot
    /// that did not run a round before — a fresh assignment; 1 in the steady loop). The count
    /// is per slot so a shrinking batch or a reassigned slot cannot commit a predecessor's
    /// leftovers.
    pub commit: u32,
    /// The column's sampling parameters (penalties are per sequence, host-side).
    pub prm: &'a SampleParams,
}



impl<'g, 'm> MiniCpmDecoder<'g, 'm> {
    /// One batched round: `seqs[i]` decodes its token at its position on slot `slots[i]` in ONE
    /// forward — the slot's single column — and samples with its own parameters. The slots are
    /// the active sequences' (any distinct subset, shrinking as sequences retire); a batch that
    /// migrates its prompts out of slot 0 keeps slot 0 free as the prompt scratch. The dense
    /// projections, the MoE and the head read the weights once for the whole round, which is the
    /// batching win (research/01 §18); every slot's column is bit-identical to what its own
    /// single-sequence step would produce (the kernels are column-relative, item 9a).
    ///
    /// The lazy-commit contract is [`MiniCpmDecoder::window`]'s: a round's columns leave their
    /// inputs in the slot's stores and the next round commits them (`WBatchStep::commit`). The
    /// single-sequence path must be idle at a committed boundary ([`MiniCpmDecoder::flush`] first
    /// if a spec window is open) — the two share the window scratch and slot 0's stores.
    pub fn wbatch(&mut self, slots: &[usize], seqs: &[WBatchStep<'_>]) -> Result<Vec<SampleOut>> {
        let k = seqs.len();
        assert!(
            (1..=self.seq_cap as usize).contains(&k) && slots.len() == k,
            "batch of {k} of {} slots",
            self.seq_cap
        );
        assert!(
            slots.iter().all(|&s| s < self.seq_cap as usize)
                && slots.windows(2).all(|w| w[0] != w[1]),
            "distinct slots within the seq_cap"
        );
        assert!(
            self.commit == 0 && self.awaiting == 0,
            "the single-sequence window path is idle first"
        );
        for s in seqs {
            assert!((s.pos as usize) < (self.ctx as usize), "position beyond the context");
            assert!(s.commit <= WIN_COLS, "commit {} beyond the window", s.commit);
        }
        // the recording is keyed by the slot list: the round's columns are the active sequences',
        // back to back (column i runs on slots[i]), and a retiring sequence just leaves the list
        if !self.cmd_wbatch.iter().any(|(pat, _)| pat == slots) {
            let ws: Vec<WSlot> = slots
                .iter()
                .enumerate()
                .map(|(i, &slot)| WSlot { c0: i as u32, cols: 1, slot })
                .collect();
            let mut r = self.gpu.record(self.timed)?;
            self.record_wbatch_into(&mut r, &ws)?;
            self.cmd_wbatch.push((slots.to_vec(), r.finish()?));
        }
        // host side: per slot the position, the commit count and the token, the embedding rows and
        // the column's sampling params (params and outputs are indexed by the column, the slot
        // headers by the slot)
        let mut emb = Vec::with_capacity(k * 2048);
        for s in seqs {
            emb.extend(quant::dequantize_rows(&self.model, &self.embd, s.tok as u64, 1));
        }
        let cap = self.seq_cap as u64;
        // SAFETY: the GPU is idle between runs.
        let b = unsafe { self.step.bytes_mut() };
        for (i, s) in seqs.iter().enumerate() {
            let o = (slots[i] as u64 * WSTEP_SLOT) as usize;
            b[o..o + 4].copy_from_slice(&s.pos.to_le_bytes());
            let c = o + WSTEP_COMMIT as usize;
            b[c..c + 4].copy_from_slice(&s.commit.to_le_bytes());
            let t = o + WSTEP_TOK as usize;
            b[t..t + 4].copy_from_slice(&s.tok.to_le_bytes());
            let e = o + STEP_EMB as usize;
            for (j, v) in emb[i * 2048..(i + 1) * 2048].iter().enumerate() {
                b[e + 4 * j..e + 4 * j + 4].copy_from_slice(&v.to_le_bytes());
            }
            let p = (wstep_params(cap) + i as u64 * WSTEP_PARAMS_STRIDE) as usize;
            b[p..p + s.prm.as_bytes().len()].copy_from_slice(s.prm.as_bytes());
        }
        let (_, cmd) = self.cmd_wbatch.iter().find(|(pat, _)| pat == slots).unwrap();
        self.gpu.run(cmd)?;
        let outs = (0..k)
            .map(|i| {
                let o = (wstep_out(cap) + i as u64 * WSTEP_OUT_STRIDE) as usize;
                SampleOut::from_bytes(&b[o..o + SampleOut::BYTES as usize])
            })
            .collect();
        Ok(outs)
    }

    /// Commits `n` columns of every one of the first `k` slots into their states now (a committed
    /// boundary for the batch), instead of leaving it to the next round. The single-sequence
    /// [`MiniCpmDecoder::flush`] is the same operation for slot 0.
    pub fn flush_batch(&mut self, k: usize, n: u32) -> Result<()> {
        assert!((1..=self.seq_cap as usize).contains(&k), "flush of {k} slots");
        assert!(n <= WIN_COLS, "commit {n} beyond the window");
        if n == 0 {
            return Ok(());
        }
        if self.cmd_bflush[k - 1].is_none() {
            let n_gdn = (N_LAYER as usize) / 4 * 3;
            let mut r = self.gpu.record(self.timed)?;
            let mut gdn_i = 0;
            for l in self.layers.iter() {
                if let Mixer::Gdn(g) = &l.mixer {
                    for slot in 0..k {
                        let state = self.states + (slot as u64 * n_gdn as u64 + gdn_i as u64) * GdnState::BYTES;
                        let st = self.stores[slot * n_gdn + gdn_i];
                        // cols = 0: the commit only — the kernels read the stores and the slot's
                        // step word 2
                        r.dispatch(
                            &self.gdn.conv_win,
                            [64, 1, 1],
                            &ConvWinArgs {
                                step: self.step.addr + slot as u64 * WSTEP_SLOT,
                                qkv: self.wgdn.qkvz,
                                w: g.conv,
                                win: GdnState::win(state),
                                out: self.wgdn.qkv,
                                store: st.raw,
                                eps: self.eps,
                                cols: 0,
                                stride: 12288,
                                pad: 0,
                            },
                        );
                        r.dispatch(
                            &self.gdn.delta_win,
                            [4, 32, 1],
                            &DeltaWinArgs {
                                s: state,
                                step: self.step.addr + slot as u64 * WSTEP_SLOT,
                                qkv: self.wgdn.qkv,
                                ba: self.wgdn.ba,
                                st_qkv: st.qkv,
                                st_ba: st.ba,
                                dt_bias: g.dt_bias,
                                a: g.a,
                                o: self.wgdn.o,
                                cols: 0,
                                pad: 0,
                            },
                        );
                    }
                    gdn_i += 1;
                }
            }
            r.barrier();
            self.cmd_bflush[k - 1] = Some(r.finish()?);
        }
        // SAFETY: the GPU is idle between runs.
        let b = unsafe { self.step.bytes_mut() };
        for slot in 0..k {
            let o = (slot as u64 * WSTEP_SLOT + WSTEP_COMMIT) as usize;
            b[o..o + 4].copy_from_slice(&n.to_le_bytes());
        }
        self.gpu.run(self.cmd_bflush[k - 1].as_ref().unwrap())?;
        Ok(())
    }

    /// The number of sequence slots ([`MiniCpmDecoder::new`]'s `seq_cap`).
    pub fn seq_cap(&self) -> u32 {
        self.seq_cap
    }

    /// Zeroes slot `slot`'s GDN states (a fresh sequence in that slot). The KV cells need no
    /// zeroing: the prompt that follows writes every cell `0..cell` before anything reads them,
    /// and cells beyond are never read.
    pub fn zero_slot(&self, slot: u32) -> Result<()> {
        assert!((slot as u32) < self.seq_cap, "slot {slot} beyond the seq_cap");
        let n = Self::gdn_slot_bytes();
        let off = self.states + slot as u64 * n - self.base();
        let buf = &self.arena.buffer;
        self.gpu.once(|r| r.fill(buf, off, n, 0))
    }

    /// Copies slot `src`'s GDN states and KV cells `0..cells` into slot `dst` — the prompt
    /// migration of a batched window (research/01 §18 stage 9b): the prompts run on slot 0's
    /// state one sequence at a time, and each finished prompt moves to its slot before the
    /// interleaved [`MiniCpmDecoder::wbatch`] rounds start. One recorded pass per migration.
    pub fn copy_slot(&self, src: u32, dst: u32, cells: u32) -> Result<()> {
        assert!(
            (src as u32) < self.seq_cap && (dst as u32) < self.seq_cap && src != dst,
            "copy_slot {src} -> {dst} beyond the seq_cap"
        );
        assert!(cells as u64 <= self.ctx as u64, "copy of {cells} cells beyond the context");
        let (src_off, dst_off, kv_src, kv_dst, gdn, bytes) =
            Self::copy_slot_offsets(
                self.base(),
                self.states,
                self.kv,
                src as u64,
                dst as u64,
                cells as u64,
                self.ctx,
            );
        let buf = &self.arena.buffer;
        self.gpu.once(|r| {
            r.copy(buf, src_off, buf, dst_off, gdn);
            for a in 0..Self::n_attn() {
                let kv_layer = self.ctx as u64 * Self::KV_CELL;
                r.copy(
                    buf,
                    kv_src + a as u64 * kv_layer - buf.addr,
                    buf,
                    kv_dst + a as u64 * kv_layer - buf.addr,
                    bytes,
                );
            }
        })
    }

    /// The arena-relative offsets of [`MiniCpmDecoder::copy_slot`], as pure arithmetic (the unit
    /// tests pin it: the slot strides apply to the states/kv bases, never to an absolute address).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn copy_slot_offsets(
        base: u64,
        states: u64,
        kv: u64,
        src: u64,
        dst: u64,
        cells: u64,
        ctx: u32,
    ) -> (u64, u64, u64, u64, u64, u64) {
        let gdn = Self::gdn_slot_bytes();
        let n_attn = Self::n_attn() as u64;
        let kv_layer = ctx as u64 * Self::KV_CELL;
        (
            states + src * gdn - base,
            states + dst * gdn - base,
            kv + src * n_attn * kv_layer,
            kv + dst * n_attn * kv_layer,
            gdn,
            cells * Self::KV_CELL,
        )
    }

    // ---- prefix cache (phase 8, item 8): snapshot and restore of the committed state ----
    //
    // The state of a text sequence is the GDN recurrent states plus the KV cells written so far;
    // both live in the arena at fixed addresses, so a snapshot is a download and a restore an
    // upload — no kernel change. The worker keeps the snapshots of the last conversation and
    // resumes a new prompt from the longest prefix it agrees with (research/01 §15).

}
