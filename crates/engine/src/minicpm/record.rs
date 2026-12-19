//! The recording graph: one step (`record_into`), the verify window (`record_window_into`,
//! a thin wrapper over the batched graph) and the per-layer GDN / attention recordings.

use super::*;

impl<'g, 'm> MiniCpmDecoder<'g, 'm> {
    pub(super) fn base(&self) -> u64 {
        self.arena.buffer.addr
    }

    /// Zeroes the recurrent and KV state (an empty sequence) and records the step. The M-RoPE
    /// table goes back to the text identity: a fresh sequence starts as text.
    pub fn reset(&mut self) -> Result<()> {
        let n_gdn = (N_LAYER as u64) / 4 * 3;
        let kv_b = (N_LAYER as u64) / 4 * self.ctx as u64 * 2 * 2 * 256 * 2;
        let cap = self.seq_cap as u64;
        let (states, kv, buf) = (self.states, self.kv, &self.arena.buffer);
        self.gpu.once(|r| {
            r.fill(buf, states - buf.addr, cap * n_gdn * GdnState::BYTES, 0);
            r.fill(buf, kv - buf.addr, cap * kv_b, 0);
        })?;
        // SAFETY: the GPU is idle between the decoder's calls
        Self::fill_identity(&mut self.mpos, self.ctx);
        self.cmd = None;
        self.commit = 0;
        self.awaiting = 0;
        self.record()
    }

    /// Fills the M-RoPE table with the text identity `(cell, cell, cell, –)` per cell.
    pub(super) fn fill_identity(mpos: &mut Buffer, ctx: u32) {
        // SAFETY: the caller holds the only access (construction or between steps)
        for (cell, w) in unsafe { mpos.bytes_mut() }.chunks_exact_mut(16).enumerate() {
            for a in 0..4 {
                w[4 * a..4 * a + 4].copy_from_slice(&(cell as u32).to_le_bytes());
            }
        }
        assert_eq!(ctx as usize * 16, mpos.size as usize);
    }

    pub(super) fn record(&mut self) -> Result<()> {
        let mut r = self.gpu.record(self.timed)?;
        self.record_into(&mut r)?;
        self.cmd = Some(r.finish()?);
        Ok(())
    }

    /// The recorded command buffer (for re-use across steps).
    pub fn cmd(&self) -> Option<&Commands<'g>> {
        self.cmd.as_ref()
    }

    /// Sets the M-RoPE positions of the cells from `cell0` on: `pos` for the first `pos.len()` of
    /// them, and every later cell as text continuing at position `next`. Call it before those cells
    /// are decoded (an image's cells carry (t, y, x), text keeps (p, p, p) — which the table already
    /// holds). Cells before `cell0` keep what they had. Mirrors the qwen4exp decoder's
    /// [`crate::decode::Decoder::set_positions`]; no block-alignment requirement here (no indexer).
    pub fn set_positions(&mut self, cell0: u32, pos: &[[u32; 3]], next: u32) {
        let ctx = self.ctx;
        let end = cell0 + pos.len() as u32;
        assert!(end <= ctx && next <= end, "positions beyond the context");
        // SAFETY: the GPU is idle between the decoder's calls
        let b = unsafe { self.mpos.bytes_mut() };
        let mut put = |cell: u32, p: [u32; 3]| {
            for (a, v) in p.iter().enumerate() {
                b[cell as usize * 16 + 4 * a..][..4].copy_from_slice(&v.to_le_bytes());
            }
        };
        for (i, &p) in pos.iter().enumerate() {
            put(cell0 + i as u32, p);
        }
        // the tail continues as text at `next`; refilled unconditionally (≤ ctx cells, once per
        // call) so an earlier call's delta can never linger
        let delta = end - next;
        for cell in end..ctx {
            put(cell, [cell - delta; 3]);
        }
    }

    fn record_into(&self, r: &mut Recorder<'g>) -> Result<()> {
        let step = self.step.addr;
        let (res, xn, pn, hn, mix, ffn) = (self.res, self.xn, self.pn, self.hn, self.mix, self.ffn);
        let rms = |r: &mut Recorder<'_>, x: u64, w: u64, y: u64, eps: f32| {
            r.dispatch(&self.rms, [1, 1, 1], &RmsArgs { x, w, y, eps, pad: 0 });
            r.barrier();
        };
        let axpy = |r: &mut Recorder<'_>, y: u64| {
            r.dispatch(&self.axpy, [8, 1, 1], &AxpyArgs { res, y, n: 2048, pad: 0 });
            r.barrier();
        };
        // il == 0 reads the host-written embedding from the step buffer
        let mut x = step + STEP_EMB;
        let mut gdn_i = 0usize;
        let mut attn_i = 0usize;
        // parity bisection: copy per-layer intermediates to the snapshot region when enabled
        let snapb = &self.arena.buffer;
        let base = self.base();
        let snap = |r: &mut Recorder<'_>, src: u64, il: usize, slot: usize| {
            if self.snap_trace {
                let dst = self.snap + (il * 4 + slot) as u64 * 2048 * 4;
                r.copy(snapb, src - base, snapb, dst - base, 2048 * 4);
                r.barrier();
            }
        };
        // the residual stream starts from the embedding: the axpy always accumulates into `res`,
        // so seed it with the embedding row first (otherwise layer 0 adds y to uninitialized memory)
        r.copy(&self.step, STEP_EMB, &self.arena.buffer, res - self.base(), 2048 * 4);
        r.barrier();
        for (il, l) in self.layers.iter().enumerate() {
            rms(r, x, l.attn_norm, xn, self.eps);
            snap(r, xn, il, 0);
            match &l.mixer {
                Mixer::Gdn(g) => {
                    let state = self.states + gdn_i as u64 * GdnState::BYTES;
                    gdn_i += 1;
                    self.record_gdn(r, g, &self.gdn_s, state, xn, mix)?;
                    r.barrier();
                }
                Mixer::Attn(a) => {
                    let kc = self.kv + attn_i as u64 * self.ctx as u64 * 2 * 2 * 256 * 2;
                    attn_i += 1;
                    self.record_attn(r, a, &self.attn_s, kc, step, xn, mix)?;
                    r.barrier();
                }
            }
            snap(r, mix, il, 1);
            axpy(r, mix);
            snap(r, res, il, 2);
            rms(r, res, l.post_norm, pn, self.eps);
            self.moe.record(r, &self.mv, &l.moe, &self.moe_s, pn, ffn);
            r.barrier();
            snap(r, ffn, il, 3);
            axpy(r, ffn);
            // DSpark feature tap: after layers 3/11/19/27/35, `res` is the input of layer 4/12/20/28/36
            if let Some(t) = il.checked_sub(3).filter(|d| d % 8 == 0).map(|d| d / 8) {
                r.copy(
                    &self.arena.buffer,
                    res - self.base(),
                    &self.arena.buffer,
                    self.feat + t as u64 * 2048 * 4 - self.base(),
                    2048 * 4,
                );
                r.barrier();
            }
            x = res;
        }
        rms(r, res, self.output_norm, hn, self.eps);
        self.mv
            .record(r, self.head_ty, self.head, 2048, N_VOCAB, hn, self.logits);
        r.barrier();
        self.sampler
            .record(r, self.logits, N_VOCAB, self.cand, step + STEP_PARAMS, step + STEP_OUT, false);
        Ok(())
    }

    /// One GDN layer: the four projections write the fused scratch layouts (`qkvz` = q|k|v|z at
    /// 8192, `ba` = beta|alpha at 32), then the shared conv / delta / silu-gated-norm / out kernels.
    fn record_gdn(
        &self,
        r: &mut Recorder<'g>,
        w: &MiniGdnW,
        s: &GdnScratch,
        state: u64,
        x: u64,
        out: u64,
    ) -> Result<()> {
        assert_eq!(state % 16, 0);
        let mv = &self.mv;
        mv.record(r, w.qkv_ty, w.qkv, 2048, 8192, x, s.qkvz);
        mv.record(r, w.z_ty, w.z, 2048, 4096, x, s.qkvz + 8192 * 4);
        r.relabel("gdn_qkvz");
        mv.record(r, w.beta_ty, w.beta, 2048, 32, x, s.ba);
        mv.record(r, w.alpha_ty, w.alpha, 2048, 32, x, s.ba + 32 * 4);
        r.relabel("gdn_ba");
        r.barrier();
        r.dispatch(
            &self.gdn.conv,
            [64, 1, 1],
            &ConvArgs {
                qkv: s.qkvz,
                w: w.conv,
                win: GdnState::win(state),
                out: s.qkv,
                eps: self.eps,
                pad: 0,
            },
        );
        r.barrier();
        r.dispatch(
            &self.gdn.delta,
            [4, 32, 1],
            &DeltaArgs {
                s: state,
                qkv: s.qkv,
                ba: s.ba,
                dt_bias: w.dt_bias,
                a: w.a,
                o: s.o,
            },
        );
        r.barrier();
        r.dispatch(
            &self.gdn.norm,
            [32, 1, 1],
            &NormArgs {
                o: s.o,
                z: s.qkvz + 8192 * 4,
                gamma: w.norm,
                y: s.y,
                eps: self.eps,
                zs: 0,
                gate: 1, // silu (qwen35moe), not qwen4exp's sigmoid
                pad2: 0,
                qkv: 0,
                ba: 0,
                st_qkv: 0,
                st_ba: 0,
            },
        );
        r.barrier();
        mv.record(r, w.out_ty, w.out, 4096, 2048, s.y, out);
        r.relabel("gdn_out");
        Ok(())
    }

    /// One full-attention layer: projections, prep (18 workgroups, no indexer), dense causal
    /// attention over the contiguous cells, chunk merge with the output gate, output projection.
    #[allow(clippy::too_many_arguments)]
    fn record_attn(
        &self,
        r: &mut Recorder<'g>,
        w: &MiniAttnW,
        s: &AttnScratchBuf,
        kv: u64,
        step: u64,
        x: u64,
        out: u64,
    ) -> Result<()> {
        let mv = &self.mv;
        let kc = kv;
        let vc = kv + self.ctx as u64 * 2 * 256 * 2;
        mv.record(r, w.q_ty, w.q, 2048, 8192, x, s.qf);
        mv.record(r, w.k_ty, w.k, 2048, 512, x, s.kf);
        mv.record(r, w.v_ty, w.v, 2048, 512, x, s.vf);
        r.relabel("attn_proj");
        r.barrier();
        r.dispatch(
            &self.prep,
            [18, 1, 1], // q heads 0..15, kv heads 16..17; the indexer workgroups never run
            &PrepArgs {
                step,
                qf: s.qf,
                kf: s.kf,
                vf: s.vf,
                ikf: 0,
                iqf: 0,
                qn: w.q_norm,
                kn: w.k_norm,
                iqn: 0,
                ikn: 0,
                q: s.q,
                iq: 0,
                kc,
                vc,
                ring: 0,
                pooled: 0,
                eps: self.eps,
                rope_scale: self.rope_scale,
                mpos: self.mpos.addr,
            },
        );
        r.barrier();
        r.dispatch(
            &self.dense,
            [self.nch, 2, 1],
            &SparseArgs {
                step,
                sel: 0,
                nsel: 0,
                q: s.q,
                kc,
                vc,
                part: s.part,
                scale: 1.0 / 16.0, // 1 / sqrt(head_dim 256)
                chunk: CHUNK,
                sel_stride: 0,
                ring_end: 0,
                kh: 0,
                vh: 0,
                smap: 0,
                sk: 0,
                sv: 0,
            },
        );
        r.relabel("attn_dense");
        r.barrier();
        r.dispatch(
            &self.combine,
            [16, 1, 1],
            &CombineArgs {
                part: s.part,
                qf: s.qf,
                o: s.o,
                nch: self.nch,
                pad: 0,
            },
        );
        r.barrier();
        mv.record(r, w.out_ty, w.out, 4096, 2048, s.o, out);
        r.relabel("attn_out");
        Ok(())
    }

    /// Records the window of `cols` columns: the same sequence as [`MiniCpmDecoder::record_into`]
    /// with every kernel in its multi-column form on the window scratch. The GDN states, conv
    /// windows and the attention cache are appended for all columns (lazy commit: the first
    /// `step` word 2 columns of the *previous* window commit first, this window's inputs go to the
    /// per-layer stores). Column c is bit-identical to a plain step.
    pub(super) fn record_window_into(&self, r: &mut Recorder<'g>, cols: u32) -> Result<()> {
        self.record_wbatch_into(r, &[WSlot { c0: 0, cols, slot: 0 }])
    }

}
