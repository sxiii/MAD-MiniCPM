//! The batched-window recording (`record_wbatch_into`): every window kernel in its
//! multi-column form, dispatched per slot with that slot's pointers. One slot records exactly
//! the single-sequence window's dispatches; item 9a's tests pin the stride arithmetic.

use super::*;

impl<'g, 'm> MiniCpmDecoder<'g, 'm> {
    /// The batched window (item 9): `slots` sequences, each its columns `c0..c0 + cols` on its own
    /// slot's GDN state, commit store, KV planes and step header. The dense projections, the rms /
    /// axpy / MoE passes and the head read the weights once for ALL the slots' columns; the conv /
    /// delta / norm and the attention prep / score / combine kernels run per slot on its column
    /// range — the [`gdn::GdnKernels::record_window_seqs`] pattern, and every kernel is unchanged:
    /// they read their position, commit count and column index relative to the arguments they are
    /// handed, so a per-slot dispatch with the slot's pointers is the single-sequence recording.
    /// One slot records exactly [`MiniCpmDecoder::record_window_into`]'s dispatches.
    pub(super) fn record_wbatch_into(&self, r: &mut Recorder<'g>, slots: &[WSlot]) -> Result<()> {
        let cols: u32 = slots.iter().map(|s| s.cols).sum();
        assert!((1..=WIN_COLS).contains(&cols), "batch window of {cols} columns");
        assert!(
            slots.iter().all(|s| (s.slot as u32) < self.seq_cap),
            "slot beyond the seq_cap"
        );
        let n_gdn = (N_LAYER as usize) / 4 * 3;
        let step_of = |slot: usize| self.step.addr + slot as u64 * WSTEP_SLOT;
        let state_of = |s: &WSlot, i: usize| {
            self.states + (s.slot as u64 * n_gdn as u64 + i as u64) * GdnState::BYTES
        };
        let kv_of = |s: &WSlot, a: usize| {
            self.kv
                + (s.slot as u64 * Self::n_attn() as u64 + a as u64) * self.ctx as u64 * Self::KV_CELL
        };
        let step = self.step.addr;
        let (wres, wxn, wpn, whn, wmix, wffn) = (self.wres, self.wxn, self.wpn, self.whn, self.wmix, self.wffn);
        // parity bisection: the window's per-layer, per-column intermediates go to `wsnap` when enabled
        // (the same slots and order as the plain step's `snap`: xn | mix | res | ffn)
        let snapb = &self.arena.buffer;
        let base = self.base();
        let wsnap = |r: &mut Recorder<'_>, src: u64, il: usize, slot: usize| {
            if self.snap_trace {
                for c in 0..cols as u64 {
                    let dst = self.wsnap + ((il * 4 + slot) as u64 * cols as u64 + c) * 2048 * 4;
                    r.copy(snapb, src + c * 2048 * 4 - base, snapb, dst - base, 2048 * 4);
                }
                r.barrier();
            }
        };
        let rms = |r: &mut Recorder<'_>, x: u64, w: u64, y: u64, eps: f32| {
            r.dispatch(&self.rms, [1, cols, 1], &RmsArgs { x, w, y, eps, pad: 0 });
            r.barrier();
        };
        let axpy = |r: &mut Recorder<'_>, y: u64| {
            r.dispatch(&self.axpy, [8, cols, 1], &AxpyArgs { res: wres, y, n: 2048, pad: 0 });
            r.barrier();
        };
        // seed the residual stream with the columns' embedding rows (host-dequantised)
        for s in slots {
            r.copy(
                &self.step,
                s.slot as u64 * WSTEP_SLOT + STEP_EMB,
                &self.arena.buffer,
                wres + s.c0 as u64 * 2048 * 4 - self.base(),
                s.cols as u64 * 2048 * 4,
            );
        }
        r.barrier();
        let mut x = wres;
        let mut gdn_i = 0usize;
        let mut attn_i = 0usize;
        let mv = &self.mv;
        for (il, l) in self.layers.iter().enumerate() {
            rms(r, x, l.attn_norm, wxn, self.eps);
            wsnap(r, wxn, il, 0);
            match &l.mixer {
                Mixer::Gdn(g) => {
                    // the four projections read the weights once for all the slots' columns; the
                    // conv / delta / norm kernels run per slot on its columns with its state, its
                    // commit store and its step header (the record_window_seqs pattern)
                    let ws = &self.wgdn;
                    let bt = |y_col: u32| Batch::cols(cols, 2048, y_col);
                    mv.record_batch(r, g.qkv_ty, g.qkv, 2048, 8192, wxn, ws.qkvz, &bt(12288));
                    mv.record_batch(r, g.z_ty, g.z, 2048, 4096, wxn, ws.qkvz + 8192 * 4, &bt(12288));
                    mv.record_batch(r, g.beta_ty, g.beta, 2048, 32, wxn, ws.ba, &bt(64));
                    mv.record_batch(r, g.alpha_ty, g.alpha, 2048, 32, wxn, ws.ba + 32 * 4, &bt(64));
                    r.barrier();
                    for s in slots {
                        let c0 = s.c0 as u64;
                        r.dispatch(
                            &self.gdn.conv_win,
                            [64, 1, 1],
                            &ConvWinArgs {
                                step: step_of(s.slot),
                                qkv: ws.qkvz + c0 * 12288 * 4,
                                w: g.conv,
                                win: GdnState::win(state_of(s, gdn_i)),
                                out: ws.qkv + c0 * 8192 * 4,
                                store: self.stores[s.slot * n_gdn + gdn_i].raw,
                                eps: self.eps,
                                cols: s.cols,
                                stride: 12288,
                                pad: 0,
                            },
                        );
                    }
                    r.barrier();
                    for s in slots {
                        let c0 = s.c0 as u64;
                        let st = self.stores[s.slot * n_gdn + gdn_i];
                        r.dispatch(
                            &self.gdn.delta_win,
                            [4, 32, 1],
                            &DeltaWinArgs {
                                s: state_of(s, gdn_i),
                                step: step_of(s.slot),
                                qkv: ws.qkv + c0 * 8192 * 4,
                                ba: ws.ba + c0 * 64 * 4,
                                st_qkv: st.qkv,
                                st_ba: st.ba,
                                dt_bias: g.dt_bias,
                                a: g.a,
                                o: ws.o + c0 * 4096 * 4,
                                cols: s.cols,
                                pad: 0,
                            },
                        );
                    }
                    r.barrier();
                    for s in slots {
                        let c0 = s.c0 as u64;
                        let st = self.stores[s.slot * n_gdn + gdn_i];
                        r.dispatch(
                            &self.gdn.norm,
                            [32, s.cols, 1],
                            &NormArgs {
                                o: ws.o + c0 * 4096 * 4,
                                z: ws.qkvz + 8192 * 4 + c0 * 12288 * 4,
                                gamma: g.norm,
                                y: ws.y + c0 * 4096 * 4,
                                eps: self.eps,
                                zs: 12288,
                                gate: 1, // silu (qwen35moe)
                                pad2: 0,
                                qkv: ws.qkv + c0 * 8192 * 4,
                                ba: ws.ba + c0 * 64 * 4,
                                st_qkv: st.qkv,
                                st_ba: st.ba,
                            },
                        );
                    }
                    r.barrier();
                    mv.record_batch(r, g.out_ty, g.out, 4096, 2048, ws.y, wmix, &Batch::cols(cols, 4096, 2048));
                    gdn_i += 1;
                    r.barrier();
                }
                Mixer::Attn(a) => {
                    // the q / k / v / out projections read the weights once for all the slots'
                    // columns; prep / score / combine run per slot with the slot's step header
                    // (position), its KV planes and its scratch column range
                    let w = &self.wattn;
                    let bt = |rows: u32| Batch::cols(cols, 2048, rows);
                    mv.record_batch(r, a.q_ty, a.q, 2048, 8192, wxn, w.qf, &bt(8192));
                    mv.record_batch(r, a.k_ty, a.k, 2048, 512, wxn, w.kf, &bt(512));
                    mv.record_batch(r, a.v_ty, a.v, 2048, 512, wxn, w.vf, &bt(512));
                    r.barrier();
                    for s in slots {
                        let (c0, kc) = (s.c0 as u64, kv_of(s, attn_i));
                        r.dispatch(
                            &self.prep,
                            [18, s.cols, 1],
                            &PrepArgs {
                                step: step_of(s.slot),
                                qf: w.qf + c0 * 8192 * 4,
                                kf: w.kf + c0 * 512 * 4,
                                vf: w.vf + c0 * 512 * 4,
                                ikf: 0,
                                iqf: 0,
                                qn: a.q_norm,
                                kn: a.k_norm,
                                iqn: 0,
                                ikn: 0,
                                q: w.q + c0 * 4096 * 4,
                                iq: 0,
                                kc,
                                vc: kc + self.ctx as u64 * 2 * 256 * 2,
                                ring: 0,
                                pooled: 0,
                                eps: self.eps,
                                rope_scale: self.rope_scale,
                                mpos: self.mpos.addr,
                            },
                        );
                    }
                    r.barrier();
                    for s in slots {
                        let (c0, kc) = (s.c0 as u64, kv_of(s, attn_i));
                        r.dispatch(
                            &self.dense,
                            [self.nch, 2 * s.cols, 1],
                            &SparseArgs {
                                step: step_of(s.slot),
                                sel: 0,
                                nsel: 0,
                                q: w.q + c0 * 4096 * 4,
                                kc,
                                vc: kc + self.ctx as u64 * 2 * 256 * 2,
                                part: w.part + c0 * 16 * self.nch as u64 * 258 * 4,
                                scale: 1.0 / 16.0,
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
                    }
                    r.barrier();
                    for s in slots {
                        let c0 = s.c0 as u64;
                        r.dispatch(
                            &self.combine,
                            [16, s.cols, 1],
                            &CombineArgs {
                                part: w.part + c0 * 16 * self.nch as u64 * 258 * 4,
                                qf: w.qf + c0 * 8192 * 4,
                                o: w.o + c0 * 4096 * 4,
                                nch: self.nch,
                                pad: 0,
                            },
                        );
                    }
                    r.barrier();
                    mv.record_batch(r, a.out_ty, a.out, 4096, 2048, w.o, wmix, &Batch::cols(cols, 4096, 2048));
                    attn_i += 1;
                    r.barrier();
                }
            }
            wsnap(r, wmix, il, 1);
            axpy(r, wmix);
            wsnap(r, wres, il, 2);
            rms(r, wres, l.post_norm, wpn, self.eps);
            self.moe.record_cols(r, &self.mv, &l.moe, &self.wmoe, wpn, wffn, cols);
            r.barrier();
            wsnap(r, wffn, il, 3);
            axpy(r, wffn);
            // DSpark feature tap: after layers 3/11/19/27/35, per column ([cols][5][2048])
            if let Some(t) = il.checked_sub(3).filter(|d| d % 8 == 0).map(|d| d / 8) {
                let base = self.base();
                for c in 0..cols as u64 {
                    r.copy(
                        &self.arena.buffer,
                        wres + c * 2048 * 4 - base,
                        &self.arena.buffer,
                        self.wtaps + (c * 5 + t as u64) * 2048 * 4 - base,
                        2048 * 4,
                    );
                }
                r.barrier();
            }
            x = wres;
        }
        rms(r, wres, self.output_norm, whn, self.eps);
        self.mv.record_batch(
            r,
            self.head_ty,
            self.head,
            2048,
            N_VOCAB,
            whn,
            self.wlogits,
            &Batch::cols(cols, 2048, N_VOCAB),
        );
        r.barrier();
        self.sampler.record_cols(
            r,
            self.wlogits,
            N_VOCAB,
            self.wcand,
            step + wstep_params(self.seq_cap as u64),
            WSTEP_PARAMS_STRIDE,
            step + wstep_out(self.seq_cap as u64),
            WSTEP_OUT_STRIDE,
            cols,
        );
        Ok(())
    }

}
