//! Attention layer of a chunk.

use super::*;

impl<'g> Decoder<'g> {
    /// Attention layer of a chunk: `mixed` → `out`; K/V cells, raw keys and pooled keys of the chunk's
    /// positions are appended first, then every token attends up to its own position. `ia` = the
    /// layer's index among the attention layers (0..10, for the selection dump).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn pf_attn(
        &self,
        r: &mut Recorder<'g>,
        pf: &Prefill,
        w: &AttnW,
        cache: &AttnCache,
        n: u32,
        nr: u32,
        pos0: u32,
        ia: usize,
    ) {
        let a = &pf.a;
        let (s, bytes) = attn_s(a.fam, pf_max() as u64, self.ctx);
        assert!(bytes <= a.fam_bytes);
        let g = &pf.gemm;
        // decoded weights, back to back
        let mut wb = Bump(a.wbig);
        let mats = [
            (&w.q, 8192u32, s.qf, "gemm_f16:attn_q"),
            (&w.k, 512, s.kf, "gemm_f16:attn_k"),
            (&w.v, 512, s.vf, "gemm_f16:attn_v"),
            (&w.ik, 128, s.ikf, "gemm_f16:attn_ik"),
            (&w.iq, 512, s.iqf, "gemm_f16:attn_iq"),
        ];
        let wa: Vec<u64> = mats
            .iter()
            .map(|m| wb.take(pf.gemm.w_scratch(m.1, 2048)))
            .collect();
        assert!(wb.0 - a.wbig <= W_BYTES * if g.split { 2 } else { 1 });
        let prods: Vec<Prod> = mats
            .iter()
            .zip(&wa)
            .map(|(m, &d)| Prod {
                role: m.3,
                ty: m.0.ty,
                w: m.0.addr,
                k: 2048,
                rows: m.1,
                wt: d,
                x16: a.mixed16,
                x16_lo: a.mixed16_lo,
                x32: a.mixed,
                xs: 2048,
                c: m.2,
                cs: m.1,
            })
            .collect();
        let out = Prod {
            role: "gemm_f16:attn_out",
            ty: w.out.ty,
            w: w.out.addr,
            k: 4096,
            rows: 2048,
            wt: a.wbig,
            x16: s.o16,
            x16_lo: s.o16_lo,
            x32: s.o,
            xs: 4096,
            c: a.out,
            cs: 2048,
        };
        for p in &prods {
            self.pf_dec(r, pf, p);
        }
        r.barrier();
        for p in &prods {
            self.pf_mul(r, pf, p, n);
        }
        r.barrier();
        // Input projections have consumed their weights. Decode the output projection
        // into the same scratch while the attention input preparation runs.
        self.pf_dec(r, pf, &out);
        let step = pf.pstep.addr;
        let rope_scale = self.rope_base.powf(-2.0 / 64.0);
        r.dispatch(
            self.k.attn.prep_k(cache.q8),
            [23, nr, 1],
            &PrepArgs {
                step,
                qf: s.qf,
                kf: s.kf,
                vf: s.vf,
                ikf: s.ikf,
                iqf: s.iqf,
                qn: w.q_norm,
                kn: w.k_norm,
                iqn: w.iq_norm,
                ikn: w.ik_norm,
                q: s.q,
                iq: s.iq,
                kc: cache.k(),
                vc: cache.v(),
                ring: cache.ring(),
                pooled: cache.pooled(),
                eps: self.eps,
                rope_scale,
                mpos: self.k.attn.mpos,
            },
        );
        r.barrier();
        if let Some(split) = pf.score_mm {
            // the rounds read the indexer queries as f16 tiles (nothing else reads them)
            self.k.attn.record_iq16(r, s.iq, nr, split);
            r.barrier();
        }
        // only the real tokens wrote cells and attend (the padding's rows keep whatever they held)
        assert_eq!(CHUNK, 64);
        let deep = !self.k.attn.shallow();
        let rounds = nr.div_ceil(att_round());
        let ring_end = tier::ring_end(pos0, n);
        // TODO DC3: on a tiered cache `sel` has every column's selection; a deep chunk scores and selects
        // all rounds first, stages the layer's cold blocks once, then attends round by round
        let all = staged(self.ctx);
        let stage =
            (pf.a.stage.as_ref()).filter(|_| pf.stage_on && deep && cache.q8 && pf.pair.is_some());
        let sel_of = |b: u32| {
            s.sel
                + if all {
                    (b * att_round()) as u64 * SEL_COL_BYTES
                } else {
                    0
                }
        };
        let attend = |r: &mut Recorder<'g>, b, stage| {
            self.pf_attend(
                r,
                pf,
                &s,
                cache,
                b,
                nr,
                pos0,
                ring_end,
                deep,
                sel_of(b),
                stage,
            );
        };
        for b in 0..rounds {
            self.pf_select(r, pf, &s, cache, b, nr, pos0, ia, sel_of(b));
            if stage.is_none() {
                attend(r, b, None);
            }
        }
        if let Some(st) = stage {
            let pb = &pf.buf;
            // the kernels get these as addresses: nothing on the card checks them
            pb.check_addr("stage map", st.map, st.map_bytes);
            pb.check_addr("stage count", st.count, 16);
            pb.check_addr("stage planes", st.sk, 2 * (st.sv - st.sk));
            pb.check_addr("selections", s.sel, nr as u64 * SEL_COL_BYTES);
            r.fill(pb, st.map - pb.addr, st.map_bytes, u32::MAX);
            r.fill(pb, st.count - pb.addr, 16, 0);
            r.barrier();
            let pair = pf.pair.as_ref().unwrap();
            pair.record_stage(r, cache, ring_end, s.sel, nr, st);
            r.barrier();
            for b in 0..rounds {
                attend(r, b, Some(st));
            }
        }
        g.record_pack(r, s.o, 4096, 4096, n, s.o16, s.o16_lo);
        r.barrier();
        self.pf_mul(r, pf, &out, n);
        if let Some(l) = &w.out_lora {
            self.k
                .attn
                .lora
                .dense_mat(r, l, s.o, a.out, 4096, 2048, n, 4096, 2048);
        }
    }

    /// Indexer scores and top-k of attention round `b` (64 columns) into `sel`; the debug copy of them.
    #[allow(clippy::too_many_arguments)]
    fn pf_select(
        &self,
        r: &mut Recorder<'g>,
        pf: &Prefill,
        s: &AttnS,
        cache: &AttnCache,
        b: u32,
        nr: u32,
        pos0: u32,
        ia: usize,
        sel: u64,
    ) {
        let cols = att_round().min(nr - b * att_round());
        let c0 = (b * att_round()) as u64;
        let rstep = pf.pstep.addr + PS_ROUND + 16 * b as u64;
        let blocks = cache.ctx / 4;
        // complete blocks at the round's last position
        let nv = (pos0 + b * att_round() + cols) / 4;
        if let Some(split) = pf.score_mm {
            self.k.attn.record_score_mm(
                r,
                rstep,
                s.iq + c0 * 512 * 4,
                cache.pooled(),
                s.score,
                blocks,
                nv,
                cols,
                split,
            );
        } else {
            r.dispatch(
                &self.k.attn.score,
                [nv.div_ceil(64).max(1), cols, 1],
                &ScoreArgs {
                    step: rstep,
                    iq: s.iq + c0 * 512 * 4,
                    pooled: cache.pooled(),
                    score: s.score,
                    scale: 1.0 / (128f32).sqrt(),
                    stride: blocks,
                },
            );
        }
        r.barrier();
        let nsel = sel + TOP_BLOCKS as u64 * 4;
        self.k
            .attn
            .record_topk_tier(r, rstep, s.score, sel, nsel, blocks, cols);
        r.barrier();
        if let Some(dump) = &self.pf_sel {
            let at = sel_dump_at(ia, b as usize);
            r.copy(
                &pf.buf,
                sel - pf.buf.addr,
                dump,
                at,
                cols as u64 * SEL_COL_BYTES,
            );
            r.relabel("sel_dump");
            r.barrier();
        }
    }

    /// Sparse attention and the gated combine of round `b` over the selection `sel`.
    #[allow(clippy::too_many_arguments)]
    fn pf_attend(
        &self,
        r: &mut Recorder<'g>,
        pf: &Prefill,
        s: &AttnS,
        cache: &AttnCache,
        b: u32,
        nr: u32,
        pos0: u32,
        ring_end: u32,
        deep: bool,
        sel: u64,
        stage: Option<&pair::Stage>,
    ) {
        let cols = att_round().min(nr - b * att_round());
        let c0 = (b * att_round()) as u64;
        let rstep = pf.pstep.addr + PS_ROUND + 16 * b as u64;
        let mut chunks = N_CHUNKS;
        if let Some(pair) = pf.pair.as_ref().filter(|_| cache.q8) {
            chunks = pair::PARTIALS;
            let q = s.q + c0 * 4096 * 4;
            let end = pos0 + b * att_round() + cols;
            pair.record(
                r, cache, deep, rstep, end, ring_end, sel, q, s.uni, s.part, cols, stage,
            );
        } else {
            let sparse = if cache.q8 && !pf.attn_f32 {
                match &pf.attn_q8_ring {
                    Some(ring) if !self.k.attn.shallow() => ring,
                    _ => &pf.attn_q8,
                }
            } else {
                self.k.attn.sparse_k(cache.q8)
            };
            let slot = if cache.slots != 0 && !self.k.attn.shallow() {
                cache.slot_args()
            } else {
                (0, 0, 0)
            };
            r.dispatch(
                sparse,
                [N_CHUNKS, 2 * cols, 1],
                &SparseArgs {
                    step: rstep,
                    sel,
                    nsel: sel + TOP_BLOCKS as u64 * 4,
                    q: s.q + c0 * 4096 * 4,
                    kc: cache.k(),
                    vc: cache.v(),
                    part: s.part,
                    scale: 1.0 / 16.0,
                    chunk: CHUNK,
                    sel_stride: TOP_BLOCKS + 4,
                    ring_end,
                    kh: cache.hk(),
                    vh: cache.hv(),
                    // the ring form of `attn_sparse` reads slots; `pf_attn_q8` has no such fields
                    smap: slot.0,
                    sk: slot.1,
                    sv: slot.2,
                },
            );
        }
        r.barrier();
        self.k.attn.record_combine_n(
            r,
            s.part,
            s.qf + c0 * 8192 * 4,
            s.o + c0 * 4096 * 4,
            cols,
            chunks,
        );
        r.barrier();
    }

    /// Whether deep chunks on a tiered cache stage their cold cells (TODO DC3; the default, `PF_STAGE=0`
    /// = off). Allocates the prefill scratch. The same bits either way.
    pub fn set_pf_stage(&mut self, on: bool) -> Result<()> {
        self.prefill_alloc()?;
        self.pf.as_mut().unwrap().stage_on = on;
        Ok(())
    }

    /// Debug (TODO DC3): the stage's slots, and the blocks the last staged layer of the last chunk
    /// claimed (more than the slots: the rest were read from host memory). `None` without a stage.
    pub fn pf_stage_count(&self) -> Result<Option<(u32, u32)>> {
        let Some(pf) = self.pf.as_ref() else {
            return Ok(None);
        };
        let Some(st) = pf.a.stage else {
            return Ok(None);
        };
        let mut w = [0u8; 4];
        self.gpu.download(&pf.buf, st.count - pf.buf.addr, &mut w)?;
        Ok(Some((st.slots, u32::from_le_bytes(w))))
    }

    /// Debug (TODO DC1): from now on every prefill chunk also copies each round's selected blocks of
    /// the 10 trunk attention layers into host memory ([`Decoder::pf_sel`]); `false` frees the buffer.
    /// A copy and a barrier per round and layer: not for timing.
    pub fn set_pf_sel_dump(&mut self, on: bool) -> Result<()> {
        match (on, self.pf_sel.take()) {
            (true, None) => self.pf_sel = Some(self.gpu.buffer(Heap::Host, sel_dump_at(10, 0))?),
            (true, Some(b)) => self.pf_sel = Some(b),
            (false, Some(b)) => self.gpu.free(b),
            (false, None) => {}
        }
        Ok(())
    }

    /// The selections of the last prefill chunk ([`Decoder::set_pf_sel_dump`] before it): per real
    /// token, per trunk attention layer, the selected blocks as top-k left them (all visible blocks when
    /// there are at most [`TOP_BLOCKS`]); the open block's tail cells are not in it.
    pub fn pf_sel(&self) -> Result<Vec<[Vec<u32>; 10]>> {
        let buf = self.pf_sel.as_ref().expect("selection dump not enabled");
        let mut b = vec![0u8; buf.size as usize];
        self.gpu.download(buf, 0, &mut b)?;
        let word = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        Ok((0..self.pf_last.0 as usize)
            .map(|c| {
                std::array::from_fn(|ia| {
                    let at = sel_dump_at(ia, c / att_round() as usize) as usize
                        + c % att_round() as usize * SEL_COL_BYTES as usize;
                    let n = word(at + 4 * TOP_BLOCKS as usize) as usize;
                    assert!(n <= TOP_BLOCKS as usize, "{n} selected blocks");
                    (0..n).map(|i| word(at + 4 * i)).collect()
                })
            })
            .collect())
    }
}

/// Bytes of one column in the round's selection scratch: [`TOP_BLOCKS`] block ids, the count, padding.
const SEL_COL_BYTES: u64 = (TOP_BLOCKS as u64 + 4) * 4;

/// Offset of attention layer `ia`'s round `b` in the selection dump (`[layer][round][column]`).
fn sel_dump_at(ia: usize, b: usize) -> u64 {
    ((ia * (pf_max() / att_round()) as usize + b) as u64) * att_round() as u64 * SEL_COL_BYTES
}
