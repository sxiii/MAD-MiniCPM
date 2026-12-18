//! Recording and running a prefill chunk.

use super::*;

impl<'g> Decoder<'g> {
    /// Records the trunk for a chunk of `n` tokens at `pos0`, of which the first `nr` are real and the
    /// rest padding to a multiple of 64 (they are computed, but leave nothing behind: only the real
    /// tokens write cells, state, windows and histories, and nothing a real token reads depends on a
    /// later one). Returns the commands and the address of the residual `h_nextn` [n][8192].
    fn record_prefill(
        &self,
        pf: &Prefill,
        n: u32,
        nr: u32,
        pos0: u32,
        mtp: bool,
    ) -> Result<(Commands<'g>, u64)> {
        let a = &pf.a;
        let mut r: Recorder<'g> = if self.span && !self.timed {
            self.gpu.record_span()?
        } else {
            self.gpu.record(self.timed)?
        };
        // Debug: PF_LAYERS = number of trunk layers to run (the last combine still happens).
        let n_layers = std::env::var("PF_LAYERS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(N_LAYER);
        let mut m = 0usize;
        let mut pending: Option<Combine> = None;
        let combine = |r: &mut Recorder<'g>, res: u64, c: Combine| {
            r.dispatch(
                &pf.comb,
                [32, n, 1],
                &CombArgs {
                    res,
                    outv: c.out,
                    inj: c.inj,
                },
            )
        };
        if mtp {
            // the hidden row of the position before the chunk, before anything overwrites it
            let dst = a.hc - pf.buf.addr;
            match self.h_src {
                HSrc::Zero => r.fill(&pf.buf, dst, 8192 * 4, 0),
                HSrc::Plain { .. } => {
                    let sc = &self.scratch.buffer;
                    r.copy(sc, self.res_final - sc.addr, &pf.buf, dst, 8192 * 4)
                }
                HSrc::Chunk { .. } => {
                    let src = self.pf_last.1 + (self.pf_last.0 as u64 - 1) * 8192 * 4;
                    r.copy(&pf.buf, src - pf.buf.addr, &pf.buf, dst, 8192 * 4)
                }
                _ => unreachable!("checked by prefill()"),
            }
            r.barrier();
        }
        r.dispatch(
            &self.k.ple.embed,
            [8, n, 1],
            &EmbedArgs {
                step: pf.pstep.addr,
                emb: self.ple.emb,
                res: a.res,
            },
        );
        r.barrier();
        if pf.img_on {
            pf.img.as_ref().unwrap().record_embed(&mut r, n, a.res);
            r.barrier();
        }
        for (il, l) in self.layers.iter().enumerate().take(n_layers) {
            if il == 1 {
                combine(&mut r, a.res, pending.take().unwrap());
                r.barrier();
                self.pf_ple(&mut r, pf, a.res, n, nr);
                r.barrier();
            }
            for side in 0..2 {
                let mw = if side == 0 { &l.hc_attn } else { &l.hc_ffn };
                self.pf_mixer(&mut r, pf, mw, n, a.res, pending, a.inj[m % 2]);
                r.barrier();
                if side == 0 {
                    match &l.mixer {
                        Mixer::Gdn(w, st) => self.pf_gdn(&mut r, pf, w, *st, n, nr),
                        Mixer::Attn(w, c) => self.pf_attn(&mut r, pf, w, c, n, nr, pos0, il / 4),
                    }
                } else {
                    self.pf_moe(&mut r, pf, &l.moe, n, nr);
                }
                r.barrier();
                pending = Some(Combine {
                    out: a.out,
                    inj: a.inj[m % 2],
                });
                m += 1;
            }
        }
        // the final mixer's output (the LM head's input) is not needed: only its combine, which leaves
        // h_nextn of every token in the residual
        combine(&mut r, a.res, pending.unwrap());
        if mtp {
            r.barrier();
            self.pf_mtp(&mut r, pf, n, nr, a.res);
        }
        r.barrier_host();
        Ok((r.finish()?, a.res))
    }

    /// Prefill (TODO 7.1): decodes the prompt tokens `toks` (1 ..= [`PF_MAX`]) at positions `pos ..` in
    /// one chunk; nothing is sampled. The chunk runs padded to a multiple of 64 tokens (the padding
    /// leaves no trace, but its positions must lie inside the context: [`Decoder::prefill_fits`]). `ples` = their gathered PLE embeddings (2048
    /// floats each). Afterwards the sequence state (attention caches, GDN states, conv windows, PLE
    /// history) stands after the last token, as after that many quiet steps, up to the f16 GEMM noise.
    ///
    /// `mtp`: also write the MTP cache cells of the chunk's positions, so that [`Decoder::draft`] can
    /// follow; needs [`Decoder::prefill_ready`]. Without it the MTP cache is left behind (plain decoding).
    pub fn prefill(
        &mut self,
        toks: &[u32],
        pos: u32,
        ples: &[f32],
        mtp: bool,
    ) -> Result<Option<gpu::Timings>> {
        self.prefill_cells(toks, pos, ples, mtp, &[])
    }

    /// [`Decoder::prefill`] of a chunk with image cells (TODO V6): `images` = (first column, embedding
    /// rows `[k][2048]`) for runs of columns whose token is `<|image_pad|>`; the rows stand in for the token
    /// embedding in the trunk and in the MTP input. Needs a decoder built with vision.
    pub fn prefill_cells(
        &mut self,
        toks: &[u32],
        pos: u32,
        ples: &[f32],
        mtp: bool,
        images: &[(usize, &[f32])],
    ) -> Result<Option<gpu::Timings>> {
        assert!(
            images.is_empty() || self.vision(),
            "decoder built without vision"
        );
        assert!(
            !mtp || self.prefill_ready(pos),
            "MTP cache not level with position {pos}"
        );
        let nr = toks.len() as u32;
        assert!((1..=pf_max()).contains(&nr), "chunk of {nr} tokens");
        let n = nr.next_multiple_of(64);
        assert!(
            n <= EXACT_MAX || !std::env::var("PF_EXACT").is_ok_and(|v| v == "1"),
            "exact mode takes chunks of {EXACT_MAX}"
        );
        assert!(
            pos as u64 + n as u64 <= self.ctx as u64,
            "chunk beyond the context"
        );
        assert_eq!(ples.len(), toks.len() * 2048);
        assert_eq!(self.awaiting, 0, "accept() the last window first");
        let (t0, acc0) = (trace::mono(), self.trace);
        self.flush()?;
        let t_flush = trace::mono();
        self.tier_before(tier::TRUNK, pos, n)?;
        if mtp {
            self.tier_before(tier::MTP, pos, n)?;
        }
        let mut pf = match self.pf.take() {
            Some(p) => p,
            None => Box::new(Prefill::new(
                self.gpu,
                self.ctx,
                self.kv_hot().unwrap_or(0),
            )?),
        };
        pf.img_on = !images.is_empty();
        if pf.img_on {
            if pf.img.is_none() {
                pf.img = Some(image::PfImg::new(self.gpu)?);
            }
            pf.img.as_mut().unwrap().stage(n, images);
        }
        {
            // SAFETY: the GPU is idle between steps (run waits for completion).
            let b = unsafe { pf.pstep.bytes_mut() };
            b[0..4].copy_from_slice(&pos.to_le_bytes());
            // padding: the last token again, with an all-zero PLE row
            let last = *toks.last().unwrap();
            for i in 0..n as usize {
                let t = toks.get(i).copied().unwrap_or(last);
                b[4 + 4 * i..8 + 4 * i].copy_from_slice(&t.to_le_bytes());
            }
            for rb in 0..n.div_ceil(att_round()) {
                let o = (PS_ROUND + 16 * rb as u64) as usize;
                b[o..o + 4].copy_from_slice(&(pos + rb * att_round()).to_le_bytes());
            }
            let e = unsafe { pf.ple_emb.bytes_mut() };
            // SAFETY: plain f32 → bytes
            e[..ples.len() * 4].copy_from_slice(unsafe {
                std::slice::from_raw_parts(ples.as_ptr() as *const u8, ples.len() * 4)
            });
            e[ples.len() * 4..n as usize * 2048 * 4].fill(0);
        }
        let t_rec = trace::mono();
        let rec = self.record_prefill(&pf, n, nr, pos, mtp);
        let (rec_s, clock) = (trace::mono() - t_rec, self.gpu.clock());
        let run = rec.and_then(|(cmd, res)| Ok((self.gpu.run(&cmd)?, res)));
        self.pf = Some(pf);
        if trace::on() {
            let (c, a) = (self.gpu.clock() - clock, self.trace);
            let form = match self.kv_hot() {
                None => "plain",
                Some(_) if self.k.attn.shallow() => "shallow",
                Some(_) => "ring",
            };
            let f = format!(
                "pos={pos} n={nr} pad={n} form={form} mtp={} flush={:.2} tier={:.2} refill={} mirror={} \
                 flip={:.2} rec={:.2} submit={:.2} wait={:.2}",
                mtp as u8,
                (t_flush - t0) * 1e3,
                (a.tier_s - acc0.tier_s) * 1e3,
                a.refill - acc0.refill,
                a.mirror - acc0.mirror,
                (a.flip_s - acc0.flip_s) * 1e3,
                rec_s * 1e3,
                c.submit_s * 1e3,
                c.wait_s * 1e3,
            );
            trace::emit("chunk", t0, &f, (trace::mono() - t0 - c.wait_s) * 1e3);
        }
        let (t, res) = run?;
        self.pf_last = (nr, res);
        if mtp {
            self.mtp_pos = pos + nr;
            self.h_src = HSrc::Chunk { next: pos + nr };
        } else {
            self.h_src = HSrc::Lost;
        }
        Ok(t)
    }

    /// Whether a chunk of `n` tokens at `pos` fits: its padding to 64 tokens must end inside the context.
    pub fn prefill_fits(&self, pos: u32, n: u32) -> bool {
        (1..=pf_max()).contains(&n) && pos as u64 + n.next_multiple_of(64) as u64 <= self.ctx as u64
    }

    /// Whether a chunk with MTP cells can start at `pos`: the hidden row of `pos - 1` is at hand (empty
    /// sequence, a plain step or a chunk came last) and the MTP cache holds exactly the cells before `pos`.
    pub fn prefill_ready(&self, pos: u32) -> bool {
        self.awaiting == 0
            && self.commit == 0
            && self.step_first != Some(pos)
            && self.mtp_pos == pos
            && match self.h_src {
                HSrc::Zero => pos == 0,
                HSrc::Plain { next } | HSrc::Chunk { next } => next == pos,
                _ => false,
            }
    }

    /// Reads `h_nextn` [8192] of token `col` of the last prefill chunk.
    pub fn prefill_residual(&self, col: u32) -> Result<Vec<f32>> {
        let pf = self.pf.as_ref().expect("no prefill yet");
        assert!(col < self.pf_last.0);
        let mut b = vec![0u8; 8192 * 4];
        self.gpu.download(
            &pf.buf,
            self.pf_last.1 + col as u64 * 8192 * 4 - pf.buf.addr,
            &mut b,
        )?;
        Ok(b.chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect())
    }

    /// Allocates the prefill scratch before the first chunk: a server's VRAM use is then fixed once it is loaded, and a card without room for
    /// it fails the load (`OutOfBudget`) instead of the first long prompt.
    pub fn prefill_alloc(&mut self) -> Result<()> {
        if self.pf.is_none() {
            self.pf = Some(Box::new(Prefill::new(
                self.gpu,
                self.ctx,
                self.kv_hot().unwrap_or(0),
            )?));
        }
        Ok(())
    }

    /// Device bytes the prefill scratch takes at context `ctx` once it is allocated (`PF_MAX_TOK` and
    /// `PF_F16` as in this process).
    pub fn prefill_plan_bytes(ctx: u32) -> u64 {
        Prefill::plan_for(ctx, pf_max()).bytes()
    }

    /// The prefill scratch's regions at context `ctx` for chunks of `tokens` tokens (TODO B9; no
    /// allocation, `PF_F16` as in this process).
    pub fn prefill_plan(ctx: u32, tokens: u32) -> PrefillPlan {
        Prefill::plan_for(ctx, tokens)
    }

    /// Device bytes of the prefill scratch (0 before the first chunk).
    pub fn prefill_bytes(&self) -> u64 {
        self.pf.as_ref().map_or(0, |p| p.bytes().0)
    }
}
