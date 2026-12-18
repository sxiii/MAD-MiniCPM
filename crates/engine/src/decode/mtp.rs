//! MTP draft steps.

use super::*;

impl<'g> Decoder<'g> {
    /// Records one MTP step (research/01 §9.1) for the token at `tok` (u32 address) with hidden row `h_in`
    /// at the position in word 0 of `pos`: input norms + eh_proj → mixer → attention on the MTP cache
    /// ([`MtpRun::Cell`] stops here) → combine → mixer → MoE → combine (= h_out) → head mixer → LM head →
    /// greedy sample. Returns the address of h_out (one of the MTP residual buffers; not written by
    /// `Cell`). Ends with a barrier.
    pub(super) fn record_mtp_step(
        &self,
        r: &mut Recorder<'g>,
        tok: u64,
        pos: u64,
        h_in: u64,
        run: MtpRun,
    ) -> u64 {
        self.record_mtp_step_on(r, tok, pos, h_in, run, self.mtp.cache)
    }

    /// [`Decoder::record_mtp_step`] on the MTP cache `cache` (a second sequence's, TODO MA3).
    pub(super) fn record_mtp_step_on(
        &self,
        r: &mut Recorder<'g>,
        tok: u64,
        pos: u64,
        h_in: u64,
        run: MtpRun,
        cache: AttnCache,
    ) -> u64 {
        let (k, s, m) = (&self.k, &self.s, &self.mtp);
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct InArgs {
            tok: u64,
            emb: u64,
            enorm: u64,
            hnorm: u64,
            h: u64,
            cat: u64,
            eps: f32,
            pad: u32,
        }
        unsafe impl Args for InArgs {}
        r.dispatch(
            &k.mtp_in,
            [4, 1, 1],
            &InArgs {
                tok,
                emb: self.ple.emb,
                enorm: m.enorm,
                hnorm: m.hnorm,
                h: h_in,
                cat: s.m_cat,
                eps: self.eps,
                pad: 0,
            },
        );
        r.barrier();
        // res[s] = eh_proj · cat[s] for the 4 streams (same matrix, 4 inputs)
        k.mv.record_batch(
            r,
            m.eh_ty,
            m.eh,
            4096,
            2048,
            s.m_cat,
            s.m_res[0],
            &crate::matvec::Batch {
                slots: 4,
                ids: 0,
                w_stride: 0,
                x_stride: 4096,
                y_stride: 2048,
                ..crate::matvec::Batch::ONE
            },
        );
        r.barrier();
        let [r0, r1] = s.m_res;
        self.record_mixer(r, false, &m.hc_attn, r0, None, r1, s.mixed, s.inj[0], 1);
        r.barrier();
        // a cache cell needs only the append (TODO Q3); `set_mtp_full_cell` = the whole attention, as before
        let MtpRun::Draft(o) = run else {
            if self.mtp_full_cell {
                k.attn.record(
                    r,
                    &k.mv,
                    &m.attn,
                    &s.attn,
                    &cache,
                    self.eps,
                    self.rope_base,
                    pos,
                    s.mixed,
                    s.out,
                );
                r.barrier();
            } else {
                k.attn.record_append(
                    r,
                    &k.mv,
                    &m.attn,
                    &s.attn,
                    &cache,
                    self.eps,
                    self.rope_base,
                    pos,
                    s.mixed,
                );
            }
            return r1;
        };
        k.attn.record(
            r,
            &k.mv,
            &m.attn,
            &s.attn,
            &cache,
            self.eps,
            self.rope_base,
            pos,
            s.mixed,
            s.out,
        );
        r.barrier();
        let c1 = Combine {
            out: s.out,
            inj: s.inj[0],
        };
        self.record_mixer(r, false, &m.hc_ffn, r1, Some(c1), r0, s.mixed, s.inj[1], 1);
        r.barrier();
        k.moe.record(r, &k.mv, &m.moe, &s.moe, s.mixed, s.out);
        r.barrier();
        let c2 = Combine {
            out: s.out,
            inj: s.inj[1],
        };
        // the head mixer folds in the last combine and writes h_out = r1
        self.record_mixer(r, false, &m.head, r0, Some(c2), r1, s.mixed, 0, 1);
        r.barrier();
        // LM head: all rows, or the shortlist's rows (then the sampler's slots are mapped back to ids)
        let (hw, rows) = match &self.short {
            Some(sl) => (sl.head.addr, sl.cap),
            None => (self.head.w, N_VOCAB),
        };
        k.mv.record(r, self.head.ty, hw, 2048, rows, s.mixed, s.logits);
        r.barrier();
        // greedy pick without the sorts; shortlist slots become token ids in the same kernel (A5)
        let map = self.short.as_ref().map_or(0, |sl| sl.map.addr);
        k.smp.record_argmax(r, s.logits, rows, s.cand, o, map);
        r.barrier();
        r1
    }
}

impl<'g> Decoder<'g> {
    /// MTP round for the token `tok` about to be decoded at `pos` (TODO 6.1): brings the MTP cache up to
    /// `pos` (the cells of the columns accepted from the last window, each with the trunk's hidden row of
    /// the position before it; then the cell of `tok` itself) and chains `depth` greedy drafts of the
    /// tokens after `tok` (0 = cache only): draft i + 1 is predicted from draft i and the block's own
    /// output row, all in one command buffer. Returns the head of each draft's sampler output
    /// ([`Decoder::draft_out`] reads the whole of it).
    ///
    /// Call it for every position before the trunk decodes that position — after [`Decoder::reset`], a
    /// [`Decoder::step`], or a window whose accepted columns end at `pos - 1` — or not at all. Draft
    /// cells beyond `pos` are leftovers; the catch-up of the next round rewrites them before use.
    pub fn draft(
        &mut self,
        tok: u32,
        pos: u32,
        depth: usize,
    ) -> Result<(Vec<Pick>, Option<gpu::Timings>)> {
        assert!(depth <= MAX_DRAFT, "at most {MAX_DRAFT} drafts");
        assert!(
            pos as usize + depth.max(1) <= self.ctx as usize,
            "drafts beyond the context"
        );
        assert_eq!(self.awaiting, 0, "accept() the last window first");
        if let HSrc::Win { n, .. } = self.h_src {
            // the catch-up cells of the window's columns 1 .., then the cells of `pos ..`
            self.tier_before(tier::MTP, pos + 1 - n, n - 1 + depth.max(1) as u32)?;
        } else {
            self.tier_before(tier::MTP, pos, depth.max(1) as u32)?;
        }
        let st = self.step.addr;
        // (first hidden row, catch-up columns 1..=n_catch of the last window)
        let (h0, n_catch) = match self.h_src {
            HSrc::Zero => {
                assert_eq!((pos, self.mtp_pos), (0, 0), "empty sequence");
                (st + STEP_MTP_H, 0)
            }
            HSrc::Plain { next } => {
                assert_eq!(
                    (pos, self.mtp_pos),
                    (next, next),
                    "MTP cache behind the sequence"
                );
                (self.res_final, 0)
            }
            HSrc::Win { pos0, n } => {
                assert_eq!(
                    (pos, self.mtp_pos),
                    (pos0 + n, pos0 + 1),
                    "MTP cache behind the window"
                );
                (self.win_last.1 + (n as u64 - 1) * 8192 * 4, n - 1)
            }
            HSrc::Chunk { next } => {
                assert_eq!(
                    (pos, self.mtp_pos),
                    (next, next),
                    "MTP cache behind the chunk"
                );
                (self.pf_last.1 + (self.pf_last.0 as u64 - 1) * 8192 * 4, 0)
            }
            HSrc::Lost => panic!("no hidden row: the last window was not accepted"),
        };
        if depth > 0 {
            let (t, g) = (std::time::Instant::now(), self.gpu.clock());
            self.shortlist_sync()?;
            self.host.sync_s += t.elapsed().as_secs_f64();
            self.host.sync_gpu += self.gpu.clock() - g;
        }
        let key = (h0, n_catch, depth as u32);
        if !self.cmd_draft.contains_key(&key) {
            let mut r: Recorder<'g> = if self.span && !self.timed {
                self.gpu.record_span()?
            } else {
                self.gpu.record(self.timed)?
            };
            let slot = |i: u64| st + STEP_MTP_POS + 16 * i;
            for k in 1..=n_catch as u64 {
                self.record_mtp_step(
                    &mut r,
                    st + STEP_WIN_TOK + 4 * k,
                    slot(k - 1),
                    self.win_last.1 + (k - 1) * 8192 * 4,
                    MtpRun::Cell,
                );
            }
            let (mut t, mut h) = (st + STEP_MTP_TOK, h0);
            for i in 0..depth.max(1) as u64 {
                let run = if depth == 0 {
                    MtpRun::Cell
                } else {
                    MtpRun::Draft(st + STEP_MTP_OUT + i * STEP_MTP_OUT_STRIDE)
                };
                h = self.record_mtp_step(&mut r, t, slot(n_catch as u64 + i), h, run);
                // the next draft step reads this step's pick straight from its sampler output
                t = st + STEP_MTP_OUT + i * STEP_MTP_OUT_STRIDE;
            }
            r.barrier_host();
            self.cmd_draft.insert(key, r.finish()?);
        }
        let tw = std::time::Instant::now();
        // SAFETY: the GPU is idle between submissions.
        let b = unsafe { self.step.bytes_mut() };
        if self.h_src == HSrc::Zero {
            b[STEP_MTP_H as usize..][..8192 * 4].fill(0);
        }
        b[STEP_MTP_TOK as usize..][..4].copy_from_slice(&tok.to_le_bytes());
        let first = pos - n_catch;
        for i in 0..n_catch + depth.max(1) as u32 {
            let o = (STEP_MTP_POS + 16 * i as u64) as usize;
            b[o..o + 4].copy_from_slice(&(first + i).to_le_bytes());
        }
        self.host.write_s += tw.elapsed().as_secs_f64();
        let t = self.gpu.run(&self.cmd_draft[&key])?;
        self.mtp_pos = pos + 1;
        let tr = std::time::Instant::now();
        let outs = (0..depth as u64)
            .map(|i| Pick::from_bytes(&b[(STEP_MTP_OUT + i * STEP_MTP_OUT_STRIDE) as usize..]))
            .collect();
        self.host.readback_s += tr.elapsed().as_secs_f64();
        Ok((outs, t))
    }

    /// The whole sampler output of draft `i` of the last [`Decoder::draft`] (its head is what that
    /// returned).
    pub fn draft_out(&mut self, i: usize) -> SampleOut {
        assert!(i < MAX_DRAFT);
        // SAFETY: the GPU is idle between submissions.
        let b = unsafe { self.step.bytes_mut() };
        let o = (STEP_MTP_OUT + i as u64 * STEP_MTP_OUT_STRIDE) as usize;
        SampleOut::from_bytes(&b[o..o + SampleOut::BYTES as usize])
    }

    /// Debug / test: one MTP step for token `tok` at `pos` with the host-given hidden row `h` (8192).
    /// Returns the greedy draft, the logits and h_out.
    pub fn mtp_debug(
        &mut self,
        tok: u32,
        pos: u32,
        h: &[f32],
    ) -> Result<(SampleOut, Vec<f32>, Vec<f32>)> {
        assert_eq!(h.len(), 8192);
        self.tier_before(tier::MTP, pos, 1)?;
        if self.cmd_mtp.is_none() {
            let st = self.step.addr;
            let mut r = self.gpu.record(false)?;
            let h_out = self.record_mtp_step(
                &mut r,
                st + STEP_MTP_TOK,
                st + STEP_MTP_POS,
                st + STEP_MTP_H,
                MtpRun::Draft(st + STEP_MTP_OUT),
            );
            assert_eq!(h_out, self.s.m_res[1]);
            r.barrier_host();
            self.cmd_mtp = Some(r.finish()?);
        }
        // SAFETY: the GPU is idle between submissions.
        let b = unsafe { self.step.bytes_mut() };
        b[STEP_MTP_TOK as usize..][..4].copy_from_slice(&tok.to_le_bytes());
        b[STEP_MTP_POS as usize..][..4].copy_from_slice(&pos.to_le_bytes());
        let o = STEP_MTP_H as usize;
        for (i, v) in h.iter().enumerate() {
            b[o + 4 * i..o + 4 * i + 4].copy_from_slice(&v.to_le_bytes());
        }
        self.gpu.run(self.cmd_mtp.as_ref().unwrap())?;
        let o = STEP_MTP_OUT as usize;
        let so = SampleOut::from_bytes(&b[o..o + SampleOut::BYTES as usize]);
        let mut hb = vec![0u8; 8192 * 4];
        self.gpu.download(
            &self.scratch.buffer,
            self.s.m_res[1] - self.scratch.buffer.addr,
            &mut hb,
        )?;
        let f = |b: &[u8]| -> Vec<f32> {
            b.chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect()
        };
        Ok((so, self.logits()?, f(&hb)))
    }
}
