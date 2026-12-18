//! The recorded decode step.

use super::*;

impl<'g> Decoder<'g> {
    pub(super) fn rerecord(&mut self) -> Result<()> {
        self.cmd = None;
        self.cmd_quiet = None;
        #[cfg(test)]
        if tests::FAIL_NEXT_RECORD.replace(false) {
            return Err(gpu::Error::DeviceLost("injected recording failure".into()));
        }
        let (c, sec, res_final) = self.record(false)?;
        self.cmd = Some(c);
        self.sections = sec;
        self.res_final = res_final;
        Ok(())
    }

    /// (kernel family, first dispatch index) in recording order.
    pub fn sections(&self) -> &[(&'static str, usize)] {
        &self.sections
    }

    /// GPU time per kernel family of a timed step: (family, µs, dispatches), first-seen order.
    /// Each dispatch's time runs from the previous timestamp, so barrier waits count to the next kernel.
    pub fn families(&self, t: &gpu::Timings) -> Vec<(&'static str, f64, usize)> {
        let mut out: Vec<(&'static str, f64, usize)> = Vec::new();
        for (i, &(name, start)) in self.sections.iter().enumerate() {
            let end = self.sections.get(i + 1).map_or(t.each.len(), |s| s.1);
            let us: f64 = t.each[start..end].iter().map(|e| e.1).sum();
            match out.iter_mut().find(|e| e.0 == name) {
                Some(e) => {
                    e.1 += us;
                    e.2 += end - start;
                }
                None => out.push((name, us, end - start)),
            }
        }
        out
    }

    /// `quiet`: without the LM head and the sampler (prompt tokens whose prediction nobody reads).
    pub(super) fn record(&self, quiet: bool) -> Result<Recorded<'g>> {
        let (k, s) = (&self.k, &self.s);
        let step = self.step.addr;
        let base = self.scratch.buffer.addr;
        let mut sec: Vec<(&'static str, usize)> = Vec::new();
        let mut r: Recorder<'g> = if self.span && !self.timed {
            self.gpu.record_span()?
        } else {
            self.gpu.record(self.timed)?
        };
        macro_rules! mark {
            ($name:expr) => {
                sec.push(($name, r.dispatches()))
            };
        }
        // timing ablation ([`Decoder::set_skip`])
        let on = |f: &str| !(quiet && (f == "head" || f == "sampler")) && self.records(f);
        // residual after layer `il` (= after its ffn combine) → snapshot slot il
        let snap_res = |r: &mut Recorder<'g>, res: u64, il: usize| {
            if let Some(sn) = &self.snap {
                r.copy(
                    &self.scratch.buffer,
                    res - base,
                    sn,
                    il as u64 * 32768,
                    32768,
                );
                r.barrier();
            }
        };
        // `cur` = residual buffer in use; every fused mixer writes the other one. `m` counts mixers
        // (inject buffer m % 2); `pending` = the sublayer output not yet combined into the residual.
        let (mut cur, mut m) = (0usize, 0usize);
        let mut pending: Option<Combine> = None;
        let mut pending_layer: Option<usize> = None;
        mark!("embed");
        k.ple.record_embed(&mut r, &self.ple, step, s.res[cur]);
        r.barrier();
        for (il, l) in self.layers.iter().enumerate() {
            if il == 1 {
                // PLE reads the combined residual: combine layer 0's ffn output explicitly first
                let c = pending.take().unwrap();
                mark!("HC combines");
                k.hc.record_combine(&mut r, s.res[cur], c.out, c.inj);
                r.barrier();
                snap_res(&mut r, s.res[cur], 0);
                pending_layer = None;
                mark!("PLE (layer 1)");
                if on("ple") {
                    k.ple.record_ple(
                        &mut r,
                        &k.mv,
                        &self.ple,
                        &s.ple,
                        self.eps,
                        step + STEP_PLE,
                        self.ple_win,
                        s.res[cur],
                    );
                }
                r.barrier();
            }
            for side in 0..2 {
                let mw = if side == 0 { &l.hc_attn } else { &l.hc_ffn };
                mark!("HC mixers");
                if on("mixers") {
                    self.record_mixer(
                        &mut r,
                        false,
                        mw,
                        s.res[cur],
                        pending,
                        s.res[1 - cur],
                        s.mixed,
                        s.inj[m % 2],
                        1,
                    );
                }
                r.barrier();
                cur = 1 - cur;
                if let Some(pl) = pending_layer.take() {
                    snap_res(&mut r, s.res[cur], pl);
                }
                if side == 0 {
                    mark!(if is_attn(il) { "attention" } else { "GDN" });
                    match &l.mixer {
                        Mixer::Gdn(..) if !on("gdn") => {}
                        Mixer::Attn(..) if !on("attn") => {}
                        Mixer::Gdn(w, st) => k
                            .gdn
                            .record(&mut r, &k.mv, w, &s.gdn, self.eps, *st, s.mixed, s.out),
                        Mixer::Attn(w, c) => k.attn.record(
                            &mut r,
                            &k.mv,
                            w,
                            &s.attn,
                            c,
                            self.eps,
                            self.rope_base,
                            step,
                            s.mixed,
                            s.out,
                        ),
                    }
                    r.barrier();
                    if let (Some(sn), Mixer::Attn(..)) = (&self.snap, &l.mixer) {
                        r.copy(
                            &self.scratch.buffer,
                            s.attn.sel - base,
                            sn,
                            SNAP_SEL + (il as u64 / 4) * SNAP_SEL_BYTES,
                            SNAP_SEL_BYTES,
                        );
                        r.copy(
                            &self.scratch.buffer,
                            s.attn.iq - base,
                            sn,
                            SNAP_IQ + (il as u64 / 4) * SNAP_IQ_BYTES,
                            SNAP_IQ_BYTES,
                        );
                        r.barrier();
                    }
                } else {
                    mark!("MoE");
                    let (routed, shared) = (on("moe") && on("routed"), on("moe") && on("shared"));
                    k.moe.record_parts(
                        &mut r, &k.mv, &l.moe, &s.moe, s.mixed, s.out, 1, routed, shared,
                    );
                    r.barrier();
                    pending_layer = Some(il);
                }
                pending = Some(Combine {
                    out: s.out,
                    inj: s.inj[m % 2],
                });
                m += 1;
            }
        }
        mark!("head (final mixer + LM head)");
        self.record_mixer(
            &mut r,
            false,
            &self.head.mixer,
            s.res[cur],
            pending,
            s.res[1 - cur],
            s.mixed,
            0,
            1,
        );
        r.barrier();
        cur = 1 - cur;
        snap_res(&mut r, s.res[cur], N_LAYER - 1);
        if on("head") {
            k.mv.record(
                &mut r,
                self.head.ty,
                self.head.w,
                2048,
                N_VOCAB,
                s.mixed,
                s.logits,
            );
        }
        r.barrier();
        mark!("sampler");
        if on("sampler") {
            k.smp.record(
                &mut r,
                s.logits,
                N_VOCAB,
                s.cand,
                step + STEP_PARAMS,
                step + STEP_OUT,
                true,
            );
        }
        r.barrier_host();
        Ok((r.finish()?, sec, s.res[cur]))
    }

    /// Empties the sequence: GDN states, conv windows and the PLE history are zeroed (attention cells
    /// beyond the sequence length are never read).
    pub fn reset(&mut self) -> Result<()> {
        self.packed_prefix = 0;
        self.checkpoint_trim(0, true);
        self.commit = 0;
        self.step_first = None;
        self.awaiting = 0;
        self.h_src = HSrc::Zero;
        self.mtp_pos = 0;
        let (states, scratch, win) = (&self.states, &self.scratch, self.ple_win);
        self.gpu.once(|r| {
            r.fill(&states.buffer, 0, states.buffer.size, 0);
            r.fill(&scratch.buffer, win - scratch.buffer.addr, WIN_BYTES, 0);
        })
    }
}

impl<'g> Decoder<'g> {
    /// Decodes token `tok` at position `pos` and samples the next one. `ple` = the gathered PLE embedding
    /// of this position (2048 floats). Returns the sampler output and the timings if `timed`.
    pub fn step(
        &mut self,
        tok: u32,
        pos: u32,
        ple: &[f32],
        p: &SampleParams,
    ) -> Result<(SampleOut, Option<gpu::Timings>)> {
        assert!(
            pos < self.ctx,
            "position {pos} beyond the context {}",
            self.ctx
        );
        assert_eq!(ple.len(), 2048);
        assert_eq!(self.awaiting, 0, "accept() the last window first");
        self.flush()?;
        self.tier_before(tier::TRUNK, pos, 1)?;
        let tw = std::time::Instant::now();
        // SAFETY: the GPU is idle between steps (run waits for completion).
        let b = unsafe { self.step.bytes_mut() };
        b[0..4].copy_from_slice(&pos.to_le_bytes());
        b[4..8].copy_from_slice(&tok.to_le_bytes());
        let o = STEP_PLE as usize;
        for (i, v) in ple.iter().enumerate() {
            b[o + 4 * i..o + 4 * i + 4].copy_from_slice(&v.to_le_bytes());
        }
        let o = STEP_PARAMS as usize;
        b[o..o + p.as_bytes().len()].copy_from_slice(p.as_bytes());
        self.host.write_s += tw.elapsed().as_secs_f64();
        let t = self.gpu.run(self.cmd.as_ref().unwrap())?;
        self.h_src = HSrc::Plain { next: pos + 1 };
        let o = STEP_OUT as usize;
        let tr = std::time::Instant::now();
        let out = SampleOut::from_bytes(&b[o..o + SampleOut::BYTES as usize]);
        self.host.readback_s += tr.elapsed().as_secs_f64();
        Ok((out, t))
    }

    /// [`Decoder::step`] for a token whose prediction is not needed (every prompt token but the last):
    /// the same step without the LM head (417 MB of weights) and the sampler. All state (KV, indexer,
    /// GDN, PLE history) and the final residual (the MTP block's hidden row) are written exactly as by
    /// `step`; the logits and the sampler output keep their old contents.
    pub fn step_quiet(&mut self, tok: u32, pos: u32, ple: &[f32]) -> Result<Option<gpu::Timings>> {
        assert!(
            pos < self.ctx,
            "position {pos} beyond the context {}",
            self.ctx
        );
        assert_eq!(ple.len(), 2048);
        assert_eq!(self.awaiting, 0, "accept() the last window first");
        self.flush()?;
        self.tier_before(tier::TRUNK, pos, 1)?;
        if self.cmd_quiet.is_none() {
            let (c, _, res_final) = self.record(true)?;
            assert_eq!(res_final, self.res_final);
            self.cmd_quiet = Some(c);
        }
        // SAFETY: the GPU is idle between steps (run waits for completion).
        let b = unsafe { self.step.bytes_mut() };
        b[0..4].copy_from_slice(&pos.to_le_bytes());
        b[4..8].copy_from_slice(&tok.to_le_bytes());
        let o = STEP_PLE as usize;
        for (i, v) in ple.iter().enumerate() {
            b[o + 4 * i..o + 4 * i + 4].copy_from_slice(&v.to_le_bytes());
        }
        let t = self.gpu.run(self.cmd_quiet.as_ref().unwrap())?;
        self.h_src = HSrc::Plain { next: pos + 1 };
        Ok(t)
    }

    /// Reads the logits of the last step (before the penalties, which are off unless `n_hist > 0`).
    pub fn logits(&self) -> Result<Vec<f32>> {
        let mut b = vec![0u8; N_VOCAB as usize * 4];
        self.gpu.download(
            &self.scratch.buffer,
            self.s.logits - self.scratch.buffer.addr,
            &mut b,
        )?;
        Ok(b.chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec::{Config, Depth, Session, generate_in};

    thread_local! {
        pub(super) static FAIL_NEXT_RECORD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    /// Fail recording after a real host-block swap, without faulting the GPU.
    #[test]
    #[ignore = "needs the GPU"]
    fn park_live_propagates_recording_failure() {
        let w = model::Weights::open(gguf::locate::model_path()).unwrap();
        let g = Gpu::new().unwrap();
        let before = g.held(Heap::Host);
        let (dw, _) = crate::weights::load(&g, &w.model, 1 << 30).unwrap();
        let mut dec = Decoder::with_tier(
            &g,
            &dw,
            65536,
            w.cfg.rms_eps,
            w.cfg.rope_freq_base as f32,
            false,
            true,
            4096,
        )
        .unwrap();
        let mut sess = Session::default();
        let cfg = Config {
            n: 1,
            depth: Depth::Off,
            params: SampleParams::greedy(),
            eog: &[],
            tamper: None,
            first_logits: false,
            prompt_window: true,
            prefill: true,
            ckpt_every: Config::CKPT_EVERY,
            ckpt_gen: 0,
            park: Config::PARK,
            on_tokens: None,
            cancel: None,
            round_log: false,
            suffix: None,
            images: &[],
        };
        // One cell past the ring, behind a plain step so the checkpoint needs no draft.
        generate_in(&w, &mut dec, &mut sess, &[42; 4097], None, cfg).unwrap();
        let old = dec.hosts[0].addr;
        FAIL_NEXT_RECORD.set(true);
        let err = sess.park_live(&mut dec, Config::PARK).unwrap_err();
        assert!(matches!(err, gpu::Error::DeviceLost(ref m) if m == "injected recording failure"));
        assert_ne!(dec.hosts[0].addr, old);
        assert!(dec.cmd.is_none());
        assert_eq!(sess.parked(), 0);
        sess.destroy(&mut dec);
        dec.destroy();
        dw.free(&g);
        assert_eq!(g.held(Heap::Host).bytes, before.bytes);
        assert_eq!(g.held(Heap::Host).buffers, before.buffers);
    }
}
