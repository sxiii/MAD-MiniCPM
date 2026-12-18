//! A round of a generation that has the decoder to itself.

use super::*;

impl<'a> Gen<'a> {
    /// One round of a generation that has the decoder to itself: drafts, the verify window (or a
    /// plain step when nothing may be drafted), the accept rule.
    pub fn round(&mut self, dec: &mut Decoder, hooks: &mut Hooks<'_>) -> Result<()> {
        let Some(mut r) = self.round_begin(dec, MAX_COLS - 1, true)? else {
            return Ok(());
        };
        let us = |tm: Option<gpu::Timings>| tm.map_or(0.0, |t| t.total_us);
        if self.plain(&r) {
            return self.step(dec, r, hooks);
        }
        let pr = Probe::start(dec);
        let (d, tm) = dec.draft(r.id_last, r.pos0 as u32, r.n_mtp)?;
        let wall = pr.end(dec, Side::Draft, &mut self.tl);
        self.drafted(&mut r, wall, us(tm));
        let c = self.round_window(&mut r, &d, hooks);
        let pr = Probe::start(dec);
        let (outs, tm) = dec.window(&c.toks, r.pos0 as u32, &c.ples, &c.params)?;
        self.window_ple = c.ples;
        let trunk_s = pr.end(dec, Side::Trunk, &mut self.tl);
        let samples: Vec<u32> = outs.iter().map(|o| o.token).collect();
        self.round_end(dec, r, &samples, (0, false), trunk_s, us(tm), hooks)
    }

    /// A round without drafts as a plain step (the decoder to itself).
    fn step(&mut self, dec: &mut Decoder, mut r: Round, hooks: &mut Hooks<'_>) -> Result<()> {
        let (np, cfg) = (self.np, self.cfg);
        let (id_last, pos0) = (r.id_last, r.pos0);
        if self.spec {
            let pr = Probe::start(dec);
            let (_, tm) = dec.draft(id_last, pos0 as u32, 0)?;
            let wall = pr.end(dec, Side::Draft, &mut self.tl);
            self.drafted(&mut r, wall, tm.map_or(0.0, |t| t.total_us));
        }
        let mut t = Instant::now();
        gather::window(self.w, &self.seq[..pos0], &[id_last], &mut self.window_ple);
        let d = lap(&mut t);
        self.st.ple_s += d;
        self.tl.ple_s += d;
        let rnd = hooks.rng.as_mut().map_or(0.0, |r| r.uniform());
        let p = with_hist(cfg.params, rnd, &self.seq, &[]);
        self.tl.params_s += lap(&mut t);
        let pr = Probe::start(dec);
        let (o, tm) = dec.step(id_last, pos0 as u32, &self.window_ple, &p)?;
        let trunk_s = pr.end(dec, Side::Trunk, &mut self.tl);
        self.st.trunk_s += trunk_s;
        t = Instant::now();
        self.st.gpu_s += 1e-6 * (r.gpu_us + tm.map_or(0.0, |t| t.total_us));
        self.st.plain_steps += 1;
        if self.seq.len() == np {
            self.st.first_s = self.t0.elapsed().as_secs_f64();
            if cfg.first_logits {
                self.first_logits = Some(dec.logits()?);
            }
            lap(&mut t);
        }
        self.seq.push(o.token);
        dec.shortlist_add(o.token);
        self.eog = cfg.eog.contains(&o.token);
        self.pos0 += 1;
        self.tl.commit_s += lap(&mut t);
        if let Some(f) = hooks.on_tokens.as_mut() {
            self.cancelled = !f(&[o.token]);
        }
        self.tl.stream_s += lap(&mut t);
        let round_s = r.t_round.elapsed().as_secs_f32();
        self.st.round_s.push(round_s);
        if cfg.round_log {
            self.st.log.push(RoundLog {
                pos: (self.pos0 - 1) as u32,
                source: DraftSource::None,
                drafted: 0,
                verified: 0,
                accepted: 0,
                match_k: 0,
                region: None,
                margins: Vec::new(),
                short_miss: false,
                alt1: 0,
                rej1: 0,
                draft_ms: (1e3 * r.draft_s) as f32,
                verify_ms: (1e3 * trunk_s) as f32,
                round_ms: 1e3 * round_s,
            });
        }
        Ok(())
    }
}

/// [`generate`] that decodes only the part of `prompt` the decoder does not hold yet (see [`Session`]).
/// `sess` must be the session of the last call on `dec` (a fresh one = start from an empty sequence).
/// The result is the same as from an empty sequence: every resumed state is the state those tokens
/// leave behind.
pub fn generate_in(
    w: &model::Weights,
    dec: &mut Decoder,
    sess: &mut Session,
    prompt: &[u32],
    rng: Option<&mut Mt19937>,
    cfg: Config,
) -> Result<Generated> {
    let (settings, h) = cfg.split(None);
    let mut hooks = Hooks {
        rng,
        tamper: h.tamper.map(|f| f as Tamper<'_>),
        on_tokens: h.on_tokens.map(|f| f as OnTokens<'_>),
    };
    let mut g = Gen::start(w, dec, sess, prompt, settings)?;
    while g.phase() == Phase::Prompt {
        g.prompt_step(dec, sess, usize::MAX)?;
    }
    while g.phase() == Phase::Rounds {
        g.round(dec, &mut hooks)?;
    }
    Ok(g.finish(sess))
}
