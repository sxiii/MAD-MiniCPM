//! Two generations on one decoder (TODO MA3). The decoder needs two resident sequences
//! ([`Decoder::with_seqs`]); each generation runs on its own. While both produce tokens they share
//! every window, one draft each ([`Decoder::pair_window`]: the dense weights are read once for both).
//! Otherwise one of them has the card: of two prompts the one that came first (taking turns would
//! make both later); a generation that produces tokens before the other's prompt — until it has
//! produced [`Duo::LONG`] tokens: from then on the prompt gets a chunk between [`Duo::ROUNDS`] of
//! its rounds, so that a long answer and the request behind it end up sharing windows, while a
//! short one (a tool call) is simply finished first.
//!
//! Every token is the one the generation produces alone: a window column has the bits of a plain
//! step whoever else is in the window, the accept rule draws from the request's own stream, and a
//! prompt's chunks end where they end alone — unless [`Duo::chunk`] caps them (a shorter wait for
//! the other generation; prefill is not bit-equal across chunk ends).

use super::*;

/// The schedule of two generations ([`Duo::step`]).
pub struct Duo {
    /// Rounds one generation produced since the other's last prompt chunk.
    since: u32,
    /// Most cells of a prompt chunk while another generation waits for the card (a chunk of 2,048
    /// holds it for about 0.45 s); `usize::MAX` = the chunks the prompt has alone.
    pub chunk: usize,
    /// Tokens after which a generation counts as long ([`Duo::LONG`]).
    pub long: usize,
}

impl Default for Duo {
    fn default() -> Duo {
        Duo {
            // a prompt that arrives beside a running generation gets its first chunk at once
            since: Duo::ROUNDS,
            chunk: usize::MAX,
            long: Duo::LONG,
        }
    }
}

impl<'a> Gen<'a> {
    /// [`Gen::start`] for a request that arrives while `first` runs: it never takes `first`'s
    /// resident sequence (it may start from a prefix of it, copied on the card). No pair may be
    /// on; afterwards the decoder is on the new generation's sequence.
    pub fn start_beside(
        w: &'a model::Weights,
        dec: &mut Decoder,
        sess: &mut Session,
        first: &Gen<'_>,
        prompt: &'a [u32],
        cfg: Settings<'a>,
    ) -> Result<Gen<'a>> {
        assert!(dec.seq_count() >= 2, "one resident sequence");
        assert!(dec.pair_other().is_none(), "a pair is on");
        assert!(first.phase() != Phase::Done, "finish() it first");
        if dec.seq_active() == first.seq() {
            // the session then knows what the sequence holds when the decoder leaves it
            first.book(sess);
        }
        sess.pinned = Some(first.seq());
        let g = Gen::start(w, dec, sess, prompt, cfg);
        sess.pinned = None;
        g
    }
}

/// One round of two generations in one window: `a` on the decoder's own sequence, `b` on the
/// pair's other. `false`: one of them is over and nothing was decoded.
fn pair_round(
    dec: &mut Decoder,
    (a, ha): (&mut Gen<'_>, &mut Hooks<'_>),
    (b, hb): (&mut Gen<'_>, &mut Hooks<'_>),
) -> Result<bool> {
    let Some(mut ra) = a.round_begin(dec, 1, true)? else {
        return Ok(false);
    };
    let Some(mut rb) = b.round_begin(dec, 1, false)? else {
        return Ok(false);
    };
    let us = |tm: Option<gpu::Timings>| tm.map_or(0.0, |t| t.total_us);
    let ask = |g: &Gen<'_>, r: &Round| g.spec().then_some((r.id_last, r.pos0 as u32, r.n_mtp));
    let pr = Probe::start(dec);
    let (d, tm) = dec.pair_draft(ask(a, &ra), ask(b, &rb))?;
    let wall = pr.end(dec, Side::Draft, a.timeline());
    a.drafted(&mut ra, wall, us(tm));
    b.drafted(&mut rb, wall, 0.0);
    let mut ca = a.round_window(&mut ra, &d[0], ha);
    let cb = b.round_window(&mut rb, &d[1], hb);
    let na = ca.toks.len();
    ca.ples.extend_from_slice(&cb.ples);
    let params = [ca.params, cb.params].concat();
    let pr = Probe::start(dec);
    let (outs, tm) = dec.pair_window(
        (&ca.toks, ra.pos0 as u32),
        (&cb.toks, rb.pos0 as u32),
        &ca.ples,
        &params,
    )?;
    a.window_ple = ca.ples;
    b.window_ple = cb.ples;
    let trunk_s = pr.end(dec, Side::Trunk, a.timeline());
    let samples: Vec<u32> = outs.iter().map(|o| o.token).collect();
    a.round_end(dec, ra, &samples[..na], (0, false), trunk_s, us(tm), ha)?;
    b.round_end(dec, rb, &samples[na..], (na as u32, true), trunk_s, 0.0, hb)?;
    Ok(true)
}

impl Duo {
    /// Rounds a generation gets between two prompt chunks of the other (about 0.1 s).
    pub const ROUNDS: u32 = 12;
    /// Tokens after which a generation counts as long: the other's prompt no longer waits for its
    /// end. (Measured on agent turns of 128 tokens, TODO MA3: sharing the card from the first
    /// token made both later — a prompt chunk is 0.2–0.45 s, the whole answer 0.35 s.)
    pub const LONG: usize = 256;

    /// Ends the pair, if one is on: `second` = the generation on the pair's other sequence.
    fn unpair(dec: &mut Decoder, x: &Gen<'_>, y: &Gen<'_>) -> Result<()> {
        if let Some(other) = dec.pair_other() {
            let second = if x.seq() == other { x } else { y };
            dec.pair_off(second.end())?;
        }
        Ok(())
    }

    /// Puts the decoder on `g`'s sequence; `from` = the generation it leaves (`None`: a sequence no
    /// generation runs on — the session knows where it stands).
    fn turn(
        dec: &mut Decoder,
        sess: &mut Session,
        g: &Gen<'_>,
        from: Option<&Gen<'_>>,
    ) -> Result<()> {
        if dec.seq_active() == g.seq() {
            return Ok(());
        }
        let end = match from {
            Some(f) => f.end(),
            None => sess.live_end(),
        };
        sess.turn(dec, g.seq(), end)
    }

    /// One step of a generation that has the decoder to itself for it.
    fn alone(
        dec: &mut Decoder,
        sess: &mut Session,
        g: &mut Gen<'_>,
        h: &mut Hooks<'_>,
        cap: usize,
    ) -> Result<()> {
        match g.phase() {
            Phase::Prompt => g.prompt_step(dec, sess, cap),
            Phase::Rounds => g.round(dec, h),
            Phase::Done => Ok(()),
        }
    }

    /// Advances two running generations by one unit: a shared round when both produce tokens, else
    /// a round or a prompt chunk of the one whose turn it is. A generation that is [`Phase::Done`]
    /// afterwards must be taken out with [`Duo::finish`] before the next call.
    pub fn step(
        &mut self,
        dec: &mut Decoder,
        sess: &mut Session,
        (a, ha): (&mut Gen<'_>, &mut Hooks<'_>),
        (b, hb): (&mut Gen<'_>, &mut Hooks<'_>),
    ) -> Result<()> {
        use Phase::*;
        assert!(a.phase() != Done && b.phase() != Done, "finish() it first");
        if (a.phase(), b.phase()) == (Rounds, Rounds) {
            // `false`: one of them is over — its phase says so now
            if dec.seq_active() == a.seq() {
                if dec.pair_other().is_none() {
                    dec.pair_on(b.seq())?;
                }
                pair_round(dec, (a, ha), (b, hb))?;
            } else {
                if dec.pair_other().is_none() {
                    dec.pair_on(a.seq())?;
                }
                pair_round(dec, (b, hb), (a, ha))?;
            }
            return Ok(());
        }
        Self::unpair(dec, a, b)?;
        // who is next: the prompt that came first; a short answer before the other's prompt; a
        // long one in turn with it
        let a_next = match (a.phase(), b.phase()) {
            (Prompt, Rounds) => b.produced() >= self.long && self.since >= Self::ROUNDS,
            (Rounds, Prompt) => a.produced() < self.long || self.since < Self::ROUNDS,
            _ => a.started() <= b.started(),
        };
        let phases = if a_next {
            (a.phase(), b.phase())
        } else {
            (b.phase(), a.phase())
        };
        self.since = match phases {
            (Rounds, _) => (self.since + 1).min(Self::ROUNDS),
            (Prompt, Rounds) => 0,
            _ => self.since,
        };
        if a_next {
            Self::turn(dec, sess, a, Some(b))?;
            Self::alone(dec, sess, a, ha, self.chunk)
        } else {
            Self::turn(dec, sess, b, Some(a))?;
            Self::alone(dec, sess, b, hb, self.chunk)
        }
    }

    /// Advances a generation that runs alone (the other resident sequence may hold a conversation,
    /// but no generation) by one unit.
    pub fn step_one(
        &mut self,
        dec: &mut Decoder,
        sess: &mut Session,
        g: &mut Gen<'_>,
        h: &mut Hooks<'_>,
    ) -> Result<()> {
        assert!(dec.pair_other().is_none());
        Self::turn(dec, sess, g, None)?;
        Self::alone(dec, sess, g, h, usize::MAX)
    }

    /// Takes a generation that is over out: its sequence is booked into the session and the result
    /// returned. `other` = the generation that still runs, if one does.
    pub fn finish(
        &mut self,
        dec: &mut Decoder,
        sess: &mut Session,
        done: Gen<'_>,
        other: Option<&Gen<'_>>,
    ) -> Result<Generated> {
        if let Some(o) = other {
            Self::unpair(dec, &done, o)?;
        }
        Self::turn(dec, sess, &done, other)?;
        self.since = Self::ROUNDS;
        Ok(done.finish(sess))
    }
}
