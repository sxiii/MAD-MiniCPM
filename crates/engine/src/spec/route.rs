//! Which resident sequence takes a request (TODO MA2): a decoder built for several sequences
//! ([`Decoder::with_seqs`]) keeps that many conversations on the card, and a request that continues
//! one of them starts like an append — nothing is parked, nothing copied.
//!
//! The session's own fields describe the sequence the decoder works on; the others' bookkeeping
//! waits in `Session::away`. [`Session::route`] picks the sequence before anything else of a request
//! happens, and [`resume`] then finds the start inside it as it always did — with one more source:
//! the prefix of another resident sequence ([`Decoder::seq_fork`]).

use super::*;

/// The bookkeeping of a resident sequence the decoder is not working on: what [`Session`] holds of
/// the live one.
#[derive(Default)]
pub(super) struct Away {
    seq: Vec<u32>,
    fed: usize,
    spec: bool,
    np: usize,
    pub(super) marks: session::Marks,
    index: Option<suffix::SuffixIndex>,
    used: u64,
}

/// How a request relates to a resident sequence: tokens shared, and whether it continues it (reaches
/// the end of that sequence's own prompt) rather than branching off before.
fn shared(prompt: &[u32], seq: &[u32], fed: usize, np: usize, same_spec: bool) -> (usize, bool) {
    if fed == 0 || !same_spec {
        return (0, false);
    }
    let same = common(prompt, &seq[..fed]).min(prompt.len() - 1);
    (same, same + 1 >= np)
}

impl Session {
    /// The session of a decoder: with resident sequences when the decoder was built for several.
    /// ([`Session::default`] never leaves the sequence the decoder works on.)
    pub fn for_decoder(dec: &Decoder) -> Session {
        let mut s = Session::default();
        if dec.seq_count() > 1 {
            let live = dec.seq_active();
            s.away = (0..dec.seq_count())
                .map(|i| (i != live).then(Away::default))
                .collect();
        }
        s
    }

    /// Resident sequences that hold a conversation.
    pub fn resident(&self) -> usize {
        usize::from(self.fed > 0) + self.away.iter().flatten().filter(|a| a.fed > 0).count()
    }

    fn swap_live(&mut self, a: &mut Away) {
        use std::mem::swap;
        swap(&mut self.seq, &mut a.seq);
        swap(&mut self.fed, &mut a.fed);
        swap(&mut self.spec, &mut a.spec);
        swap(&mut self.np, &mut a.np);
        swap(&mut self.marks, &mut a.marks);
        swap(&mut self.index, &mut a.index);
        swap(&mut self.used, &mut a.used);
    }

    /// Makes the decoder work on the resident sequence this request belongs to: the one it continues
    /// (of several the one it shares most with); else one it branches off so late that the rest is
    /// not worth a park (fewer than [`SWAP_MIN`] tokens behind its checkpoint there: a rewritten
    /// last turn); else an empty one; else the least recently used, which [`resume`] then parks as
    /// it would the only one. Returns whether the decoder changed
    /// sequences. No-op for a session without resident sequences.
    pub(super) fn route(&mut self, dec: &mut Decoder, prompt: &[u32], spec: bool) -> Result<bool> {
        if self.away.is_empty() {
            return Ok(false);
        }
        let live = dec.seq_active();
        // 2 = continued, 1 = left within SWAP_MIN tokens of a checkpoint, 0 = neither
        let rank = |i: usize, same: usize, cont: bool, fed: usize| {
            let near = || {
                (dec.seq_checkpoint_at(i, same as u32))
                    .is_some_and(|r| r > 0 && fed < r as usize + SWAP_MIN)
            };
            if cont {
                2
            } else {
                u8::from(same > 0 && near())
            }
        };
        // (sequence, tokens shared, rank, empty, last use)
        let mut seats = vec![{
            let (same, cont) = shared(prompt, &self.seq, self.fed, self.np, self.spec == spec);
            let k = rank(live, same, cont, self.fed);
            (live, same, k, self.fed == 0, self.used)
        }];
        for (i, a) in self.away.iter().enumerate() {
            if let Some(a) = a {
                let (same, cont) = shared(prompt, &a.seq, a.fed, a.np, a.spec == spec);
                seats.push((i, same, rank(i, same, cont, a.fed), a.fed == 0, a.used));
            }
        }
        // a sequence with a running generation is not for this request
        seats.retain(|s| Some(s.0) != self.pinned);
        let to = (seats.iter().filter(|s| s.2 > 0))
            .max_by_key(|s| (s.2, s.1, s.4))
            .or_else(|| seats.iter().filter(|s| s.3).min_by_key(|s| s.0 != live))
            .or_else(|| seats.iter().min_by_key(|s| s.4))
            .unwrap()
            .0;
        if to != live {
            // the sequence that is left goes on from its end when the decoder comes back to it
            let end = self.live_end();
            if end.is_none() {
                self.clear();
            }
            self.turn(dec, to, end)?;
        }
        self.clock += 1;
        self.used = self.clock;
        Ok(to != live)
    }

    /// Where the live sequence stands, as [`Decoder::seq_switch`] asks for it: (its length, the token
    /// at that position when its MTP cache is in use); `None` when the session holds nothing of it.
    pub(super) fn live_end(&self) -> Option<(u32, Option<u32>)> {
        match (self.fed, self.seq.get(self.fed)) {
            (0, _) => None,
            (fed, tok) if !self.spec || tok.is_some() => {
                Some((fed as u32, tok.copied().filter(|_| self.spec)))
            }
            _ => None,
        }
    }

    /// Makes the decoder work on resident sequence `to` and the session's own fields describe it;
    /// `end` = where the sequence that is left stands ([`Decoder::seq_switch`]).
    pub(super) fn turn(
        &mut self,
        dec: &mut Decoder,
        to: usize,
        end: Option<(u32, Option<u32>)>,
    ) -> Result<()> {
        let live = dec.seq_active();
        if to == live {
            return Ok(());
        }
        dec.seq_switch(to, end)?;
        let mut a = self.away[to].take().expect("a resident sequence");
        self.swap_live(&mut a);
        self.away[live] = Some(a);
        Ok(())
    }

    /// The best start another resident sequence offers this request: (its checkpoint inside the
    /// common prefix, the sequence), and through `most` the longest prefix shared with any of them.
    pub(super) fn fork_source(
        &self,
        dec: &Decoder,
        prompt: &[u32],
        spec: bool,
        most: &mut usize,
    ) -> Option<(usize, usize)> {
        (self.away.iter().enumerate())
            .filter_map(|(i, a)| {
                let a = a.as_ref()?;
                let (same, _) = shared(prompt, &a.seq, a.fed, a.np, a.spec == spec);
                *most = (*most).max(same);
                let r = dec.seq_checkpoint_at(i, same as u32)? as usize;
                (r > 0).then_some((r, i))
            })
            .max()
    }
}
