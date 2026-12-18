//! What the decoder holds between requests: the live sequence, its checkpoints, parked sequences.

use super::*;

/// What the decoder still holds from the last requests (TODO 7.0 / 7.6): give the same one to every
/// [`generate_in`] call on a decoder and a request whose prompt starts like an earlier one only decodes
/// the rest.
///
/// A request resumes from the end of the last sequence (prompt + produced tokens) when its prompt
/// contains all of it, otherwise from the latest of the decoder's checkpoints inside the common prefix.
/// Checkpoints are taken at the end of every prompt (all but its final token), every
/// [`Config::ckpt_every`] prompt tokens and every [`Config::ckpt_gen`] produced tokens. They matter
/// because the recurrent state (GDN, conv windows, PLE history) cannot be cut back, and the normal next
/// request does leave the old sequence early: the chat template re-renders an assistant turn with its
/// thinking and content trimmed.
///
/// Besides the live sequence the session keeps up to [`Config::park`] older ones in host memory
/// ([`Decoder::park`]): when a request shares little with the live sequence (another conversation, a
/// sub-agent, a rewritten history) the live one is parked instead of lost, and a request that
/// continues a parked one gets it back for the cost of a copy.
///
/// With a tiered K/V cache (contexts above 131072) a live sequence longer than the ring is not
/// copied: it takes the decoder's host blocks along and gives them back when it returns (TODO T5,
/// [`Decoder::park`]), for the cost of a ring refill. Such blocks are whole planes (2,992 MiB for
/// the 11 caches at 262144) whatever the sequence's length, so the shelf holds one sequence of this
/// kind at most, outside the byte budget below: the engine then has two sets of host blocks, the
/// decoder's and the parked one's (or a spare set once the parked one is back).
#[derive(Default)]
pub struct Session {
    /// Every token of the last sequence with a known id.
    pub(super) seq: Vec<u32>,
    /// The decoder holds the state of `seq[..fed]`.
    pub(super) fed: usize,
    /// The MTP cache was kept in step (speculation on).
    pub(super) spec: bool,
    /// Length of the last prompt.
    pub(super) np: usize,
    pub(super) shelf: Vec<Shelved>,
    pub(super) budget: Option<u64>,
    pub(super) clock: u64,
    pub(super) marks: Marks,
    /// Incoming request metadata is independent of the seat chosen during routing.
    pub(super) next_headers: Option<Vec<usize>>,
    /// The suffix index of the last prompt (TODO DC11), for the next request to extend.
    pub(super) index: Option<suffix::SuffixIndex>,
    /// The other resident sequences of the decoder (TODO MA2, `route.rs`), by the decoder's index
    /// (`None` at the live one's); empty = the decoder's one sequence is all there is.
    pub(super) away: Vec<Option<route::Away>>,
    /// When the live sequence last took a request (`clock`).
    pub(super) used: u64,
    /// A resident sequence the next request must not take: a generation is running on it (TODO
    /// MA3, [`Gen::start_beside`]).
    pub(super) pinned: Option<usize>,
}

/// Checkpoint protection belongs to a conversation, including while it is parked.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Marks {
    /// Ends of the last two distinct prompts.
    pins: Vec<usize>,
    /// System and tool boundaries in that conversation.
    headers: Vec<usize>,
}

impl Marks {
    pub(super) fn keep_lens(&self, end: usize) -> Vec<u32> {
        self.pins
            .iter()
            .chain(&self.headers)
            .chain([&end])
            .filter(|&&l| l <= end)
            .map(|&l| l as u32)
            .collect()
    }
}

/// A sequence in host memory.
pub(super) struct Shelved {
    /// The tokens whose state is parked.
    pub(super) seq: Vec<u32>,
    pub(super) spec: bool,
    /// Length of its last prompt: a request that leaves the sequence before that point is another
    /// branch of the conversation, not its continuation (see [`resume`]).
    pub(super) np: usize,
    pub(super) p: Parked,
    pub(super) used: u64,
    pub(super) marks: Marks,
    /// It stood behind a verify window when it was parked (TODO MA2, [`Decoder::step_first`]).
    pub(super) end_win: bool,
    /// The checkpoint at its end was taken for the park: a sequence that comes back at its end
    /// gives it up again and has the checkpoints it would have had it never left.
    pub(super) end_new: bool,
}

impl Shelved {
    pub(super) fn bytes(&self) -> u64 {
        self.p.bytes() + self.seq.capacity() as u64 * 4
    }
}

/// A parked sequence must reach this much further into the prompt than the live one to be swapped in,
/// and a live sequence must lose this many tokens to be worth parking (a swap costs two copies of
/// 12.7 KB per token; a prefill chunk decodes about 2,400 tokens per second).
pub(super) const SWAP_MIN: usize = 1024;

/// Result of attempting to preserve a live conversation before replacing it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ParkOutcome {
    /// Parking is disabled or the live sequence is too short.
    #[default]
    Skipped,
    /// The shelf or host memory had insufficient room.
    Refused,
    /// The sequence is on the shelf.
    Parked,
}

/// Only an explicit host budget refusal is safe to skip. A failed transfer or
/// command recording can leave the decoder unusable.
fn allow_host_refusal<T>(result: Result<T>) -> Result<Option<T>> {
    match result {
        Ok(value) => Ok(Some(value)),
        Err(gpu::Error::OutOfBudget {
            heap: gpu::Heap::Host,
            ..
        }) => Ok(None),
        Err(e) => Err(e),
    }
}

impl Session {
    /// Where the system part of the next prompt ends: `marks` = the positions of its message starts
    /// that can be such a point, ascending — the server passes the prompt's second `<|im_start|>`
    /// (the template's own system block with the tool list ends there) and the first one that opens
    /// a turn other than `system`. A prompt chunk ends at each and its checkpoint is kept, so a new
    /// conversation, a compacted or a rewritten history on the same system part resumes behind it
    /// (TODO DC9, TT1). A mark closer than [`header::MIN`] tokens to the one before (or to the
    /// prompt's start) is left out: the chunk that would end there costs more than the tokens.
    pub fn set_headers(&mut self, marks: &[usize]) {
        self.next_headers = Some(header::points(marks, header::min()));
    }

    /// The checkpoints eviction keeps for a prompt ending at `pin`, and the header positions (none
    /// when checkpoints are off: `every` = 0).
    pub(super) fn keep(&self, pin: usize, every: usize) -> (Vec<usize>, Vec<usize>) {
        let hdrs = if every > 0 {
            self.marks.headers.clone()
        } else {
            Vec::new()
        };
        let mut k = vec![pin];
        k.extend(&hdrs);
        k.extend(&self.marks.pins);
        (k, hdrs)
    }

    /// The old sequence has supplied its prefix. Keep only the history the new
    /// request actually shares. Explicit incoming boundaries supersede inherited ones.
    pub(super) fn begin_prompt(&mut self, start: usize, headers: Option<Vec<usize>>) {
        self.seq.clear();
        self.fed = 0;
        self.np = 0;
        self.marks.pins.retain(|&l| l <= start);
        self.marks.headers.retain(|&l| l <= start);
        if let Some(h) = headers {
            self.marks.headers = h;
        }
    }

    /// Retrying the same turn must not displace the preceding prompt end.
    pub(super) fn pin(&mut self, pin: usize) {
        let pins = &mut self.marks.pins;
        pins.retain(|&p| p != pin);
        pins.push(pin);
        if pins.len() > 2 {
            pins.remove(0);
        }
    }

    /// Forgets the live sequence and its checkpoint protection.
    pub fn clear(&mut self) {
        self.next_headers = None;
        self.begin_prompt(0, None);
        self.marks = Marks::default();
    }

    /// Tries to preserve the live sequence before a request with `cache_prompt: false`.
    /// On any successful outcome, call [`Session::clear`] before resetting the decoder.
    /// On error, stop serving and destroy the session and decoder.
    pub fn park_live(&mut self, dec: &mut Decoder, limit: usize) -> Result<ParkOutcome> {
        self.park_live_with_stats(dec, limit, &mut Stats::default())
    }

    /// Like [`Session::park_live`], including the work done before a cold request.
    pub fn park_live_with_stats(
        &mut self,
        dec: &mut Decoder,
        limit: usize,
        st: &mut Stats,
    ) -> Result<ParkOutcome> {
        let start = Instant::now();
        let outcome = self.park_current(dec, st, limit, None, false, None)?;
        st.swap_s += start.elapsed().as_secs_f64();
        Ok(outcome)
    }

    /// The same parking path for a cold reset and for a switch in [`resume`].
    /// `keep` identifies the incoming parked sequence. `resume_at` is the checkpoint
    /// inside the live sequence that the incoming request may still need.
    pub(super) fn park_current(
        &mut self,
        dec: &mut Decoder,
        st: &mut Stats,
        limit: usize,
        keep: Option<u64>,
        stays: bool,
        resume_at: Option<usize>,
    ) -> Result<ParkOutcome> {
        let fed = self.fed as u32;
        let mut attempt = ParkAttempt {
            tokens: self.fed,
            handed: dec.parks_handed(fed),
            before_bytes: self.parked_bytes(),
            budget_bytes: self.budget.unwrap_or(Config::PARK_BUDGET),
            ..Default::default()
        };
        if limit == 0 || self.fed < SWAP_MIN {
            let reason = if limit == 0 { "disabled" } else { "too_short" };
            return Ok(attempt.record(st, ParkOutcome::Skipped, reason));
        }
        // A parked sequence resumes at checkpoints only, so give its end one first.
        let mtp_tok = self.spec.then(|| self.seq[self.fed]);
        let end_win = dec.after_window();
        let end_new = dec.checkpoint_at(fed) != Some(fed);
        let mut keep_live = self.marks.keep_lens(self.fed);
        if let Some(r) = resume_at {
            keep_live.push(r as u32);
        }
        let plan = match self.plan_park(dec, limit, keep, stays, &keep_live, &mut attempt) {
            Ok(p) => p,
            Err(reason) => return Ok(attempt.record(st, ParkOutcome::Refused, reason)),
        };
        // A returning sequence or an eviction can donate its host planes. The
        // decoder takes them only once its own new payload has been copied.
        let donor = self.shelf.iter_mut().enumerate().find(|(i, s)| {
            s.p.holds_host() && ((!stays && Some(s.used) == keep) || plan.gone.contains(i))
        });
        let returning = donor.as_ref().is_some_and(|(_, s)| Some(s.used) == keep);
        let donor = donor.map(|(_, s)| &mut s.p);
        let refusals = dec.cache_refusals();
        let result = dec.park_with(fed, donor, returning, |dec| {
            take_checkpoint(dec, st, self.fed, mtp_tok, plan.replace)
        });
        let Some(mut p) = allow_host_refusal(result)? else {
            let reason = if dec.cache_refusals() > refusals {
                "host_cache_budget"
            } else {
                "host_budget"
            };
            return Ok(attempt.record(st, ParkOutcome::Refused, reason));
        };
        self.commit_park(dec, st, &mut p, plan, attempt);
        self.clock += 1;
        self.shelf.push(Shelved {
            seq: self.seq[..self.fed].to_vec(),
            spec: self.spec,
            np: self.np,
            p,
            used: self.clock,
            marks: self.marks.clone(),
            end_win,
            end_new,
        });
        Ok(ParkOutcome::Parked)
    }

    /// Releases the parked sequences. Call it before the decoder is destroyed.
    pub fn destroy(mut self, dec: &mut Decoder) {
        for s in self.shelf.drain(..) {
            dec.unpark_drop(s.p);
        }
    }

    /// Number of parked sequences.
    pub fn parked(&self) -> usize {
        self.shelf.len()
    }

    /// Host bytes of the parked sequences, without the host blocks of a handed-over one
    /// ([`Session::parked_host_bytes`]).
    pub fn parked_bytes(&self) -> u64 {
        self.shelf.iter().map(Shelved::bytes).sum()
    }

    /// Bytes of the host blocks that handed-over sequences hold (TODO T5).
    pub fn parked_host_bytes(&self) -> u64 {
        self.shelf.iter().map(|s| s.p.host_bytes()).sum()
    }
}

/// [`Decoder::checkpoint`] with the bookkeeping; a checkpoint that finds no host memory is skipped.
/// When the slots are full, the checkpoint whose loss joins the two smallest neighbouring gaps makes
/// room — but never one in `keep` (the end of this request's prompt, the most likely place for the next
/// request to resume, and since DC9 the ends of the two prompts before and the end of the system
/// message) and never the newest.
pub(super) fn checkpoint(
    dec: &mut Decoder,
    st: &mut Stats,
    len: usize,
    mtp_tok: Option<u32>,
    keep: &[usize],
) -> Result<()> {
    let l = dec.checkpoints();
    let mut replace = None;
    if l.len() >= CKPT_SLOTS && !l.contains(&(len as u32)) {
        replace = shelf::checkpoint_victim(&l, |p| keep.contains(&(p as usize))).map(|i| l[i]);
    }
    allow_host_refusal(take_checkpoint(dec, st, len, mtp_tok, replace))?;
    Ok(())
}

fn take_checkpoint(
    dec: &mut Decoder,
    st: &mut Stats,
    len: usize,
    mtp_tok: Option<u32>,
    replace: Option<u32>,
) -> Result<()> {
    let t = Instant::now();
    let t0 = crate::decode::trace::mono();
    let held = dec.checkpoints().len();
    if let Some(l) = replace {
        dec.checkpoint_drop(l);
    }
    dec.checkpoint(len as u32, mtp_tok)?;
    st.ckpts += 1;
    st.ckpt_s += t.elapsed().as_secs_f64();
    if crate::decode::trace::on() {
        let ms = 1e3 * t.elapsed().as_secs_f64();
        crate::decode::trace::emit("ckpt", t0, &format!("len={len} held={held}"), ms);
    }
    Ok(())
}

#[cfg(test)]
mod tests;
