//! `thinking_budget_tokens` (llama-server compatible): at most so many tokens inside the think block.
//!
//! The prompt leaves the model inside the reasoning (it ends in `<think>`), so the tokens produced
//! first are the thinking. Once the budget is used up and the model has not emitted `</think>`
//! itself, the generation stops there, the tokens of "\n</think>\n\n" are forced (`</think>` as the
//! special token) and the answer continues from them. A model that closes the block by itself first
//! changes nothing; an absent, null or negative budget changes nothing either.
//!
//! This module is the pure part: counting the thinking tokens, cutting a callback slice at the
//! budget and finding `</think>` in it — and the two runs that use it ([`run`]).

use crate::worker::Sink;
use engine::spec;
use gpu::Result;
use std::sync::atomic::{AtomicBool, Ordering};

/// `thinking_budget_tokens` from the request: absent, null or negative = unlimited; a non-integer
/// is an error.
pub fn parse(v: Option<&serde_json::Value>) -> std::result::Result<Option<usize>, &'static str> {
    match v {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(v) => v
            .as_i64()
            .map(|n| (n >= 0).then_some(n as usize))
            .ok_or("\"thinking_budget_tokens\" must be an integer"),
    }
}

/// One budget of a request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Budget {
    /// Tokens allowed inside the think block (0 = none).
    pub n: usize,
    /// The id of the `</think>` token.
    pub end_id: u32,
    /// A tool call also ends reasoning when the response parser accepts tools.
    pub tool_id: Option<u32>,
    /// The tokens that end the block: "\n</think>\n\n".
    pub forced: Vec<u32>,
}

/// What a callback slice means for the budget.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Step {
    /// The model closed the think block in this slice (at `at`): the budget no longer applies.
    Closed { at: usize },
    /// More thinking; `keep` of the slice is inside the budget, the rest is not.
    Think { keep: usize },
    /// The budget is used up: `keep` tokens of the slice are the last ones inside it.
    Spent { keep: usize },
}

/// The state of a budget over the produced tokens.
pub struct Track {
    b: Budget,
    /// Thinking tokens produced so far (inside the budget).
    pub n: usize,
    /// The model emitted `</think>` (or the budget was reached).
    pub done: bool,
    /// The budget was reached before `</think>`: the block must be forced shut.
    pub spent: bool,
}

impl Track {
    pub fn new(b: Budget) -> Track {
        Track {
            b,
            n: 0,
            done: false,
            spent: false,
        }
    }

    /// [`Track::push`] as the callback needs it: how many tokens of the slice to keep and whether
    /// the generation stops after them.
    pub fn step(&mut self, toks: &[u32]) -> (usize, bool) {
        match self.push(toks) {
            // what follows `</think>` in the slice is the answer (often `<tool_call>`): keep it
            Step::Closed { .. } => (toks.len(), false),
            Step::Think { keep } => (keep, false),
            Step::Spent { keep } => (keep, true),
        }
    }

    /// Takes the next callback slice (1 … `depth` + 1 tokens). A `</think>` at or after the budget
    /// position is not thinking: the slice is cut before it.
    pub fn push(&mut self, toks: &[u32]) -> Step {
        if self.done {
            return Step::Think { keep: toks.len() };
        }
        let room = self.b.n - self.n;
        if let Some(i) = toks
            .iter()
            .position(|&t| t == self.b.end_id || Some(t) == self.b.tool_id)
            && i < room
        {
            self.n += i + 1;
            self.done = true;
            return Step::Closed { at: i };
        }
        if toks.len() <= room {
            self.n += toks.len();
            if self.n == self.b.n {
                self.done = true;
                self.spent = true;
                Step::Spent { keep: toks.len() }
            } else {
                Step::Think { keep: toks.len() }
            }
        } else {
            self.n += room;
            self.done = true;
            self.spent = true;
            Step::Spent { keep: room }
        }
    }
}

/// A generation with `thinking_budget_tokens`: the thinking stops after `b.n` tokens and the answer
/// continues from the forced tokens (a second run, which resumes from the sequence the first one
/// left). `run` produces up to `n` tokens of `prompt`, sending them to its callback (`false` stops
/// it).
pub fn run(
    prompt: &[u32],
    b: &Budget,
    max_tokens: usize,
    cancel: &AtomicBool,
    sink: &mut dyn Sink,
    mut run: impl FnMut(&[u32], usize, &mut dyn FnMut(&[u32]) -> bool) -> Result<spec::Generated>,
) -> Result<spec::Generated> {
    let mut track = Track::new(b.clone());
    let mut think = Vec::new();
    // the engine calls a run stopped by its callback "cancelled", so remember who stopped it
    let mut sink_stopped = false;
    let mut g = run(prompt, max_tokens, &mut |t| {
        let (k, stop) = track.step(t);
        think.extend_from_slice(&t[..k]);
        sink_stopped = !sink.tokens(&t[..k]);
        !sink_stopped && !stop
    })?;
    // Account for exactly the tokens passed to the sink. A speculative round can
    // overshoot the budget, and the forced close is not generated by either run.
    if track.spent {
        g.tokens.truncate(think.len());
    }
    let sent = think.len() + b.forced.len();
    if !track.spent || sink_stopped || sent >= max_tokens || cancel.load(Ordering::Relaxed) {
        return Ok(g);
    }
    g.tokens.extend_from_slice(&b.forced);
    if !sink.tokens(&b.forced) {
        return Ok(g);
    }
    let mut prompt = prompt.to_vec();
    prompt.extend_from_slice(&think);
    prompt.extend_from_slice(&b.forced);
    let second = run(&prompt, max_tokens - sent, &mut |t| sink.tokens(t))?;
    Ok(merge(g, second))
}

/// The result of a budgeted generation from its two runs: prompt and cache are the first run's,
/// the generated tokens and the times are both runs'.
pub(crate) fn merge(mut g: spec::Generated, second: spec::Generated) -> spec::Generated {
    let (s, mut t) = (&mut g.stats, second.stats);
    s.gen_s += t.gen_s;
    s.rounds += t.rounds;
    s.plain_steps += t.plain_steps;
    s.drafted += t.drafted;
    s.accepted += t.accepted;
    s.short_miss += t.short_miss;
    s.suffix_rounds += t.suffix_rounds;
    s.suffix_accepted += t.suffix_accepted;
    // the second run resumes from the first one's sequence: its checkpoints and prefill count too
    s.append_cache(&mut t);
    s.prompt_s += t.prompt_s;
    s.pre_resume_s += t.pre_resume_s;
    s.pre_short_s += t.pre_short_s;
    s.pre_join_s += t.pre_join_s;
    s.round_s.extend(t.round_s);
    s.log.extend(t.log);
    g.tokens.extend(second.tokens);
    g.eog = second.eog;
    g.cancelled = second.cancelled;
    g
}

#[cfg(test)]
mod tests;
