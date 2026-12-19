//! One generation: reset, the tower's rows, the prompt, then rounds (or steps) streamed to the
//! sink (the pass itself lives in [`pass`]). Penalties live here — the engine takes the
//! [`SampleParams`] as given. A spent think budget runs two passes (item 2): the first cuts at
//! the think block, the second continues from the forced close, resuming from the first pass's
//! cache snapshot.

use super::Shop;
use crate::budget::Track;
use crate::worker::{Failure, GenStats, Job, Sink};
use engine::sample::{Mt19937, SampleParams, MAX_HIST};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Instant;

/// The tokens the penalties see, newest last, into `params` (any order the kernel accepts).
pub(super) fn set_hist(params: &mut SampleParams, hist: &[u32]) {
    let k = hist.len().min(params.n_hist as usize);
    params.n_hist = k as u32;
    params.hist = [0; MAX_HIST];
    for (idx, t) in params.hist.iter_mut().enumerate().take(k) {
        *t = hist[hist.len() - k + idx];
    }
}

/// Streams `toks` to the sink under the think budget; `false` = the generation must stop.
pub(super) fn deliver(
    sink: &mut Box<dyn Sink>,
    track: &mut Option<Track>,
    think: &mut Vec<u32>,
    stopped: &mut bool,
    hud: &Option<Arc<std::sync::Mutex<crate::hud::HudState>>>,
    toks: &[u32],
) -> bool {
    crate::hud::update(hud, |s| {
        s.phase = crate::hud::Phase::Decode;
        s.req_tokens += toks.len() as u64;
        s.predicted_total += toks.len() as u64;
    });
    match track.as_mut() {
        Some(tr) => {
            let (k, stop) = tr.step(toks);
            think.extend_from_slice(&toks[..k]);
            *stopped = !sink.tokens(&toks[..k]);
            !*stopped && !stop
        }
        None => sink.tokens(toks),
    }
}

/// A failed pass: answer the job with it (the sink is owned here — [`pass`] borrows it) and stop
/// the worker.
macro_rules! pass_stop {
    ($e:expr, $sink:expr) => {
        match $e {
            Ok(v) => v,
            Err(f) => {
                $sink.finish(Err(f.clone()));
                return Err(f);
            }
        }
    };
}

// the pass module follows the macro on purpose: `gpu_stop!` is in its textual scope
mod pass;

/// The think budget's second-pass gate (item 2, mirroring [`crate::budget::run`]): force the close
/// and continue only when the budget ran out, the sink still takes tokens, the forced tokens fit
/// under `max_tokens` and the job is not cancelled.
fn budget_forces(
    spent: bool,
    sink_stopped: bool,
    sent: usize,
    max_tokens: usize,
    cancelled: bool,
) -> bool {
    spent && !sink_stopped && sent < max_tokens && !cancelled
}

/// The spent budget's cut (item 2): the generation ends at the think block and the forced close
/// joins it — what [`crate::budget::run`] does before its second run.
fn cut_to_think(generated: &mut Vec<u32>, think: &[u32], forced: &[u32]) {
    generated.truncate(think.len());
    generated.extend_from_slice(forced);
}

/// One generation: reset, the tower's rows, the prompt, then rounds (or steps) streamed to the
/// sink. A spent think budget gets a second pass (item 2): the forced close, then the answer
/// continues from the first pass's snapshot. `Err` = the engine cannot go on; the job is answered
/// here either way.
pub(super) fn gen_one(shop: &mut Shop<'_, '_>, job: Job) -> Result<(), Failure> {
    let Job {
        req,
        mut sink,
        cancel,
        queued,
    } = job;
    let t_req = Instant::now();
    let seed = req.seed.unwrap_or_else(|| {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.subsec_nanos() ^ d.as_secs() as u32)
    });
    let queue_s = (t_req.duration_since(queued).as_secs_f64() - shop.load_s).max(0.0);
    if req.prompt.len() + req.max_tokens > shop.ctx as usize {
        sink.finish(Err(Failure::Unavailable(format!(
            "prompt ({} tokens) + {} more exceed the {}-cell context",
            req.prompt.len(),
            req.max_tokens,
            shop.ctx
        ))));
        return Ok(());
    }
    if !req.images.is_empty() && shop.tower.is_none() {
        sink.finish(Err(Failure::Unavailable(
            "the engine runs without a vision tower".into(),
        )));
        return Ok(());
    }
    // the MiniCPM worker takes canvas images only; a grid image is answered, not fed
    if req.images.iter().any(|im| im.canvas_pos.is_none()) {
        sink.finish(Err(Failure::Internal(
            "a grid image reached the MiniCPM worker".into(),
        )));
        return Ok(());
    }
    let mut params = SampleParams {
        temp: req.sampling.temp,
        top_k: req.sampling.top_k,
        top_p: req.sampling.top_p,
        min_p: req.sampling.min_p,
        repeat: req.sampling.repeat,
        freq: req.sampling.freq,
        present: req.sampling.present,
        n_hist: req.sampling.last_n.min(MAX_HIST as u32),
        ..SampleParams::bench()
    };
    shop.driver.reset_stats();
    // the tower's rows first: a cache miss encodes, a hit is the cache
    let (rows, encoded, image_s) = match shop.tower.as_mut() {
        None => (Vec::new(), 0, 0.0),
        Some(t) => match t.rows(shop.g, None, &req.images, req.cache_prompt) {
            Ok(r) => r,
            Err(Failure::Unavailable(reason)) => {
                sink.finish(Err(Failure::Unavailable(reason)));
                return Ok(());
            }
            Err(e) => return Err(e),
        },
    };
    crate::hud::update(&shop.hud, |s| {
        s.phase = crate::hud::Phase::Prefill;
        s.error = None;
        s.req_max = req.max_tokens as u64;
        s.req_tokens = 0;
        s.req_prompt = req.prompt.len() as u64;
        s.prompt_total += req.prompt.len() as u64;
    });
    // pass one: the think budget tracks its delivery (item 2)
    let mut track = req.think_budget.clone().map(Track::new);
    let mut think: Vec<u32> = Vec::new();
    let mut rng = Mt19937::new(seed);
    let mut out = pass_stop!(
        pass::run(
            shop,
            &req.prompt,
            &req.images,
            &rows,
            req.max_tokens,
            t_req,
            &mut params,
            &mut rng,
            &mut track,
            &mut think,
            &mut sink,
            &cancel,
        ),
        sink
    );
    // the think budget (item 2, research/01 §21): the budget ran out before `</think>` — cut the
    // generation at the think block, deliver the forced close and continue from them. Text only:
    // an image request keeps the v1 cut. Pass two re-feeds prompt+think+forced as its prompt and
    // resumes from pass one's snapshot (the prefix cache), so the re-feed costs the few tokens
    // after the boundary; its RNG restarts at the request seed, aligned like any resumed request
    let mut extra_rounds: Vec<crate::rounds::MiniRound> = Vec::new();
    if let Some(b) = req.think_budget.as_ref() {
        let spent = track.as_ref().is_some_and(|t| t.spent);
        let sent = think.len() + b.forced.len();
        if budget_forces(
            spent,
            out.sink_stopped,
            sent,
            req.max_tokens,
            cancel.load(Ordering::Relaxed),
        ) && req.images.is_empty()
        {
            cut_to_think(&mut out.generated, &think, &b.forced);
            let mut prompt2 = Vec::with_capacity(req.prompt.len() + sent);
            prompt2.extend_from_slice(&req.prompt);
            prompt2.extend_from_slice(&think);
            prompt2.extend_from_slice(&b.forced);
            // the forced close reaches the sink now: pass two re-feeds it as prompt, which never
            // streams. A second pass without room for its re-feed is skipped (the block still
            // closes); the ctx admission above does not see the forced tokens
            let mut stopped = false;
            let feeds = deliver(
                &mut sink,
                &mut None,
                &mut Vec::new(),
                &mut stopped,
                &shop.hud,
                &b.forced,
            );
            let rest = req.max_tokens - sent;
            if feeds && !stopped && prompt2.len() + rest <= shop.ctx as usize {
                let mut rng2 = Mt19937::new(seed);
                let mut p2 = pass_stop!(
                    pass::run(
                        shop,
                        &prompt2,
                        &[],
                        &[],
                        rest,
                        t_req,
                        &mut params,
                        &mut rng2,
                        &mut None,
                        &mut Vec::new(),
                        &mut sink,
                        &cancel,
                    ),
                    sink
                );
                // the merge (budget::merge's shape): prompt and cache are the first pass's, the
                // tokens and the times are both passes'; ttft stays pass one's, eog is the answer's
                out.predicted_s += p2.predicted_s;
                out.prompt_s += p2.prompt_s;
                out.round_ms.extend(p2.round_ms);
                extra_rounds.append(&mut p2.rounds);
                out.generated.extend_from_slice(&p2.generated);
                out.eog_hit = p2.eog_hit;
            }
        }
    }
    // the round log (item 3): one JSON line per spec round, both passes' rounds in order
    if let Some(f) = shop.round_log.as_mut() {
        out.rounds.extend(extra_rounds);
        crate::rounds::write_minicpm_rounds(f, req.prompt.len(), seed, &out.rounds);
    }
    let (drafted, accepted) = shop.driver.draft_counts();
    let st = GenStats {
        prompt_n: req.prompt.len() - out.cache_n as usize,
        cache_n: out.cache_n as usize,
        prefix_n: out.prefix_n as usize,
        prompt_s: out.prompt_s,
        predicted_n: out.generated.len(),
        predicted_s: out.predicted_s,
        draft_n: drafted,
        draft_n_accepted: accepted,
        eog: out.eog_hit,
        load_s: shop.load_s,
        queue_s,
        first_s: out.first_s,
        total_s: t_req.elapsed().as_secs_f64(),
        round_ms: out.round_ms,
        image_n: req.images.len(),
        image_encoded: encoded,
        image_s,
        ..GenStats::default()
    };
    crate::hud::update(&shop.hud, |s| {
        s.phase = crate::hud::Phase::Idle;
        s.req_max = 0;
        s.req_tokens = 0;
        s.req_prompt = 0;
        s.requests_done += 1;
        s.last_request = Some(st.clone());
    });
    sink.finish(Ok(st));
    shop.load_s = 0.0;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::budget::Budget;

    fn budget() -> Budget {
        Budget {
            n: 8,
            end_id: 42,
            tool_id: None,
            forced: vec![10, 11, 12],
        }
    }

    #[test]
    fn a_spent_budget_forces_the_close() {
        // 9 thinking tokens against an 8-token budget: the slice is cut at the budget and the
        // generation stops — the second pass is allowed
        let mut tr = Track::new(budget());
        let (keep, stop) = tr.step(&[1, 2, 3, 4, 5, 6, 7, 8, 9]);
        assert_eq!(keep, 8);
        assert!(stop);
        assert!(tr.spent);
        assert!(budget_forces(tr.spent, false, 8, 100, false));
    }

    #[test]
    fn a_self_close_changes_nothing() {
        // `</think>` inside the budget: the block closed itself, no forcing
        let mut tr = Track::new(budget());
        let (keep, stop) = tr.step(&[1, 2, 42, 3]);
        assert_eq!(keep, 4);
        assert!(!stop);
        assert!(!tr.spent);
        assert!(!budget_forces(tr.spent, false, 4, 100, false));
    }

    #[test]
    fn exhaustion_skips_the_force() {
        // the forced close does not fit under max_tokens
        assert!(!budget_forces(true, false, 100, 100, false));
        assert!(!budget_forces(true, false, 101, 100, false));
    }

    #[test]
    fn a_stopped_sink_or_cancelled_job_never_forces() {
        assert!(!budget_forces(true, true, 8, 100, false));
        assert!(!budget_forces(true, false, 8, 100, true));
    }

    #[test]
    fn the_cut_keeps_the_think_block_then_the_close() {
        // a spent round overshoots the budget: the generation cuts to think.len() and the forced
        // close joins it (budget::run's shape)
        let mut generated = vec![1, 2, 3, 4, 5, 6];
        cut_to_think(&mut generated, &[1, 2, 3, 4], &[10, 11, 12]);
        assert_eq!(generated, vec![1, 2, 3, 4, 10, 11, 12]);
    }
}