//! One prompt feed + generation pass (item 2's unit): reset, cache resume, the prompt, then
//! rounds (or steps) streamed to the sink. [`super::gen_one`] runs it once per request — twice
//! when a think budget ran out, the second pass resuming from the first pass's snapshot.

use super::super::Shop;
use crate::budget::Track;
use crate::mini_worker::job::{deliver, set_hist};
use crate::tower::Rows;
use crate::worker::{Failure, ImageInput, Sink};
use engine::sample::{Mt19937, SampleParams};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

/// A gpu error: stop the pass with it — the caller owns the sink and answers the job.
macro_rules! gpu_stop {
    ($e:expr) => {
        match $e {
            Ok(v) => v,
            Err(e) => return Err(crate::engine_worker::failure(e)),
        }
    };
}

/// What one pass produced and cost; the two passes of a budgeted generation compose these.
pub(super) struct PassOut {
    /// Tokens the engine produced (the sink saw the delivered prefix).
    pub generated: Vec<u32>,
    /// Cells the prefix cache restored (0 = cold).
    pub cache_n: u32,
    /// The common prefix the resume was planned for (`prefix_n` in the stats).
    pub prefix_n: u32,
    pub prompt_s: f64,
    pub predicted_s: f64,
    pub round_ms: Vec<f32>,
    /// One entry per spec round (item 3's round log); the two passes concatenate them.
    pub rounds: Vec<crate::rounds::MiniRound>,
    pub eog_hit: bool,
    pub sink_stopped: bool,
    pub first_s: f64,
}

/// One prompt feed + generation pass, streamed to the sink under `track` (`None` = no think
/// budget). `Err` = the engine cannot go on; the job is answered here either way.
#[allow(clippy::too_many_arguments)]
pub(super) fn run(
    shop: &mut Shop<'_, '_>,
    prompt: &[u32],
    images: &[ImageInput],
    rows: &[Rows],
    max_tokens: usize,
    t_req: Instant,
    params: &mut SampleParams,
    rng: &mut Mt19937,
    track: &mut Option<Track>,
    think: &mut Vec<u32>,
    sink: &mut Box<dyn Sink>,
    cancel: &AtomicBool,
) -> Result<PassOut, Failure> {
    // a fresh sequence: the M-RoPE table back to the text identity, the caches empty
    gpu_stop!(shop.driver.reset());
    // the prefix cache (phase 8, item 8): a text-only request resumes from the last conversation's
    // snapshot — the cells it already decoded are not fed again (research/01 §15). The second pass
    // of a budgeted generation plans against the FIRST pass's snapshot, so its re-feed is a few
    // tokens, not the whole prompt
    let resume = if images.is_empty() {
        shop.cache.plan(prompt)
    } else {
        None
    };
    let mut hist: Vec<u32> = Vec::with_capacity(prompt.len());
    let cache_n = match resume.as_ref() {
        Some(r) => {
            let b = gpu_stop!(shop.cache.restore(shop.g, &mut shop.driver, r));
            // the cold run drew one uniform per prompt step and seeded the penalty history with
            // every prompt token; skip the same draws so both streams stay aligned
            for _ in 0..b {
                rng.uniform();
            }
            hist.extend_from_slice(&prompt[..b as usize]);
            b
        }
        None => 0,
    };
    let fresh = |params: &mut SampleParams, rng: &mut Mt19937, hist: &[u32]| {
        params.rnd = rng.uniform();
        set_hist(params, hist);
    };
    // the prompt, token by token; at an image's `at` the canvas cells go in as one chunk
    let t_prompt = Instant::now();
    let mut cell = cache_n;
    let mut first: Option<u32> = None;
    let mut ii = 0usize;
    let mut i = cache_n as usize;
    while i < prompt.len() {
        if ii < images.len() && images[ii].at == i {
            let im = &images[ii];
            let (rows_im, pos3, cell_count, next_pos) = match (&im.px, &im.canvas_pos) {
                (
                    crate::worker::ImagePixels::Canvas { plan, cfg, .. },
                    Some(pos),
                ) => {
                    let n = plan.prompt_cells(cfg);
                    // pos_0 is the chunk's spatial origin (the tiles' shared t slot); text resumes
                    // at pos_0 + the positions the chunk consumes
                    (
                        rows[ii].as_slice(),
                        pos.as_slice(),
                        n,
                        pos[0][0] + plan.prompt_positions() as u32,
                    )
                }
                // gen_one rejects grid images before the first pass; this keeps the match total
                // (the caller answers the job with the error)
                _ => {
                    return Err(Failure::Internal(
                        "a grid image reached the MiniCPM worker".into(),
                    ))
                }
            };
            fresh(&mut *params, &mut *rng, &hist);
            gpu_stop!(
                shop.driver.prompt_cells(i as u32, rows_im, pos3, next_pos, &params)
            );
            cell = (i + cell_count) as u32;
            // the chunk is closed by </image>, a real token at the cell after the last one
            hist.push(vision::VISION_END);
            fresh(&mut *params, &mut *rng, &hist);
            let out = gpu_stop!(shop.driver.prompt_step(vision::VISION_END, cell, &params));
            cell += 1;
            first = Some(out.token);
            i += cell_count + 1;
            ii += 1;
            continue;
        }
        let tok = prompt[i];
        // the token is in context before its step's sample is penalised (as in llama-server)
        hist.push(tok);
        fresh(&mut *params, &mut *rng, &hist);
        let out = gpu_stop!(shop.driver.prompt_step(tok, cell, &params));
        cell += 1;
        first = Some(out.token);
        i += 1;
    }
    let prompt_s = t_prompt.elapsed().as_secs_f64();
    // the generation: the last prompt step's sample is the first generated token
    let mut sink_stopped = false;
    let mut generated: Vec<u32> = Vec::new();
    let mut sent = 0usize;
    let mut round_ms: Vec<f32> = Vec::new();
    let mut log: Vec<crate::rounds::MiniRound> = Vec::new();
    let mut eog_hit = false;
    let mut first_s = 0.0f64;
    if let Some(t) = first {
        if shop.stop.contains(&t) {
            eog_hit = true;
        } else {
            generated.push(t);
            first_s = t_req.elapsed().as_secs_f64();
            if !deliver(sink, track, think, &mut sink_stopped, &shop.hud, &[t]) {
                sink_stopped = true;
            }
            sent = generated.len();
        }
    }
    // the prompt boundary slot (text-only): the GDN states of the whole prompt, pending until the
    // generation's slot commits the cache (a request that fails from here leaves the old cache).
    // After the first token's delivery — the snapshot is host-side work on an unchanged state
    // (no step has run since the prompt), and the cold path's TTFT must not pay for it
    if images.is_empty() {
        gpu_stop!(shop.cache.save_a(shop.g, &shop.driver, cell));
    }
    // the generation clock starts after the snapshot: decode time measures the generation loop
    // (the baseline's semantics — cache bookkeeping is not model throughput, and on a 7-token
    // reply its 7.5 ms DMA was the whole difference between 291 and 220 tok/s), while the ttft
    // (`first_s`, taken at the delivery) and the wall time still carry the stall
    let t_gen = Instant::now();
    while generated.len() < max_tokens
        && !sink_stopped
        && !eog_hit
        && !cancel.load(Ordering::Relaxed)
    {
        let anchor = *generated.last().unwrap();
        fresh(&mut *params, &mut *rng, &hist);
        // the round log's drafted/accepted are the stats deltas: the drafter's `proposals` is
        // always a BLOCK-wide vector with only the first `cols - 1` filled, so its length is no
        // measure of what the window verified — the deltas are exactly the bench's draft_n
        let (d0, a0) = shop.driver.draft_counts();
        if let Some(round) = gpu_stop!(shop.driver.round(anchor, cell, &params, cell)) {
            let (d1, a1) = shop.driver.draft_counts();
            round_ms.push(round.round_s as f32 * 1e3);
            // `pos` is the cell the window started at; `accepted` the confirmed drafts (the
            // correcting/bonus column is not a confirmation); `match_k` the confirmed prefix
            log.push(crate::rounds::MiniRound {
                pos: cell,
                drafted: d1.saturating_sub(d0) as u32,
                accepted: a1.saturating_sub(a0) as u32,
                match_k: round.confirmed as u32,
                draft_ms: round.draft_s as f32 * 1e3,
                verify_ms: round.window_s as f32 * 1e3,
                round_ms: round.round_s as f32 * 1e3,
            });
            cell += round.taken.len() as u32;
            for &t in &round.taken {
                if shop.stop.contains(&t) {
                    eog_hit = true;
                    break;
                }
                generated.push(t);
                hist.push(t);
            }
        } else {
            let out = gpu_stop!(shop.driver.step(anchor, cell, &params));
            cell += 1;
            if shop.stop.contains(&out.token) {
                eog_hit = true;
            } else {
                generated.push(out.token);
                hist.push(out.token);
            }
        }
        if !eog_hit && generated.len() > sent {
            if first_s == 0.0 {
                first_s = t_req.elapsed().as_secs_f64();
            }
            if !deliver(
                sink,
                track,
                think,
                &mut sink_stopped,
                &shop.hud,
                &generated[sent..],
            ) {
                sink_stopped = true;
            }
            sent = generated.len();
        }
    }
    let predicted_s = t_gen.elapsed().as_secs_f64();
    // the generation boundary slot (text-only): commit the pending window columns, then snapshot
    // the whole conversation. The token list is exactly what the engine consumed — `cell` of them:
    // the prompt plus the generated tokens minus a last one that is only a window's pending
    // anchor (a full round leaves its bonus token sampled but not yet committed)
    if images.is_empty() {
        gpu_stop!(shop.driver.flush());
        let mut cached: Vec<u32> = Vec::with_capacity(cell as usize);
        cached.extend_from_slice(prompt);
        cached.extend_from_slice(&generated);
        if cached.len() > cell as usize {
            cached.truncate(cell as usize);
        }
        if cached.len() == cell as usize {
            gpu_stop!(shop.cache.save_b(shop.g, &shop.driver, &cached, cell));
        }
    }
    Ok(PassOut {
        generated,
        cache_n,
        prefix_n: resume.map_or(0, |r| r.lcp),
        prompt_s,
        predicted_s,
        round_ms,
        rounds: log,
        eog_hit,
        sink_stopped,
        first_s,
    })
}