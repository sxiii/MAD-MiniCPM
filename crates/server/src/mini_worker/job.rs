//! One generation: reset, the tower's rows, the prompt, then rounds (or steps) streamed to the
//! sink. Penalties and the think budget live here — the engine takes the [`SampleParams`] as given.

use super::Shop;
use crate::budget::Track;
use crate::worker::{Failure, GenStats, ImagePixels, Job, Sink};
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
        // v1: the budget ends the generation here — the forced close of a second generation
        // (the Qwen4 worker's `stage_done`) is not wired yet
        Some(tr) => {
            let (k, stop) = tr.step(toks);
            think.extend_from_slice(&toks[..k]);
            *stopped = !sink.tokens(&toks[..k]);
            !*stopped && !stop
        }
        None => sink.tokens(toks),
    }
}

/// A gpu error: answer the job with it and stop the worker.
macro_rules! gpu_stop {
    ($e:expr, $sink:expr) => {
        match $e {
            Ok(v) => v,
            Err(e) => {
                let f = crate::engine_worker::failure(e);
                $sink.finish(Err(f.clone()));
                return Err(f);
            }
        }
    };
}

/// One generation: reset, the tower's rows, the prompt, then rounds (or steps) streamed to the
/// sink. `Err` = the engine cannot go on; the job is answered here either way.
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
    let mut rng = Mt19937::new(seed);
    // the recent-token history the penalties see (prompt + generation; the pad cells carry no
    // token of interest and stay out)
    let mut hist: Vec<u32> = Vec::with_capacity(req.prompt.len());
    let fresh = |params: &mut SampleParams, rng: &mut Mt19937, hist: &[u32]| {
        params.rnd = rng.uniform();
        set_hist(params, hist);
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
    // a fresh sequence: the M-RoPE table back to the text identity, the caches empty
    gpu_stop!(shop.driver.reset(), sink);
    // the prefix cache (phase 8, item 8): a text-only request resumes from the last conversation's
    // snapshot — the cells it already decoded are not fed again (research/01 §15)
    let resume = if req.images.is_empty() {
        shop.cache.plan(&req.prompt)
    } else {
        None
    };
    let cache_n = match resume.as_ref() {
        Some(r) => {
            let b = gpu_stop!(shop.cache.restore(shop.g, &mut shop.driver, r), sink);
            // the cold run drew one uniform per prompt step and seeded the penalty history with
            // every prompt token; skip the same draws so both streams stay aligned
            for _ in 0..b {
                rng.uniform();
            }
            hist.extend_from_slice(&req.prompt[..b as usize]);
            b
        }
        None => 0,
    };
    crate::hud::update(&shop.hud, |s| {
        s.phase = crate::hud::Phase::Prefill;
        s.error = None;
        s.req_max = req.max_tokens as u64;
        s.req_tokens = 0;
        s.req_prompt = req.prompt.len() as u64;
        s.prompt_total += req.prompt.len() as u64;
    });
    // the prompt, token by token; at an image's `at` the canvas cells go in as one chunk
    let t_prompt = Instant::now();
    let mut cell = cache_n;
    let mut first: Option<u32> = None;
    let mut ii = 0usize;
    let mut i = cache_n as usize;
    while i < req.prompt.len() {
        if ii < req.images.len() && req.images[ii].at == i {
            let im = &req.images[ii];
            let (rows_im, pos3, cell_count, next_pos) = match (&im.px, &im.canvas_pos) {
                (
                    ImagePixels::Canvas { plan, cfg, .. },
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
                _ => {
                    let f = Failure::Internal("a grid image reached the MiniCPM worker".into());
                    sink.finish(Err(f));
                    return Ok(());
                }
            };
            fresh(&mut params, &mut rng, &hist);
            gpu_stop!(
                shop.driver.prompt_cells(i as u32, rows_im, pos3, next_pos, &params),
                sink
            );
            cell = (i + cell_count) as u32;
            // the chunk is closed by </image>, a real token at the cell after the last one
            hist.push(vision::VISION_END);
            fresh(&mut params, &mut rng, &hist);
            let out = gpu_stop!(
                shop.driver.prompt_step(vision::VISION_END, cell, &params),
                sink
            );
            cell += 1;
            first = Some(out.token);
            i += cell_count + 1;
            ii += 1;
            continue;
        }
        let tok = req.prompt[i];
        // the token is in context before its step's sample is penalised (as in llama-server)
        hist.push(tok);
        fresh(&mut params, &mut rng, &hist);
        let out = gpu_stop!(shop.driver.prompt_step(tok, cell, &params), sink);
        cell += 1;
        first = Some(out.token);
        i += 1;
    }
    let prompt_s = t_prompt.elapsed().as_secs_f64();
    // the generation: the last prompt step's sample is the first generated token
    let mut track = req.think_budget.clone().map(Track::new);
    let mut think: Vec<u32> = Vec::new();
    let mut sink_stopped = false;
    let mut generated: Vec<u32> = Vec::new();
    let mut sent = 0usize;
    let mut round_ms: Vec<f32> = Vec::new();
    let mut eog_hit = false;
    let mut first_s = 0.0f64;
    if let Some(t) = first {
        if shop.stop.contains(&t) {
            eog_hit = true;
        } else {
            generated.push(t);
            first_s = t_req.elapsed().as_secs_f64();
            if !deliver(&mut sink, &mut track, &mut think, &mut sink_stopped, &shop.hud, &[t]) {
                sink_stopped = true;
            }
            sent = generated.len();
        }
    }
    // the prompt boundary slot (text-only): the GDN states of the whole prompt, pending until the
    // generation's slot commits the cache (a request that fails from here leaves the old cache).
    // After the first token's delivery — the snapshot is host-side work on an unchanged state
    // (no step has run since the prompt), and the cold path's TTFT must not pay for it
    if req.images.is_empty() {
        gpu_stop!(shop.cache.save_a(shop.g, &shop.driver, cell), sink);
    }
    // the generation clock starts after the snapshot: decode time measures the generation loop
    // (the baseline's semantics — cache bookkeeping is not model throughput, and on a 7-token
    // reply its 7.5 ms DMA was the whole difference between 291 and 220 tok/s), while the ttft
    // (`first_s`, taken at the delivery) and the wall time still carry the stall
    let t_gen = Instant::now();
    while generated.len() < req.max_tokens && !sink_stopped && !eog_hit && !cancel.load(Ordering::Relaxed)
    {
        let anchor = *generated.last().unwrap();
        fresh(&mut params, &mut rng, &hist);
        if let Some(round) = gpu_stop!(shop.driver.round(anchor, cell, &params, cell), sink) {
            round_ms.push(round.round_s as f32 * 1e3);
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
            let out = gpu_stop!(shop.driver.step(anchor, cell, &params), sink);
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
                &mut sink,
                &mut track,
                &mut think,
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
    let total_s = t_req.elapsed().as_secs_f64();
    // the generation boundary slot (text-only): commit the pending window columns, then snapshot
    // the whole conversation. The token list is exactly what the engine consumed — `cell` of them:
    // the prompt plus the generated tokens minus a last one that is only a window's pending
    // anchor (a full round leaves its bonus token sampled but not yet committed)
    if req.images.is_empty() {
        gpu_stop!(shop.driver.flush(), sink);
        let mut cached: Vec<u32> = Vec::with_capacity(cell as usize);
        cached.extend_from_slice(&req.prompt);
        cached.extend_from_slice(&generated);
        if cached.len() > cell as usize {
            cached.truncate(cell as usize);
        }
        if cached.len() == cell as usize {
            gpu_stop!(shop.cache.save_b(shop.g, &shop.driver, &cached, cell), sink);
        }
    }
    let (drafted, accepted) = shop.driver.draft_counts();
    let st = GenStats {
        prompt_n: req.prompt.len() - cache_n as usize,
        cache_n: cache_n as usize,
        prefix_n: resume.as_ref().map_or(0, |r| r.lcp as usize),
        prompt_s,
        predicted_n: generated.len(),
        predicted_s,
        draft_n: drafted,
        draft_n_accepted: accepted,
        eog: eog_hit,
        load_s: shop.load_s,
        queue_s,
        first_s,
        total_s,
        round_ms,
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

