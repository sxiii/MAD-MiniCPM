//! Batched generation (phase 8, item 9): the requests that arrived together are generated
//! together — prompts one at a time on slot 0 with a state migration per sequence, then one
//! interleaved forward per round for all of them (research/01 §18).

use super::job::{deliver, set_hist};
use super::Shop;
use crate::budget::Track;
use crate::worker::{Failure, GenStats, Job, Sink};
use engine::sample::{Mt19937, SampleParams, MAX_HIST};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

// ---- batched generation (phase 8, item 9) ----

/// One sequence of a [`gen_batch`]: everything the single-request path keeps per request, minus
/// the cache (the batch path does not snapshot) and the speculation (a batched round is one
/// plain column per sequence).
struct BatchJob {
    prompt: Vec<u32>,
    max_tokens: usize,
    sink: Option<Box<dyn Sink>>,
    cancel: Arc<AtomicBool>,
    queued: Instant,
    t_req: Instant,
    params: SampleParams,
    rng: Mt19937,
    /// the tokens the penalties see (prompt + generation)
    hist: Vec<u32>,
    track: Option<Track>,
    think: Vec<u32>,
    generated: Vec<u32>,
    sent: usize,
    /// cells written so far (the prompt plus the generated tokens fed as anchors)
    cell: u32,
    /// this slot's state has run a batched round (the next round commits its column)
    committed: bool,
    eog_hit: bool,
    sink_stopped: bool,
    prompt_s: f64,
    first_s: f64,
    round_ms: Vec<f32>,
}

/// The slot a batch job decodes on: jobs `0..k` take slots `1..k`, and the LAST job keeps slot 0
/// — the prompt scratch becomes its home, because its prompt was the last to run there and needs
/// no migration. That is how a batch fills all `seq_cap` slots without one more (§19 follow-up).
fn slot_of(j: usize, k: usize) -> usize {
    if j + 1 == k {
        0
    } else {
        j + 1
    }
}

/// The per-round sampler refresh: one uniform draw, the penalty history in.
fn fresh_batch(b: &mut BatchJob) {
    b.params.rnd = b.rng.uniform();
    set_hist(&mut b.params, &b.hist);
}

/// One generation batch: the requests that arrived together are generated together. The prompts
/// run one at a time on slot 0 — the scratch — and each finished prompt migrates to its slot
/// (the GDN states and the KV cells, one recorded pass); the decode rounds then interleave the
/// active sequences in ONE forward — the dense projections, the MoE and the head read the weights
/// once for the whole batch, which is the point (research/01 §14: the serialized aggregate was
/// below the single-stream median; §18). Jobs take slots `1..k` and the last one keeps slot 0 —
/// the prompt scratch becomes its home ([`slot_of`]) — so a batch fills all `seq_cap` slots.
/// Text-only, no speculation, no prefix
/// cache — [`gen_one`] keeps all three for the single-request path. `Err` = the engine cannot go
/// on; every unfinished job is answered here either way.
pub(super) fn gen_batch(shop: &mut Shop<'_, '_>, jobs: Vec<Job>) -> Result<(), Failure> {
    use engine::minicpm::WBatchStep;
    let mut bs: Vec<BatchJob> = Vec::with_capacity(jobs.len());
    // the same admission checks as gen_one's head; a rejected job answers itself and stays out
    for Job {
        mut req,
        sink,
        cancel,
        queued,
    } in jobs
    {
        if req.prompt.len() + req.max_tokens > shop.ctx as usize {
            sink.finish(Err(Failure::Unavailable(format!(
                "prompt ({} tokens) + {} more exceed the {}-cell context",
                req.prompt.len(),
                req.max_tokens,
                shop.ctx
            ))));
            continue;
        }
        let seed = req.seed.unwrap_or_else(|| {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.subsec_nanos() ^ d.as_secs() as u32)
        });
        bs.push(BatchJob {
            prompt: std::mem::take(&mut req.prompt),
            max_tokens: req.max_tokens,
            sink: Some(sink),
            cancel,
            queued,
            t_req: Instant::now(),
            params: SampleParams {
                temp: req.sampling.temp,
                top_k: req.sampling.top_k,
                top_p: req.sampling.top_p,
                min_p: req.sampling.min_p,
                repeat: req.sampling.repeat,
                freq: req.sampling.freq,
                present: req.sampling.present,
                n_hist: req.sampling.last_n.min(MAX_HIST as u32),
                ..SampleParams::bench()
            },
            rng: Mt19937::new(seed),
            hist: Vec::new(),
            track: req.think_budget.clone().map(Track::new),
            think: Vec::new(),
            generated: Vec::new(),
            sent: 0,
            cell: 0,
            committed: false,
            eog_hit: false,
            sink_stopped: false,
            prompt_s: 0.0,
            first_s: 0.0,
            round_ms: Vec::new(),
        });
    }
    if bs.is_empty() {
        return Ok(());
    }
    // a gpu error answers every unfinished job and stops the worker
    let fail_all = |bs: &mut Vec<BatchJob>, e: Failure| {
        for b in bs.iter_mut() {
            if let Some(sink) = b.sink.take() {
                sink.finish(Err(e.clone()));
            }
        }
    };
    let stop_gpu = |e: gpu::Error| -> Failure {
        crate::engine_worker::failure(e)
    };
    shop.driver.reset_stats();
    if let Err(e) = shop.driver.reset() {
        let f = stop_gpu(e);
        fail_all(&mut bs, f.clone());
        return Err(f);
    }
    // the prompt phase: one sequence at a time on slot 0, each migrated to its slot. Job 0 keeps
    // slot 0 (the batch's slot order is its arrival order).
    let k = bs.len();
    for j in 0..k {
        if j > 0 {
            // slot 0 is the prompt scratch: clear it for the next prompt (the migration above
            // already saved this job's state to its slot). The last job keeps slot 0 as its home
            if let Err(e) = shop.driver.zero_slot(0) {
                let f = stop_gpu(e);
                fail_all(&mut bs, f.clone());
                return Err(f);
            }
        }
        let b = &mut bs[j];
        crate::hud::update(&shop.hud, |s| {
            s.phase = crate::hud::Phase::Prefill;
            s.error = None;
            s.req_max = b.max_tokens as u64;
            s.req_tokens = 0;
            s.req_prompt = b.prompt.len() as u64;
            s.prompt_total += b.prompt.len() as u64;
        });
        let t_prompt = Instant::now();
        let mut first: Option<u32> = None;
        for i in 0..b.prompt.len() {
            let tok = b.prompt[i];
            b.hist.push(tok);
            fresh_batch(b);
            match shop.driver.prompt_step(tok, i as u32, &b.params) {
                Ok(out) => {
                    first = Some(out.token);
                }
                Err(e) => {
                    let f = stop_gpu(e);
                    fail_all(&mut bs, f.clone());
                    return Err(f);
                }
            }
        }
        b.prompt_s = t_prompt.elapsed().as_secs_f64();
        b.cell = b.prompt.len() as u32;
        // the last prompt step's sample is the first generated token
        if let Some(t) = first {
            if shop.stop.contains(&t) {
                b.eog_hit = true;
            } else {
                b.generated.push(t);
                b.hist.push(t);
                b.first_s = b.t_req.elapsed().as_secs_f64();
                b.sent = b.generated.len();
                let toks = &b.generated[b.sent - 1..];
                if !deliver(
                    b.sink.as_mut().unwrap(),
                    &mut b.track,
                    &mut b.think,
                    &mut b.sink_stopped,
                    &shop.hud,
                    toks,
                ) {
                    b.sink_stopped = true;
                }
            }
        }
        if j + 1 < k {
            if let Err(e) = shop.driver.copy_slot(0, (j + 1) as u32, b.cell) {
                let f = stop_gpu(e);
                fail_all(&mut bs, f.clone());
                return Err(f);
            }
        }
    }
    // the decode phase: one interleaved round per pass; every active slot decodes its anchor
    // token in the batch's column
    let t_batch = Instant::now();
    loop {
        let active: Vec<usize> = (0..bs.len())
            .filter(|&i| {
                let b = &bs[i];
                b.sink.is_some()
                    && b.generated.len() < b.max_tokens
                    && !b.sink_stopped
                    && !b.eog_hit
                    && !b.cancel.load(Ordering::Relaxed)
            })
            .collect();
        if active.is_empty() {
            break;
        }
        let t_round = Instant::now();
        let slots: Vec<usize> = active.iter().map(|&i| slot_of(i, k)).collect();
        let steps: Vec<WBatchStep> = active
            .iter()
            .map(|&i| {
                let b = &bs[i];
                WBatchStep {
                    tok: *b.generated.last().unwrap(),
                    pos: b.cell,
                    commit: if b.committed { 1 } else { 0 },
                    prm: &b.params,
                }
            })
            .collect();
        let outs = match shop.driver.wbatch(&slots, &steps) {
            Ok(o) => o,
            Err(e) => {
                let f = stop_gpu(e);
                fail_all(&mut bs, f.clone());
                return Err(f);
            }
        };
        let round_ms = t_round.elapsed().as_secs_f64() as f32 * 1e3;
        for (k, &i) in active.iter().enumerate() {
            let b = &mut bs[i];
            b.committed = true;
            b.cell += 1;
            b.round_ms.push(round_ms);
            let t = outs[k].token;
            if shop.stop.contains(&t) {
                b.eog_hit = true;
            } else {
                b.generated.push(t);
                b.hist.push(t);
            }
            if !b.eog_hit && b.generated.len() > b.sent {
                if b.first_s == 0.0 {
                    b.first_s = b.t_req.elapsed().as_secs_f64();
                }
                let toks = &b.generated[b.sent..];
                b.sent = b.generated.len();
                if !deliver(
                    b.sink.as_mut().unwrap(),
                    &mut b.track,
                    &mut b.think,
                    &mut b.sink_stopped,
                    &shop.hud,
                    toks,
                ) {
                    b.sink_stopped = true;
                }
            }
        }
    }
    // every job answers with its own stats; the decode clock is the batch's (all slots started
    // and end together), the queue and wall clocks are the job's own
    let predicted_s = t_batch.elapsed().as_secs_f64();
    let load_s = shop.load_s;
    for b in bs {
        let st = GenStats {
            prompt_n: b.prompt.len(),
            cache_n: 0,
            prefix_n: 0,
            prompt_s: b.prompt_s,
            predicted_n: b.generated.len(),
            predicted_s,
            draft_n: 0,
            draft_n_accepted: 0,
            eog: b.eog_hit,
            load_s,
            queue_s: (b.t_req.duration_since(b.queued).as_secs_f64() - load_s).max(0.0),
            first_s: b.first_s,
            total_s: b.t_req.elapsed().as_secs_f64(),
            round_ms: b.round_ms,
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
        if let Some(sink) = b.sink {
            sink.finish(Ok(st));
        }
    }
    shop.load_s = 0.0;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::slot_of;

    #[test]
    fn the_last_job_keeps_slot_zero() {
        // jobs 0..k take slots 1..k and the last one slot 0: a k-job batch fills exactly the
        // slots 0..k, distinct and within seq_cap = k (research §19 follow-up)
        for k in 1..=4 {
            let mut slots: Vec<usize> = (0..k).map(|j| slot_of(j, k)).collect();
            slots.sort_unstable();
            assert_eq!(slots, (0..k).collect::<Vec<_>>());
        }
        // the single-job batch decodes on slot 0
        assert_eq!(slot_of(0, 1), 0);
    }
}
