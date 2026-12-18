//! The thread that owns the GPU: loads the model for the first request, serves the jobs on one decoder
//! and one [`Session`] (prefix reuse, checkpoints, parked sequences) — one at a time, or two side by
//! side with `--seqs 2` (`jobs.rs`) — and frees the card after `idle` without a request.
//!
//! After a GPU error the thread unloads and refuses every later request: a lost device usually means
//! an amdgpu reset, and the workload must not be repeated blindly from a desktop session.

use crate::hud;
use crate::tower::Tower;
use crate::worker::{Command, Failure, GenStats};
use engine::decode::Decoder;
use engine::spec::{self, Session};
use gpu::Gpu;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Receiver;
use std::time::Instant;

mod marks;
mod options;
pub use options::Options;
mod held;
mod jobs;
mod request;
mod run;

pub(crate) fn failure(e: gpu::Error) -> Failure {
    match e {
        gpu::Error::OutOfBudget { .. } => Failure::Unavailable(format!("cannot load: {e}")),
        e => Failure::Internal(e.to_string()),
    }
}

/// Also clear the health flag if the worker unwinds during generation.
pub(crate) struct Unload<'a>(pub &'a AtomicBool);

impl Drop for Unload<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Relaxed);
    }
}

/// Covers unexpected thread exit, including a panic outside a loaded session.
struct WorkerLifetime(Arc<AtomicBool>);

impl Drop for WorkerLifetime {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

/// Serves `rx` until every sender is gone. `eog` = the end-of-generation tokens, `special` = the
/// control tokens for the draft shortlist, `loaded` mirrors whether the model sits in VRAM.
pub fn run(
    rx: Receiver<Command>,
    w: Arc<model::Weights>,
    eog: Vec<u32>,
    special: Vec<u32>,
    opt: Options,
    loaded: Arc<AtomicBool>,
    stopped: Arc<AtomicBool>,
) {
    run_loop(&rx, opt.preload, stopped, opt.hud.clone(), |next| {
        let _unload = Unload(&loaded);
        serve(&rx, next, &w, &eog, &special, &opt, &loaded)
    });
}

pub(crate) fn run_loop(
    rx: &Receiver<Command>,
    preload: bool,
    stopped: Arc<AtomicBool>,
    hud: Option<Arc<std::sync::Mutex<crate::hud::HudState>>>,
    mut serve: impl FnMut(&mut Option<Command>) -> Result<(), Failure>,
) {
    let lifetime = WorkerLifetime(stopped);
    let mut broken: Option<String> = None;
    let mut attempt = |mut next| {
        let result = serve(&mut next);
        if matches!(result, Err(Failure::Internal(_))) {
            lifetime.0.store(true, Ordering::Release);
        }
        // Even a preloaded worker can hold a queued job behind a running
        // generation when that generation fails. Preserve the actual error.
        match (next, &result) {
            (Some(Command::Gen(j)), Err(e)) => j.sink.finish(Err(e.clone())),
            // The session has dropped its GPU resources and the health flag is clear.
            (Some(Command::Unload { done, .. }), Ok(())) => {
                let _ = done.send(());
            }
            _ => {}
        }
        result
    };
    if preload {
        // serves until the senders are gone or the card is freed (`idle`); later loads are lazy
        match attempt(None) {
            Ok(()) => {}
            Err(Failure::Internal(m)) => {
                eprintln!("engine: {m}");
                hud::update(&hud, |s| {
                    s.phase = hud::Phase::Error;
                    s.error = Some(m.clone());
                    s.requests_failed += 1;
                });
                broken = Some(m);
            }
            // the card is busy or short of memory: the first request tries again and answers 503
            Err(e) => eprintln!("engine: preload: {e:?}"),
        }
    }
    while let Ok(cmd) = rx.recv() {
        let job = match cmd {
            // the card is already free — an unload landed between sessions
            Command::Unload { done, .. } => {
                if broken.is_none() {
                    let _ = done.send(());
                }
                continue;
            }
            Command::Gen(job) => job,
        };
        if let Some(why) = &broken {
            job.sink.finish(Err(Failure::Unavailable(format!(
                "the engine stopped after a GPU error ({why}); check the kernel log and restart the server"
            ))));
            continue;
        }
        if job.cancel.load(Ordering::Relaxed) {
            job.sink.finish(Ok(GenStats::default()));
            continue;
        }
        if let Err(e) = attempt(Some(Command::Gen(job))) {
            eprintln!("engine: {e:?}");
            hud::update(&hud, |s| {
                s.phase = hud::Phase::Error;
                s.error = Some(match &e {
                    Failure::Internal(m) | Failure::Unavailable(m) => m.clone(),
                });
                s.requests_failed += 1;
            });
            if let Failure::Internal(m) = e {
                broken = Some(m);
            }
        }
    }
}

/// Loads, serves `next` and what follows, unloads. `Err` = a failure of the job still in `next`
/// (loading) — failures of a generation are reported to their job and returned as well.
fn serve(
    rx: &Receiver<Command>,
    next: &mut Option<Command>,
    w: &Arc<model::Weights>,
    eog: &[u32],
    special: &[u32],
    opt: &Options,
    loaded: &AtomicBool,
) -> Result<(), Failure> {
    let t_load = Instant::now();
    hud::update(&opt.hud, |s| s.phase = hud::Phase::Loading);
    let g = Gpu::new().map_err(failure)?;
    let (mut dw, _) =
        engine::weights::load_experts(&g, &w.model, opt.reserve, opt.host_expert_layers)
            .map_err(failure)?;
    if let Some(p) = &opt.lora {
        let am = model::gguf::Model::open(p).map_err(|e| {
            failure(gpu::Error::Missing(format!(
                "cannot open {}: {e}",
                p.display()
            )))
        })?;
        match engine::weights::load_adapter(&g, &am) {
            Ok(adw) => dw.merge(adw),
            Err(e) => {
                dw.free(&g);
                return Err(failure(e));
            }
        }
    }
    let mut dec = match Decoder::with_seqs(
        &g,
        &dw,
        opt.ctx,
        w.cfg.rms_eps,
        w.cfg.rope_freq_base as f32,
        false,
        opt.kv_q8,
        opt.hot,
        opt.vision.is_some(),
        opt.seqs,
    ) {
        Ok(d) => d,
        Err(e) => {
            dw.free(&g);
            return Err(failure(e));
        }
    };
    // Everything the decoder ever allocates on the device is allocated here, under the budget check:
    // the prefill scratch too, which otherwise comes with the first long prompt.
    let mut result = dec
        .set_host_cache_budget(opt.host_cache_budget)
        .map_err(failure);
    if result.is_ok() && opt.depth.drafts() > 0 && opt.shortlist > 0 {
        let ids = spec::shortlist_ids(special, opt.shortlist);
        result = dec
            .set_shortlist(&ids, spec::SHORTLIST_RING)
            .map_err(failure);
    }
    let _chunk = result.is_ok().then(|| dec.select_server_chunk());
    if result.is_ok() {
        result = dec.prefill_alloc().map_err(failure);
    }
    // the tower's scratch is the prefill scratch: after it exists
    let mut tower: Option<Tower> = None;
    if let (Ok(()), Some(v)) = (&result, &opt.vision) {
        match Tower::load(&g, Some(&dec), v) {
            Ok(t) => tower = Some(t),
            Err(e) => result = Err(e),
        }
    }
    let mut sess = Session::for_decoder(&dec);
    sess.set_park_budget(opt.park_budget);
    let mut load_s = t_load.elapsed().as_secs_f64();
    let waited = next.is_some();
    // TODO B6: a log that cannot be opened is reported, not fatal
    let mut round_log = opt.round_log.as_deref().and_then(crate::rounds::open);
    // While the model sits in VRAM the n-gram table stays in RAM: a row that memory pressure evicted
    // costs 0.4–1.0 ms per token (TODO L7). On its own thread: a cold table is 11.5 GB of reads.
    let mut pin = None;
    if result.is_ok() {
        opt.chunk.store(engine::decode::pf_max(), Ordering::Relaxed);
        loaded.store(true, Ordering::Release);
        eprintln!("engine: model loaded in {load_s:.2} s");
        if !waited {
            // loaded at start (`preload`): no request's `load_ms`
            load_s = 0.0;
        }
        // TODO B9: what the load allocated, per buffer class and heap, against the heap budgets —
        // and into the HUD's debug panel (TODO U1)
        let report: Vec<String> = dec.memory_report(&dw).lines();
        for l in &report {
            eprintln!("engine: {l}");
        }
        hud::update(&opt.hud, |s| {
            s.phase = hud::Phase::Idle;
            s.model_loaded = true;
            s.memory_report = Some(report.join("\n"));
            hud::event(s, format!("model loaded in {load_s:.2} s"));
        });
        let w = w.clone();
        let hud_pin = opt.hud.clone();
        pin = Some(std::thread::spawn(move || {
            let t = Instant::now();
            let bytes = w.model.files[w.ple_table.t.shard].mmap.len() as u64;
            if gpu::available_ram().is_some_and(|free| free < bytes.saturating_add(1 << 30)) {
                eprintln!(
                    "engine: n-gram table not locked (insufficient available RAM for the shard and 1 GiB reserve)"
                );
                return false;
            }
            let r = w.model.lock(&w.ple_table.t);
            let msg = match &r {
                Ok(()) => {
                    let secs = t.elapsed().as_secs_f64();
                    eprintln!("engine: n-gram table locked in RAM after {secs:.1} s");
                    format!("n-gram table locked in RAM after {secs:.1} s")
                }
                Err(e) => {
                    eprintln!(
                        "engine: n-gram table not locked ({e}); raise LimitMEMLOCK for this service"
                    );
                    format!("n-gram table not locked ({e})")
                }
            };
            hud::update(&hud_pin, |s| hud::event(s, msg));
            r.is_ok()
        }));
    }
    if result.is_ok() {
        // expert heat (TODO B5 companion): sample every 8th window, write the profile at shutdown
        if opt.expert_heat.is_some() && dec.set_expert_log(8).is_ok() {
            dec.set_expert_heat(true);
        }
        let mut shop = run::Shop {
            g: &g,
            w,
            eog,
            opt,
            dec: &mut dec,
            sess: &mut sess,
            tower: &mut tower,
            round_log: &mut round_log,
            load_s,
            promoted_last: [0; 2],
        };
        result = jobs::serve_jobs(&mut shop, rx, next, opt.idle);
    }
    if let Some(p) = opt.expert_heat.as_deref()
        && let Some(h) = dec.expert_heat()
    {
        crate::rounds::write_heat(p, &h);
        eprintln!(
            "engine: expert heat profile ({} sampled windows) written to {}",
            h.windows,
            p.display()
        );
    }
    sess.destroy(&mut dec);
    if let Some(t) = tower {
        t.destroy(&g);
    }
    dec.destroy();
    dw.free(&g);
    if pin.is_some_and(|h| h.join().unwrap_or(false)) {
        let _ = w.model.unlock(&w.ple_table.t);
    }
    // the card is free again; a failure of the last job is reported by `run` over this
    hud::update(&opt.hud, |s| {
        s.phase = hud::Phase::Idle;
        s.model_loaded = false;
        s.req_max = 0;
        s.req_tokens = 0;
        s.req_prompt = 0;
    });
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    #[test]
    fn only_a_fatal_load_stops_the_worker() {
        for fatal in [false, true] {
            let (tx, rx) = mpsc::channel();
            let stopped = Arc::new(AtomicBool::new(false));
            let flag = stopped.clone();
            let worker = std::thread::spawn(move || {
                run_loop(&rx, true, flag, None, |_| {
                    Err(if fatal {
                        Failure::Internal("device lost".into())
                    } else {
                        Failure::Unavailable("insufficient free VRAM".into())
                    })
                });
            });
            // An unload synchronizes with the preload attempt while the worker is still alive.
            let (done, released) = tokio::sync::oneshot::channel();
            let permits = Arc::new(tokio::sync::Semaphore::new(1));
            tx.send(Command::Unload {
                done,
                _slot: Arc::new(permits.try_acquire_owned().unwrap()),
            })
            .unwrap();
            assert_eq!(released.blocking_recv().is_err(), fatal);
            assert_eq!(stopped.load(Ordering::Acquire), fatal);
            drop(tx);
            worker.join().unwrap();
            assert!(stopped.load(Ordering::Acquire));
        }
    }
}
