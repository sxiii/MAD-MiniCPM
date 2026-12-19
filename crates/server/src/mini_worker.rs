//! The MiniCPM engine thread (phase 7, research/01 §13): the same [`Command`]/[`Sink`] contract as
//! [`crate::engine_worker`], on a [`MiniCpmDecoder`] (or a [`MiniCpmSpec`] with the DSpark drafter),
//! with the canvas images through [`crate::tower`]. One sequence at a time, no session machinery:
//! every request resets the decoder and feeds its whole prompt.

mod driver;
mod job;
mod cache;
mod batch;

use cache::PrefixCache;
use driver::Driver;
use crate::tower::{Tower, VisionOptions};
use crate::worker::{Command, Failure, GenStats};
use engine::minicpm::MiniCpmDecoder;
use engine::minicpm_dspark::DsparkDrafter;
use engine::minicpm_spec::MiniCpmSpec;
use gpu::Gpu;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Receiver;
use std::time::{Duration, Instant};

/// How the MiniCPM worker is set up. The Qwen4 knobs (spec depth, suffix, shortlist, prefill,
/// kv format, park, seqs, host experts, LoRA, n-gram) have no meaning here and never reach it.
pub struct MiniOptions {
    /// Cells of the one sequence: at most [`engine::minicpm::MAX_CTX`].
    pub ctx: u32,
    /// Device heap that must stay free on top of the weights when they load.
    pub reserve: u64,
    /// Free the card after this long without a request (`None` = keep the model loaded).
    pub idle: Option<Duration>,
    /// Load at thread start instead of with the first request.
    pub preload: bool,
    /// The mmproj: the canvas tower. `None` = text only.
    pub vision: Option<VisionOptions>,
    /// The DSpark drafter GGUF; `None` = no speculation (one step per token).
    pub drafter: Option<PathBuf>,
    /// Sequence slots of a batched generation (item 9): requests that arrive together decode in
    /// one interleaved forward per round. 1 = the serialized single-request worker; at most
    /// [`engine::minicpm::WIN_COLS`], and a batch of N fills all N slots (the prompt scratch is
    /// slot 0 until the last job moves into it).
    pub batch: u32,
    /// The coalescing window (research/01 §20): after the first arrival of a batch, the drain
    /// waits this long per slot for the requests arriving together instead of taking only what
    /// is already in the queue. `None` = start at once.
    pub coalesce: Option<Duration>,
    /// The per-round log file (item 3): one JSON line per spec round, appended to. `None` = off.
    pub round_log: Option<PathBuf>,
    /// The control center's shared state; `None` = no HUD.
    pub hud: Option<Arc<std::sync::Mutex<crate::hud::HudState>>>,
}

/// Serves `rx` until every sender is gone. `eog` = the API's end-of-generation tokens.
pub fn run(
    rx: Receiver<Command>,
    path: PathBuf,
    eog: Vec<u32>,
    opt: MiniOptions,
    loaded: Arc<AtomicBool>,
    stopped: Arc<AtomicBool>,
) {
    crate::engine_worker::run_loop(&rx, opt.preload, stopped, opt.hud.clone(), |next| {
        let _unload = crate::engine_worker::Unload(&loaded);
        serve(&rx, next, &path, &eog, &opt, &loaded)
    });
}

/// What one load's jobs share.
struct Shop<'g, 'm> {
    g: &'g Gpu,
    ctx: u32,
    /// The stop set: the API's end tokens + the model's eos/pad.
    stop: Vec<u32>,
    driver: Driver<'g, 'm>,
    tower: Option<Tower>,
    /// The coalescing window of the batch drain (§20); `None` = the queue is drained as-is.
    coalesce: Option<Duration>,
    /// The last conversation's decoder state, for prefix reuse (phase 8, item 8).
    cache: PrefixCache,
    /// The per-round log (item 3, `--round-log`): one JSON line per spec round. `None` = off.
    round_log: Option<std::io::BufWriter<std::fs::File>>,
    idle: Option<Duration>,
    hud: Option<Arc<std::sync::Mutex<crate::hud::HudState>>>,
    /// Seconds of the load, for the first job that reports.
    load_s: f64,
}

/// Loads, serves `next` and what follows, unloads. `Err` = the engine cannot go on (the job still
/// in `next` is answered by [`crate::engine_worker::run_loop`]).
fn serve(
    rx: &Receiver<Command>,
    next: &mut Option<Command>,
    path: &std::path::Path,
    eog: &[u32],
    opt: &MiniOptions,
    loaded: &AtomicBool,
) -> Result<(), Failure> {
    let t_load = Instant::now();
    crate::hud::update(&opt.hud, |s| s.phase = crate::hud::Phase::Loading);
    let g = Gpu::new().map_err(crate::engine_worker::failure)?;
    let model = model::gguf::Model::open(path)
        .map_err(|e| Failure::Unavailable(format!("cannot open {}: {e}", path.display())))?;
    let cfg = model::Config::from_gguf(&model)
        .map_err(|e| Failure::Internal(format!("{}: {e}", path.display())))?;
    if !cfg.minicpm {
        return Err(Failure::Internal(format!(
            "{} is not a MiniCPM-V model (no qwen35moe config)",
            path.display()
        )));
    }
    let (dw, _report) =
        engine::weights::load(&g, &model, opt.reserve).map_err(crate::engine_worker::failure)?;
    let mut stop = eog.to_vec();
    for t in [cfg.eos, cfg.pad] {
        if !stop.contains(&t) {
            stop.push(t);
        }
    }
    let dec = MiniCpmDecoder::new(
        &g,
        &dw,
        &model,
        opt.ctx,
        cfg.rms_eps,
        cfg.rope_freq_base as f32,
        false,
        opt.batch,
    )
    .map_err(|e| match e {
        // the ctx-scaled arena is the budget's first casualty: name the knob that frees it
        gpu::Error::OutOfBudget { .. } => Failure::Unavailable(format!(
            "cannot load at ctx {}: {e} — the context does not fit the card; a smaller --ctx does (research/01 §25)",
            opt.ctx
        )),
        e => crate::engine_worker::failure(e),
    })?;
    // the drafter borrows its model and weights, so they outlive the driver
    let dmodel = match &opt.drafter {
        Some(dp) => Some(
            model::gguf::Model::open(dp)
                .map_err(|e| Failure::Unavailable(format!("cannot open {}: {e}", dp.display())))?,
        ),
        None => None,
    };
    let dft = match &dmodel {
        Some(dm) => Some(
            engine::weights::load(&g, dm, 1 << 28)
                .map_err(crate::engine_worker::failure)?,
        ),
        None => None,
    };
    let driver = match (&dmodel, &dft) {
        (Some(dm), Some((dft, _))) => {
            let drafter = DsparkDrafter::new(&g, &model, &dw, dm, dft, opt.ctx, false)
                .map_err(crate::engine_worker::failure)?;
            Driver::Spec(MiniCpmSpec::new(dec, drafter, stop.clone()))
        }
        (None, None) => Driver::Plain(dec),
        _ => unreachable!("dmodel and dft are set together"),
    };
    // the tower after the decoder exists (the canvas kind keeps its own buffers)
    let mut tower: Option<Tower> = None;
    if let Some(v) = &opt.vision {
        match Tower::load(&g, None, v) {
            Ok(t) => tower = Some(t),
            Err(e) => {
                driver.destroy();
                dw.free(&g);
                return Err(e);
            }
        }
    }
    let load_s = t_load.elapsed().as_secs_f64();
    let waited = next.is_some();
    loaded.store(true, Ordering::Release);
    let spec = matches!(driver, Driver::Spec(_));
    eprintln!(
        "engine: MiniCPM model loaded in {load_s:.2} s (ctx {}, {}{})",
        opt.ctx,
        if spec { "dspark speculation" } else { "no speculation" },
        if tower.is_some() { ", canvas tower" } else { "" }
    );
    crate::hud::update(&opt.hud, |s| {
        s.phase = crate::hud::Phase::Idle;
        s.model_loaded = true;
        crate::hud::event(s, format!("MiniCPM model loaded in {load_s:.2} s"));
    });
    let mut shop = Shop {
        g: &g,
        ctx: opt.ctx,
        stop,
        driver,
        tower,
        coalesce: opt.coalesce,
        cache: PrefixCache::new(),
        // the round log is reported, not fatal (as on the Qwen4 route): an unopenable path just
        // turns the log off for the session
        round_log: opt.round_log.as_deref().and_then(crate::rounds::open),
        idle: opt.idle,
        hud: opt.hud.clone(),
        load_s: if waited { load_s } else { 0.0 },
    };
    let result = serve_jobs(&mut shop, rx, next);
    if let Some(t) = shop.tower.take() {
        t.destroy(&g);
    }
    shop.driver.destroy();
    dw.free(&g);
    crate::hud::update(&opt.hud, |s| {
        s.phase = crate::hud::Phase::Idle;
        s.model_loaded = false;
        s.req_max = 0;
        s.req_tokens = 0;
        s.req_prompt = 0;
    });
    result
}

/// The job loop: `next` first, then the channel until an unload, an idle timeout or a closed
/// channel. While a batch cap is set ([`MiniOptions::batch`]), the queue is drained and the jobs
/// that arrived together are generated together ([`job::gen_batch`]); with a coalescing window
/// ([`MiniOptions::coalesce`], §20) the drain also waits that long per slot so a burst packs the
/// first batch instead of one request running a generation solo. At cap 1 (or with an image in
/// the batch) the loop is the one-sequence [`job::gen_one`]. An unload stays in `next` —
/// [`crate::engine_worker::run_loop`] acknowledges it after the teardown.
fn serve_jobs(
    shop: &mut Shop<'_, '_>,
    rx: &Receiver<Command>,
    next: &mut Option<Command>,
) -> Result<(), Failure> {
    // the batch drain: what is already in the queue joins this round's generation. A batch fills
    // all the decoder's slots (the last job keeps slot 0 as its home — batch.rs's slot_of), so
    // the drain goes to seq_cap; at cap 1 nothing drains — the serialized worker.
    let cap = shop.driver.seq_cap() as usize;
    loop {
        if next.is_none() {
            *next = match shop.idle {
                Some(d) => match rx.recv_timeout(d) {
                    Ok(cmd) => Some(cmd),
                    Err(_) => return Ok(()),
                },
                None => match rx.recv() {
                    Ok(cmd) => Some(cmd),
                    Err(_) => return Ok(()),
                },
            };
        }
        if matches!(next.as_ref(), Some(Command::Unload { .. })) {
            return Ok(());
        }
        let job = match next.take() {
            Some(Command::Gen(job)) => job,
            _ => continue,
        };
        if job.cancel.load(Ordering::Relaxed) {
            job.sink.finish(Ok(GenStats::default()));
            continue;
        }
        // the batch drain: what is already in the queue joins this round's generation. With a
        // coalescing window (§20) each slot also waits that long for the requests arriving
        // together — the burst packs the first batch instead of one request running solo
        let mut jobs = vec![job];
        let mut unload: Option<Command> = None;
        while jobs.len() < cap {
            let got: Result<Command, ()> = match shop.coalesce {
                Some(w) => rx.recv_timeout(w).map_err(|_| ()),
                None => rx.try_recv().map_err(|_| ()),
            };
            match got {
                Ok(Command::Gen(j)) => {
                    if j.cancel.load(Ordering::Relaxed) {
                        j.sink.finish(Ok(GenStats::default()));
                    } else {
                        jobs.push(j);
                    }
                }
                Ok(cmd) => {
                    unload = Some(cmd);
                    break;
                }
                Err(_) => break,
            }
        }
        let i = 0;
        while i < jobs.len() {
            let batchable = jobs.len() - i > 1
                && jobs[i..].iter().all(|j| j.req.images.is_empty());
            if batchable {
                batch::gen_batch(shop, jobs.split_off(i))?;
                break;
            }
            let j = jobs.remove(i);
            job::gen_one(shop, j)?;
        }
        if let Some(u) = unload {
            *next = Some(u);
            return Ok(());
        }
    }
}

