//! One job on the engine thread: its generation (two of them when the thinking budget closes the
//! think block), its stream, its statistics.

use super::{Options, failure, held::Held, marks::header_marks, request::gen_stats};
use crate::budget::Track;
use crate::rounds::write_rounds;
use crate::tower::{self, Rows, Tower};
use crate::worker::{Failure, GenRequest, GenStats, Job, SessionTimes, Sink};
use engine::decode::Decoder;
use engine::sample::{Mt19937, SampleParams};
use engine::spec::{self, Duo, Gen, Generated, Hooks, ImageCells, Phase, Session, Settings};
use gpu::Gpu;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

/// What the jobs of one load share.
pub(super) struct Shop<'w, 'g, 'd> {
    pub(super) g: &'g Gpu,
    pub(super) w: &'w model::Weights,
    pub(super) eog: &'w [u32],
    pub(super) opt: &'w Options,
    pub(super) dec: &'d mut Decoder<'g>,
    pub(super) sess: &'d mut Session,
    pub(super) tower: &'d mut Option<Tower>,
    pub(super) round_log: &'d mut Option<std::io::BufWriter<std::fs::File>>,
    /// Seconds of the load, for the first job that reports.
    pub(super) load_s: f64,
    /// The slot cache's promotion counters after the last request (TODO DC2).
    pub(super) promoted_last: [u64; 2],
}

/// What a job's generation borrows.
struct Inputs {
    req: GenRequest,
    cancel: Arc<AtomicBool>,
    rows: Vec<Rows>,
}

/// A job that is being served. (The generation is declared before what it borrows.)
pub(super) struct Run<'w> {
    pub(super) gen_: Option<Gen<'w>>,
    cells: Held<Vec<ImageCells<'w>>>,
    /// The prompt of the second generation: the first one's, the thinking, the forced close.
    second: Option<Held<Vec<u32>>>,
    inputs: Held<Inputs>,
    sink: Option<Box<dyn Sink>>,
    rng: Mt19937,
    seed: u32,
    params: SampleParams,
    /// Checkpoint and parking settings of its session.
    keep: (usize, usize, usize),
    /// `cache_prompt: false`: its own session, and what parking the live sequence took.
    pub(super) cold: Option<Session>,
    cold_park: Option<Box<spec::Stats>>,
    track: Option<Track>,
    think: Vec<u32>,
    sink_stopped: bool,
    /// The first generation's result while the second runs.
    first: Option<Generated>,
    t_req: Instant,
    queue_s: f64,
    image: (usize, f64),
    tier0: engine::decode::trace::Acc,
    /// The HUD's handle for this job's counters (TODO U1).
    hud: Option<Arc<std::sync::Mutex<crate::hud::HudState>>>,
}

/// How [`Run::start`] went.
pub(super) enum Start<'w> {
    Run(Box<Run<'w>>),
    /// The job was answered with an error that is its own.
    Refused,
    /// The engine cannot go on.
    Fatal(Failure),
}

impl Start<'_> {
    fn refused(sink: Box<dyn Sink>, reason: String) -> Self {
        sink.finish(Err(Failure::Unavailable(reason)));
        Self::Refused
    }

    /// The job hasn't joined the running set yet, so answer it here before teardown.
    fn fatal(sink: Box<dyn Sink>, f: Failure) -> Self {
        sink.finish(Err(f.clone()));
        Self::Fatal(f)
    }
}

/// A job that neither shares the card nor has one start beside it: it resets the decoder
/// (`cache_prompt: false`) or brings images (the tower works in the prefill scratch).
pub(super) fn exclusive(req: &GenRequest) -> bool {
    !req.cache_prompt || !req.images.is_empty()
}

impl<'w> Run<'w> {
    pub(super) fn exclusive(&self) -> bool {
        // SAFETY: `self.inputs` is alive
        exclusive(&unsafe { self.inputs.get() }.req)
    }

    /// Takes `job` up: `beside` = the generation that is running, if one is.
    pub(super) fn start(
        shop: &mut Shop<'w, '_, '_>,
        job: Job,
        beside: Option<&Gen<'_>>,
    ) -> Start<'w> {
        let Job {
            req,
            sink,
            cancel,
            queued,
        } = job;
        let seed = req.seed.unwrap_or_else(|| {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.subsec_nanos() ^ d.as_secs() as u32)
        });
        let t_req = Instant::now();
        // the wait behind other jobs; the first job of a lazy load waited for the load instead
        let queue_s = (t_req.duration_since(queued).as_secs_f64() - shop.load_s).max(0.0);
        // A cold request takes over the decoder. Older parked conversations
        // still own their host buffers and can be resumed by later requests.
        let (mut cold, mut cold_park) = (None, None);
        let mut keep = (
            spec::Config::CKPT_EVERY,
            spec::Config::CKPT_GEN,
            shop.opt.park,
        );
        if !req.cache_prompt {
            let mut stats = Box::<spec::Stats>::default();
            if let Err(e) = shop
                .sess
                .park_live_with_stats(shop.dec, shop.opt.park, &mut stats)
            {
                return Start::fatal(sink, Failure::Internal(format!("parking: {e}")));
            }
            cold_park = Some(stats);
            shop.sess.clear();
            // a cold session: no checkpoints, no parking
            (cold, keep) = (Some(Session::default()), (0, 0, 0));
        }
        // images: embeddings from the tower (or its cache) before the prompt is fed
        let (rows, encoded, image_s) = match (shop.tower.as_mut(), req.images.is_empty()) {
            (_, true) => (Vec::new(), 0, 0.0),
            (Some(t), false) => match t.rows(shop.g, Some(shop.dec), &req.images, req.cache_prompt) {
                Ok(r) => r,
                Err(Failure::Unavailable(reason)) => return Start::refused(sink, reason),
                Err(e) => return Start::fatal(sink, e),
            },
            (None, false) => {
                return Start::refused(sink, "the engine runs without a vision tower".into());
            }
        };
        let params = SampleParams {
            temp: req.sampling.temp,
            top_k: req.sampling.top_k,
            top_p: req.sampling.top_p,
            min_p: req.sampling.min_p,
            repeat: req.sampling.repeat,
            freq: req.sampling.freq,
            present: req.sampling.present,
            n_hist: req.sampling.last_n.min(engine::sample::MAX_HIST as u32),
            ..SampleParams::bench()
        };
        let track = req.think_budget.clone().map(Track::new);
        let n = req.max_tokens;
        // the HUD's request counters (TODO U1)
        crate::hud::update(&shop.opt.hud, |s| {
            s.phase = crate::hud::Phase::Prefill;
            s.error = None;
            s.req_max = req.max_tokens as u64;
            s.req_tokens = 0;
            s.req_prompt = req.prompt.len() as u64;
            s.prompt_total += req.prompt.len() as u64;
        });
        let hud = shop.opt.hud.clone();
        let inputs = Held::new(Inputs { req, cancel, rows });
        // SAFETY: `inputs` goes into the `Run` below, behind everything that borrows from it
        let inp: &'w Inputs = unsafe { inputs.get() };
        let mut run = Box::new(Run {
            gen_: None,
            cells: Held::new(tower::cells(&inp.req.images, &inp.rows)),
            second: None,
            inputs,
            sink: Some(sink),
            rng: Mt19937::new(seed),
            seed,
            params,
            keep,
            cold,
            cold_park,
            track,
            think: Vec::new(),
            sink_stopped: false,
            first: None,
            t_req,
            queue_s,
            image: (encoded, image_s),
            tier0: shop.dec.tier_acc(),
            hud,
        });
        match run.begin(shop, &inp.req.prompt, n, beside) {
            Ok(()) => Start::Run(run),
            Err(e) => Start::fatal(run.sink.take().unwrap(), failure(e)),
        }
    }

    /// Starts a generation of up to `n` tokens on `prompt`.
    fn begin(
        &mut self,
        shop: &mut Shop<'w, '_, '_>,
        prompt: &'w [u32],
        n: usize,
        beside: Option<&Gen<'_>>,
    ) -> gpu::Result<()> {
        let opt = shop.opt;
        // SAFETY: both are fields of `self`, declared behind the generation
        let (inp, cells): (&'w Inputs, &'w Vec<ImageCells<'w>>) =
            unsafe { (self.inputs.get(), self.cells.get()) };
        let sess = self.cold.as_mut().unwrap_or(&mut *shop.sess);
        if let Some(t) = opt.turn_start {
            sess.set_headers(&header_marks(prompt, t, opt.system_role));
        }
        let cfg = Settings {
            n,
            depth: opt.depth,
            params: self.params,
            eog: shop.eog,
            first_logits: false,
            prompt_window: true,
            prefill: true,
            ckpt_every: self.keep.0,
            ckpt_gen: self.keep.1,
            park: self.keep.2,
            cancel: Some(&*inp.cancel),
            round_log: shop.round_log.is_some(),
            suffix: opt.suffix,
            images: cells,
        };
        self.gen_ = Some(match beside {
            Some(o) => Gen::start_beside(shop.w, shop.dec, sess, o, prompt, cfg)?,
            None => Gen::start(shop.w, shop.dec, sess, prompt, cfg)?,
        });
        Ok(())
    }

    pub(super) fn done(&self) -> bool {
        self.gen_.as_ref().is_some_and(|g| g.phase() == Phase::Done)
    }

    /// Runs `f` with the generation, its hooks (the stream of this job, its random numbers) and
    /// its own session, if it has one.
    pub(super) fn with<R>(
        &mut self,
        f: impl FnOnce(&mut Gen<'w>, &mut Hooks<'_>, Option<&mut Session>) -> R,
    ) -> R {
        let Run {
            gen_,
            rng,
            sink,
            track,
            think,
            sink_stopped,
            first,
            cold,
            hud,
            ..
        } = self;
        let sink = sink.as_mut().unwrap();
        let thinking = first.is_none();
        let mut on = |t: &[u32]| {
            // the HUD's decode counter (TODO U1): every token group the engine hands out
            crate::hud::update(hud, |s| {
                s.phase = crate::hud::Phase::Decode;
                s.req_tokens += t.len() as u64;
                s.predicted_total += t.len() as u64;
            });
            match track.as_mut().filter(|_| thinking) {
                Some(tr) => {
                    let (k, stop) = tr.step(t);
                    think.extend_from_slice(&t[..k]);
                    *sink_stopped = !sink.tokens(&t[..k]);
                    !*sink_stopped && !stop
                }
                None => sink.tokens(t),
            }
        };
        let mut h = Hooks {
            rng: Some(rng),
            tamper: None,
            on_tokens: Some(&mut on),
        };
        f(gen_.as_mut().unwrap(), &mut h, cold.as_mut())
    }

    /// The generation is over: `true` = the job is answered; `false` = its second generation has
    /// started (the thinking budget closed the think block). `other` = the generation of the job
    /// that still runs, if one does.
    pub(super) fn stage_done(
        &mut self,
        shop: &mut Shop<'w, '_, '_>,
        duo: &mut Duo,
        other: Option<&Gen<'_>>,
    ) -> gpu::Result<bool> {
        // SAFETY: `self.inputs` is alive
        let inp: &'w Inputs = unsafe { self.inputs.get() };
        let done = self.gen_.take().unwrap();
        let sess = self.cold.as_mut().unwrap_or(&mut *shop.sess);
        let mut g = duo.finish(shop.dec, sess, done, other)?;
        let cancelled = || inp.cancel.load(std::sync::atomic::Ordering::Relaxed);
        match (self.first.take(), self.track.as_ref()) {
            (Some(first), _) => g = crate::budget::merge(first, g),
            // the first generation of a budgeted request (see `budget::run`)
            (None, Some(tr)) if tr.spent => {
                let forced = &inp.req.think_budget.as_ref().unwrap().forced;
                g.tokens.truncate(self.think.len());
                let sent = self.think.len() + forced.len();
                if !self.sink_stopped && sent < inp.req.max_tokens && !cancelled() {
                    g.tokens.extend_from_slice(forced);
                    if self.sink.as_mut().unwrap().tokens(forced) {
                        let mut p = inp.req.prompt.clone();
                        p.extend_from_slice(&self.think);
                        p.extend_from_slice(forced);
                        let held = Held::new(p);
                        // SAFETY: `held` goes into `self.second`, declared behind the generation
                        let prompt: &'w [u32] = unsafe { held.get() };
                        self.second = Some(held);
                        self.first = Some(g);
                        self.begin(shop, prompt, inp.req.max_tokens - sent, other)?;
                        return Ok(false);
                    }
                }
            }
            _ => {}
        }
        self.report(shop, g, other.is_some());
        Ok(true)
    }

    /// Answers the job with `g`'s statistics.
    fn report(&mut self, shop: &mut Shop<'w, '_, '_>, mut g: Generated, shared: bool) {
        // SAFETY: `self.inputs` is alive
        let req = &unsafe { self.inputs.get() }.req;
        let dec = &mut *shop.dec;
        // blocks promoted into the slot cache during this request (a failed read leaves it unknown)
        let promoted = match (dec.kv_hot().is_some(), dec.slot_promotions()) {
            (true, Ok(p)) => {
                let d = [0, 1].map(|g| p[g].saturating_sub(shop.promoted_last[g]));
                shop.promoted_last = p;
                Some(d)
            }
            _ => None,
        };
        let (tier, tier0) = (dec.tier_acc(), self.tier0);
        if let Some(mut cold) = self.cold_park.take() {
            // The cold reset preceded both stages of generation.
            std::mem::swap(&mut g.stats.cache_events, &mut cold.cache_events);
            g.stats.append_cache(&mut cold);
        }
        if let Some(f) = shop.round_log.as_mut() {
            write_rounds(f, &req.prompt, self.seed, &g);
        }
        let s = &mut g.stats;
        let session = SessionTimes {
            resume: s.resume.as_str(),
            ckpt_n: s.ckpts,
            ckpt_s: s.ckpt_s,
            flip_n: tier.flips - tier0.flips,
            flip_s: tier.flip_s - tier0.flip_s,
            tier_s: tier.tier_s - tier0.tier_s,
            pre_resume_s: s.pre_resume_s,
            pre_short_s: s.pre_short_s,
            pre_join_s: s.pre_join_s,
            park_refused: s.park_refused,
            cache_events: std::mem::take(&mut s.cache_events),
            cache_memory: Some(shop.sess.cache_memory(dec)),
            evicted_n: s.evicted,
            thinned_n: s.thinned,
            // the counters are the sequence's: no difference across a switch or beside a second job
            slot_promotions: promoted.filter(|_| !s.switched && !shared),
            seq: s.seq,
            switched: s.switched,
            switch_s: s.switch_s,
        };
        if session.park_refused || s.evicted > 0 {
            eprintln!(
                "engine: sessions: the live sequence {}, {} parked released, {} checkpoints thinned",
                if session.park_refused {
                    "found no room and is lost"
                } else {
                    "was parked"
                },
                s.evicted,
                s.thinned
            );
        }
        let mut st = gen_stats(&g, req, shop.load_s, self.t_req, self.image, session);
        st.queue_s = self.queue_s;
        crate::hud::update(&self.hud, |s| {
            s.phase = crate::hud::Phase::Idle;
            s.req_max = 0;
            s.req_tokens = 0;
            s.req_prompt = 0;
            s.requests_done += 1;
            s.last_request = Some(st.clone());
        });
        self.sink.take().unwrap().finish(Ok(st));
        shop.load_s = 0.0;
    }

    /// Answers the job with a failure of the engine.
    pub(super) fn fail(mut self: Box<Self>, f: &Failure) {
        crate::hud::update(&self.hud, |s| {
            s.phase = crate::hud::Phase::Error;
            s.error = Some(match f {
                Failure::Internal(m) | Failure::Unavailable(m) => m.clone(),
            });
            s.requests_failed += 1;
        });
        if let Some(s) = self.sink.take() {
            s.finish(Err(f.clone()));
        }
    }
}

/// What a finished job without a generation reports.
pub(super) fn nothing(job: Job) {
    job.sink.finish(Ok(GenStats::default()));
}
