//! The engine thread's loop over jobs: one at a time, or two side by side on a decoder with two
//! resident sequences (TODO MA3) — the second starts while the first runs, they share every
//! window while both produce tokens, and a third waits.

use super::failure;
use super::run::{Run, Shop, Start, exclusive, nothing};
use crate::worker::{Command, Failure};
use engine::spec::{Duo, Phase};
use std::sync::atomic::Ordering;
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::time::Duration;

/// Serves `next` and what follows until an unload, an idle timeout or channel closure.
/// `Err` = the engine cannot go on (every job at hand was answered with it, but one still in
/// `next`).
pub(super) fn serve_jobs(
    shop: &mut Shop<'_, '_, '_>,
    rx: &Receiver<Command>,
    next: &mut Option<Command>,
    idle: Option<Duration>,
) -> Result<(), Failure> {
    let mut runs: [Option<Box<Run>>; 2] = [None, None];
    let mut duo = Duo::default();
    // test switches (TODO MA3): the cap of a prompt chunk beside a running generation, and from how
    // many tokens on a generation shares the card with the prompt behind it
    let var = |k: &str| std::env::var(k).ok().and_then(|v| v.parse().ok());
    if let Some(n) = var("DUO_CHUNK") {
        duo.chunk = n;
    }
    if let Some(n) = var("DUO_LONG") {
        duo.long = n;
    }
    let fatal = |runs: &mut [Option<Box<Run>>; 2], f: Failure| {
        for r in runs.iter_mut().filter_map(Option::take) {
            r.fail(&f);
        }
        Err(f)
    };
    loop {
        let active = runs.iter().flatten().count();
        // a job to take up: wait for one when idle, look for one when a sequence is free
        if next.is_none() {
            *next = match active {
                0 => match idle {
                    Some(d) => match rx.recv_timeout(d) {
                        Ok(cmd) => Some(cmd),
                        Err(RecvTimeoutError::Timeout | RecvTimeoutError::Disconnected) => {
                            return Ok(());
                        }
                    },
                    None => match rx.recv() {
                        Ok(cmd) => Some(cmd),
                        Err(_) => return Ok(()),
                    },
                },
                1 if shop.dec.seq_count() >= 2 => rx.try_recv().ok(),
                _ => None,
            };
        }
        let running = runs.iter().flatten().next();
        // Keep an unload at the head of the queue until all runs have drained.
        // Leave it in `next` for the worker to acknowledge after teardown.
        if matches!(next.as_ref(), Some(Command::Unload { done, .. }) if done.is_closed()) {
            next.take();
        }
        let ready = match next.as_ref() {
            Some(Command::Unload { .. }) if active == 0 => return Ok(()),
            Some(Command::Gen(job)) => {
                job.cancel.load(Ordering::Relaxed)
                    || running.is_none_or(|r| {
                        // Let the first prompt create its checkpoints before starting a second one.
                        active == 1
                            && shop.dec.seq_count() >= 2
                            && !r.exclusive()
                            && r.gen_.as_ref().is_some_and(|g| g.phase() != Phase::Prompt)
                            && !exclusive(&job.req)
                    })
            }
            _ => false,
        };
        if ready && let Some(Command::Gen(job)) = next.take() {
            if job.cancel.load(Ordering::Relaxed) {
                nothing(job);
                continue;
            }
            let beside = running.and_then(|r| r.gen_.as_ref());
            match Run::start(shop, job, beside) {
                Start::Run(r) => {
                    let free = runs.iter().position(Option::is_none).unwrap();
                    runs[free] = Some(r);
                }
                Start::Refused => {}
                Start::Fatal(f) => return fatal(&mut runs, f),
            }
        }
        let [a, b] = &mut runs;
        let stepped = match (a.as_mut(), b.as_mut()) {
            (Some(x), Some(y)) => x.with(|gx, hx, _| {
                y.with(|gy, hy, _| duo.step(shop.dec, shop.sess, (gx, hx), (gy, hy)))
            }),
            (Some(x), None) | (None, Some(x)) => {
                x.with(|g, h, cold| duo.step_one(shop.dec, cold.unwrap_or(&mut *shop.sess), g, h))
            }
            (None, None) => continue,
        };
        if let Err(e) = stepped {
            // the decoder's state is unknown: unload, and `run` refuses what follows
            return fatal(&mut runs, failure(e));
        }
        for i in 0..2 {
            if !runs[i].as_ref().is_some_and(|r| r.done()) {
                continue;
            }
            let (mine, rest) = if i == 0 {
                let (x, y) = runs.split_at_mut(1);
                (&mut x[0], &y[0])
            } else {
                let (x, y) = runs.split_at_mut(1);
                (&mut y[0], &x[0])
            };
            let other = rest.as_ref().and_then(|r| r.gen_.as_ref());
            match mine.as_mut().unwrap().stage_done(shop, &mut duo, other) {
                Ok(true) => *mine = None,
                Ok(false) => {}
                Err(e) => return fatal(&mut runs, failure(e)),
            }
        }
    }
}
