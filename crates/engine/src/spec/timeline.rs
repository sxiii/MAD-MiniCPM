//! Host timeline of the generation phase (TODO B4).

use crate::decode::{Decoder, HostTimes};
use std::time::Instant;

/// The generation phase's wall time ([`super::Stats::gen_s`]) cut into disjoint host-side parts, each
/// summed over all rounds and plain steps (TODO B4); [`Timeline::other_s`] is what no part covers (the
/// loop itself, the first-token logits when asked for).
#[derive(Clone, Copy, Default, Debug)]
pub struct Timeline {
    /// PLE rows gathered from the n-gram table.
    pub ple_s: f64,
    /// Sampler parameters: random draws and the penalty history of each column.
    pub params_s: f64,
    /// Step-buffer writes of drafts and trunk ([`HostTimes::write_s`]).
    pub write_s: f64,
    /// Shortlist ring rows gathered into the draft head, whole (its own submit and wait included).
    pub sync_s: f64,
    /// [`gpu::HostClock`] of the draft calls (without the shortlist sync) and of the trunk calls
    /// (window, or step with its flush): submit = fence + `vkQueueSubmit`, wait = wall time at the fence.
    pub draft_submit_s: f64,
    pub draft_wait_s: f64,
    pub trunk_submit_s: f64,
    pub trunk_wait_s: f64,
    /// Sampler outputs read back from the step buffer ([`HostTimes::readback_s`]), drafts and trunk.
    pub readback_s: f64,
    /// The rest of the draft and trunk calls: inside the decoder but outside the parts above
    /// (checks, command lookup, first-use recording).
    pub draft_host_s: f64,
    pub trunk_host_s: f64,
    /// Drafts and window outputs compared, the margin gate, the draft log.
    pub compare_s: f64,
    /// Commit bookkeeping: `accept`, the random stream advanced, shortlist ring, sequence, counters.
    pub commit_s: f64,
    /// The `on_tokens` callback: in the server, detokenising and the stream enqueue.
    pub stream_s: f64,
    /// Checkpoints taken inside the answer.
    pub ckpt_s: f64,
    /// Timestamp readback of timed or spanned runs ([`Decoder::set_span`]): a cost of the
    /// measurement, 0 in the server.
    pub stamps_s: f64,
    /// GPU submissions of the draft and trunk calls (syncs included).
    pub runs: u64,
}

/// Which side of a round a decoder call belongs to.
#[derive(Clone, Copy)]
pub(super) enum Side {
    Draft,
    Trunk,
}

/// The counters before one decoder call; [`Probe::end`] books the call into a [`Timeline`].
pub(super) struct Probe {
    t: Instant,
    clock: gpu::HostClock,
    host: HostTimes,
}

impl Probe {
    pub(super) fn start(dec: &Decoder) -> Probe {
        Probe {
            t: Instant::now(),
            clock: dec.gpu_clock(),
            host: dec.host_times(),
        }
    }

    /// Books the call since [`Probe::start`]; returns its wall seconds.
    pub(super) fn end(self, dec: &Decoder, side: Side, tl: &mut Timeline) -> f64 {
        let wall = self.t.elapsed().as_secs_f64();
        let g = dec.gpu_clock() - self.clock;
        let (h1, h0) = (dec.host_times(), self.host);
        let write = h1.write_s - h0.write_s;
        let sync = h1.sync_s - h0.sync_s;
        let sync_gpu = h1.sync_gpu - h0.sync_gpu;
        let readback = h1.readback_s - h0.readback_s;
        let (submit, wait) = (g.submit_s - sync_gpu.submit_s, g.wait_s - sync_gpu.wait_s);
        let host = wall - submit - wait - g.stamps_s - write - sync - readback;
        tl.write_s += write;
        tl.readback_s += readback;
        tl.sync_s += sync;
        tl.stamps_s += g.stamps_s;
        tl.runs += g.runs;
        match side {
            Side::Draft => {
                tl.draft_submit_s += submit;
                tl.draft_wait_s += wait;
                tl.draft_host_s += host;
            }
            Side::Trunk => {
                tl.trunk_submit_s += submit;
                tl.trunk_wait_s += wait;
                tl.trunk_host_s += host;
            }
        }
        wall
    }
}

impl Timeline {
    /// The parts in round order, with their names (for reports).
    pub fn parts(&self) -> [(&'static str, f64); 16] {
        [
            ("ple", self.ple_s),
            ("params", self.params_s),
            ("write", self.write_s),
            ("sync", self.sync_s),
            ("draft_submit", self.draft_submit_s),
            ("draft_wait", self.draft_wait_s),
            ("draft_host", self.draft_host_s),
            ("trunk_submit", self.trunk_submit_s),
            ("trunk_wait", self.trunk_wait_s),
            ("trunk_host", self.trunk_host_s),
            ("readback", self.readback_s),
            ("compare", self.compare_s),
            ("commit", self.commit_s),
            ("stream", self.stream_s),
            ("ckpt", self.ckpt_s),
            ("stamps", self.stamps_s),
        ]
    }

    /// `gen_s` minus every part.
    pub fn other_s(&self, gen_s: f64) -> f64 {
        gen_s - self.parts().iter().map(|p| p.1).sum::<f64>()
    }

    /// Microseconds per round (`rounds` = rounds + plain steps) of each part, then `other` and the
    /// whole `round`, for reports.
    pub fn per_round_us(&self, gen_s: f64, rounds: usize) -> Vec<(&'static str, f64)> {
        let n = rounds.max(1) as f64;
        let mut v: Vec<(&'static str, f64)> = self.parts().to_vec();
        v.push(("other", self.other_s(gen_s)));
        v.push(("round", gen_s));
        v.iter().map(|&(k, s)| (k, 1e6 * s / n)).collect()
    }
}
