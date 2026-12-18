//! Submission trace (TODO DC1). With `PF_TRACE=1` the decoder writes one line on stderr per prefill
//! chunk, per state checkpoint and per change of the tiered cache's kernel form (any submission that
//! crosses the shallow limit), so that a deep prefill can be laid beside `journalctl -k -o
//! short-monotonic`:
//!
//! ```text
//! pf_trace <kind> t=<start> end=<end> unix=<start> wall=<ms> gap=<ms> key=value … [!]
//! ```
//!
//! `t` / `end` are `CLOCK_MONOTONIC` seconds (the journal's monotonic clock), `unix` the wall clock at
//! the start. `gap` = ms from the end of the previous traced event to this start (host work between
//! submissions, or idle time between requests). Kinds and their fields (ms unless named otherwise):
//!
//! - `chunk`: `pos`, `n` real tokens, `pad` tokens run, `form` (`plain` untiered, `shallow` / `ring` the
//!   tiered cache's kernel forms), `mtp`, `flush` (the open window's commit), `tier` (ring ↔ host copies
//!   and slot-map clears), `refill` / `mirror` cells copied host → ring / ring → host, `flip` (re-recording
//!   at a form change, also inside `tier`), `rec` (recording the chunk's commands), `submit` and `wait`
//!   (`gpu::HostClock` of the chunk's own submission: the GPU's execution as the host sees it is `wait`);
//! - `ckpt`: `len` (the checkpoint's position), `held` (checkpoints before it);
//! - `flip`: `pos`, `n`, `group` (0 trunk caches, 1 MTP cache), `to` (the new form).
//!
//! A line ends in ` !` when its host part — `wall − wait` of a chunk, the whole event otherwise — is
//! 100 ms or more.

use std::sync::{Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

/// Whether `PF_TRACE=1` (read once).
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("PF_TRACE").is_ok_and(|v| v == "1"))
}

#[repr(C)]
struct Timespec {
    sec: i64,
    nsec: i64,
}

unsafe extern "C" {
    fn clock_gettime(clock: i32, ts: *mut Timespec) -> i32;
}

/// Seconds of `CLOCK_MONOTONIC`.
pub fn mono() -> f64 {
    const CLOCK_MONOTONIC: i32 = 1;
    let mut ts = Timespec { sec: 0, nsec: 0 };
    // SAFETY: the C library's clock_gettime with a valid out pointer (x86_64 Linux: two i64 fields)
    unsafe { clock_gettime(CLOCK_MONOTONIC, &mut ts) };
    ts.sec as f64 + ts.nsec as f64 * 1e-9
}

/// End of the last traced event (monotonic seconds; 0 = none yet).
static LAST_END: Mutex<f64> = Mutex::new(0.0);

/// Writes the line of an event that ran from `t0` ([`mono`]) until now. `host_ms`: its part outside
/// the GPU wait, which marks the line from 100 ms.
pub fn emit(kind: &str, t0: f64, fields: &str, host_ms: f64) {
    let t1 = mono();
    let gap = {
        let mut last = LAST_END.lock().unwrap();
        let gap = if *last > 0.0 {
            ((t0 - *last) * 1e3).max(0.0)
        } else {
            0.0
        };
        *last = last.max(t1);
        gap
    };
    let unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64())
        - (t1 - t0);
    let mark = if host_ms >= 100.0 { " !" } else { "" };
    eprintln!(
        "pf_trace {kind} t={t0:.6} end={t1:.6} unix={unix:.6} wall={:.2} gap={gap:.1} {fields}{mark}",
        (t1 - t0) * 1e3
    );
}

/// What the tiered cache's bookkeeping did, summed over the decoder's life
/// ([`super::Decoder::tier_acc`]); a chunk or a request reports the difference across its own call.
#[derive(Clone, Copy, Default, Debug)]
pub struct Acc {
    /// Seconds in `tier_before` (copies, slot-map clears, re-recording at a form change).
    pub tier_s: f64,
    /// Form changes (shallow ↔ ring) and their seconds of re-recording (part of `tier_s`).
    pub flips: u64,
    pub flip_s: f64,
    /// Cells copied host → ring and ring → host.
    pub refill: u64,
    pub mirror: u64,
    /// Slots given out (blocks promoted) per group (trunk caches, MTP cache) before the last clear
    /// of each group's slot maps; [`super::Decoder::slot_promotions`] adds the current counters.
    pub promoted: [u64; 2],
}
