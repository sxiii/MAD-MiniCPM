//! The control center (TODO U1): a redrawn screen for the server's own terminal — the live decode
//! speed and the session's cumulative tokens, the card's telemetry from amdgpu sysfs (reads only, no
//! GPU workload), and the load-time memory report kept behind the `d` hotkey.
//!
//! The engine thread reports into [`HudState`] through [`update`]; this thread samples it, the GPU
//! counters and the clock, and redraws the screen at ~10 Hz in the terminal's alternate buffer —
//! one stable screen, nothing spammed into the scroll (with the HUD up, the server's own log goes
//! to `/tmp/amd-engine-server-hud.log` instead of the terminal, so a log line can never scroll the
//! screen). The frame scales with the terminal: it fills its width (the `+` / `-` / `0` hotkeys set
//! the share) and the history grid takes the height that is left: a 3×2 table — GPU load, VRAM and
//! card power over the context window's fill, the decode rate and the junction temperature — each
//! chart on a fixed scale with its value grid lines drawn through and a time ruler under it
//! ([`charts`]). `<` / `>` zoom the charts' time axis (more history per column, or the recent
//! history stretched), and a chart's title carries the absolute min–max since the server started.
//! The hotkey footer is always the last row of the frame. Hotkeys: `d` debug panel, `g` history
//! grid, `h` help, `q` hide / show (the server keeps running), `x` graceful shutdown.
//!
//! It runs when the server has a terminal (or `--hud` forces it); the llama-swap route pipes the
//! output and never sees it. Stdin is put in raw mode (canonical input and echo off, signals kept);
//! the terminal is restored when the thread ends.

use crate::worker::GenStats;
use std::collections::VecDeque;
use std::io::Write;
use std::os::fd::AsRawFd;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc::Sender;

mod charts;
mod ctx;
mod help_panel;
mod specs;

/// What the engine is doing right now.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub enum Phase {
    /// The server is up; the model may or may not sit in VRAM (`HudState::model_loaded`).
    #[default]
    Idle,
    /// Weights and caches are going onto the card.
    Loading,
    /// A request runs: prompt pass, before its first token.
    Prefill,
    /// A request runs: tokens are coming out.
    Decode,
    /// The engine failed; `HudState::error` says why.
    Error,
}

/// What the engine thread reports. Every field is plain data; the lock is held only a moment.
pub struct HudState {
    pub phase: Phase,
    pub error: Option<String>,
    pub model_loaded: bool,
    /// Tokens produced since the server started (the HUD's cumulative counter).
    pub predicted_total: u64,
    /// Prompt tokens fed since the server started, cache hits included.
    pub prompt_total: u64,
    pub requests_done: u64,
    pub requests_failed: u64,
    /// The running request: its `max_tokens` and how many tokens it has produced.
    pub req_max: u64,
    pub req_tokens: u64,
    /// The running request's prompt length, and the context window it runs in (`--ctx`): together
    /// with `req_tokens` they are the window's fill.
    pub req_prompt: u64,
    pub ctx: u64,
    pub last_request: Option<GenStats>,
    /// The load-time memory report (TODO B9), for the debug panel.
    pub memory_report: Option<String>,
    /// The engine's last events, newest first.
    pub events: VecDeque<String>,
    /// The static line under the header: the server's settings.
    pub config: String,
    /// The model this server reports (`general.name`, else `--model-id` / `--alias`); empty until
    /// `main` resolves it.
    pub model: String,
    /// The vision projector's state as display text: "off", or "mmproj on · FILE".
    pub vision: String,
}

impl Default for HudState {
    fn default() -> HudState {
        HudState {
            phase: Phase::Idle,
            error: None,
            model_loaded: false,
            predicted_total: 0,
            prompt_total: 0,
            requests_done: 0,
            requests_failed: 0,
            req_max: 0,
            req_tokens: 0,
            req_prompt: 0,
            ctx: 0,
            last_request: None,
            memory_report: None,
            events: VecDeque::new(),
            config: String::new(),
            model: String::new(),
            vision: String::from("off"),
        }
    }
}

/// One engine-thread report. A poisoned state is still usable: the fields are independent.
pub fn update(hud: &Option<Arc<Mutex<HudState>>>, f: impl FnOnce(&mut HudState)) {
    if let Some(h) = hud {
        let mut s = h.lock().unwrap_or_else(PoisonError::into_inner);
        f(&mut s);
    }
}

/// One engine event for the HUD's debug panel (TODO U1).
pub(crate) fn event(s: &mut HudState, line: String) {
    s.events.push_front(line);
    s.events.truncate(16);
}

/// The card's counters, from amdgpu sysfs — file reads, nothing submitted to the GPU.
struct GpuSysfs {
    dev: std::path::PathBuf,
    hwmon: Option<std::path::PathBuf>,
    name: String,
}

fn read_trim(p: std::path::PathBuf) -> Option<String> {
    std::fs::read_to_string(p)
        .ok()
        .map(|s| s.trim().to_string())
}

fn read_u64(p: std::path::PathBuf) -> Option<u64> {
    read_trim(p)?.parse().ok()
}

impl GpuSysfs {
    /// The amdgpu card with the most VRAM (this repo targets the one card: the RX 7900 XTX).
    fn discover() -> Option<GpuSysfs> {
        let drm = std::fs::read_dir("/sys/class/drm").ok()?;
        let mut best: Option<(u64, GpuSysfs)> = None;
        for e in drm.flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            // card0, card1, ... — the connector dirs (card1-DP-1) are out
            if !name.starts_with("card") || name[4..].contains('-') {
                continue;
            }
            let dev = std::path::PathBuf::from("/sys/class/drm")
                .join(&name)
                .join("device");
            let Some(uevent) = read_trim(dev.join("uevent")) else {
                continue;
            };
            if !uevent.lines().any(|l| l == "DRIVER=amdgpu") {
                continue;
            }
            let vram = read_u64(dev.join("mem_info_vram_total")).unwrap_or(0);
            let hwmon = std::fs::read_dir(dev.join("hwmon")).ok().and_then(|d| {
                d.flatten()
                    .map(|h| h.path())
                    .find(|p| p.join("power1_average").exists())
            });
            let pci = uevent
                .lines()
                .find_map(|l| l.strip_prefix("PCI_ID="))
                .unwrap_or("????");
            let named = if pci == "1002:744C" {
                "RX 7900 XTX".to_string()
            } else {
                format!("AMD GPU {pci}")
            };
            if best.as_ref().is_none_or(|(v, _)| vram > *v) {
                best = Some((
                    vram,
                    GpuSysfs {
                        dev,
                        hwmon,
                        name: named,
                    },
                ));
            }
        }
        best.map(|(_, g)| g)
    }

    /// (power W, power cap W, VRAM used GiB, VRAM total GiB, busy %, temps (edge, junction) °C,
    /// fan rpm, clock MHz) — every field optional; the panel shows what the card reports.
    fn sample(&self) -> Sample {
        let mut s = Sample::default();
        let d = &self.dev;
        s.busy = read_u64(d.join("gpu_busy_percent")).map(|v| v.min(100) as u8);
        if let (Some(u), Some(t)) = (
            read_u64(d.join("mem_info_vram_used")),
            read_u64(d.join("mem_info_vram_total")),
        ) && t > 0
        {
            s.vram = Some((u as f64 / (1 << 30) as f64, t as f64 / (1 << 30) as f64));
        }
        if let Some(h) = &self.hwmon {
            if let (Some(w), Some(c)) = (
                read_u64(h.join("power1_average")),
                read_u64(h.join("power1_cap")),
            ) {
                s.power = Some((w as f64 / 1e6, c as f64 / 1e6));
            }
            let edge = read_u64(h.join("temp1_input")).map(|m| m / 1000);
            let junction = read_u64(h.join("temp2_input")).map(|m| m / 1000);
            if edge.is_some() || junction.is_some() {
                s.temps = Some((edge, junction));
                s.temp_labels = Some((
                    read_trim(h.join("temp1_label")).unwrap_or_else(|| "edge".into()),
                    read_trim(h.join("temp2_label")).unwrap_or_else(|| "junction".into()),
                ));
            }
            s.fan = read_u64(h.join("fan1_input"));
            s.mhz = read_u64(h.join("freq1_input")).map(|f| f / 1_000_000);
        }
        s
    }
}

#[derive(Default)]
struct Sample {
    busy: Option<u8>,
    vram: Option<(f64, f64)>,
    power: Option<(f64, f64)>,
    temps: Option<(Option<u64>, Option<u64>)>,
    temp_labels: Option<(String, String)>,
    fan: Option<u64>,
    mhz: Option<u64>,
}

/// The HUD thread's handle: stop it with the flag (it restores the terminal), or send `x`.
pub fn spawn(
    state: Arc<Mutex<HudState>>,
    shutdown: Sender<()>,
    stop: Arc<AtomicBool>,
) -> std::thread::JoinHandle<()> {
    std::thread::Builder::new()
        .name("hud".into())
        .spawn(move || run(state, shutdown, stop))
        .expect("the hud thread spawns")
}

fn run(state: Arc<Mutex<HudState>>, shutdown: Sender<()>, stop: Arc<AtomicBool>) {
    let tty = unsafe { libc::isatty(0) == 1 && libc::isatty(1) == 1 };
    // raw stdin while the HUD lives: no canonical mode, no echo, Ctrl-C still a signal
    let saved = if tty {
        let mut t = std::mem::MaybeUninit::uninit();
        if unsafe { libc::tcgetattr(0, t.as_mut_ptr()) } != 0 {
            None
        } else {
            let orig = unsafe { t.assume_init() };
            let mut raw = orig;
            unsafe { libc::cfmakeraw(&mut raw) };
            raw.c_lflag |= libc::ISIG; // Ctrl-C / Ctrl-Z keep working
            raw.c_cc[libc::VMIN] = 0; // a read without input returns after VTIME
            raw.c_cc[libc::VTIME] = 1; // … after 100 ms: the redraw tick
            if unsafe { libc::tcsetattr(0, libc::TCSANOW, &raw) } == 0 {
                Some(orig)
            } else {
                None
            }
        }
    } else {
        None
    };
    let mut out = std::io::stdout();
    if tty {
        let _ = out.write_all(b"\x1b[?1049h\x1b[?25l\x1b[2J");
        let _ = out.flush();
    }
    // the jolt at a phase switch: log lines written behind this screen scroll it, so with the HUD
    // up, stderr goes to a file instead — the screen keeps its one stable frame
    let _log = if tty {
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open("/tmp/amd-engine-server-hud.log")
            .ok()
            .and_then(|f| {
                let ok = unsafe { libc::dup2(f.as_raw_fd(), libc::STDERR_FILENO) } == 0;
                ok.then_some(f)
            })
    } else {
        None
    };
    let gpu = GpuSysfs::discover();
    let started = Instant::now();
    let mut rate_hist: VecDeque<(Instant, u64)> = VecDeque::new();
    let mut live = 0.0f64;
    let mut busy_hist: Hist = Hist::default();
    let mut power_hist: Hist = Hist::default();
    let mut vram_hist: Hist = Hist::default();
    let mut debug = false;
    let mut graphs = true;
    let mut help = false;
    let mut visible = true;
    let mut frame = 0u32;
    // the frame's share of the terminal's width (TODO U3): `+` / `-` move it, `0` fills the width
    let mut zoom = 1.0f64;
    // the time zoom (TODO U5): `tzoom` samples of history per chart column. `<` doubles it (the
    // chart covers more time, each column the loudest of the samples it spans), `>` halves it
    // (the recent history stretches over the columns); `0` puts both zooms back to 1 — one
    // column, one sample. Powers of two from 1/8 to 64.
    let mut tzoom = 1.0f64;
    // the decode rate's history, for the rate chart: one sample every second frame, like the card's
    let mut rate_chart: Hist = Hist::default();
    // the context window's fill and the junction temperature, for the 3×2 grid
    let mut ctx_hist: Hist = Hist::default();
    let mut temp_hist: Hist = Hist::default();
    while !stop.load(Ordering::Relaxed) {
        // one read blocks at most 100 ms: the tick of the screen
        if tty {
            let mut buf = [0u8; 16];
            let n = unsafe { libc::read(0, buf.as_mut_ptr().cast(), buf.len()) };
            for &b in &buf[..n.max(0) as usize] {
                match b {
                    b'd' => {
                        debug = !debug;
                        help = false;
                    }
                    b'g' => graphs = !graphs,
                    b'h' | b'?' => {
                        help = !help;
                        debug = false;
                    }
                    b'+' | b'=' => zoom = (zoom + 0.1).min(1.0),
                    b'-' => zoom = (zoom - 0.1).max(0.3),
                    b'<' => tzoom = (tzoom * 2.0).min(64.0),
                    b'>' => tzoom = (tzoom / 2.0).max(0.125),
                    b'0' => {
                        zoom = 1.0;
                        tzoom = 1.0;
                    }
                    b'q' => {
                        visible = !visible;
                        if !visible && tty {
                            let _ = out.write_all(b"\x1b[?25l");
                            let _ = out.write_all(
                                "hud: hidden — press q to show it again, x stops the server, Ctrl-C too\r\n"
                                    .as_bytes(),
                            );
                            let _ = out.flush();
                        }
                    }
                    b'x' => {
                        let _ = shutdown.try_send(());
                        break;
                    }
                    _ => {}
                }
            }
        } else {
            std::thread::sleep(Duration::from_millis(200));
        }
        frame += 1;
        // the live rate: tokens over the last ~1.2 s, eased
        let now = Instant::now();
        let snap = {
            let s = state.lock().unwrap_or_else(PoisonError::into_inner);
            Snap {
                phase: s.phase,
                error: s.error.clone(),
                model_loaded: s.model_loaded,
                predicted_total: s.predicted_total,
                prompt_total: s.prompt_total,
                requests_done: s.requests_done,
                requests_failed: s.requests_failed,
                req_max: s.req_max,
                req_tokens: s.req_tokens,
                req_prompt: s.req_prompt,
                ctx: s.ctx,
                last_request: s.last_request.clone(),
                memory_report: s.memory_report.clone(),
                events: s.events.iter().cloned().collect(),
                config: s.config.clone(),
                model: s.model.clone(),
                vision: s.vision.clone(),
            }
        };
        if snap.phase == Phase::Prefill || snap.phase == Phase::Decode {
            rate_hist.push_back((now, snap.predicted_total));
            while let Some(&(t, _)) = rate_hist.front() {
                if now.duration_since(t) > Duration::from_millis(1200) {
                    rate_hist.pop_front();
                } else {
                    break;
                }
            }
            if let Some(&(t0, v0)) = rate_hist.front() {
                let dt = now.duration_since(t0).as_secs_f64().max(0.05);
                let inst = (snap.predicted_total.saturating_sub(v0)) as f64 / dt;
                live = if live == 0.0 {
                    inst
                } else {
                    live * 0.7 + inst * 0.3
                };
            }
        } else {
            live = 0.0;
            rate_hist.clear();
        }
        // the histories: every second frame (~5 Hz), one column per sample at the frame's width;
        // the rate chart keeps the idle zeros too, so the bursts read against the silence. The cap
        // pops the front — `truncate` would eat the back and freeze the newest sample out
        if frame.is_multiple_of(2) {
            rate_chart.push(live);
            // the context fill follows the request; idle, it holds its last value (the CONTEXT
            // row keeps showing the last request the same way)
            match snap.phase {
                Phase::Prefill | Phase::Decode if snap.ctx > 0 => {
                    let fill = ((snap.req_prompt + snap.req_tokens) as f64 / snap.ctx as f64
                        * 100.0)
                        .min(100.0);
                    ctx_hist.push(fill);
                }
                _ => {
                    // idle: hold the last fill — or 0 before the first request ever ran, so the
                    // CONTEXT chart is on the grid from the first frame and the 3×2 never gapes
                    ctx_hist.push(ctx_hist.vals.last().copied().unwrap_or(0.0));
                }
            }
            if let Some(g) = &gpu {
                let s = g.sample();
                if let Some(b) = s.busy {
                    busy_hist.push(b as f64);
                }
                if let Some((w, _)) = s.power {
                    power_hist.push(w.round());
                }
                if let Some((u, _)) = s.vram {
                    vram_hist.push(u);
                }
                if let Some((_, Some(j))) = s.temps {
                    temp_hist.push(j as f64);
                }
            }
        }
        if visible && tty {
            let gpu_sample = gpu.as_ref().map(GpuSysfs::sample);
            let _ = draw(
                &mut out,
                &snap,
                gpu.as_ref().map(|g| g.name.as_str()),
                gpu_sample.as_ref(),
                &busy_hist,
                &power_hist,
                &vram_hist,
                &ctx_hist,
                &temp_hist,
                &rate_chart,
                live,
                started.elapsed(),
                debug,
                graphs,
                help,
                frame,
                zoom,
                tzoom,
            );
        }
    }
    if tty {
        let _ = out.write_all(b"\x1b[?1049l\x1b[?25h");
        let _ = out.flush();
    }
    if let Some(t) = saved {
        unsafe { libc::tcsetattr(0, libc::TCSANOW, &t) };
    }
}

/// What one redraw reads out of the shared state.
pub(super) struct Snap {
    phase: Phase,
    error: Option<String>,
    model_loaded: bool,
    predicted_total: u64,
    prompt_total: u64,
    requests_done: u64,
    requests_failed: u64,
    req_max: u64,
    req_tokens: u64,
    req_prompt: u64,
    ctx: u64,
    last_request: Option<GenStats>,
    memory_report: Option<String>,
    events: Vec<String>,
    config: String,
    model: String,
    vision: String,
}

// ── the screen ────────────────────────────────────────────────────────────────

pub(super) const RST: &str = "\x1b[0m";
pub(super) const DIM: &str = "\x1b[2m";
const BOLD: &str = "\x1b[1m";
const CYAN: &str = "\x1b[36m";
const MAG: &str = "\x1b[35m";
const GRN: &str = "\x1b[32m";
const YLW: &str = "\x1b[33m";
const RED: &str = "\x1b[31m";

/// The terminal's size, queried every redraw — a resize is picked up at once. 80×24 when unknown.
fn term_size() -> (usize, usize) {
    let mut ws = std::mem::MaybeUninit::<libc::winsize>::uninit();
    if unsafe { libc::ioctl(1, libc::TIOCGWINSZ, ws.as_mut_ptr()) } == 0 {
        let ws = unsafe { ws.assume_init() };
        if ws.ws_row > 0 && ws.ws_col > 0 {
            return (ws.ws_row as usize, ws.ws_col as usize);
        }
    }
    (24, 80)
}

/// The visible width of a string: the ANSI color escapes do not take columns.
fn vis(s: &str) -> usize {
    let mut n = 0;
    let mut esc = false;
    for c in s.chars() {
        if esc {
            if c.is_ascii_alphabetic() {
                esc = false;
            }
            continue;
        }
        if c == '\x1b' {
            esc = true;
            continue;
        }
        n += 1;
    }
    n
}

/// One screen row: a left column and a right one, both inside the frame of width `w`.
pub(super) fn two(l: &str, r: &str, w: usize) -> String {
    let pad = w.saturating_sub(vis(l) + vis(r) + 2).max(1);
    format!("{l}{}{r}", " ".repeat(pad))
}

fn top(a: &str, b: &str, w: usize) -> String {
    format!("{CYAN}{a}{}{b}{RST}", "─".repeat(w))
}

pub(super) fn comma(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

fn hms(d: Duration) -> String {
    let s = d.as_secs();
    if s >= 86400 {
        format!(
            "{}d {:02}:{:02}:{:02}",
            s / 86400,
            s % 86400 / 3600,
            s % 3600 / 60,
            s % 60
        )
    } else {
        format!("{:02}:{:02}:{:02}", s / 3600, s % 3600 / 60, s % 60)
    }
}

/// The local date and time (the shell's clock, not the engine's).
fn clock() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs() as i64);
    let mut tm = std::mem::MaybeUninit::uninit();
    if unsafe { libc::localtime_r(&secs, tm.as_mut_ptr()) }.is_null() {
        return String::new();
    }
    let tm = unsafe { tm.assume_init() };
    let days = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
    format!(
        "{:04}-{:02}-{:02} {} {:02}:{:02}:{:02}",
        tm.tm_year + 1900,
        tm.tm_mon + 1,
        tm.tm_mday,
        days.get(tm.tm_wday.max(0) as usize).copied().unwrap_or("?"),
        tm.tm_hour,
        tm.tm_min,
        tm.tm_sec
    )
}

/// A fill bar: filled cells over `width`, colored by how full it is.
pub(super) fn bar(frac: f64, width: usize) -> String {
    let frac = frac.clamp(0.0, 1.0);
    let filled = (frac * width as f64).round() as usize;
    let c = if frac > 0.9 {
        RED
    } else if frac > 0.75 {
        YLW
    } else {
        CYAN
    };
    format!(
        "{c}{}{DIM}{}{RST}",
        "█".repeat(filled),
        "░".repeat(width - filled)
    )
}

/// The histories keep this many samples (~27 min at 5 Hz) — the time zoom (`<` / `>`, TODO U5)
/// compresses up to 64 samples into a column, so a wide frame can ask for more than a 512-sample
/// ring ever held; the charts scroll forever rather than running dry.
const HIST: usize = 8192;

/// One history sample: newest at the back, oldest dropped past the cap. `drain(..k)` shifts the
/// front off — a `VecDeque::truncate` would eat the back and freeze the newest sample out.
fn push_hist(dq: &mut Vec<f64>, v: f64) {
    dq.push(v);
    if dq.len() > HIST {
        dq.drain(..dq.len() - HIST);
    }
}

/// One history series: the ring of recent samples plus the **absolute** min and max since the HUD
/// started — the range above a chart is this, not the slice the ring (or the frame) happens to
/// show, so it never drifts as old samples scroll out (TODO U5).
#[derive(Default)]
struct Hist {
    vals: Vec<f64>,
    min: f64,
    max: f64,
    /// No sample yet: the range starts at the first one, not at ±∞.
    seen: bool,
}

impl Hist {
    fn push(&mut self, v: f64) {
        push_hist(&mut self.vals, v);
        if !self.seen {
            (self.min, self.max, self.seen) = (v, v, true);
        } else {
            self.min = self.min.min(v);
            self.max = self.max.max(v);
        }
    }
    fn last(&self) -> f64 {
        self.vals.last().copied().unwrap_or(0.0)
    }
}

/// Truncate a string to `n` visible columns (ANSI escapes do not count), closing an open escape.
fn clip(s: &str, n: usize) -> String {
    let mut out = String::new();
    let mut seen = 0;
    let mut esc = false;
    for c in s.chars() {
        if esc {
            out.push(c);
            if c.is_ascii_alphabetic() {
                esc = false;
            }
            continue;
        }
        if c == '\x1b' {
            esc = true;
            out.push(c);
            continue;
        }
        if seen >= n {
            break;
        }
        out.push(c);
        seen += 1;
    }
    if esc {
        out.push_str("\x1b[0m");
    }
    out
}

fn rate_color(v: f64) -> &'static str {
    if v >= 300.0 {
        GRN
    } else if v >= 150.0 {
        YLW
    } else {
        CYAN
    }
}

#[allow(clippy::too_many_arguments)]
fn draw(
    out: &mut impl Write,
    snap: &Snap,
    gpu_name: Option<&str>,
    gpu: Option<&Sample>,
    busy_hist: &Hist,
    power_hist: &Hist,
    vram_hist: &Hist,
    ctx_hist: &Hist,
    temp_hist: &Hist,
    rate_chart: &Hist,
    live: f64,
    uptime: Duration,
    debug: bool,
    graphs: bool,
    help: bool,
    frame: u32,
    zoom: f64,
    tzoom: f64,
) -> std::io::Result<()> {
    // the frame fills the terminal's width (`zoom` of it) and the graphs take the height left
    let (rows, cols) = term_size();
    let w = ((((cols.saturating_sub(2)) as f64) * zoom).round() as usize).clamp(20, cols);
    let mut l: Vec<String> = Vec::with_capacity(64);
    l.push(top("╭", "╮", w));
    let clk = clock();
    let title = "  ◈ MAD-ENGINE · CONTROL CENTER";
    l.push(format!(
        "{title}{}{DIM}{clk}{RST}",
        " ".repeat(w.saturating_sub(vis(title) + clk.chars().count()))
    ));
    l.push(top("├", "┤", w));
    // engine status + the running request's throughput
    let (chip, chip_col) = match snap.phase {
        Phase::Idle if snap.model_loaded => ("● online · idle", GRN),
        Phase::Idle => ("○ ready · model not loaded", DIM),
        Phase::Loading => ("◐ loading model…", YLW),
        Phase::Prefill => ("◉ prefill — prompt pass", YLW),
        Phase::Decode => (
            if (frame / 5).is_multiple_of(2) {
                "◉ decoding"
            } else {
                "● decoding"
            },
            GRN,
        ),
        Phase::Error => ("✕ error", RED),
    };
    let bold = if snap.phase == Phase::Decode || snap.phase == Phase::Prefill {
        BOLD
    } else {
        ""
    };
    l.push(two(
        &format!("  {DIM}ENGINE{RST}   {bold}{chip_col}{chip}{RST}"),
        &format!("{DIM}{}{RST}", snap.config),
        w,
    ));
    if snap.phase == Phase::Error
        && let Some(e) = &snap.error
    {
        let e: String = e.chars().take(w.saturating_sub(10)).collect();
        l.push(format!("  {RED}✕ {e}{RST}"));
    }
    // the live speed, then the session's cumulative tokens
    let speed = match snap.phase {
        Phase::Decode => format!(
            "{BOLD}{}{:>7.1} tok/s{RST} {DIM}live{RST}",
            rate_color(live),
            live
        ),
        Phase::Prefill => format!("{YLW}{BOLD}prefill …{RST}"),
        _ => match &snap.last_request {
            Some(g) if g.predicted_s > 0.0 => format!(
                "{DIM}{:>7.1} tok/s · last request{RST}",
                g.predicted_n as f64 / g.predicted_s
            ),
            _ => format!("{DIM}    — · idle{RST}"),
        },
    };
    l.push(two(
        &format!("  {DIM}SPEED{RST}    {speed}"),
        &format!("{DIM}uptime {}{RST}", hms(uptime)),
        w,
    ));
    l.push(two(
        &format!(
            "  {DIM}TOKENS{RST}   {BOLD}{}{RST} generated · {} prompt",
            comma(snap.predicted_total),
            comma(snap.prompt_total)
        ),
        &format!(
            "{} done · {} failed",
            comma(snap.requests_done),
            snap.requests_failed
        ),
        w,
    ));
    // the request in flight: how far it has got
    match snap.phase {
        Phase::Prefill | Phase::Decode => {
            let frac = if snap.req_max > 0 {
                (snap.req_tokens as f64 / snap.req_max as f64).clamp(0.0, 1.0)
            } else {
                0.0
            };
            l.push(two(
                &format!(
                    "  {DIM}REQUEST{RST}  {} {:.0}%",
                    bar(frac, (w / 4).clamp(20, 80)),
                    frac * 100.0
                ),
                &format!(
                    "{} / {} tokens",
                    comma(snap.req_tokens),
                    comma(snap.req_max)
                ),
                w,
            ));
        }
        _ => l.push(format!(
            "  {DIM}REQUEST{RST}  idle{}",
            if snap.model_loaded {
                ""
            } else {
                " — the next request loads the model"
            }
        )),
    }
    // the context window's fill: the prompt plus what the request has written, of `--ctx`
    l.push(ctx::row(snap, w));
    // the model this server reports, and whether the vision projector is on
    l.push(two(
        &format!(
            "  {DIM}MODEL{RST}     {}",
            if snap.model.is_empty() {
                format!("{DIM}resolving…{RST}")
            } else {
                snap.model.clone()
            }
        ),
        &format!("{DIM}vision{RST}  {}", snap.vision),
        w,
    ));
    // the card
    l.push(top("├", "┤", w));
    match gpu {
        Some(s) => {
            let name = gpu_name.unwrap_or("GPU");
            let pw = match s.power {
                Some((w, c)) => format!("{BOLD}{:.0} W{RST} {DIM}/ {:.0} W{RST}", w, c),
                None => format!("{DIM}power —{RST}"),
            };
            l.push(two(&format!("  {DIM}GPU{RST}      {name}"), &pw, w));
            match s.vram {
                Some((u, t)) => {
                    let frac = u / t;
                    l.push(two(
                        &format!(
                            "  {DIM}VRAM{RST}     {} {:.1}/{:.1} GiB",
                            bar(frac, (w / 5).clamp(16, 64)),
                            u,
                            t
                        ),
                        &format!(
                            "{DIM}{}{RST}",
                            match s.busy {
                                Some(b) => format!("busy {b} %"),
                                None => "busy —".into(),
                            }
                        ),
                        w,
                    ));
                }
                None => l.push(format!("  {DIM}VRAM{RST}     —")),
            }
            let mut card = String::from("  CARD     ");
            if let Some((Some(e), Some(j))) = s.temps {
                let (le, lj) = s
                    .temp_labels
                    .as_ref()
                    .map(|(a, b)| (a.as_str(), b.as_str()))
                    .unwrap_or(("edge", "junction"));
                card.push_str(&format!("{DIM}{e} °C {le} · {j} °C {lj}{RST}"));
            }
            if let Some(f) = s.fan {
                card.push_str(&format!(" {DIM}· {f} rpm{RST}"));
            }
            if let Some(m) = s.mhz {
                card.push_str(&format!(" {DIM}· {m} MHz{RST}"));
            }
            l.push(card);
        }
        None => l.push(format!("  {DIM}GPU{RST}      no amdgpu card found")),
    }
    // the history windows as a 2×2 grid — GPU load, card power, decode rate, VRAM — two to a row,
    // each half the frame's width. The height is what the terminal has left after the frame, the
    // separator, the bottom border and the hotkey footer: that footer row is reserved, so the
    // hotkeys are never clipped away (the panels opened below reserve their header rows and may be
    // the part a small terminal clips)
    if graphs {
        let reserve = usize::from(debug) * 3 + usize::from(help) * 9;
        let fixed = 15 + usize::from(snap.phase == Phase::Error && snap.error.is_some());
        // the rows left for the grid after the frame, the separators, the bottom border and the
        // hotkey footer (that footer row is reserved, so the hotkeys are never clipped away)
        let avail = rows.saturating_sub(fixed + reserve);
        // a terminal with no room for the grid at all keeps the frame and the hotkey footer
        if avail >= 6 {
            let charts = specs::specs(
                busy_hist, vram_hist, power_hist, ctx_hist, rate_chart, temp_hist, live,
            );
            l.push(top("├", "┤", w));
            if avail >= 8 && w >= 26 {
                // the 3×2 grid: GPU load, VRAM and card power over the context window's fill, the
                // decode rate and the junction temperature. Two rows of (title + trace + ruler) and
                // two separators; the scales are fixed with their grid lines drawn through
                charts::push(&mut l, &charts, 3, (avail - 6) / 2, tzoom, w, true);
            } else {
                // the narrow fallback: the four original charts, two to a row, no rulers
                let want = ["load", "power", "decode", "vram"];
                let owned: Vec<charts::Chart> = want
                    .iter()
                    .filter_map(|id| charts.iter().find(|c| c.id == *id))
                    .map(|c| charts::Chart {
                        id: c.id,
                        title: c.title.clone(),
                        hist: c.hist,
                        max: c.max,
                        grid: c.grid,
                        color: c.color,
                    })
                    .collect();
                charts::push(&mut l, &owned, 2, (avail - 2) / 2, tzoom, w, false);
            }
        }
    }
    l.push(top("╰", "╯", w));
    let key = |on: bool, k: &str, label: &str| {
        if on {
            format!("{MAG}{BOLD}[{k}]{RST} {label}")
        } else {
            format!("{DIM}[{k}]{RST} {label}")
        }
    };
    let mut foot = format!(
        "  {}   {}   {}   {}   {}   {DIM}[+ - 0]{RST} zoom {:.0} %   {DIM}[< >]{RST} time ×{tzoom}",
        key(debug, "d", "debug"),
        key(graphs, "g", "graphs"),
        key(help, "h", "help"),
        key(false, "q", "hide"),
        key(false, "x", "stop"),
        zoom * 100.0,
    );
    // 0.5 and 0.25 read better as fractions than as 0.5× / 0.25× noise
    if tzoom < 1.0 {
        foot = foot.replace(&format!("×{tzoom}"), &format!("×1/{}", 1.0 / tzoom));
    }
    l.push(foot);
    if debug {
        l.push(top("├", "┤", w));
        l.push(format!("  {MAG}{BOLD}DEBUG{RST}"));
        match &snap.last_request {
            Some(g) => {
                let acc = if g.draft_n > 0 {
                    g.draft_n_accepted as f64 * 100.0 / g.draft_n as f64
                } else {
                    0.0
                };
                l.push(format!(
                    "  {DIM}last request{RST}  prompt {} tok · {} tok/s · gen {} tok · {:.2} s total",
                    comma((g.prompt_n + g.cache_n) as u64),
                    if g.prompt_s > 0.0 {
                        format!("{}", g.prompt_n as f64 / g.prompt_s)
                    } else {
                        "—".into()
                    },
                    comma(g.predicted_n as u64),
                    g.total_s
                ));
                l.push(format!(
                    "  {DIM}             {RST}  drafts {} · accepted {acc:.1} % · first token {:.2} s · short-miss {}",
                    g.draft_n, g.first_s, g.short_miss
                ));
            }
            None => l.push(format!("  {DIM}last request  none yet{RST}")),
        }
        for e in &snap.events {
            l.push(format!("  {DIM}·{RST} {e}"));
        }
        if let Some(r) = &snap.memory_report {
            for line in r.lines() {
                l.push(format!("  {DIM}{line}{RST}"));
            }
        } else {
            l.push(format!(
                "  {DIM}memory report: the model is not loaded yet{RST}"
            ));
        }
    }
    if help {
        help_panel::panel(&mut l, w);
    }
    // a small terminal clips the panels rather than scrolling them away
    l.truncate(rows.max(1));
    let mut buf = String::with_capacity(8192);
    for (i, line) in l.iter().enumerate() {
        buf.push_str("\x1b[");
        buf.push_str(&(i + 1).to_string());
        buf.push_str(";1H");
        buf.push_str(line);
        buf.push_str("\x1b[0K");
    }
    // wipe any lines a taller previous frame left below
    buf.push_str(&format!("\x1b[{};1H\x1b[0K\x1b[J", l.len() + 1));
    out.write_all(buf.as_bytes())?;
    out.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn push_hist_keeps_the_newest_samples() {
        // the freeze regression: `truncate` eats the back of a VecDeque, so `push_back` +
        // `truncate(cap)` dropped the sample just pushed and the chart froze at `cap` samples.
        // The ring must keep exactly the last HIST, newest included.
        let mut h: Vec<f64> = Vec::new();
        for i in 0..HIST + 100 {
            push_hist(&mut h, i as f64);
        }
        assert_eq!(h.len(), HIST);
        assert_eq!(*h.last().unwrap(), (HIST + 99) as f64); // the newest sample survives
        assert_eq!(h[0], 100.0); // everything past the cap is gone, oldest first
    }

    #[test]
    fn hist_tracks_the_absolute_range() {
        // the range above a chart is the absolute min–max since the HUD started, not the ring's:
        // samples past the ring's cap keep their min/max on the record
        let mut h = Hist::default();
        assert!(!h.seen && h.vals.is_empty());
        for i in 0..HIST + 50 {
            h.push(i as f64);
        }
        assert_eq!(h.vals.len(), HIST); // the ring is capped …
        assert_eq!(h.min, 0.0); // … but the range is not: the first sample was 0
        assert_eq!(h.max, (HIST + 49) as f64); // and the newest sample counts
        h.push(-3.0);
        assert_eq!((h.min, h.max), (-3.0, (HIST + 49) as f64));
        assert_eq!(h.last(), -3.0);
    }
}
