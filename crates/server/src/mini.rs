//! The MiniCPM serving route (phase 7, research/01 §13): the same HTTP layer with the MiniCPM
//! worker instead of the Qwen4 one. `main` dispatches here when the `--model` GGUF is a
//! `qwen35moe` (MiniCPM-V 4.7); the Qwen4-only knobs are refused rather than silently ignored.

use server::api::{App, VisionApi, VisionTower, router};
use server::mini_worker::MiniOptions;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

/// Qwen4-engine knobs with no meaning on the MiniCPM worker.
const QWEN4_ONLY: &[&str] = &[
    "--spec",
    "--no-margins",
    "--margins",
    "--suffix",
    "--no-suffix",
    "--call-margins",
    "--no-call-margins",
    "--spec-adaptive",
    "--shortlist",
    "--park",
    "--park-budget",
    "--host-cache-budget",
    "--host-expert-layers",
    "--lora",
    "--ngram",
    "--mtp-q4k",
    "--prefill",
    "--prefill-chunk",
    "--kv",
    "--kv-hot",
    "--seqs",
    "--expert-heat",
];

/// `--device` selection, then the MiniCPM branch. `true` = this process is the MiniCPM route
/// (it served, or `--print-config` returned); the caller must not go on with the Qwen4 setup.
pub fn route(a: &[String]) -> bool {
    let arg = |k: &str| {
        crate::args::options(a)
            .find(|(key, _)| *key == k)
            .and_then(|(_, v)| v.map(str::to_owned))
    };
    if let Some(d) = arg("--device") {
        gpu::select_device(&d);
    }
    match model_path(arg("--model").as_deref()) {
        Some(path) => {
            serve(path, a);
            true
        }
        None => false,
    }
}

/// The `--model` GGUF when it is a MiniCPM-V (arch `qwen35moe`), as the CLI detects it.
pub fn model_path(explicit: Option<&str>) -> Option<PathBuf> {
    let path = match explicit {
        Some(p) => PathBuf::from(p),
        None => model::gguf::locate::find_model().ok()?,
    };
    let arch = model::gguf::Model::open(&path)
        .ok()
        .and_then(|m| m.kv_str("general.architecture").ok().map(str::to_string))?;
    (arch == "qwen35moe").then_some(path)
}

/// Parses the MiniCPM route's own options, builds the `App` and serves until the end.
pub fn serve(path: PathBuf, a: &[String]) {
    let arg = |k: &str| {
        crate::args::options(a)
            .find(|(key, _)| *key == k)
            .and_then(|(_, v)| v.map(str::to_owned))
    };
    let flag = |k: &str| crate::args::options(a).any(|(key, _)| key == k);
    let parsed = |k: &str, d: &str| arg(k).unwrap_or_else(|| d.to_string());
    for k in QWEN4_ONLY {
        if a.iter().any(|x| x == k) {
            crate::die(format!("{k}: the MiniCPM engine does not take it"));
        }
    }
    let ctx: u32 = parsed("--ctx", "4096")
        .parse()
        .unwrap_or_else(|_| crate::die("--ctx: a number".into()));
    if ctx == 0 || ctx > engine::minicpm::MAX_CTX {
        crate::die(format!(
            "--ctx {ctx}: 1 to {} on the MiniCPM engine",
            engine::minicpm::MAX_CTX
        ));
    }
    let drafter = arg("--drafter").map(PathBuf::from);
    let has_drafter = drafter.is_some();
    // the image inputs: the mmproj names the canvas tower (research/01 §13)
    let images = crate::mmproj::plan(a, ctx).unwrap_or_else(|e| crate::die(e));
    // the batch cap (item 9): sequence slots of one interleaved forward; 1 = the serialized worker
    let batch = match arg("--batch") {
        Some(v) => v.parse::<u32>().unwrap_or_else(|e| crate::die(format!("--batch: {e}"))),
        None => 1,
    };
    if batch == 0 || batch > engine::minicpm::WIN_COLS {
        crate::die(format!(
            "--batch {batch}: 1 to {} on the MiniCPM engine",
            engine::minicpm::WIN_COLS
        ));
    }
    // the coalescing window (research/01 §20): after the first arrival the drain waits this long
    // for the requests arriving together, so the first batch fills the cap instead of one request
    // running a whole generation solo. 8 ms with --batch > 1 by default; 0 (or no batch) = at once
    let coalesce_ms = match arg("--coalesce") {
        Some(v) => v.parse::<u64>().unwrap_or_else(|e| crate::die(format!("--coalesce: {e}"))),
        None if batch > 1 => 8,
        _ => 0,
    };
    let coalesce = (coalesce_ms > 0).then(|| std::time::Duration::from_millis(coalesce_ms));
    let mut opt = MiniOptions {
        ctx,
        reserve: 1 << 30,
        idle: crate::args::wait_seconds("--idle-unload", arg("--idle-unload"))
            .unwrap_or_else(|e| crate::die(e)),
        preload: flag("--preload"),
        vision: images.options,
        drafter,
        batch,
        coalesce,
        // the round log (item 3): one JSON line per spec round; an unopenable path is reported
        // by the worker, not fatal
        round_log: arg("--round-log").map(PathBuf::from),
        hud: None,
    };
    // The control center, as on the Qwen4 route: a terminal screen, `x` ends the server.
    let hud_on = if a.iter().any(|x| x == "--no-hud") {
        false
    } else if a.iter().any(|x| x == "--hud") {
        true
    } else {
        unsafe { libc::isatty(0) == 1 && libc::isatty(1) == 1 }
    };
    let hud_state = hud_on.then(|| {
        let config = format!("MiniCPM · ctx {ctx} · port {}", parsed("--port", "8090"));
        Arc::new(std::sync::Mutex::new(server::hud::HudState {
            config,
            ctx: ctx as u64,
            ..Default::default()
        }))
    });
    opt.hud = hud_state.clone();
    let (tx, rx) = std::sync::mpsc::channel();
    let loaded = Arc::new(AtomicBool::new(false));
    let model = model::gguf::Model::open(&path).unwrap_or_else(|e| crate::die(e.to_string()));
    let mut app = App::new(&model, ctx as usize, tx, loaded.clone()).unwrap_or_else(|e| crate::die(e));
    if let Some(id) = arg("--model-id") {
        app.model_id = id;
    }
    if let Some(name) = arg("--alias") {
        app.model_id = name;
    }
    if let Some(v) = &opt.vision {
        let m = model::gguf::Model::open(&v.mmproj).unwrap_or_else(|e| crate::die(e.to_string()));
        let cfg = vision::minicpmv::Config47::from_gguf(&m)
            .unwrap_or_else(|e| crate::die(format!("{}: {e}", v.mmproj.display())));
        app.vision = Some(VisionApi {
            tower: VisionTower::Canvas(cfg),
            min_tokens: images.min,
            max_tokens: images.max,
            strict_max: images.strict_max,
            cap: images.cap,
        });
    }
    // the control center shows the model it reports and whether the canvas tower is on
    if let Some(state) = &hud_state {
        let vision = opt
            .vision
            .as_ref()
            .map(|v| {
                let file = v
                    .mmproj
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| v.mmproj.display().to_string());
                format!("mmproj on · {file}")
            })
            .unwrap_or_else(|| "off".into());
        server::hud::update(&Some(state.clone()), |s| {
            s.model = app.model_id.clone();
            s.vision = vision;
        });
    }
    let number = |k: &str| {
        arg(k).map(|v| {
            v.parse::<f32>()
                .ok()
                .filter(|x| x.is_finite())
                .unwrap_or_else(|| crate::die(format!("{k} {v}: a number")))
        })
    };
    app.defaults = server::api::SamplingOverrides {
        temp: number("--temp"),
        top_p: number("--top-p"),
        top_k: arg("--top-k").map(|v| {
            v.parse()
                .unwrap_or_else(|_| crate::die(format!("--top-k {v}: a whole number")))
        }),
        present: number("--presence-penalty"),
    };
    app.reasoning_budget =
        crate::args::budget(arg("--reasoning-budget")).unwrap_or_else(|e| crate::die(e));
    app.unload_timeout =
        crate::args::wait_seconds("--unload-timeout", arg("--unload-timeout"))
            .unwrap_or_else(|e| crate::die(e));
    app.no_tools_note = flag("--no-tools-note");
    app.stream_whole = flag("--stream-whole");
    app.config = serde_json::json!({
        "engine": "minicpm",
        "mmproj": opt.vision.as_ref().map(|_| true),
        "drafter": has_drafter,
        "image_tokens": opt.vision.as_ref().map(|_| [images.min, images.max, images.cap]),
        "image_strict_max": images.strict_max,
        "reasoning_budget": app.reasoning_budget,
        "no_tools_note": app.no_tools_note,
        "stream_whole": app.stream_whole,
        "ctx": ctx,
        "batch": batch,
        "coalesce_ms": opt.coalesce.map(|d| d.as_millis()),
        "idle_unload_s": opt.idle.map(|d| d.as_secs()),
        "model": path.file_name().map(|n| n.to_string_lossy()),
    });
    if flag("--print-config") {
        println!("{}", serde_json::to_string_pretty(&app.config).unwrap());
        return;
    }
    gpu::validate_device().unwrap_or_else(|e| crate::die(e.to_string()));
    let stopped = app.stopped.clone();
    let eog = app.eog.clone();
    let worker = std::thread::Builder::new()
        .name("engine".into())
        .spawn(move || server::mini_worker::run(rx, path, eog, opt, loaded, stopped))
        .unwrap();
    let (hud_shutdown_tx, mut hud_shutdown_rx) = tokio::sync::mpsc::channel(1);
    let hud_stop = Arc::new(AtomicBool::new(false));
    let mut hud_handle = None;
    if let Some(state) = hud_state {
        hud_handle = Some(server::hud::spawn(state, hud_shutdown_tx, hud_stop.clone()));
    }
    let addr = crate::args::address(&parsed("--host", "127.0.0.1"), &parsed("--port", "8090"));
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        let listener = tokio::net::TcpListener::bind(&addr)
            .await
            .unwrap_or_else(|e| crate::die(format!("cannot listen on {addr}: {e}")));
        if !listener.local_addr().is_ok_and(|a| a.ip().is_loopback()) {
            eprintln!("amd-engine-server: warning: non-loopback listener without authentication. Restrict access to trusted clients.");
        }
        eprintln!("amd-engine-server: listening on http://{addr}");
        let serve = axum::serve(listener, router(Arc::new(app)));
        let mut term =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).unwrap();
        tokio::select! {
            r = serve => r.unwrap(),
            _ = tokio::signal::ctrl_c() => {}
            _ = term.recv() => {}
            _ = hud_shutdown_rx.recv() => {}
        }
    });
    // Dropping the runtime drops every connection: the job channel closes and the worker thread
    // frees the card before the process ends.
    drop(rt);
    worker.join().unwrap();
    hud_stop.store(true, std::sync::atomic::Ordering::Relaxed);
    if let Some(h) = hud_handle {
        let _ = h.join();
    }
}