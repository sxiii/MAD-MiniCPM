//! OpenAI-compatible inference server. See `--help` for options.
//!
//! `--spec 3` takes three margins. `--suffix K` verifies the continuation of a previous
//! match of K ≥ 3 tokens. The default `auto` requires eight tokens in answers and six in
//! tool calls, and skips thinking. `--no-suffix` uses only MTP. In tool calls, auto drafts
//! three tokens with margins 0.5, 1, 2. Use `--call-margins` to change them or
//! `--no-call-margins` to retain the request's depth.
//!
//! `--hud` / `--no-hud` (TODO U1): the control-center screen of the server's own terminal. It runs
//! by default when both stdin and stdout are a terminal; a piped route (llama-swap) never sees it.
//!
//! `--prefill` selects single f16 products (default), split operands (`split`), or
//! single f16 for dense products only (`dense`). `PF_F16` overrides the option.
//! `--round-log FILE` records draft sources, counts, margins and timings as JSONL.
//!
//! `--margins` takes three numbers with `--spec 3` (TODO S2). `--suffix K` (TODO C3): a round whose last
//! K ≥ 3 tokens occurred earlier in the sequence verifies the tokens that followed instead of MTP drafts;
//! `--suffix auto` (TODO C4, the default) by region: never in thinking, from 8 matched tokens in answer
//! text, from 6 inside a tool call; `--no-suffix` = MTP drafts only. With `auto`, MTP rounds inside a tool
//! call draft 3 and verify them by margins 0.5,1,2 (TODO Z6); `--call-margins a,b,c` sets others,
//! `--no-call-margins` keeps the request's depth there too.
//!
//! `--stream-whole`: a streaming answer carries the whole decode in one burst when it ends instead
//! of a delta per few tokens — the client's wall time over the completion tokens is then the outside
//! generation speed, to compare against the `timings` the engine reports.
//!
//! `--mmproj FILE` enables base64 images. Both resize targets default to 1024 tokens.
//! `--image-strict-max` enforces the upper limit. The vision tower streams any weights
//! that do not fit above `--vision-reserve MIB` (minimum 256 MiB) from host memory.
//! Startup reads the tokenizer and template from the model. The first chat request
//! loads the weights after a VRAM budget check unless `--preload` was requested.

mod args;
mod mini;
mod mmproj;
mod ngram;
mod opts;

use server::api::{App, router};
use server::engine_worker;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use opts::die;

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    match args::check(&a).unwrap_or_else(|e| die(e)) {
        args::Early::Help => return print!("{}", args::USAGE),
        args::Early::Version => return println!("amd-engine-server {}", env!("ENGINE_VERSION")),
        args::Early::ListDevices => {
            let all = gpu::devices().unwrap_or_else(|e| die(e.to_string()));
            return all.iter().for_each(|d| println!("{d}"));
        }
        args::Early::Serve => {}
    }
    args::check_prefill_chunk().unwrap_or_else(|e| die(e));
    let arg = |k: &str| {
        args::options(&a)
            .find(|(key, _)| *key == k)
            .and_then(|(_, v)| v.map(str::to_owned))
    };
    let flag = |k: &str| args::options(&a).any(|(key, _)| key == k);
    let parsed = |k: &str, d: &str| arg(k).unwrap_or_else(|| d.to_string());
    // --device, then the MiniCPM-V branch (research/01 §13): its own worker on the same HTTP
    // layer; the Qwen4 option parsing (opts.rs) never sees it
    if mini::route(&a) {
        return;
    }
    let opts::Parsed {
        mut opt,
        ctx_class,
        suffix_arg,
        shortlist,
        resident,
        min_tokens,
        max_tokens,
        strict_max,
        cap,
    } = opts::build(&a);
    let addr = args::address(&parsed("--host", "127.0.0.1"), &parsed("--port", "8090"));
    // The control center (TODO U1): a redrawn screen when the server runs in a terminal; the
    // llama-swap route pipes its output and never sees it. `--hud` / `--no-hud` override the check.
    let hud_on = if a.iter().any(|x| x == "--no-hud") {
        false
    } else if a.iter().any(|x| x == "--hud") {
        true
    } else {
        unsafe { libc::isatty(0) == 1 && libc::isatty(1) == 1 }
    };
    let hud_state = hud_on.then(|| {
        let config = format!(
            "ctx {} · kv {} · spec {} · prefill {} · port {}",
            opt.ctx,
            if opt.kv_q8 { "q8" } else { "f16" },
            opt.depth.drafts(),
            engine::decode::prefill_format().name(),
            addr.rsplit(':').next().unwrap_or("?"),
        );
        Arc::new(std::sync::Mutex::new(server::hud::HudState {
            config,
            ctx: opt.ctx as u64,
            ..Default::default()
        }))
    });
    opt.hud = hud_state.clone();

    let (w, mtp) =
        ngram::load(arg("--model"), arg("--ngram"), flag("--mtp-q4k")).unwrap_or_else(|e| die(e));
    let model_id = arg("--model-id");
    if suffix_arg.as_deref() == Some("auto") {
        let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap_or_else(|e| die(e));
        let id = |s: &str| {
            tok.token_id(s)
                .unwrap_or_else(|| die(format!("no token {s}")))
        };
        opt.suffix = Some(engine::spec::suffix::SuffixPolicy::auto([
            id("<think>"),
            id("</think>"),
            id("<tool_call>"),
            id("</tool_call>"),
        ]));
    }
    if flag("--no-call-margins") {
        if let Some(p) = opt.suffix.as_mut() {
            p.call_depth = None;
        }
    } else if let Some(m) = arg("--call-margins") {
        let v: Vec<f32> = m.split(',').filter_map(|x| x.parse().ok()).collect();
        let (Some(p), &[a, b, c]) = (opt.suffix.as_mut(), v.as_slice()) else {
            die(format!(
                "--call-margins {m}: three numbers, and --suffix auto"
            ));
        };
        if p.marks.is_none() {
            die("--call-margins needs --suffix auto".into());
        }
        p.call_depth = Some(engine::spec::Depth::Margins3([a, b, c]));
    }
    // the online depth cap: every margin policy of this run gains it together
    if flag("--spec-adaptive") {
        opt.depth = opt.depth.adaptive(true);
        if let Some(p) = opt.suffix.as_mut() {
            p.call_depth = p.call_depth.map(|d| d.adaptive(true));
        }
    }
    let (tx, rx) = std::sync::mpsc::channel();
    let loaded = Arc::new(AtomicBool::new(false));
    let mut app =
        App::new(&w.model, opt.ctx as usize, tx, loaded.clone()).unwrap_or_else(|e| die(e));
    if let Some(id) = model_id {
        app.model_id = id;
    }
    app.chunk = opt.chunk.clone();
    if let Some(name) = arg("--alias") {
        app.model_id = name;
    }
    // the control center shows the model it reports and whether the vision projector is on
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
                .unwrap_or_else(|| die(format!("{k} {v}: a number")))
        })
    };
    app.defaults = server::api::SamplingOverrides {
        temp: number("--temp"),
        top_p: number("--top-p"),
        top_k: arg("--top-k").map(|v| {
            v.parse()
                .unwrap_or_else(|_| die(format!("--top-k {v}: a whole number")))
        }),
        present: number("--presence-penalty"),
    };
    app.reasoning_budget = args::budget(arg("--reasoning-budget")).unwrap_or_else(|e| die(e));
    app.unload_timeout =
        args::wait_seconds("--unload-timeout", arg("--unload-timeout")).unwrap_or_else(|e| die(e));
    app.no_tools_note = flag("--no-tools-note");
    app.stream_whole = flag("--stream-whole");
    if let Some(v) = &opt.vision {
        let m = model::gguf::Model::open(&v.mmproj).unwrap_or_else(|e| die(e.to_string()));
        // the mmproj names its tower: qwen3vl's single grid, or MiniCPM-V 4.7's canvas
        let tower = match (
            vision::Config::from_gguf(&m),
            vision::minicpmv::Config47::from_gguf(&m),
        ) {
            (_, Ok(cfg)) => server::api::VisionTower::Canvas(cfg),
            (Ok(cfg), Err(_)) => server::api::VisionTower::Grid(cfg),
            (Err(e), Err(_)) => die(e.to_string()),
        };
        app.vision = Some(server::api::VisionApi {
            tower,
            min_tokens,
            max_tokens,
            strict_max,
            cap,
        });
    }
    let special = app.tok.special_ids();
    let effective = if opt.shortlist == 0 {
        0
    } else {
        engine::decode::Decoder::shortlist_static_len(
            &engine::spec::shortlist_ids(&special, opt.shortlist),
            engine::spec::SHORTLIST_RING,
        )
        .unwrap_or_else(|e| die(format!("--shortlist {shortlist} failed validation. {e}")))
    };
    if effective != opt.shortlist {
        eprintln!("amd-engine-server: --shortlist {shortlist} uses {effective} static tokens");
    }
    let exe = std::env::current_exe().ok();
    app.config = serde_json::json!({
        "ngram": ngram::metadata(&w, flag("--hash-weights")),
        "mtp_q4k": flag("--mtp-q4k"),
        "mmproj": opt.vision.as_ref().map(|_| true),
        "image_tokens": opt.vision.as_ref().map(|_| [min_tokens, max_tokens, cap]),
        "image_strict_max": opt.vision.as_ref().map(|_| strict_max),
        "mtp_block": mtp.name(),
        "reasoning_budget": app.reasoning_budget,
        "no_tools_note": app.no_tools_note,
        "stream_whole": app.stream_whole,
        "kv": if opt.kv_q8 { "q8_0" } else { "f16" },
        "seqs": opt.seqs,
        "host_expert_layers": opt.host_expert_layers,
        "ctx": ctx_class,
        "seq_ctx": opt.ctx,
        "kv_hot": opt.hot,
        "spec_depth": opt.depth.drafts(),
        "spec_adaptive": opt.depth.is_adaptive(),
        "margins": opt.depth.margins(),
        "suffix": opt.suffix.map(|p| p.min_k),
        "call_margins": opt.suffix.and_then(|p| p.call_depth).and_then(|d| d.margins()),
        "shortlist": effective,
        "prefill_chunk_tokens": engine::decode::pf_max(),
        "prefill_format": engine::decode::prefill_format().name(),
        "prefill_scratch_bytes": null,
        "prefill_dense_correction": std::env::var("PF_DENSE_CORRECTION").as_deref().unwrap_or("both"),
        "prefill_expert_correction": std::env::var("PF_EXPERT_CORRECTION").as_deref().unwrap_or("both"),
        "park": opt.park,
        "park_budget_bytes": opt.park_budget,
        "host_cache_budget_bytes": opt.host_cache_budget,
        "resident_host_kv_bytes": resident,
        "idle_unload_s": opt.idle.map(|d| d.as_secs()),
        "round_log": opt.round_log.as_ref().map(|_| true),
        "expert_heat": opt.expert_heat.as_ref().map(|_| true),
        "binary": exe.as_ref().and_then(|p| p.file_name()).map(|n| n.to_string_lossy()),
        "binary_mtime": exe
            .and_then(|p| std::fs::metadata(p).ok()?.modified().ok())
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_secs()),
    });
    if flag("--print-config") {
        println!("{}", serde_json::to_string_pretty(&app.config).unwrap());
        return;
    }
    gpu::validate_device().unwrap_or_else(|e| die(e.to_string()));
    let stopped = app.stopped.clone();
    let eog = app.eog.clone();
    opt.turn_start = app.tok.token_id("<|im_start|>");
    opt.system_role = match app.tok.encode("system", false)[..] {
        [id] => Some(id),
        _ => None,
    };
    let worker = std::thread::Builder::new()
        .name("engine".into())
        .spawn(move || engine_worker::run(rx, w, eog, special, opt, loaded, stopped))
        .unwrap();
    // the control center's thread (TODO U1): `x` on its keyboard ends the server like Ctrl-C
    let (hud_shutdown_tx, mut hud_shutdown_rx) = tokio::sync::mpsc::channel(1);
    let hud_stop = Arc::new(AtomicBool::new(false));
    let mut hud_handle = None;
    if let Some(state) = hud_state {
        hud_handle = Some(server::hud::spawn(state, hud_shutdown_tx, hud_stop.clone()));
    }

    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        let listener = tokio::net::TcpListener::bind(&addr)
            .await
            .unwrap_or_else(|e| die(format!("cannot listen on {addr}: {e}")));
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
    // Dropping the runtime drops every connection: running requests are cancelled, the job channel
    // closes, and the engine thread frees the card before the process ends.
    drop(rt);
    worker.join().unwrap();
    // the HUD thread restores the terminal on its way out (TODO U1)
    hud_stop.store(true, std::sync::atomic::Ordering::Relaxed);
    if let Some(h) = hud_handle {
        let _ = h.join();
    }
}
