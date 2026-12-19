//! The Qwen4 branch's command-line parsing: [`Options::serving`] filled from `argv`.
//! `main.rs` keeps the wiring — model load, app, HUD, worker and runtime. The MiniCPM-V
//! branch never reaches this module ([`crate::mini`] routes it away first, research/01 §13).

use crate::engine_worker::Options;
use crate::{args, mmproj};

/// Report a bad argument the way every parse failure here does, and leave.
pub fn die(msg: String) -> ! {
    eprintln!("amd-engine-server: {msg}");
    std::process::exit(2)
}

/// The parsed options plus the few values the caller still needs after the parse:
/// the requested context class (`opt.ctx` shrinks per sequence), the raw `--suffix`
/// (its `auto` markers resolve once the model file is open), the `--shortlist` as
/// written (error messages), the resident host K/V bytes, and the `--mmproj` token
/// limits (the plan's own `options` land in `opt.vision`).
pub struct Parsed {
    pub opt: Options,
    pub ctx_class: u32,
    pub suffix_arg: Option<String>,
    pub shortlist: String,
    pub resident: u64,
    pub min_tokens: u32,
    pub max_tokens: u32,
    pub strict_max: bool,
    pub cap: u32,
}

pub fn build(a: &[String]) -> Parsed {
    let arg = |k: &str| {
        args::options(&a)
            .find(|(key, _)| *key == k)
            .and_then(|(_, v)| v.map(str::to_owned))
    };
    let flag = |k: &str| args::options(&a).any(|(key, _)| key == k);
    let parsed = |k: &str, d: &str| arg(k).unwrap_or_else(|| d.to_string());
    let mut opt = Options::serving();
    opt.host_expert_layers = parsed("--host-expert-layers", "0")
        .parse()
        .ok()
        .filter(|&n| n <= engine::decode::N_LAYER)
        .unwrap_or_else(|| die("--host-expert-layers: 0 to 40".into()));
    if opt.host_expert_layers > 0 {
        eprintln!(
            "amd-engine-server: experimental host experts in {} layers, expect slower inference",
            opt.host_expert_layers
        );
    }
    opt.ctx = match parsed("--ctx", "131072").as_str() {
        // smaller than every measured configuration: for a desktop that needs the VRAM
        "16384" => 16384,
        "32768" => 32768,
        "65536" => 65536,
        "98304" => 98304,
        "131072" => 131072,
        // tiered K/V cache (TODO T2): the K/V history in host memory, a ring of it on the card
        "262144" => 262144,
        // long windows (TODO LW): the ring shrinks with the context, the host K/V grows with it
        "307200" => 307200,
        "524288" => 524288,
        "1048576" => 1048576,
        o => die(format!(
            "--ctx {o}: 16384, 32768, 65536, 98304, 131072, 262144, 307200, 524288 or 1048576"
        )),
    };
    let kv = arg("--kv");
    opt.kv_q8 = args::kv_format(opt.ctx, kv.as_deref()).unwrap_or_else(|e| die(e));
    // TODO MA2: resident sequences share the card memory of one context
    opt.seqs = match parsed("--seqs", "1").as_str() {
        "1" => 1,
        "2" => 2,
        o => die(format!("--seqs {o}: 1 or 2")),
    };
    let ctx_class = opt.ctx;
    if let Some(value) = arg("--kv-hot") {
        if std::env::var_os("KV_HOT").is_some() {
            die("use either --kv-hot or KV_HOT".into());
        }
        opt.hot = args::kv_hot(ctx_class, &value).unwrap_or_else(|e| die(e));
    } else {
        (opt.ctx, opt.hot) = engine::decode::seq_room(ctx_class, opt.kv_q8, opt.seqs);
    }
    eprintln!(
        "amd-engine-server: --ctx {ctx_class}, KV {} ({}), {} sequence(s), {} tokens each, {} on GPU per sequence",
        if opt.kv_q8 { "q8" } else { "f16" },
        if kv.is_some() { "explicit" } else { "auto" },
        opt.seqs,
        opt.ctx,
        opt.hot
    );
    let n: usize = match parsed("--spec", "2").parse() {
        Ok(d) if d <= 3 => d,
        _ => die("--spec: 0 to 3".into()),
    };
    // margins: two gate depth 2 (default 0.5,1), three gate depth 3 (TODO S2); a count that does not
    // match the depth is ignored
    let mut margins = if n == 2 { opt.depth.margins() } else { None };
    if flag("--no-margins") {
        margins = None;
    } else if let Some(m) = arg("--margins") {
        let v: Vec<f32> = m.split(',').filter_map(|x| x.parse().ok()).collect();
        if !(2..=3).contains(&v.len()) {
            die(format!("--margins {m}: two or three numbers, e.g. 0.5,1"));
        }
        margins = Some(v);
    }
    opt.depth = engine::spec::Depth::from_parts(n, margins.as_deref());
    // `auto` (the default since TODO C4) needs the marker ids: resolved once the model file is open
    let suffix_arg = if flag("--no-suffix") {
        None
    } else {
        Some(arg("--suffix").unwrap_or_else(|| "auto".into()))
    };
    if let Some(k) = suffix_arg.as_deref().filter(|&k| k != "auto") {
        let k = k
            .parse()
            .ok()
            .filter(|&k| k >= engine::spec::suffix::KMIN)
            .unwrap_or_else(|| {
                die(format!(
                    "--suffix {k}: auto or a match length of at least 3"
                ))
            });
        opt.suffix = Some(engine::spec::suffix::SuffixPolicy::uniform(k));
    }
    let shortlist = parsed("--shortlist", &opt.shortlist.to_string());
    opt.shortlist =
        engine::spec::parse_shortlist(&shortlist, opt.depth.drafts()).unwrap_or_else(|e| die(e));
    opt.idle = args::wait_seconds("--idle-unload", arg("--idle-unload")).unwrap_or_else(|e| die(e));
    if let Some(n) = arg("--park") {
        opt.park = n
            .parse()
            .ok()
            .filter(|n| *n <= 64)
            .unwrap_or_else(|| die("--park: a number from 0 to 64".into()));
    }
    if let Some(gib) = arg("--park-budget") {
        opt.park_budget = gib
            .parse::<u64>()
            .ok()
            .filter(|g| (1..=1024).contains(g))
            .unwrap_or_else(|| die("--park-budget: GiB, 1 to 1024".into()))
            << 30;
    }
    let resident = engine::decode::resident_host_bytes(opt.ctx, opt.hot, opt.kv_q8, opt.seqs);
    opt.host_cache_budget = arg("--host-cache-budget")
        .map(|gib| args::host_cache_budget(&gib, resident).unwrap_or_else(|e| die(e)));
    opt.preload = flag("--preload");
    opt.round_log = arg("--round-log").map(std::path::PathBuf::from);
    opt.expert_heat = arg("--expert-heat").map(std::path::PathBuf::from);
    opt.lora = arg("--lora").map(std::path::PathBuf::from);
    let format = parsed("--prefill", "f16");
    engine::decode::set_prefill_format(
        engine::decode::PrefillFormat::parse(&format)
            .unwrap_or_else(|| die(format!("--prefill {format}: f16, dense or split"))),
    );
    if let Some(c) = arg("--prefill-chunk") {
        let n: u32 = c
            .parse()
            .unwrap_or_else(|_| die(format!("--prefill-chunk {c}: a number")));
        engine::decode::set_prefill_chunk(n).unwrap_or_else(|e| die(e));
    }
    // image input (TODO V7): the tower's file, and the tokens per image
    let mmproj::Plan {
        min: min_tokens,
        max: max_tokens,
        strict_max,
        cap,
        options,
    } = mmproj::plan(&a, opt.ctx).unwrap_or_else(|e| die(e));
    opt.vision = options;
    Parsed {
        opt,
        ctx_class,
        suffix_arg,
        shortlist,
        resident,
        min_tokens,
        max_tokens,
        strict_max,
        cap,
    }
}