//! In-process benchmark runner (TODO 4.12, `bench/PROTOCOL.md` "Before the server exists").
//!
//! Same prompts (`bench/workloads/`), chat template (thinking on, effort default = high), sampling (temp 1.0,
//! top_p 0.95, top_k 20, seeds 1–5 through llama.cpp's mt19937 stream), 512 generated tokens with a stop at
//! end-of-generation tokens, one warm-up request (`novel.txt`, 64 tokens). There is no prefill path yet:
//! the prompt goes through the decode step one token at a time, and its rate is reported separately.
//! Decode tok/s = tokens produced by steps that consume a generated token / their wall time
//! (as llama.cpp's `predicted_per_second`, which excludes the first token sampled after the prompt).
//!
//!   cargo run -p engine --release --example bench -- [--prompts copy,long,reason] [--seeds 5] [--n 512]
//!       [--ctx 65536] [--profile 64 (0 with --spec)] [--warm-ring] [--no-span] [--spec 0] [--shortlist 40960] [--out bench/results/FILE.tsv]
//!       [--expert-every 0] [--round-log]
//!
//! Results: the TSV at `--out` and, beside it, the same rows as JSONL with the environment block of
//! `benchrun` (TODO B1: commit, shard hashes, template hash, driver versions, power level, CPU policy,
//! the run's settings, VRAM / GTT before and after).
//!
//! `--spec D` (1..=3): MTP speculation with D drafts per round (`engine::spec`). Decode tok/s is then all
//! generated tokens / the wall time from the first round on (draft + window + host work) — committed
//! tokens only, the definition of the server's `predicted_per_second` (TODO B2).
//!
//! Statistics (TODO B2): per prompt min / p10 / median / p90 / max of decode tok/s over the seeds, and of
//! the round latency over all rounds of all seeds (speculation: draft + window; plain: one decode step);
//! per row the round latency spread of that request.
//!
//! With `--spec` or `--two-turn` the prompt goes through prefill chunks of 64 … 1024 tokens (TODO 7.1, split
//! f16 GEMM operands; `PF_F16=1` = single f16) and the rest through quiet windows of 4 tokens;
//! `--no-prefill` = windows only, `--prompt-steps` = single quiet steps.
//! `--expert-every N` (TODO B5, with `--spec`): every Nth verify window also copies each layer's routed
//! expert ids to host memory; per prompt and window width the distinct experts per layer, the slot reads
//! the shared unpack saves, expert bytes per round and how the window time follows the distinct count.
//! `--round-log` (TODO B6, with `--spec`): one JSON line per round of every measured request in
//! `<out>.rounds.jsonl` (prompt, seed, position, draft source, drafts made / verified / accepted, the
//! drafts' margins, certain rejection by the shortlist, draft / verify / round ms), checked against the
//! request's counters ([`engine::spec::check_log`]).
//! `--kv f16|q8`: K/V cache format (default Q8_0 above 65536 tokens of context, F16 at 65536).
//!
//! `--two-turn` (TODO 7.0; default prompt `long`): the coding-agent shape. Turn 1 = the prompt → answer;
//! turn 2 = the same conversation with that answer as history (thinking and content split at `</think>`,
//! re-rendered by the chat template) + a tool result (`doc.txt`) → answer, on the decoder as turn 1 left
//! it (`engine::spec::Session`). Reports per turn: prompt tokens, tokens reused / decoded, time to first
//! token, decode tok/s and the total request time.
//!
//! `--switch` (TODO 7.6; default prompts `long,copy`): two conversations taking turns on one decoder, each
//! follow-up = the conversation's last sequence + a short user message: A1, B1, A2, B2, A3. Reports the
//! same per request plus checkpoints taken and the time to park a sequence in host memory / bring one back.

use engine::decode::Decoder;
use engine::sample::{Mt19937, SampleParams};
use engine::weights::load;
use gpu::Gpu;
use serde_json::json;
use std::fmt::Write as _;
use std::path::Path;
use std::time::Instant;

fn arg(a: &[String], k: &str, d: &str) -> String {
    a.iter()
        .position(|x| x == k)
        .map_or(d.to_string(), |i| a[i + 1].clone())
}

fn sysfs(f: &str) -> String {
    std::fs::read_to_string(format!("/sys/class/drm/card1/device/{f}"))
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|_| "?".into())
}

fn mib(s: &str) -> f64 {
    s.parse::<f64>().unwrap_or(0.0) / (1u64 << 20) as f64
}

/// `--warm-ring`: the draft shortlist's ring keeps the tokens of the requests before (as a server's
/// does); by default every request starts with an empty ring.
fn cold_ring(dec: &mut Decoder) {
    if !std::env::args().any(|x| x == "--warm-ring") {
        dec.shortlist_clear_ring();
    }
}

struct Run {
    /// Seconds until the first produced token, and for the whole request.
    first_s: f64,
    total_s: f64,
    prompt_n: usize,
    predicted_n: usize,
    prompt_s: f64,
    decode_n: usize,
    decode_s: f64,
    host_ple_s: f64,
    /// GPU time of the decode steps (timestamps around each step only)
    gpu_s: f64,
    stop: &'static str,
    /// speculation: rounds, drafts offered, drafts accepted
    spec: (usize, usize, usize),
    /// FNV-1a over the produced token ids: equal across depths for the same seed and build
    tok_hash: u64,
    tokens: Vec<u32>,
    /// Wall seconds of each generation round (speculation: draft + window; plain: one decode step).
    round_s: Vec<f32>,
    /// Host timeline, µs per round ([`engine::spec::Timeline::per_round_us`]); empty for the plain loop.
    host_us: Vec<(&'static str, f64)>,
    /// Rounds sampled by the expert log (`--expert-every`, TODO B5).
    experts: Vec<engine::spec::ExpertRound>,
    /// Certain rejections: target token outside the draft shortlist (TODO B6).
    short_miss: usize,
    /// Suffix rounds and their accepted drafts (`--suffix`, TODO C3).
    suffix: (usize, usize),
    /// Every round (`--round-log`, TODO B6).
    log: Vec<engine::spec::RoundLog>,
}

/// `--margins a,b`: with `--spec 2`, verify the second draft only at these top-2 margins (TODO 6.6).
/// `--suffix K|auto` (TODO C3 / C4), resolved in `main` once the tokenizer is loaded.
static SUFFIX: std::sync::OnceLock<Option<engine::spec::suffix::SuffixPolicy>> =
    std::sync::OnceLock::new();
fn suffix() -> Option<engine::spec::suffix::SuffixPolicy> {
    SUFFIX.get().copied().flatten()
}

/// `--margins m1,m2[,m3]`: two gate `--spec 2`, three gate `--spec 3` (TODO S2).
fn margins() -> Option<Vec<f32>> {
    let a: Vec<String> = std::env::args().collect();
    let i = a.iter().position(|x| x == "--margins")?;
    Some(a[i + 1].split(',').map(|x| x.parse().unwrap()).collect())
}

/// Host timeline per round in µs (TODO B4) as a JSON object; `null` without one (plain decode loop).
fn host_json(v: &[(&'static str, f64)]) -> serde_json::Value {
    if v.is_empty() {
        return serde_json::Value::Null;
    }
    v.iter()
        .map(|&(k, us)| (k.to_string(), json!((10.0 * us).round() / 10.0)))
        .collect::<serde_json::Map<_, _>>()
        .into()
}

/// Expert overlap of the sampled rounds (TODO B5) per window width: distinct experts per layer (mean,
/// and the layer means' min / max), the share of the 8 · cols slot reads the shared unpack folds away,
/// routed expert bytes per round with and without it (the second read of an expert used to come from
/// cache when it hit there, so "without" is a bound on bytes, not on time), and how the window's wall
/// time follows the distinct count: Pearson r and the least-squares slope in µs per distinct expert.
fn expert_json(rounds: &[engine::spec::ExpertRound], bytes: &[u64; 40]) -> serde_json::Value {
    let mut out = serde_json::Map::new();
    for cols in 1..=4u8 {
        let r: Vec<_> = rounds.iter().filter(|x| x.cols == cols).collect();
        if r.is_empty() {
            continue;
        }
        let n = r.len() as f64;
        let per_layer: Vec<f64> = (0..40)
            .map(|il| r.iter().map(|x| x.distinct[il] as f64).sum::<f64>() / n)
            .collect();
        let mean = per_layer.iter().sum::<f64>() / 40.0;
        let with: f64 = r
            .iter()
            .map(|x| {
                (0..40)
                    .map(|il| x.distinct[il] as f64 * bytes[il] as f64)
                    .sum::<f64>()
            })
            .sum::<f64>()
            / n;
        let without: f64 = 8.0 * cols as f64 * bytes.iter().map(|&b| b as f64).sum::<f64>();
        let xs: Vec<f64> = r.iter().map(|x| x.total() as f64).collect();
        let ys: Vec<f64> = r.iter().map(|x| 1e6 * x.trunk_s as f64).collect();
        let (mx, my) = (xs.iter().sum::<f64>() / n, ys.iter().sum::<f64>() / n);
        let sxy: f64 = xs.iter().zip(&ys).map(|(x, y)| (x - mx) * (y - my)).sum();
        let sxx: f64 = xs.iter().map(|x| (x - mx).powi(2)).sum();
        let syy: f64 = ys.iter().map(|y| (y - my).powi(2)).sum();
        let r_xy = if sxx > 0.0 && syy > 0.0 {
            sxy / (sxx * syy).sqrt()
        } else {
            f64::NAN
        };
        let slope = if sxx > 0.0 { sxy / sxx } else { f64::NAN };
        let rd = |v: f64, k: f64| (v * k).round() / k;
        let lmin = per_layer.iter().cloned().fold(f64::INFINITY, f64::min);
        let lmax = per_layer.iter().cloned().fold(0.0, f64::max);
        let tot: Vec<f64> = xs.clone();
        out.insert(
            format!("cols{cols}"),
            json!({
                "rounds": r.len(),
                "distinct_per_layer": rd(mean, 1e3),
                "distinct_per_layer_min_layer": rd(lmin, 1e3),
                "distinct_per_layer_max_layer": rd(lmax, 1e3),
                "distinct_total": benchrun::spread(&tot),
                "slot_reads_saved": rd(1.0 - mean / (8.0 * cols as f64), 1e4),
                "expert_mb_per_round": rd(with / 1e6, 10.0),
                "expert_mb_per_round_unshared": rd(without / 1e6, 10.0),
                "trunk_us": benchrun::spread(&ys),
                "trunk_us_vs_distinct_r": rd(r_xy, 1e3),
                "trunk_us_per_distinct": rd(slope, 1e2),
                "per_layer": per_layer.iter().map(|&v| rd(v, 1e2)).collect::<Vec<_>>(),
            }),
        );
    }
    out.into()
}

/// One console line per window width of [`expert_json`].
fn expert_lines(v: &serde_json::Value) -> Vec<String> {
    let Some(m) = v.as_object() else {
        return Vec::new();
    };
    m.iter()
        .map(|(k, c)| {
            format!(
                "{k}: {} rounds, distinct/layer {} (layers {} … {}), slot reads saved {:.1} %, expert MB/round {} (unshared {}), trunk µs median {:.0}, r(distinct, trunk) {}, {} µs per distinct",
                c["rounds"],
                c["distinct_per_layer"],
                c["distinct_per_layer_min_layer"],
                c["distinct_per_layer_max_layer"],
                100.0 * c["slot_reads_saved"].as_f64().unwrap_or(f64::NAN),
                c["expert_mb_per_round"],
                c["expert_mb_per_round_unshared"],
                c["trunk_us"]["median"].as_f64().unwrap_or(f64::NAN),
                c["trunk_us_vs_distinct_r"],
                c["trunk_us_per_distinct"],
            )
        })
        .collect()
}

fn tok_hash(t: &[u32]) -> u64 {
    t.iter()
        .flat_map(|x| x.to_le_bytes())
        .fold(0xcbf29ce484222325, |h, b| {
            (h ^ b as u64).wrapping_mul(0x100000001b3)
        })
}

/// [`run`] with MTP speculation at `depth` drafts per round.
fn run_spec(
    w: &model::Weights,
    dec: &mut Decoder,
    ids: &[u32],
    n: usize,
    seed: u32,
    eog: &[u32],
    depth: usize,
) -> Run {
    cold_ring(dec);
    let t0 = Instant::now();
    let mut rng = Mt19937::new(seed);
    let g = engine::spec::generate(
        w,
        dec,
        ids,
        Some(&mut rng),
        engine::spec::Config {
            n,
            depth: engine::spec::Depth::from_parts(depth, margins().as_deref()),
            suffix: suffix(),
            images: &[],
            params: SampleParams::bench(),
            eog,
            tamper: None,
            first_logits: false,
            prompt_window: !std::env::args().any(|x| x == "--prompt-steps"),
            prefill: !std::env::args().any(|x| x == "--no-prefill" || x == "--prompt-steps"),
            ckpt_every: engine::spec::Config::CKPT_EVERY,
            ckpt_gen: engine::spec::Config::CKPT_GEN,
            park: engine::spec::Config::PARK,
            on_tokens: None,
            cancel: None,
            round_log: std::env::args().any(|x| x == "--round-log"),
        },
    )
    .unwrap();
    if !g.stats.log.is_empty() {
        engine::spec::check_log(&g, ids.len()).unwrap();
    }
    let s = &g.stats;
    Run {
        first_s: s.first_s,
        total_s: t0.elapsed().as_secs_f64(),
        prompt_n: ids.len(),
        predicted_n: g.tokens.len(),
        prompt_s: s.prompt_s,
        decode_n: g.tokens.len(),
        decode_s: s.gen_s,
        host_ple_s: s.ple_s,
        gpu_s: s.gpu_s,
        stop: if g.eog { "eog" } else { "length" },
        spec: (s.rounds + s.plain_steps, s.drafted, s.accepted),
        tok_hash: tok_hash(&g.tokens),
        round_s: s.round_s.clone(),
        host_us: s.host.per_round_us(s.gen_s, s.rounds + s.plain_steps),
        experts: s.experts.clone(),
        short_miss: s.short_miss,
        suffix: (s.suffix_rounds, s.suffix_accepted),
        log: s.log.clone(),
        tokens: g.tokens,
    }
}

/// Feeds `ids`, then samples up to `n` tokens. `profile` > 0: the first `profile` decode steps run with
/// GPU timestamps and their per-family times are summed into `fam` (µs) and `gpu_us`.
#[allow(clippy::too_many_arguments)]
fn run(
    w: &model::Weights,
    dec: &mut Decoder,
    ids: &[u32],
    n: usize,
    seed: u32,
    eog: &[u32],
    profile: usize,
    fam: &mut Vec<(&'static str, f64, usize)>,
    gpu_us: &mut f64,
    each: &mut Vec<(&'static str, f64)>,
    spec: usize,
) -> Run {
    if spec > 0 && profile == 0 {
        return run_spec(w, dec, ids, n, seed, eog, spec);
    }
    dec.reset().unwrap();
    let t_run = Instant::now();
    let mut first_s = 0f64;
    let mut rng = Mt19937::new(seed);
    let base = SampleParams::bench();
    let mut seq = ids.to_vec();
    let np = ids.len();
    let (mut prompt_s, mut decode_s, mut host_ple_s, mut gpu_s) = (0f64, 0f64, 0f64, 0f64);
    let (mut decode_n, mut predicted, mut profiled) = (0usize, 0usize, 0usize);
    let mut stop = "length";
    let mut pos = 0usize;
    let mut round_s = Vec::new();
    loop {
        let t0 = Instant::now();
        let cur = seq[pos];
        let prev = [
            pos.checked_sub(1).map(|i| seq[i]),
            pos.checked_sub(2).map(|i| seq[i]),
        ];
        let ple = model::ple::embedding(w, &model::ple::rows(&w.cfg, cur, prev));
        let t_ple = t0.elapsed().as_secs_f64();
        let generating = pos + 1 >= np;
        // sampled tokens draw from the RNG; prompt steps do not (their sample is discarded)
        let p = SampleParams {
            rnd: if generating { rng.uniform() } else { 0.0 },
            ..base
        };
        let in_profile = pos >= np && profiled < profile;
        if in_profile && profiled == 0 {
            dec.set_timed(true).unwrap();
        }
        let (o, t) = dec.step(cur, pos as u32, &ple, &p).unwrap();
        let dt = t0.elapsed().as_secs_f64();
        if !in_profile
            && pos >= np
            && let Some(t) = &t
        {
            gpu_s += t.total_us * 1e-6;
        }
        if in_profile {
            let t = t.unwrap();
            *gpu_us += t.total_us;
            if each.is_empty() {
                each.extend(t.each.iter().map(|e| (e.0, 0.0)));
            }
            for (a, b) in each.iter_mut().zip(&t.each) {
                a.1 += b.1;
            }
            for (name, us, nd) in dec.families(&t) {
                match fam.iter_mut().find(|e| e.0 == name) {
                    Some(e) => e.1 += us,
                    None => fam.push((name, us, nd)),
                }
            }
            profiled += 1;
            if profiled == profile {
                dec.set_timed(false).unwrap();
            }
        }
        if pos < np - 1 {
            prompt_s += dt;
        } else {
            if pos >= np {
                decode_s += dt;
                decode_n += 1;
                round_s.push(dt as f32);
                host_ple_s += t_ple;
            }
            if predicted == 0 {
                first_s = t_run.elapsed().as_secs_f64();
            }
            predicted += 1;
            seq.push(o.token);
            if eog.contains(&o.token) {
                stop = "eog";
                break;
            }
            if predicted == n {
                break;
            }
        }
        pos += 1;
        assert!(pos < dec.ctx as usize, "context full");
    }
    dec.set_timed(false).unwrap();
    Run {
        first_s,
        total_s: t_run.elapsed().as_secs_f64(),
        prompt_n: np,
        predicted_n: predicted,
        prompt_s,
        decode_n,
        decode_s,
        host_ple_s,
        gpu_s,
        stop,
        spec: (0, 0, 0),
        tok_hash: tok_hash(&seq[np..]),
        tokens: seq[np..].to_vec(),
        round_s,
        host_us: Vec::new(),
        experts: Vec::new(),
        short_miss: 0,
        suffix: (0, 0),
        log: Vec::new(),
    }
}

/// One request of the two-turn benchmark.
struct Turn {
    prompt_n: usize,
    reused: usize,
    first_s: f64,
    prompt_s: f64,
    total_s: f64,
    tokens: Vec<u32>,
    decode_tps: f64,
    stop: &'static str,
    spec: (usize, usize, usize),
    /// Checkpoints taken and their milliseconds; sequence parked / brought back and the milliseconds.
    ckpts: (usize, f64),
    swap: (bool, bool, f64),
    round_s: Vec<f32>,
    host_us: Vec<(&'static str, f64)>,
}

#[allow(clippy::too_many_arguments)]
fn turn(
    w: &model::Weights,
    dec: &mut Decoder,
    sess: &mut engine::spec::Session,
    ids: &[u32],
    n: usize,
    rng: &mut Mt19937,
    eog: &[u32],
    depth: usize,
) -> Turn {
    let t0 = Instant::now();
    let g = engine::spec::generate_in(
        w,
        dec,
        sess,
        ids,
        Some(rng),
        engine::spec::Config {
            n,
            depth: engine::spec::Depth::from_parts(depth, margins().as_deref()),
            suffix: suffix(),
            images: &[],
            params: SampleParams::bench(),
            eog,
            tamper: None,
            first_logits: false,
            prompt_window: !std::env::args().any(|x| x == "--prompt-steps"),
            prefill: !std::env::args().any(|x| x == "--no-prefill" || x == "--prompt-steps"),
            ckpt_every: engine::spec::Config::CKPT_EVERY,
            ckpt_gen: engine::spec::Config::CKPT_GEN,
            park: engine::spec::Config::PARK,
            on_tokens: None,
            cancel: None,
            round_log: false,
        },
    )
    .unwrap();
    let s = &g.stats;
    Turn {
        prompt_n: ids.len(),
        reused: s.reused,
        first_s: s.first_s,
        prompt_s: s.prompt_s,
        total_s: t0.elapsed().as_secs_f64(),
        decode_tps: g.tokens.len() as f64 / s.gen_s,
        stop: if g.eog { "eog" } else { "length" },
        spec: (s.rounds + s.plain_steps, s.drafted, s.accepted),
        ckpts: (s.ckpts, 1e3 * s.ckpt_s),
        swap: (s.parked, s.unparked, 1e3 * s.swap_s),
        round_s: s.round_s.clone(),
        host_us: s.host.per_round_us(s.gen_s, s.rounds + s.plain_steps),
        tokens: g.tokens,
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    // Unknown options stop here: `--help` once started a full default run on the GPU (2026-12-06).
    const FLAGS: [&str; 8] = [
        "--no-span",
        "--switch",
        "--two-turn",
        "--no-prefill",
        "--prompt-steps",
        "--show",
        "--warm-ring",
        "--round-log",
    ];
    const VALUES: [&str; 12] = [
        "--prompts",
        "--seeds",
        "--n",
        "--ctx",
        "--profile",
        "--spec",
        "--out",
        "--kv",
        "--shortlist",
        "--margins",
        "--expert-every",
        "--suffix",
    ];
    let mut i = 1;
    while i < a.len() {
        if VALUES.contains(&a[i].as_str()) && i + 1 < a.len() {
            i += 2;
        } else if FLAGS.contains(&a[i].as_str()) {
            i += 1;
        } else {
            eprintln!(
                "bench: unknown argument {:?}\nflags: {}\noptions with a value: {}",
                a[i],
                FLAGS.join(" "),
                VALUES.join(" ")
            );
            std::process::exit(2);
        }
    }
    let switch = a.iter().any(|x| x == "--switch");
    let two_turn = switch || a.iter().any(|x| x == "--two-turn");
    let prompts: Vec<String> = arg(
        &a,
        "--prompts",
        if switch {
            "long,copy"
        } else if two_turn {
            "long"
        } else {
            "copy,long,reason"
        },
    )
    .split(',')
    .map(String::from)
    .collect();
    let seeds: u32 = arg(&a, "--seeds", "5").parse().unwrap();
    let n: usize = arg(&a, "--n", "512").parse().unwrap();
    let ctx: u32 = arg(&a, "--ctx", "65536").parse().unwrap();
    let spec: usize = arg(&a, "--spec", "0").parse().unwrap();
    let shortlist = engine::spec::parse_shortlist(&arg(&a, "--shortlist", "40960"), spec)
        .unwrap_or_else(|e| {
            eprintln!("bench: {e}");
            std::process::exit(2)
        });
    // the profile section runs plain steps: off by default when the run is about speculation
    let profile: usize = arg(&a, "--profile", if spec > 0 { "0" } else { "64" })
        .parse()
        .unwrap();
    let stamp = std::process::Command::new("date")
        .arg("+%Y%m%d-%H%M%S")
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap();
    let out = arg(&a, "--out", &format!("bench/results/engine-{stamp}.tsv"));
    let commit = std::process::Command::new("git")
        .args(["rev-parse", "--short", "HEAD"])
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap();
    let dirty = std::process::Command::new("git")
        .args(["status", "--porcelain", "--untracked-files=no"])
        .output()
        .map(|o| !o.stdout.is_empty())
        .unwrap();

    let model_path = benchrun::default_model();
    let w = model::Weights::open(&model_path).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let tpl = template::ChatTemplate::from_gguf(&w.model).unwrap();
    let chat = |file: &str| {
        let text = gguf::locate::prompt(file);
        let msgs = serde_json::json!([{"role": "user", "content": text}]);
        // no effort → the template's default (high), as the baseline requests
        let p = tpl
            .render(&template::normalize_messages(&msgs), None, None, true)
            .unwrap();
        tok.encode(&p, true)
    };
    let one = |s: &str| {
        let v = tok.encode(s, true);
        assert_eq!(v.len(), 1, "{s}");
        v[0]
    };
    let eog = [one("<|im_end|>"), one("<|endoftext|>")];
    SUFFIX
        .set(match arg(&a, "--suffix", "").as_str() {
            "" => None,
            "auto" => Some(engine::spec::suffix::SuffixPolicy::auto([
                one("<think>"),
                one("</think>"),
                one("<tool_call>"),
                one("</tool_call>"),
            ])),
            k => Some(engine::spec::suffix::SuffixPolicy::uniform(
                k.parse().expect("--suffix K"),
            )),
        })
        .unwrap();

    let vram0 = sysfs("mem_info_vram_used");
    let gtt0 = sysfs("mem_info_gtt_used");
    let g = Gpu::new().unwrap();
    let t_load = Instant::now();
    let (dw, _) = load(&g, &w.model, 1 << 30).unwrap();
    // K/V cache: Q8_0 beyond the parity context (serving, TODO A8), F16 at 65536; `--kv f16|q8` overrides
    let kv_q8 = match arg(&a, "--kv", if ctx > 65536 { "q8" } else { "f16" }).as_str() {
        "q8" => true,
        "f16" => false,
        o => panic!("--kv {o}: f16 or q8"),
    };
    let mut dec = Decoder::with_kv(
        &g,
        &dw,
        ctx,
        w.cfg.rms_eps,
        w.cfg.rope_freq_base as f32,
        false,
        kv_q8,
    )
    .unwrap();
    // draft-head shortlist (TODO 6.2): --shortlist N static tokens + a ring of 8192 (0 = full head)
    if shortlist > 0 {
        let ids = engine::spec::shortlist_ids(&tok.special_ids(), shortlist);
        dec.set_shortlist(&ids, engine::spec::SHORTLIST_RING)
            .unwrap_or_else(|e| {
                eprintln!("bench: --shortlist {shortlist} failed validation. {e}");
                std::process::exit(2)
            });
    }
    // GPU time of each step from timestamps around it; `--no-span` = without them, as in the server
    // (their readback costs ≈ 30 µs per submission, TODO B4)
    dec.set_span(!a.iter().any(|x| x == "--no-span")).unwrap();
    // TODO B5: every Nth verify window also copies each layer's routed expert ids to host memory
    let expert_every: u32 = arg(&a, "--expert-every", "0").parse().unwrap();
    dec.set_expert_log(expert_every).unwrap();
    let expert_bytes = dec.expert_bytes();
    // TODO B6: one JSON line per round of every measured request, beside the TSV
    let round_log_path = a
        .iter()
        .any(|x| x == "--round-log")
        .then(|| Path::new(&out).with_extension("rounds.jsonl"));
    let mut round_log = round_log_path.as_ref().map(|p| {
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::io::BufWriter::new(std::fs::File::create(p).unwrap())
    });
    let load_s = t_load.elapsed().as_secs_f64();
    let (nd, nb) = dec.launches();
    // TODO B9: buffers per class and heap after the load (the prefill scratch comes with the first chunk)
    let mem = dec.memory_report(&dw);
    for l in mem.lines() {
        println!("# {l}");
    }
    let mem_json = json!({
        "rows": mem.rows.iter().map(|(c, h, b)| json!([c, format!("{h:?}"), b])).collect::<Vec<_>>(),
        "held": mem.held.iter().map(|(h, t)| json!([format!("{h:?}"), t.bytes, t.peak, t.buffers])).collect::<Vec<_>>(),
        "budget": mem.budget.iter().map(|(h, b)| json!([format!("{h:?}"), b.map(|b| [b.size, b.budget, b.usage])])).collect::<Vec<_>>(),
        "park_bytes_per_token": mem.park_per_token,
    });
    let vram1 = sysfs("mem_info_vram_used");
    let level = sysfs("power_dpm_force_performance_level");
    let prefill_mode = if (spec > 0 || two_turn)
        && !a
            .iter()
            .any(|x| x == "--no-prefill" || x == "--prompt-steps")
    {
        if std::env::var("PF_F16").is_ok_and(|v| v == "1") {
            "chunks of 64 … 1024 tokens, f16 GEMM operands (outside the gate of TODO 7.5)"
        } else {
            "chunks of 64 … 1024 tokens, GEMM operands split f16 (hi + lo)"
        }
    } else if (spec > 0 || two_turn) && !a.iter().any(|x| x == "--prompt-steps") {
        "none (prompt through quiet 4-column windows)"
    } else {
        "none (prompt through the decode step)"
    };
    let mut head = String::new();
    writeln!(
        head,
        "# engine {commit}{} | spec depth {spec}, draft shortlist {:?}{} | ctx {ctx} {} KV | power level {level} | load {load_s:.1} s | VRAM desktop {:.0} MiB, engine +{:.0} MiB | {nd} dispatches, {nb} barriers per token | prefill: {}",
        if dirty { "+dirty" } else { "" },
        dec.shortlist(),
        match (dec.shortlist(), a.iter().any(|x| x == "--warm-ring")) {
            (None, _) => "",
            (_, true) => ", ring warm across requests",
            (_, false) => ", ring emptied per request",
        },
        if kv_q8 { "Q8_0" } else { "F16" },
        mib(&vram0),
        mib(&vram1) - mib(&vram0),
        prefill_mode
    )
    .unwrap();
    print!("{head}");
    let sp = SampleParams::bench();
    let cpu = benchrun::affinity::pin_from_env().expect("benchmark CPU affinity");
    let mut jl = benchrun::Jsonl::create(
        benchrun::beside(&out),
        &model_path,
        json!({
            "runner": "examples/bench",
            "submit_cpu": cpu,
            "mode": if switch { "switch" } else if two_turn { "two-turn" } else { "requests" },
            "ctx": ctx,
            "kv": if kv_q8 { "q8_0" } else { "f16" },
            "spec_depth": spec,
            "margins": margins(),
            "suffix": suffix().map(|p| p.min_k),
            "shortlist": dec.shortlist(),
            "ring": if a.iter().any(|x| x == "--warm-ring") { "warm across requests" } else { "emptied per request" },
            "gpu_span": !a.iter().any(|x| x == "--no-span"),
            "expert_every": expert_every,
            "round_log": round_log_path.as_ref().map(|p| p.display().to_string()),
            "expert_bytes_per_layer": expert_bytes.to_vec(),
            "prefill": prefill_mode,
            "prompts": prompts,
            "seeds": (1..=seeds).collect::<Vec<_>>(),
            "n": n,
            "sampling": {
                "temperature": sp.temp, "top_k": sp.top_k, "top_p": sp.top_p, "min_p": sp.min_p,
                "repeat": sp.repeat, "frequency": sp.freq, "presence": sp.present,
            },
            "warmup": "novel.txt, 64 tokens, seed 1",
            "profile_steps": profile,
            "load_s": load_s,
            "dispatches_per_token": nd,
            "barriers_per_token": nb,
            "vram_before_load_mib": mib(&vram0),
            "gtt_before_load_mib": mib(&gtt0),
            "vram_after_load_mib": mib(&vram1),
            "memory": mem_json,
            "tsv": out,
        }),
    )
    .unwrap();

    // warm-up (discarded)
    let (mut fam, mut gpu_us) = (Vec::new(), 0f64);
    let wu = run(
        &w,
        &mut dec,
        &chat("novel.txt"),
        64,
        1,
        &eog,
        0,
        &mut fam,
        &mut gpu_us,
        &mut Vec::new(),
        spec,
    );
    println!(
        "warm-up: {} prompt + {} tokens",
        wu.prompt_n, wu.predicted_n
    );

    if switch {
        // TODO 7.6: two conversations taking turns on one decoder (an agent and its sub-agent). Each
        // follow-up is the conversation's whole last sequence + a short user message, so what is
        // measured is the swap: A1, B1 (A parked), A2 (B parked, A back), B2, A3.
        let convs: Vec<Vec<u32>> = prompts.iter().map(|n| chat(&format!("{n}.txt"))).collect();
        assert_eq!(
            convs.len(),
            2,
            "--switch takes two prompts (default long,copy)"
        );
        let more = tok.encode(
            "<|im_end|>\n<|im_start|>user\nGo on.<|im_end|>\n<|im_start|>assistant\n<think>\n",
            true,
        );
        let mut tsv = head.clone();
        tsv.push_str("prompt\tseed\tturn\tprompt_n\treused\tdecoded\tttft_s\tprompt_s\tpredicted_n\tstop\tdecode_tps\ttotal_s\tckpts\tckpt_ms\tparked\tunparked\tswap_ms\tparked_mib\n");
        for seed in 1..=seeds {
            cold_ring(&mut dec);
            let mut sess = engine::spec::Session::default();
            let mut rng = Mt19937::new(seed);
            let mut ids = convs.clone();
            for t in 0..5 {
                let c = t % 2;
                let r = turn(&w, &mut dec, &mut sess, &ids[c], n, &mut rng, &eog, spec);
                let mib = sess.parked_bytes() as f64 / (1 << 20) as f64;
                println!(
                    "{} seed {seed} request {}: prompt {} tok, reused {}, decoded {}; first token after {:.3} s; {} generated, decode {:.1} tok/s; {} checkpoints {:.1} ms; parked {} / back {} in {:.1} ms; {mib:.0} MiB parked",
                    prompts[c],
                    t + 1,
                    r.prompt_n,
                    r.reused,
                    r.prompt_n - r.reused,
                    r.first_s,
                    r.tokens.len(),
                    r.decode_tps,
                    r.ckpts.0,
                    r.ckpts.1,
                    r.swap.0,
                    r.swap.1,
                    r.swap.2
                );
                writeln!(
                    tsv,
                    "{}\t{seed}\t{}\t{}\t{}\t{}\t{:.3}\t{:.3}\t{}\t{}\t{:.2}\t{:.3}\t{}\t{:.1}\t{}\t{}\t{:.1}\t{mib:.0}",
                    prompts[c],
                    t + 1,
                    r.prompt_n,
                    r.reused,
                    r.prompt_n - r.reused,
                    r.first_s,
                    r.prompt_s,
                    r.tokens.len(),
                    r.stop,
                    r.decode_tps,
                    r.total_s,
                    r.ckpts.0,
                    r.ckpts.1,
                    r.swap.0,
                    r.swap.1,
                    r.swap.2
                )
                .unwrap();
                jl.row(json!({
                    "prompt": prompts[c], "seed": seed, "request": t + 1,
                    "prompt_n": r.prompt_n, "reused": r.reused, "decoded": r.prompt_n - r.reused,
                    "ttft_s": r.first_s, "prompt_s": r.prompt_s, "predicted_n": r.tokens.len(),
                    "stop": r.stop, "decode_tps": r.decode_tps, "total_s": r.total_s,
                    "ckpts": r.ckpts.0, "ckpt_ms": r.ckpts.1, "parked": r.swap.0,
                    "unparked": r.swap.1, "swap_ms": r.swap.2, "parked_mib": mib,
                    "round_ms": benchrun::spread(&r.round_s.iter().map(|&x| 1e3 * x as f64).collect::<Vec<_>>()),
                    "host_us": host_json(&r.host_us),
                }))
                .unwrap();
                ids[c].extend(&r.tokens);
                ids[c].extend(&more);
            }
            sess.destroy(&mut dec);
        }
        std::fs::create_dir_all(Path::new(&out).parent().unwrap()).unwrap();
        std::fs::write(&out, tsv).unwrap();
        println!("wrote {out}");
        let p = jl
            .end(json!({"gtt_delta_mib": mib(&sysfs("mem_info_gtt_used")) - mib(&gtt0)}))
            .unwrap();
        println!("wrote {}", p.display());
        dec.destroy();
        dw.free(&g);
        return;
    }

    if two_turn {
        let file = |f: &str| gguf::locate::prompt(f);
        let tool = file("doc.txt");
        let mut tsv = head.clone();
        tsv.push_str("prompt\tseed\tturn\tprompt_n\treused\tdecoded\tttft_s\tprompt_s\tpredicted_n\tstop\tdecode_tps\ttotal_s\trounds\tdrafted\taccepted\n");
        let mut sess = engine::spec::Session::default();
        for name in &prompts {
            let user = file(&format!("{name}.txt"));
            let p1 = chat(&format!("{name}.txt"));
            for seed in 1..=seeds {
                sess.clear();
                cold_ring(&mut dec);
                let mut rng = Mt19937::new(seed);
                let mut ids = p1.clone();
                for t in 1..=2 {
                    let r = turn(&w, &mut dec, &mut sess, &ids, n, &mut rng, &eog, spec);
                    println!(
                        "{name} seed {seed} turn {t}: prompt {} tok, reused {}, decoded {}; first token after {:.3} s; {} generated ({}), decode {:.1} tok/s; request {:.3} s; drafts accepted {}/{}; {} checkpoints {:.1} ms",
                        r.prompt_n,
                        r.reused,
                        r.prompt_n - r.reused,
                        r.first_s,
                        r.tokens.len(),
                        r.stop,
                        r.decode_tps,
                        r.total_s,
                        r.spec.2,
                        r.spec.1,
                        r.ckpts.0,
                        r.ckpts.1
                    );
                    writeln!(
                        tsv,
                        "{name}\t{seed}\t{t}\t{}\t{}\t{}\t{:.3}\t{:.3}\t{}\t{}\t{:.2}\t{:.3}\t{}\t{}\t{}",
                        r.prompt_n,
                        r.reused,
                        r.prompt_n - r.reused,
                        r.first_s,
                        r.prompt_s,
                        r.tokens.len(),
                        r.stop,
                        r.decode_tps,
                        r.total_s,
                        r.spec.0,
                        r.spec.1,
                        r.spec.2
                    )
                    .unwrap();
                    jl.row(json!({
                        "prompt": name, "seed": seed, "turn": t,
                        "prompt_n": r.prompt_n, "reused": r.reused, "decoded": r.prompt_n - r.reused,
                        "ttft_s": r.first_s, "prompt_s": r.prompt_s, "predicted_n": r.tokens.len(),
                        "stop": r.stop, "decode_tps": r.decode_tps, "total_s": r.total_s,
                        "rounds": r.spec.0, "drafted": r.spec.1, "accepted": r.spec.2,
                        "ckpts": r.ckpts.0, "ckpt_ms": r.ckpts.1,
                        "round_ms": benchrun::spread(&r.round_s.iter().map(|&x| 1e3 * x as f64).collect::<Vec<_>>()),
                        "host_us": host_json(&r.host_us),
                    }))
                    .unwrap();
                    if t == 1 {
                        // the next request: the answer as history + a tool result
                        let ans = match r.tokens.split_last() {
                            Some((l, rest)) if eog.contains(l) => rest,
                            _ => &r.tokens[..],
                        };
                        let text = String::from_utf8_lossy(&tok.decode(ans)).into_owned();
                        let (think, content) = text.split_once("</think>").unwrap_or((&text, ""));
                        let msgs = serde_json::json!([
                            {"role": "user", "content": user},
                            {"role": "assistant", "reasoning_content": think, "content": content},
                            {"role": "tool", "content": tool},
                        ]);
                        let p = tpl
                            .render(&template::normalize_messages(&msgs), None, None, true)
                            .unwrap();
                        ids = tok.encode(&p, true);
                    }
                }
            }
        }
        std::fs::create_dir_all(Path::new(&out).parent().unwrap()).unwrap();
        std::fs::write(&out, tsv).unwrap();
        println!("wrote {out}");
        let p = jl
            .end(json!({"gtt_delta_mib": mib(&sysfs("mem_info_gtt_used")) - mib(&gtt0)}))
            .unwrap();
        println!("wrote {}", p.display());
        dec.destroy();
        dw.free(&g);
        return;
    }

    let mut tsv = head.clone();
    tsv.push_str("prompt\tseed\tprompt_n\tpredicted_n\tstop\tprompt_s\tprompt_tps\tdecode_n\tdecode_s\tdecode_tps\tms_per_token\tgpu_ms_per_token\thost_ple_ms\trounds\tdrafted\taccepted\ttok_hash\tttft_s\ttotal_s\n");
    let mut summary = Vec::new();
    for name in &prompts {
        let ids = chat(&format!("{name}.txt"));
        let (mut tps, mut rounds_ms) = (Vec::new(), Vec::new());
        // host timeline: per part the sum of the seeds' µs per round (mean below)
        let mut host_sum: Vec<(&'static str, f64)> = Vec::new();
        let mut experts = Vec::new();
        for seed in 1..=seeds {
            let r = run(
                &w,
                &mut dec,
                &ids,
                n,
                seed,
                &eog,
                0,
                &mut fam,
                &mut gpu_us,
                &mut Vec::new(),
                spec,
            );
            let d = r.decode_n as f64 / r.decode_s;
            let ptps = (r.prompt_n - 1) as f64 / r.prompt_s.max(1e-9);
            println!(
                "{name} seed {seed}: prompt {} tok ({ptps:.0} tok/s through decode), {} generated ({}), decode {d:.1} tok/s = {:.3} ms/token (GPU {:.3}), host PLE {:.3} ms/token",
                r.prompt_n,
                r.predicted_n,
                r.stop,
                1e3 * r.decode_s / r.decode_n as f64,
                1e3 * r.gpu_s / r.decode_n as f64,
                1e3 * r.host_ple_s / r.decode_n as f64
            );
            // --show: the text of seed 1, to read what the configuration under test actually writes
            if seed == 1 && a.iter().any(|x| x == "--show") {
                println!(
                    "---- {name}, seed 1, generated text ----\n{}\n---- end ----",
                    String::from_utf8_lossy(&tok.decode(&r.tokens))
                );
            }
            if spec > 0 {
                println!(
                    "    {} rounds, {:.2} tokens/round, drafts accepted {}/{} ({:.0} %), certain rejections (target outside the shortlist) {}",
                    r.spec.0,
                    r.decode_n as f64 / r.spec.0.max(1) as f64,
                    r.spec.2,
                    r.spec.1,
                    100.0 * r.spec.2 as f64 / r.spec.1.max(1) as f64,
                    r.short_miss
                );
                if r.suffix.0 > 0 {
                    println!(
                        "    suffix rounds {}, their drafts accepted {}",
                        r.suffix.0, r.suffix.1
                    );
                }
            }
            if let Some(f) = round_log.as_mut() {
                use std::io::Write as _;
                for l in &r.log {
                    let line = json!({
                        "prompt": name, "seed": seed, "pos": l.pos, "source": l.source.as_str(),
                        "drafted": l.drafted, "verified": l.verified, "accepted": l.accepted,
                        "match_k": l.match_k, "region": l.region.map(|r| r.as_str()),
                        "margins": l.margins.iter().map(|&m| (m as f64 * 1e4).round() / 1e4).collect::<Vec<_>>(),
                        "short_miss": l.short_miss,
                        "draft_ms": (l.draft_ms as f64 * 1e3).round() / 1e3,
                        "verify_ms": (l.verify_ms as f64 * 1e3).round() / 1e3,
                        "round_ms": (l.round_ms as f64 * 1e3).round() / 1e3,
                    });
                    writeln!(f, "{line}").unwrap();
                }
                f.flush().unwrap();
            }
            writeln!(
                tsv,
                "{name}\t{seed}\t{}\t{}\t{}\t{:.3}\t{ptps:.1}\t{}\t{:.3}\t{d:.2}\t{:.4}\t{:.4}\t{:.4}\t{}\t{}\t{}\t{:016x}\t{:.3}\t{:.3}",
                r.prompt_n,
                r.predicted_n,
                r.stop,
                r.prompt_s,
                r.decode_n,
                r.decode_s,
                1e3 * r.decode_s / r.decode_n as f64,
                1e3 * r.gpu_s / r.decode_n as f64,
                1e3 * r.host_ple_s / r.decode_n as f64,
                r.spec.0,
                r.spec.1,
                r.spec.2,
                r.tok_hash,
                r.first_s,
                r.total_s
            )
            .unwrap();
            let ms: Vec<f64> = r.round_s.iter().map(|&x| 1e3 * x as f64).collect();
            jl.row(json!({
                "prompt": name, "seed": seed, "prompt_n": r.prompt_n, "predicted_n": r.predicted_n,
                "stop": r.stop, "prompt_s": r.prompt_s, "prompt_tps": ptps,
                "decode_n": r.decode_n, "decode_s": r.decode_s, "decode_tps": d,
                "ms_per_token": 1e3 * r.decode_s / r.decode_n as f64,
                "gpu_ms_per_token": 1e3 * r.gpu_s / r.decode_n as f64,
                "host_ple_ms": 1e3 * r.host_ple_s / r.decode_n as f64,
                "rounds": r.spec.0, "drafted": r.spec.1, "accepted": r.spec.2, "short_miss": r.short_miss, "suffix_rounds": r.suffix.0, "suffix_accepted": r.suffix.1,
                "tok_hash": format!("{:016x}", r.tok_hash), "ttft_s": r.first_s, "total_s": r.total_s,
                "round_ms": benchrun::spread(&ms),
                "host_us": host_json(&r.host_us),
                "experts": if r.experts.is_empty() { serde_json::Value::Null } else { expert_json(&r.experts, &expert_bytes) },
            }))
            .unwrap();
            experts.extend(r.experts);
            if host_sum.is_empty() {
                host_sum = r.host_us.iter().map(|&(k, _)| (k, 0.0)).collect();
            }
            for (a, b) in host_sum.iter_mut().zip(&r.host_us) {
                a.1 += b.1;
            }
            tps.push(d);
            rounds_ms.extend(ms);
        }
        if tps.is_empty() {
            continue;
        }
        // tok/s over the seeds; round latency pooled over all rounds of all seeds
        summary.push(json!({
            "prompt": name,
            "decode_tps": benchrun::spread(&tps),
            "round_ms": benchrun::spread(&rounds_ms),
            "host_us": host_json(&host_sum.iter().map(|&(k, v)| (k, v / tps.len() as f64)).collect::<Vec<_>>()),
            "experts": if experts.is_empty() { serde_json::Value::Null } else { expert_json(&experts, &expert_bytes) },
        }));
    }
    println!(
        "\ndecode tok/s min / p10 / median / p90 / max over {seeds} seeds; round ms p10 / median / p90 (all rounds):"
    );
    for s in &summary {
        let r = &s["round_ms"];
        println!(
            "  {:<8} {}   rounds {:.2} / {:.2} / {:.2} ms",
            s["prompt"].as_str().unwrap_or(""),
            benchrun::spread_line(&s["decode_tps"]),
            r["p10"].as_f64().unwrap_or(f64::NAN),
            r["median"].as_f64().unwrap_or(f64::NAN),
            r["p90"].as_f64().unwrap_or(f64::NAN)
        );
        if let Some(h) = s["host_us"].as_object() {
            let line: Vec<String> = h.iter().map(|(k, v)| format!("{k} {v}")).collect();
            println!(
                "           host µs per round (mean over seeds): {}",
                line.join(" · ")
            );
            writeln!(
                tsv,
                "# {}: host µs per round {}",
                s["prompt"].as_str().unwrap_or(""),
                line.join(" · ")
            )
            .unwrap();
        }
        for l in expert_lines(&s["experts"]) {
            println!("           experts (all seeds) {l}");
            writeln!(tsv, "# {}: experts {l}", s["prompt"].as_str().unwrap_or("")).unwrap();
        }
        writeln!(
            tsv,
            "# {}: decode tok/s min / p10 / median / p90 / max {}; round ms p10 / median / p90 {:.3} / {:.3} / {:.3}",
            s["prompt"].as_str().unwrap_or(""),
            benchrun::spread_line(&s["decode_tps"]),
            r["p10"].as_f64().unwrap_or(f64::NAN),
            r["median"].as_f64().unwrap_or(f64::NAN),
            r["p90"].as_f64().unwrap_or(f64::NAN)
        )
        .unwrap();
    }

    // per-family GPU profile: reason prompt, seed 1, the first `profile` decode steps
    let mut profile_text = String::new();
    if profile > 0 {
        let (mut fam, mut gpu_us) = (Vec::new(), 0f64);
        let ids = chat("reason.txt");
        let mut each = Vec::new();
        let r = run(
            &w,
            &mut dec,
            &ids,
            profile + 1,
            1,
            &eog,
            profile,
            &mut fam,
            &mut gpu_us,
            &mut each,
            0,
        );
        let k = profile.min(r.decode_n) as f64;
        let mut prof = format!(
            "\nGPU profile (reason, seed 1, {k} decode steps with timestamps): GPU {:.3} ms per token\n",
            gpu_us / k / 1e3
        );
        for (name, us, nd) in &fam {
            writeln!(
                prof,
                "  {name:<30} {:>8.1} us  {:>5.1} %  {nd:>4} dispatches",
                us / k,
                100.0 * us / gpu_us
            )
            .unwrap();
        }
        print!("{prof}");
        // per-dispatch averages: index, family, kernel, µs
        if let Ok(path) = std::env::var("BENCH_DUMP") {
            let sec = dec.sections();
            let mut d = String::from("index\tfamily\tkernel\tus\n");
            for (i, (label, us)) in each.iter().enumerate() {
                let f = sec.iter().rev().find(|s| s.1 <= i).map_or("?", |s| s.0);
                writeln!(d, "{i}\t{f}\t{label}\t{:.3}", us / k).unwrap();
            }
            std::fs::write(&path, d).unwrap();
            println!("per-dispatch dump: {path}");
        }
        for l in prof.lines() {
            writeln!(tsv, "# {l}").unwrap();
        }
        profile_text = prof;
    }
    let gtt1 = sysfs("mem_info_gtt_used");
    writeln!(
        tsv,
        "# GTT {:+.0} MiB over the run; power level at end {}",
        mib(&gtt1) - mib(&gtt0),
        sysfs("power_dpm_force_performance_level")
    )
    .unwrap();
    std::fs::create_dir_all(Path::new(&out).parent().unwrap()).unwrap();
    std::fs::write(&out, tsv).unwrap();
    println!("wrote {out}");
    let p = jl
        .end(json!({
            "summary": summary,
            "gtt_delta_mib": mib(&gtt1) - mib(&gtt0),
            "profile": (profile > 0).then_some(profile_text),
        }))
        .unwrap();
    println!("wrote {}", p.display());
    dec.destroy();
    dw.free(&g);
}
