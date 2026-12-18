//! Endpoint benchmark runner (TODO B1): the request
//! shape of `bench/PROTOCOL.md` against any OpenAI endpoint (the engine, llama-swap, llama-server),
//! results as JSONL with the environment block of [`benchrun`].
//!
//!   cargo run -p benchrun --release --bin bench-endpoint -- [--url http://127.0.0.1:8090]
//!       [--model amd-engine] [--prompts copy,long,reason] [--seeds 5] [--n 512] [--temp 1.0]
//!       [--no-warmup] [--label TEXT] [--out bench/results/endpoint-STAMP.jsonl]
//!       [--expect-prompt-tokens 1328,20043,410] [--warm]
//!       [--two-turn [--n1 8192] [--tool-result FILE] [--followup TEXT]]
//!
//! `--two-turn` (TODO B7): per seed a cold turn 1 with `--n1` tokens of room, then turn 2 on the warm
//! prefix (`two_turn.rs`); both turns are reported apart. `--expect-prompt-tokens` checks turn 1.
//! `--warm` (TODO M2): `cache_prompt: true`, so every seed after a workload's first reuses the prompt and
//! the run is nearly all decode. With `--expect-prompt-tokens` check the total and require
//! one new token per repeat on the engine.
//!
//!
//! See `bench/PROTOCOL.md` for request settings and `bench/workloads/README.md`
//! for prompt lookup. The first JSONL line captures the server config from
//! `/v1/models` and hashes every workload. The closing line summarizes prefill,
//! committed decode, and the server's round latency.

mod acc;
mod share;
mod two_turn;

use acc::Acc;
use benchrun::{Jsonl, default_model, gpu_now, repo, stamp};
use serde_json::{Value, json};
use std::time::{Duration, Instant};

const USAGE: &str = "\
bench-endpoint: the benchmark requests of bench/PROTOCOL.md against an OpenAI endpoint

  bench-endpoint [--url http://127.0.0.1:8090] [--model amd-engine] [--prompts copy,long,reason]
      [--seeds 5] [--n 512] [--temp 1.0] [--no-warmup] [--warm] [--label TEXT]
      [--out bench/results/endpoint-STAMP.jsonl] [--expect-prompt-tokens 1307,19505,407]
      [--two-turn [--n1 8192] [--tool-result FILE] [--followup TEXT]]

--url      the server (amd-engine-server listens on port 8090 by default)
--model    the model name sent in each request
--ngram FILE  local copy of the server's replacement table. Overrides AMD_ENGINE_NGRAM.
--prompts  names of files in bench/workloads/ (NAME.json or NAME.txt), or paths with a /;
           AMD_ENGINE_WORKLOADS names another directory to look in first
--no-warmup  skip the warm-up request (novel.txt, 64 tokens) before the measured ones
--warm       reuse prompts. With --expect-prompt-tokens, require one new token after seed 1

Requests are non-streaming: every row carries `tok_s` (decode speed inside the engine, from its
`timings`) and `ext_tok_s` (the same speed seen from outside: completion tokens over the whole wall
time, prefill included). The engine's `--stream-whole` sends a streaming answer in one burst.
";

fn prompt_count(warm: bool, seed: u32, new: Option<u64>, cached: Option<u64>) -> Option<u64> {
    let (n, c) = (new?, cached?);
    match (warm, seed) {
        (false, _) if c == 0 => Some(n),
        (true, 1) => n.checked_add(c),
        (true, _) if n == 1 && c > 0 => n.checked_add(c),
        _ => None,
    }
}

fn die(msg: String) -> ! {
    eprintln!("bench-endpoint: {msg}");
    std::process::exit(2)
}

fn get(url: &str) -> Option<Value> {
    let mut r = ureq::get(url)
        .config()
        .timeout_global(Some(Duration::from_secs(300)))
        .build()
        .call()
        .ok()?;
    r.body_mut().read_json().ok()
}

/// The model's entry in the server's model list (through llama-swap's upstream path first).
fn server_meta(url: &str, model: &str) -> Value {
    for u in [
        format!("{url}/upstream/{model}/v1/models"),
        format!("{url}/v1/models"),
    ] {
        if let Some(v) = get(&u) {
            let data = v["data"].as_array().cloned().unwrap_or_default();
            let hit = data
                .iter()
                .find(|m| {
                    m["id"] == model
                        || m["aliases"]
                            .as_array()
                            .is_some_and(|a| a.contains(&json!(model)))
                })
                .or(data.first());
            if let Some(m) = hit {
                return share::server(m);
            }
        }
    }
    Value::Null
}

/// One benchmark workload: a prompt file (one user message) or a captured request.
pub struct Workload {
    pub name: String,
    pub path: std::path::PathBuf,
    /// a prompt's text, or the captured request body
    pub body: Value,
}

fn workload(name: &str) -> Workload {
    if let Some(path) = gguf::locate::workload(name) {
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| die(format!("{}: {e}", path.display())));
        let body = if path.extension().is_some_and(|e| e == "json") {
            let v: Value = serde_json::from_str(&text)
                .unwrap_or_else(|e| die(format!("{}: {e}", path.display())));

            if !v["messages"].is_array() {
                die(format!("{}: no `messages` array", path.display()));
            }

            v
        } else {
            Value::String(text)
        };

        return Workload {
            name: share::name(name).to_owned(),
            path,
            body,
        };
    }
    let dirs: Vec<String> = gguf::locate::workload_dirs()
        .iter()
        .map(|d| d.display().to_string())
        .collect();
    die(format!(
        "workload {name:?}: no {name}.json or {name}.txt in {} (AMD_ENGINE_WORKLOADS adds a directory)",
        dirs.join(", ")
    ))
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.iter().any(|x| x == "--help" || x == "-h") {
        return print!("{USAGE}");
    }
    const VALUES: [&str; 13] = [
        "--ngram",
        "--url",
        "--model",
        "--prompts",
        "--seeds",
        "--n",
        "--temp",
        "--label",
        "--out",
        "--expect-prompt-tokens",
        "--n1",
        "--tool-result",
        "--followup",
    ];

    const FLAGS: [&str; 3] = ["--no-warmup", "--two-turn", "--warm"];

    let mut i = 0;
    let mut table = None;
    while i < a.len() {
        if VALUES.contains(&a[i].as_str()) && i + 1 < a.len() {
            if a[i] == "--ngram" && table.replace(a[i + 1].clone().into()).is_some() {
                die("duplicate --ngram".into());
            }
            i += 2;
        } else if FLAGS.contains(&a[i].as_str()) {
            i += 1;
        } else {
            die(format!(
                "unknown argument {:?}; options: {} {}",
                a[i],
                VALUES.join(" "),
                FLAGS.join(" ")
            ));
        }
    }
    let table = model::ngram::resolve(table).unwrap_or_else(|e| die(e.to_string()));
    let arg = |k: &str, d: &str| {
        a.iter()
            .position(|x| x == k)
            .map_or(d.to_string(), |i| a[i + 1].clone())
    };
    let url = arg("--url", "http://127.0.0.1:8090");
    let url = url.trim_end_matches('/').to_string();

    let model = arg("--model", "amd-engine");

    let prompts: Vec<String> = arg("--prompts", "copy,long,reason")
        .split(',')
        .map(String::from)
        .collect();

    let expected = a
        .iter()
        .position(|x| x == "--expect-prompt-tokens")
        .map(|i| {
            let counts: Vec<u64> = a[i + 1]
                .split(',')
                .map(|s| {
                    s.parse()
                        .ok()
                        .filter(|&n| n > 0)
                        .unwrap_or_else(|| die(format!("invalid expected prompt count {s:?}")))
                })
                .collect();

            if counts.len() != prompts.len() {
                die("provide one expected token count per prompt".into());
            }

            counts
        });

    let seeds: u32 = arg("--seeds", "5")
        .parse()
        .unwrap_or_else(|_| die("--seeds: a number".into()));

    let n: u32 = arg("--n", "512")
        .parse()
        .unwrap_or_else(|_| die("--n: a number".into()));

    let temp: f64 = arg("--temp", "1.0")
        .parse()
        .unwrap_or_else(|_| die("--temp: a number".into()));

    let warmup = !a.iter().any(|x| x == "--no-warmup");
    let reuse = a.iter().any(|x| x == "--warm");

    let two = a.iter().any(|x| x == "--two-turn").then(|| two_turn::Opts {
        n1: arg("--n1", "8192")
            .parse()
            .unwrap_or_else(|_| die("--n1: a number".into())),
        n,
        tool_result: a.iter().position(|x| x == "--tool-result").map_or(
            "Done. The command finished without output.".into(),
            |i| {
                std::fs::read_to_string(&a[i + 1])
                    .unwrap_or_else(|e| die(format!("--tool-result {}: {e}", a[i + 1])))
            },
        ),
        followup: arg(
            "--followup",
            "Thanks. Explain the most important step of your answer again in two sentences.",
        ),
    });

    let out = arg(
        "--out",
        &repo()
            .join(format!("bench/results/endpoint-{}.jsonl", stamp()))
            .to_string_lossy(),
    );

    let works: Vec<Workload> = prompts.iter().map(|p| workload(p)).collect();
    // the warm-up prompt is read only if a warm-up is sent: `--no-warmup` runs without the file
    let warm = warmup.then(|| workload("novel"));

    let body = |w: &Workload, n: u32, seed: u32, cache: bool| {
        let mut b = match &w.body {
            Value::String(prompt) => {
                json!({"messages": [{"role": "user", "content": prompt}]})
            }
            req => req.clone(),
        };

        let o = b.as_object_mut().unwrap();

        for k in ["_workload", "stream", "stream_options"] {
            o.remove(k);
        }

        for (k, v) in [
            ("model", json!(model)),
            ("max_tokens", json!(n)),
            ("temperature", json!(temp)),
            ("top_p", json!(0.95)),
            ("top_k", json!(20)),
            ("seed", json!(seed)),
            ("cache_prompt", json!(cache)),
        ] {
            o.insert(k.into(), v);
        }

        b
    };

    let post = |b: &Value| -> Result<(Value, f64), String> {
        let t0 = Instant::now();

        let mut r = ureq::post(format!("{url}/v1/chat/completions"))
            .config()
            .timeout_global(Some(Duration::from_secs(900)))
            .http_status_as_error(false)
            .build()
            .send_json(b)
            .map_err(|e| e.to_string())?;

        let status = r.status();
        let v: Value = r.body_mut().read_json().map_err(|e| e.to_string())?;

        if !status.is_success() {
            return Err(format!("HTTP {status}: {v}"));
        }

        Ok((v, t0.elapsed().as_secs_f64()))
    };

    let gpu_before = benchrun::gpu_now();
    let warmup_result = warm.as_ref().map(|w| post(&body(w, 64, 1, false)));
    // after the warm-up: the engine loads its model on the first request, so its config is now known
    let run = json!({
        "runner": "bench-endpoint",
        "label": a.iter().position(|x| x == "--label").map(|i| a[i + 1].clone()),
        "model": share::name(&model),
        "server": server_meta(&url, &model),
        "prompts": works.iter().map(|w| &w.name).collect::<Vec<_>>(),
        "expected_prompt_tokens": expected,
        "workloads": works.iter().map(|w| json!({
            "name": w.name,
            "kind": if w.body.is_string() { "prompt" } else { "request" },
            "bytes": std::fs::metadata(&w.path).map(|m| m.len()).ok(),
            "sha256": benchrun::sha256_file(&w.path),
        })).collect::<Vec<_>>(),
        "seeds": (1..=seeds).collect::<Vec<_>>(),
        "n": n,
        "sampling": {
            "temperature": temp,
            "top_p": 0.95,
            "top_k": 20,
            "cache_prompt": two.is_some() || reuse
        },
        "two_turn": two.as_ref().map(|o| json!({
            "n1": o.n1,
            "tool_result_bytes": o.tool_result.len(),
            "followup_bytes": o.followup.len(),
        })),
        "warmup": warm.as_ref().map(|_| "novel.txt, 64 tokens, seed 1"),
        // The block's own `gpu` is read after the warm-up, i.e. with the engine loaded.
        "gpu_before_warmup": gpu_before,
    });
    let model_path = default_model();
    let mut j = Jsonl::endpoint(&out, &model_path, table.as_deref(), run)
        .unwrap_or_else(|e| die(format!("{out}: {e}")));
    match warmup_result {
        Some(Ok((_, s))) => eprintln!("warm-up: {s:.2} s"),
        Some(Err(error)) => {
            j.end(json!({"error": true, "stage": "warmup"})).unwrap();
            die(format!("warm-up failed: {error}"));
        }
        None => {}
    }

    let mut summary = Vec::new();

    for (i, w) in works.iter().enumerate() {
        let name = &w.name;

        if let Some(o) = &two {
            let mut rows = Vec::new();
            let expect = expected.as_ref().map(|e| e[i]);

            let r = two_turn::run(w, seeds, o, expect, &body, &post, &mut |v| rows.push(v));

            for v in rows {
                j.row(v).unwrap();
            }

            match r {
                Ok(acc) => summary.extend(acc.iter().map(Acc::summary)),
                Err(e) => {
                    let e = format!("{name}: {e}");
                    j.end(json!({"error": true, "stage": "two-turn"})).unwrap();
                    die(e);
                }
            }

            continue;
        }

        let mut acc = Acc::new(name, None);

        for seed in 1..=seeds {
            let (v, wall) = match post(&body(w, n, seed, reuse)) {
                Ok(r) => r,
                Err(e) => {
                    j.row(json!({"prompt": name, "seed": seed, "error": true, "gpu": gpu_now()}))
                        .unwrap();
                    j.end(json!({"error": true, "stage": "request"})).unwrap();
                    die(format!("{name} seed {seed}: {e}"));
                }
            };

            j.row(acc.add(seed, &v, wall)).unwrap();

            let t = &v["timings"];
            let (new, cached) = (t["prompt_n"].as_u64(), t["cache_n"].as_u64());
            let counted = prompt_count(reuse, seed, new, cached);
            if let Some(expected) = &expected
                && counted != Some(expected[i])
            {
                let error = format!(
                    "{name} seed {seed}: expected {} {} prompt tokens, got prompt_n={} cache_n={}",
                    expected[i],
                    match (reuse, seed) {
                        (false, _) => "uncached",
                        (true, 1) => "cached + new",
                        (true, _) => "total (one new)",
                    },
                    t["prompt_n"],
                    t["cache_n"]
                );

                j.end(json!({"error": error})).unwrap();
                die(error);
            }
        }

        summary.push(acc.summary());
    }

    acc::print(&summary, seeds);

    let path = j.end(json!({"summary": summary})).unwrap();
    eprintln!("wrote {}", path.display());
}

#[test]
fn cache_misses_cannot_pass_as_warm_repeats() {
    assert_eq!(prompt_count(true, 1, Some(100), Some(0)), Some(100));
    assert_eq!(prompt_count(true, 2, Some(1), Some(99)), Some(100));
    assert_eq!(prompt_count(true, 2, Some(100), Some(0)), None);
    assert_eq!(prompt_count(true, 2, Some(2), Some(98)), None);
    assert_eq!(prompt_count(true, 2, Some(1), None), None);
    assert_eq!(prompt_count(false, 2, Some(100), Some(0)), Some(100));
    assert_eq!(prompt_count(false, 2, Some(1), Some(99)), None);
}
