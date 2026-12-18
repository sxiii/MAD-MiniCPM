//! One group of requests (a workload, or one turn of the two-turn mode): its JSONL rows and summary.

use benchrun::{gpu_now, spread, spread_line};
use serde_json::{Value, json};

#[derive(Default)]
pub struct Acc {
    prompt: String,
    /// 1 or 2 in the two-turn mode
    turn: Option<u32>,
    tps: Vec<f64>,
    /// the same speed seen from outside the engine: completion tokens over the whole wall time
    ext_tps: Vec<f64>,
    prompt_tps: Vec<f64>,
    prompt_ms: Vec<f64>,
    ttft_ms: Vec<f64>,
    first_decode_ms: Vec<f64>,
    cache_n: Vec<f64>,
    predicted_n: Vec<f64>,
    /// per request: the server's round latency quantiles (the engine reports them, llama.cpp not)
    rq: [Vec<f64>; 3],
    drafted: u64,
    accepted: u64,
    /// the engine's host timeline (TODO B4): per part the sum over the requests of µs per round
    host: serde_json::Map<String, Value>,
    host_n: usize,
    finish: Vec<String>,
}

/// FNV-1a over the answer's text, reasoning and tool calls (names and arguments; call ids are left out).
fn text_hash(msg: &Value) -> String {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut eat = |s: &str| {
        for b in s.bytes().chain([0]) {
            h = (h ^ b as u64).wrapping_mul(0x0100_0000_01b3);
        }
    };
    eat(msg["content"].as_str().unwrap_or(""));
    eat(msg["reasoning_content"].as_str().unwrap_or(""));
    for c in msg["tool_calls"].as_array().into_iter().flatten() {
        eat(&c["function"].to_string());
    }
    format!("{h:016x}")
}

impl Acc {
    pub fn new(prompt: &str, turn: Option<u32>) -> Acc {
        Acc {
            prompt: prompt.to_string(),
            turn,
            ..Acc::default()
        }
    }

    /// Books one response and returns its JSONL row.
    pub fn add(&mut self, seed: u32, v: &Value, wall: f64) -> Value {
        let t = &v["timings"];
        let num = |k: &str| t[k].as_f64();
        let first_decode = num("ttft_ms")
            .zip(num("prompt_ms"))
            .map(|(first, prompt)| first - prompt);
        let gpu = gpu_now();
        let tok_s = num("predicted_per_second")
            .or_else(|| Some(num("predicted_n")? / num("predicted_ms")? * 1e3));
        // outside the engine: the client's own clock over the whole request (prefill included),
        // to sit beside `tok_s`, the engine's decode-only number
        let ext_tok_s = num("predicted_n").filter(|_| wall > 0.0).map(|n| n / wall);
        let (dn, da) = (
            t["draft_n"].as_u64().unwrap_or(0),
            t["draft_n_accepted"].as_u64().unwrap_or(0),
        );
        self.drafted += dn;
        self.accepted += da;
        let finish = v["choices"][0]["finish_reason"].clone();
        let msg = &v["choices"][0]["message"];
        let mut row = json!({
            "prompt": self.prompt,
            "seed": seed,
            "prompt_n": t["prompt_n"],
            "cache_n": t["cache_n"],
            "predicted_n": t["predicted_n"],
            "finish_reason": finish,
            // same text = same tokens: lets two server configurations be compared round by round
            "text_hash": text_hash(msg),
            "tok_s": tok_s,
            "ext_tok_s": ext_tok_s,
            "prompt_tps": t["prompt_per_second"],
            "prompt_ms": t["prompt_ms"],
            "draft_n": dn,
            "draft_n_accepted": da,
            // certain rejections, target outside the draft shortlist (TODO B6; engine server only)
            "draft_n_short_miss": t["draft_n_short_miss"],
            "ttft_ms": t["ttft_ms"],
            "first_decode_ms": first_decode,
            "total_ms": t["total_ms"],
            "wall_s": wall,
            "gtt_used_mib": gpu["gtt_used_mib"],
            "gpu": gpu,
            "usage": v["usage"],
            "timings": t,
        });
        if let Some(turn) = self.turn {
            row["turn"] = json!(turn);
        }
        eprintln!(
            "{}{} seed {seed}: {} + {} cached prompt tokens, {} tokens at {:.1} tok/s inside · \
             {:.1} outside ({}), drafts {da}/{dn}, wall {wall:.2} s",
            self.prompt,
            self.turn.map_or(String::new(), |t| format!(" turn {t}")),
            t["prompt_n"],
            t["cache_n"],
            t["predicted_n"],
            tok_s.unwrap_or(0.0),
            ext_tok_s.unwrap_or(0.0),
            finish.as_str().unwrap_or("?"),
        );
        self.tps.extend(tok_s);
        self.ext_tps.extend(ext_tok_s);
        self.prompt_tps.extend(num("prompt_per_second"));
        self.prompt_ms.extend(num("prompt_ms"));
        self.ttft_ms.extend(num("ttft_ms"));
        self.first_decode_ms.extend(first_decode);
        self.cache_n.extend(num("cache_n"));
        self.predicted_n.extend(num("predicted_n"));
        self.finish.push(finish.as_str().unwrap_or("?").to_string());
        if let Some(h) = t["host_us"].as_object() {
            self.host_n += 1;
            for (k, v) in h {
                let a = self.host.entry(k.clone()).or_insert(json!(0.0));
                *a = json!(a.as_f64().unwrap_or(0.0) + v.as_f64().unwrap_or(0.0));
            }
        }
        for (v, k) in self.rq.iter_mut().zip(["p10", "median", "p90"]) {
            v.extend(t["round_ms"][k].as_f64());
        }
        row
    }

    pub fn summary(&self) -> Value {
        let rq = &self.rq;
        let mut s = json!({
            "prompt": self.prompt,
            "tok_s": spread(&self.tps),
            "ext_tok_s": spread(&self.ext_tps),
            "prompt_tps": spread(&self.prompt_tps),
            "prompt_ms": spread(&self.prompt_ms),
            "ttft_ms": spread(&self.ttft_ms),
            "first_decode_ms": spread(&self.first_decode_ms),
            "cache_n": spread(&self.cache_n),
            "predicted_n": spread(&self.predicted_n),
            "finish_reason": self.finish,
            "draft_acceptance": (self.drafted > 0)
                .then(|| self.accepted as f64 / self.drafted as f64),
            // the median over the requests of each request's own p10 / median / p90
            "round_ms": (!rq[1].is_empty()).then(|| json!({
                "p10": spread(&rq[0])["median"],
                "median": spread(&rq[1])["median"],
                "p90": spread(&rq[2])["median"],
            })),
            // mean over the requests of the server's `timings.host_us`
            "host_us": (self.host_n > 0).then(|| self.host.iter().map(|(k, v)| {
                let mean = v.as_f64().unwrap_or(0.0) / self.host_n as f64;
                (k.clone(), json!((10.0 * mean).round() / 10.0))
            }).collect::<serde_json::Map<_, _>>()),
        });
        if let Some(turn) = self.turn {
            s["turn"] = json!(turn);
        }
        s
    }
}

/// The closing console table.
pub fn print(summary: &[Value], seeds: u32) {
    eprintln!(
        "\ndecode tok/s inside (the engine) / outside (wall over tokens), min / p10 / median / p90 / max \
         over {seeds} seeds; round ms p10 / median / p90:"
    );
    for s in summary {
        let name = match s["turn"].as_u64() {
            Some(t) => format!("{} t{t}", s["prompt"].as_str().unwrap_or("")),
            None => s["prompt"].as_str().unwrap_or("").to_string(),
        };
        let r = &s["round_ms"];
        let outside = if s["ext_tok_s"].is_null() {
            String::new()
        } else {
            format!("   outside {}", spread_line(&s["ext_tok_s"]))
        };
        eprintln!(
            "  {name:<18} {}{outside}{}",
            spread_line(&s["tok_s"]),
            if r.is_null() {
                String::new()
            } else {
                format!(
                    "   rounds {:.2} / {:.2} / {:.2} ms",
                    r["p10"].as_f64().unwrap_or(f64::NAN),
                    r["median"].as_f64().unwrap_or(f64::NAN),
                    r["p90"].as_f64().unwrap_or(f64::NAN)
                )
            }
        );
        if !s["ttft_ms"].is_null() {
            eprintln!(
                "  {name:<18} prefill tok/s {}   TTFT ms {}   cached {}",
                spread_line(&s["prompt_tps"]),
                spread_line(&s["ttft_ms"]),
                s["cache_n"]["median"],
            );
        }
        if let Some(h) = s["host_us"].as_object() {
            let line: Vec<String> = h.iter().map(|(k, v)| format!("{k} {v}")).collect();
            eprintln!("  {:<18} host µs per round: {}", "", line.join(" · "));
        }
    }
}
