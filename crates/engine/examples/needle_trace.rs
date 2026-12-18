//! Needle diagnostic on forced tokens (TODO NR3): where a needle is lost — in the selection or after it.
//!
//!   cargo run -p engine --release --example needle_trace -- --cases DIR [--only TEXT] [--list FILE]
//!       [--ctx 262144] [--prefill f16|dense|split] [--out DIR] [--no-scores] [--ids-only]
//!
//! DIR holds the cases `tools/needle.py --cases` wrote (one JSON each: the request's messages, the
//! needle's text, the secret). Per case with one secret: the request is rendered with thinking off,
//! the prompt goes through prefill as the server sends a cold one (chunks of `PF_MAX_TOK` from token
//! 0, the format of `--prefill`, default f16 = the served one; Q8_0 K/V above a context of 65536),
//! and the secret is then teacher-forced with plain steps. Recorded:
//! - per forced token: its log-probability and rank in the logits of the step before it — the sum
//!   over the secret's tokens is the measure every A/B of NR4 compares;
//! - per predicting step and trunk attention layer: for each block that holds needle tokens its
//!   score, its rank among the visible blocks and whether the kernel selected it, the score at rank
//!   512 (the cutoff), and how many of the 512 selected blocks the host's own top-k of the same
//!   scores does not have. The scores are computed on the host from the step's indexer queries
//!   ([`engine::decode::Snapshots::iq`]) and the cache's pooled keys, in f32 as `attn_score` does but
//!   not in its order of summation: a rank at a near-tie can be one off;
//! - per attention layer, for the question's tokens that went through prefill: how many selected at
//!   least one needle block.
//!
//! `<out>/needle_trace.jsonl`: one row per case. `<out>/ids/<id>.txt`: the prompt and the forced
//! tokens, comma-separated, for `tools/tensor-dump -T` (the same pass in llama.cpp), and
//! `<out>/ids/<id>.json`: prompt length, needle span and blocks, the forced tokens. `--ids-only` writes
//! these two and ends before the card is opened.

use engine::decode::{Decoder, PrefillFormat, pf_max, set_prefill_format};
use engine::sample::SampleParams;
use engine::weights::load;
use gpu::Gpu;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::time::Instant;

const LAYERS: usize = 10;
const K: usize = 512;

fn arg(a: &[String], k: &str, d: &str) -> String {
    a.iter()
        .position(|x| x == k)
        .map_or(d.to_string(), |i| a[i + 1].clone())
}

/// Token index at which byte `b` of the text lies (`starts` = the byte each token starts at).
fn token_at(starts: &[usize], b: usize) -> usize {
    starts.partition_point(|&s| s <= b) - 1
}

/// Scores of the first `nv` blocks as `attn_score` defines them: per head the dot product with the
/// block's pooled key, negative ones dropped, the sum scaled by 1 / sqrt(128).
fn scores(iq: &[f32], pooled: &[u8], nv: usize) -> Vec<f32> {
    let scale = 1.0 / (128f32).sqrt();
    (0..nv)
        .map(|b| {
            let key: Vec<f32> = pooled[b * 256..(b + 1) * 256]
                .chunks_exact(2)
                .map(|c| quant::f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect();
            let s: f32 = (0..4)
                .map(|h| {
                    let d: f32 = (0..128).map(|i| iq[h * 128 + i] * key[i]).sum();
                    d.max(0.0)
                })
                .sum();
            (s * scale).max(0.0)
        })
        .collect()
}

/// Rank of block `b` under the kernels' order: higher score first, then the lower block.
fn rank_of(sc: &[f32], b: usize) -> usize {
    sc.iter()
        .enumerate()
        .filter(|&(i, &s)| s > sc[b] || (s == sc[b] && i < b))
        .count()
}

fn log_softmax_at(logits: &[f32], tok: u32) -> (f64, usize, u32) {
    let m = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let z: f64 = logits.iter().map(|&l| (l as f64 - m).exp()).sum();
    let l = logits[tok as usize];
    let rank = logits.iter().filter(|&&x| x > l).count();
    let top = (0..logits.len())
        .max_by(|&i, &j| logits[i].total_cmp(&logits[j]))
        .unwrap();
    (l as f64 - m - z.ln(), rank, top as u32)
}

/// A case ready to run: the prompt's tokens with the forced ones behind them.
struct Prep {
    case: Value,
    id: String,
    ids: Vec<u32>,
    np: usize,
    forced: Vec<u32>,
    spans: Vec<[usize; 2]>,
    blocks: Vec<usize>,
    q0: usize,
}

/// Renders the case with thinking off, finds the needle's and the question's tokens and writes
/// `<out>/ids/<id>.txt` / `.json`. `None` (with a line saying why) for a case that is left out.
fn prepare(
    path: &Path,
    tok: &tokenizer::Tokenizer,
    tpl: &template::ChatTemplate,
    ctx: u32,
    out: &Path,
) -> Option<Prep> {
    let case: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let id = case["id"].as_str().unwrap().to_string();
    let secrets = case["secrets"].as_array().unwrap();
    if secrets.len() != 1 {
        println!("{id}: {} secrets, left out", secrets.len());
        return None;
    }
    let secret = secrets[0].as_str().unwrap();
    let prompt = tpl
        .render(
            &template::normalize_messages(&case["messages"]),
            None,
            Some(template::Effort::Off),
            true,
        )
        .unwrap();
    let mut ids = tok.encode(&prompt, true);
    let np = ids.len();
    let forced = tok.encode(secret, false);
    ids.extend(&forced);
    if ids.len() + 8 > ctx as usize {
        println!("{id}: {np} tokens do not fit a context of {ctx}, left out");
        return None;
    }
    // the byte every prompt token starts at; the needle's and the question's tokens from it
    let mut starts = Vec::with_capacity(np);
    let mut at = 0usize;
    for &t in &ids[..np] {
        starts.push(at);
        at += tok.token_bytes(t).len();
    }
    assert_eq!(
        at,
        prompt.len(),
        "{id}: the tokens do not add up to the prompt"
    );
    let mut blocks: Vec<usize> = Vec::new();
    let mut spans = Vec::new();
    for n in case["needles"].as_array().unwrap() {
        let text = n.as_str().unwrap().trim_end_matches('\n');
        let c = prompt
            .find(text)
            .unwrap_or_else(|| panic!("{id}: needle not in the prompt"));
        let (t0, t1) = (
            token_at(&starts, c),
            token_at(&starts, c + text.len() - 1) + 1,
        );
        spans.push([t0, t1]);
        blocks.extend(t0 / 4..=(t1 - 1) / 4);
    }
    let q0 = token_at(&starts, prompt.rfind("Question:").expect("the question"));
    let list = ids.iter().map(|t| t.to_string()).collect::<Vec<_>>();
    std::fs::write(out.join("ids").join(format!("{id}.txt")), list.join(",")).unwrap();
    std::fs::write(
        out.join("ids").join(format!("{id}.json")),
        json!({"id": id, "prompt_tokens": np, "forced": forced, "span": spans, "blocks": blocks,
            "question_from": q0, "secret": secret})
        .to_string(),
    )
    .unwrap();
    Some(Prep {
        case,
        id,
        ids,
        np,
        forced,
        spans,
        blocks,
        q0,
    })
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dir = PathBuf::from(arg(&a, "--cases", ""));
    assert!(
        dir.is_dir(),
        "--cases DIR: the directory tools/needle.py --cases wrote"
    );
    let only = arg(&a, "--only", "");
    let listed = (a.iter().any(|x| x == "--list"))
        .then(|| std::fs::read_to_string(arg(&a, "--list", "")).expect("--list FILE: case ids"));
    let ctx: u32 = arg(&a, "--ctx", "262144").parse().unwrap();
    let format = arg(&a, "--prefill", "f16");
    let with_scores = !a.iter().any(|x| x == "--no-scores");
    let out = PathBuf::from(arg(
        &a,
        "--out",
        &format!("bench/results/NR3-{}", benchrun::stamp()),
    ));
    std::fs::create_dir_all(out.join("ids")).unwrap();
    if std::env::var("PF_F16").is_err() {
        set_prefill_format(PrefillFormat::parse(&format).expect("--prefill f16, dense or split"));
    }
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "json"))
        .filter(|p| p.file_stem().unwrap().to_string_lossy().contains(&only))
        .filter(|p| {
            listed.as_ref().is_none_or(|l| {
                l.lines()
                    .any(|id| id.trim() == p.file_stem().unwrap().to_string_lossy())
            })
        })
        .collect();
    files.sort();

    let model_path = benchrun::default_model();
    let w = model::Weights::open(&model_path).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let tpl = template::ChatTemplate::from_gguf(&w.model).unwrap();
    let preps: Vec<Prep> = files
        .iter()
        .filter_map(|p| prepare(p, &tok, &tpl, ctx, &out))
        .collect();
    if a.iter().any(|x| x == "--ids-only") {
        println!(
            "{} cases written to {}",
            preps.len(),
            out.join("ids").display()
        );
        return;
    }
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &w.model, 1 << 30).unwrap();
    let q8 = ctx > 65536;
    let mut dec = Decoder::with_kv(
        &g,
        &dw,
        ctx,
        w.cfg.rms_eps,
        w.cfg.rope_freq_base as f32,
        false,
        q8,
    )
    .unwrap();
    dec.prefill_alloc().unwrap();
    dec.enable_snapshots().unwrap();
    dec.set_pf_sel_dump(true).unwrap();
    let pooled_off =
        engine::attn::kv_hot(ctx, q8) as u64 * 2 * engine::attn::AttnCache::cell_bytes(q8);
    let env = [
        "PF_F16",
        "PF_MAX_TOK",
        "PF_EXACT",
        "PF_ATTN_PAIR",
        "PF_ATTN_SCORE",
        "PF_EXP_GU",
        "PF_SINGLE",
        "PF_STAGE",
        "KV_HOT",
        "KV_SLOTS",
        "KV_SHALLOW",
        "TOPK_ONE",
        "ATTN_SCORE_WIN",
    ];
    let mut jl = benchrun::Jsonl::create(
        out.join("needle_trace.jsonl"),
        &model_path,
        json!({
            "runner": "examples/needle_trace", "ctx": ctx, "kv": if q8 { "q8_0" } else { "f16" },
            "prefill": format, "pf_max": pf_max(), "cases": dir, "scores": with_scores,
            "env": env.iter().filter_map(|k| std::env::var(k).ok().map(|v| format!("{k}={v}"))).collect::<Vec<_>>(),
        }),
    )
    .unwrap();
    println!(
        "# needle trace | ctx {ctx} {} | prefill {format}, chunks of {} | {} cases",
        if q8 { "Q8_0" } else { "F16" },
        pf_max(),
        preps.len()
    );

    let greedy = SampleParams::greedy();
    for Prep {
        case,
        id,
        ids,
        np,
        forced,
        spans,
        blocks,
        q0,
    } in preps
    {
        let rows = model::ple::rows_for_sequence(&w.cfg, &ids);
        let ples = |p: usize, n: usize| -> Vec<f32> {
            rows[p..p + n]
                .iter()
                .flat_map(|r| model::ple::embedding(&w, r))
                .collect()
        };
        dec.reset().unwrap();
        let t0 = Instant::now();
        // prefill: every prompt token but the last; the question's tokens' selections on the way
        let (mut pos, mut asked, mut hits) = (0usize, 0usize, [0usize; LAYERS]);
        while pos < np - 1 {
            let n = (np - 1 - pos).min(pf_max() as usize);
            dec.prefill(&ids[pos..pos + n], pos as u32, &ples(pos, n), false)
                .unwrap();
            if pos + n > q0 {
                let sel = dec.pf_sel().unwrap();
                for (_, layers) in sel.iter().enumerate().filter(|(c, _)| pos + c >= q0) {
                    asked += 1;
                    for (l, s) in layers.iter().enumerate() {
                        hits[l] +=
                            blocks.iter().any(|b| s.binary_search(&(*b as u32)).is_ok()) as usize;
                    }
                }
            }
            pos += n;
        }
        let pf_s = t0.elapsed().as_secs_f64();
        // the last prompt token and the forced ones: each step predicts the next forced token
        let (mut steps, mut sum) = (Vec::new(), 0.0f64);
        for &want in &forced {
            dec.step(ids[pos], pos as u32, &ples(pos, 1), &greedy)
                .unwrap();
            let (lp, rank, top) = log_softmax_at(&dec.logits().unwrap(), want);
            sum += lp;
            let snap = dec.snapshots().unwrap();
            let nv = (pos + 1) / 4;
            let mut layers = Vec::new();
            for l in 0..LAYERS {
                let sel = &snap.sel[l];
                let mut row = json!({"layer": 3 + 4 * l,
                    "selected": blocks.iter().map(|b| sel.binary_search(&(*b as u32)).is_ok()).collect::<Vec<_>>()});
                if with_scores {
                    let pooled = dec.cache_read(l, pooled_off, nv * 256).unwrap();
                    let sc = scores(&snap.iq[l], &pooled, nv);
                    let mut order: Vec<usize> = (0..nv).collect();
                    order.sort_unstable_by(|&x, &y| sc[y].total_cmp(&sc[x]).then(x.cmp(&y)));
                    let top_k: std::collections::HashSet<u32> =
                        order.iter().take(K).map(|&b| b as u32).collect();
                    let closed = || blocks.iter().filter(|&&b| b < nv);
                    row["rank"] = json!(closed().map(|&b| rank_of(&sc, b)).collect::<Vec<_>>());
                    row["score"] = json!(closed().map(|&b| sc[b]).collect::<Vec<_>>());
                    row["cutoff"] = json!(order.get(K - 1).map(|&b| sc[b]));
                    row["best"] = json!(order.first().map(|&b| sc[b]));
                    row["positive"] = json!(sc.iter().filter(|&&s| s > 0.0).count());
                    row["host_differs"] = json!(sel.iter().filter(|b| !top_k.contains(b)).count());
                }
                layers.push(row);
            }
            steps.push(json!({
                "pos": pos, "predicts": want, "piece": String::from_utf8_lossy(&tok.token_bytes(want)),
                "logprob": lp, "rank": rank, "top": top,
                "top_piece": String::from_utf8_lossy(&tok.token_bytes(top)), "visible_blocks": nv, "layers": layers,
            }));
            pos += 1;
        }
        let first = steps[0]["logprob"].as_f64().unwrap();
        let ranks: Vec<u64> = steps.iter().map(|s| s["rank"].as_u64().unwrap()).collect();
        let sel_layers = (0..LAYERS)
            .filter(|&l| {
                steps.iter().any(|s| {
                    s["layers"][l]["selected"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .any(|v| v == true)
                })
            })
            .count();
        println!(
            "{id}: {np} tokens, needle tokens {spans:?}, prefill {pf_s:.1} s | forced {:?}: logprob {sum:.3} \
             (first {first:.3}), ranks {ranks:?} | needle selected in {sel_layers} of {LAYERS} layers at the answer, \
             by {:?} of {asked} question tokens per layer",
            forced
                .iter()
                .map(|&t| String::from_utf8_lossy(&tok.token_bytes(t)).into_owned())
                .collect::<Vec<_>>(),
            hits,
        );
        jl.row(json!({
            "type": "case", "id": id, "kind": case["kind"], "size": case["size"], "at": case["at"],
            "distract": case["distract"], "border": case["border"], "prompt_tokens": np, "span": spans,
            "blocks": blocks, "question_from": q0, "question_tokens": asked, "question_hits": hits,
            "forced": forced, "logprob": sum, "first_logprob": first, "ranks": ranks, "greedy": ranks.iter().all(|&r| r == 0),
            "layers_selecting": sel_layers, "prefill_s": pf_s, "steps": steps,
        }))
        .unwrap();
    }
    jl.end(json!({})).unwrap();
}
