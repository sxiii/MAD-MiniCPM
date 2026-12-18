//! End to end (TODO 4.11): the full GPU decode step generates greedily; the CPU oracle (`reference`,
//! Act::F32, F16 KV like the GPU cache) is then run teacher-forced on the same tokens in one batch, and
//! every generated step is compared: argmax, KL(p_cpu ‖ p_gpu), logits rel-L2. A step where the oracle
//! would have picked another token is only accepted when its own margin is tiny (a near-tie).
//! The prompt is fed one token at a time through the same decode step (no prefill path yet).
//!
//! `cargo test -p engine --release --test e2e -- --ignored --nocapture`  (E2E_N = generated tokens, 256)

use engine::decode::Decoder;
use engine::sample::{N_VOCAB, SampleParams};
use engine::weights::load;
use gpu::Gpu;
use reference::{KvFmt, Logits, Opts, Reference, State, Trace, ops::Act};
use std::time::Instant;

/// Largest oracle margin (logit units) at which a different greedy pick counts as a near-tie.
/// Calibrated by `oracle_sensitivity`: the oracle against itself with F16 vs F32 K/V differs by logits
/// rel-L2 8.5e-2 at 420 tokens and by KL 0.37 (another argmax) at 3,000, while GPU vs oracle stays far below
/// that (2.3e-3 at 420, `depth_layers`). Flips with margins below this are the model's own noise.
const TIE: f32 = 0.5;
const CTX: u32 = 65536;

fn chat(t: &template::ChatTemplate, user: &str) -> String {
    let msgs = serde_json::json!([{"role": "user", "content": user}]);
    t.render(
        &template::normalize_messages(&msgs),
        None,
        Some(template::Effort::High),
        true,
    )
    .unwrap()
}

fn softmax(l: &[f32]) -> Vec<f64> {
    let m = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let e: Vec<f64> = l.iter().map(|&v| (v as f64 - m).exp()).collect();
    let s: f64 = e.iter().sum();
    e.into_iter().map(|v| v / s).collect()
}
fn kl(p: &[f64], q: &[f64]) -> f64 {
    p.iter()
        .zip(q)
        .filter(|(a, _)| **a > 0.0)
        .map(|(a, b)| a * (a / b.max(1e-300)).ln())
        .sum()
}
fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let (mut d, mut n) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        d += (*x as f64 - *y as f64).powi(2);
        n += (*y as f64).powi(2);
    }
    (d / n).sqrt()
}
fn argmax(v: &[f32]) -> usize {
    let mut m = 0;
    for i in 1..v.len() {
        if v[i] > v[m] {
            m = i;
        }
    }
    m
}

struct Ctx<'a> {
    w: &'a model::Weights,
    tok: &'a tokenizer::Tokenizer,
    r: Reference<'a>,
}

/// Generates `n_gen` greedy tokens after `ids` on the GPU, then compares every step with the oracle
/// (prompt in chunks of 512 without logits, then prompt tail + generated tokens with logits).
/// Returns the number of steps where the oracle disagrees by a margin of more than `tie`.
fn run_case(c: &Ctx, dec: &mut Decoder, name: &str, ids: &[u32], n_gen: usize, tie: f32) -> usize {
    let w = c.w;
    dec.reset().unwrap();
    let np = ids.len();
    let mut seq = ids.to_vec();
    let mut gl: Vec<Vec<f32>> = Vec::new();
    let rows = model::ple::rows_for_sequence(&w.cfg, ids);
    let t0 = Instant::now();
    let (mut t_gen, mut t_prompt) = (0f64, 0f64);
    let mut pos = 0usize;
    while gl.len() < n_gen {
        let cur = seq[pos];
        let row = if pos < np {
            rows[pos]
        } else {
            model::ple::rows(
                &w.cfg,
                cur,
                [Some(seq[pos - 1]), pos.checked_sub(2).map(|i| seq[i])],
            )
        };
        let ple = model::ple::embedding(w, &row);
        let ts = Instant::now();
        let (o, _) = dec
            .step(cur, pos as u32, &ple, &SampleParams::greedy())
            .unwrap();
        if pos + 1 >= np {
            t_gen += ts.elapsed().as_secs_f64();
            gl.push(dec.logits().unwrap());
            seq.push(o.token);
        } else {
            t_prompt += ts.elapsed().as_secs_f64();
        }
        pos += 1;
    }
    let t_gpu = t0.elapsed().as_secs_f64();
    let text = String::from_utf8_lossy(&c.tok.decode(&seq[np..])).into_owned();
    // oracle, teacher-forced on the GPU's tokens
    let t1 = Instant::now();
    let mut st = State::new(w);
    for ch in ids[..np - 1].chunks(512) {
        c.r.forward(&mut st, ch, Logits::None, &mut Trace::off());
    }
    let out = c.r.forward(
        &mut st,
        &seq[np - 1..np + n_gen - 1],
        Logits::All,
        &mut Trace::off(),
    );
    let t_cpu = t1.elapsed().as_secs_f64();
    let nv = N_VOCAB as usize;
    let (mut same, mut ties, mut bad) = (0, 0, 0);
    let (mut wkl, mut wl2) = (0f64, 0f64);
    let mut l2s = Vec::new();
    for (i, lg) in gl.iter().enumerate() {
        let lc = &out.logits[i * nv..(i + 1) * nv];
        wkl = wkl.max(kl(&softmax(lc), &softmax(lg)));
        let l2 = rel_l2(lg, lc);
        wl2 = wl2.max(l2);
        l2s.push(l2);
        let gt = seq[np + i] as usize;
        let ct = argmax(lc);
        if ct == gt {
            same += 1;
        } else {
            let m = lc[ct] - lc[gt];
            println!("  {name} step {i}: GPU {gt}, oracle {ct}, oracle margin {m:.4}");
            if m <= tie { ties += 1 } else { bad += 1 }
        }
    }
    l2s.sort_by(f64::total_cmp);
    println!(
        "{name}: {np} prompt tokens, {n_gen} generated: argmax equal {same}, near-ties {ties}, wrong {bad}; \
         worst KL {wkl:.1e}, logits rel-L2 median {:.1e} worst {wl2:.1e}; GPU {t_gpu:.1} s (prompt {:.2} ms/token, \
         generated {:.2} ms/token incl. logits download), oracle {t_cpu:.0} s",
        l2s[l2s.len() / 2],
        1e3 * t_prompt / (np - 1).max(1) as f64,
        1e3 * t_gen / n_gen as f64
    );
    println!("  text: {:?}", text.chars().take(300).collect::<String>());
    bad
}

fn setup() -> (model::Weights, tokenizer::Tokenizer, template::ChatTemplate) {
    let mp = gguf::locate::model_path();
    let w = model::Weights::open(&mp).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let tpl = template::ChatTemplate::from_gguf(&w.model).unwrap();
    (w, tok, tpl)
}

fn prompt_file(f: &str) -> String {
    gguf::locate::prompt(f)
}

const ORACLE: Opts = Opts {
    act: Act::F32,
    kv: KvFmt::F16,
};

#[test]
#[ignore = "needs the GPU"]
fn greedy_vs_reference() {
    let n_gen: usize = std::env::var("E2E_N").map_or(256, |s| s.parse().unwrap());
    let (w, tok, tpl) = setup();
    let prompts: Vec<(&str, Vec<u32>)> = vec![
        ("reason", tok.encode(&chat(&tpl, &prompt_file("reason.txt")), true)),
        ("copy", tok.encode(&chat(&tpl, &prompt_file("copy.txt")), true)),
        (
            "code",
            tok.encode(
                "use std::collections::HashMap;\n\n/// LRU cache with a fixed capacity.\npub struct Lru<K, V> {\n",
                true,
            ),
        ),
    ];
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &w.model, 1 << 30).unwrap();
    let mut dec = Decoder::new(
        &g,
        &dw,
        CTX,
        w.cfg.rms_eps,
        w.cfg.rope_freq_base as f32,
        false,
    )
    .unwrap();
    let (nd, nb) = dec.launches();
    println!("decode step: {nd} dispatches, {nb} barriers");
    let c = Ctx {
        w: &w,
        tok: &tok,
        r: Reference::new(&w, ORACLE),
    };
    let bad: usize = prompts
        .iter()
        .map(|(name, ids)| run_case(&c, &mut dec, name, ids, n_gen, TIE))
        .sum();
    dec.destroy();
    dw.free(&g);
    assert_eq!(bad, 0);
}

/// The long-context half of 4.11: `long.txt` (≈ 20K tokens, 256 generated) and `long80k.txt`
/// (65,288 tokens, 200 generated so it fits the 65536 parity context). E2E_LONG = 20k | 80k | both.
#[test]
#[ignore = "needs the GPU; the 80K oracle takes hours"]
fn greedy_long_context() {
    let which = std::env::var("E2E_LONG").unwrap_or_else(|_| "20k".into());
    let (w, tok, tpl) = setup();
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &w.model, 1 << 30).unwrap();
    let mut dec = Decoder::new(
        &g,
        &dw,
        CTX,
        w.cfg.rms_eps,
        w.cfg.rope_freq_base as f32,
        false,
    )
    .unwrap();
    let c = Ctx {
        w: &w,
        tok: &tok,
        r: Reference::new(&w, ORACLE),
    };
    let mut bad = 0;
    for (name, file, n_gen) in [
        ("long 20K", "long.txt", 256usize),
        ("long 80K", "long80k.txt", 200),
    ] {
        if !(which == "both" || name.ends_with(&which.to_uppercase())) {
            continue;
        }
        let ids = tok.encode(&chat(&tpl, &prompt_file(file)), true);
        assert!(
            ids.len() + n_gen <= CTX as usize,
            "{name}: {} tokens",
            ids.len()
        );
        bad += run_case(&c, &mut dec, name, &ids, n_gen, TIE);
    }
    dec.destroy();
    dw.free(&g);
    assert_eq!(bad, 0);
}

/// Drift diagnostic: the same prompt tokens through the GPU step and the oracle; per position the
/// final residual (`h_nextn`) and logits are compared. Shows whether the end-to-end difference grows
/// with depth or comes in jumps (near-tie expert flips, f16 rounding of K/V).
/// `cargo test -p engine --release --test e2e drift -- --ignored --nocapture`
#[test]
#[ignore = "needs the GPU"]
fn drift() {
    let mp = gguf::locate::model_path();
    let w = model::Weights::open(&mp).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let ids = tok.encode(
        "use std::collections::HashMap;\n\n/// LRU cache with a fixed capacity.\npub struct Lru<K, V> {\n    capacity: usize,\n    map: HashMap<K, V>,\n}\n",
        true,
    );
    let t_n = ids.len();
    let mut tr = Trace::all();
    let opts = Opts {
        act: Act::F32,
        kv: KvFmt::F16,
    };
    let out = Reference::new(&w, opts).forward(&mut State::new(&w), &ids, Logits::All, &mut tr);
    let h = tr.map.get("h_nextn#0").unwrap();
    // expert-id agreement needs the per-layer ids; the trace has them as ffn_moe_topk-N
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &w.model, 1 << 30).unwrap();
    let mut dec = Decoder::new(
        &g,
        &dw,
        CTX,
        w.cfg.rms_eps,
        w.cfg.rope_freq_base as f32,
        false,
    )
    .unwrap();
    let rows = model::ple::rows_for_sequence(&w.cfg, &ids);
    let nv = N_VOCAB as usize;
    for t in 0..t_n {
        let ple = model::ple::embedding(&w, &rows[t]);
        dec.step(ids[t], t as u32, &ple, &SampleParams::greedy())
            .unwrap();
        let hr = rel_l2(&dec.residual().unwrap(), &h[t * 8192..(t + 1) * 8192]);
        let lg = dec.logits().unwrap();
        let lc = &out.logits[t * nv..(t + 1) * nv];
        println!(
            "pos {t:3}: h_nextn rel-L2 {hr:.1e}  logits rel-L2 {:.1e}  KL {:.1e}  max |Δlogit| {:.3}",
            rel_l2(&lg, lc),
            kl(&softmax(lc), &softmax(&lg)),
            lg.iter()
                .zip(lc)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max)
        );
    }
    dec.destroy();
    dw.free(&g);
}

/// Depth diagnostic: the long prompt (first E2E_DEPTH tokens, default all of `long.txt`) through the
/// GPU step; on its last token the residual after every layer and each attention layer's indexer
/// selection are compared with the oracle's trace of the same token (prefix fed in chunks).
/// `cargo test -p engine --release --test e2e depth_layers -- --ignored --nocapture`
#[test]
#[ignore = "needs the GPU; the oracle takes ~20 min at 20K"]
fn depth_layers() {
    let (w, tok, tpl) = setup();
    let mut ids = tok.encode(&chat(&tpl, &prompt_file("long.txt")), true);
    if let Ok(n) = std::env::var("E2E_DEPTH") {
        ids.truncate(n.parse().unwrap());
    }
    let np = ids.len();
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &w.model, 1 << 30).unwrap();
    let mut dec = Decoder::new(
        &g,
        &dw,
        CTX,
        w.cfg.rms_eps,
        w.cfg.rope_freq_base as f32,
        false,
    )
    .unwrap();
    dec.enable_snapshots().unwrap();
    let rows = model::ple::rows_for_sequence(&w.cfg, &ids);
    for t in 0..np {
        let ple = model::ple::embedding(&w, &rows[t]);
        dec.step(ids[t], t as u32, &ple, &SampleParams::greedy())
            .unwrap();
    }
    let sn = dec.snapshots().unwrap();
    let (gres, gsel) = (sn.res, sn.sel);
    let glog = dec.logits().unwrap();
    dec.destroy();
    dw.free(&g);

    let r = Reference::new(&w, ORACLE);
    let mut st = State::new(&w);
    for ch in ids[..np - 1].chunks(512) {
        r.forward(&mut st, ch, Logits::None, &mut Trace::off());
    }
    let mut tr = Trace::all();
    let out = r.forward(&mut st, &ids[np - 1..], Logits::Last, &mut tr);
    println!(
        "{np} tokens; last-token logits rel-L2 {:.1e}, KL {:.1e}",
        rel_l2(&glog, &out.logits),
        kl(&softmax(&out.logits), &softmax(&glog))
    );
    for il in 0..40 {
        let want = tr.map.get(&format!("l_last-{il}#0")).unwrap();
        let mut line = format!(
            "layer {il:2} ({}): residual rel-L2 {:.1e}",
            if il % 4 == 3 { "attn" } else { "gdn " },
            rel_l2(&gres[il], want)
        );
        if il % 4 == 3 {
            let sel = &gsel[il / 4];
            match tr
                .map
                .get(&format!("indexer_topk_ours-{il}#0"))
                .filter(|v| !v.is_empty())
            {
                Some(v) => {
                    let want: Vec<u32> = v.iter().map(|&x| x as u32).collect();
                    let shared = sel.iter().filter(|b| want.contains(b)).count();
                    line += &format!("  selection: {shared}/{} blocks shared", want.len());
                }
                None => line += &format!("  selection: all {} blocks", sel.len()),
            }
        }
        println!("{line}");
    }
}

/// Sensitivity of the model itself (CPU only): the oracle with F32 vs F16 K/V on the first
/// E2E_DEPTH (3000) tokens of the long prompt; last-token logits KL, rel-L2 and the per-layer residual
/// difference. Calibrates what "noise level" means for the GPU at depth.
/// `cargo test -p engine --release --test e2e oracle_sensitivity -- --ignored --nocapture`
#[test]
#[ignore = "slow (CPU oracle twice)"]
fn oracle_sensitivity() {
    let (w, tok, tpl) = setup();
    let mut ids = tok.encode(&chat(&tpl, &prompt_file("long.txt")), true);
    ids.truncate(std::env::var("E2E_DEPTH").map_or(3000, |s| s.parse().unwrap()));
    let np = ids.len();
    let run = |kv: KvFmt| {
        let r = Reference::new(&w, Opts { act: Act::F32, kv });
        let mut st = State::new(&w);
        for ch in ids[..np - 1].chunks(512) {
            r.forward(&mut st, ch, Logits::None, &mut Trace::off());
        }
        let mut tr = Trace::all();
        tr.only = (0..40).map(|l| format!("l_last-{l}")).collect();
        let out = r.forward(&mut st, &ids[np - 1..], Logits::Last, &mut tr);
        (out.logits, tr)
    };
    let (l16, t16) = run(KvFmt::F16);
    let (l32, t32) = run(KvFmt::F32);
    println!(
        "{np} tokens, oracle F16 KV vs F32 KV: last-token logits rel-L2 {:.1e}, KL {:.1e}, argmax {} vs {}",
        rel_l2(&l16, &l32),
        kl(&softmax(&l32), &softmax(&l16)),
        argmax(&l16),
        argmax(&l32)
    );
    for il in [3usize, 7, 11, 15, 19, 23, 27, 31, 35, 39] {
        let k = format!("l_last-{il}#0");
        println!(
            "  layer {il:2}: residual rel-L2 {:.1e}",
            rel_l2(&t16.map[&k], &t32.map[&k])
        );
    }
}
