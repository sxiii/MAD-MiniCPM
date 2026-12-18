//! Chunked prefill (TODO 7.1–7.5) against token-by-token decoding.
//!
//! The prefill GEMMs use f16 operands, so nothing here is bit-identical: `prefill_layers` shows how far the
//! residual of every token is from the step path after 1, 2, … 40 layers (a structural bug shows as O(1)),
//! `prefill_vs_steps` is the gate on what the user sees: the logits of the tokens decoded after a prompt
//! that went through chunks.
//!
//! `cargo test -p engine --release --test prefill -- --ignored --nocapture --test-threads=1`

use engine::decode::Decoder;
use engine::sample::SampleParams;
use engine::weights::load;
use gpu::Gpu;
use serde_json::json;
use std::path::Path;

#[path = "prefill/boundary.rs"]
mod boundary;

const CTX: u32 = 65536;

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let (mut d, mut n) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        d += (*x as f64 - *y as f64).powi(2);
        n += (*y as f64).powi(2);
    }
    (d / n.max(1e-60)).sqrt()
}

struct Ctx {
    w: model::Weights,
    ids: Vec<u32>,
}

fn setup(n: usize) -> Ctx {
    let prompt = gguf::locate::prompt_path("long");
    setup_from(n, &benchrun::default_model(), &prompt)
}

fn setup_from(n: usize, model: &Path, prompt: &Path) -> Ctx {
    let w = model::Weights::open(model).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let text = std::fs::read_to_string(prompt).unwrap();
    let ids: Vec<u32> = tok.encode(&text, true).into_iter().take(n).collect();
    assert_eq!(ids.len(), n, "prompt too short");
    Ctx { w, ids }
}

impl Ctx {
    /// PLE embedding of the token at `pos`.
    fn ple(&self, pos: usize) -> Vec<f32> {
        let prev = [
            pos.checked_sub(1).map(|i| self.ids[i]),
            pos.checked_sub(2).map(|i| self.ids[i]),
        ];
        model::ple::embedding(&self.w, &model::ple::rows(&self.w.cfg, self.ids[pos], prev))
    }
    fn ples(&self, pos: usize, n: usize) -> Vec<f32> {
        (pos..pos + n).flat_map(|p| self.ple(p)).collect()
    }
}

/// Residual of every chunk token after L layers, prefill vs steps, for a chunk that starts in the middle
/// of a sequence (non-empty conv windows, PLE history, state; chunk not aligned to indexer blocks).
#[test]
#[ignore = "needs the GPU"]
fn prefill_layers() {
    let env = |n: &str, d: usize| std::env::var(n).ok().map_or(d, |v| v.parse().unwrap());
    let (p0, n) = (env("PF_P0", 70), env("PF_N", 64));
    let c = setup(p0 + n);
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &c.w.model, 1 << 30).unwrap();
    let mut dec = Decoder::new(
        &g,
        &dw,
        CTX,
        c.w.cfg.rms_eps,
        c.w.cfg.rope_freq_base as f32,
        false,
    )
    .unwrap();
    let greedy = SampleParams::greedy();
    dec.enable_snapshots().unwrap();
    // reference: residual after every layer for the chunk's tokens
    let mut want: Vec<Vec<Vec<f32>>> = Vec::new();
    for pos in 0..p0 + n {
        dec.step(c.ids[pos], pos as u32, &c.ple(pos), &greedy)
            .unwrap();
        if pos >= p0 {
            want.push(dec.snapshots().unwrap().res);
        }
    }
    println!(
        "chunk of {n} tokens at position {p0}: residual rel-L2 after L layers (median / worst over the tokens)"
    );
    let mut worst_all = 0f64;
    for layers in [1usize, 2, 3, 4, 5, 8, 12, 20, 30, 40] {
        // SAFETY: single-threaded test
        unsafe { std::env::set_var("PF_LAYERS", layers.to_string()) };
        dec.reset().unwrap();
        for pos in 0..p0 {
            dec.step_quiet(c.ids[pos], pos as u32, &c.ple(pos)).unwrap();
        }
        dec.prefill(&c.ids[p0..], p0 as u32, &c.ples(p0, n), false)
            .unwrap();
        let mut e: Vec<(f64, usize)> = (0..n)
            .map(|t| {
                let got = dec.prefill_residual(t as u32).unwrap();
                assert!(
                    got.iter().all(|v| v.is_finite()),
                    "layer {layers} token {t}: not finite"
                );
                (rel_l2(&got, &want[t][layers - 1]), t)
            })
            .collect();
        e.sort_by(|a, b| a.0.total_cmp(&b.0));
        println!(
            "  L {layers:>2}: {:.2e} / {:.2e} (token {})",
            e[n / 2].0,
            e[n - 1].0,
            e[n - 1].1
        );
        if std::env::var("PF_VERBOSE").is_ok() {
            let top: Vec<String> = e
                .iter()
                .rev()
                .take(10)
                .map(|x| format!("{}:{:.1e}", x.1, x.0))
                .collect();
            println!("        worst tokens: {}", top.join(" "));
        }
        worst_all = worst_all.max(e[n - 1].0);
    }
    unsafe { std::env::remove_var("PF_LAYERS") };
    println!(
        "prefill scratch: {:.1} MiB",
        dec.prefill_bytes() as f64 / (1 << 20) as f64
    );
    assert!(worst_all < 0.2, "residual distance {worst_all:e}");
}

/// The gates of this file hold on the F16 cache. On the Q8_0 cache (`KV_Q8=1`) two runs that differ in the
/// last bits of the cell inputs end 0.4–0.9 worst KL apart, exact f32 chunks included (TODO 7.7, re-gate
/// of 2026-12-05), so there the numbers are printed and not asserted; TODO 9.1 judges that cache.
fn kv_q8() -> bool {
    std::env::var("KV_Q8").is_ok_and(|v| v == "1")
}

fn softmax_stats(l: &[f32]) -> (Vec<f64>, usize, f64) {
    let m = l.iter().cloned().fold(f32::MIN, f32::max) as f64;
    let mut p: Vec<f64> = l.iter().map(|&v| (v as f64 - m).exp()).collect();
    let s: f64 = p.iter().sum();
    p.iter_mut().for_each(|v| *v /= s);
    let (mut a, mut b) = (0usize, f32::MIN);
    for (i, &v) in l.iter().enumerate() {
        if v > l[a] {
            a = i;
        }
    }
    for (i, &v) in l.iter().enumerate() {
        if i != a && v > b {
            b = v;
        }
    }
    (p, a, (l[a] - b) as f64)
}

/// The gate (TODO 7.5). A prompt goes through prefill chunks (512 … 64 tokens), then the real continuation
/// of the text is decoded with plain steps, teacher-forced; the reference decodes everything with steps.
/// Thresholds, fixed before the first measurement (the class of noise llama.cpp's CPU path has against a
/// float reference, TODO 3.1: KL ≤ 5.2e-3 forced per layer, ≤ 9.8e-2 free-running, threshold 0.25):
///   mean KL(steps ‖ prefill) ≤ 2e-2, worst ≤ 0.25, top-1 equal on ≥ 95 % of the positions and every other
///   position has a step-path margin < 0.5 logits (the depth rule of 4.11), |Δ mean NLL| of the true next
///   token ≤ 0.02 nats.
#[test]
#[ignore = "needs the GPU"]
fn prefill_vs_steps() {
    let env = |n: &str, d: usize| std::env::var(n).ok().map_or(d, |v| v.parse().unwrap());
    let (np, ns) = (env("PF_PROMPT", 2624), env("PF_SCORE", 128));
    let chunk = env("PF_CHUNK", 512);
    assert_eq!(np % 64, 0);
    let c = setup(np + ns + 1);
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &c.w.model, 1 << 30).unwrap();
    let mut dec = Decoder::new(
        &g,
        &dw,
        CTX,
        c.w.cfg.rms_eps,
        c.w.cfg.rope_freq_base as f32,
        false,
    )
    .unwrap();
    let greedy = SampleParams::greedy();
    let score = |dec: &mut Decoder| -> Vec<Vec<f32>> {
        (np..np + ns)
            .map(|pos| {
                dec.step(c.ids[pos], pos as u32, &c.ple(pos), &greedy)
                    .unwrap();
                dec.logits().unwrap()
            })
            .collect()
    };
    let t0 = std::time::Instant::now();
    for pos in 0..np {
        dec.step_quiet(c.ids[pos], pos as u32, &c.ple(pos)).unwrap();
    }
    let t_steps = t0.elapsed().as_secs_f64();
    let want = score(&mut dec);
    dec.reset().unwrap();
    let t0 = std::time::Instant::now();
    let mut pos = 0;
    while pos < np {
        let n = if np - pos >= chunk { chunk } else { 64 };
        dec.prefill(&c.ids[pos..pos + n], pos as u32, &c.ples(pos, n), false)
            .unwrap();
        pos += n;
    }
    let t_pf = t0.elapsed().as_secs_f64();
    let got = score(&mut dec);
    // PF_DUMP=<prefix>: raw logits of both paths (f32 LE, ns × vocab) for comparisons across configurations.
    if let Ok(prefix) = std::env::var("PF_DUMP") {
        for (name, l) in [("steps", &want), ("prefill", &got)] {
            let bytes: Vec<u8> = l.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(format!("{prefix}-{name}.f32"), bytes).unwrap();
        }
    }
    let (mut kl_sum, mut kl_max, mut same, mut bad_margin) = (0f64, 0f64, 0usize, 0f64);
    let (mut nll_w, mut nll_g) = (0f64, 0f64);
    for i in 0..ns {
        let (pw, aw, margin) = softmax_stats(&want[i]);
        let (pg, ag, _) = softmax_stats(&got[i]);
        let kl: f64 = pw
            .iter()
            .zip(&pg)
            .filter(|(a, _)| **a > 0.0)
            .map(|(a, b)| a * (a / b.max(1e-300)).ln())
            .sum();
        kl_sum += kl;
        kl_max = kl_max.max(kl);
        if aw == ag {
            same += 1;
        } else {
            bad_margin = bad_margin.max(margin);
        }
        let next = c.ids[np + i + 1] as usize;
        nll_w -= pw[next].max(1e-300).ln();
        nll_g -= pg[next].max(1e-300).ln();
    }
    let (kl_mean, dn) = (kl_sum / ns as f64, (nll_g - nll_w) / ns as f64);
    println!(
        "prompt {np} tokens: steps {:.2} s ({:.0} tok/s), prefill {:.2} s ({:.0} tok/s, PLE gather included)",
        t_steps,
        np as f64 / t_steps,
        t_pf,
        np as f64 / t_pf
    );
    println!(
        "{ns} scored positions: KL mean {kl_mean:.2e} worst {kl_max:.2e}; top-1 equal {same}/{ns} (largest step-path margin among the others {bad_margin:.3}); NLL steps {:.4} prefill {:.4} (Δ {dn:+.4})",
        nll_w / ns as f64,
        nll_g / ns as f64
    );
    if kv_q8() {
        println!("Q8_0 cache: reported only (TODO 7.5)");
        return;
    }
    assert!(kl_mean <= 2e-2, "mean KL {kl_mean:e}");
    assert!(kl_max <= 0.25, "worst KL {kl_max:e}");
    assert!(same * 100 >= ns * 95, "top-1 {same}/{ns}");
    assert!(
        bad_margin < 0.5,
        "a pick differs at a step-path margin of {bad_margin}"
    );
    assert!(dn.abs() <= 0.02, "NLL shift {dn}");
}

/// Noise floor of the gate's protocol (TODO 7.7): the step path against itself with the PLE input of ONE
/// prompt token (`PF_NOISE_AT`, default several) changed by one ulp per value. Prints the statistics of
/// `prefill_vs_steps`; asserts nothing.
#[test]
#[ignore = "needs the GPU"]
fn steps_noise_floor() {
    let env = |n: &str, d: usize| std::env::var(n).ok().map_or(d, |v| v.parse().unwrap());
    let (np, ns) = (env("PF_PROMPT", 2624), env("PF_SCORE", 128));
    let c = setup(np + ns + 1);
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &c.w.model, 1 << 30).unwrap();
    let mut dec = Decoder::new(
        &g,
        &dw,
        CTX,
        c.w.cfg.rms_eps,
        c.w.cfg.rope_freq_base as f32,
        false,
    )
    .unwrap();
    let greedy = SampleParams::greedy();
    let mut run = |at: Option<usize>| -> Vec<Vec<f32>> {
        dec.reset().unwrap();
        for pos in 0..np {
            let mut e = c.ple(pos);
            // values ≥ 1,000,000: every token whose position is a multiple of (value − 1,000,000)
            if at == Some(pos) || at.is_some_and(|a| a >= 1_000_000 && pos % (a - 1_000_000) == 0) {
                for v in &mut e {
                    *v = f32::from_bits(v.to_bits() ^ 1);
                }
            }
            dec.step_quiet(c.ids[pos], pos as u32, &e).unwrap();
        }
        (np..np + ns)
            .map(|pos| {
                dec.step(c.ids[pos], pos as u32, &c.ple(pos), &greedy)
                    .unwrap();
                dec.logits().unwrap()
            })
            .collect()
    };
    let want = run(None);
    let ats: Vec<usize> = match std::env::var("PF_NOISE_AT") {
        Ok(v) => v.split(',').map(|x| x.parse().unwrap()).collect(),
        Err(_) => vec![0, 700, 1400, 2100, np - 1],
    };
    for at in ats {
        let got = run(Some(at));
        let (mut kl_sum, mut kl_max, mut same, mut bad_margin) = (0f64, 0f64, 0usize, 0f64);
        for i in 0..ns {
            let (pw, aw, margin) = softmax_stats(&want[i]);
            let (pg, ag, _) = softmax_stats(&got[i]);
            let kl: f64 = pw
                .iter()
                .zip(&pg)
                .filter(|(a, _)| **a > 0.0)
                .map(|(a, b)| a * (a / b.max(1e-300)).ln())
                .sum();
            kl_sum += kl;
            kl_max = kl_max.max(kl);
            if aw == ag {
                same += 1;
            } else {
                bad_margin = bad_margin.max(margin);
            }
        }
        println!(
            "one ulp on the PLE row of token {at}: KL mean {:.2e} worst {kl_max:.2e}; top-1 equal {same}/{ns} (largest margin among the others {bad_margin:.3})",
            kl_sum / ns as f64
        );
    }
}

/// Untimed wall time and per-dispatch GPU timings at selected populated depths.
#[test]
#[ignore = "needs the GPU"]
fn prefill_profile() {
    let env = |n: &str, d: usize| std::env::var(n).ok().map_or(d, |v| v.parse().unwrap());
    let cn = env("PF_N", 512);
    let ctx = env("PF_CTX", CTX as usize);
    let mtp = env("PF_MTP", 1);
    assert!(matches!(ctx, 65536 | 131072 | 262144) && mtp <= 1);
    assert!((1..=engine::decode::pf_max() as usize).contains(&cn));
    let chunks = env("PF_CHUNKS", 6);
    assert!(chunks > 0);
    let (wall_samples, gpu_samples) = match std::env::var("PF_SAMPLE_AT") {
        Ok(v) => {
            let mut chunks: Vec<usize> = v
                .split(',')
                .map(|s| s.parse::<usize>().unwrap() / cn)
                .collect();
            chunks.sort_unstable();
            chunks.dedup();
            (chunks.clone(), chunks)
        }
        Err(_) => ((0..chunks).collect(), vec![chunks - 1]),
    };
    let last = *wall_samples.last().unwrap();
    assert!(last < ctx / cn && last * cn + cn.next_multiple_of(64) <= ctx);
    let n = (last + 1) * cn;
    // TODO DC1: `PF_RECALL=src` — after the last sampled chunk, one more at the next position whose tokens
    // are the prompt's from `src` on (an agent reading an early file again: the most it can find cold);
    // `PF_SEL_OUT=dir` — a third pass that writes the sampled chunks' selections to `dir/sel-<pos>.bin`
    // in `examples/sel_trace.rs`'s format (per token u32 position, per trunk attention layer u32 n and
    // n u32 block ids), not timed: the dump adds a copy per round and layer.
    let recall: Option<usize> = std::env::var("PF_RECALL").ok().map(|v| v.parse().unwrap());
    if let Some(src) = recall {
        assert!(src + cn <= n && n + cn + cn.next_multiple_of(64) <= ctx);
    }
    let sel_out = std::env::var_os("PF_SEL_OUT").map(|d| benchrun::repo().join(d));
    if let Some(d) = &sel_out {
        std::fs::create_dir_all(d).unwrap();
    }
    let prompt = std::env::var_os("PF_PROMPT").map_or_else(
        || gguf::locate::prompt_path("long"),
        |path| benchrun::repo().join(path),
    );
    let model = std::env::var_os("AMD_ENGINE_MODEL")
        .map_or_else(benchrun::default_model, |path| benchrun::repo().join(path));
    let kv_q8 = std::env::var("KV_Q8").is_ok_and(|v| v == "1");
    let prefill_env = [
        "PF_F16",
        "PF_GDN_PREP",
        "PF_EXACT",
        "PF_ATTN_WMMA",
        "PF_ATTN_PAIR",
        "PF_MOE_MV",
        "PF_MTP_BATCH",
        "PF_DENSE_CORRECTION",
        "PF_EXPERT_CORRECTION",
    ]
    .map(|k| (k, std::env::var(k).ok()));
    let mut log = std::env::var_os("PF_OUT").map(|out| {
        benchrun::Jsonl::create(
            benchrun::repo().join(out),
            &model,
            json!({
                "runner": "prefill_profile",
                "prompt": prompt,
                "prompt_sha256": benchrun::sha256_file(&prompt),
                "ctx": ctx,
                "kv": if kv_q8 { "q8_0" } else { "f16" },
                "mtp": mtp == 1,
                "chunk_tokens": cn,
                "max_chunk_tokens": engine::decode::pf_max(),
                "scratch_bytes": Decoder::prefill_plan_bytes(ctx as u32),
                "wall_sample_depths": wall_samples.iter().map(|ch| ch * cn).collect::<Vec<_>>(),
                "gpu_sample_depths": gpu_samples.iter().map(|ch| ch * cn).collect::<Vec<_>>(),
                "recall_src": recall,
                "sel_out": sel_out,
                "kv_hot": std::env::var("KV_HOT").ok(),
                "kv_slots": std::env::var("KV_SLOTS").ok(),
                "kv_shallow": std::env::var("KV_SHALLOW").ok(),
                "prefill_env": prefill_env,
                "binary_sha256": std::env::current_exe().ok().and_then(|p| benchrun::sha256_file(&p)),
            }),
        ).unwrap()
    });
    let c = setup_from(n, &model, &prompt);
    let result: gpu::Result<()> = (|| {
        let g = Gpu::new()?;
        let (dw, _) = load(&g, &c.w.model, 1 << 30)?;
        let mut dec = Decoder::with_kv(
            &g,
            &dw,
            ctx as u32,
            c.w.cfg.rms_eps,
            c.w.cfg.rope_freq_base as f32,
            false,
            kv_q8,
        )?;
        dec.prefill_alloc()?;
        dec.prefill(&c.ids[..cn], 0, &c.ples(0, cn), mtp == 1)?;
        let mut passes = vec![("wall", &wall_samples), ("gpu", &gpu_samples)];
        if sel_out.is_some() {
            passes.push(("sel", &gpu_samples));
        }
        for (profile, samples) in passes {
            dec.reset()?;
            let top = *samples.last().unwrap();
            for ch in 0..=top + recall.is_some() as usize {
                // the recall chunk: at the next position, with the tokens from `src` on
                let src = if ch > top { recall.unwrap() } else { cn * ch };
                let sampled = ch > top || samples.binary_search(&ch).is_ok();
                dec.set_timed(profile == "gpu" && sampled)?;
                dec.set_pf_sel_dump(profile == "sel" && sampled)?;
                let pos = cn * ch;
                let t0 = std::time::Instant::now();
                let ples = c.ples(src, cn);
                let ple_ms = t0.elapsed().as_secs_f64() * 1e3;
                let t0 = std::time::Instant::now();
                let tm = dec.prefill(&c.ids[src..src + cn], pos as u32, &ples, mtp == 1)?;
                let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
                if !sampled {
                    continue;
                }
                if profile == "sel" {
                    let path = sel_out.as_ref().unwrap().join(format!("sel-{pos}.bin"));
                    let mut b = Vec::new();
                    for (i, layers) in dec.pf_sel()?.iter().enumerate() {
                        b.extend((pos as u32 + i as u32).to_le_bytes());
                        for blocks in layers {
                            b.extend((blocks.len() as u32).to_le_bytes());
                            b.extend(blocks.iter().flat_map(|x| x.to_le_bytes()));
                        }
                    }
                    std::fs::write(&path, b).unwrap();
                    println!(
                        "selections of the chunk at {pos} (tokens from {src}) → {}",
                        path.display()
                    );
                    continue;
                }
                let mut kernels = Vec::new();
                if let Some(tm) = &tm {
                    kernels = tm.by_label();
                    println!(
                        "timestamped chunk at {pos} (tokens from {src}): GPU {:.1} ms, per kernel:",
                        tm.total_us / 1e3
                    );
                    if let Ok(name) = std::env::var("PF_EACH") {
                        let times: Vec<_> = tm
                            .each
                            .iter()
                            .filter(|e| e.0 == name)
                            .map(|e| format!("{:.0}", e.1))
                            .collect();
                        println!("  {name} us each: {}", times.join(" "));
                    }
                    for &(label, us, count) in &kernels {
                        println!("  {label:<18} {us:>9.1} us  {count:>5} x");
                    }
                } else {
                    println!(
                        "chunk at {pos:>6}: {wall_ms:.1} ms = {:.0} tok/s (+ PLE gather {ple_ms:.1} ms){}",
                        cn as f64 * 1e3 / wall_ms,
                        if ch > top {
                            format!(", recall of the tokens from {src}")
                        } else {
                            String::new()
                        },
                    );
                }
                if let Some(log) = &mut log {
                    // The batched MTP cache pass is the tail of the command buffer. Its first
                    // dispatch is mtp_in, which is absent from trunk prefill.
                    let mtp_gpu_us = tm.as_ref().map(|t| {
                        t.each
                            .iter()
                            .skip_while(|(label, _)| !matches!(*label, "mtp_in" | "pf_mtp_in"))
                            .map(|(_, us)| us)
                            .sum::<f64>()
                    });
                    log.row(json!({
                        "profile": profile,
                        "populated_tokens": pos,
                        "recall_src": (ch > top).then_some(src),
                        "prompt_n": cn,
                        "wall_ms": wall_ms,
                        "ple_ms": ple_ms,
                        "gpu_us": tm.as_ref().map(|t| t.total_us),
                        "mtp_gpu_us": mtp_gpu_us,
                        "kernels": kernels.iter().map(|&(label, us, count)|
                            json!({"label": label, "us": us, "count": count})).collect::<Vec<_>>(),
                        "gpu": benchrun::gpu_now(),
                    }))
                    .unwrap();
                }
            }
        }
        dec.destroy();
        dw.free(&g);
        Ok(())
    })();
    if let Some(log) = log {
        log.end(json!({"error": result.as_ref().err().map(|e| format!("{e:?}"))}))
            .unwrap();
    }
    result.unwrap();
}

/// TODO DC3: a deep chunk on a tiered cache reads its cold cells from the stage `pf_stage` filled — the
/// bytes of host memory — so every chunk's outputs are the same bits with the stage off and on. Rows of
/// `h_nextn` (every 64th column and the last of each chunk) are hashed per chunk; run once as it is and once
/// with `PF_STAGE_SLOTS=600`, where blocks find no slot and are read from host memory as before.
/// `KV_HOT=8192 KV_Q8=1 PF_F16=1 PF_MAX_TOK=2048 cargo test -p engine --release --test prefill
///  prefill_stage_same_bits -- --ignored --nocapture`
#[test]
#[ignore = "needs the GPU"]
fn prefill_stage_same_bits() {
    let env = |n: &str, d: usize| std::env::var(n).ok().map_or(d, |v| v.parse().unwrap());
    let ctx = env("PF_CTX", 65536);
    let cn = engine::decode::pf_max() as usize;
    let model = benchrun::default_model();
    let prompt = gguf::locate::prompt_path("long");
    let n = 18432usize.min(ctx - cn) / cn * cn;
    let c = setup_from(n, &model, &prompt);
    let kv_q8 = std::env::var("KV_Q8").is_ok_and(|v| v == "1");
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &c.w.model, 1 << 30).unwrap();
    let mut dec = Decoder::with_kv(
        &g,
        &dw,
        ctx as u32,
        c.w.cfg.rms_eps,
        c.w.cfg.rope_freq_base as f32,
        false,
        kv_q8,
    )
    .unwrap();
    let hot = dec
        .kv_hot()
        .expect("a tiered cache: set KV_HOT below the context");
    let mut runs: Vec<Vec<u64>> = Vec::new();
    for on in [false, true] {
        dec.set_pf_stage(on).unwrap();
        dec.reset().unwrap();
        let mut hashes = Vec::new();
        for pos in (0..n).step_by(cn) {
            dec.prefill(&c.ids[pos..pos + cn], pos as u32, &c.ples(pos, cn), true)
                .unwrap();
            let mut h = std::collections::hash_map::DefaultHasher::new();
            for col in (0..cn).step_by(64).chain([cn - 1]) {
                for v in dec.prefill_residual(col as u32).unwrap() {
                    std::hash::Hash::hash(&v.to_bits(), &mut h);
                }
            }
            let stage = dec.pf_stage_count().unwrap();
            println!(
                "stage {}: chunk at {pos:>6}: hash {:016x}, (slots, blocks claimed by the last layer) {stage:?}",
                if on { "on " } else { "off" },
                std::hash::Hasher::finish(&h)
            );
            hashes.push(std::hash::Hasher::finish(&h));
        }
        runs.push(hashes);
    }
    let claimed = dec.pf_stage_count().unwrap().map_or(0, |s| s.1);
    let same = runs[0].iter().zip(&runs[1]).filter(|(a, b)| a == b).count();
    println!(
        "ring {hot}, {} chunks of {cn}: {same} the same bits with the stage on and off; last chunk's last layer claimed {claimed} blocks",
        runs[0].len()
    );
    dec.destroy();
    dw.free(&g);
    assert!(claimed > 0, "nothing was staged");
    assert_eq!(runs[0], runs[1]);
}

/// MTP cache after prefill (TODO 7.1): the chunk writes the MTP block's cells of its positions; the drafts
/// of the following rounds must be those of a sequence fed by steps, up to near-ties: ≥ 95 % of the first
/// drafts, and of all drafts ≥ 95 % in exact mode, ≥ 90 % with f16 GEMMs.
#[test]
#[ignore = "needs the GPU"]
fn prefill_mtp() {
    let env = |name, default| std::env::var(name).map_or(default, |v| v.parse::<usize>().unwrap());
    let (np, rounds) = (env("PF_MTP_PROMPT", 640), 48usize);
    let chunk = env("PF_MTP_CHUNK", 512);
    assert!(chunk > 0);
    let c = setup(np + rounds);
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &c.w.model, 1 << 30).unwrap();
    let mut dec = Decoder::new(
        &g,
        &dw,
        CTX,
        c.w.cfg.rms_eps,
        c.w.cfg.rope_freq_base as f32,
        false,
    )
    .unwrap();
    // rounds after the prompt: 3 drafts from every position, the true token fed
    let run = |dec: &mut Decoder| -> Vec<Vec<u32>> {
        (np..np + rounds)
            .map(|pos| {
                let (d, _) = dec.draft(c.ids[pos], pos as u32, 3).unwrap();
                dec.step_quiet(c.ids[pos], pos as u32, &c.ple(pos)).unwrap();
                d.iter().map(|o| o.token).collect()
            })
            .collect()
    };
    for pos in 0..np {
        dec.draft(c.ids[pos], pos as u32, 0).unwrap();
        dec.step_quiet(c.ids[pos], pos as u32, &c.ple(pos)).unwrap();
    }
    let want = run(&mut dec);
    dec.reset().unwrap();
    let exact = std::env::var("PF_EXACT").is_ok_and(|v| v == "1");
    let mut pos = 0;
    while pos < np {
        let left = np - pos;
        let n = if !exact && left >= chunk {
            chunk
        } else {
            left.min(64)
        };
        assert!(dec.prefill_ready(pos as u32));
        dec.prefill(&c.ids[pos..pos + n], pos as u32, &c.ples(pos, n), true)
            .unwrap();
        pos += n;
    }
    let got = run(&mut dec);
    let total = 3 * rounds;
    let same: usize = want
        .iter()
        .zip(&got)
        .map(|(a, b)| a.iter().zip(b).filter(|(x, y)| x == y).count())
        .sum();
    let first = want.iter().zip(&got).filter(|(a, b)| a[0] == b[0]).count();
    println!(
        "drafts after a {np}-token prefill: {same}/{total} equal to the step path (first drafts {first}/{rounds})"
    );
    // even exact f32 chunks flip a few second and third drafts (flat distributions, TODO 3.11)
    if kv_q8() {
        println!("Q8_0 cache: reported only (TODO 7.5)");
        return;
    }
    let need = if exact { 95 } else { 90 };
    assert!(same * 100 >= total * need, "{same}/{total}");
    assert!(first * 100 >= rounds * 95, "first drafts {first}/{rounds}");
}

/// The WMMA sparse attention of the prefill (`pf_attn_q8.comp`, `PF_ATTN_WMMA=1`, Q8_0 cache only, not the
/// default: correct, not faster) against `attn_sparse` inside the same chunk pipeline. Only layers 0–3 run
/// (`PF_LAYERS=4`), so the state the chunks see is the same in both runs and the residual after layer 3
/// differs by that kernel alone: chunk 0 (growing cell counts, empty partial chunks) and the chunk at 2560
/// (every token past the first 2,052 has its own top-512 block selection).
#[test]
#[ignore = "needs the GPU"]
fn prefill_attn_wmma() {
    attn_against_sparse(
        "PF_ATTN_WMMA",
        "pf_attn_q8 (WMMA), Q8_0 cache",
        512,
        Some((2e-6, 1e-3)),
    );
}

/// The default WMMA attention (paired dense rounds, independent sparse rounds, TODO D2) in
/// the same comparison. Queries, cells and weights are single f16 there, so the distance is recorded and
/// only bounded loosely (prefill has no quality gate since 2026-12-09): a wrong union or mask is far
/// outside it. `PF_ATTN_KERNEL=wmma` compares against `pf_attn_q8` instead (the same sums in exact
/// products), which leaves the number format as the only difference.
#[test]
#[ignore = "needs the GPU"]
fn prefill_attn_pair() {
    attn_against_sparse(
        "PF_ATTN_PAIR",
        "pf_attn_pair, Q8_0 cache",
        512,
        Some((5e-3, 1e-1)),
    );
}

/// The same in chunks of 509 tokens: rounds that end with an odd column count, pairs that start at odd
/// positions.
#[test]
#[ignore = "needs the GPU"]
fn prefill_attn_pair_odd() {
    attn_against_sparse(
        "PF_ATTN_PAIR",
        "pf_attn_pair, chunks of 509",
        509,
        Some((5e-3, 1e-1)),
    );
}

fn attn_against_sparse(switch: &str, what: &str, len: usize, bound: Option<(f64, f64)>) {
    let c = setup(3072);
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &c.w.model, 1 << 30).unwrap();
    // the control: attn_sparse, or with PF_ATTN_KERNEL=wmma the exact WMMA kernel
    let exact_wmma =
        switch != "PF_ATTN_WMMA" && std::env::var("PF_ATTN_KERNEL").is_ok_and(|v| v == "wmma");
    let set = |n: &str, on: bool| {
        // SAFETY: single-threaded test
        unsafe {
            if on {
                std::env::set_var(n, "1")
            } else {
                std::env::remove_var(n)
            }
        }
    };
    // SAFETY: single-threaded test
    // PF_ATTN_LAYERS=40: how the whole trunk amplifies the kernels' difference (printed, not asserted)
    let layers = std::env::var("PF_ATTN_LAYERS").unwrap_or("4".into());
    unsafe { std::env::set_var("PF_LAYERS", &layers) };
    let run = |q8: bool, wmma: bool| -> Vec<Vec<f32>> {
        set("KV_Q8", q8);
        set(switch, wmma);
        if exact_wmma {
            set("PF_ATTN_WMMA", !wmma);
        }
        // the pair form is the default: on only where it is the kernel under test
        let pair = if switch == "PF_ATTN_PAIR" && wmma {
            "1"
        } else {
            "0"
        };
        // SAFETY: single-threaded test
        unsafe { std::env::set_var("PF_ATTN_PAIR", pair) };
        let mut dec = Decoder::new(
            &g,
            &dw,
            CTX,
            c.w.cfg.rms_eps,
            c.w.cfg.rope_freq_base as f32,
            false,
        )
        .unwrap();
        let mut rows = Vec::new();
        for ch in 0..6 {
            let pos = len * ch;
            dec.prefill(&c.ids[pos..pos + len], pos as u32, &c.ples(pos, len), false)
                .unwrap();
            if ch == 0 || ch == 5 {
                for t in 0..len {
                    rows.push(dec.prefill_residual(t as u32).unwrap());
                }
            }
        }
        dec.destroy();
        rows
    };
    for (q8, wmma) in [(true, true)] {
        let want = run(q8, false);
        let got = run(q8, wmma);
        for (name, r) in [("first chunk", 0..len), ("sixth chunk", len..2 * len)] {
            let mut e: Vec<(f64, usize)> = r
                .clone()
                .map(|i| {
                    assert!(
                        got[i].iter().all(|v| v.is_finite()),
                        "token {i}: not finite"
                    );
                    (rel_l2(&got[i], &want[i]), i - r.start)
                })
                .collect();
            e.sort_by(|a, b| a.0.total_cmp(&b.0));
            println!(
                "{what}, {name}: residual after {layers} layers against attn_sparse: median {:.2e}, 99 % {:.2e}, worst {:.2e} (token {})",
                e[len / 2].0,
                e[len * 99 / 100].0,
                e[len - 1].0,
                e[len - 1].1
            );
            let at = if name == "first chunk" { 0 } else { 5 * len };
            let worst: Vec<String> = e[len - 6..]
                .iter()
                .rev()
                .map(|(v, t)| format!("{} {v:.2e}", at + t))
                .collect();
            println!(
                "{what}, {name}: the six largest by position: {}",
                worst.join(", ")
            );
            if let Some((median, worst)) = bound {
                assert!(
                    layers != "4" || (e[len / 2].0 < median && e[len - 1].0 < worst),
                    "{what}, {name}"
                );
            }
        }
    }
    for n in ["PF_LAYERS", "KV_Q8", "PF_ATTN_WMMA", "PF_ATTN_PAIR", switch] {
        set(n, false);
    }
}

/// Chunks of any size (TODO 7.7): a chunk runs padded to 64 tokens, and the padding must leave nothing
/// behind. 2,304 tokens (across the indexer boundary at 2,052) through chunks of 1,024 + 1,024 + 256 and
/// through 1,000 + 37 + 1 + 513 + 290 + 463, with MTP cells: `h_nextn` of every token, then
/// the logits and 2 drafts of 16 following positions (which read every state the
/// chunks left: caches, rings, GDN states, conv windows, PLE history, MTP cache) must be equal bit for bit.
///
/// F8 with kernel-tuning: PF_F16=1 PF_MAX_TOK=4096 KV_Q8=1 PAD_TOKENS=4352
/// PAD_A=2048,2048,256 PAD_B=4096,256 compares all rows and the same 16 following positions.
/// `cargo test -p engine --release --test prefill prefill_pad -- --ignored --nocapture`  (also with KV_Q8=1)
#[test]
#[ignore = "needs the GPU"]
fn prefill_pad() {
    let (np, ns) = (
        std::env::var("PAD_TOKENS").map_or(2304usize, |v| v.parse().unwrap()),
        16usize,
    );
    let c = setup(np + ns);
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &c.w.model, 1 << 30).unwrap();
    let mut dec = Decoder::new(
        &g,
        &dw,
        CTX,
        c.w.cfg.rms_eps,
        c.w.cfg.rope_freq_base as f32,
        false,
    )
    .unwrap();
    let greedy = SampleParams::greedy();
    type Out = (Vec<Vec<u32>>, Vec<(Vec<u32>, Vec<u32>)>);
    let run = |dec: &mut Decoder, chunks: &[usize]| -> Out {
        assert_eq!(chunks.iter().sum::<usize>(), np);
        dec.reset().unwrap();
        let (mut pos, mut rows) = (0usize, Vec::new());
        for &n in chunks {
            assert!(dec.prefill_fits(pos as u32, n as u32) && dec.prefill_ready(pos as u32));
            dec.prefill(&c.ids[pos..pos + n], pos as u32, &c.ples(pos, n), true)
                .unwrap();
            for t in 0..n {
                let r = dec.prefill_residual(t as u32).unwrap();
                rows.push(r.iter().map(|v| v.to_bits()).collect());
            }
            pos += n;
        }
        let tail = (np..np + ns)
            .map(|pos| {
                let (d, _) = dec.draft(c.ids[pos], pos as u32, 2).unwrap();
                dec.step(c.ids[pos], pos as u32, &c.ple(pos), &greedy)
                    .unwrap();
                let l = dec.logits().unwrap();
                (
                    d.iter().map(|o| o.token).collect(),
                    l.iter().map(|v| v.to_bits()).collect(),
                )
            })
            .collect();
        (rows, tail)
    };
    let list = |name: &str, d: &[usize]| -> Vec<usize> {
        std::env::var(name).map_or_else(
            |_| d.to_vec(),
            |v| v.split(',').map(|x| x.parse().unwrap()).collect(),
        )
    };
    let a = list("PAD_A", &[1024, 1024, 256]);
    let b = list("PAD_B", &[1000, 37, 1, 513, 290, 463]);
    let reps = list("PAD_REPS", &[1])[0];
    assert!(reps > 0);
    let mut bad = 0;
    for rep in 0..reps {
        let (rows_a, tail_a) = run(&mut dec, &a);
        let (rows_b, tail_b) = run(&mut dec, &b);
        assert_eq!((rows_a.len(), rows_b.len()), (np, np));
        let first = rows_a.iter().zip(&rows_b).position(|(a, b)| a != b);
        let tails = tail_a.iter().zip(&tail_b).filter(|(a, b)| a != b).count();
        println!(
            "rep {rep}: {np} rows, first differing h_nextn {first:?}, tail positions differing {tails}"
        );
        for (i, (a, b)) in tail_a.iter().zip(&tail_b).enumerate() {
            if a != b {
                let d = a.1.iter().zip(&b.1).filter(|(x, y)| x != y).count();
                println!(
                    "  position {}: {d} logits differ, drafts {:?} / {:?}",
                    np + i,
                    a.0,
                    b.0
                );
            }
        }
        bad += usize::from(first.is_some() || tails > 0);
    }
    println!("{bad} of {reps} repetitions differ");
    dec.destroy();
    dw.free(&g);
    assert_eq!(bad, 0);
}

/// TODO 9.1: the engine against llama.cpp's CPU backend, teacher-forced on the first 3,072 tokens of
/// `long.txt`. `refs/q91/logits.bin` holds llama.cpp's logits of every position (`tools/tensor-dump -b 512`,
/// F16 KV). Two sets of 512 positions: short (64 … 575, fed by steps) and deep (2,560 … 3,071, after a
/// 2,560-token prefill; the indexer selects from 2,052). Thresholds fixed in TODO-history.md (9.1) before the first run:
/// mean KL(llama ‖ engine) ≤ 2e-2, top-1 ≥ 95 %, every disagreeing position has a llama.cpp margin < 0.5
/// logits, |Δ mean NLL of the true next token| ≤ 0.02 nats. Worst KL is printed, not gated.
///
/// `KV_Q8=1 cargo test -p engine --release --test prefill vs_llama -- --ignored --nocapture` = the serving
/// configuration; without `KV_Q8` the F16 cache (control).
#[test]
#[ignore = "needs the GPU"]
fn vs_llama() {
    use std::io::{Read, Seek, SeekFrom};
    const N: usize = 3072;
    let c = setup(N + 1);
    let vocab = c.w.cfg.vocab;
    // VS_REF: the reference dump under refs/ (q91 = llama.cpp CPU, F16 KV; q91vk = llama.cpp Vulkan with
    // the deployed route's Q8_0 KV)
    let dir = std::env::var("VS_REF").unwrap_or_else(|_| "q91".into());
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("../../refs/{dir}/logits.bin"));
    println!("reference: refs/{dir}/logits.bin");
    let mut f = std::fs::File::open(&path).expect("reference logits (tools/tensor-dump)");
    let mut head = [0u8; 48];
    f.read_exact(&mut head).unwrap();
    assert_eq!(&head[..4], b"TDMP");
    let ne = |i: usize| i64::from_le_bytes(head[16 + 8 * i..24 + 8 * i].try_into().unwrap());
    assert_eq!((ne(0), ne(1)), (vocab as i64, N as i64), "logits.bin shape");
    let mut llama = |pos: usize| -> Vec<f32> {
        let mut b = vec![0u8; vocab * 4];
        f.seek(SeekFrom::Start(48 + (pos * vocab * 4) as u64))
            .unwrap();
        f.read_exact(&mut b).unwrap();
        b.chunks_exact(4)
            .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
            .collect()
    };
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &c.w.model, 1 << 30).unwrap();
    let mut dec = Decoder::new(
        &g,
        &dw,
        CTX,
        c.w.cfg.rms_eps,
        c.w.cfg.rope_freq_base as f32,
        false,
    )
    .unwrap();
    let greedy = SampleParams::greedy();
    let mut ok = true;
    for (name, first, prefill) in [("short", 64usize, false), ("deep", 2560, true)] {
        dec.reset().unwrap();
        let mut pos = 0;
        while pos < first {
            if prefill {
                let n = (first - pos).min(1024);
                dec.prefill(&c.ids[pos..pos + n], pos as u32, &c.ples(pos, n), false)
                    .unwrap();
                pos += n;
            } else {
                dec.step_quiet(c.ids[pos], pos as u32, &c.ple(pos)).unwrap();
                pos += 1;
            }
        }
        let ns = 512;
        let (mut kl_sum, mut kl_max, mut same, mut bad_margin) = (0f64, 0f64, 0usize, 0f64);
        let (mut nll_l, mut nll_e) = (0f64, 0f64);
        let mut flips = Vec::new();
        for pos in first..first + ns {
            dec.step(c.ids[pos], pos as u32, &c.ple(pos), &greedy)
                .unwrap();
            let (pl, al, margin) = softmax_stats(&llama(pos));
            let (pe, ae, _) = softmax_stats(&dec.logits().unwrap());
            let kl: f64 = pl
                .iter()
                .zip(&pe)
                .filter(|(a, _)| **a > 0.0)
                .map(|(a, b)| a * (a / b.max(1e-300)).ln())
                .sum();
            kl_sum += kl;
            kl_max = kl_max.max(kl);
            if al == ae {
                same += 1;
            } else {
                bad_margin = bad_margin.max(margin);
                flips.push(format!("{pos}: {margin:.3}"));
            }
            let next = c.ids[pos + 1] as usize;
            nll_l -= pl[next].max(1e-300).ln();
            nll_e -= pe[next].max(1e-300).ln();
        }
        let (kl_mean, dn) = (kl_sum / ns as f64, (nll_e - nll_l) / ns as f64);
        println!(
            "{name} (positions {first} … {}, {} K/V): KL mean {kl_mean:.2e} worst {kl_max:.2e}; top-1 equal {same}/{ns}; NLL llama.cpp {:.4} engine {:.4} (Δ {dn:+.4}); perplexity {:.3} / {:.3}",
            first + ns - 1,
            if kv_q8() { "Q8_0" } else { "F16" },
            nll_l / ns as f64,
            nll_e / ns as f64,
            (nll_l / ns as f64).exp(),
            (nll_e / ns as f64).exp()
        );
        println!(
            "  top-1 differs at (position: llama.cpp top-2 margin): {}",
            flips.join(", ")
        );
        let pass = kl_mean <= 2e-2 && same * 100 >= ns * 95 && bad_margin < 0.5 && dn.abs() <= 0.02;
        println!("  {}", if pass { "PASS" } else { "FAIL" });
        ok &= pass;
    }
    dec.destroy();
    dw.free(&g);
    assert!(ok, "outside the thresholds of TODO 9.1");
}

/// TODO 9.1b: the engine's logits for the scored sets of `refs/q91b/sets.txt` (`tools/q91b/make-corpus.py`),
/// written next to llama.cpp's (`tools/q91b/refs.sh`) for `examples/q91b`, which compares any two systems.
/// Per set: positions 0 .. first by single steps or by prefill chunks (as a prompt is served), then the
/// scored positions by plain steps with the true tokens. Output: `refs/q91b/<corpus>/<sys>.<set>/logits.bin`
/// with `<sys>` = `eq8` (`KV_Q8=1`, the serving configuration) or `ef16`. `Q91B_SETS=a,b` picks sets.
///
/// `KV_Q8=1 cargo test -p engine --release --test prefill vs_llama_dump -- --ignored --nocapture`
#[test]
#[ignore = "needs the GPU"]
fn vs_llama_dump() {
    use std::io::Write;
    let root = std::env::var_os("Q91B_ROOT")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../refs/q91b"));
    let only: Option<Vec<String>> = std::env::var("Q91B_SETS")
        .ok()
        .map(|v| v.split(',').map(str::to_string).collect());
    let sets: Vec<(String, String, usize, usize, bool)> =
        std::fs::read_to_string(root.join("sets.txt"))
            .expect("refs/q91b/sets.txt (tools/q91b/make-corpus.py)")
            .lines()
            .map(|l| {
                let f: Vec<&str> = l.split_whitespace().collect();
                (
                    f[0].to_string(),
                    f[1].to_string(),
                    f[2].parse().unwrap(),
                    f[3].parse().unwrap(),
                    f[4] == "prefill",
                )
            })
            .filter(|s| only.as_ref().is_none_or(|o| o.contains(&s.0)))
            .collect();
    assert!(!sets.is_empty(), "no 9.1b sets selected");
    let sys = std::env::var("Q91B_ENGINE_LABEL")
        .unwrap_or_else(|_| if kv_q8() { "eq8" } else { "ef16" }.into());
    assert!(!sys.is_empty() && sys.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-'));
    println!(
        "{sys}: KV_Q8={}, prefill={}, chunk={}",
        kv_q8() as u8,
        engine::decode::prefill_format().name(),
        engine::decode::pf_max()
    );
    let mut c = setup(1);
    let vocab = c.w.cfg.vocab;
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &c.w.model, 1 << 30).unwrap();
    let mut dec = Decoder::new(
        &g,
        &dw,
        CTX,
        c.w.cfg.rms_eps,
        c.w.cfg.rope_freq_base as f32,
        false,
    )
    .unwrap();
    let greedy = SampleParams::greedy();
    for (name, corpus, first, count, prefill) in sets {
        c.ids = std::fs::read_to_string(root.join(format!("{corpus}.tok")))
            .unwrap()
            .trim()
            .split(',')
            .map(|t| t.parse().unwrap())
            .collect();
        assert!(
            first + count < c.ids.len(),
            "missing next-token target for {name}"
        );
        let t0 = std::time::Instant::now();
        dec.reset().unwrap();
        let mut pos = 0;
        while pos < first {
            if prefill {
                let n = (first - pos).min(engine::decode::pf_max() as usize);
                dec.prefill(&c.ids[pos..pos + n], pos as u32, &c.ples(pos, n), false)
                    .unwrap();
                pos += n;
            } else {
                dec.step_quiet(c.ids[pos], pos as u32, &c.ple(pos)).unwrap();
                pos += 1;
            }
        }
        let dir = root.join(&corpus).join(format!("{sys}.{name}"));
        std::fs::create_dir_all(&dir).unwrap();
        let mut f = std::io::BufWriter::new(std::fs::File::create(dir.join("logits.bin")).unwrap());
        f.write_all(b"TDMP").unwrap();
        for v in [1u32, 0, 4] {
            f.write_all(&v.to_le_bytes()).unwrap();
        }
        for v in [vocab as i64, count as i64, 1, 1] {
            f.write_all(&v.to_le_bytes()).unwrap();
        }
        for pos in first..first + count {
            dec.step(c.ids[pos], pos as u32, &c.ple(pos), &greedy)
                .unwrap();
            for v in dec.logits().unwrap() {
                f.write_all(&v.to_le_bytes()).unwrap();
            }
        }
        f.flush().unwrap();
        std::fs::write(dir.join("from"), format!("{first}\n")).unwrap();
        println!(
            "{name}: {corpus} {first} … {} ({}) written as {sys} in {:.1} s",
            first + count - 1,
            if prefill {
                "after prefill"
            } else {
                "after steps"
            },
            t0.elapsed().as_secs_f64()
        );
    }
    dec.destroy();
    dw.free(&g);
}

/// The noise floor of [`vs_llama`]: llama.cpp's CPU backend (refs/q91) against its Vulkan backend
/// (refs/q91vk) on the same two sets of positions, same statistics. No GPU.
///
/// `cargo test -p engine --release --test prefill llama_cpu_vs_vulkan -- --ignored --nocapture`
#[test]
#[ignore = "needs refs/q91 and refs/q91vk"]
fn llama_cpu_vs_vulkan() {
    use std::io::{Read, Seek, SeekFrom};
    const N: usize = 3072;
    let c = setup(N + 1);
    let vocab = c.w.cfg.vocab;
    let open = |d: &str| {
        std::fs::File::open(
            Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("../../refs/{d}/logits.bin")),
        )
        .unwrap()
    };
    let (mut fa, mut fb) = (open("q91"), open("q91vk"));
    let read = |f: &mut std::fs::File, pos: usize| -> Vec<f32> {
        let mut b = vec![0u8; vocab * 4];
        f.seek(SeekFrom::Start(48 + (pos * vocab * 4) as u64))
            .unwrap();
        f.read_exact(&mut b).unwrap();
        b.chunks_exact(4)
            .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
            .collect()
    };
    for (name, first) in [("short", 64usize), ("deep", 2560)] {
        let ns = 512;
        let (mut kl_sum, mut kl_max, mut same, mut bad) = (0f64, 0f64, 0usize, 0f64);
        let (mut na, mut nb) = (0f64, 0f64);
        for pos in first..first + ns {
            let (pa, aa, margin) = softmax_stats(&read(&mut fa, pos));
            let (pb, ab, _) = softmax_stats(&read(&mut fb, pos));
            let kl: f64 = pa
                .iter()
                .zip(&pb)
                .filter(|(a, _)| **a > 0.0)
                .map(|(a, b)| a * (a / b.max(1e-300)).ln())
                .sum();
            kl_sum += kl;
            kl_max = kl_max.max(kl);
            if aa == ab {
                same += 1;
            } else {
                bad = bad.max(margin);
            }
            let next = c.ids[pos + 1] as usize;
            na -= pa[next].max(1e-300).ln();
            nb -= pb[next].max(1e-300).ln();
        }
        println!(
            "{name}: llama.cpp CPU vs Vulkan: KL mean {:.2e} worst {kl_max:.2e}; top-1 equal {same}/{ns} (largest CPU margin among the others {bad:.3}); NLL CPU {:.4} Vulkan {:.4} (Δ {:+.4})",
            kl_sum / ns as f64,
            na / ns as f64,
            nb / ns as f64,
            (nb - na) / ns as f64
        );
    }
}
