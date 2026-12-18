//! Verify window (TODO 6.3 / 6.4): the multi-column step against token-by-token decoding, bit for bit.
//!
//! Pass A decodes the first WIN_N (2400) tokens of the long prompt with plain steps and keeps a hash of the
//! logits and of `h_nextn` per position. Pass B decodes the same tokens from an empty sequence through
//! windows of 1..4 columns with forced rejections: only a prefix of each window holds the real tokens, the
//! rest are wrong tokens that are then rejected (sometimes the whole window). Every accepted column must
//! reproduce pass A exactly — logits, `h_nextn` and the greedy pick — which also proves that rejected
//! columns leave no trace in the GDN states, conv windows, PLE history, KV cells and indexer blocks.
//! Now and then a plain step follows a window (which commits the window first, `Decoder::flush`).
//!
//! `cargo test -p engine --release --test window -- --ignored --nocapture`

use engine::decode::Decoder;
use engine::sample::{N_VOCAB, SampleParams};
use engine::weights::load;
use gpu::Gpu;
use std::hash::{Hash, Hasher};
use std::time::Instant;

const CTX: u32 = 65536;

fn hash(v: &[f32]) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    for x in v {
        x.to_bits().hash(&mut h);
    }
    h.finish()
}

#[test]
#[ignore = "needs the GPU"]
fn window_vs_steps() {
    let n: usize = std::env::var("WIN_N")
        .ok()
        .map_or(2400, |v| v.parse().unwrap());
    let mp = gguf::locate::model_path();
    let w = model::Weights::open(&mp).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let text = gguf::locate::prompt("long");
    let ids: Vec<u32> = tok.encode(&text, true).into_iter().take(n).collect();
    assert_eq!(ids.len(), n, "prompt too short");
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
    let greedy = SampleParams::greedy();
    // PLE embedding of token `cur` after `p1`, `p2` (the two tokens before it)
    let ple = |cur: u32, p1: Option<u32>, p2: Option<u32>| {
        model::ple::embedding(&w, &model::ple::rows(&w.cfg, cur, [p1, p2]))
    };
    let before = |seq: &[u32], pos: usize| {
        (
            pos.checked_sub(1).map(|i| seq[i]),
            pos.checked_sub(2).map(|i| seq[i]),
        )
    };

    // pass A: plain steps
    let t0 = Instant::now();
    let mut want: Vec<(u64, u64, u32)> = Vec::with_capacity(n);
    for pos in 0..n {
        let (p1, p2) = before(&ids, pos);
        let (o, _) = dec
            .step(ids[pos], pos as u32, &ple(ids[pos], p1, p2), &greedy)
            .unwrap();
        want.push((
            hash(&dec.logits().unwrap()),
            hash(&dec.residual().unwrap()),
            o.token,
        ));
    }
    let t_plain = t0.elapsed().as_secs_f64();

    // pass B: windows with forced rejections
    dec.reset().unwrap();
    let mut seed = 12345u32;
    let mut rnd = |m: u32| {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 8) % m
    };
    let (mut pos, mut windows, mut cols_run, mut rejected, mut empty) =
        (0usize, 0usize, 0usize, 0usize, 0usize);
    let mut by_cols = [(0usize, 0f64); 4];
    let (mut bad, mut plain) = (0usize, 0usize);
    while pos < n {
        // WIN_ONES (debug): only 1-column windows, all accepted
        let ones = std::env::var("WIN_ONES").is_ok();
        let cols = if ones {
            1
        } else {
            (1 + rnd(4) as usize).min(n - pos)
        };
        // accepted prefix: usually 1..=cols, sometimes nothing
        let acc = if ones {
            1
        } else if rnd(10) == 0 {
            0
        } else {
            1 + rnd(cols as u32) as usize
        };
        let mut toks: Vec<u32> = ids[pos..pos + acc].to_vec();
        while toks.len() < cols {
            // a wrong token (never the real one)
            let real = ids[pos + toks.len()];
            toks.push((real + 1 + rnd(N_VOCAB - 1)) % N_VOCAB);
        }
        let mut seq: Vec<u32> = ids[..pos].to_vec();
        let mut ples = Vec::with_capacity(cols * 2048);
        for &t in &toks {
            let (p1, p2) = before(&seq, seq.len());
            ples.extend(ple(t, p1, p2));
            seq.push(t);
        }
        let ts = Instant::now();
        let (outs, _) = dec
            .window(&toks, pos as u32, &ples, &vec![greedy; cols])
            .unwrap();
        by_cols[cols - 1].0 += 1;
        by_cols[cols - 1].1 += ts.elapsed().as_secs_f64();
        for c in 0..acc {
            let got = (
                hash(&dec.window_logits(c as u32).unwrap()),
                hash(&dec.window_residual(c as u32).unwrap()),
                outs[c].token,
            );
            if got != want[pos + c] {
                bad += 1;
                if bad <= 10 {
                    println!(
                        "  position {} (window {windows}, column {c} of {cols}, {acc} accepted): logits {} h_nextn {} pick {} vs {}",
                        pos + c,
                        got.0 == want[pos + c].0,
                        got.1 == want[pos + c].1,
                        got.2,
                        want[pos + c].2
                    );
                }
            }
        }
        dec.accept(acc as u32);
        windows += 1;
        cols_run += cols;
        rejected += cols - acc;
        empty += (acc == 0) as usize;
        pos += acc;
        // now and then a plain step in between: it has to commit the window first (flush)
        if !ones && pos < n && rnd(8) == 0 {
            let (p1, p2) = before(&ids, pos);
            let (o, _) = dec
                .step(ids[pos], pos as u32, &ple(ids[pos], p1, p2), &greedy)
                .unwrap();
            let got = (
                hash(&dec.logits().unwrap()),
                hash(&dec.residual().unwrap()),
                o.token,
            );
            if got != want[pos] {
                bad += 1;
                println!("  position {pos}: plain step after window {windows} differs");
            }
            plain += 1;
            pos += 1;
        }
    }
    println!(
        "{n} tokens: {windows} windows, {cols_run} columns, {rejected} rejected ({empty} windows rejected whole), \
         {plain} plain steps in between (flush); positions differing from plain decoding: {bad}"
    );
    println!(
        "wall per plain step {:.2} ms (incl. 2 downloads); per window (excl. downloads) 1 col {:.2} ms, 2 col {:.2}, 3 col {:.2}, 4 col {:.2}",
        1e3 * t_plain / n as f64,
        1e3 * by_cols[0].1 / by_cols[0].0.max(1) as f64,
        1e3 * by_cols[1].1 / by_cols[1].0.max(1) as f64,
        1e3 * by_cols[2].1 / by_cols[2].0.max(1) as f64,
        1e3 * by_cols[3].1 / by_cols[3].0.max(1) as f64,
    );
    dec.destroy();
    dw.free(&g);
    assert_eq!(bad, 0);
}

/// Kernel group of every timed operation of a window, from the order `record_window` uses (TODO K1):
/// runs of mixer kernels (`hc_*`) separate the sublayers; a sublayer is GDN, attention, PLE or MoE by the
/// kernels it holds. MoE (`MoeKernels::record_parts`): the first mat-vec is the router; router,
/// `moe_route` and `moe_combine` = "moe glue"; `mvr_*` and the SwiGLU behind them = "routed"; the other
/// mat-vecs and the SwiGLU before the first `mvr_*` = "shared".
fn groups(each: &[(&'static str, f64)]) -> Vec<&'static str> {
    let n = each.len();
    let mut g = vec!["other"; n];
    let mut i = 0;
    while i < n {
        if each[i].0.starts_with("hc_") {
            g[i] = "mixers";
            i += 1;
            continue;
        }
        let j = (i..n).find(|&j| each[j].0.starts_with("hc_")).unwrap_or(n);
        let has = |p: &str| each[i..j].iter().any(|e| e.0.starts_with(p));
        let fam = ["gdn_", "attn_", "ple_", "moe_", "sample_"]
            .into_iter()
            .find(|p| has(p))
            .unwrap_or("");
        let mut mvr = false;
        for (at, (e, g)) in each[i..j].iter().zip(&mut g[i..j]).enumerate() {
            *g = match (fam, e.0) {
                ("gdn_", _) => "gdn",
                ("attn_", _) => "attention",
                ("ple_", _) => "ple",
                ("sample_", l) if l.starts_with("sample_") => "sampler",
                ("sample_", _) => "head",
                ("moe_", "moe_route" | "moe_combine") => "moe glue",
                ("moe_", _) if at == 0 => "moe glue",
                ("moe_", "swiglu") if mvr => "routed",
                ("moe_", l) if l.starts_with("mvr_") => {
                    mvr = true;
                    "routed"
                }
                ("moe_", _) => "shared",
                _ => "other",
            };
        }
        i = j;
    }
    g
}

/// GPU time of the window step per kernel and per kernel group for 1..4 columns (timestamps after every
/// dispatch), at ~1,000 tokens of context: where the extra columns cost. All columns are real tokens and
/// accepted. Per group also dispatches and barriers (a barrier's wait is in the dispatch after it).
/// `cargo test -p engine --release --test window window_profile -- --ignored --nocapture`
#[test]
#[ignore = "needs the GPU"]
fn window_profile() {
    let mp = gguf::locate::model_path();
    let w = model::Weights::open(&mp).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let text = gguf::locate::prompt("long");
    let ids: Vec<u32> = tok.encode(&text, true).into_iter().take(1600).collect();
    assert_eq!(ids.len(), 1600, "prompt too short");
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
    let greedy = SampleParams::greedy();
    let rows = model::ple::rows_for_sequence(&w.cfg, &ids);
    let mut pos = 0usize;
    let mut run = |dec: &mut Decoder, cols: usize| {
        let mut ples = Vec::with_capacity(cols * 2048);
        for r in &rows[pos..pos + cols] {
            ples.extend(model::ple::embedding(&w, r));
        }
        let ts = Instant::now();
        let (_, t) = dec
            .window(
                &ids[pos..pos + cols],
                pos as u32,
                &ples,
                &vec![greedy; cols],
            )
            .unwrap();
        let wall = ts.elapsed().as_secs_f64();
        dec.accept(cols as u32);
        pos += cols;
        (t, wall)
    };
    // warm-up and context: 1,000 tokens through 4-column windows, untimed
    let mut wall4 = Vec::new();
    for _ in 0..250 {
        wall4.push(run(&mut dec, 4).1);
    }
    wall4.sort_by(f64::total_cmp);
    println!(
        "untimed 4-column window, wall: median {:.2} ms",
        1e3 * wall4[125]
    );
    // untimed wall per column count
    let mut line = String::from("untimed wall per window (median of 16):");
    for cols in 1..=4usize {
        let mut v: Vec<f64> = (0..16).map(|_| run(&mut dec, cols).1).collect();
        v.sort_by(f64::total_cmp);
        line += &format!("  {cols} col {:.2} ms", 1e3 * v[8]);
    }
    println!("{line}");
    dec.set_timed(true).unwrap();
    let mut table: Vec<(&'static str, [f64; 4], usize)> = Vec::new();
    let mut total = [0f64; 4];
    // group -> µs, dispatches, barriers per column count
    type Group = (&'static str, [f64; 4], [usize; 4], [usize; 4]);
    let mut by_group: Vec<Group> = Vec::new();
    const N: usize = 16;
    for cols in 1..=4usize {
        run(&mut dec, cols);
        for _ in 0..N {
            let t = run(&mut dec, cols).0.unwrap();
            total[cols - 1] += t.total_us / N as f64;
            for ((e, b), gr) in t.each.iter().zip(&t.barriers).zip(groups(&t.each)) {
                let i = by_group.iter().position(|x| x.0 == gr).unwrap_or_else(|| {
                    by_group.push((gr, [0.0; 4], [0; 4], [0; 4]));
                    by_group.len() - 1
                });
                by_group[i].1[cols - 1] += e.1 / N as f64;
                by_group[i].2[cols - 1] += 1;
                by_group[i].3[cols - 1] += b;
            }
            for (l, us, n) in t.by_label() {
                let i = match table.iter().position(|e| e.0 == l) {
                    Some(i) => i,
                    None => {
                        table.push((l, [0.0; 4], 0));
                        table.len() - 1
                    }
                };
                table[i].1[cols - 1] += us / N as f64;
                if cols == 1 {
                    table[i].2 = n;
                }
            }
        }
    }
    table.sort_by(|a, b| b.1[3].total_cmp(&a.1[3]));
    println!(
        "GPU us per window (timestamps on)   1 col    2 col    3 col    4 col   per extra column   dispatches (1 col)"
    );
    for (l, t, n) in &table {
        println!(
            "{l:<34} {:7.0}  {:7.0}  {:7.0}  {:7.0}   {:7.0}   {n}",
            t[0],
            t[1],
            t[2],
            t[3],
            (t[3] - t[0]) / 3.0
        );
    }
    println!(
        "{:<34} {:7.0}  {:7.0}  {:7.0}  {:7.0}   {:7.0}",
        "total",
        total[0],
        total[1],
        total[2],
        total[3],
        (total[3] - total[0]) / 3.0
    );
    by_group.sort_by(|a, b| b.1[3].total_cmp(&a.1[3]));
    println!(
        "GPU us per window by group          1 col    2 col    3 col    4 col   per extra column   share of the step 1 col / 4 col   dispatches 1 / 4 col   barriers 1 / 4 col"
    );
    for (l, t, d, b) in &by_group {
        println!(
            "{l:<34} {:7.0}  {:7.0}  {:7.0}  {:7.0}   {:7.0}   {:5.1} % / {:5.1} %   {:4} / {:4}   {:4} / {:4}",
            t[0],
            t[1],
            t[2],
            t[3],
            (t[3] - t[0]) / 3.0,
            100.0 * t[0] / total[0],
            100.0 * t[3] / total[3],
            d[0] / N,
            d[3] / N,
            b[0] / N,
            b[3] / N,
        );
    }
    dec.destroy();
    dw.free(&g);
}

/// `Decoder::step_quiet` (prompt tokens: no LM head, no sampler) against `Decoder::step`: after N tokens fed
/// one way or the other (N crosses the indexer boundary at 2052), the next full steps must give bit-identical
/// logits and picks. Also prints the time per prompt token of both.
/// `cargo test -p engine --release --test window quiet_vs_step -- --ignored --nocapture`
#[test]
#[ignore = "needs the GPU"]
fn quiet_vs_step() {
    const N: usize = 2300;
    const TAIL: usize = 32;
    let mp = gguf::locate::model_path();
    let w = model::Weights::open(&mp).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let text = gguf::locate::prompt("long");
    let ids: Vec<u32> = tok.encode(&text, true).into_iter().take(N + TAIL).collect();
    assert_eq!(ids.len(), N + TAIL, "prompt too short");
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
    let greedy = SampleParams::greedy();
    let rows = model::ple::rows_for_sequence(&w.cfg, &ids);
    let pass = |dec: &mut Decoder, quiet: bool| {
        dec.reset().unwrap();
        let t = Instant::now();
        for pos in 0..N {
            let e = model::ple::embedding(&w, &rows[pos]);
            if quiet {
                dec.step_quiet(ids[pos], pos as u32, &e).unwrap();
            } else {
                dec.step(ids[pos], pos as u32, &e, &greedy).unwrap();
            }
        }
        let ms = 1e3 * t.elapsed().as_secs_f64() / N as f64;
        let mut out = Vec::new();
        for pos in N..N + TAIL {
            let e = model::ple::embedding(&w, &rows[pos]);
            let (o, _) = dec.step(ids[pos], pos as u32, &e, &greedy).unwrap();
            out.push((o.token, hash(&dec.logits().unwrap())));
        }
        (ms, out)
    };
    let (ms_full, a) = pass(&mut dec, false);
    let (ms_quiet, b) = pass(&mut dec, true);
    let diff = a.iter().zip(&b).filter(|(x, y)| x != y).count();
    println!(
        "{N} prompt tokens: step {ms_full:.3} ms/token, step_quiet {ms_quiet:.3} ms/token; \
         {TAIL} following full steps: {diff} positions differ"
    );
    assert_eq!(diff, 0);
    dec.destroy();
    dw.free(&g);
}

/// The unfused mixer behind `HC_PLAIN=1` (TODO K8) against the fused one, in one process
/// (`Decoder::set_hc_shape`): the same N tokens through plain steps with either form — the logits agree
/// within TOL (another order of the sums, so not bit for bit) — and then through windows of 1..4
/// accepted columns in the unfused form, which must give the bits of its own steps.
/// `cargo test -p engine --release --test window hc_plain_switch -- --ignored --nocapture`
#[test]
#[ignore = "needs the GPU"]
fn hc_plain_switch() {
    const N: usize = 96;
    /// rel-L2 of the logits, unfused against fused, after up to N tokens of state.
    const TOL: f64 = 1e-3;
    let mp = gguf::locate::model_path();
    let w = model::Weights::open(&mp).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let text = gguf::locate::prompt("long");
    let ids: Vec<u32> = tok.encode(&text, true).into_iter().take(N).collect();
    assert_eq!(ids.len(), N, "prompt too short");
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
    let greedy = SampleParams::greedy();
    let rows = model::ple::rows_for_sequence(&w.cfg, &ids);
    let steps = |dec: &mut Decoder| {
        dec.reset().unwrap();
        (0..N)
            .map(|pos| {
                let e = model::ple::embedding(&w, &rows[pos]);
                let (o, _) = dec.step(ids[pos], pos as u32, &e, &greedy).unwrap();
                (dec.logits().unwrap(), o.token)
            })
            .collect::<Vec<_>>()
    };
    let fused_shape = dec.hc_shape();
    assert!(!fused_shape.plain, "run without HC_PLAIN");
    let fused = steps(&mut dec);
    let n_fused = dec.launches().0;
    dec.set_hc_shape(engine::hc::HcShape {
        plain: true,
        ..fused_shape
    })
    .unwrap();
    let plain = steps(&mut dec);
    let n_plain = dec.launches().0;
    assert!(n_plain > n_fused, "{n_plain} dispatches against {n_fused}");
    let rel = |a: &[f32], b: &[f32]| {
        let (mut d, mut n) = (0f64, 0f64);
        for (x, y) in a.iter().zip(b) {
            d += (*x as f64 - *y as f64).powi(2);
            n += (*y as f64).powi(2);
        }
        (d / n.max(1e-300)).sqrt()
    };
    let worst = (fused.iter().zip(&plain))
        .map(|(f, p)| rel(&p.0, &f.0))
        .fold(0f64, f64::max);
    let picks = (fused.iter().zip(&plain))
        .filter(|(f, p)| f.1 != p.1)
        .count();

    // windows in the unfused form against its own steps
    dec.reset().unwrap();
    let (mut pos, mut bad, mut windows) = (0usize, 0usize, 0usize);
    while pos < N {
        let cols = (1 + windows % 4).min(N - pos);
        let mut ples = Vec::with_capacity(cols * 2048);
        for row in &rows[pos..pos + cols] {
            ples.extend(model::ple::embedding(&w, row));
        }
        let (outs, _) = dec
            .window(
                &ids[pos..pos + cols],
                pos as u32,
                &ples,
                &vec![greedy; cols],
            )
            .unwrap();
        for c in 0..cols {
            let lg = dec.window_logits(c as u32).unwrap();
            let (want, pick) = &plain[pos + c];
            if hash(&lg) != hash(want) || outs[c].token != *pick {
                bad += 1;
            }
        }
        dec.accept(cols as u32);
        windows += 1;
        pos += cols;
    }
    println!(
        "{N} tokens: step of {n_fused} dispatches fused, {n_plain} unfused; unfused against fused logits \
         worst rel-L2 {worst:.1e}, {picks} greedy picks differ; {windows} unfused windows, {bad} columns \
         differ from the unfused steps"
    );
    dec.set_hc_shape(fused_shape).unwrap();
    dec.destroy();
    dw.free(&g);
    assert!(worst <= TOL, "worst rel-L2 {worst:.1e}");
    assert_eq!(bad, 0);
}
