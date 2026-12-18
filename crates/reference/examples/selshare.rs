//! TODO F20: what a block selection shared by a round of prefill queries costs, on the CPU reference.
//!
//!   selshare TEXT [--depths 6144,63488,120832] [--tail 2048] [--rounds 64,2048] [--stat-rounds 64,256,2048]
//!       [--whole 6144] [--chunk 2048] [--out DIR]
//!
//! TEXT is tokenized as it is (no chat template). One exact pass (f32 activations and cache) runs over
//! the text in chunks of 2,048 tokens; with the exact selection applied it counts, per attention layer
//! and chunk, what every (mode, round) of `--stat-rounds` would have selected instead (`stats.jsonl`).
//! At each depth the state is copied, and the next `--tail` tokens run once per (mode, round) of
//! `--rounds` with that selection applied to all ten attention layers: logits of all tail positions
//! against the exact pass (`logits.jsonl`). `--whole D`: the selection applied from position 0, scored
//! on the tail at depth D (the prefix cells are then written under the shared selection too).
//!
//! Modes: `last` = the top-k of the round's last query, `union` = every block a query of the round
//! selects, `sum` = the top-k of the scores summed over the round. Rounds start at multiples of their
//! size; the engine's prefill round is 64 positions (`ATT_ROUND`), its chunk 2,048.
use reference::{Logits, Reference, SelMode, SelShare, State, Trace};
use std::io::Write as _;
use std::time::Instant;

const MODES: [SelMode; 3] = [SelMode::Last, SelMode::Union, SelMode::Sum];

fn list(a: &[String], k: &str, d: &str) -> Vec<usize> {
    a.iter()
        .position(|x| x == k)
        .map_or(d, |i| a[i + 1].as_str())
        .split(',')
        .filter(|s| !s.is_empty())
        .map(|s| s.parse().unwrap())
        .collect()
}

fn shares(rounds: &[usize]) -> Vec<SelShare> {
    rounds
        .iter()
        .flat_map(|&round| MODES.map(|mode| SelShare { round, mode }))
        .collect()
}

/// Per row: log-softmax in place, returns (argmax, margin of the best over the second logit).
fn finish(row: &mut [f32]) -> (usize, f32) {
    let (mut b, mut m1, mut m2) = (0, f32::NEG_INFINITY, f32::NEG_INFINITY);
    for (i, &v) in row.iter().enumerate() {
        if v > m1 {
            (b, m2, m1) = (i, m1, v);
        } else if v > m2 {
            m2 = v;
        }
    }
    let lse = (row.iter().map(|&v| ((v - m1) as f64).exp()).sum::<f64>()).ln() as f32 + m1;
    row.iter_mut().for_each(|v| *v -= lse);
    (b, m1 - m2)
}

/// The exact logits of a tail as log-probabilities, with what the comparison needs per row.
struct Exact {
    lp: Vec<f32>,
    top: Vec<(usize, f32)>,
}

fn exact_of(mut logits: Vec<f32>, vocab: usize) -> Exact {
    let top = logits.chunks_exact_mut(vocab).map(finish).collect();
    Exact { lp: logits, top }
}

/// One JSON line: KL(exact ‖ other) mean / worst, top-1 flips by the exact margin, Δ NLL on the text's
/// own next token.
fn compare(ex: &Exact, mut other: Vec<f32>, vocab: usize, next: &[u32]) -> String {
    let n = ex.top.len();
    let (mut kl_sum, mut kl_max) = (0f64, 0f64);
    let mut flips = [0usize; 4];
    let mut at = [0usize; 4];
    let mut d = Vec::with_capacity(n);
    for (t, row) in other.chunks_exact_mut(vocab).enumerate() {
        let (b, _) = finish(row);
        let e = &ex.lp[t * vocab..(t + 1) * vocab];
        let kl: f64 = e
            .iter()
            .zip(row.iter())
            .map(|(&p, &q)| (p as f64).exp() * (p - q) as f64)
            .sum();
        kl_sum += kl;
        kl_max = kl_max.max(kl);
        let m = ex.top[t].1;
        let bucket = [0.5, 1.0, 2.0].iter().filter(|&&x| m >= x).count();
        at[bucket] += 1;
        flips[bucket] += (b != ex.top[t].0) as usize;
        if let Some(&id) = next.get(t) {
            d.push((e[id as usize] - row[id as usize]) as f64);
        }
    }
    let mean = d.iter().sum::<f64>() / d.len() as f64;
    let var = d.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (d.len() - 1) as f64;
    format!(
        "\"rows\":{n},\"kl_mean\":{:.3e},\"kl_max\":{:.3e},\"flips\":{},\"flips_by_margin\":{flips:?},\"rows_by_margin\":{at:?},\"dnll\":{mean:.5},\"dnll_se\":{:.5}",
        kl_sum / n as f64,
        kl_max,
        flips.iter().sum::<usize>(),
        (var / d.len() as f64).sqrt()
    )
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let depths = list(&a, "--depths", "6144,63488,120832");
    let tail = list(&a, "--tail", "2048")[0];
    let rounds = list(&a, "--rounds", "64,2048");
    let stat_rounds = list(&a, "--stat-rounds", "64,256,2048");
    let whole = list(&a, "--whole", "");
    let chunk = list(&a, "--chunk", "2048")[0];
    let out = std::path::PathBuf::from(
        a.iter()
            .position(|x| x == "--out")
            .map_or("selshare-out", |i| a[i + 1].as_str()),
    );
    std::fs::create_dir_all(&out).unwrap();
    assert!(
        depths.iter().chain(&whole).all(|d| d.is_multiple_of(chunk)) && tail.is_multiple_of(chunk)
    );

    let mp = gguf::locate::model_path();
    let w = model::Weights::open(&mp).unwrap();
    let vocab = w.cfg.vocab;
    let tk = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let ids = tk.encode(&std::fs::read_to_string(&a[0]).unwrap(), true);
    let end = depths.iter().max().unwrap() + tail;
    assert!(ids.len() > end, "{} tokens, {end} needed", ids.len());
    let layers: Vec<usize> = (0..w.cfg.n_layer)
        .filter(|&il| !w.cfg.is_recurrent(il))
        .collect();
    let r = Reference::new(&w, Default::default());
    let stat_shares = shares(&stat_rounds);
    let mut fs = std::fs::File::create(out.join("stats.jsonl")).unwrap();
    let mut fl = std::fs::File::create(out.join("logits.jsonl")).unwrap();
    let t0 = Instant::now();
    let secs = || t0.elapsed().as_secs_f64();
    eprintln!("{} tokens in the text, exact pass to {end}", ids.len());

    // a tail under one selection, from a copy of the state at its start
    let run_tail = |st: &State, p: usize, sh: SelShare| -> Vec<f32> {
        let mut st = st.clone();
        let mut logits = Vec::with_capacity(tail * vocab);
        for c in (p..p + tail).step_by(chunk) {
            let mut tr = Trace::off();
            tr.sel = Some(sh);
            logits.extend(
                r.forward(&mut st, &ids[c..c + chunk], Logits::All, &mut tr)
                    .logits,
            );
        }
        logits
    };

    let mut st = State::new(&w);
    let mut p = 0;
    while p < end {
        let fork = depths.contains(&p).then(|| st.clone());
        let scored = depths.iter().any(|&d| (d..d + tail).contains(&p));
        let mut tr = Trace::all();
        tr.sel_stats = stat_shares.clone();
        tr.only = layers
            .iter()
            .flat_map(|il| {
                stat_shares
                    .iter()
                    .map(move |s| format!("sel_stat_{}-{il}", s.name()))
            })
            .collect();
        let want = if scored { Logits::All } else { Logits::None };
        let o = r.forward(&mut st, &ids[p..p + chunk], want, &mut tr);
        for sh in &stat_shares {
            for &il in &layers {
                let v = &tr.map[&format!("sel_stat_{}-{il}#0", sh.name())];
                let n = v.len() / 3;
                if n == 0 {
                    continue;
                }
                let col = |i: usize| -> Vec<f32> { v.iter().skip(i).step_by(3).copied().collect() };
                let mean = |x: &[f32]| x.iter().map(|&v| v as f64).sum::<f64>() / n as f64;
                let (miss, extra, mass) = (col(0), col(1), col(2));
                let max = |x: &[f32]| x.iter().fold(0f32, |m, &v| m.max(v));
                writeln!(
                    fs,
                    "{{\"pos\":{p},\"sel\":\"{}\",\"layer\":{il},\"queries\":{n},\"missing\":{:.2},\"missing_max\":{},\"extra\":{:.2},\"extra_max\":{},\"mass\":{:.3e},\"mass_max\":{:.3e}}}",
                    sh.name(),
                    mean(&miss),
                    max(&miss),
                    mean(&extra),
                    max(&extra),
                    mean(&mass),
                    max(&mass)
                )
                .unwrap();
            }
        }
        fs.flush().unwrap();
        eprintln!("exact {p}..{}: {:.0} s", p + chunk, secs());
        if let Some(fork) = fork {
            // the exact tail first (the main pass goes on from `st` afterwards and repeats its chunks
            // beyond the first only when the tail is longer than a chunk)
            let mut logits = o.logits;
            let mut st2 = st.clone();
            for c in (p + chunk..p + tail).step_by(chunk) {
                let o = r.forward(&mut st2, &ids[c..c + chunk], Logits::All, &mut Trace::off());
                logits.extend(o.logits);
            }
            drop(st2);
            let ex = exact_of(logits, vocab);
            let next = &ids[p + 1..p + tail + 1];
            for sh in shares(&rounds) {
                let l = run_tail(&fork, p, sh);
                let line = compare(&ex, l, vocab, next);
                writeln!(
                    fl,
                    "{{\"depth\":{p},\"prefix\":\"exact\",\"sel\":\"{}\",{line}}}",
                    sh.name()
                )
                .unwrap();
                fl.flush().unwrap();
                eprintln!("tail at {p} with {}: {:.0} s", sh.name(), secs());
            }
            if whole.contains(&p) {
                for sh in shares(&rounds) {
                    let mut sw = State::new(&w);
                    for c in (0..p).step_by(chunk) {
                        let mut tr = Trace::off();
                        tr.sel = Some(sh);
                        r.forward(&mut sw, &ids[c..c + chunk], Logits::None, &mut tr);
                    }
                    let l = run_tail(&sw, p, sh);
                    let line = compare(&ex, l, vocab, next);
                    writeln!(
                        fl,
                        "{{\"depth\":{p},\"prefix\":\"shared\",\"sel\":\"{}\",{line}}}",
                        sh.name()
                    )
                    .unwrap();
                    fl.flush().unwrap();
                    eprintln!("whole prompt to {p} with {}: {:.0} s", sh.name(), secs());
                }
            }
        }
        p += chunk;
    }
}
