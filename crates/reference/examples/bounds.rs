//! TODO E1: how much work exact upper bounds could discard, on the CPU, from the float oracle.
//!
//!   bounds head N TOKFILE...        Cauchy-Schwarz bound on a row suffix of the LM head
//!   bounds qsa DIR [--layer L]      centre + radius bound on groups of pooled indexer keys
//!   bounds trace DIR OUT            TODO Q8: selection locality and Q8_0 K/V entropy of all attention layers
//!
//! `head`: hidden vectors = `result_norm` of the first N tokens of each token file. For a split p the
//! bound of row i is `w_i[..p]·h[..p] + |w_i[p..]| |h[p..]|`; a row survives when the bound reaches the
//! threshold (the true best logit, or the true 64th: the sampler's top_k limit). The thresholds are the
//! true ones, which no real pass knows in advance, so the counts favour the method. "by |h|" orders the
//! dimensions by |h| per query: the best any fixed split of the dimensions can do.
//!
//! `qsa`: DIR is a tensor-dump directory with `hc_combine-N` / `l_last-N` for layers 0..=L and
//! `indexer_score-L` (as `longctx` uses). The residual is forced, so the indexer input of layer L is
//! llama.cpp's and the token ids do not matter. "oracle" = blocks in groups whose true best score is
//! below the threshold: no bound over those groups can discard more.
//!
//! `trace`: the same DIR; one pass with the residual forced through layer 3 and the later layers free.
//! Prints, per attention layer, how recent the selected blocks are and what a ring or an LRU cache of
//! blocks would hit, and the entropy of the K/V cells as Q8_0; writes the cells to OUT/{k,v}-L.q8.
use rayon::prelude::*;
use reference::{KvFmt, Logits, Opts, Reference, State, Trace, dump, ops, ops::Act};

const D: usize = 2048;
const SPLITS: [usize; 4] = [256, 512, 1024, 1536];
/// Relative slack on every bound for f32 / f64 rounding.
const SLACK: f64 = 1e-5;

fn weights() -> model::Weights {
    let mp = gguf::locate::model_path();
    model::Weights::open(&mp).unwrap()
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    match a[0].as_str() {
        "head" => head(&a[1..]),
        "qsa" => qsa(&a[1..]),
        "trace" => trace(&a[1..]),
        _ => panic!("bounds head|qsa|trace"),
    }
}

fn kth_largest(x: &[f32], k: usize) -> f32 {
    let mut v = x.to_vec();
    let (_, t, _) = v.select_nth_unstable_by(k - 1, |a, b| b.total_cmp(a));
    *t
}

fn mean(x: &[f64]) -> f64 {
    x.iter().sum::<f64>() / x.len() as f64
}

fn median(x: &[f64]) -> f64 {
    let mut v = x.to_vec();
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn dot64(a: &[f32], b: &[f32]) -> f64 {
    let mut l = [0f64; 8];
    for (x, y) in a.chunks_exact(8).zip(b.chunks_exact(8)) {
        for i in 0..8 {
            l[i] += x[i] as f64 * y[i] as f64;
        }
    }
    let r = a.len() / 8 * 8;
    l.iter().sum::<f64>()
        + a[r..]
            .iter()
            .zip(&b[r..])
            .map(|(x, y)| *x as f64 * *y as f64)
            .sum::<f64>()
}

// ---------------------------------------------------------------------------------------------- head

fn head(a: &[String]) {
    let n: usize = a[0].parse().unwrap();
    let w = weights();
    let vocab = w.cfg.vocab;
    let r = Reference::new(
        &w,
        Opts {
            act: Act::F32,
            kv: KvFmt::F32,
        },
    );
    let (mut hs, mut ref_logits) = (Vec::<f32>::new(), Vec::<f32>::new());
    for f in &a[1..] {
        let toks: Vec<u32> = std::fs::read_to_string(f)
            .unwrap()
            .split(|c: char| c == ',' || c.is_whitespace())
            .filter(|s| !s.is_empty())
            .map(|s| s.parse().unwrap())
            .collect();
        let mut st = State::new(&w);
        let t0 = std::time::Instant::now();
        for ch in toks[..n].chunks(64) {
            let mut tr = Trace::all();
            tr.only = vec!["result_norm".into()];
            let o = r.forward(&mut st, ch, Logits::All, &mut tr);
            hs.extend_from_slice(&tr.map["result_norm#0"]);
            ref_logits.extend_from_slice(&o.logits);
        }
        eprintln!("{f}: {n} tokens in {:.0} s", t0.elapsed().as_secs_f64());
    }
    let nq = hs.len() / D;
    let wt = w.output.dequant(&w.model);
    assert_eq!(wt.len(), vocab * D);

    // pass 1: all logits, thresholds
    let z: Vec<f32> = wt
        .par_chunks(D)
        .flat_map_iter(|row| (0..nq).map(move |q| (row, q)))
        .map(|(row, q)| dot64(row, &hs[q * D..(q + 1) * D]) as f32)
        .collect(); // [row][q]
    let col = |q: usize| -> Vec<f32> { (0..vocab).map(|i| z[i * nq + q]).collect() };
    let cols: Vec<Vec<f32>> = (0..nq).into_par_iter().map(col).collect();
    let mut worst = 0f64;
    for q in 0..nq {
        let d = dump::diff(&cols[q], &ref_logits[q * vocab..(q + 1) * vocab]);
        worst = worst.max(d.max_abs);
    }
    println!("{nq} hidden vectors; logits against the reference: max_abs {worst:.2e}");
    let thr: Vec<[f64; 2]> = cols
        .par_iter()
        .map(|c| [kth_largest(c, 1) as f64, kth_largest(c, 64) as f64])
        .collect();
    let hn: Vec<f64> = (0..nq)
        .map(|q| dot64(&hs[q * D..][..D], &hs[q * D..][..D]).sqrt())
        .collect();
    let wn: Vec<f64> = wt.par_chunks(D).map(|r| dot64(r, r).sqrt()).collect();
    let top_cos: Vec<f64> = (0..nq)
        .map(|q| thr[q][0] / (hn[q] * wn[dump::argmax(&cols[q])]))
        .collect();
    let gap: Vec<f64> = thr.iter().map(|t| t[0] - t[1]).collect();
    println!(
        "|h| mean {:.2}, |w_i| mean {:.3}; best logit mean {:.2} at cosine {:.3} (median {:.3}); best - 64th mean {:.2}; mean |w||h| {:.1}",
        mean(&hn),
        mean(&wn),
        mean(&thr.iter().map(|t| t[0]).collect::<Vec<_>>()),
        mean(&top_cos),
        median(&top_cos),
        mean(&gap),
        mean(&hn) * mean(&wn)
    );

    // pass 2: survivors per (order, query, split, threshold)
    for by_h in [false, true] {
        let qs: Vec<usize> = if by_h {
            (0..nq).step_by((nq / 48).max(1)).collect()
        } else {
            (0..nq).collect()
        };
        // per query: the dimension order and the suffix norms of h at the splits
        let perm: Vec<Vec<u32>> = qs
            .iter()
            .map(|&q| {
                let h = &hs[q * D..(q + 1) * D];
                let mut p: Vec<u32> = (0..D as u32).collect();
                if by_h {
                    p.sort_by(|&x, &y| h[y as usize].abs().total_cmp(&h[x as usize].abs()));
                }
                p
            })
            .collect();
        let hsuf: Vec<[f64; 4]> = qs
            .iter()
            .zip(&perm)
            .map(|(&q, p)| {
                let h = &hs[q * D..(q + 1) * D];
                SPLITS.map(|s| {
                    p[s..]
                        .iter()
                        .map(|&j| (h[j as usize] as f64).powi(2))
                        .sum::<f64>()
                        .sqrt()
                })
            })
            .collect();
        // counts[qi][split][thr]
        let zero = || vec![[[0u32; 2]; 4]; qs.len()];
        let counts = wt
            .par_chunks(D)
            .enumerate()
            .fold(zero, |mut c, (i, row)| {
                for (qi, &q) in qs.iter().enumerate() {
                    let h = &hs[q * D..(q + 1) * D];
                    let p = &perm[qi];
                    let (mut dotp, mut w2) = ([0f64; 5], [0f64; 5]);
                    let mut lo = 0;
                    for (s, &hi) in SPLITS.iter().chain(&[D]).enumerate() {
                        let (mut d, mut n2) = (0f64, 0f64);
                        if by_h {
                            for &j in &p[lo..hi] {
                                let x = row[j as usize] as f64;
                                d += x * h[j as usize] as f64;
                                n2 += x * x;
                            }
                        } else {
                            d = dot64(&row[lo..hi], &h[lo..hi]);
                            n2 = dot64(&row[lo..hi], &row[lo..hi]);
                        }
                        dotp[s] = d;
                        w2[s] = n2;
                        lo = hi;
                    }
                    let zi = z[i * nq + q] as f64;
                    let (mut pre, mut suf) = (0f64, w2.iter().sum::<f64>());
                    for s in 0..4 {
                        pre += dotp[s];
                        suf -= w2[s];
                        let u = pre + suf.max(0.0).sqrt() * hsuf[qi][s];
                        let u = u + SLACK * (u.abs() + 1.0);
                        assert!(
                            u >= zi,
                            "bound below the logit: row {i} query {q} split {s}: {u} < {zi}"
                        );
                        for t in 0..2 {
                            c[qi][s][t] += (u >= thr[q][t]) as u32;
                        }
                    }
                }
                c
            })
            .reduce(zero, |mut x, y| {
                for (a, b) in x.iter_mut().zip(&y) {
                    for s in 0..4 {
                        for t in 0..2 {
                            a[s][t] += b[s][t];
                        }
                    }
                }
                x
            });
        println!(
            "\ndimension order: {} ({} queries)",
            if by_h {
                "by |h| per query (best case)"
            } else {
                "as stored"
            },
            qs.len()
        );
        println!(
            "  split  threshold   rows surviving: mean / median / min      head bytes read: mean / min   queries under 50 %"
        );
        for (s, &p) in SPLITS.iter().enumerate() {
            for (t, name) in ["best", "64th"].iter().enumerate() {
                let surv: Vec<f64> = counts
                    .iter()
                    .map(|c| c[s][t] as f64 / vocab as f64)
                    .collect();
                let f = p as f64 / D as f64;
                let bytes: Vec<f64> = surv.iter().map(|x| f + x * (1.0 - f)).collect();
                println!(
                    "  {p:>5}  {name:>9}   {:>6.2} % / {:>6.2} % / {:>6.2} %               {:>6.2} % / {:>6.2} %          {} of {}",
                    100.0 * mean(&surv),
                    100.0 * median(&surv),
                    100.0 * surv.iter().cloned().fold(f64::INFINITY, f64::min),
                    100.0 * mean(&bytes),
                    100.0 * bytes.iter().cloned().fold(f64::INFINITY, f64::min),
                    bytes.iter().filter(|&&b| b < 0.5).count(),
                    bytes.len()
                );
            }
        }
    }
}

// ----------------------------------------------------------------------------------------------- qsa

const KD: usize = 128;
const IH: usize = 4;

struct Groups {
    name: String,
    /// group of each block
    of: Vec<u32>,
    centre: Vec<f32>,
    radius: Vec<f64>,
}

fn build(name: String, of: Vec<u32>, keys: &[f32]) -> Groups {
    let ng = *of.iter().max().unwrap() as usize + 1;
    let mut c = vec![0f64; ng * KD];
    let mut cnt = vec![0f64; ng];
    for (b, &g) in of.iter().enumerate() {
        cnt[g as usize] += 1.0;
        for i in 0..KD {
            c[g as usize * KD + i] += keys[b * KD + i] as f64;
        }
    }
    let centre: Vec<f32> = c
        .iter()
        .enumerate()
        .map(|(j, v)| (v / cnt[j / KD].max(1.0)) as f32)
        .collect();
    let mut radius = vec![0f64; ng];
    for (b, &g) in of.iter().enumerate() {
        let g = g as usize;
        let d2: f64 = (0..KD)
            .map(|i| (keys[b * KD + i] as f64 - centre[g * KD + i] as f64).powi(2))
            .sum();
        radius[g] = radius[g].max(d2.sqrt());
    }
    Groups {
        name,
        of,
        centre,
        radius,
    }
}

fn kmeans(keys: &[f32], k: usize) -> Vec<u32> {
    let nb = keys.len() / KD;
    let mut c: Vec<f32> = (0..k)
        .flat_map(|g| keys[(g * nb / k) * KD..][..KD].to_vec())
        .collect();
    let mut of = vec![0u32; nb];
    for _ in 0..25 {
        of = (0..nb)
            .into_par_iter()
            .map(|b| {
                let kb = &keys[b * KD..][..KD];
                let d = |g: usize| -> f64 {
                    (0..KD)
                        .map(|i| (kb[i] as f64 - c[g * KD + i] as f64).powi(2))
                        .sum()
                };
                (0..k).min_by(|&x, &y| d(x).total_cmp(&d(y))).unwrap() as u32
            })
            .collect();
        let (mut s, mut n) = (vec![0f64; k * KD], vec![0f64; k]);
        for (b, &g) in of.iter().enumerate() {
            n[g as usize] += 1.0;
            for i in 0..KD {
                s[g as usize * KD + i] += keys[b * KD + i] as f64;
            }
        }
        for g in 0..k {
            if n[g] > 0.0 {
                for i in 0..KD {
                    c[g * KD + i] = (s[g * KD + i] / n[g]) as f32;
                }
            }
        }
    }
    // empty clusters would leave holes in the numbering
    let mut map = vec![u32::MAX; k];
    let mut next = 0;
    for g in of.iter_mut() {
        if map[*g as usize] == u32::MAX {
            map[*g as usize] = next;
            next += 1;
        }
        *g = map[*g as usize];
    }
    of
}

fn qsa(a: &[String]) {
    let dir = std::path::PathBuf::from(&a[0]);
    let layer: usize = a
        .iter()
        .position(|x| x == "--layer")
        .map_or(3, |i| a[i + 1].parse().unwrap());
    let w = weights();
    let c0 = dir.join("c0");
    let rs = dump::read(c0.join(format!("indexer_score-{layer}#0.bin"))).unwrap();
    let (pw, n_tok) = (rs.ne[0] as usize, rs.ne[1] as usize);
    let mut forced = Vec::new();
    for il in 0..=layer {
        for n in ["hc_combine", "l_last"] {
            let key = format!("{n}-{il}#0");
            forced.push((
                key.clone(),
                dump::read(c0.join(format!("{key}.bin"))).unwrap().f,
            ));
        }
    }
    let r = Reference::new(
        &w,
        Opts {
            act: Act::LlamaCpu,
            kv: KvFmt::F16,
        },
    );
    let mut st = State::new(&w);
    let ids = vec![0u32; n_tok];
    let (mut q, mut keys, mut ours) = (Vec::<f32>::new(), Vec::<f32>::new(), Vec::<f32>::new());
    let chunk = 512;
    let t0 = std::time::Instant::now();
    for (ci, ch) in ids.chunks(chunk).enumerate() {
        let mut tr = Trace::all();
        tr.last_layer = Some(layer);
        tr.only = ["indexer_q", "indexer_pool_k_new", "indexer_score_ours"]
            .iter()
            .map(|n| format!("{n}-{layer}"))
            .collect();
        let p0 = ci * chunk * 8192;
        for (k, v) in &forced {
            tr.force
                .insert(k.clone(), v[p0..p0 + ch.len() * 8192].to_vec());
        }
        r.forward(&mut st, ch, Logits::None, &mut tr);
        q.extend_from_slice(&tr.map[&format!("indexer_q-{layer}#0")]);
        keys.extend(
            tr.map[&format!("indexer_pool_k_new-{layer}#0")]
                .iter()
                .map(|&v| ops::round_f16(v)),
        );
        ours.extend_from_slice(&tr.map[&format!("indexer_score_ours-{layer}#0")]);
    }
    drop(forced);
    eprintln!(
        "{n_tok} tokens through layer {layer} in {:.0} s",
        t0.elapsed().as_secs_f64()
    );
    let nb = keys.len() / KD;
    assert_eq!(nb, n_tok / 4);
    let mut theirs = Vec::new();
    for t in 0..n_tok {
        theirs.extend_from_slice(&rs.f[t * pw..t * pw + (t + 1) / 4]);
    }
    println!(
        "{n_tok} tokens, {nb} blocks; reference scores against the dump: {}",
        dump::diff(&ours, &theirs)
    );

    let scale = 1.0 / (KD as f64).sqrt();
    let score = |t: usize, k: &[f32]| -> f64 {
        (0..IH)
            .map(|h| dot64(&q[(t * IH + h) * KD..][..KD], k).max(0.0))
            .sum::<f64>()
            * scale
    };
    let knorm: Vec<f64> = keys.chunks(KD).map(|k| dot64(k, k).sqrt()).collect();
    let mut gs: Vec<Groups> = [4usize, 8, 16, 32]
        .iter()
        .map(|&g| {
            build(
                format!("contiguous {g:>2}"),
                (0..nb).map(|b| (b / g) as u32).collect(),
                &keys,
            )
        })
        .collect();
    for per in [4usize, 16] {
        gs.push(build(
            format!("k-means, {per:>2} per cluster"),
            kmeans(&keys, nb / per),
            &keys,
        ));
    }
    println!(
        "|key| mean {:.2}, |q_h| mean {:.2}",
        mean(&knorm),
        mean(&q.chunks(KD).map(|v| dot64(v, v).sqrt()).collect::<Vec<_>>())
    );
    for g in &gs {
        println!(
            "  {:<28} {:>5} groups, radius mean {:.2}",
            g.name,
            g.radius.len(),
            mean(&g.radius)
        );
    }

    // queries: every 61st token of the last 3/4 with a selection; thresholds: rank 512 (the model's) and
    // the ranks with the selected share of a 64K and a 128K context (512 of 16,384 and of 32,768 blocks)
    let toks: Vec<usize> = (n_tok / 4..n_tok)
        .filter(|t| (t + 1) / 4 > 512)
        .step_by(61)
        .collect();
    println!(
        "\n{} query tokens between {} and {}",
        toks.len(),
        toks[0],
        toks[toks.len() - 1]
    );
    println!(
        "  rank = threshold rank among the visible blocks; share = blocks discarded; dots = (groups + surviving blocks) / blocks"
    );
    for (label, frac) in [
        ("512 (as the model)", None),
        ("3.1 % (64K share)", Some(512.0 / 16384.0)),
        ("1.6 % (128K share)", Some(512.0 / 32768.0)),
    ] {
        println!("\n  rank {label}");
        println!(
            "    {:<28} oracle share   bound share   bound dots   true top set kept",
            "groups"
        );
        for g in &gs {
            let res: Vec<(f64, f64, f64)> = toks
                .par_iter()
                .map(|&t| {
                    let nv = (t + 1) / 4;
                    let s: Vec<f32> = (0..nv)
                        .map(|b| score(t, &keys[b * KD..][..KD]) as f32)
                        .collect();
                    let rank = frac.map_or(512, |f| ((nv as f64 * f).round() as usize).max(1));
                    let thr = kth_largest(&s, rank) as f64;
                    let ng = g.radius.len();
                    let (mut best, mut members) = (vec![f64::NEG_INFINITY; ng], vec![0usize; ng]);
                    for b in 0..nv {
                        let gi = g.of[b] as usize;
                        best[gi] = best[gi].max(s[b] as f64);
                        members[gi] += 1;
                    }
                    let (mut oracle, mut bound, mut live) = (0usize, 0usize, 0usize);
                    for gi in 0..ng {
                        if members[gi] == 0 {
                            continue;
                        }
                        live += 1;
                        let u: f64 = (0..IH)
                            .map(|h| {
                                let qh = &q[(t * IH + h) * KD..][..KD];
                                (dot64(qh, &g.centre[gi * KD..][..KD])
                                    + g.radius[gi] * dot64(qh, qh).sqrt())
                                .max(0.0)
                            })
                            .sum::<f64>()
                            * scale;
                        let u = u + SLACK * (u.abs() + 1.0);
                        assert!(
                            u >= best[gi],
                            "bound below a member's score: token {t} group {gi}"
                        );
                        if best[gi] < thr {
                            oracle += members[gi];
                        }
                        if u < thr {
                            bound += members[gi];
                        }
                    }
                    (
                        oracle as f64 / nv as f64,
                        bound as f64 / nv as f64,
                        (live + nv - bound) as f64 / nv as f64,
                    )
                })
                .collect();
            println!(
                "    {:<28} {:>8.1} %     {:>8.1} %    {:>7.1} %    yes (asserted)",
                g.name,
                100.0 * mean(&res.iter().map(|r| r.0).collect::<Vec<_>>()),
                100.0 * mean(&res.iter().map(|r| r.1).collect::<Vec<_>>()),
                100.0 * mean(&res.iter().map(|r| r.2).collect::<Vec<_>>()),
            );
        }
    }
}

// --------------------------------------------------------------------------------------------- trace

fn entropy(h: &[u64]) -> f64 {
    let n: u64 = h.iter().sum();
    h.iter()
        .filter(|&&c| c > 0)
        .map(|&c| {
            let p = c as f64 / n as f64;
            -p * p.log2()
        })
        .sum()
}

/// Q8_0 as the engine's K/V cells: per 256 values `{f16 d[8]; i8 q[256]}`, d = amax / 127 per 32 values
/// (ggml's `quantize_row_q8_0`, round half to even). Returns the bytes and adds to the histograms
/// (`all` over every code, `dim[i]` per value index within the 256).
fn q8_cells(x: &[f32], all: &mut [u64], dim: &mut [Vec<u64>]) -> Vec<u8> {
    let mut out = Vec::with_capacity(x.len() / 256 * 272);
    for row in x.chunks_exact(256) {
        let mut q = [0u8; 256];
        for (j, xb) in row.chunks_exact(32).enumerate() {
            let amax = xb.iter().fold(0f32, |m, v| m.max(v.abs()));
            out.extend_from_slice(&ops::f32_to_f16(amax / 127.0).to_le_bytes());
            let id = if amax != 0.0 { 127.0 / amax } else { 0.0 };
            for (i, v) in xb.iter().enumerate() {
                let c = (v * id).round_ties_even() as i8 as u8;
                q[j * 32 + i] = c;
                all[c as usize] += 1;
                dim[j * 32 + i][c as usize] += 1;
            }
        }
        out.extend_from_slice(&q);
    }
    out
}

fn trace(a: &[String]) {
    let dir = std::path::PathBuf::from(&a[0]);
    let out = std::path::PathBuf::from(&a[1]);
    std::fs::create_dir_all(&out).unwrap();
    let forced_to = 3;
    let w = weights();
    let c0 = dir.join("c0");
    let n_tok = dump::read(c0.join(format!("indexer_score-{forced_to}#0.bin")))
        .unwrap()
        .ne[1] as usize;
    let mut forced = Vec::new();
    for il in 0..=forced_to {
        for n in ["hc_combine", "l_last"] {
            let key = format!("{n}-{il}#0");
            forced.push((
                key.clone(),
                dump::read(c0.join(format!("{key}.bin"))).unwrap().f,
            ));
        }
    }
    let layers: Vec<usize> = (0..w.cfg.n_layer)
        .filter(|&il| !w.cfg.is_recurrent(il))
        .collect();
    let r = Reference::new(
        &w,
        Opts {
            act: Act::LlamaCpu,
            kv: KvFmt::F16,
        },
    );
    let mut st = State::new(&w);
    let ids = vec![0u32; n_tok];
    let mut sel: Vec<Vec<u32>> = vec![Vec::new(); layers.len()];
    let mut kv: Vec<[Vec<f32>; 2]> = vec![[Vec::new(), Vec::new()]; layers.len()];
    let chunk = 512;
    let t0 = std::time::Instant::now();
    for (ci, ch) in ids.chunks(chunk).enumerate() {
        let mut tr = Trace::all();
        tr.only = layers
            .iter()
            .flat_map(|il| ["indexer_topk_ours", "Kcur", "Vcur"].map(|n| format!("{n}-{il}")))
            .collect();
        let p0 = ci * chunk * 8192;
        for (k, v) in &forced {
            tr.force
                .insert(k.clone(), v[p0..p0 + ch.len() * 8192].to_vec());
        }
        r.forward(&mut st, ch, Logits::None, &mut tr);
        for (li, il) in layers.iter().enumerate() {
            sel[li].extend(
                tr.map[&format!("indexer_topk_ours-{il}#0")]
                    .iter()
                    .map(|&b| b as u32),
            );
            // occurrence 1 = what goes into the cache (K normed and rotated)
            kv[li][0].extend_from_slice(&tr.map[&format!("Kcur-{il}#1")]);
            kv[li][1].extend_from_slice(&tr.map[&format!("Vcur-{il}#1")]);
        }
        eprintln!("chunk {ci}: {:.0} s", t0.elapsed().as_secs_f64());
    }
    drop(forced);
    const TOP: usize = 512;
    let first = 4 * TOP + 3; // first token with more than 512 complete blocks
    let n_sel = n_tok - first;
    println!(
        "{n_tok} tokens, residual forced through layer {forced_to}, later layers free; {n_sel} tokens with a selection"
    );

    // self-check: layer 3 against the dump
    let rk = dump::read(c0.join(format!("indexer_top_k-{forced_to}#0.bin"))).unwrap();
    let (kw, ki) = (rk.ne[0] as usize, rk.i.unwrap());
    let li3 = layers.iter().position(|&l| l == forced_to).unwrap();
    let same = (0..n_sel)
        .filter(|&j| {
            let mut th: Vec<u32> = ki[(first + j) * kw..][..TOP]
                .iter()
                .map(|&b| b as u32)
                .collect();
            th.sort_unstable();
            th == sel[li3][j * TOP..(j + 1) * TOP]
        })
        .count();
    println!("layer {forced_to} selections equal to the dump's: {same} of {n_sel} tokens");

    println!(
        "\nselection locality, tokens {} .. {} (the second half; caches warmed on the first)",
        n_tok / 2,
        n_tok - 1
    );
    println!(
        "  layer   cells within last 512 / 1024 / 2048 / 4096 tokens    ring hit 512 / 1024 / 2048 blocks    LRU hit 512 / 1024 / 2048    new vs previous token   union of 4 tokens   by age decile (newest first)"
    );
    for (li, il) in layers.iter().enumerate() {
        assert_eq!(sel[li].len(), n_sel * TOP);
        let s = |j: usize| &sel[li][j * TOP..(j + 1) * TOP];
        let caps = [512usize, 1024, 2048];
        let hs = [512usize, 1024, 2048, 4096];
        let (mut recent, mut ring, mut lru_hit) = ([0u64; 4], [0u64; 3], [0u64; 3]);
        let (mut fresh, mut union4, mut n4, mut n) = (0u64, 0u64, 0u64, 0u64);
        let mut age = [0u64; 10];
        // LRU per capacity: last-use stamp per block + the set ordered by stamp
        let mut stamp = vec![[u64::MAX; 3]; n_tok / 4 + 1];
        let mut order: [std::collections::BTreeSet<(u64, u32)>; 3] = Default::default();
        let mut clock = 0u64;
        let mut touch = |b: u32, ci: usize, clock: &mut u64, count: bool, hits: &mut [u64; 3]| {
            let st = &mut stamp[b as usize][ci];
            if *st != u64::MAX {
                order[ci].remove(&(*st, b));
                if count {
                    hits[ci] += 1;
                }
            } else if order[ci].len() == caps[ci] {
                let old = *order[ci].iter().next().unwrap();
                order[ci].remove(&old);
                stamp[old.1 as usize][ci] = u64::MAX;
            }
            *clock += 1;
            stamp[b as usize][ci] = *clock;
            order[ci].insert((*clock, b));
        };
        let mut made = 0u32; // blocks created so far
        for j in 0..n_sel {
            let t = first + j;
            let nv = (t + 1) / 4;
            let count = t >= n_tok / 2;
            while (made as usize) < nv {
                for ci in 0..3 {
                    touch(made, ci, &mut clock, false, &mut [0; 3]);
                }
                made += 1;
            }
            for &b in s(j) {
                for ci in 0..3 {
                    touch(b, ci, &mut clock, count, &mut lru_hit);
                }
            }
            if !count {
                continue;
            }
            n += 1;
            for &b in s(j) {
                let b = b as usize;
                for (x, &h) in hs.iter().enumerate() {
                    recent[x] += (4 * b + 3 + h >= t) as u64;
                }
                for (x, &c) in caps.iter().enumerate() {
                    ring[x] += (b + c >= nv) as u64;
                }
                age[((nv - 1 - b) * 10 / nv).min(9)] += 1;
            }
            let prev: std::collections::HashSet<u32> = s(j - 1).iter().copied().collect();
            fresh += s(j).iter().filter(|b| !prev.contains(b)).count() as u64;
            if j >= 3 && j % 4 == 3 {
                let u: std::collections::HashSet<u32> = sel[li][(j - 3) * TOP..(j + 1) * TOP]
                    .iter()
                    .copied()
                    .collect();
                union4 += u.len() as u64;
                n4 += 1;
            }
        }
        let tot = (n * TOP as u64) as f64;
        let pc = |v: u64| format!("{:.1}", 100.0 * v as f64 / tot);
        println!(
            "  {il:>5}   {:>24}    {:>24}    {:>20}    {:>8.1} blocks        {:>8.1}         {}",
            recent.map(pc).join(" / "),
            ring.map(pc).join(" / "),
            lru_hit.map(pc).join(" / "),
            fresh as f64 / n as f64,
            union4 as f64 / n4 as f64,
            age.map(|v| format!("{:.0}", 100.0 * v as f64 / tot))
                .join(" "),
        );
    }

    println!(
        "\nQ8_0 K/V cells as the engine stores them (272 bytes per 256 values: 8 f16 scales + 256 codes)"
    );
    println!(
        "  layer plane   order-0 bits per code   per-dimension bits per code   ideal saving of the cell (order 0 / per dimension)"
    );
    for (li, il) in layers.iter().enumerate() {
        for (pi, name) in ["k", "v"].iter().enumerate() {
            let mut all = vec![0u64; 256];
            let mut dim = vec![vec![0u64; 256]; 256];
            let bytes = q8_cells(&kv[li][pi], &mut all, &mut dim);
            std::fs::write(out.join(format!("{name}-{il}.q8")), &bytes).unwrap();
            let h0 = entropy(&all);
            let hd = mean(&dim.iter().map(|h| entropy(h)).collect::<Vec<_>>());
            let save = |h: f64| 100.0 * (1.0 - (256.0 * h / 8.0 + 16.0) / 272.0);
            println!(
                "  {il:>5} {name:>5}   {h0:>21.3}   {hd:>27.3}   {:>10.1} % / {:.1} %",
                save(h0),
                save(hd)
            );
        }
    }
}
