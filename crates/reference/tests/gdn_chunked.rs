//! TODO F21, the question before any kernel: what a chunk-parallel form of the GDN delta rule costs in
//! accuracy. The sequential rule per value head (state S [128 rows][128], a_t = decay, b_t = beta):
//!     S ← a_t S;  u_t = b_t (v_t − S k_t);  S ← S + u_t k_tᵀ;  o_t = S q_t / √128
//! Over a chunk of C tokens with A_t = a_1 ⋯ a_t this is, exactly,
//!     P = S₀ [K Q]ᵀ                                    one 128 × 128 × 2C product
//!     U = B T,  B_t = b_t (v_t − A_t P_k,t)             one 128 × C × C product; T (C × C, unit upper
//!                                                       triangular) from the keys' Gram matrix alone
//!     O = A ∘ P_q + U M,  M_it = (A_t / A_i) k_i·q_t    one 128 × C × C product
//!     S_C = A_C S₀ + U diag(A_C / A_i) K                one 128 × C × 128 product
//! — matrix products a WMMA kernel can run, at the price of f16 operands and another order of the sums.
//! This probe takes the delta rule's real inputs from the reference (a text prompt, the first GDN
//! layers) and compares, against the sequential rule in f64: the sequential rule in f32 (what runs
//! today), the chunked form in f64 (the algebra), in f32, and with every matrix-product operand rounded
//! to f16 (f32 sums) — outputs and final state, for C = 16 / 32 / 64.
//! `cargo test -p reference --release --test gdn_chunked -- --ignored --nocapture`
use reference::{KvFmt, Logits, Opts, Reference, State, Trace, ops::Act};
use std::path::Path;

const SD: usize = 128;

#[derive(Clone, Copy, PartialEq)]
enum Fmt {
    F64,
    F32,
    /// f32 sums of products whose operands are rounded to f16
    F16,
}

fn r16(x: f64) -> f64 {
    reference::ops::round_f16(x as f32) as f64
}

/// Σ a_i b_i in the format's arithmetic.
fn dot(f: Fmt, a: impl Iterator<Item = f64>, b: impl Iterator<Item = f64>) -> f64 {
    match f {
        Fmt::F64 => a.zip(b).map(|(x, y)| x * y).sum(),
        Fmt::F32 => a.zip(b).map(|(x, y)| x as f32 * y as f32).sum::<f32>() as f64,
        Fmt::F16 => a
            .zip(b)
            .map(|(x, y)| r16(x) as f32 * r16(y) as f32)
            .sum::<f32>() as f64,
    }
}

/// One value head: the sequential rule. `s` [128][128]; returns the outputs [T][128].
fn sequential(
    f: Fmt,
    s: &mut [f64],
    k: &[f64],
    q: &[f64],
    v: &[f64],
    a: &[f64],
    b: &[f64],
) -> Vec<f64> {
    let t_n = a.len();
    let c = |x: f64| if f == Fmt::F64 { x } else { x as f32 as f64 };
    let mut o = vec![0f64; t_n * SD];
    for t in 0..t_n {
        let (kk, qq) = (&k[t * SD..(t + 1) * SD], &q[t * SD..(t + 1) * SD]);
        for r in 0..SD {
            let sr = &mut s[r * SD..(r + 1) * SD];
            sr.iter_mut().for_each(|x| *x = c(*x * a[t]));
            let kv = dot(
                if f == Fmt::F16 { Fmt::F32 } else { f },
                sr.iter().copied(),
                kk.iter().copied(),
            );
            let d = c((v[t * SD + r] - kv) * b[t]);
            for i in 0..SD {
                sr[i] = c(sr[i] + kk[i] * d);
            }
            o[t * SD + r] = c(dot(
                if f == Fmt::F16 { Fmt::F32 } else { f },
                sr.iter().copied(),
                qq.iter().copied(),
            ) / (SD as f64).sqrt());
        }
    }
    o
}

/// One value head: the chunked form with chunks of `cs` tokens.
#[allow(clippy::too_many_arguments)]
fn chunked(
    f: Fmt,
    cs: usize,
    s: &mut [f64],
    k: &[f64],
    q: &[f64],
    v: &[f64],
    a: &[f64],
    b: &[f64],
) -> Vec<f64> {
    let t_n = a.len();
    let c = |x: f64| if f == Fmt::F64 { x } else { x as f32 as f64 };
    let mut o = vec![0f64; t_n * SD];
    let mut t0 = 0;
    while t0 < t_n {
        let n = cs.min(t_n - t0);
        let (kc, qc) = (&k[t0 * SD..(t0 + n) * SD], &q[t0 * SD..(t0 + n) * SD]);
        // log of the cumulative decay A_t: A itself underflows in the model (Σ log a over 64 tokens reaches
        // −5,953, `decay_per_chunk`), so every ratio A_t / A_i is the exp of a difference
        let mut lg = vec![0f64; n];
        let mut acc = 0.0;
        for t in 0..n {
            acc = c(acc + a[t0 + t].ln());
            lg[t] = acc;
        }
        let cum: Vec<f64> = lg.iter().map(|x| c(x.exp())).collect();
        let ratio = |t: usize, i: usize| c((lg[t] - lg[i]).exp());
        // Gram matrices of the keys (C × C × 128: tiny) and the triangular T
        let g = |i: usize, t: usize, with_q: bool| {
            let y = if with_q {
                &qc[t * SD..(t + 1) * SD]
            } else {
                &kc[t * SD..(t + 1) * SD]
            };
            // (with f16 operands the Gram matrices are matrix products too)
            dot(
                f,
                kc[i * SD..(i + 1) * SD].iter().copied(),
                y.iter().copied(),
            )
        };
        // T[:, t] = e_t − Σ_{i<t} c_it T[:, i],  c_it = b_t (A_t / A_i) k_i·k_t
        let mut tm = vec![0f64; n * n]; // [row i][col t]
        for t in 0..n {
            tm[t * n + t] = 1.0;
            for i in 0..t {
                let cit = b[t0 + t] * ratio(t, i) * g(i, t, false);
                for row in 0..=i {
                    tm[row * n + t] = c(tm[row * n + t] - cit * tm[row * n + i]);
                }
            }
        }
        // M[i][t] = (A_t / A_i) k_i·q_t for i ≤ t;  W[i] = A_C / A_i
        let mut mm = vec![0f64; n * n];
        for t in 0..n {
            for i in 0..=t {
                mm[i * n + t] = c(ratio(t, i) * g(i, t, true));
            }
        }
        for r in 0..SD {
            let s0: Vec<f64> = s[r * SD..(r + 1) * SD].to_vec();
            // P = S₀ [K Q]ᵀ
            let pk: Vec<f64> = (0..n)
                .map(|t| {
                    dot(
                        f,
                        s0.iter().copied(),
                        kc[t * SD..(t + 1) * SD].iter().copied(),
                    )
                })
                .collect();
            let pq: Vec<f64> = (0..n)
                .map(|t| {
                    dot(
                        f,
                        s0.iter().copied(),
                        qc[t * SD..(t + 1) * SD].iter().copied(),
                    )
                })
                .collect();
            // B, then U = B T
            let bb: Vec<f64> = (0..n)
                .map(|t| c(b[t0 + t] * (v[(t0 + t) * SD + r] - cum[t] * pk[t])))
                .collect();
            let u: Vec<f64> = (0..n)
                .map(|t| dot(f, bb.iter().copied(), (0..n).map(|i| tm[i * n + t])))
                .collect();
            // O = A ∘ P_q + U M
            for t in 0..n {
                let um = dot(f, u.iter().copied(), (0..n).map(|i| mm[i * n + t]));
                o[(t0 + t) * SD + r] = c((cum[t] * pq[t] + um) / (SD as f64).sqrt());
            }
            // S_C = A_C S₀ + U diag(A_C / A_i) K
            for i in 0..SD {
                let uk = dot(
                    f,
                    u.iter().copied(),
                    (0..n).map(|t| ratio(n - 1, t) * kc[t * SD + i]),
                );
                s[r * SD + i] = c(cum[n - 1] * s0[i] + uk);
            }
        }
        t0 += n;
    }
    o
}

/// One value head in the prep form of the Strata-7900XTX fork (`gdn_wmma_prep_kernel` /
/// `gdn_wmma_scan_kernel`, chunks of 16; TODO D3). This function is from the MAD-Engine fork of this
/// repository (github.com/sxiii/MAD-Engine, MIT; see THIRD-PARTY-NOTICES.md):
/// the Gram matrices are f16-operand products with f32 sums; T = (I + A)⁻¹ by f32 forward substitution and
/// stored f16; P likewise stored f16; the scan's products (X = K S₀, D = T·Y, o, the state update) take
/// their operands in f16 with f32 sums, the state itself in f32. The algebra is the `chunked` form's
/// (T stored transposed there, the same matrix); what differs is the f16 storage of T and P and which
/// side of each product the decay ratio lands on.
#[allow(clippy::too_many_arguments)]
fn chunked_prep(
    cs: usize,
    s: &mut [f64],
    k: &[f64],
    q: &[f64],
    v: &[f64],
    log_a: &[f64],
    b: &[f64],
) -> Vec<f64> {
    let t_n = log_a.len();
    let w = |x: f32| x as f64; // every sum in the kernel is f32; widened for storage
    let mut o = vec![0f64; t_n * SD];
    let mut t0 = 0;
    while t0 < t_n {
        let n = cs.min(t_n - t0);
        let (kc, qc) = (&k[t0 * SD..(t0 + n) * SD], &q[t0 * SD..(t0 + n) * SD]);
        // gamma: the gate's running sum inside the chunk, f32 (the kernel's shuffle scan)
        let mut lg = vec![0f32; n];
        let mut acc = 0.0f32;
        for t in 0..n {
            acc += log_a[t0 + t] as f32;
            lg[t] = acc;
        }
        let ratio = |t: usize, i: usize| (lg[t] - lg[i]).exp();
        // the Gram matrices on WMMA: f16 operands, f32 sums (dot widens back to f64)
        let gram = |t: usize, i: usize, qrow: bool| {
            let yt = if qrow {
                &qc[t * SD..(t + 1) * SD]
            } else {
                &kc[t * SD..(t + 1) * SD]
            };
            dot(
                Fmt::F16,
                yt.iter().copied(),
                kc[i * SD..(i + 1) * SD].iter().copied(),
            )
        };
        // A[t][i] = b_t exp(gamma_t − gamma_i) k_t·k_i (i < t), f32; P[t][i] = exp(…) q_t·k_i (i ≤ t), stored f16
        let mut sa = vec![0f64; n * n];
        let mut pp = vec![0f64; n * n];
        for t in 0..n {
            for i in 0..t {
                sa[t * n + i] = w(b[t0 + t] as f32 * ratio(t, i) * gram(t, i, false) as f32);
            }
            for i in 0..=t {
                pp[t * n + i] = r16(w(ratio(t, i) * gram(t, i, true) as f32));
            }
        }
        // T = (I + A)⁻¹: one lane per column, f32 forward substitution, each entry stored f16
        let mut tt = vec![0f64; n * n];
        for col in 0..n {
            let mut tc = vec![0f32; n];
            for t in 0..n {
                let mut x = if t == col { 1.0f32 } else { 0.0f32 };
                for kk in 0..t {
                    x = (-sa[t * n + kk] as f32).mul_add(tc[kk], x); // the kernel's fmaf, in f32
                }
                tc[t] = x;
                tt[t * n + col] = r16(w(x));
            }
        }
        for r in 0..SD {
            let s0: Vec<f64> = s[r * SD..(r + 1) * SD].to_vec();
            // X = K S₀ and QS = Q S₀: f16 operands, f32 sums; Y = beta (V − exp(gamma) X), f32
            let xk: Vec<f32> = (0..n)
                .map(|t| {
                    dot(
                        Fmt::F16,
                        kc[t * SD..(t + 1) * SD].iter().copied(),
                        s0.iter().copied(),
                    ) as f32
                })
                .collect();
            let xq: Vec<f32> = (0..n)
                .map(|t| {
                    dot(
                        Fmt::F16,
                        qc[t * SD..(t + 1) * SD].iter().copied(),
                        s0.iter().copied(),
                    ) as f32
                })
                .collect();
            let y: Vec<f32> = (0..n)
                .map(|t| b[t0 + t] as f32 * (v[(t0 + t) * SD + r] as f32 - lg[t].exp() * xk[t]))
                .collect();
            // D = T·Y: the stored f16 T against Y as an f16 operand
            let d: Vec<f32> = (0..n)
                .map(|t| {
                    dot(
                        Fmt::F16,
                        tt[t * n..(t + 1) * n].iter().copied(),
                        y.iter().map(|&x| x as f64),
                    ) as f32
                })
                .collect();
            // o = exp(gamma) QS + P·D, over the f16-stored P and D as an f16 operand
            for t in 0..n {
                let pd = dot(
                    Fmt::F16,
                    pp[t * n..(t + 1) * n].iter().copied(),
                    d.iter().map(|&x| x as f64),
                );
                o[(t0 + t) * SD + r] = w(lg[t].exp() * xq[t] + pd as f32) / (SD as f64).sqrt();
            }
            // S = exp(gamma_last) S₀ + Kᵀ (exp(gamma_last − gamma) ∘ D): the ratio lands on D, f16 operands
            for i in 0..SD {
                let wd: Vec<f64> = (0..n).map(|t| w(ratio(n - 1, t) * d[t])).collect();
                let col: Vec<f64> = (0..n).map(|t| kc[t * SD + i]).collect();
                s[r * SD + i] = w(lg[n - 1].exp() * s0[i] as f32
                    + dot(Fmt::F16, wd.iter().copied(), col.iter().copied()) as f32);
            }
        }
        t0 += n;
    }
    o
}

fn rel(a: &[f64], b: &[f64]) -> f64 {
    let (mut d, mut n) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        d += (x - y) * (x - y);
        n += y * y;
    }
    (d / n.max(1e-300)).sqrt()
}

#[test]
#[ignore = "a probe: a minute of CPU, prints only"]
fn chunked_against_sequential() {
    let Ok(w) = model::Weights::open(gguf::locate::model_path()) else {
        return;
    };
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let Ok(text) = std::fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/workloads/long128k.txt"),
    ) else {
        return;
    };
    let n_tok: usize = std::env::var("GDN_TOKENS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(768);
    let head: String = text.chars().take(8 * n_tok).collect();
    let toks: Vec<u32> = tok.encode(&head, false).into_iter().take(n_tok).collect();
    let last: usize = std::env::var("GDN_LAST")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(6);
    // GDN_STRONGEST=1 selects the strongest aligned 16-token decay in each
    // layer and replays its head from the start through that window.
    let strongest = std::env::var("GDN_STRONGEST").is_ok_and(|v| v == "1");
    let mut tr = Trace::all();
    // (the filter takes the names with their layer)
    tr.only = (0..=last)
        .flat_map(|il| {
            [
                "q_conv_predelta",
                "k_conv_predelta",
                "v_conv_predelta",
                "beta_sigmoid",
                "gate",
                "state_predelta",
            ]
            .map(|n| format!("{n}-{il}"))
        })
        .collect();
    tr.last_layer = Some(last);
    let r = Reference::new(
        &w,
        Opts {
            act: Act::F32,
            kv: KvFmt::F16,
        },
    );
    r.forward(&mut State::new(&w), &toks, Logits::Last, &mut tr);
    let (hk, hv) = (w.cfg.ssm_groups, w.cfg.ssm_dt_rank);
    println!(
        "{} tokens; relative L2 error against the sequential rule in f64, worst of the value heads looked at (outputs / final state)",
        toks.len()
    );
    println!(
        "{:>5} {:>21} | {:>3} {:>21} {:>21} {:>21} {:>21}",
        "layer",
        "sequential f32",
        "C",
        "chunked f64",
        "chunked f32",
        "chunked, f16 operands",
        "prep, f16 T / P"
    );
    for il in 0..=last {
        let get = |n: &str| {
            tr.map
                .get(&format!("{n}-{il}#0"))
                .map(|v| v.iter().map(|&x| x as f64).collect::<Vec<f64>>())
        };
        let (Some(q), Some(k), Some(v), Some(beta), Some(gate), Some(s0)) = (
            get("q_conv_predelta"),
            get("k_conv_predelta"),
            get("v_conv_predelta"),
            get("beta_sigmoid"),
            get("gate"),
            get("state_predelta"),
        ) else {
            continue; // an attention layer
        };
        let mut t_n = toks.len();
        let mut heads = vec![0usize, 5, 17, 31];
        if strongest {
            let (sum, head, end) = (0..hv)
                .flat_map(|j| (16..=t_n).step_by(16).map(move |end| (j, end)))
                .map(|(j, end)| {
                    let sum: f64 = (end - 16..end).map(|t| gate[t * hv + j]).sum();
                    (sum, j, end)
                })
                .min_by(|a, b| a.0.total_cmp(&b.0))
                .unwrap();
            println!(
                "layer {il}, head {head}, tokens {}..{end}, log decay {sum:.3}",
                end - 16
            );
            t_n = end;
            heads = vec![head];
        }
        let mut seq32 = (0f64, 0f64);
        let mut rows: Vec<(usize, [(f64, f64); 4])> = [16usize, 32, 64]
            .iter()
            .map(|&c| (c, [(0.0, 0.0); 4]))
            .collect();
        for &j in &heads {
            let h = j % hk;
            let col = |x: &[f64], width: usize, at: usize| -> Vec<f64> {
                (0..t_n)
                    .flat_map(|t| x[t * width + at * SD..t * width + (at + 1) * SD].to_vec())
                    .collect()
            };
            let (kj, qj, vj) = (
                col(&k, hk * SD, h),
                col(&q, hk * SD, h),
                col(&v, hv * SD, j),
            );
            let logs: Vec<f64> = (0..t_n).map(|t| gate[t * hv + j]).collect();
            let aj: Vec<f64> = logs.iter().map(|x| x.exp()).collect();
            let bj: Vec<f64> = (0..t_n).map(|t| beta[t * hv + j]).collect();
            let s_init = &s0[j * SD * SD..(j + 1) * SD * SD];
            let mut st = s_init.to_vec();
            let truth = sequential(Fmt::F64, &mut st, &kj, &qj, &vj, &aj, &bj);
            let truth_s = st;
            if strongest {
                let mut st = s_init.to_vec();
                let o = chunked_prep(16, &mut st, &kj, &qj, &vj, &logs, &bj);
                let start = (t_n - 16) * SD;
                let eo = rel(&o[start..], &truth[start..]);
                let es = rel(&st, &truth_s);
                println!("prep window outputs {eo:.3e}, final state {es:.3e}");
                assert!(eo < 5e-3 && es < 5e-3);
                continue;
            }
            let mut st = s_init.to_vec();
            let o = sequential(Fmt::F32, &mut st, &kj, &qj, &vj, &aj, &bj);
            seq32 = (
                seq32.0.max(rel(&o, &truth)),
                seq32.1.max(rel(&st, &truth_s)),
            );
            for (cs, res) in rows.iter_mut() {
                for (fi, f) in [Fmt::F64, Fmt::F32, Fmt::F16].into_iter().enumerate() {
                    let mut st = s_init.to_vec();
                    let o = chunked(f, *cs, &mut st, &kj, &qj, &vj, &aj, &bj);
                    res[fi] = (
                        res[fi].0.max(rel(&o, &truth)),
                        res[fi].1.max(rel(&st, &truth_s)),
                    );
                }
                let mut st = s_init.to_vec();
                let o = chunked_prep(*cs, &mut st, &kj, &qj, &vj, &logs, &bj);
                res[3] = (
                    res[3].0.max(rel(&o, &truth)),
                    res[3].1.max(rel(&st, &truth_s)),
                );
            }
        }
        if strongest {
            continue;
        }
        for (i, (cs, res)) in rows.iter().enumerate() {
            let p = |x: (f64, f64)| format!("{:.2e} / {:.2e}", x.0, x.1);
            println!(
                "{:>5} {:>21} | {cs:>3} {:>21} {:>21} {:>21} {:>21}",
                if i == 0 {
                    il.to_string()
                } else {
                    String::new()
                },
                if i == 0 { p(seq32) } else { String::new() },
                p(res[0]),
                p(res[1]),
                p(res[2]),
                p(res[3])
            );
        }
    }
}

/// How far the state decays inside a chunk of 64 tokens (Σ of the log decays, per layer over all value
/// heads and windows): decides which scalings of the chunked form stay inside f16's range.
#[test]
#[ignore = "a probe, prints only"]
fn decay_per_chunk() {
    let Ok(w) = model::Weights::open(gguf::locate::model_path()) else {
        return;
    };
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let Ok(text) = std::fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/workloads/long128k.txt"),
    ) else {
        return;
    };
    let n_tok: usize = std::env::var("GDN_TOKENS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(768);
    let head: String = text.chars().take(8 * n_tok).collect();
    let toks: Vec<u32> = tok.encode(&head, false).into_iter().take(n_tok).collect();
    let last: usize = std::env::var("GDN_LAST")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(39);
    let mut tr = Trace::all();
    tr.only = (0..=last).map(|il| format!("gate-{il}")).collect();
    tr.last_layer = Some(last);
    let r = Reference::new(
        &w,
        Opts {
            act: Act::F32,
            kv: KvFmt::F16,
        },
    );
    r.forward(&mut State::new(&w), &toks, Logits::Last, &mut tr);
    let hv = w.cfg.ssm_dt_rank;
    println!(
        "{} tokens; Σ log decay over windows of 64 tokens (0 = no decay): per layer the strongest window, the median, and exp of the strongest",
        toks.len()
    );
    let mut worst = 0f64;
    for il in 0..=last {
        let Some(gate) = tr.map.get(&format!("gate-{il}#0")) else {
            continue;
        };
        let t_n = gate.len() / hv;
        let mut sums: Vec<f64> = Vec::new();
        for j in 0..hv {
            for c in 0..t_n / 64 {
                sums.push((0..64).map(|t| gate[(c * 64 + t) * hv + j] as f64).sum());
            }
        }
        sums.sort_by(f64::total_cmp);
        worst = worst.min(sums[0]);
        println!(
            "layer {il:>2}: strongest {:>8.2}  median {:>7.2}  → A_64 = {:.1e}",
            sums[0],
            sums[sums.len() / 2],
            sums[0].exp()
        );
    }
    println!(
        "strongest over all layers: Σ = {worst:.2}, A_64 = {:.1e}",
        worst.exp()
    );
}
