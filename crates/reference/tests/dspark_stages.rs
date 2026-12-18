//! Stage-by-stage bisection of the DSpark block forward against the llama.cpp graph dump.
//! `cargo test -p reference --release --test dspark_stages -- --ignored --nocapture`
//!
//! Recomputes layer 0 (and the input embeddings) with the reference's own primitives and compares
//! every intermediate against the dumped graph tensor of the same name, so the first diverging
//! operation names itself. Run `tools/tensor-dump/dspark-dump` first (see `dspark_parity.rs`).

use model::minicpm::MiniWeights;
use reference::dspark::{Dspark, DsparkState, DsparkWeights, BLOCK, HEAD, N_KV, N_Q, R};
use reference::ops;

/// TDMP dump: returns the full ne array and the flat f32 data (index = i0 + ne0·(i1 + ne1·i2)).
fn read_dump(p: &std::path::Path) -> ([i64; 4], Vec<f32>) {
    let b = std::fs::read(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
    let hdr = u32::from_le_bytes(b[0..4].try_into().unwrap());
    assert_eq!(hdr, 0x504d4454, "not a TDMP file: {:?}", p);
    let ne: [i64; 4] = unsafe { *(b[16..48].as_ptr().cast::<[i64; 4]>()) };
    let data: Vec<f32> = b[48..]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let n: usize = ne[0] as usize * ne[1] as usize * ne[2].max(1) as usize;
    assert_eq!(data.len(), n, "{}: {} floats vs ne {:?}", p.display(), data.len(), ne);
    (ne, data)
}

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let mut num = 0f64;
    let mut den = 0f64;
    for (i, j) in a.iter().zip(b) {
        let d = (*i as f64) - (*j as f64);
        num += d * d;
        den += (*j as f64) * (*j as f64);
    }
    num.sqrt() / (den.sqrt() + 1e-12)
}

fn path(name: &str) -> std::path::PathBuf {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    root.join(name)
}

#[test]
#[ignore = "needs the GGUFs and the dspark-dump oracle"]
fn dspark_stage_diff() {
    let dump = path("/tmp/dspark-dump/r0");
    assert!(dump.join("block/l_out-0#0.bin").exists(), "run dspark-dump first");
    let tgt = MiniWeights::open(&path("MiniCPM-V-4_7-35B-A3B-IQ4_XS.gguf")).unwrap();
    let dw = DsparkWeights::open(&path("dspark-MiniCPM-V-4_7-35B-A3B-Q8_0.gguf")).unwrap();
    let d = Dspark { w: &dw };
    let w = d.w;

    let (fne, feats) = read_dump(&dump.join("feats.bin"));
    let (nf, nl) = (fne[0] as usize, fne[1] as usize);
    assert_eq!(nf, 5 * 2048);
    let mut st = DsparkState::default();
    for i in 0..nl {
        d.inject(&mut st, &feats[i * nf..(i + 1) * nf], i as u64);
    }
    let mm = |v: &model::View, x: &[f32]| ops::matmul(&w.model, v, x, ops::Act::F32);
    let anchor = 11751u32; // the dump's id_last (path.txt slot 0 of the previous round matches)
    let pos0 = nl as u64;

    // ---- input embeddings: anchor + 14 masks ----
    let emb = tgt.token_embd.dequant_rows(&tgt.model, anchor as u64, 1);
    let mask = tgt.token_embd.dequant_rows(&tgt.model, w.mask as u64, 1);
    let mut x: Vec<Vec<f32>> = vec![mask; BLOCK];
    x[0] = emb;
    let mut flat = vec![0f32; BLOCK * 2048];
    for c in 0..BLOCK {
        flat[c * 2048..(c + 1) * 2048].copy_from_slice(&x[c]);
    }
    let (ne, theirs) = read_dump(&dump.join("block/inp_noise_embd#0.bin"));
    assert_eq!((ne[0], ne[1]), (2048, 15));
    // dump layout: r + 2048·c
    let mut t = vec![0f32; BLOCK * 2048];
    for c in 0..BLOCK {
        for r in 0..2048 {
            t[c * 2048 + r] = theirs[r + 2048 * c];
        }
    }
    eprintln!("inp_noise_embd: rel-L2 {:.6}", rel_l2(&t, &flat));

    // ---- layer 0, stage by stage ----
    let l = &w.layers[0];
    let kv = &st.kv[0];
    let ctx = kv.len();
    let an = l.an.dequant(&w.model);
    let qn = l.qn.dequant(&w.model);
    let kn = l.kn.dequant(&w.model);
    let rcs: Vec<Vec<(f32, f32)>> = (0..BLOCK as u64)
        .map(|i| ops::rope_cache((pos0 + i) as f32, w.rope_dim, w.rope_base))
        .collect();

    let mut xn_all = vec![0f32; BLOCK * 2048];
    let mut q_pre_all = vec![0f32; BLOCK * N_Q * HEAD];
    let mut k_pre_all = vec![0f32; BLOCK * N_KV * HEAD];
    let mut q_all = vec![0f32; BLOCK * N_Q * HEAD];
    let mut k_all = vec![0f32; BLOCK * N_KV * HEAD];
    let mut v_all = vec![0f32; BLOCK * N_KV * HEAD];
    for i in 0..BLOCK {
        let xn = ops::rms_norm(&x[i], Some(&an), w.eps);
        xn_all[i * 2048..(i + 1) * 2048].copy_from_slice(&xn);
        let q = mm(&l.q, &xn);
        let k = mm(&l.k, &xn);
        let v = mm(&l.v, &xn);
        for h in 0..N_Q {
            let r = ops::rms_norm(&q[h * HEAD..(h + 1) * HEAD], Some(&qn), w.eps);
            q_pre_all[i * N_Q * HEAD + h * HEAD..i * N_Q * HEAD + (h + 1) * HEAD].copy_from_slice(&r);
        }
        for h in 0..N_KV {
            let r = ops::rms_norm(&k[h * HEAD..(h + 1) * HEAD], Some(&kn), w.eps);
            k_pre_all[i * N_KV * HEAD + h * HEAD..i * N_KV * HEAD + (h + 1) * HEAD].copy_from_slice(&r);
        }
        for h in 0..N_Q {
            let mut r = q_pre_all[i * N_Q * HEAD + h * HEAD..i * N_Q * HEAD + (h + 1) * HEAD].to_vec();
            ops::rope_apply(&mut r, &rcs[i]);
            q_all[i * N_Q * HEAD + h * HEAD..i * N_Q * HEAD + (h + 1) * HEAD].copy_from_slice(&r);
        }
        for h in 0..N_KV {
            let mut r = k_pre_all[i * N_KV * HEAD + h * HEAD..i * N_KV * HEAD + (h + 1) * HEAD].to_vec();
            ops::rope_apply(&mut r, &rcs[i]);
            k_all[i * N_KV * HEAD + h * HEAD..i * N_KV * HEAD + (h + 1) * HEAD].copy_from_slice(&r);
            v_all[i * N_KV * HEAD + h * HEAD..i * N_KV * HEAD + (h + 1) * HEAD]
                .copy_from_slice(&v[h * HEAD..(h + 1) * HEAD]);
        }
    }

    // attention (same math as propose_trace: ctx cells then block cells, non-causal in block)
    let scale = 1.0 / (HEAD as f32).sqrt();
    let mut attn_out = vec![0f32; BLOCK * N_Q * HEAD];
    for i in 0..BLOCK {
        for h in 0..N_Q {
            let hk = h / (N_Q / N_KV);
            let q = &q_all[i * N_Q * HEAD + h * HEAD..i * N_Q * HEAD + (h + 1) * HEAD];
            let mut scores = Vec::with_capacity(ctx + BLOCK);
            for p in 0..ctx {
                let kk = &kv[p];
                scores.push(ops::dot(q, &kk[hk * HEAD..(hk + 1) * HEAD]) * scale);
            }
            for j in 0..BLOCK {
                let kk = &k_all[j * N_KV * HEAD + hk * HEAD..j * N_KV * HEAD + (hk + 1) * HEAD];
                scores.push(ops::dot(q, kk) * scale);
            }
            let mx = scores.iter().cloned().fold(f32::MIN, f32::max);
            let mut sum = 0f32;
            for s in scores.iter_mut() {
                *s = (*s - mx).exp();
                sum += *s;
            }
            let inv = 1.0 / sum;
            let mut acc = [0f32; HEAD];
            for (j, p) in scores.iter().enumerate() {
                let p = p * inv;
                let v = if j < ctx {
                    &kv[j][N_KV * HEAD + hk * HEAD..N_KV * HEAD + (hk + 1) * HEAD]
                } else {
                    let b = j - ctx;
                    &v_all[b * N_KV * HEAD + hk * HEAD..b * N_KV * HEAD + (hk + 1) * HEAD]
                };
                for (a, &vi) in acc.iter_mut().zip(v) {
                    *a += p * vi;
                }
            }
            attn_out[i * N_Q * HEAD + h * HEAD..i * N_Q * HEAD + (h + 1) * HEAD].copy_from_slice(&acc);
        }
    }
    let mut o_all = vec![0f32; BLOCK * 2048];
    for i in 0..BLOCK {
        let o = mm(&l.o, &attn_out[i * 2048..(i + 1) * 2048]);
        o_all[i * 2048..(i + 1) * 2048].copy_from_slice(&o);
    }
    let mut ffn_inp = vec![0f32; BLOCK * 2048];
    for i in 0..BLOCK {
        for (xi, &oi) in x[i].iter_mut().zip(&o_all[i * 2048..(i + 1) * 2048]) {
            *xi += oi;
        }
        ffn_inp[i * 2048..(i + 1) * 2048].copy_from_slice(&x[i]);
    }
    let fnorm = l.fnorm.dequant(&w.model);
    let mut fn_all = vec![0f32; BLOCK * 2048];
    let mut gate_all = vec![0f32; BLOCK * 6144];
    let mut up_all = vec![0f32; BLOCK * 6144];
    let mut sw_all = vec![0f32; BLOCK * 6144];
    let mut ffn_out = vec![0f32; BLOCK * 2048];
    for i in 0..BLOCK {
        let fn_ = ops::rms_norm(&ffn_inp[i * 2048..(i + 1) * 2048], Some(&fnorm), w.eps);
        fn_all[i * 2048..(i + 1) * 2048].copy_from_slice(&fn_);
        let g = mm(&l.gate, &fn_);
        let u = mm(&l.up, &fn_);
        for j in 0..6144 {
            gate_all[i * 6144 + j] = g[j];
            up_all[i * 6144 + j] = u[j];
            sw_all[i * 6144 + j] = ops::silu(g[j]) * u[j];
        }
        let gi: Vec<f32> = (0..6144).map(|j| ops::silu(g[j]) * u[j]).collect();
        let dn = mm(&l.down, &gi);
        ffn_out[i * 2048..(i + 1) * 2048].copy_from_slice(&dn);
    }
    let mut l_out = vec![0f32; BLOCK * 2048];
    for i in 0..BLOCK {
        for r in 0..2048 {
            l_out[i * 2048 + r] = ffn_out[i * 2048 + r] + ffn_inp[i * 2048 + r];
        }
    }

    // ---- comparisons (dump layout: i0 + ne0·(i1 + ne1·i2); mine: [c][row]) ----
    fn cmp(name: &str, dump: &[i64; 4], theirs: &[f32], mine: &[f32], ne0: usize, ne1: usize, cols: usize) {
        let _ = (dump, ne0, ne1, cols);
        let mut t = vec![0f32; theirs.len()];
        for c in 0..cols {
            for r in 0..ne0 {
                t[c * ne0 + r] = theirs[r + ne0 * c];
            }
        }
        eprintln!("{name:>16}: rel-L2 {:.6}", rel_l2(&t, mine));
    }
    let g = |n: &str| {
        let (ne, d) = read_dump(&dump.join(format!("block/{n}-0#0.bin")));
        (ne, d)
    };
    cmp("noise_norm", &g("noise_norm").0, &g("noise_norm").1, &xn_all, 2048, 15, BLOCK);
    // Qcur/Kcur are 3-D [256, heads, 15]: flat r + 256·(h + heads·c) — the same layout as mine
    let direct = |name: &str, theirs: &[f32], mine: &[f32]| {
        assert_eq!(theirs.len(), mine.len(), "{name}: length");
        eprintln!("{name:>16}: rel-L2 {:.6}", rel_l2(theirs, mine));
    };
    // the dumped "Qcur"/"Kcur" are POST-rope (cb after build_rope). build_norm's own "norm" cbs
    // fire BEFORE the weight multiply (llama-graph.cpp), so norm#1/#2 are unweighted rms outputs —
    // not directly comparable; the post-rope Qcur/Kcur are the meaningful q/k gate.
    direct("Qcur(rope)", &g("Qcur").1, &q_all);
    direct("Kcur(rope)", &g("Kcur").1, &k_all);
    let (ne_ko, ko) = g("kqv_out");
    eprintln!("kqv_out ne: {:?}", ne_ko);
    cmp("ffn_inp", &g("ffn_inp").0, &g("ffn_inp").1, &ffn_inp, 2048, 15, BLOCK);
    cmp("ffn_norm", &g("ffn_norm").0, &g("ffn_norm").1, &fn_all, 2048, 15, BLOCK);
    cmp("ffn_gate", &g("ffn_gate").0, &g("ffn_gate").1, &gate_all, 6144, 15, BLOCK);
    cmp("ffn_up", &g("ffn_up").0, &g("ffn_up").1, &up_all, 6144, 15, BLOCK);
    cmp("ffn_swiglu", &g("ffn_swiglu").0, &g("ffn_swiglu").1, &sw_all, 6144, 15, BLOCK);
    cmp("ffn_out", &g("ffn_out").0, &g("ffn_out").1, &ffn_out, 2048, 15, BLOCK);
    cmp("l_out", &g("l_out").0, &g("l_out").1, &l_out, 2048, 15, BLOCK);
    let _ = R;
}