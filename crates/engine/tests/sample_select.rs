//! TODO H3: the sampler's selection forms (`sample_topk_sel`, `sample_pick_sel`; `sample_top64` in
//! `kernels/inc/sample.glsl`) against the bitonic sorts they replace — the same 64 keys in the same
//! places, so the same sample.
//!
//! `select_model` (host): the selection's steps on the CPU against a full sort, on inputs that stress
//! its two bounds (64 bucket maxima, at most 1024 candidates). `select_equals_sort` (card): both
//! forms in one process on logits of many shapes and several parameter sets — candidate buffers and
//! sampler outputs byte for byte — then the GPU time of the sampler at 1–4 columns in either form.
//! `cargo test -p engine --release --test sample_select -- --ignored --nocapture`

use engine::sample::{N_VOCAB, SampleOut, SampleParams, Sampler, cand_bytes};
use gpu::{Gpu, Heap, Staging};

/// `sample_top64` step by step: thread `t` of 1024 holds keys `t + 1024 i`.
fn top64_model(keys: &[u64; 4096]) -> ([u64; 64], usize) {
    let tmax: Vec<u64> = (0..1024)
        .map(|t| (0..4).map(|i| keys[t + 1024 * i]).max().unwrap())
        .collect();
    let bmax: Vec<u64> = (0..256)
        .map(|b| (0..4).map(|i| tmax[b + 256 * i]).max().unwrap())
        .collect();
    let mut th = 0u64;
    for &b in &bmax {
        if bmax.iter().filter(|&&o| o > b).count() == 63 {
            th = b;
        }
    }
    let cand: Vec<u64> = (keys.iter().copied())
        .filter(|&k| k != 0 && k >= th)
        .collect();
    assert!(cand.len() <= 1024, "{} candidates", cand.len());
    let mut top = [0u64; 64];
    for &c in &cand {
        let above = cand.iter().filter(|&&o| o > c).count();
        if above < 64 {
            assert_eq!(top[above], 0, "a place written twice");
            top[above] = c;
        }
    }
    (top, cand.len())
}

fn rng(seed: &mut u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed
}

#[test]
fn select_model() {
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    // a key as the kernels build it: a value in the high word, ~index in the low word (unique)
    let key = |v: u32, i: usize| ((v as u64) << 32) | (!(i as u32)) as u64;
    let mut cases: Vec<(String, [u64; 4096])> = Vec::new();
    let mut k = [0u64; 4096];
    for (i, e) in k.iter_mut().enumerate() {
        *e = key(1 + (rng(&mut seed) >> 40) as u32, i);
    }
    cases.push(("random".into(), k));
    for (i, e) in k.iter_mut().enumerate() {
        *e = key(1 + i as u32, i);
    }
    cases.push(("ascending".into(), k));
    for (i, e) in k.iter_mut().enumerate() {
        *e = key(5000 - i as u32, i);
    }
    cases.push(("descending".into(), k));
    for (i, e) in k.iter_mut().enumerate() {
        *e = key(7, i);
    }
    cases.push(("all equal".into(), k));
    // 61 sorted runs of 64, as stage 2 reads them
    for (i, e) in k.iter_mut().enumerate() {
        *e = if i < 61 * 64 {
            key(100_000 - 1000 * (i % 64) as u32 + (i / 64) as u32 * 7, i)
        } else {
            0
        };
    }
    cases.push(("sorted runs".into(), k));
    // the largest keys packed into as few buckets as possible (threads b, b + 256, …: indices ≡ b mod 256)
    for (i, e) in k.iter_mut().enumerate() {
        *e = key(
            if i % 256 < 64 {
                1_000_000 + i as u32
            } else {
                1 + i as u32
            },
            i,
        );
    }
    cases.push(("64 full buckets on top".into(), k));
    for n in [0usize, 1, 5, 63, 64, 65, 200, 1008, 1024, 1025] {
        // n non-empty keys, spread or packed
        for packed in [false, true] {
            let mut k = [0u64; 4096];
            for j in 0..n {
                let i = if packed { j } else { (j * 2731) % 4096 };
                k[i] = key(1 + (rng(&mut seed) >> 44) as u32, i);
            }
            cases.push((format!("{n} keys, packed {packed}"), k));
        }
    }
    let mut most = 0;
    for (name, k) in &cases {
        let mut want = k.to_vec();
        want.sort_unstable_by(|a, b| b.cmp(a));
        let (top, n) = top64_model(k);
        assert_eq!(&top[..], &want[..64], "{name}");
        most = most.max(n);
    }
    println!("{} cases, at most {most} candidates", cases.len());
}

#[test]
#[ignore = "needs the GPU"]
fn select_equals_sort() {
    let g = Gpu::new().unwrap();
    let forms = [
        Sampler::with_select(&g, false).unwrap(),
        Sampler::with_select(&g, true).unwrap(),
    ];
    let nv = N_VOCAB as usize;
    const COLS: usize = 4;
    let prm_bytes = std::mem::size_of::<SampleParams>() as u64;
    let mut ar = g.arena(Heap::Bar, 8 << 20).unwrap();
    let logits = ar.alloc((COLS * nv * 4) as u64).unwrap().addr;
    let cand = ar.alloc(COLS as u64 * cand_bytes(N_VOCAB)).unwrap().addr;
    let prm = ar.alloc(COLS as u64 * prm_bytes).unwrap().addr;
    let out = ar.alloc(COLS as u64 * SampleOut::BYTES).unwrap().addr;
    let base = ar.buffer.addr;
    let mut st = Staging::new(&g, 2 << 20).unwrap();
    let mut seed = 0x1234_5678_9abc_def1u64;
    let uni = |s: &mut u64| (rng(s) >> 40) as f32 / (1u64 << 24) as f32;
    // logits of many shapes
    let mut cases: Vec<(&str, Vec<f32>)> = Vec::new();
    cases.push((
        "noise",
        (0..nv).map(|_| 12.0 * uni(&mut seed) - 6.0).collect(),
    ));
    cases.push((
        "peaked",
        (0..nv)
            .map(|_| {
                let u = uni(&mut seed);
                if u > 0.9997 {
                    20.0 + 5.0 * uni(&mut seed)
                } else {
                    4.0 * u
                }
            })
            .collect(),
    ));
    cases.push(("ascending", (0..nv).map(|i| i as f32 * 1e-4).collect()));
    cases.push(("descending", (0..nv).map(|i| -(i as f32) * 1e-4).collect()));
    cases.push(("all equal", vec![1.5; nv]));
    cases.push((
        "ties in blocks",
        (0..nv).map(|i| ((i / 37) % 11) as f32).collect(),
    ));
    cases.push((
        "mostly -inf",
        (0..nv)
            .map(|i| {
                if i % 5003 == 7 {
                    i as f32 * 1e-5
                } else {
                    f32::NEG_INFINITY
                }
            })
            .collect(),
    ));
    cases.push((
        "NaN but 10",
        (0..nv)
            .map(|i| {
                if i % 24_001 == 3 {
                    1.0 + i as f32 * 1e-6
                } else {
                    f32::NAN
                }
            })
            .collect(),
    ));
    cases.push((
        "NaN sprinkled, one slice on top",
        (0..nv)
            .map(|i| {
                if i % 13 == 0 {
                    f32::NAN
                } else if (40_960..45_056).contains(&i) {
                    30.0 + (i % 977) as f32 * 1e-3
                } else {
                    uni(&mut seed)
                }
            })
            .collect(),
    ));
    let mut hist = [0u32; 64];
    for (i, h) in hist.iter_mut().enumerate() {
        *h = (40_960 + 61 * (i as u32 % 23)) % N_VOCAB;
    }
    let params = [
        SampleParams::bench(),
        SampleParams::greedy(),
        SampleParams {
            temp: 0.7,
            top_k: 64,
            top_p: 1.0,
            ..SampleParams::bench()
        },
        SampleParams {
            top_k: 0,
            top_p: 0.999,
            min_p: 0.01,
            ..SampleParams::bench()
        },
        SampleParams {
            repeat: 1.3,
            freq: 0.2,
            present: 0.1,
            n_hist: 64,
            hist,
            ..SampleParams::bench()
        },
    ];
    let mut checked = 0;
    for (name, l) in &cases {
        for (pi, p) in params.iter().enumerate() {
            for draw in [0.0, 0.37, 0.93, 0.999_999] {
                let p = SampleParams { rnd: draw, ..*p };
                let mut got: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
                for smp in &forms {
                    // the penalties change the logits in place: upload them for every run
                    st.upload(&g, &ar.buffer, logits - base, unsafe {
                        std::slice::from_raw_parts(l.as_ptr() as *const u8, nv * 4)
                    })
                    .unwrap();
                    st.upload(&g, &ar.buffer, prm - base, p.as_bytes()).unwrap();
                    st.flush(&g).unwrap();
                    let mut rec = g.record(false).unwrap();
                    rec.fill(&ar.buffer, cand - base, cand_bytes(N_VOCAB), 0xa5a5_a5a5);
                    rec.fill(&ar.buffer, out - base, SampleOut::BYTES, 0);
                    rec.barrier();
                    smp.record(&mut rec, logits, N_VOCAB, cand, prm, out, p.penalties_on());
                    rec.barrier_host();
                    g.run(&rec.finish().unwrap()).unwrap();
                    let mut c = vec![0u8; cand_bytes(N_VOCAB) as usize];
                    g.download(&ar.buffer, cand - base, &mut c).unwrap();
                    let mut o = vec![0u8; SampleOut::BYTES as usize];
                    g.download(&ar.buffer, out - base, &mut o).unwrap();
                    got.push((c, o));
                }
                assert!(
                    got[0].0 == got[1].0,
                    "{name}, parameters {pi}, draw {draw}: stage-1 candidates differ"
                );
                assert!(
                    got[0].1 == got[1].1,
                    "{name}, parameters {pi}, draw {draw}: sampler output differs: {:?} against {:?}",
                    SampleOut::from_bytes(&got[0].1).token,
                    SampleOut::from_bytes(&got[1].1).token
                );
                checked += 1;
            }
        }
    }
    println!(
        "selection = sort on {checked} cases ({} logit shapes × {} parameter sets × 4 draws): candidates and outputs byte for byte",
        cases.len(),
        params.len()
    );

    // GPU time of the sampler (stage 1 + stage 2, no penalties) at 1–4 columns, each form in turn
    let noise = &cases[0].1;
    for c in 0..COLS {
        st.upload(
            &g,
            &ar.buffer,
            logits - base + (c * nv * 4) as u64,
            unsafe { std::slice::from_raw_parts(noise.as_ptr() as *const u8, nv * 4) },
        )
        .unwrap();
        st.upload(
            &g,
            &ar.buffer,
            prm - base + c as u64 * prm_bytes,
            SampleParams {
                rnd: 0.37,
                ..SampleParams::bench()
            }
            .as_bytes(),
        )
        .unwrap();
    }
    st.flush(&g).unwrap();
    for pass in 0..3 {
        for (fi, smp) in forms.iter().enumerate() {
            let mut line = format!("pass {pass} {:<9}", ["sort", "selection"][fi]);
            for cols in 1..=COLS as u32 {
                let mut span = g.record_span().unwrap();
                smp.record_cols(
                    &mut span,
                    logits,
                    N_VOCAB,
                    cand,
                    prm,
                    prm_bytes,
                    out,
                    SampleOut::BYTES,
                    cols,
                );
                let c = span.finish().unwrap();
                let mut v: Vec<f64> = (0..41)
                    .map(|_| g.run(&c).unwrap().unwrap().total_us)
                    .collect();
                v.sort_by(f64::total_cmp);
                line += &format!("  {cols} col: {:6.1} (median {:6.1})", v[0], v[20]);
            }
            println!("{line}");
        }
    }
    // per stage, one column
    for (fi, smp) in forms.iter().enumerate() {
        let mut rec = g.record(true).unwrap();
        smp.record(&mut rec, logits, N_VOCAB, cand, prm, out, false);
        let c = rec.finish().unwrap();
        let mut runs: Vec<Vec<f64>> = (0..21)
            .map(|_| {
                (g.run(&c).unwrap().unwrap().each.iter())
                    .map(|e| e.1)
                    .collect()
            })
            .collect();
        runs.sort_by(|a, b| a.iter().sum::<f64>().total_cmp(&b.iter().sum::<f64>()));
        println!(
            "{:<9} per dispatch (stage 1, stage 2), median run of 21: {:?}",
            ["sort", "selection"][fi],
            runs[10]
        );
    }
    for smp in forms {
        smp.destroy(&g);
    }
    st.destroy(&g);
    g.free(ar.buffer);
}
