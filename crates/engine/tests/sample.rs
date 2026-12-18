//! Output head + sampler on the GPU (TODO 4.10).
//! 1. head: final mixer + LM head from the oracle's `h_nextn` vs the oracle's logits, per token.
//! 2. sampler on those GPU logits vs `engine::sample::reference` for several parameter sets × 20 seeds,
//!    plus synthetic edge cases (ties, -inf, NaN, penalties on negative logits, top_k 0).
//! 3. timing of head + sampler, replayed.
//!
//! `cargo test -p engine --release --test sample -- --ignored --nocapture`

use engine::hc::{Hc, HcScratch};
use engine::matvec::MatVec;
use engine::sample::{
    HeadW, Mt19937, N_VOCAB, SampleOut, SampleParams, Sampler, cand_bytes, reference,
};
use engine::weights::load;
use gpu::{Gpu, Heap, Staging};
use reference::{Logits, Opts, Reference, State, Trace};

const TOL: f64 = 2e-6;
/// Max |p_gpu − p_ref| per candidate (GPU exp is not correctly rounded).
const PTOL: f32 = 2e-6;
/// A uniform draw this close to a boundary of the cumulative distribution may pick a neighbour.
const MARGIN: f64 = 1e-6;

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let (mut d, mut n) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        d += (*x as f64 - *y as f64).powi(2);
        n += (*y as f64).powi(2);
    }
    (d / n.max(1e-300)).sqrt()
}
fn f32s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}
fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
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

#[derive(Default)]
struct Tally {
    runs: usize,
    exact: usize,
    boundary: usize,
    worst_p: f32,
}

#[test]
#[ignore = "needs the GPU"]
fn head_and_sampler() {
    let mp = gguf::locate::model_path();
    let w = model::Weights::open(&mp).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let ids = tok.encode(
        "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n    if n < 2:",
        true,
    );
    let t_n = ids.len();
    let mut tr = Trace::all();
    let r = Reference::new(&w, Opts::default());
    let o = r.forward(&mut State::new(&w), &ids, Logits::All, &mut tr);
    let h = tr.map.get("h_nextn#0").unwrap();
    let nv = N_VOCAB as usize;
    assert_eq!(o.logits.len(), t_n * nv);
    let eps = w.cfg.rms_eps;

    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &w.model, 1 << 30).unwrap();
    let mv = MatVec::new(&g).unwrap();
    let hc = Hc::new(&g).unwrap();
    let smp = Sampler::new(&g).unwrap();
    let hw = HeadW::from_weights(&dw);
    let mut st = Staging::new(&g, 2 << 20).unwrap();
    let mut ar = g.arena(Heap::Bar, 4 << 20).unwrap();
    let s = HcScratch {
        xn: ar.alloc(HcScratch::BYTES[0]).unwrap().addr,
        li: ar.alloc(HcScratch::BYTES[1]).unwrap().addr,
        lo: ar.alloc(HcScratch::BYTES[2]).unwrap().addr,
        g: ar.alloc(HcScratch::BYTES[3]).unwrap().addr,
    };
    let res = ar.alloc(8192 * 4).unwrap().addr;
    let mixed = ar.alloc(2048 * 4).unwrap().addr;
    let logits = ar.alloc(nv as u64 * 4).unwrap().addr;
    let cand = ar.alloc(cand_bytes(N_VOCAB)).unwrap().addr;
    let prm = ar
        .alloc(std::mem::size_of::<SampleParams>() as u64)
        .unwrap()
        .addr;
    let out = ar.alloc(SampleOut::BYTES).unwrap().addr;
    let base = ar.buffer.addr;
    let off = |a: u64| a - base;

    // 1. head
    let mut rec = g.record(false).unwrap();
    Sampler::record_head(&mut rec, &mv, &hc, &hw, &s, eps, res, mixed, logits);
    rec.barrier_host();
    let head = rec.finish().unwrap();
    let mut gl = Vec::with_capacity(t_n * nv);
    let mut worst = 0f64;
    let mut argmax_same = 0;
    for t in 0..t_n {
        st.upload(
            &g,
            &ar.buffer,
            off(res),
            &bytes(&h[t * 8192..(t + 1) * 8192]),
        )
        .unwrap();
        g.run(&head).unwrap();
        let mut b = vec![0u8; nv * 4];
        g.download(&ar.buffer, off(logits), &mut b).unwrap();
        let l = f32s(&b);
        let want = &o.logits[t * nv..(t + 1) * nv];
        worst = worst.max(rel_l2(&l, want));
        argmax_same += (argmax(&l) == argmax(want)) as usize;
        gl.extend(l);
    }
    println!(
        "head: {t_n} tokens, worst rel-L2 of logits {worst:.1e}, argmax equal {argmax_same}/{t_n}"
    );
    assert!(worst <= TOL);
    assert_eq!(argmax_same, t_n);

    // 2. sampler
    let run_sampler = |penalties: bool| {
        let mut rec = g.record(false).unwrap();
        smp.record(&mut rec, logits, N_VOCAB, cand, prm, out, penalties);
        rec.barrier_host();
        rec.finish().unwrap()
    };
    let (c_plain, c_pen) = (run_sampler(false), run_sampler(true));
    // `fresh`: the logits buffer does not hold `l` yet (penalties modify it in place)
    let check = |l: &[f32], p: &SampleParams, fresh: bool, ty: &mut Tally, st: &mut Staging| {
        let pen = p.penalties_on() && p.n_hist > 0;
        st.upload(&g, &ar.buffer, off(prm), p.as_bytes()).unwrap();
        if pen || fresh {
            st.upload(&g, &ar.buffer, off(logits), &bytes(l)).unwrap();
        }
        g.run(if pen { &c_pen } else { &c_plain }).unwrap();
        let mut b = vec![0u8; SampleOut::BYTES as usize];
        g.download(&ar.buffer, off(out), &mut b).unwrap();
        let go = SampleOut::from_bytes(&b);
        let want = reference(l, p);
        let n = go.n as usize;
        assert_eq!(&go.ids[..n], &want.ids[..], "candidates differ: {p:?}");
        for (a, b) in go.probs[..n].iter().zip(&want.probs) {
            ty.worst_p = ty.worst_p.max((a - b).abs());
        }
        ty.runs += 1;
        if go.token == want.token {
            ty.exact += 1;
        } else {
            assert!(
                want.margin < MARGIN,
                "token {} vs {} with margin {:.1e}: {p:?}",
                go.token,
                want.token,
                want.margin
            );
            ty.boundary += 1;
        }
    };
    let mut hist = [0u32; 64];
    let nh = t_n.min(64);
    hist[..nh].copy_from_slice(&ids[t_n - nh..]);
    let cfgs: Vec<(&str, SampleParams)> = vec![
        ("greedy", SampleParams::greedy()),
        (
            "bench (temp 1, top_k 20, top_p 0.95)",
            SampleParams::bench(),
        ),
        (
            "temp 0.6",
            SampleParams {
                temp: 0.6,
                ..SampleParams::bench()
            },
        ),
        (
            "llama.cpp defaults (temp 0.8, top_k 40, top_p 0.95, min_p 0.05)",
            SampleParams {
                temp: 0.8,
                top_k: 40,
                min_p: 0.05,
                ..SampleParams::bench()
            },
        ),
        (
            "top_k 64, top_p off, temp 1.5",
            SampleParams {
                temp: 1.5,
                top_k: 64,
                top_p: 1.0,
                ..SampleParams::bench()
            },
        ),
        (
            "top_k 0 (= 64), top_p 0.5",
            SampleParams {
                top_k: 0,
                top_p: 0.5,
                ..SampleParams::bench()
            },
        ),
        (
            "penalties (repeat 1.1, freq 0.2, present 1.5) on the prompt",
            SampleParams {
                repeat: 1.1,
                freq: 0.2,
                present: 1.5,
                n_hist: nh as u32,
                hist,
                ..SampleParams::bench()
            },
        ),
    ];
    let mut total = Tally::default();
    for (name, p0) in &cfgs {
        let mut ty = Tally::default();
        for t in 0..t_n {
            let l = &gl[t * nv..(t + 1) * nv];
            for seed in 1..=20u32 {
                let p = SampleParams {
                    rnd: Mt19937::new(seed).uniform(),
                    ..*p0
                };
                check(l, &p, seed == 1, &mut ty, &mut st);
            }
        }
        total.runs += ty.runs;
        total.exact += ty.exact;
        total.boundary += ty.boundary;
        total.worst_p = total.worst_p.max(ty.worst_p);
        println!(
            "  {name}: {} tokens equal, {} at a boundary, worst |Δp| {:.1e}",
            ty.exact, ty.boundary, ty.worst_p
        );
    }

    // synthetic edge cases
    let mut syn: Vec<(String, Vec<f32>, SampleParams)> = Vec::new();
    // all equal: lower ids first, across stage-1 workgroups
    syn.push(("all equal".into(), vec![0.5; nv], SampleParams::bench()));
    // ties placed in different workgroups, -inf and NaN everywhere else
    let mut l = vec![f32::NEG_INFINITY; nv];
    for (i, v) in l.iter_mut().enumerate() {
        if i % 7 == 0 {
            *v = f32::NAN;
        }
    }
    for &i in &[200_000usize, 5, 4096, 100_000, 248_319] {
        l[i] = 2.0;
    }
    l[77_777] = 2.5;
    syn.push((
        "ties across workgroups, -inf, NaN".into(),
        l.clone(),
        SampleParams {
            top_k: 64,
            top_p: 1.0,
            ..SampleParams::bench()
        },
    ));
    // penalties on negative and positive logits with repeats
    let mut rng = Mt19937::new(7);
    let l: Vec<f32> = (0..nv)
        .map(|_| (rng.uniform() as f32 - 0.5) * 8.0)
        .collect();
    let mut top: Vec<u32> = (0..nv as u32).collect();
    top.sort_by(|&a, &b| l[b as usize].total_cmp(&l[a as usize]));
    let mut hp = [0u32; 64];
    for (i, v) in hp.iter_mut().enumerate() {
        *v = top[i % 13];
    }
    hp[63] = top[nv - 1]; // the most negative logit
    syn.push((
        "penalties with repeats".into(),
        l.clone(),
        SampleParams {
            repeat: 1.3,
            freq: 0.4,
            present: 0.7,
            n_hist: 64,
            hist: hp,
            top_k: 30,
            ..SampleParams::bench()
        },
    ));
    for (name, l, p0) in &syn {
        let mut ty = Tally::default();
        for seed in 1..=20u32 {
            let p = SampleParams {
                rnd: Mt19937::new(seed).uniform(),
                ..*p0
            };
            check(l, &p, true, &mut ty, &mut st);
        }
        println!(
            "  synthetic {name}: {} equal, {} at a boundary, worst |Δp| {:.1e}",
            ty.exact, ty.boundary, ty.worst_p
        );
        total.runs += ty.runs;
        total.exact += ty.exact;
        total.boundary += ty.boundary;
        total.worst_p = total.worst_p.max(ty.worst_p);
    }
    println!(
        "sampler: {} draws, {} tokens equal, {} differ at a boundary (margin < {MARGIN:.0e}), worst |Δp| {:.1e}",
        total.runs, total.exact, total.boundary, total.worst_p
    );
    assert!(total.worst_p <= PTOL);

    // 3. timing: head + sampler (bench parameters), replayed, hot
    st.upload(&g, &ar.buffer, off(prm), SampleParams::bench().as_bytes())
        .unwrap();
    for pen in [false, true] {
        let mut rec = g.record(true).unwrap();
        Sampler::record_head(&mut rec, &mv, &hc, &hw, &s, eps, res, mixed, logits);
        rec.barrier();
        smp.record(&mut rec, logits, N_VOCAB, cand, prm, out, pen);
        let c = rec.finish().unwrap();
        let mut tot: Vec<f64> = (0..21)
            .map(|_| g.run(&c).unwrap().unwrap().total_us)
            .collect();
        tot.sort_by(f64::total_cmp);
        let tm = g.run(&c).unwrap().unwrap();
        println!(
            "head + sampler (penalties {pen}): {:.1} us (median of 21); per op: {:?}",
            tot[10], tm.each
        );
    }

    st.destroy(&g);
    smp.destroy(&g);
    hc.destroy(&g);
    mv.destroy(&g);
    g.free(ar.buffer);
    dw.free(&g);
}
