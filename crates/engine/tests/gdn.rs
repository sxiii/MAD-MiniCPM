//! GDN layer on the GPU vs the CPU oracle (`reference`, Act::F32), all 30 recurrent layers.
//! Each layer runs token by token from an empty state with the oracle's traced input (`hc_mixed-N#0`),
//! so tokens after the first exercise a non-zero state and conv window carried on the device.
//! `cargo test -p engine --release --test gdn -- --ignored --nocapture`

use engine::gdn::{GdnKernels, GdnScratch, GdnState, GdnW};
use engine::matvec::MatVec;
use engine::weights::load;
use gpu::{Gpu, Heap, Staging};
use reference::{Logits, Opts, Reference, State, Trace};

/// rel-L2 tolerance per tensor (f32 GPU math vs the f32/f64 oracle).
const TOL: f64 = 2e-6;

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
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

#[test]
#[ignore = "needs the GPU"]
fn gdn_vs_reference() {
    let mp = gguf::locate::model_path();
    let w = model::Weights::open(&mp).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let ids = tok.encode(
        "The gated delta net keeps a matrix state per head and updates it for every token it reads.",
        true,
    );
    let t_n = ids.len();
    let mut tr = Trace::all();
    let r = Reference::new(&w, Opts::default());
    r.forward(&mut State::new(&w), &ids, Logits::None, &mut tr);
    let get = |k: &str| tr.map.get(k).unwrap_or_else(|| panic!("trace {k} missing"));
    let eps = w.cfg.rms_eps;

    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &w.model, 1 << 30).unwrap();
    let mv = MatVec::new(&g).unwrap();
    let gk = GdnKernels::new(&g).unwrap();
    let mut st = Staging::new(&g, 1 << 22).unwrap();
    let mut ar = g.arena(Heap::Bar, 8 << 20).unwrap();
    let s = GdnScratch {
        qkvz: ar.alloc(GdnScratch::BYTES[0]).unwrap().addr,
        ba: ar.alloc(GdnScratch::BYTES[1]).unwrap().addr,
        qkv: ar.alloc(GdnScratch::BYTES[2]).unwrap().addr,
        o: ar.alloc(GdnScratch::BYTES[3]).unwrap().addr,
        y: ar.alloc(GdnScratch::BYTES[4]).unwrap().addr,
    };
    let state = ar.alloc(GdnState::BYTES).unwrap().addr;
    let x = ar.alloc(2048 * 4).unwrap().addr;
    let out = ar.alloc(2048 * 4).unwrap().addr;
    let base = ar.buffer.addr;
    let off = |a: u64| a - base;
    let read = |a: u64, n: usize| {
        let mut b = vec![0u8; n * 4];
        g.download(&ar.buffer, off(a), &mut b).unwrap();
        f32s(&b)
    };
    let nan = bytes(&vec![f32::NAN; 12288]);

    // q, k, v, o, y, out per token; state and window after the last token
    let names = ["q", "k", "v", "o", "y", "out", "state", "window"];
    let mut worst = [0f64; 8];
    let mut layers = 0;
    for il in 0..40usize {
        if !w.cfg.is_recurrent(il) {
            continue;
        }
        layers += 1;
        let gw = GdnW::from_weights(&dw, il);
        g.once(|r| r.fill(&ar.buffer, off(state), GdnState::BYTES, 0))
            .unwrap();
        let xin = get(&format!("hc_mixed-{il}#0"));
        let (q, k, v) = (
            get(&format!("q_conv_predelta-{il}#0")),
            get(&format!("k_conv_predelta-{il}#0")),
            get(&format!("v_conv_predelta-{il}#0")),
        );
        let o = get(&format!("attn_output-{il}#0"));
        let y = get(&format!("final_output-{il}#0"));
        let lo = get(&format!("linear_attn_out-{il}#0"));
        for t in 0..t_n {
            st.upload(
                &g,
                &ar.buffer,
                off(x),
                &bytes(&xin[t * 2048..(t + 1) * 2048]),
            )
            .unwrap();
            for (a, n) in [(s.qkv, 8192), (s.o, 4096), (s.y, 4096), (out, 2048)] {
                st.upload(&g, &ar.buffer, off(a), &nan[..n * 4]).unwrap();
            }
            st.flush(&g).unwrap();
            let mut rec = g.record(false).unwrap();
            gk.record(&mut rec, &mv, &gw, &s, eps, state, x, out);
            rec.barrier_host();
            g.run(&rec.finish().unwrap()).unwrap();
            let qkv = read(s.qkv, 8192);
            let e = [
                rel_l2(&qkv[..2048], &q[t * 2048..(t + 1) * 2048]),
                rel_l2(&qkv[2048..4096], &k[t * 2048..(t + 1) * 2048]),
                rel_l2(&qkv[4096..], &v[t * 4096..(t + 1) * 4096]),
                rel_l2(&read(s.o, 4096), &o[t * 4096..(t + 1) * 4096]),
                rel_l2(&read(s.y, 4096), &y[t * 4096..(t + 1) * 4096]),
                rel_l2(&read(out, 2048), &lo[t * 2048..(t + 1) * 2048]),
            ];
            for i in 0..6 {
                worst[i] = worst[i].max(e[i]);
            }
            assert!(e.iter().all(|&v| v <= TOL), "layer {il} token {t}: {e:?}");
        }
        // final state and conv window (= the last 3 tokens' qkv projections)
        let es = rel_l2(
            &read(state, GdnState::S_FLOATS as usize),
            get(&format!("new_state-{il}#0")),
        );
        let qkvz = get(&format!("linear_attn_qkvz-{il}#0"));
        let want: Vec<f32> = (t_n - 3..t_n)
            .flat_map(|t| qkvz[t * 12288..t * 12288 + 8192].iter().copied())
            .collect();
        let ew = rel_l2(
            &read(GdnState::win(state), GdnState::WIN_FLOATS as usize),
            &want,
        );
        worst[6] = worst[6].max(es);
        worst[7] = worst[7].max(ew);
        assert!(
            es <= TOL && ew <= TOL,
            "layer {il} state {es:e} window {ew:e}"
        );
    }
    let summary: Vec<String> = names
        .iter()
        .zip(worst)
        .map(|(n, v)| format!("{n} {v:.1e}"))
        .collect();
    println!(
        "{layers} GDN layers × {t_n} tokens: worst rel-L2 {}",
        summary.join(", ")
    );

    // timing of one layer (layer 0), replayed
    let gw = GdnW::from_weights(&dw, 0);
    let mut rec = g.record(true).unwrap();
    gk.record(&mut rec, &mv, &gw, &s, eps, state, x, out);
    let c = rec.finish().unwrap();
    let mut tot: Vec<f64> = (0..20)
        .map(|_| g.run(&c).unwrap().unwrap().total_us)
        .collect();
    tot.sort_by(f64::total_cmp);
    let tm = g.run(&c).unwrap().unwrap();
    println!(
        "one GDN layer: {:.1} us (median of 20, hot cache); per op: {:?}",
        tot[10], tm.each
    );

    st.destroy(&g);
    gk.destroy(&g);
    mv.destroy(&g);
    g.free(ar.buffer);
    dw.free(&g);
}

/// Long-sequence GDN check: a few layers teacher-forced with the oracle's inputs over GDN_LONG tokens
/// (default 3000) of `long.txt`; output rel-L2 per token (summarised) and the final state.
/// `cargo test -p engine --release --test gdn gdn_long -- --ignored --nocapture`
#[test]
#[ignore = "needs the GPU"]
fn gdn_long() {
    let n: usize = std::env::var("GDN_LONG").map_or(3000, |s| s.parse().unwrap());
    let layers = [0usize, 4, 17, 18];
    let mp = gguf::locate::model_path();
    let w = model::Weights::open(&mp).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let text = gguf::locate::prompt("long");
    let mut ids = tok.encode(&text, true);
    ids.truncate(n);
    let r = Reference::new(&w, Opts::default());
    let mut rst = State::new(&w);
    let mut xin: Vec<Vec<f32>> = vec![Vec::new(); 40];
    let mut lout: Vec<Vec<f32>> = vec![Vec::new(); 40];
    for ch in ids.chunks(512) {
        let mut tr = Trace::all();
        tr.only = layers
            .iter()
            .flat_map(|l| [format!("hc_mixed-{l}"), format!("linear_attn_out-{l}")])
            .collect();
        r.forward(&mut rst, ch, Logits::None, &mut tr);
        for &l in &layers {
            xin[l].extend(&tr.map[&format!("hc_mixed-{l}#0")]);
            lout[l].extend(&tr.map[&format!("linear_attn_out-{l}#0")]);
        }
    }
    let eps = w.cfg.rms_eps;
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &w.model, 1 << 30).unwrap();
    let mv = MatVec::new(&g).unwrap();
    let gk = GdnKernels::new(&g).unwrap();
    let mut st = Staging::new(&g, 1 << 22).unwrap();
    let mut ar = g.arena(Heap::Bar, 8 << 20).unwrap();
    let s = GdnScratch {
        qkvz: ar.alloc(GdnScratch::BYTES[0]).unwrap().addr,
        ba: ar.alloc(GdnScratch::BYTES[1]).unwrap().addr,
        qkv: ar.alloc(GdnScratch::BYTES[2]).unwrap().addr,
        o: ar.alloc(GdnScratch::BYTES[3]).unwrap().addr,
        y: ar.alloc(GdnScratch::BYTES[4]).unwrap().addr,
    };
    let state = ar.alloc(GdnState::BYTES).unwrap().addr;
    let x = ar.alloc(2048 * 4).unwrap().addr;
    let out = ar.alloc(2048 * 4).unwrap().addr;
    let base = ar.buffer.addr;
    let off = |a: u64| a - base;
    let read = |a: u64, n: usize| {
        let mut b = vec![0u8; n * 4];
        g.download(&ar.buffer, off(a), &mut b).unwrap();
        f32s(&b)
    };
    for &il in &layers {
        let gw = GdnW::from_weights(&dw, il);
        g.once(|r| r.fill(&ar.buffer, off(state), GdnState::BYTES, 0))
            .unwrap();
        let mut rec = g.record(false).unwrap();
        gk.record(&mut rec, &mv, &gw, &s, eps, state, x, out);
        rec.barrier_host();
        let c = rec.finish().unwrap();
        let mut errs = Vec::with_capacity(n);
        for t in 0..ids.len() {
            st.upload(
                &g,
                &ar.buffer,
                off(x),
                &bytes(&xin[il][t * 2048..(t + 1) * 2048]),
            )
            .unwrap();
            st.flush(&g).unwrap();
            g.run(&c).unwrap();
            errs.push(rel_l2(
                &read(out, 2048),
                &lout[il][t * 2048..(t + 1) * 2048],
            ));
        }
        let es = rel_l2(
            &read(state, GdnState::S_FLOATS as usize),
            &rst.gdn[il].as_ref().unwrap().s,
        );
        let at = |a: usize, b: usize| {
            errs[a.min(errs.len())..b.min(errs.len())]
                .iter()
                .cloned()
                .fold(0f64, f64::max)
        };
        println!(
            "layer {il}: out worst rel-L2 by token range: <100 {:.1e}, 100-1000 {:.1e}, 1000-{} {:.1e}; final state {es:.1e}",
            at(0, 100),
            at(100, 1000),
            ids.len(),
            at(1000, ids.len())
        );
    }
    st.destroy(&g);
    gk.destroy(&g);
    mv.destroy(&g);
    g.free(ar.buffer);
    dw.free(&g);
}
