//! Token embedding + layer-1 PLE injection on the GPU vs the CPU oracle's trace (TODO 4.11), token by
//! token from an empty conv history: embed vs `hc_init`; PLE delta (res after − res before) vs
//! `ple_gated_value + ple_conv_out`, with `l_last-0` as the input residual.
//! `cargo test -p engine --release --test ple -- --ignored --nocapture`

use engine::matvec::MatVec;
use engine::ple::{PleKernels, PleScratch, PleW, WIN_BYTES};
use engine::weights::load;
use gpu::{Gpu, Heap, Staging};
use reference::{Logits, Opts, Reference, State, Trace};

const TOL: f64 = 2e-6;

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

#[test]
#[ignore = "needs the GPU"]
fn embed_and_ple_vs_reference() {
    let mp = gguf::locate::model_path();
    let w = model::Weights::open(&mp).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    // an EOS inside resets the n-gram window; 14+ tokens exercise every conv tap
    let mut ids = tok.encode(
        "The n-gram table feeds layer one through a dilated causal conv.",
        true,
    );
    ids.push(w.cfg.ple_eos);
    ids.extend(tok.encode(" After the end token the window starts again.", false));
    let t_n = ids.len();
    let mut tr = Trace::all();
    Reference::new(&w, Opts::default()).forward(&mut State::new(&w), &ids, Logits::None, &mut tr);
    let get = |k: &str| tr.map.get(k).unwrap_or_else(|| panic!("trace {k} missing"));
    let (init, l0, gv, co) = (
        get("hc_init#0"),
        get("l_last-0#0"),
        get("ple_gated_value-1#0"),
        get("ple_conv_out-1#0"),
    );
    let rows = model::ple::rows_for_sequence(&w.cfg, &ids);

    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &w.model, 1 << 30).unwrap();
    let mv = MatVec::new(&g).unwrap();
    let pk = PleKernels::new(&g).unwrap();
    let pw = PleW::from_weights(&dw);
    let mut st = Staging::new(&g, 1 << 20).unwrap();
    let mut ar = g.arena(Heap::Bar, 1 << 20).unwrap();
    let step = ar.alloc(256).unwrap().addr;
    let e = ar.alloc(2048 * 4).unwrap().addr;
    let res = ar.alloc(8192 * 4).unwrap().addr;
    let win = ar.alloc(WIN_BYTES).unwrap().addr;
    let s = PleScratch {
        key: ar.alloc(PleScratch::BYTES[0]).unwrap().addr,
        value: ar.alloc(PleScratch::BYTES[1]).unwrap().addr,
    };
    let base = ar.buffer.addr;
    let off = |a: u64| a - base;
    st.upload(&g, &ar.buffer, off(win), &vec![0u8; WIN_BYTES as usize])
        .unwrap();
    let read = |a: u64, n: usize| {
        let mut b = vec![0u8; n * 4];
        g.download(&ar.buffer, off(a), &mut b).unwrap();
        f32s(&b)
    };
    let eps = w.cfg.rms_eps;
    let mut rec = g.record(false).unwrap();
    pk.record_embed(&mut rec, &pw, step, res);
    rec.barrier_host();
    let c_embed = rec.finish().unwrap();
    let mut rec = g.record(false).unwrap();
    pk.record_ple(&mut rec, &mv, &pw, &s, eps, e, win, res);
    rec.barrier_host();
    let c_ple = rec.finish().unwrap();

    let (mut we, mut wp) = (0f64, 0f64);
    for t in 0..t_n {
        let r8 = t * 8192..(t + 1) * 8192;
        st.upload(
            &g,
            &ar.buffer,
            off(step),
            &[0u32.to_le_bytes(), ids[t].to_le_bytes()].concat(),
        )
        .unwrap();
        g.run(&c_embed).unwrap();
        we = we.max(rel_l2(&read(res, 8192), &init[r8.clone()]));
        st.upload(&g, &ar.buffer, off(res), &bytes(&l0[r8.clone()]))
            .unwrap();
        st.upload(
            &g,
            &ar.buffer,
            off(e),
            &bytes(&model::ple::embedding(&w, &rows[t])),
        )
        .unwrap();
        g.run(&c_ple).unwrap();
        let got: Vec<f32> = read(res, 8192)
            .iter()
            .zip(&l0[r8.clone()])
            .map(|(a, b)| a - b)
            .collect();
        let want: Vec<f32> = gv[r8.clone()]
            .iter()
            .zip(&co[r8])
            .map(|(a, b)| a + b)
            .collect();
        let d = rel_l2(&got, &want);
        wp = wp.max(d);
    }
    println!(
        "{t_n} tokens: embed worst rel-L2 {we:.1e}; PLE delta (gated + conv) worst rel-L2 {wp:.1e}"
    );
    assert!(we <= TOL && wp <= TOL);

    st.destroy(&g);
    pk.destroy(&g);
    mv.destroy(&g);
    g.free(ar.buffer);
    dw.free(&g);
}
