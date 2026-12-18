//! MoE block on the GPU vs the CPU oracle (`reference`, Act::F32): all 40 trunk layers and the MTP
//! block (40, Q5_K experts), every token of a short prompt, input `hc_mixed-N#1` from the oracle's trace.
//! `cargo test -p engine --release --test moe -- --ignored --nocapture`

use engine::matvec::MatVec;
use engine::moe::{MoeKernels, MoeScratch, MoeW};
use engine::weights::load;
use gpu::{Gpu, Heap, Staging};
use reference::{Logits, MtpState, Opts, Reference, State, Trace};

/// rel-L2 tolerance per tensor (f32 GPU math vs the f64-accumulating oracle).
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
fn moe_vs_reference() {
    let mp = gguf::locate::model_path();
    let w = model::Weights::open(&mp).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let ids = tok.encode(
        "Two hundred and fifty-six experts wait; eight of them answer each token.",
        true,
    );
    let t_n = ids.len();
    let r = Reference::new(&w, Opts::default());
    let mut tr = Trace::all();
    let o = r.forward(&mut State::new(&w), &ids, Logits::None, &mut tr);
    // MTP block: input (token p+1, h_p) for p < T-1
    let mut tm = Trace::all();
    r.forward_mtp(
        &mut MtpState::default(),
        &ids[1..],
        &o.h_nextn[..(t_n - 1) * 8192],
        Logits::None,
        &mut tm,
    );

    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &w.model, 1 << 30).unwrap();
    let mv = MatVec::new(&g).unwrap();
    let mk = MoeKernels::new(&g).unwrap();
    let mut st = Staging::new(&g, 1 << 22).unwrap();
    let mut ar = g.arena(Heap::Bar, 4 << 20).unwrap();
    let a: Vec<u64> = MoeScratch::BYTES
        .iter()
        .map(|&b| ar.alloc(b).unwrap().addr)
        .collect();
    let s = MoeScratch {
        logits: a[0],
        ids: a[1],
        wts: a[2],
        g: a[3],
        u: a[4],
        h: a[5],
        ys: a[6],
        sg: a[7],
        su: a[8],
        sh: a[9],
        sy: a[10],
        sgate: a[11],
    };
    let x = ar.alloc(2048 * 4).unwrap().addr;
    let out = ar.alloc(2048 * 4).unwrap().addr;
    let base = ar.buffer.addr;
    let off = |a: u64| a - base;
    let read_b = |a: u64, n: usize| {
        let mut b = vec![0u8; n * 4];
        g.download(&ar.buffer, off(a), &mut b).unwrap();
        b
    };
    let read = |a: u64, n: usize| f32s(&read_b(a, n));
    let nan = bytes(&vec![f32::NAN; 8 * 2048]);

    // logits, weights, routed sum, shared, out
    let names = ["logits", "weights", "routed", "shared", "out"];
    let mut worst = [0f64; 5];
    let mut cases = 0;
    for il in 0..=40usize {
        let (trc, n_tok) = if il < 40 { (&tr, t_n) } else { (&tm, t_n - 1) };
        let get = |k: &str| {
            trc.map
                .get(&format!("{k}-{il}#0"))
                .unwrap_or_else(|| panic!("trace {k}-{il} missing"))
        };
        let xin = trc.map.get(&format!("hc_mixed-{il}#1")).unwrap();
        let mw = MoeW::from_weights(&dw, &format!("blk.{il}"));
        let (lg, topk, wn) = (
            get("ffn_moe_logits"),
            get("ffn_moe_topk"),
            get("ffn_moe_weights_norm"),
        );
        let (mo, sh, fo) = (get("ffn_moe_out"), get("ffn_shexp"), get("ffn_out"));
        for t in 0..n_tok {
            st.upload(
                &g,
                &ar.buffer,
                off(x),
                &bytes(&xin[t * 2048..(t + 1) * 2048]),
            )
            .unwrap();
            for (a, n) in [(s.ys, 8 * 2048), (s.sy, 2048), (out, 2048), (s.wts, 8)] {
                st.upload(&g, &ar.buffer, off(a), &nan[..n * 4]).unwrap();
            }
            st.flush(&g).unwrap();
            let mut rec = g.record(false).unwrap();
            mk.record(&mut rec, &mv, &mw, &s, x, out);
            rec.barrier_host();
            g.run(&rec.finish().unwrap()).unwrap();

            let gids: Vec<u32> = read_b(s.ids, 8)
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            let want: Vec<u32> = topk[t * 8..(t + 1) * 8].iter().map(|&v| v as u32).collect();
            assert_eq!(gids, want, "layer {il} token {t}: expert ids");
            // routed sum = Σ w_n y_n, recomputed from the GPU's per-slot outputs and weights
            let (ys, wts) = (read(s.ys, 8 * 2048), read(s.wts, 8));
            let routed: Vec<f32> = (0..2048)
                .map(|i| (0..8).map(|n| wts[n] * ys[n * 2048 + i]).sum())
                .collect();
            let e = [
                rel_l2(&read(s.logits, 256), &lg[t * 256..(t + 1) * 256]),
                rel_l2(&wts, &wn[t * 8..(t + 1) * 8]),
                rel_l2(&routed, &mo[t * 2048..(t + 1) * 2048]),
                rel_l2(&read(s.sy, 2048), &sh[t * 2048..(t + 1) * 2048]),
                rel_l2(&read(out, 2048), &fo[t * 2048..(t + 1) * 2048]),
            ];
            for i in 0..5 {
                worst[i] = worst[i].max(e[i]);
            }
            assert!(e.iter().all(|&v| v <= TOL), "layer {il} token {t}: {e:?}");
            cases += 1;
        }
    }
    let summary: Vec<String> = names
        .iter()
        .zip(worst)
        .map(|(n, v)| format!("{n} {v:.1e}"))
        .collect();
    println!(
        "{cases} MoE cases (40 layers × {t_n} tokens + MTP × {}): expert ids all equal; worst rel-L2 {}",
        t_n - 1,
        summary.join(", ")
    );

    // timing of one layer (layer 0), replayed
    let mw = MoeW::from_weights(&dw, "blk.0");
    let mut rec = g.record(true).unwrap();
    mk.record(&mut rec, &mv, &mw, &s, x, out);
    let c = rec.finish().unwrap();
    let mut tot: Vec<f64> = (0..20)
        .map(|_| g.run(&c).unwrap().unwrap().total_us)
        .collect();
    tot.sort_by(f64::total_cmp);
    let tm = g.run(&c).unwrap().unwrap();
    println!(
        "one MoE layer: {:.1} us (median of 20, hot cache); per op: {:?}",
        tot[10], tm.each
    );

    st.destroy(&g);
    mk.destroy(&g);
    mv.destroy(&g);
    g.free(ar.buffer);
    dw.free(&g);
}

/// Micro-benchmark (TODO 5.5): span-timed chains over all 40 layers × 3 (cold cache), the full MoE block
/// and its pieces. Expert ids for the pieces are fixed per layer (8 distinct experts).
/// `cargo test -p engine --release --test moe moe_micro -- --ignored --nocapture`
#[test]
#[ignore = "needs the GPU"]
fn moe_micro() {
    use engine::matvec::Batch;
    let mp = gguf::locate::model_path();
    let m = gguf::Model::open(&mp).unwrap();
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &m, 1 << 30).unwrap();
    let mut mv = MatVec::new(&g).unwrap();
    mv.lpr_override = std::env::var("MV_LPR").ok().map(|v| v.parse().unwrap());
    let mk = MoeKernels::new(&g).unwrap();
    let mut ar = g.arena(Heap::Device, 4 << 20).unwrap();
    let mut a = |n: u64| ar.alloc(n).unwrap().addr;
    let b = MoeScratch::BYTES;
    let s = MoeScratch {
        logits: a(b[0]),
        ids: a(b[1]),
        wts: a(b[2]),
        g: a(b[3]),
        u: a(b[4]),
        h: a(b[5]),
        ys: a(b[6]),
        sg: a(b[7]),
        su: a(b[8]),
        sh: a(b[9]),
        sy: a(b[10]),
        sgate: a(b[11]),
    };
    let x = a(2048 * 4);
    let out = a(2048 * 4);
    let ids = a(40 * 8 * 4);
    g.once(|r| r.fill(&ar.buffer, 0, ar.buffer.size, 0))
        .unwrap();
    let idv: Vec<u8> = (0..40u32)
        .flat_map(|l| (0..8u32).map(move |e| (l * 37 + e * 29) % 256))
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let mut st = Staging::new(&g, 1 << 20).unwrap();
    st.upload(&g, &ar.buffer, ids - ar.buffer.addr, &idv)
        .unwrap();
    st.flush(&g).unwrap();
    let ws: Vec<MoeW> = (0..40)
        .map(|l| MoeW::from_weights(&dw, &format!("blk.{l}")))
        .collect();
    let time = |name: &str, f: &dyn Fn(&mut gpu::Recorder<'_>, usize)| {
        let mut rec = g.record_span().unwrap();
        for _ in 0..3 {
            for l in 0..40 {
                f(&mut rec, l);
                rec.barrier();
            }
        }
        let c = rec.finish().unwrap();
        let mut v: Vec<f64> = (0..5)
            .map(|_| g.run(&c).unwrap().unwrap().total_us)
            .collect();
        v.sort_by(f64::total_cmp);
        println!("{name:<48} {:6.2} us per layer", v[2] / 120.0);
    };
    time("full MoE block (12 dispatches, 6 stages)", &|r, l| {
        mk.record(r, &mv, &ws[l], &s, x, out)
    });
    time("router F32 256 x 2048 (2 MB)", &|r, l| {
        let w = &ws[l].router;
        mv.record(r, w.ty, w.addr, 2048, 256, x, s.logits)
    });
    time("shared gate + up (2 x 512 x 2048)", &|r, l| {
        let w = &ws[l];
        mv.record(r, w.sh_gate.ty, w.sh_gate.addr, 2048, 512, x, s.sg);
        mv.record(r, w.sh_up.ty, w.sh_up.addr, 2048, 512, x, s.su);
    });
    let bt = |w: &engine::moe::Mat, l: usize, xs: u32, ys: u32| Batch {
        slots: 8,
        ids: ids + (l as u64) * 32,
        w_stride: w.stride,
        x_stride: xs,
        y_stride: ys,
        ..Batch::ONE
    };
    time(
        "routed gate + up, 8 slots each (IQ4_XS, 8.9 MB)",
        &|r, l| {
            let w = &ws[l];
            mv.record_batch(
                r,
                w.gate.ty,
                w.gate.addr,
                2048,
                512,
                x,
                s.g,
                &bt(&w.gate, l, 0, 512),
            );
            mv.record_batch(
                r,
                w.up.ty,
                w.up.addr,
                2048,
                512,
                x,
                s.u,
                &bt(&w.up, l, 0, 512),
            );
        },
    );
    time("routed down, 8 slots (Q4_K, 4.7 MB)", &|r, l| {
        let w = &ws[l];
        mv.record_batch(
            r,
            w.down.ty,
            w.down.addr,
            512,
            2048,
            s.h,
            s.ys,
            &bt(&w.down, l, 512, 2048),
        );
    });
    time("shared down (2048 x 512)", &|r, l| {
        let w = &ws[l].sh_down;
        mv.record(r, w.ty, w.addr, 512, 2048, s.sh, s.sy)
    });
    st.destroy(&g);
    mk.destroy(&g);
    mv.destroy(&g);
    g.free(ar.buffer);
    dw.free(&g);
}

/// Multi-column MoE (TODO 6.3): a window of 4 columns in one call must equal 4 single-column calls bit
/// for bit (expert ids, weights, output), for trunk layers and the MTP block; then span-timed chains over
/// the 40 trunk layers for 1..4 columns (cold weights, every column routes to its own experts).
/// `cargo test -p engine --release --test moe moe_cols -- --ignored --nocapture`
#[test]
#[ignore = "needs the GPU"]
fn moe_cols() {
    const C: u64 = 4;
    let mp = gguf::locate::model_path();
    let m = gguf::Model::open(&mp).unwrap();
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &m, 1 << 30).unwrap();
    let mv = MatVec::new(&g).unwrap();
    let mk = MoeKernels::new(&g).unwrap();
    // every buffer holds C columns back to back; nothing below indexes past column C - 1
    let mut ar = g.arena(Heap::Bar, 4 << 20).unwrap();
    let mut a = |n: u64| ar.alloc(C * n).unwrap().addr;
    let b = MoeScratch::BYTES;
    let mut scratch = || MoeScratch {
        logits: a(b[0]),
        ids: a(b[1]),
        wts: a(b[2]),
        g: a(b[3]),
        u: a(b[4]),
        h: a(b[5]),
        ys: a(b[6]),
        sg: a(b[7]),
        su: a(b[8]),
        sh: a(b[9]),
        sy: a(b[10]),
        sgate: a(b[11]),
    };
    // s1: single-column calls (column 0 of it); s4: the window
    let (s1, s4) = (scratch(), scratch());
    let (x, out1, out4, ids1, wts1) = (a(2048 * 4), a(2048 * 4), a(2048 * 4), a(32), a(32));
    let base = ar.buffer.addr;
    let mut st = Staging::new(&g, 1 << 20).unwrap();
    let mut seed = 3u32;
    let xs: Vec<u8> = (0..C * 2048)
        .flat_map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (((seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 4.0).to_le_bytes()
        })
        .collect();
    st.upload(&g, &ar.buffer, x - base, &xs).unwrap();
    st.flush(&g).unwrap();
    let read = |a: u64, bytes: u64| {
        let mut v = vec![0u8; bytes as usize];
        g.download(&ar.buffer, a - base, &mut v).unwrap();
        v
    };
    let mut distinct = 0;
    for l in [0usize, 1, 13, 27, 39, 40] {
        let w = MoeW::from_weights(&dw, &format!("blk.{l}"));
        for c in 0..C {
            let mut rec = g.record(false).unwrap();
            mk.record(
                &mut rec,
                &mv,
                &w,
                &s1,
                x + c * 2048 * 4,
                out1 + c * 2048 * 4,
            );
            rec.barrier();
            // keep this column's routing (s1.ids / s1.wts are overwritten by the next call)
            rec.copy(
                &ar.buffer,
                s1.ids - base,
                &ar.buffer,
                ids1 - base + c * 32,
                32,
            );
            rec.copy(
                &ar.buffer,
                s1.wts - base,
                &ar.buffer,
                wts1 - base + c * 32,
                32,
            );
            rec.barrier_host();
            g.run(&rec.finish().unwrap()).unwrap();
        }
        let mut rec = g.record(false).unwrap();
        mk.record_cols(&mut rec, &mv, &w, &s4, x, out4, C as u32);
        rec.barrier_host();
        g.run(&rec.finish().unwrap()).unwrap();
        let idv = read(s4.ids, C * 32);
        let same = [
            read(ids1, C * 32) == idv,
            read(wts1, C * 32) == read(s4.wts, C * 32),
            read(out1, C * 2048 * 4) == read(out4, C * 2048 * 4),
        ];
        let o = f32s(&read(out4, C * 2048 * 4));
        assert!(o.iter().all(|v| v.is_finite()) && o.iter().any(|&v| v != 0.0));
        let ids: Vec<u32> = idv
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert!(ids.iter().all(|&e| e < 256));
        if ids[..8] != ids[8..16] {
            distinct += 1;
        }
        println!(
            "blk.{l:<2} ids / weights / out of 4 columns bit-identical to single calls: {same:?}; column 0 experts {:?}",
            &ids[..8]
        );
        assert!(same.iter().all(|&b| b), "blk.{l}");
    }
    assert!(
        distinct > 0,
        "columns never routed differently: the test input is degenerate"
    );
    let ws: Vec<MoeW> = (0..40)
        .map(|l| MoeW::from_weights(&dw, &format!("blk.{l}")))
        .collect();
    let mut line = String::from("MoE block, us per layer (cold):");
    for cols in 1..=C as u32 {
        let mut rec = g.record_span().unwrap();
        for w in &ws {
            mk.record_cols(&mut rec, &mv, w, &s4, x, out4, cols);
            rec.barrier();
        }
        let c = rec.finish().unwrap();
        let mut v: Vec<f64> = (0..7)
            .map(|_| g.run(&c).unwrap().unwrap().total_us)
            .collect();
        v.sort_by(f64::total_cmp);
        line += &format!("  {cols} col: {:.2}", v[3] / ws.len() as f64);
    }
    println!("{line}");
    st.destroy(&g);
    mv.destroy(&g);
    mk.destroy(&g);
    g.free(ar.buffer);
    dw.free(&g);
}
