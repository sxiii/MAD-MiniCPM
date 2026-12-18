//! HC mixers + combine on the GPU vs the CPU oracle (`reference`, Act::F32), every layer, both mixers,
//! the final mixer; per token of a short prompt, inputs taken from the oracle's own trace.
//! `cargo test -p engine --release --test hc -- --ignored --nocapture`

use engine::hc::{Hc, HcScratch, MixerW};
use engine::matvec::MatVec;
use engine::weights::load;
use gpu::{Gpu, Heap, Staging};
use reference::{Logits, Opts, Reference, State, Trace};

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
fn hc_vs_reference() {
    let mp = gguf::locate::model_path();
    let w = model::Weights::open(&mp).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let ids = tok.encode("The hyper-connection mixer reads four streams.", true);
    let t_n = ids.len();
    let mut tr = Trace::all();
    let r = Reference::new(&w, Opts::default());
    r.forward(&mut State::new(&w), &ids, Logits::All, &mut tr);
    let get = |k: &str| tr.map.get(k).unwrap_or_else(|| panic!("trace {k} missing"));
    let eps = w.cfg.rms_eps;

    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &w.model, 1 << 30).unwrap();
    let mv = MatVec::new(&g).unwrap();
    let hc = Hc::new(&g).unwrap();
    let mut st = Staging::new(&g, 1 << 20).unwrap();
    // all activations in the BAR heap: the host reads/writes them directly
    let mut ar = g.arena(Heap::Bar, 1 << 20).unwrap();
    let s = HcScratch {
        xn: ar.alloc(HcScratch::BYTES[0]).unwrap().addr,
        li: ar.alloc(HcScratch::BYTES[1]).unwrap().addr,
        lo: ar.alloc(HcScratch::BYTES[2]).unwrap().addr,
        g: ar.alloc(HcScratch::BYTES[3]).unwrap().addr,
    };
    let res = ar.alloc(8192 * 4).unwrap();
    let out = ar.alloc(2048 * 4).unwrap();
    let mixed = ar.alloc(2048 * 4).unwrap();
    let inj = ar.alloc(16).unwrap();
    let base = ar.buffer.addr;
    let off = |a: u64| a - base;
    let mut read = |a: u64, n: usize| {
        let mut b = vec![0u8; n * 4];
        g.download(&ar.buffer, off(a), &mut b).unwrap();
        f32s(&b)
    };
    let _ = &mut read;

    let mut worst = [0f64; 5]; // norm, gate, mixed, inject, combine
    let mut cases = 0;
    for il in 0..40usize {
        for k in 0..2usize {
            if il == 1 && k == 0 {
                continue; // PLE modifies res before this mixer; its input is not traced
            }
            let prefix = format!("blk.{il}.{}", if k == 0 { "hc_attn" } else { "hc_ffn" });
            let mw = MixerW::from_weights(&dw, &prefix);
            let res_in = match (il, k) {
                (0, 0) => get("hc_init#0"),
                (_, 0) => get(&format!("l_last-{}#0", il - 1)),
                _ => get(&format!("hc_combine-{il}#0")),
            };
            let sub_out = match k {
                0 if tr.map.contains_key(&format!("linear_attn_out-{il}#0")) => {
                    get(&format!("linear_attn_out-{il}#0"))
                }
                0 => get(&format!("attn_output-{il}#0")),
                _ => get(&format!("ffn_out-{il}#0")),
            };
            let res_out = if k == 0 {
                get(&format!("hc_combine-{il}#0"))
            } else {
                get(&format!("l_last-{il}#0"))
            };
            for t in 0..t_n {
                let rin = &res_in[t * 8192..(t + 1) * 8192];
                st.upload(&g, &ar.buffer, off(res.addr), &bytes(rin))
                    .unwrap();
                st.upload(
                    &g,
                    &ar.buffer,
                    off(out.addr),
                    &bytes(&sub_out[t * 2048..(t + 1) * 2048]),
                )
                .unwrap();
                let mut rec = g.record(false).unwrap();
                hc.record_mix(&mut rec, &mv, &mw, &s, eps, res.addr, mixed.addr, inj.addr);
                rec.barrier();
                hc.record_combine(&mut rec, res.addr, out.addr, inj.addr);
                rec.barrier_host();
                let c = rec.finish().unwrap();
                g.run(&c).unwrap();
                let tag = format!("-{il}#{k}");
                let e = [
                    rel_l2(
                        &read(s.xn, 8192),
                        &get(&format!("hc_norm{tag}"))[t * 8192..(t + 1) * 8192],
                    ),
                    rel_l2(
                        &read(s.g, 8192),
                        &get(&format!("hc_gate{tag}"))[t * 8192..(t + 1) * 8192],
                    ),
                    rel_l2(
                        &read(mixed.addr, 2048),
                        &get(&format!("hc_mixed{tag}"))[t * 2048..(t + 1) * 2048],
                    ),
                    rel_l2(
                        &read(inj.addr, 4),
                        &get(&format!("hc_inject{tag}"))[t * 4..(t + 1) * 4],
                    ),
                    rel_l2(&read(res.addr, 8192), &res_out[t * 8192..(t + 1) * 8192]),
                ];
                for i in 0..5 {
                    worst[i] = worst[i].max(e[i]);
                }
                assert!(e.iter().all(|&v| v <= TOL), "{prefix} token {t}: {e:?}");
                cases += 1;
            }
        }
    }
    // final mixer: h_nextn -> result_norm
    let mw = MixerW::from_weights(&dw, "output_hc");
    let h = get("h_nextn#0");
    let fin = get("result_norm#0");
    let mut wf = 0f64;
    for t in 0..t_n {
        st.upload(
            &g,
            &ar.buffer,
            off(res.addr),
            &bytes(&h[t * 8192..(t + 1) * 8192]),
        )
        .unwrap();
        let mut rec = g.record(false).unwrap();
        hc.record_mix(&mut rec, &mv, &mw, &s, eps, res.addr, mixed.addr, 0);
        rec.barrier_host();
        g.run(&rec.finish().unwrap()).unwrap();
        wf = wf.max(rel_l2(
            &read(mixed.addr, 2048),
            &fin[t * 2048..(t + 1) * 2048],
        ));
    }
    println!(
        "{cases} mixer+combine cases ({t_n} tokens × 79 mixers): worst rel-L2 norm {:.1e}, gate {:.1e}, mixed {:.1e}, inject {:.1e}, combine {:.1e}; final mixer {wf:.1e}",
        worst[0], worst[1], worst[2], worst[3], worst[4]
    );
    assert!(wf <= TOL);

    // timing of one block mixer + combine (layer 0, attention side), replayed
    let mw = MixerW::from_weights(&dw, "blk.0.hc_attn");
    let mut rec = g.record(true).unwrap();
    hc.record_mix(&mut rec, &mv, &mw, &s, eps, res.addr, mixed.addr, inj.addr);
    rec.barrier();
    hc.record_combine(&mut rec, res.addr, out.addr, inj.addr);
    let c = rec.finish().unwrap();
    let mut tot: Vec<f64> = (0..20)
        .map(|_| g.run(&c).unwrap().unwrap().total_us)
        .collect();
    tot.sort_by(f64::total_cmp);
    let tm = g.run(&c).unwrap().unwrap();
    println!(
        "one mixer + combine: {:.1} us (median of 20, hot cache); per op: {:?}",
        tot[10], tm.each
    );

    st.destroy(&g);
    hc.destroy(&g);
    mv.destroy(&g);
    g.free(ar.buffer);
    dw.free(&g);
}

/// Fused mixer (TODO 5.2) vs the oracle: each mixer folds in the previous sublayer's combine.
/// attn side of layer il: res_in = hc_combine-(il-1), combine ffn_out-(il-1) with hc_inject-(il-1)#1
///   → res_out = l_last-(il-1), mixed = hc_mixed-il#0, inject = hc_inject-il#0  (layer 0: hc_init, no combine;
///   layer 1 skipped: PLE sits between the combine and the mixer)
/// ffn side: res_in = l_last-(il-1) (hc_init for il = 0), combine the mixer output of il with hc_inject-il#0
///   → res_out = hc_combine-il, mixed = hc_mixed-il#1, inject = hc_inject-il#1
/// final: res_in = hc_combine-39, combine ffn_out-39 → res_out = h_nextn, mixed = result_norm.
#[test]
#[ignore = "needs the GPU"]
fn hc_fused_vs_reference() {
    use engine::hc::{Combine, HcFused, HcFusedScratch};
    let mp = gguf::locate::model_path();
    let w = model::Weights::open(&mp).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let ids = tok.encode("The hyper-connection mixer reads four streams.", true);
    let t_n = ids.len();
    let mut tr = Trace::all();
    let r = Reference::new(&w, Opts::default());
    r.forward(&mut State::new(&w), &ids, Logits::All, &mut tr);
    let get = |k: &str| tr.map.get(k).unwrap_or_else(|| panic!("trace {k} missing"));
    let sub = |il: usize| {
        let k = format!("linear_attn_out-{il}#0");
        if tr.map.contains_key(&k) {
            get(&k)
        } else {
            get(&format!("attn_output-{il}#0"))
        }
    };
    let eps = w.cfg.rms_eps;

    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &w.model, 1 << 30).unwrap();
    let hf = HcFused::new(&g).unwrap();
    let mut st = Staging::new(&g, 1 << 20).unwrap();
    let mut ar = g.arena(Heap::Bar, 1 << 20).unwrap();
    let s = HcFusedScratch {
        part: ar.alloc(HcFusedScratch::BYTES[0]).unwrap().addr,
        counter: ar.alloc(HcFusedScratch::BYTES[1]).unwrap().addr,
        fin: ar.alloc(HcFusedScratch::BYTES[2]).unwrap().addr,
    };
    let res_in = ar.alloc(8192 * 4).unwrap().addr;
    let res_out = ar.alloc(8192 * 4).unwrap().addr;
    let out = ar.alloc(2048 * 4).unwrap().addr;
    let inj_prev = ar.alloc(16).unwrap().addr;
    let inj_out = ar.alloc(16).unwrap().addr;
    let mixed = ar.alloc(2048 * 4).unwrap().addr;
    let base = ar.buffer.addr;
    let off = |a: u64| a - base;
    st.upload(&g, &ar.buffer, off(s.counter), &[0u8; 16])
        .unwrap();
    let read = |a: u64, n: usize| {
        let mut b = vec![0u8; n * 4];
        g.download(&ar.buffer, off(a), &mut b).unwrap();
        f32s(&b)
    };
    // (prefix, res_in, combine (out, inj, inj token stride 4), want res_out, mixed, inject)
    struct Case<'a> {
        name: String,
        mw: MixerW,
        rin: &'a [f32],
        comb: Option<(&'a [f32], &'a [f32])>,
        rout: &'a [f32],
        mixed: &'a [f32],
        inj: Option<&'a [f32]>,
    }
    let mut cases: Vec<Case> = Vec::new();
    for il in 0..40usize {
        if il != 1 {
            let (rin, comb, rout) = if il == 0 {
                (get("hc_init#0"), None, get("hc_init#0"))
            } else {
                (
                    get(&format!("hc_combine-{}#0", il - 1)),
                    Some((
                        get(&format!("ffn_out-{}#0", il - 1)).as_slice(),
                        get(&format!("hc_inject-{}#1", il - 1)).as_slice(),
                    )),
                    get(&format!("l_last-{}#0", il - 1)),
                )
            };
            cases.push(Case {
                name: format!("blk.{il}.hc_attn"),
                mw: MixerW::from_weights(&dw, &format!("blk.{il}.hc_attn")),
                rin,
                comb,
                rout,
                mixed: get(&format!("hc_mixed-{il}#0")),
                inj: Some(get(&format!("hc_inject-{il}#0"))),
            });
        }
        let rin = if il == 0 {
            get("hc_init#0")
        } else {
            get(&format!("l_last-{}#0", il - 1))
        };
        if il == 1 {
            // the ffn mixer of layer 1 sees the PLE-modified residual; its input is not traced
            continue;
        }
        cases.push(Case {
            name: format!("blk.{il}.hc_ffn"),
            mw: MixerW::from_weights(&dw, &format!("blk.{il}.hc_ffn")),
            rin,
            comb: Some((sub(il), get(&format!("hc_inject-{il}#0")))),
            rout: get(&format!("hc_combine-{il}#0")),
            mixed: get(&format!("hc_mixed-{il}#1")),
            inj: Some(get(&format!("hc_inject-{il}#1"))),
        });
    }
    cases.push(Case {
        name: "output_hc".into(),
        mw: MixerW::from_weights(&dw, "output_hc"),
        rin: get("hc_combine-39#0"),
        comb: Some((get("ffn_out-39#0"), get("hc_inject-39#1"))),
        rout: get("h_nextn#0"),
        mixed: get("result_norm#0"),
        inj: None,
    });
    let mut worst = [0f64; 3];
    for c in &cases {
        let mut rec = g.record(false).unwrap();
        hf.record(
            &mut rec,
            &c.mw,
            &s,
            eps,
            res_in,
            c.comb.map(|_| Combine { out, inj: inj_prev }),
            res_out,
            mixed,
            inj_out,
        );
        rec.barrier_host();
        let cmd = rec.finish().unwrap();
        for t in 0..t_n {
            st.upload(
                &g,
                &ar.buffer,
                off(res_in),
                &bytes(&c.rin[t * 8192..(t + 1) * 8192]),
            )
            .unwrap();
            if let Some((o, i)) = c.comb {
                st.upload(
                    &g,
                    &ar.buffer,
                    off(out),
                    &bytes(&o[t * 2048..(t + 1) * 2048]),
                )
                .unwrap();
                st.upload(
                    &g,
                    &ar.buffer,
                    off(inj_prev),
                    &bytes(&i[t * 4..(t + 1) * 4]),
                )
                .unwrap();
            }
            g.run(&cmd).unwrap();
            let mut e = [
                rel_l2(&read(res_out, 8192), &c.rout[t * 8192..(t + 1) * 8192]),
                rel_l2(&read(mixed, 2048), &c.mixed[t * 2048..(t + 1) * 2048]),
                0.0,
            ];
            if let Some(i) = c.inj {
                e[2] = rel_l2(&read(inj_out, 4), &i[t * 4..(t + 1) * 4]);
            }
            for k in 0..3 {
                worst[k] = worst[k].max(e[k]);
            }
            assert!(e.iter().all(|&v| v <= TOL), "{} token {t}: {e:?}", c.name);
        }
    }
    println!(
        "fused mixer: {} mixers × {t_n} tokens: worst rel-L2 residual {:.1e}, mixed {:.1e}, inject {:.1e}",
        cases.len(),
        worst[0],
        worst[1],
        worst[2]
    );
    // timing: one block mixer with combine, replayed (hot)
    let mw = MixerW::from_weights(&dw, "blk.5.hc_attn");
    let mut rec = g.record(true).unwrap();
    hf.record(
        &mut rec,
        &mw,
        &s,
        eps,
        res_in,
        Some(Combine { out, inj: inj_prev }),
        res_out,
        mixed,
        inj_out,
    );
    let c = rec.finish().unwrap();
    let mut tot: Vec<f64> = (0..21)
        .map(|_| g.run(&c).unwrap().unwrap().total_us)
        .collect();
    tot.sort_by(f64::total_cmp);
    let tm = g.run(&c).unwrap().unwrap();
    println!(
        "fused mixer + combine: {:.1} us (median of 21, hot); per op: {:?}",
        tot[10], tm.each
    );
    st.destroy(&g);
    hf.destroy(&g);
    g.free(ar.buffer);
    dw.free(&g);
}

/// Micro-benchmark (TODO 5.2): chains of 100 dependent dispatches, timed as one span, hot cache.
/// Separates the per-dispatch floor from the work of each fused-mixer kernel.
/// `cargo test -p engine --release --test hc hc_micro -- --ignored --nocapture`
#[test]
#[ignore = "needs the GPU"]
fn hc_micro() {
    use engine::hc::{Combine, HcFused, HcFusedScratch, Prefetch};
    let mp = gguf::locate::model_path();
    let m = gguf::Model::open(&mp).unwrap();
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &m, 1 << 30).unwrap();
    let hf = HcFused::new(&g).unwrap();
    let mv = MatVec::new(&g).unwrap();
    let pf = Prefetch::new(&g).unwrap();
    let mut ar = g.arena(Heap::Device, 4 << 20).unwrap();
    let mut ar2 = g.arena(Heap::Device, 1 << 20).unwrap();
    let mut a2 = |n: u64| ar2.alloc(n).unwrap().addr;
    let mut a = |n: u64| ar.alloc(n).unwrap().addr;
    let s = HcFusedScratch {
        part: a(HcFusedScratch::BYTES[0]),
        counter: a(HcFusedScratch::BYTES[1]),
        fin: a(HcFusedScratch::BYTES[2]),
    };
    let (r0, r1, out, inj0, inj1, mixed, xn, li) = (
        a(8192 * 4),
        a(8192 * 4),
        a(2048 * 4),
        a(16),
        a(16),
        a(2048 * 4),
        a(8192 * 4),
        a(260 * 4),
    );
    g.once(|r| r.fill(&ar.buffer, 0, ar.buffer.size, 0))
        .unwrap();
    let mw = MixerW::from_weights(&dw, "blk.5.hc_attn");
    let n = 100;
    let time = |name: &str, f: &dyn Fn(&mut gpu::Recorder<'_>, usize)| {
        let mut rec = g.record_span().unwrap();
        for i in 0..n {
            f(&mut rec, i);
            rec.barrier();
        }
        let c = rec.finish().unwrap();
        let mut v: Vec<f64> = (0..9)
            .map(|_| g.run(&c).unwrap().unwrap().total_us)
            .collect();
        v.sort_by(f64::total_cmp);
        println!("{name:<44} {:6.2} us per dispatch group", v[4] / n as f64);
    };
    let sink = s.counter + 8;
    time("empty-ish kernel (prefetch of 16 B, 1 WG)", &|r, _| {
        pf.record(r, mw.down, 16, sink)
    });
    time("prefetch kernel, 144 WGs, 2.26 MB", &|r, _| {
        pf.record(r, mw.down, 2_262_400, sink)
    });
    time("old mv down Q8_0 260 x 8192 (33 WGs)", &|r, _| {
        mv.record(r, mw.down_ty, mw.down, 8192, 260, xn, li)
    });
    time("old mv up Q6_K 8192 x 256", &|r, _| {
        mv.record(r, mw.up_ty, mw.up, 256, 8192, li, xn)
    });
    time("fused mixer (A + barrier + B), with combine", &|r, i| {
        let (ri, ro, ii, io) = if i % 2 == 0 {
            (r0, r1, inj0, inj1)
        } else {
            (r1, r0, inj1, inj0)
        };
        hf.record(
            r,
            &mw,
            &s,
            1e-6,
            ri,
            Some(Combine { out, inj: ii }),
            ro,
            mixed,
            io,
        );
    });
    time("fused part A only (hc_down, last-WG reduce)", &|r, i| {
        let (ri, ii) = if i % 2 == 0 { (r0, inj0) } else { (r1, inj1) };
        hf.record_part(
            r,
            &mw,
            &s,
            1e-6,
            ri,
            Some(Combine { out, inj: ii }),
            0,
            0,
            0,
            true,
        );
    });
    time("fused part B only (hc_up)", &|r, i| {
        let (ri, ro, ii, io) = if i % 2 == 0 {
            (r0, r1, inj0, inj1)
        } else {
            (r1, r0, inj1, inj0)
        };
        hf.record_part(
            r,
            &mw,
            &s,
            1e-6,
            ri,
            Some(Combine { out, inj: ii }),
            ro,
            mixed,
            io,
            false,
        );
    });
    let hc = Hc::new(&g).unwrap();
    let hs = HcScratch {
        xn,
        li,
        lo: a2(256 * 4),
        g: a2(8192 * 4),
    };
    time("old unfused mixer (5 dispatches) + combine", &|r, _| {
        hc.record_mix(r, &mv, &mw, &hs, 1e-6, r0, mixed, inj0);
        r.barrier();
        hc.record_combine(r, r0, out, inj0);
    });
    hc.destroy(&g);
    st_destroy(&g, hf, mv, pf);
    g.free(ar.buffer);
    g.free(ar2.buffer);
    dw.free(&g);
}

fn st_destroy(g: &Gpu, hf: engine::hc::HcFused, mv: MatVec, pf: engine::hc::Prefetch) {
    hf.destroy(g);
    mv.destroy(g);
    pf.destroy(g);
}

/// Multi-column fused mixer (TODO 6.3): 4 columns in one call must equal 4 single-column calls bit for bit
/// (residual, mixed, inject), with and without the folded combine, for every weight-type combination;
/// then span-timed chains over all block mixers for 1..4 columns (cold weights).
/// `cargo test -p engine --release --test hc hc_fused_cols -- --ignored --nocapture`
#[test]
#[ignore = "needs the GPU"]
fn hc_fused_cols() {
    use engine::hc::{Combine, HcFused, HcFusedScratch};
    const C: u64 = 4;
    let mp = gguf::locate::model_path();
    let m = gguf::Model::open(&mp).unwrap();
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &m, 1 << 30).unwrap();
    let hf = HcFused::new(&g).unwrap();
    let mut st = Staging::new(&g, 1 << 20).unwrap();
    // every buffer holds C columns back to back; nothing below indexes past column C - 1
    let mut ar = g.arena(Heap::Bar, 2 << 20).unwrap();
    let mut a = |n: u64| ar.alloc(C * n).unwrap().addr;
    let s = HcFusedScratch {
        part: a(HcFusedScratch::BYTES[0]),
        counter: a(HcFusedScratch::BYTES[1]),
        fin: a(HcFusedScratch::BYTES[2]),
    };
    let (res_in, out, inj_prev) = (a(8192 * 4), a(2048 * 4), a(16));
    // outputs of the single-column calls (1) and of the multi-column call (4)
    let (ro1, mx1, ij1) = (a(8192 * 4), a(2048 * 4), a(16));
    let (ro4, mx4, ij4) = (a(8192 * 4), a(2048 * 4), a(16));
    let base = ar.buffer.addr;
    let mut seed = 7u32;
    let mut rnd = |n: u64, scale: f32| -> Vec<u8> {
        (0..C * n)
            .flat_map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (((seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * scale).to_le_bytes()
            })
            .collect()
    };
    st.upload(&g, &ar.buffer, s.counter - base, &[0u8; 16])
        .unwrap();
    st.upload(&g, &ar.buffer, res_in - base, &rnd(8192, 4.0))
        .unwrap();
    st.upload(&g, &ar.buffer, out - base, &rnd(2048, 2.0))
        .unwrap();
    st.upload(&g, &ar.buffer, inj_prev - base, &rnd(4, 3.0))
        .unwrap();
    st.flush(&g).unwrap();
    let read = |a: u64, n: u64| {
        let mut b = vec![0u8; (C * n * 4) as usize];
        g.download(&ar.buffer, a - base, &mut b).unwrap();
        b
    };
    let eps = 1e-6;
    let mut n = 0;
    for name in [
        "blk.0.hc_attn",
        "blk.0.hc_ffn",
        "blk.7.hc_attn",
        "blk.39.hc_ffn",
        "blk.40.hc_attn",
        "blk.40.hc_ffn",
        "blk.40.nextn.hc_head",
        "output_hc",
    ] {
        let mw = MixerW::from_weights(&dw, name);
        for with_comb in [false, true] {
            let comb = |c: u64| {
                with_comb.then_some(Combine {
                    out: out + c * 2048 * 4,
                    inj: inj_prev + c * 16,
                })
            };
            for c in 0..C {
                let mut rec = g.record(false).unwrap();
                hf.record(
                    &mut rec,
                    &mw,
                    &s,
                    eps,
                    res_in + c * 8192 * 4,
                    comb(c),
                    ro1 + c * 8192 * 4,
                    mx1 + c * 2048 * 4,
                    ij1 + c * 16,
                );
                rec.barrier_host();
                g.run(&rec.finish().unwrap()).unwrap();
            }
            let mut rec = g.record(false).unwrap();
            hf.record_cols(
                &mut rec,
                &mw,
                &s,
                eps,
                res_in,
                comb(0),
                ro4,
                mx4,
                ij4,
                C as u32,
            );
            rec.barrier_host();
            g.run(&rec.finish().unwrap()).unwrap();
            let same = [
                read(ro1, 8192) == read(ro4, 8192),
                read(mx1, 2048) == read(mx4, 2048),
                mw.n_inj == 0 || read(ij1, 4) == read(ij4, 4),
            ];
            // HC_NOCHECK=1: timing of deliberately broken kernel variants (ablation experiments)
            if std::env::var("HC_NOCHECK").is_ok() {
                continue;
            }
            let mx = f32s(&read(mx4, 2048));
            assert!(mx.iter().all(|v| v.is_finite()) && mx.iter().any(|&v| v != 0.0));
            println!(
                "{name:<22} down {} up {} combine {with_comb:<5}: residual / mixed / inject bit-identical: {same:?}",
                mw.down_ty, mw.up_ty
            );
            assert!(same.iter().all(|&b| b), "{name}");
            n += 1;
        }
    }
    println!("{n} cases, 4 columns bit-identical to single-column calls");
    // timing: all 80 block mixers in a chain (cold weights), with combine, 1..4 columns
    let mws: Vec<MixerW> = (0..40)
        .flat_map(|il| {
            ["hc_attn", "hc_ffn"].map(|k| MixerW::from_weights(&dw, &format!("blk.{il}.{k}")))
        })
        .collect();
    let mut line = String::from("fused mixer + combine, us per mixer (cold):");
    for cols in 1..=C as u32 {
        let mut rec = g.record_span().unwrap();
        for mw in &mws {
            hf.record_cols(
                &mut rec,
                mw,
                &s,
                eps,
                res_in,
                Some(Combine { out, inj: inj_prev }),
                ro4,
                mx4,
                ij4,
                cols,
            );
            rec.barrier();
        }
        let c = rec.finish().unwrap();
        // minimum of 25 runs (the desktop shares the card)
        let mut v: Vec<f64> = (0..25)
            .map(|_| g.run(&c).unwrap().unwrap().total_us)
            .collect();
        v.sort_by(f64::total_cmp);
        line += &format!("  {cols} col: {:.2}", v[0] / mws.len() as f64);
    }
    println!("{line}");
    st.destroy(&g);
    hf.destroy(&g);
    g.free(ar.buffer);
    dw.free(&g);
}

/// TODO K5: the fused mixer kernels with every load issued before the first wait (`hc_down_q8_0`,
/// `hc_up_q6_k`) against their first forms (`HcShape::xp`, `kernels/xp_hc_*.comp`): `fin`, residual,
/// mixed and inject bit for bit for every mixer with Q8_0 down weights (80 block mixers, `output_hc`), 1–4
/// columns, with and without the folded combine, at 4 … 8 rows per workgroup. Then timing, every form in
/// turn per pass (3 passes): cold chains over the 80 block mixers (µs per mixer, minimum of 25), and hot
/// chains of 100 (one mixer: part A alone, part B alone, the pair — TODO 5.5 found the pair 7.5 µs dearer
/// than its parts).
/// `cargo test -p engine --release --test hc hc_xp_same_bits -- --ignored --nocapture`
#[test]
#[ignore = "needs the GPU"]
fn hc_xp_same_bits() {
    use engine::hc::{Combine, HcFused, HcFusedScratch, HcShape};
    const C: u64 = 4;
    let mp = gguf::locate::model_path();
    let m = gguf::Model::open(&mp).unwrap();
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &m, 1 << 30).unwrap();
    let mut hf = HcFused::new(&g).unwrap();
    let mut st = Staging::new(&g, 1 << 20).unwrap();
    let mut ar = g.arena(Heap::Bar, 2 << 20).unwrap();
    let mut a = |n: u64| ar.alloc(C * n).unwrap().addr;
    let s = HcFusedScratch {
        part: a(HcFusedScratch::BYTES[0]),
        counter: a(HcFusedScratch::BYTES[1]),
        fin: a(HcFusedScratch::BYTES[2]),
    };
    let (res_in, out, inj_prev) = (a(8192 * 4), a(2048 * 4), a(16));
    let (ro, mx, ij) = (a(8192 * 4), a(2048 * 4), a(16));
    let base = ar.buffer.addr;
    let mut seed = 11u32;
    let mut rnd = |n: u64, scale: f32| -> Vec<u8> {
        (0..C * n)
            .flat_map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (((seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * scale).to_le_bytes()
            })
            .collect()
    };
    st.upload(&g, &ar.buffer, s.counter - base, &[0u8; 16])
        .unwrap();
    st.upload(&g, &ar.buffer, res_in - base, &rnd(8192, 4.0))
        .unwrap();
    st.upload(&g, &ar.buffer, out - base, &rnd(2048, 2.0))
        .unwrap();
    st.upload(&g, &ar.buffer, inj_prev - base, &rnd(4, 3.0))
        .unwrap();
    st.flush(&g).unwrap();
    let read = |a: u64, n: u64| {
        let mut b = vec![0u8; (C * n * 4) as usize];
        g.download(&ar.buffer, a - base, &mut b).unwrap();
        b
    };
    let eps = 1e-6;
    let xp = HcShape {
        xp: true,
        ..HcShape::DEFAULT
    };
    let news: Vec<HcShape> = [6, 4, 5, 8]
        .map(|r| HcShape {
            down_rpg: r,
            ..HcShape::DEFAULT
        })
        .to_vec();
    // the MTP block's mixers (blk.40, Q5_K) run the same kernels under both forms
    let mut names: Vec<String> = (0..40)
        .flat_map(|il| ["hc_attn", "hc_ffn"].map(|k| format!("blk.{il}.{k}")))
        .collect();
    names.push("output_hc".into());
    let mut cases = 0;
    for name in &names {
        let mw = MixerW::from_weights(&dw, name);
        assert_eq!(mw.down_ty, gguf::GgmlType::Q8_0, "{name}");
        for with_comb in [false, true] {
            let comb = with_comb.then_some(Combine { out, inj: inj_prev });
            for cols in 1..=C as u32 {
                let run = |hf: &HcFused| {
                    let mut rec = g.record(false).unwrap();
                    rec.fill(&ar.buffer, ro - base, C * 8192 * 4, 0);
                    rec.fill(&ar.buffer, mx - base, C * 2048 * 4, 0);
                    rec.fill(&ar.buffer, ij - base, C * 16, 0);
                    rec.fill(&ar.buffer, s.fin - base, C * 264 * 4, 0);
                    rec.barrier();
                    hf.record_cols(&mut rec, &mw, &s, eps, res_in, comb, ro, mx, ij, cols);
                    rec.barrier_host();
                    g.run(&rec.finish().unwrap()).unwrap();
                    [
                        read(s.fin, 264),
                        read(ro, 8192),
                        read(mx, 2048),
                        read(ij, 4),
                    ]
                };
                hf.shape = xp;
                let want = run(&hf);
                let mx0 = f32s(&want[2]);
                let c = cols as usize;
                assert!(mx0[..2048 * c].iter().all(|v| v.is_finite()));
                assert!(mx0[..2048 * c].iter().any(|&v| v != 0.0), "{name}");
                for sh in &news {
                    hf.shape = *sh;
                    let got = run(&hf);
                    let same: Vec<bool> = (0..4).map(|i| got[i] == want[i]).collect();
                    assert!(
                        same.iter().all(|&b| b),
                        "{name} combine {with_comb} cols {cols} rows per workgroup {}: fin / residual / mixed / inject equal {same:?}",
                        sh.down_rpg
                    );
                    cases += 1;
                }
            }
        }
    }
    println!(
        "{cases} cases ({} mixers × combine on / off × 1–4 columns × rows per workgroup 6 / 4 / 5 / 8): fin, residual, mixed and inject bit-identical to the first forms",
        names.len()
    );

    // timing
    let mws: Vec<MixerW> = (0..40)
        .flat_map(|il| {
            ["hc_attn", "hc_ffn"].map(|k| MixerW::from_weights(&dw, &format!("blk.{il}.{k}")))
        })
        .collect();
    let mut forms = vec![("xp", xp)];
    forms.extend(news.iter().map(|sh| ("new", *sh)));
    let comb = Some(Combine { out, inj: inj_prev });
    let (r0, r1, i0, i1) = (res_in, ro, inj_prev, ij);
    let min_of = |c: &gpu::Commands, n: usize| {
        let mut v: Vec<f64> = (0..n)
            .map(|_| g.run(c).unwrap().unwrap().total_us)
            .collect();
        v.sort_by(f64::total_cmp);
        v[0]
    };
    for pass in 0..3 {
        for (label, sh) in &forms {
            hf.shape = *sh;
            let mut line = format!(
                "pass {pass} {label:<3} rpg {} cold chain, us per mixer:",
                sh.down_rpg
            );
            for cols in 1..=C as u32 {
                let mut rec = g.record_span().unwrap();
                for mw in &mws {
                    hf.record_cols(&mut rec, mw, &s, eps, res_in, comb, ro, mx, ij, cols);
                    rec.barrier();
                }
                let c = rec.finish().unwrap();
                line += &format!("  {cols}: {:.2}", min_of(&c, 25) / mws.len() as f64);
            }
            // hot chains of one mixer; residual and inject alternate so part B never reads what it writes
            let mw = &mws[10];
            let n = 100;
            let hot = |what: u8| {
                let mut rec = g.record_span().unwrap();
                for i in 0..n {
                    let (ri, ro_, ii, io) = if i % 2 == 0 {
                        (r0, r1, i0, i1)
                    } else {
                        (r1, r0, i1, i0)
                    };
                    let cb = Some(Combine { out, inj: ii });
                    match what {
                        0 => hf.record_part(&mut rec, mw, &s, eps, ri, cb, 0, 0, 0, true),
                        1 => hf.record_part(&mut rec, mw, &s, eps, ri, cb, ro_, mx, io, false),
                        _ => hf.record(&mut rec, mw, &s, eps, ri, cb, ro_, mx, io),
                    }
                    rec.barrier();
                }
                let c = rec.finish().unwrap();
                min_of(&c, 9) / n as f64
            };
            let (pa, pb, pair) = (hot(0), hot(1), hot(2));
            line += &format!(
                "  | hot: A {pa:.2}  B {pb:.2}  A + B {pair:.2} (pair − parts {:+.2})",
                pair - pa - pb
            );
            println!("{line}");
        }
    }
    st.destroy(&g);
    hf.destroy(&g);
    g.free(ar.buffer);
    dw.free(&g);
}
