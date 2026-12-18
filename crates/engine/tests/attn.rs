//! Attention layer on the GPU vs the CPU oracle (`reference`, Act::F32 with F16 KV), the 10 trunk attention
//! layers and the MTP block (40). Prompt: the first `ATTN_TOKENS` (default 2600) tokens of
//! `bench/workloads/long.txt`, so the last ~550 tokens run with an active top-512 block selection.
//! Each layer runs token by token from an empty cache with the oracle's traced input (`hc_mixed-N#0`);
//! the cache, ring and pooled keys stay on the device between tokens.
//! `cargo test -p engine --release --test attn -- --ignored --nocapture`

use engine::attn::{AttnCache, AttnKernels, AttnScratch, AttnW, TOP_BLOCKS};
use engine::matvec::MatVec;
use engine::weights::load;
use gpu::{Gpu, Heap, Staging};
use rayon::prelude::*;
use reference::{KvFmt, Logits, MtpState, Opts, Reference, State, Trace};
use std::time::Instant;

/// rel-L2 tolerance per tensor (f32 GPU math vs the f64-accumulating oracle).
const TOL: f64 = 2e-6;
/// Sanity bound for values downstream of the f16 cache vs the oracle (scores, gated attention, output).
/// K/V, raw and pooled indexer keys are f16 in both, but GPU and oracle differ by ~1e-7 before rounding,
/// so an element sometimes rounds one f16 ulp apart (~5e-4 relative on that element). These values are
/// therefore checked strictly (`TOL`) against CPU recomputations from the GPU's own inputs (score and
/// top-k kernels, sparse attention + combine + gate), and against the oracle only for structural errors
/// (which are O(1)); the measured worst case is printed.
const TOL_F16_ORACLE: f64 = 1e-3;
/// Cache cells allocated for the test.
const CTX: u32 = 4096;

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
fn u32s(b: &[u8]) -> Vec<u32> {
    b.chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}
fn f16s(b: &[u8]) -> Vec<u16> {
    b.chunks_exact(2)
        .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
        .collect()
}
fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Compares an f16 cache plane with f16-rounded oracle values: (elements that differ, rel-L2 of the
/// decoded planes). Per-element ulp counts mislead near zero, where 1e-7 of the vector norm is many ulps.
fn f16_diff(gpu: &[u16], want: &[f32]) -> (usize, f64) {
    assert_eq!(gpu.len(), want.len());
    let w16: Vec<u16> = want
        .iter()
        .map(|&v| reference::ops::f32_to_f16(v))
        .collect();
    let n = gpu.iter().zip(&w16).filter(|(a, b)| a != b).count();
    let dec = |v: &[u16]| {
        v.iter()
            .map(|&h| quant::f16_to_f32(h))
            .collect::<Vec<f32>>()
    };
    (n, rel_l2(&dec(gpu), &dec(&w16)))
}

/// Per token: GPU q, qf, selected blocks, gated output.
type Kept = (Vec<f32>, Vec<f32>, Vec<u32>, Vec<f32>);

/// Reference block scores from the GPU's own indexer queries and f16 pooled keys (f64 dots).
fn scores_from(iq: &[f32], pooled: &[u16], nv: usize) -> Vec<f32> {
    (0..nv)
        .map(|b| {
            let mut s = 0f32;
            for hh in 0..4 {
                let d: f64 = (0..128)
                    .map(|i| {
                        iq[hh * 128 + i] as f64 * quant::f16_to_f32(pooled[b * 128 + i]) as f64
                    })
                    .sum();
                s += (d as f32).max(0.0);
            }
            s / (128f32).sqrt()
        })
        .collect()
}

/// Gated attention of one token from GPU inputs: q [16 × 256], gate logits (qf), cells, f16 K/V planes.
fn attn_from(q: &[f32], qf: &[f32], cells: &[usize], kc: &[u16], vc: &[u16]) -> Vec<f32> {
    let mut o = vec![0f32; 4096];
    for h in 0..16 {
        let j = h / 8;
        let qh = &q[h * 256..(h + 1) * 256];
        let row =
            |pl: &[u16], c: usize, i: usize| quant::f16_to_f32(pl[(c * 2 + j) * 256 + i]) as f64;
        let sc: Vec<f32> = cells
            .iter()
            .map(|&c| ((0..256).map(|i| qh[i] as f64 * row(kc, c, i)).sum::<f64>() as f32) / 16.0)
            .collect();
        let mx = sc.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
        let e: Vec<f64> = sc.iter().map(|&v| ((v - mx) as f64).exp()).collect();
        let sum: f64 = e.iter().sum();
        for i in 0..256 {
            let a: f64 = cells.iter().zip(&e).map(|(&c, &p)| p * row(vc, c, i)).sum();
            let g = qf[512 * h + 256 + i];
            o[h * 256 + i] = (a / sum) as f32 * (1.0 / (1.0 + (-g).exp()));
        }
    }
    o
}

/// The reference's selection rule: k best scores, lower index on ties, returned ascending.
fn top_k(sc: &[f32], k: usize) -> Vec<u32> {
    let mut idx: Vec<usize> = (0..sc.len()).collect();
    idx.sort_by(|&x, &y| sc[y].total_cmp(&sc[x]).then(x.cmp(&y)));
    let mut v: Vec<u32> = idx[..k].iter().map(|&b| b as u32).collect();
    v.sort_unstable();
    v
}

#[test]
#[ignore = "needs the GPU"]
fn attn_vs_reference() {
    let mp = gguf::locate::model_path();
    let w = model::Weights::open(&mp).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let text = gguf::locate::prompt("long");
    let n_want: usize = std::env::var("ATTN_TOKENS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2600);
    let mut ids = tok.encode(&text, true);
    ids.truncate(n_want);
    let t_n = ids.len();
    assert!((t_n as u32) < CTX);

    let layers: Vec<usize> = (0..40)
        .filter(|&il| !w.cfg.is_recurrent(il))
        .chain([40])
        .collect();
    let bases = [
        "hc_mixed",
        "Qcur",
        "Kcur",
        "Vcur",
        "indexer_q",
        "indexer_score_ours",
        "indexer_topk_ours",
        "indexer_pool_k_new",
        "attn_gated",
        "attn_output",
        "indexer_k_raw",
    ];
    let only: Vec<String> = layers
        .iter()
        .flat_map(|il| bases.iter().map(move |b| format!("{b}-{il}")))
        .collect();
    let r = Reference::new(
        &w,
        Opts {
            kv: KvFmt::F16,
            ..Opts::default()
        },
    );
    let t0 = Instant::now();
    let mut tr = Trace::all();
    tr.only = only.clone();
    let o = r.forward(&mut State::new(&w), &ids, Logits::None, &mut tr);
    let mut tm = Trace::all();
    tm.only = only;
    r.forward_mtp(
        &mut MtpState::default(),
        &ids[1..],
        &o.h_nextn[..(t_n - 1) * 8192],
        Logits::None,
        &mut tm,
    );
    println!(
        "oracle: {t_n} tokens in {:.0} s",
        t0.elapsed().as_secs_f64()
    );

    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &w.model, 1 << 30).unwrap();
    let mv = MatVec::new(&g).unwrap();
    let ak = AttnKernels::new(&g).unwrap();
    let mut st = Staging::new(&g, 1 << 22).unwrap();
    let mut ar = g.arena(Heap::Bar, 32 << 20).unwrap();
    let a: Vec<u64> = AttnScratch::bytes(CTX)
        .iter()
        .map(|&b| ar.alloc(b).unwrap().addr)
        .collect();
    let s = AttnScratch {
        qf: a[0],
        kf: a[1],
        vf: a[2],
        ikf: a[3],
        iqf: a[4],
        q: a[5],
        iq: a[6],
        score: a[7],
        sel: a[8],
        part: a[9],
        o: a[10],
    };
    let cache = AttnCache::plain(
        CTX,
        ar.alloc(AttnCache::bytes(CTX, false)).unwrap().addr,
        false,
    );
    let step = ar.alloc(256).unwrap().addr;
    let x = ar.alloc(2048 * 4).unwrap().addr;
    let out = ar.alloc(2048 * 4).unwrap().addr;
    let base = ar.buffer.addr;
    let off = |a: u64| a - base;
    let read_b = |a: u64, n: usize| {
        let mut b = vec![0u8; n];
        g.download(&ar.buffer, off(a), &mut b).unwrap();
        b
    };
    let read = |a: u64, n: usize| f32s(&read_b(a, n * 4));
    let nan = bytes(&vec![f32::NAN; 4096]);
    let eps = w.cfg.rms_eps;
    let rope_base = w.cfg.rope_freq_base as f32;

    // q, indexer q, scores (kernel), gated attention, output, scores vs oracle
    let names = [
        "pool (kernel)",
        "raw key",
        "q",
        "iq",
        "score",
        "attn (kernel)",
        "gated-vs-oracle",
        "out-vs-oracle",
        "score-vs-oracle",
    ];
    let mut worst = [0f64; 9];
    let mut raw_flips = 0usize;
    let mut selected = 0;
    let mut swaps = 0;
    let mut f16_flips = [0usize; 3];
    let mut cache_worst = [0f64; 3];
    let mut cells = [0usize; 3];
    let t1 = Instant::now();
    for &il in &layers {
        let (trc, n_tok) = if il < 40 { (&tr, t_n) } else { (&tm, t_n - 1) };
        let get = |k: &str, occ: usize| {
            trc.map
                .get(&format!("{k}-{il}#{occ}"))
                .unwrap_or_else(|| panic!("trace {k}-{il}#{occ} missing"))
        };
        let xin = get("hc_mixed", 0);
        let (q, iq, sc) = (
            get("Qcur", 0),
            get("indexer_q", 0),
            get("indexer_score_ours", 0),
        );
        let (gated, ao) = (get("attn_gated", 0), get("attn_output", 0));
        let topk = trc.map.get(&format!("indexer_topk_ours-{il}#0"));
        let aw = AttnW::from_weights(&dw, il);
        let ikn = quant::dequantize_rows(
            &w.model,
            w.model
                .tensor(&format!("blk.{il}.indexer.k_norm.weight"))
                .unwrap(),
            0,
            1,
        );
        g.once(|r| r.fill(&ar.buffer, off(cache.base), AttnCache::bytes(CTX, false), 0))
            .unwrap();
        let mut rec = g.record(false).unwrap();
        ak.record(&mut rec, &mv, &aw, &s, &cache, eps, rope_base, step, x, out);
        rec.barrier_host();
        let cmd = rec.finish().unwrap();
        let (mut sc_off, mut tk_off) = (0usize, 0usize);
        // per token: GPU q, qf, selected blocks, gated output (attention kernels checked after the layer)
        let mut kept: Vec<Kept> = Vec::with_capacity(n_tok);
        for t in 0..n_tok {
            let nv = (t + 1) / 4;
            st.upload(&g, &ar.buffer, off(step), &(t as u32).to_le_bytes())
                .unwrap();
            st.upload(
                &g,
                &ar.buffer,
                off(x),
                &bytes(&xin[t * 2048..(t + 1) * 2048]),
            )
            .unwrap();
            for (a, n) in [(s.q, 4096), (s.iq, 512), (s.o, 4096), (out, 2048)] {
                st.upload(&g, &ar.buffer, off(a), &nan[..n * 4]).unwrap();
            }
            st.flush(&g).unwrap();
            g.run(&cmd).unwrap();

            let (gq, giq, go) = (read(s.q, 4096), read(s.iq, 512), read(s.o, 4096));
            let mut e = [
                rel_l2(&gq, &q[t * 4096..(t + 1) * 4096]),
                rel_l2(&giq, &iq[t * 512..(t + 1) * 512]),
                0.0,
                rel_l2(&go, &gated[t * 4096..(t + 1) * 4096]),
                rel_l2(&read(out, 2048), &ao[t * 2048..(t + 1) * 2048]),
                0.0,
            ];
            let mut gsc = Vec::new();
            if nv > 0 {
                gsc = read(s.score, nv);
                let pooled = f16s(&read_b(cache.pooled(), nv * 256));
                e[2] = rel_l2(&gsc, &scores_from(&giq, &pooled, nv));
                e[5] = rel_l2(&gsc, &sc[sc_off..sc_off + nv]);
            }
            sc_off += nv;
            let nsel = u32s(&read_b(s.nsel(), 4))[0] as usize;
            let sel = u32s(&read_b(s.sel, nsel * 4));
            // the attention output is compared strictly only when both picked the same cells
            let mut same_cells = true;
            if nv > TOP_BLOCKS as usize {
                let want: Vec<u32> = topk.unwrap()[tk_off..tk_off + TOP_BLOCKS as usize]
                    .iter()
                    .map(|&v| v as u32)
                    .collect();
                tk_off += TOP_BLOCKS as usize;
                assert_eq!(nsel, TOP_BLOCKS as usize);
                // exact: the kernel applies the reference's rule to the GPU's scores
                assert_eq!(
                    sel,
                    top_k(&gsc, TOP_BLOCKS as usize),
                    "layer {il} token {t}: top-k kernel"
                );
                if sel != want {
                    let diff = sel.iter().filter(|b| !want.contains(b)).count();
                    assert!(
                        diff <= 2,
                        "layer {il} token {t}: {diff} blocks differ from the oracle"
                    );
                    swaps += 1;
                    same_cells = false;
                }
                selected += 1;
            } else {
                assert_eq!(
                    sel,
                    (0..nv as u32).collect::<Vec<_>>(),
                    "layer {il} token {t}"
                );
            }
            for (i, wi) in [(0, 2), (1, 3), (2, 4), (5, 8)] {
                worst[wi] = worst[wi].max(e[i]);
            }
            if same_cells {
                worst[6] = worst[6].max(e[3]);
                worst[7] = worst[7].max(e[4]);
            }
            // raw indexer key: f32 projection vs the oracle, f16 ring entry vs the rounded oracle
            let kraw = &get("indexer_k_raw", 0)[t * 128..(t + 1) * 128];
            worst[1] = worst[1].max(rel_l2(&read(s.ikf, 128), kraw));
            let ring = f16s(&read_b(cache.ring(), 8 * 256));
            raw_flips += ring[(t % 8) * 128..(t % 8 + 1) * 128]
                .iter()
                .zip(kraw)
                .filter(|(g, w)| **g != reference::ops::f32_to_f16(**w))
                .count();
            // pooling kernel vs the CPU formula on the GPU's own ring keys
            if (t + 1) % 4 == 0 {
                let b = (t + 1) / 4 - 1;
                let mut m = vec![0f32; 128];
                for r in 0..4 {
                    let slot = (t - 3 + r) % 8;
                    for i in 0..128 {
                        m[i] += quant::f16_to_f32(ring[slot * 128 + i]);
                    }
                }
                m.iter_mut().for_each(|v| *v /= 4.0);
                let mut want = reference::ops::rms_norm(&m, Some(&ikn), eps);
                reference::ops::rope_apply(
                    &mut want,
                    &reference::ops::rope_cache((4 * b) as f32, 64, rope_base),
                );
                let gp = f16s(&read_b(cache.pooled() + b as u64 * 256, 256));
                let (nf, ep) = f16_diff(&gp, &want);
                worst[0] = worst[0].max(ep);
                // exact up to a rare rounding tie at the f16 cut (≤ 2 of 128 elements)
                assert!(
                    nf <= 2,
                    "layer {il} block {b}: pooling kernel, {nf} flips, rel {ep:e}"
                );
            }
            let ok = e[..3].iter().all(|&v| v <= TOL)
                && (!same_cells || (e[3] <= TOL_F16_ORACLE && e[4] <= TOL_F16_ORACLE))
                && e[5] <= TOL_F16_ORACLE;
            assert!(ok, "layer {il} token {t}: {e:?}");
            kept.push((gq, read(s.qf, 8192), sel, go));
        }
        // cache contents vs the oracle's rounded keys / values / pooled keys
        let kc = f16s(&read_b(cache.k(), n_tok * 1024));
        let vc = f16s(&read_b(cache.v(), n_tok * 1024));
        // attention kernels (sparse + combine + gate) vs a CPU softmax over the GPU's own inputs
        let ea = kept
            .par_iter()
            .enumerate()
            .map(|(t, (gq, gqf, sel, go))| {
                let nv = (t + 1) / 4;
                let mut cells: Vec<usize> = sel
                    .iter()
                    .flat_map(|&b| b as usize * 4..b as usize * 4 + 4)
                    .collect();
                cells.extend(nv * 4..=t);
                rel_l2(go, &attn_from(gq, gqf, &cells, &kc, &vc))
            })
            .reduce(|| 0.0, f64::max);
        worst[5] = worst[5].max(ea);
        assert!(ea <= TOL, "layer {il}: attention kernels {ea:e}");
        let nb = n_tok / 4;
        let pc = f16s(&read_b(cache.pooled(), nb * 256));
        for (i, (gv, want)) in [
            (&kc, get("Kcur", 1)),
            (&vc, get("Vcur", 0)),
            (&pc, get("indexer_pool_k_new", 0)),
        ]
        .into_iter()
        .enumerate()
        {
            let (n, e) = f16_diff(gv, &want[..gv.len()]);
            assert!(
                e <= TOL_F16_ORACLE,
                "layer {il} cache {i}: {n} elements differ, rel-L2 {e:e}"
            );
            f16_flips[i] += n;
            cache_worst[i] = cache_worst[i].max(e);
            cells[i] += gv.len();
        }
    }
    let summary: Vec<String> = names
        .iter()
        .zip(worst)
        .map(|(n, v)| format!("{n} {v:.1e}"))
        .collect();
    println!(
        "{} attention layers × {t_n} tokens ({:.0} s): worst rel-L2 {}; {selected} token-layers with an \
         active top-{TOP_BLOCKS} selection, {swaps} differ from the oracle by a boundary swap",
        layers.len(),
        t1.elapsed().as_secs_f64(),
        summary.join(", ")
    );
    println!("raw indexer keys that round to a different f16: {raw_flips}");
    println!(
        "f16 cache entries that differ from the rounded oracle: K {}/{} (rel-L2 {:.1e}), V {}/{} ({:.1e}), \
         pooled {}/{} ({:.1e})",
        f16_flips[0],
        cells[0],
        cache_worst[0],
        f16_flips[1],
        cells[1],
        cache_worst[1],
        f16_flips[2],
        cells[2],
        cache_worst[2]
    );

    // timing of one layer at the last position (cache full of this prompt), replayed
    let aw = AttnW::from_weights(&dw, layers[0]);
    let mut rec = g.record(true).unwrap();
    ak.record(&mut rec, &mv, &aw, &s, &cache, eps, rope_base, step, x, out);
    let c = rec.finish().unwrap();
    let mut tot: Vec<f64> = (0..20)
        .map(|_| g.run(&c).unwrap().unwrap().total_us)
        .collect();
    tot.sort_by(f64::total_cmp);
    let tm = g.run(&c).unwrap().unwrap();
    println!(
        "one attention layer at position {}: {:.1} us (median of 20, hot cache); per op: {:?}",
        t_n - 2,
        tot[10],
        tm.each
    );

    st.destroy(&g);
    ak.destroy(&g);
    mv.destroy(&g);
    g.free(ar.buffer);
    dw.free(&g);
}

/// TODO K4: the new `attn_topk` / `attn_combine` against the first forms (`ATTN_XP=1`,
/// `kernels/xp_attn_*.comp`) bit for bit, and both against the CPU rule (top-k: `top_k`, exact; combine:
/// f64, `TOL`), on synthetic inputs: top-k at 1–4 columns and nv from 513 to 32,768 (context 131072) with
/// spread scores, few levels (ties at the threshold), all zero, few positives, ascending, descending and
/// random bit patterns over the whole non-negative f32 range; combine at 1–4 columns with 1 … 33 filled
/// chunks (empty ones carry NaN in l and acc, which both forms must skip). Then hot chains of each form.
/// `cargo test -p engine --release --test attn attn_xp_same_bits -- --ignored --nocapture`
#[test]
#[ignore = "needs the GPU"]
fn attn_xp_same_bits() {
    use engine::attn::N_CHUNKS;
    const C: u64 = 4;
    const STRIDE: u32 = 32768;
    let k = TOP_BLOCKS as usize;
    let nch = N_CHUNKS as usize;
    let g = Gpu::new().unwrap();
    let forms = [
        AttnKernels::with_xp(&g, true).unwrap(),
        AttnKernels::with_xp(&g, false).unwrap(),
    ];
    assert!(forms[0].xp && !forms[1].xp);
    let mut st = Staging::new(&g, 1 << 22).unwrap();
    let mut ar = g.arena(Heap::Bar, 8 << 20).unwrap();
    let mut a = |n: u64| ar.alloc(n).unwrap().addr;
    let step = a(256);
    let score = a(C * STRIDE as u64 * 4);
    let sel_words = C * (k as u64 + 4);
    let sel = a(sel_words * 4);
    let part_n = C as usize * 16 * nch * 258;
    let part = a(part_n as u64 * 4);
    let qf = a(C * 8192 * 4);
    let o = a(C * 4096 * 4);
    let base = ar.buffer.addr;
    let mut seed = 7u32;
    let mut rnd = move || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 8) as f32 / (1u32 << 24) as f32
    };
    let put = |st: &mut Staging, at: u64, b: &[u8]| {
        st.upload(&g, &ar.buffer, at - base, b).unwrap();
        st.flush(&g).unwrap();
    };
    let read = |at: u64, n: usize| {
        let mut b = vec![0u8; n * 4];
        g.download(&ar.buffer, at - base, &mut b).unwrap();
        b
    };

    // top-k
    let dists = [
        "spread",
        "levels",
        "zero",
        "few",
        "ascending",
        "descending",
        "bits",
    ];
    let positions = [2051u32, 2595, 4099, 4100, 8191, 20000, 65532, 131068];
    let mut cases = 0;
    for (di, dist) in dists.iter().enumerate() {
        for &pos in &positions {
            let n = C as usize * STRIDE as usize;
            let sc: Vec<f32> = (0..n)
                .map(|i| {
                    let b = i % STRIDE as usize;
                    match di {
                        // like the indexer: Σ of 4 relu terms, 1/16 of the blocks exactly 0
                        0 => (0..4).map(|_| (rnd() - 0.5).max(0.0)).sum::<f32>() * 3.0,
                        1 => (rnd() * 8.0).floor() * 0.25,
                        2 => 0.0,
                        3 => {
                            if rnd() < 300.0 / 8192.0 {
                                rnd() + 0.01
                            } else {
                                0.0
                            }
                        }
                        4 => b as f32 * 1e-3,
                        5 => (STRIDE as usize - b) as f32 * 1e-3,
                        _ => f32::from_bits((rnd() * 2139095039.0) as u32),
                    }
                })
                .collect();
            assert!(sc.iter().all(|v| v.is_finite() && *v >= 0.0));
            put(&mut st, step, &pos.to_le_bytes());
            put(
                &mut st,
                score,
                &sc.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
            );
            for cols in 1..=C as u32 {
                let run = |ak: &AttnKernels| {
                    let mut rec = g.record(false).unwrap();
                    rec.fill(&ar.buffer, sel - base, sel_words * 4, 0xFFFF_FFFF);
                    rec.barrier();
                    ak.record_topk(&mut rec, step, score, sel, sel + k as u64 * 4, STRIDE, cols);
                    rec.barrier_host();
                    g.run(&rec.finish().unwrap()).unwrap();
                    read(sel, sel_words as usize)
                };
                let want = run(&forms[0]);
                let got = run(&forms[1]);
                assert!(
                    got == want,
                    "top-k {dist} pos {pos} cols {cols}: new form differs from the first form"
                );
                let w = u32s(&want);
                for c in 0..cols as usize {
                    let nv = (pos as usize + c + 1) / 4;
                    let row = &w[c * (k + 4)..][..k + 1];
                    let ref_sel: Vec<u32> = if nv <= k {
                        (0..nv as u32).collect()
                    } else {
                        top_k(&sc[c * STRIDE as usize..][..nv], k)
                    };
                    assert_eq!(
                        row[k] as usize,
                        ref_sel.len(),
                        "{dist} pos {pos} col {c}: count"
                    );
                    assert_eq!(
                        &row[..ref_sel.len()],
                        &ref_sel[..],
                        "{dist} pos {pos} col {c}"
                    );
                }
                cases += 1;
            }
        }
    }
    println!(
        "top-k: {cases} cases ({} distributions × {} positions × 1–4 columns): new = first form bit for bit = the reference rule",
        dists.len(),
        positions.len()
    );

    // combine
    let mut ccases = 0;
    let mut worst = 0f64;
    for filled in [1usize, 2, 9, 17, 32, 33] {
        for same_m in [false, true] {
            let mut pv = vec![0f32; part_n];
            for hc in 0..C as usize * 16 {
                for c in 0..nch {
                    let b = (hc * nch + c) * 258;
                    if c < filled {
                        pv[b] = if same_m { 1.5 } else { (rnd() - 0.5) * 10.0 };
                        pv[b + 1] = 0.5 + rnd() * 40.0;
                        for d in 0..256 {
                            pv[b + 2 + d] = (rnd() - 0.5) * 20.0;
                        }
                    } else {
                        pv[b] = f32::NEG_INFINITY;
                        for d in 0..257 {
                            pv[b + 1 + d] = f32::NAN;
                        }
                    }
                }
            }
            let qv: Vec<f32> = (0..C as usize * 8192)
                .map(|_| (rnd() - 0.5) * 6.0)
                .collect();
            put(&mut st, part, &bytes(&pv));
            put(&mut st, qf, &bytes(&qv));
            for cols in 1..=C as u32 {
                let run = |ak: &AttnKernels| {
                    let mut rec = g.record(false).unwrap();
                    rec.fill(&ar.buffer, o - base, C * 4096 * 4, 0);
                    rec.barrier();
                    ak.record_combine(&mut rec, part, qf, o, cols);
                    rec.barrier_host();
                    g.run(&rec.finish().unwrap()).unwrap();
                    read(o, C as usize * 4096)
                };
                let want = run(&forms[0]);
                let got = run(&forms[1]);
                assert!(
                    got == want,
                    "combine filled {filled} same m {same_m} cols {cols}: new form differs from the first form"
                );
                let ov = f32s(&got);
                let mut rf = vec![0f32; cols as usize * 4096];
                for hc in 0..cols as usize * 16 {
                    let (col, h) = (hc / 16, hc % 16);
                    let ch = |c: usize| &pv[(hc * nch + c) * 258..][..258];
                    let mx = (0..filled)
                        .map(|c| ch(c)[0] as f64)
                        .fold(f64::MIN, f64::max);
                    let gte = qv[8192 * col + 512 * h + 256..][..256].to_vec();
                    for d in 0..256 {
                        let (mut sl, mut sa) = (0f64, 0f64);
                        for c in 0..filled {
                            let e = (ch(c)[0] as f64 - mx).exp();
                            sl += e * ch(c)[1] as f64;
                            sa += e * ch(c)[2 + d] as f64;
                        }
                        let gt = 1.0 / (1.0 + (-(gte[d] as f64)).exp());
                        rf[4096 * col + 256 * h + d] = (sa / sl * gt) as f32;
                    }
                }
                let e = rel_l2(&ov[..cols as usize * 4096], &rf);
                worst = worst.max(e);
                assert!(
                    e < TOL,
                    "combine filled {filled} cols {cols}: rel-L2 {e:.2e} vs f64"
                );
                ccases += 1;
            }
        }
    }
    println!(
        "combine: {ccases} cases (filled chunks 1 / 2 / 9 / 17 / 32 / 33 × spread / equal m × 1–4 columns): new = first form bit for bit; worst rel-L2 vs f64 {worst:.1e}"
    );

    // timing: hot chains of one dispatch, spread scores
    let sc: Vec<f32> = (0..C as usize * STRIDE as usize)
        .map(|_| (0..4).map(|_| (rnd() - 0.5).max(0.0)).sum::<f32>() * 3.0)
        .collect();
    put(&mut st, score, &bytes(&sc));
    let min_of = |c: &gpu::Commands, n: usize| {
        let mut v: Vec<f64> = (0..n)
            .map(|_| g.run(c).unwrap().unwrap().total_us)
            .collect();
        v.sort_by(f64::total_cmp);
        v[0]
    };
    let reps = 50;
    for pass in 0..3 {
        for (fi, ak) in forms.iter().enumerate() {
            let label = if fi == 0 { "xp " } else { "new" };
            for pos in [2595u32, 20000, 65532, 131068] {
                put(&mut st, step, &pos.to_le_bytes());
                let mut line = format!(
                    "pass {pass} {label} top-k nv {:>5}, us per dispatch:",
                    (pos + 1) / 4
                );
                for cols in 1..=C as u32 {
                    let mut rec = g.record_span().unwrap();
                    for _ in 0..reps {
                        ak.record_topk(
                            &mut rec,
                            step,
                            score,
                            sel,
                            sel + k as u64 * 4,
                            STRIDE,
                            cols,
                        );
                        rec.barrier();
                    }
                    let c = rec.finish().unwrap();
                    line += &format!("  {cols}: {:.2}", min_of(&c, 9) / reps as f64);
                }
                println!("{line}");
            }
            let mut line = format!("pass {pass} {label} combine, us per dispatch:");
            for cols in 1..=C as u32 {
                let mut rec = g.record_span().unwrap();
                for _ in 0..reps {
                    ak.record_combine(&mut rec, part, qf, o, cols);
                    rec.barrier();
                }
                let c = rec.finish().unwrap();
                line += &format!("  {cols}: {:.2}", min_of(&c, 9) / reps as f64);
            }
            println!("{line}");
        }
    }
    st.destroy(&g);
    for ak in forms {
        ak.destroy(&g);
    }
    g.free(ar.buffer);
}

/// TODO Q6 / Q7: `attn_score_win` against `attn_score` bit for bit (and against the CPU rule `scores_from`),
/// `attn_topk_wide` against `attn_topk` bit for bit up to 32,768 blocks and against the CPU rule `top_k`
/// up to 262,144 blocks (a context of 1,048,576), on synthetic keys and scores; 1–4 columns, positions on
/// every block phase. Then hot chains of every form at nv 4K … 262K. The top-k above 32,768 blocks is `attn_topk_wide1` + `attn_topk_wide2`
/// (a top-k per slice of 32,768 blocks, then a merge), tested against the one-workgroup `attn_topk_wide`.
/// `cargo test -p engine --release --test attn attn_wide_same_bits -- --ignored --nocapture`
#[test]
#[ignore = "needs the GPU"]
fn attn_wide_same_bits() {
    const C: u64 = 4;
    const MAXB: u32 = 262_144;
    let k = TOP_BLOCKS as usize;
    let g = Gpu::new().unwrap();
    let ak = AttnKernels::with_xp(&g, false).unwrap();
    #[cfg(feature = "kernel-tuning")]
    let mut trial = AttnKernels::with_xp(&g, false).unwrap();
    #[cfg(feature = "kernel-tuning")]
    let grids = std::env::var("DECODE_GRIDS").unwrap_or_default();
    let mut st = Staging::new(&g, 1 << 22).unwrap();
    let mut ar = g.arena(Heap::Device, 96 << 20).unwrap();
    let mut a = |n: u64| ar.alloc(n).unwrap().addr;
    let step = a(256);
    let iq = a(C * 512 * 4);
    let pooled = a(MAXB as u64 * 256);
    let score = a(C * MAXB as u64 * 4);
    let sel_words = C * (k as u64 + 4);
    let sel = a(sel_words * 4);
    let base = ar.buffer.addr;
    let mut seed = 11u32;
    let mut rnd = move || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 8) as f32 / (1u32 << 24) as f32
    };
    let put = |st: &mut Staging, at: u64, b: &[u8]| {
        for (i, ch) in b.chunks(1 << 21).enumerate() {
            st.upload(&g, &ar.buffer, at - base + ((i as u64) << 21), ch)
                .unwrap();
            st.flush(&g).unwrap();
        }
    };
    let read = |at: u64, n: usize| {
        let mut b = vec![0u8; n * 4];
        g.download(&ar.buffer, at - base, &mut b).unwrap();
        b
    };
    // the context whose block count holds nv blocks
    let ctx_blocks = |nv: u32| {
        [32768u32, 65536, 131072, MAXB]
            .into_iter()
            .find(|&b| b >= nv)
            .unwrap()
    };

    // ---- scores: keys like pooled keys (norm ≈ 13), 1/16 of the blocks zero, some blocks repeated
    let mut keys = vec![0u16; MAXB as usize * 128];
    for b in 0..MAXB as usize {
        let kind = rnd();
        if kind < 1.0 / 16.0 {
            continue;
        }
        if kind < 2.0 / 16.0 && b >= 64 {
            let (head, tail) = keys.split_at_mut(b * 128);
            tail[..128].copy_from_slice(&head[(b - 64) * 128..][..128]);
            continue;
        }
        for i in 0..128 {
            keys[b * 128 + i] = reference::ops::f32_to_f16((rnd() - 0.5) * 4.0);
        }
    }
    let iqv: Vec<f32> = (0..C as usize * 512).map(|_| (rnd() - 0.5) * 2.2).collect();
    put(
        &mut st,
        pooled,
        &keys
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<u8>>(),
    );
    put(&mut st, iq, &bytes(&iqv));
    let positions = [
        2051u32, 2594, 4100, 20001, 65535, 131068, 131069, 262142, 524287, 1_048_572,
    ];
    let (mut cases, mut worst) = (0, 0f64);
    for &pos in &positions {
        let blocks = ctx_blocks((pos + C as u32) / 4);
        put(&mut st, step, &pos.to_le_bytes());
        for cols in 1..=C as u32 {
            let run = |ak: &AttnKernels, win: bool| {
                let mut rec = g.record(false).unwrap();
                rec.fill(&ar.buffer, score - base, C * MAXB as u64 * 4, 0xFFFF_FFFF);
                rec.barrier();
                ak.record_score(&mut rec, step, iq, pooled, score, blocks, cols, win);
                rec.barrier_host();
                g.run(&rec.finish().unwrap()).unwrap();
                read(score, C as usize * blocks as usize)
            };
            let want = run(&ak, false);
            let got = run(&ak, true);
            #[cfg(feature = "kernel-tuning")]
            if !grids.is_empty() {
                for shape in grids.split(',') {
                    assert!(shape.starts_with('i'));
                    trial.select_grid(&g, shape).unwrap();
                    assert!(
                        run(&trial, false) == want,
                        "score {shape} pos {pos} cols {cols}"
                    );
                }
            }
            assert!(
                got == want,
                "score pos {pos} cols {cols}: attn_score_win differs from attn_score"
            );
            let w = f32s(&want);
            for c in 0..cols as usize {
                let nv = (pos as usize + c + 1) / 4;
                let row = &w[c * blocks as usize..][..blocks as usize];
                let rf = scores_from(&iqv[c * 512..][..512], &keys, nv);
                let e = rel_l2(&row[..nv], &rf);
                worst = worst.max(e);
                assert!(e < TOL, "score pos {pos} col {c}: rel-L2 {e:.2e} vs f64");
                assert!(
                    row[nv..].iter().all(|v| v.to_bits() == 0xFFFF_FFFF),
                    "score pos {pos} col {c}: wrote past nv"
                );
            }
            cases += 1;
        }
    }
    println!(
        "score: {cases} cases ({} positions up to 1,048,572 × 1–4 columns): attn_score_win = attn_score bit for bit; worst rel-L2 vs f64 {worst:.1e}",
        positions.len()
    );

    #[cfg(feature = "kernel-tuning")]
    {
        trial.destroy(&g);
        if !grids.is_empty() {
            println!("SCORE_BITS {cases} {grids}");
            st.destroy(&g);
            ak.destroy(&g);
            g.free(ar.buffer);
            return;
        }
    }

    // ---- top-k
    let dists = [
        "spread",
        "levels",
        "zero",
        "few",
        "ascending",
        "descending",
        "bits",
    ];
    // (position, blocks of the context): the smallest context that holds the position, and small
    // positions in large contexts (few or no visible blocks in most slices)
    let tpos = [
        (2051u32, 32768u32),
        (2595, 32768),
        (20000, 32768),
        (131068, 32768),
        (131075, 65536),
        (262140, 65536),
        (524284, 131072),
        (1_048_572, MAXB),
        (1000, 65536),
        (2047, MAXB),
        (2051, MAXB),
        (20000, 131072),
        (131070, MAXB),
        (262146, MAXB),
    ];
    let (mut tcases, mut same) = (0, 0);
    for (di, dist) in dists.iter().enumerate() {
        for &(pos, stride) in &tpos {
            let n = C as usize * stride as usize;
            let sc: Vec<f32> = (0..n)
                .map(|i| {
                    let b = i % stride as usize;
                    match di {
                        0 => (0..4).map(|_| (rnd() - 0.5).max(0.0)).sum::<f32>() * 3.0,
                        1 => (rnd() * 8.0).floor() * 0.25,
                        2 => 0.0,
                        3 => {
                            if rnd() < 300.0 / 8192.0 {
                                rnd() + 0.01
                            } else {
                                0.0
                            }
                        }
                        4 => b as f32 * 1e-3,
                        5 => (stride as usize - b) as f32 * 1e-3,
                        _ => f32::from_bits((rnd() * 2139095039.0) as u32),
                    }
                })
                .collect();
            put(&mut st, step, &pos.to_le_bytes());
            put(&mut st, score, &bytes(&sc));
            for cols in 1..=C as u32 {
                let run = |wide: bool| {
                    let mut rec = g.record(false).unwrap();
                    rec.fill(&ar.buffer, sel - base, sel_words * 4, 0xFFFF_FFFF);
                    rec.barrier();
                    ak.record_topk_form(
                        &mut rec,
                        step,
                        score,
                        sel,
                        sel + k as u64 * 4,
                        stride,
                        cols,
                        wide,
                    );
                    rec.barrier_host();
                    g.run(&rec.finish().unwrap()).unwrap();
                    read(sel, sel_words as usize)
                };
                let got = run(true);
                if stride <= 32768 {
                    assert!(
                        got == run(false),
                        "top-k {dist} pos {pos} cols {cols}: attn_topk_wide differs from attn_topk"
                    );
                    same += 1;
                }
                // the sliced form last: it consumes the scores (also at one slice, which serving never
                // records)
                {
                    let mut rec = g.record(false).unwrap();
                    rec.fill(&ar.buffer, sel - base, sel_words * 4, 0xFFFF_FFFF);
                    rec.barrier();
                    ak.record_topk_sliced(
                        &mut rec,
                        step,
                        score,
                        sel,
                        sel + k as u64 * 4,
                        stride,
                        cols,
                    );
                    rec.barrier_host();
                    g.run(&rec.finish().unwrap()).unwrap();
                    assert!(
                        read(sel, sel_words as usize) == got,
                        "top-k {dist} pos {pos} cols {cols}: the sliced form differs from attn_topk_wide"
                    );
                    put(&mut st, score, &bytes(&sc));
                }
                let w = u32s(&got);
                for c in 0..cols as usize {
                    let nv = (pos as usize + c + 1) / 4;
                    let row = &w[c * (k + 4)..][..k + 1];
                    let ref_sel: Vec<u32> = if nv <= k {
                        (0..nv as u32).collect()
                    } else {
                        top_k(&sc[c * stride as usize..][..nv], k)
                    };
                    assert_eq!(
                        row[k] as usize,
                        ref_sel.len(),
                        "{dist} pos {pos} col {c}: count"
                    );
                    assert_eq!(
                        &row[..ref_sel.len()],
                        &ref_sel[..],
                        "{dist} pos {pos} col {c}"
                    );
                }
                tcases += 1;
            }
        }
    }
    println!(
        "top-k: {tcases} cases ({} distributions × {} positions and contexts up to 1,048,572 × 1–4 columns): attn_topk_wide = attn_topk_wide1/2 = the reference rule; {same} of them also = attn_topk bit for bit",
        dists.len(),
        tpos.len()
    );

    // ---- timing: hot chains of one dispatch
    let sc: Vec<f32> = (0..C as usize * MAXB as usize)
        .map(|_| (0..4).map(|_| (rnd() - 0.5).max(0.0)).sum::<f32>() * 3.0)
        .collect();
    let min_of = |c: &gpu::Commands, n: usize| {
        let mut v: Vec<f64> = (0..n)
            .map(|_| g.run(c).unwrap().unwrap().total_us)
            .collect();
        v.sort_by(f64::total_cmp);
        v[0]
    };
    let reps = 50;
    for pass in 0..3 {
        for nv in [4096u32, 16384, 32767, 65536, 131072, 262143] {
            let pos = 4 * nv - 1;
            let blocks = ctx_blocks(nv + 1);
            put(&mut st, step, &pos.to_le_bytes());
            for win in [false, true] {
                let mut line = format!(
                    "pass {pass} score {} nv {nv:>6} (grid for {blocks:>6} blocks), us per dispatch (GB/s of keys scored):",
                    if win { "win" } else { "old" }
                );
                for cols in 1..=C as u32 {
                    let mut rec = g.record_span().unwrap();
                    for _ in 0..reps {
                        ak.record_score(&mut rec, step, iq, pooled, score, blocks, cols, win);
                        rec.barrier();
                    }
                    let c = rec.finish().unwrap();
                    let us = min_of(&c, 9) / reps as f64;
                    line += &format!(
                        "  {cols}: {us:.2} ({:.0})",
                        cols as f64 * nv as f64 * 256.0 / us / 1e3
                    );
                }
                println!("{line}");
            }
        }
        // top-k: the scores of column c at c · stride
        for nv in [4096u32, 16384, 32767, 65536, 131072, 262143] {
            let pos = 4 * nv - 1;
            let stride = ctx_blocks(nv + 1);
            put(&mut st, step, &pos.to_le_bytes());
            put(&mut st, score, &bytes(&sc[..C as usize * stride as usize]));
            for wide in [false, true] {
                if !wide && stride > 32768 {
                    continue;
                }
                let mut line = format!(
                    "pass {pass} top-k {} nv {nv:>6}, us per dispatch:",
                    if wide { "wide" } else { "reg " }
                );
                for cols in 1..=C as u32 {
                    let mut rec = g.record_span().unwrap();
                    for _ in 0..reps {
                        ak.record_topk_form(
                            &mut rec,
                            step,
                            score,
                            sel,
                            sel + k as u64 * 4,
                            stride,
                            cols,
                            wide,
                        );
                        rec.barrier();
                    }
                    let c = rec.finish().unwrap();
                    line += &format!("  {cols}: {:.2}", min_of(&c, 9) / reps as f64);
                }
                println!("{line}");
            }
            // sliced: every repetition finds the candidates of the one before in the score array (other
            // values, the same work)
            let mut line =
                format!("pass {pass} top-k sliced nv {nv:>6}, us per pair of dispatches:");
            for cols in 1..=C as u32 {
                let mut rec = g.record_span().unwrap();
                for _ in 0..reps {
                    ak.record_topk_sliced(
                        &mut rec,
                        step,
                        score,
                        sel,
                        sel + k as u64 * 4,
                        stride,
                        cols,
                    );
                    rec.barrier();
                }
                let c = rec.finish().unwrap();
                line += &format!("  {cols}: {:.2}", min_of(&c, 9) / reps as f64);
            }
            println!("{line}");
            put(&mut st, score, &bytes(&sc[..C as usize * stride as usize]));
        }
    }
    st.destroy(&g);
    ak.destroy(&g);
    g.free(ar.buffer);
}

/// KT3. Check every selected index, count and untouched sentinel at tile boundaries.
#[cfg(feature = "kernel-tuning")]
#[test]
#[ignore = "needs the GPU"]
fn topk_grid_bits() {
    const STRIDE: usize = 32768;
    const ROW: usize = TOP_BLOCKS as usize + 4;
    let grids = std::env::var("DECODE_GRIDS").expect("use tools/tune.sh --only topk");
    let g = Gpu::new().unwrap();
    let mut ak = AttnKernels::with_xp(&g, false).unwrap();
    let step = g.buffer(Heap::Device, 256).unwrap();
    let scores = g.buffer(Heap::Device, (STRIDE * 4 * 4) as u64).unwrap();
    let len = (ROW * 4 * 4) as u64;
    let sel = g.buffer(Heap::Device, len).unwrap();
    let mut st = Staging::new(&g, 1 << 20).unwrap();
    let mut seed = 99u32;
    let mut cases = 0;
    for dist in 0..5 {
        let sc: Vec<f32> = (0..4 * STRIDE)
            .map(|i| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                match dist {
                    0 => 0.0,
                    1 => (seed >> 28) as f32,
                    2 => (i % STRIDE) as f32,
                    3 => (STRIDE - i % STRIDE) as f32,
                    _ => (seed >> 8) as f32 / 16777216.0,
                }
            })
            .collect();
        g.upload(&mut st, &scores, 0, &bytes(&sc)).unwrap();
        st.flush(&g).unwrap();
        for pos in [0u32, 2047, 2050, 2051, 16383, 32768, 65540, 98304, 131068] {
            g.upload(&mut st, &step, 0, &pos.to_le_bytes()).unwrap();
            st.flush(&g).unwrap();
            let mut expected = vec![u32::MAX; ROW * 4];
            for cols in 1..=4u32 {
                let c = cols as usize - 1;
                let n = ((pos + cols) / 4) as usize;
                let count = n.min(TOP_BLOCKS as usize);
                expected[c * ROW..c * ROW + count]
                    .copy_from_slice(&top_k(&sc[c * STRIDE..c * STRIDE + n], count));
                expected[c * ROW + TOP_BLOCKS as usize] = count as u32;
                for name in std::iter::once("base").chain(grids.split(',')) {
                    assert!(name == "base" || name.starts_with('t'));
                    ak.select_grid(&g, name).unwrap();
                    let mut r = g.record(false).unwrap();
                    r.fill(&sel, 0, len, u32::MAX);
                    r.barrier();
                    ak.record_topk_form(
                        &mut r,
                        step.addr,
                        scores.addr,
                        sel.addr,
                        sel.addr + TOP_BLOCKS as u64 * 4,
                        STRIDE as u32,
                        cols,
                        false,
                    );
                    r.barrier_host();
                    g.run(&r.finish().unwrap()).unwrap();
                    let mut out = vec![0u8; len as usize];
                    g.download(&sel, 0, &mut out).unwrap();
                    assert!(
                        u32s(&out) == expected,
                        "top-k {name} dist {dist} pos {pos} cols {cols}"
                    );
                }
                cases += 1;
            }
        }
    }
    println!("\nTOPK_BITS {cases} {grids}");
    st.destroy(&g);
    ak.destroy(&g);
    for b in [step, scores, sel] {
        g.free(b);
    }
}
