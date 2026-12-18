//! TODO F6: `pf_attn_score` (the indexer scores of a prefill round as one WMMA product, after `pf_iq16`
//! has turned the queries into f16 tiles) against `attn_score` and against CPU models of both of its
//! forms, on synthetic keys, no model:
//!   - split queries: the f64 rule of `attn_score` on the f32 queries, rel-L2 < 2e-6 per column;
//!   - single-f16 queries: the same rule on the queries rounded to f16, rel-L2 < 2e-6 per column;
//!     reported beside it: its distance to the f32 rule and what that does to a top-512 selection;
//!   - nothing written past a column's nv or past the round's columns.
//!
//! Then hot chains of 10 dispatches (one per attention layer) of 64 columns at three depths.
//! `cargo test -p engine --release --test attn_score_mm -- --ignored --nocapture`

use engine::attn::{AttnKernels, SCORE_MM_KT, TOP_BLOCKS};
use gpu::{Gpu, Heap, Staging};

const TOL: f64 = 2e-6;
const C: u64 = 64;
const MAXB: u32 = 32_768;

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
/// `attn_score`'s rule in f64 dots from f32 queries and f16 pooled keys.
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
/// The reference's selection rule: k best scores, lower index on ties, ascending.
fn top_k(sc: &[f32], k: usize) -> Vec<u32> {
    let mut idx: Vec<usize> = (0..sc.len()).collect();
    idx.sort_by(|&x, &y| sc[y].total_cmp(&sc[x]).then(x.cmp(&y)));
    let mut v: Vec<u32> = idx[..k.min(sc.len())].iter().map(|&b| b as u32).collect();
    v.sort_unstable();
    v
}

#[test]
#[ignore = "needs the GPU"]
fn pf_score_mm() {
    let g = Gpu::new().unwrap();
    let ak = AttnKernels::with_xp(&g, false).unwrap();
    let mut st = Staging::new(&g, 1 << 22).unwrap();
    let mut ar = g.arena(Heap::Device, 64 << 20).unwrap();
    let mut a = |n: u64| ar.alloc(n).unwrap().addr;
    let step = a(256);
    let iq = a(C * 512 * 4);
    // the tiles of pf_iq16: [single f16, split]
    let tiles = [a(C * 512 * 4), a(C * 512 * 4)];
    let pooled = a(MAXB as u64 * 256);
    let score = a(C * MAXB as u64 * 4);
    let base = ar.buffer.addr;
    let mut seed = 23u32;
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
    // keys like pooled keys (norm ≈ 13), 1/16 of the blocks zero, some blocks repeated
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
    // queries: most of them O(1), every 7th column small (f16 subnormals in the split's low grid)
    let iqv: Vec<f32> = (0..C as usize * 512)
        .map(|i| (rnd() - 0.5) * if (i / 512) % 7 == 3 { 2e-4 } else { 2.2 })
        .collect();
    let iq_f16: Vec<f32> = iqv
        .iter()
        .map(|&v| quant::f16_to_f32(reference::ops::f32_to_f16(v)))
        .collect();
    put(
        &mut st,
        pooled,
        &keys
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<u8>>(),
    );
    put(&mut st, iq, &bytes(&iqv));
    for (split, &t) in tiles.iter().enumerate() {
        put(&mut st, t, &bytes(&iqv));
        let mut rec = g.record(false).unwrap();
        ak.record_iq16(&mut rec, t, C as u32, split == 1);
        rec.barrier_host();
        g.run(&rec.finish().unwrap()).unwrap();
    }
    let blocks = MAXB;
    let run = |form: usize, cols: u32| {
        let mut rec = g.record(false).unwrap();
        rec.fill(&ar.buffer, score - base, C * MAXB as u64 * 4, 0xFFFF_FFFF);
        rec.barrier();
        if form == 0 {
            ak.record_score(&mut rec, step, iq, pooled, score, blocks, cols, false);
        } else {
            ak.record_score_mm(
                &mut rec,
                step,
                tiles[form - 1],
                pooled,
                score,
                blocks,
                blocks,
                cols,
                form == 2,
            );
        }
        rec.barrier_host();
        g.run(&rec.finish().unwrap()).unwrap();
        f32s(&read(score, C as usize * blocks as usize))
    };
    let positions = [0u32, 2, 61, 2051, 2594, 4100, 20001, 65535, 131004];
    let (mut cases, mut worst) = (0, [0f64; 3]);
    // single f16 against the f32 rule: worst rel-L2, selections compared, blocks that differ
    let (mut far, mut sels, mut swapped, mut worst_swap) = (0f64, 0usize, 0usize, 0usize);
    for &pos in &positions {
        put(&mut st, step, &pos.to_le_bytes());
        for cols in [64u32, 37, 1] {
            let got: Vec<Vec<f32>> = (0..3).map(|f| run(f, cols)).collect();
            for c in 0..C as usize {
                let nv = if c < cols as usize {
                    (pos as usize + c + 1) / 4
                } else {
                    0
                };
                let row = |f: usize| &got[f][c * blocks as usize..][..blocks as usize];
                for f in 0..3 {
                    assert!(
                        row(f)[nv..].iter().all(|v| v.to_bits() == 0xFFFF_FFFF),
                        "form {f} pos {pos} cols {cols} col {c}: wrote past nv {nv}"
                    );
                }
                if nv == 0 {
                    continue;
                }
                let exact = scores_from(&iqv[c * 512..][..512], &keys, nv);
                let rounded = scores_from(&iq_f16[c * 512..][..512], &keys, nv);
                // a column of f16 subnormals: the card's conversion truncates there, the model rounds;
                // the single-f16 form is not held to it (the split form is exact on that grid)
                let small = c % 7 == 3;
                for (f, want) in [(0, &exact), (1, &rounded), (2, &exact)] {
                    if f == 1 && small {
                        continue;
                    }
                    let e = rel_l2(&row(f)[..nv], want);
                    worst[f] = worst[f].max(e);
                    assert!(
                        e < TOL,
                        "form {f} pos {pos} cols {cols} col {c}: rel-L2 {e:.2e} vs its f64 model"
                    );
                }
                if small {
                    continue;
                }
                far = far.max(rel_l2(&row(1)[..nv], &exact));
                if nv > TOP_BLOCKS as usize && cols == 64 {
                    let a = top_k(&row(0)[..nv], TOP_BLOCKS as usize);
                    let b = top_k(&row(1)[..nv], TOP_BLOCKS as usize);
                    let d = a.iter().filter(|x| b.binary_search(x).is_err()).count();
                    sels += 1;
                    swapped += d;
                    worst_swap = worst_swap.max(d);
                    let b = top_k(&row(2)[..nv], TOP_BLOCKS as usize);
                    let d = a.iter().filter(|x| b.binary_search(x).is_err()).count();
                    assert!(d <= 2, "split pos {pos} col {c}: {d} of 512 blocks differ");
                }
            }
            cases += 1;
        }
    }
    println!(
        "score: {cases} cases ({} positions × 64 / 37 / 1 columns); worst rel-L2 vs the f64 model: attn_score {:.1e}, pf_attn_score f16 {:.1e} (queries rounded to f16), split {:.1e}",
        positions.len(),
        worst[0],
        worst[1],
        worst[2]
    );
    println!(
        "single f16 against the f32 rule: worst rel-L2 {far:.1e}; top-512 of {sels} columns: {swapped} blocks differ in all ({:.3} per column, worst {worst_swap})",
        swapped as f64 / sels.max(1) as f64
    );

    // ---- timing: hot chains of 10 dispatches of 64 columns
    let min_of = |c: &gpu::Commands, n: usize| {
        let mut v: Vec<f64> = (0..n)
            .map(|_| g.run(c).unwrap().unwrap().total_us)
            .collect();
        v.sort_by(f64::total_cmp);
        v[0]
    };
    let kts = [1u32, 2, 4, 8, 16];
    let ks: Vec<[gpu::Kernel; 2]> = kts
        .iter()
        .map(|&kt| {
            [
                AttnKernels::score_mm_kernel(&g, false, kt).unwrap(),
                AttnKernels::score_mm_kernel(&g, true, kt).unwrap(),
            ]
        })
        .collect();
    // every KT writes the bits of the built-in one
    {
        let pos = 131_004u32;
        put(&mut st, step, &pos.to_le_bytes());
        for split in 0..2 {
            let want = run(split + 1, 64);
            for (i, &kt) in kts.iter().enumerate() {
                let mut rec = g.record(false).unwrap();
                rec.fill(&ar.buffer, score - base, C * MAXB as u64 * 4, 0xFFFF_FFFF);
                rec.barrier();
                AttnKernels::record_score_mm_k(
                    &mut rec,
                    &ks[i][split],
                    kt,
                    step,
                    tiles[split],
                    pooled,
                    score,
                    blocks,
                    blocks,
                    64,
                );
                rec.barrier_host();
                g.run(&rec.finish().unwrap()).unwrap();
                let got = f32s(&read(score, C as usize * blocks as usize));
                assert!(
                    got.iter()
                        .zip(&want)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "KT {kt} split {split}: other bits than KT {SCORE_MM_KT}"
                );
            }
        }
        println!("KT 1 / 2 / 4 / 8 / 16: the same bits, both forms");
    }
    let reps = 10;
    println!(
        "us per dispatch of 64 columns (ms per 1,024 tokens = 160 dispatches); KT = pairs of key tiles per workgroup, {SCORE_MM_KT} is built in"
    );
    for pass in 0..3 {
        for nv in [1536u32, 16384, 30720] {
            let pos = 4 * nv - 64;
            put(&mut st, step, &pos.to_le_bytes());
            let time = |f: &dyn Fn(&mut gpu::Recorder)| {
                let mut rec = g.record_span().unwrap();
                for _ in 0..reps {
                    f(&mut rec);
                    rec.barrier();
                }
                min_of(&rec.finish().unwrap(), 9) / reps as f64
            };
            let old =
                time(&|r| ak.record_score_grid(r, step, iq, pooled, score, blocks, nv, 64, false));
            let mut line = format!(
                "pass {pass} nv {nv:>5}: attn_score {old:.0} ({:.1})",
                old * 160.0 / 1e3
            );
            for (split, name) in [(0usize, "f16"), (1, "split")] {
                line += &format!("  |  {name}, KT");
                for (i, &kt) in kts.iter().enumerate() {
                    let us = time(&|r| {
                        AttnKernels::record_score_mm_k(
                            r,
                            &ks[i][split],
                            kt,
                            step,
                            tiles[split],
                            pooled,
                            score,
                            blocks,
                            nv,
                            64,
                        )
                    });
                    line += &format!(" {kt}: {us:.0} ({:.1})", us * 160.0 / 1e3);
                }
            }
            println!("{line}");
        }
    }
    // the conversion: 16 tiles here, 256 per 1,024 tokens and layer
    for split in [false, true] {
        let mut rec = g.record_span().unwrap();
        for _ in 0..reps {
            // converts tiles again and again: the values do not matter for the time
            ak.record_iq16(&mut rec, score, 64, split);
            rec.barrier();
        }
        let us = min_of(&rec.finish().unwrap(), 9) / reps as f64;
        println!(
            "pf_iq16 {}: {us:.1} us per 64 columns",
            if split { "split" } else { "f16" }
        );
    }
    for k in ks.into_iter().flatten() {
        g.destroy_kernel(k);
    }
    ak.destroy(&g);
}
