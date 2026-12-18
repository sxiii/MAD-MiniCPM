//! What a prefill attention round pays for reading its K/V cells (TODO F9), before a block-major
//! kernel is written: `attn_sparse` for one round of 64 queries on a synthetic Q8_0 cache of 131072
//! cells, timed with three kinds of selection —
//!   real    the blocks that 64 consecutive positions selected in one layer (T0's `sel_trace` files:
//!           the union is 3,900–4,900 blocks at depth, a block serves 7–9 of the 64 queries),
//!   same    every query with the selection of the round's first one (the arithmetic of `real`,
//!           but the round reads 512 blocks, not 64 × 512),
//!   spread  512 blocks drawn evenly from the whole depth, a different draw per query (the widest
//!           read there is).
//! `real − same` is the most a form that reads each block once could take (it still reads the union,
//! 7–8× `same`'s cells). Synthetic cells, no model file; needs `bench/results/T0-20261208/sel-*.bin`.
//! `cargo test -p engine --release --test f9_traffic -- --ignored --nocapture`
//!   F9_DEPTH=126000 F9_KIND=real|same|spread   one depth and one kind, one pass: the process then ends on
//!                                              that chain (for a capture, TODO F28)
//!   F9_KV=q8|f16|both (default q8)             the cache's format. `f16` holds the same values decoded
//!                                              (d · q as f16, `KVQ8 = 0`): `q8 − f16` is what the cell
//!                                              decode inside the kernel costs, less what the doubled
//!                                              bytes cost (TODO J1)

use engine::attn::{AttnKernels, N_CHUNKS, TOP_BLOCKS};
use gpu::{Gpu, Heap, Staging};
use reference::ops::f32_to_f16;
use std::path::Path;

/// Queries of a prefill attention round (`ATT_ROUND`).
const C: u64 = 64;
const CELLS: u64 = 131072;
/// Bytes of one plane: Q8_0, 272 B per (cell, kv head).
const PLANE: u64 = CELLS * 544;
/// Bytes of one F16 plane: 512 B per (cell, kv head).
const PLANE16: u64 = CELLS * 1024;
/// Dispatches per timing chain: one per trunk attention layer, each with its own selections.
const REPS: usize = 10;

/// T0's file: per step u32 position, then per layer u32 n and n u32 block ids.
fn trace(depth: u32) -> Option<Vec<(u32, Vec<Vec<u32>>)>> {
    let p = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(format!("../../bench/results/T0-20261208/sel-{depth}.bin"));
    let raw = std::fs::read(p).ok()?;
    let word = |at: usize| u32::from_le_bytes(raw[at..at + 4].try_into().unwrap());
    let (mut steps, mut at) = (Vec::new(), 0);
    while at < raw.len() {
        let pos = word(at);
        at += 4;
        let mut layers = Vec::with_capacity(10);
        for _ in 0..10 {
            let n = word(at) as usize;
            layers.push((0..n).map(|i| word(at + 4 + 4 * i)).collect());
            at += 4 + 4 * n;
        }
        steps.push((pos, layers));
    }
    Some(steps)
}

#[test]
#[ignore = "needs the GPU"]
fn sparse_round_by_selection() {
    let k = TOP_BLOCKS as usize;
    let g = Gpu::new().unwrap();
    let ak = AttnKernels::with_forms(&g, false, false).unwrap();
    let mut st = Staging::new(&g, 1 << 22).unwrap();
    let part_bytes = C * 16 * N_CHUNKS as u64 * 258 * 4;
    let mut ar = g.arena(Heap::Device, part_bytes + (16 << 20)).unwrap();
    let mut a = |n: u64| ar.alloc(n).unwrap().addr;
    let sel_words = C * (k as u64 + 4);
    let steps: Vec<u64> = (0..REPS).map(|_| a(256)).collect();
    let sels: Vec<u64> = (0..REPS).map(|_| a(sel_words * 4)).collect();
    let q = a(C * 4096 * 4);
    let part = a(part_bytes);
    let base = ar.buffer.addr;

    let mut seed = 7u32;
    let mut rnd = move || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 8) as f32 / (1u32 << 24) as f32
    };
    // K plane then V plane: 8 f16 scales, 256 i8 per (cell, kv head)
    let mut cells = Vec::with_capacity(2 * PLANE as usize);
    for _ in 0..2 * CELLS * 2 {
        for _ in 0..8 {
            cells.extend(f32_to_f16(0.004 + rnd() * 0.03).to_le_bytes());
        }
        cells.extend((0..256).map(|_| (rnd() * 256.0) as u8));
    }
    let dev = g.buffer(Heap::Device, 2 * PLANE).unwrap();
    st.upload(&g, &dev, 0, &cells).unwrap();
    st.flush(&g).unwrap();
    let kv = std::env::var("F9_KV").unwrap_or_else(|_| "q8".into());
    assert!(["q8", "f16", "both"].contains(&kv.as_str()), "F9_KV = {kv}");
    // the same values as f16 [cell][kv head][256], K plane then V plane (TODO J1)
    let dev16 = (kv != "q8").then(|| {
        let mut v16 = Vec::with_capacity(2 * PLANE16 as usize);
        for cell in cells.chunks_exact(272) {
            for i in 0..256 {
                let d = quant::f16_to_f32(u16::from_le_bytes([
                    cell[2 * (i / 32)],
                    cell[2 * (i / 32) + 1],
                ]));
                v16.extend(f32_to_f16(d * cell[16 + i] as i8 as f32).to_le_bytes());
            }
        }
        let b = g.buffer(Heap::Device, 2 * PLANE16).unwrap();
        st.upload(&g, &b, 0, &v16).unwrap();
        st.flush(&g).unwrap();
        b
    });
    drop(cells);
    let mut forms = Vec::new();
    if kv != "f16" {
        forms.push(("Q8_0", (dev.addr, dev.addr + PLANE, true)));
    }
    if let Some(b) = &dev16 {
        forms.push(("F16", (b.addr, b.addr + PLANE16, false)));
    }
    let put = |st: &mut Staging, at: u64, b: &[u8]| {
        for (i, piece) in b.chunks(1 << 21).enumerate() {
            st.upload(&g, &ar.buffer, at - base + ((i as u64) << 21), piece)
                .unwrap();
            st.flush(&g).unwrap();
        }
    };
    let words = |v: &[u32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let qv: Vec<f32> = (0..C as usize * 4096)
        .map(|_| (rnd() - 0.5) * 6.0)
        .collect();
    put(
        &mut st,
        q,
        &words(&qv.iter().map(|v| v.to_bits()).collect::<Vec<u32>>()),
    );

    let min_of = |c: &gpu::Commands, n: usize| {
        let mut v: Vec<f64> = (0..n)
            .map(|_| g.run(c).unwrap().unwrap().total_us)
            .collect();
        v.sort_by(f64::total_cmp);
        v[0]
    };
    println!(
        "f9_traffic: attn_sparse, one round of {C} queries, ms per dispatch | per 1,024 tokens \
         (16 rounds × 10 layers); union = distinct blocks of the round"
    );
    let only_depth: Option<u32> = std::env::var("F9_DEPTH").ok().map(|v| v.parse().unwrap());
    let only_kind: Option<usize> = std::env::var("F9_KIND").ok().map(|v| {
        ["real", "same", "spread"]
            .iter()
            .position(|k| *k == v)
            .unwrap_or_else(|| panic!("F9_KIND = {v}"))
    });
    let passes = if only_kind.is_some() { 1 } else { 3 };
    for (depth, &(form, planes)) in [32000u32, 64000, 126000]
        .into_iter()
        .flat_map(|d| forms.iter().map(move |f| (d, f)))
    {
        if only_depth.is_some_and(|d| d != depth) {
            continue;
        }
        let Some(tr) = trace(depth) else {
            println!("depth {depth}: no sel-{depth}.bin, skipped");
            continue;
        };
        let rounds = tr.len() / C as usize;
        let mut ms = [[0f64; 3]; 3];
        let mut unions = [0f64; 3];
        for pass in 0..passes {
            for kind in 0..3 {
                if only_kind.is_some_and(|k| k != kind) {
                    continue;
                }
                let mut union = 0usize;
                for rep in 0..REPS {
                    // layer `rep` of round `rep % rounds`
                    let r0 = (rep % rounds) * C as usize;
                    let pos0 = tr[r0].0;
                    let mut sv = vec![0u32; sel_words as usize];
                    let mut seen = std::collections::BTreeSet::new();
                    for c in 0..C as usize {
                        let nv = (pos0 as usize + c + 1) / 4;
                        let mut ids: Vec<u32> = match kind {
                            0 => tr[r0 + c].1[rep].clone(),
                            1 => tr[r0].1[rep].clone(),
                            _ => {
                                let mut all: Vec<u32> = (0..nv as u32).collect();
                                for i in 0..k {
                                    let j = i + (rnd() * (nv - i) as f32) as usize;
                                    all.swap(i, j.min(nv - 1));
                                }
                                all.truncate(k);
                                all
                            }
                        };
                        ids.sort_unstable();
                        assert!(ids.len() <= k && ids.iter().all(|&b| (b as usize) < nv));
                        seen.extend(ids.iter().copied());
                        sv[c * (k + 4)..][..ids.len()].copy_from_slice(&ids);
                        sv[c * (k + 4) + k] = ids.len() as u32;
                    }
                    union += seen.len();
                    put(&mut st, sels[rep], &words(&sv));
                    put(&mut st, steps[rep], &pos0.to_le_bytes());
                }
                unions[kind] = union as f64 / REPS as f64;
                let mut rec = g.record_span().unwrap();
                for rep in 0..REPS {
                    ak.record_sparse(
                        &mut rec,
                        steps[rep],
                        sels[rep],
                        sels[rep] + k as u64 * 4,
                        q,
                        planes,
                        part,
                        C as u32,
                    );
                    rec.barrier();
                }
                let c = rec.finish().unwrap();
                ms[pass][kind] = min_of(&c, 7) / REPS as f64 / 1e3;
            }
        }
        for (kind, name) in ["real", "same", "spread"].into_iter().enumerate() {
            if only_kind.is_some_and(|k| k != kind) {
                continue;
            }
            let best = (0..passes).map(|p| ms[p][kind]).fold(f64::MAX, f64::min);
            println!(
                "depth {depth:>6} {form:<4} {name:<6} union {:>6.0}: {:.3} / {:.3} / {:.3} ms | {:.1} ms",
                unions[kind],
                ms[0][kind],
                ms[1][kind],
                ms[2][kind],
                best * 160.0
            );
        }
    }
    // the partials of the last dispatch are numbers (the kernel ran on real cells)
    // (not with F9_KIND: the process then ends on the timed chain)
    if only_kind.is_none() {
        let mut b = vec![0u8; 258 * 4];
        g.download(&ar.buffer, part - base, &mut b).unwrap();
        let m = f32::from_le_bytes(b[..4].try_into().unwrap());
        assert!(m.is_finite(), "the first partial's maximum is {m}");
    }

    st.destroy(&g);
    ak.destroy(&g);
    g.free(dev);
    if let Some(b) = dev16 {
        g.free(b);
    }
    g.free(ar.buffer);
}
