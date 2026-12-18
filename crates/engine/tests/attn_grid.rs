//! TODO Q2: what the indexer's fixed grid costs at short context — the micro-benchmark before any change.
//!
//! `attn_score` launches a workgroup per 64 blocks of the configured context (512 at 131072) and the
//! ones past the position exit at once; below 2,052 tokens every block is selected whatever the scores
//! say. `score_grid_cost` (synthetic keys, no model) times hot chains of 10 dispatches (one per
//! attention layer) at 1–3 columns: the score over the whole grid against a grid sized to the position,
//! and the top-k, at positions from 1,000 to the end of a 131072 and a 262144 context. The sized grid
//! must write the same scores.
//! `cargo test -p engine --release --test attn_grid -- --ignored --nocapture`

use engine::attn::{AttnKernels, TOP_BLOCKS};
use gpu::{Gpu, Heap, Staging};

#[test]
#[ignore = "needs the GPU"]
fn score_grid_cost() {
    const C: u64 = 3;
    const MAXB: u32 = 65_536;
    let g = Gpu::new().unwrap();
    let ak = AttnKernels::with_xp(&g, false).unwrap();
    let mut st = Staging::new(&g, 1 << 22).unwrap();
    let mut ar = g.arena(Heap::Device, 32 << 20).unwrap();
    let mut a = |n: u64| ar.alloc(n).unwrap().addr;
    let step = a(256);
    let iq = a(C * 512 * 4);
    let pooled = a(MAXB as u64 * 256);
    let score = a(C * MAXB as u64 * 4);
    let sel = a(C * (TOP_BLOCKS as u64 + 4) * 4);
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
    let keys: Vec<u8> = (0..MAXB as usize * 128)
        .flat_map(|_| reference::ops::f32_to_f16((rnd() - 0.5) * 4.0).to_le_bytes())
        .collect();
    put(&mut st, pooled, &keys);
    let iqv: Vec<u8> = (0..C as usize * 512)
        .flat_map(|_| ((rnd() - 0.5) * 2.2).to_le_bytes())
        .collect();
    put(&mut st, iq, &iqv);
    let read = |n: usize| {
        let mut b = vec![0u8; n * 4];
        g.download(&ar.buffer, score - base, &mut b).unwrap();
        b
    };
    // µs per dispatch of a hot chain of 10: (minimum, median) of 41
    let time = |f: &dyn Fn(&mut gpu::Recorder<'_>)| {
        let mut rec = g.record_span().unwrap();
        for _ in 0..10 {
            f(&mut rec);
            rec.barrier();
        }
        let c = rec.finish().unwrap();
        let mut v: Vec<f64> = (0..41)
            .map(|_| g.run(&c).unwrap().unwrap().total_us / 10.0)
            .collect();
        v.sort_by(f64::total_cmp);
        (v[0], v[20])
    };
    println!("µs per dispatch, hot chain of 10 (minimum / median of 41)");
    println!("context  position cols  score, whole grid  score, sized grid   top-k");
    for (blocks, positions) in [
        (
            32_768u32,
            &[1000u32, 2051, 8000, 20_000, 64_000, 126_000][..],
        ),
        (65_536, &[1000, 2051, 20_000, 64_000, 126_000, 250_000][..]),
    ] {
        for &pos in positions {
            put(&mut st, step, &pos.to_le_bytes());
            for cols in 1..=C as u32 {
                // blocks any column can see, as a grid of whole workgroups
                let scan = ((pos + cols) / 4).div_ceil(64).max(1) * 64;
                let scores = |scan: u32| {
                    let mut rec = g.record(false).unwrap();
                    rec.fill(&ar.buffer, score - base, C * MAXB as u64 * 4, 0xFFFF_FFFF);
                    rec.barrier();
                    ak.record_score_grid(
                        &mut rec, step, iq, pooled, score, blocks, scan, cols, false,
                    );
                    rec.barrier_host();
                    g.run(&rec.finish().unwrap()).unwrap();
                    read(C as usize * blocks as usize)
                };
                assert!(
                    scores(blocks) == scores(scan.min(blocks)),
                    "position {pos}, {cols} columns: the sized grid writes other scores"
                );
                let whole = time(&|r| {
                    ak.record_score_grid(r, step, iq, pooled, score, blocks, blocks, cols, false)
                });
                let sized = time(&|r| {
                    ak.record_score_grid(
                        r,
                        step,
                        iq,
                        pooled,
                        score,
                        blocks,
                        scan.min(blocks),
                        cols,
                        false,
                    )
                });
                // the top-k overwrites the scores of a sliced context: score again in front of it and
                // subtract the sized score
                let both = time(&|r| {
                    ak.record_score_grid(
                        r,
                        step,
                        iq,
                        pooled,
                        score,
                        blocks,
                        scan.min(blocks),
                        cols,
                        false,
                    );
                    r.barrier();
                    ak.record_topk(
                        r,
                        step,
                        score,
                        sel,
                        sel + TOP_BLOCKS as u64 * 4,
                        blocks,
                        cols,
                    );
                });
                println!(
                    "{:>7} {pos:>9} {cols:>4}  {:>7.2} / {:<7.2}  {:>7.2} / {:<7.2}  {:>6.2} / {:<6.2}",
                    blocks * 4,
                    whole.0,
                    whole.1,
                    sized.0,
                    sized.1,
                    both.0 - sized.0,
                    both.1 - sized.1
                );
            }
        }
    }
    ak.destroy(&g);
    st.destroy(&g);
    g.free(ar.buffer);
}
