//! `attn_sparse` against its experiment form `xp_attn_sparse` (TODO P4: one query pointer per key block,
//! `ATTN_SPARSE_XP=1`; exact and faster in these hot chains, slower in the window, so not the default): the
//! partials of both, bit for bit, on synthetic caches in both K/V formats (F16 cells and Q8_0 cells),
//! selections of 0 … 512 blocks with tails of 0 … 3 cells, 1–4 columns; the chunk maxima of column 0
//! against an f64 sum; then hot chains of each form (`xp` = the experiment form, `def` = the default).
//! No model file is read.
//! `cargo test -p engine --release --test attn_sparse -- --ignored --nocapture`

use engine::attn::{AttnKernels, N_CHUNKS, TOP_BLOCKS};
use gpu::{Gpu, Heap, Staging};
use reference::ops::f32_to_f16;

const C: u64 = 4;
/// Cache cells of the test (positions stay below it).
const CELLS: u64 = 4096;
/// (position of column 0, selected blocks): cells = 4 · blocks + the tail of the column's position.
const CASES: [(u32, u32); 9] = [
    (5, 0),      // 2 tail cells only
    (62, 15),    // 63 cells: one chunk, not full
    (63, 16),    // 64 cells: one full chunk
    (64, 16),    // 65: the second chunk holds one cell
    (700, 175),  // every block selected
    (2051, 512), // full selection, no tail at column 0
    (2594, 512), // full selection + 3
    (3001, 511),
    (4090, 37),
];

fn f16_to_f64(h: u16) -> f64 {
    quant::f16_to_f32(h) as f64
}

#[test]
#[ignore = "needs the GPU"]
fn attn_sparse_same_bits() {
    let k = TOP_BLOCKS as usize;
    let nch = N_CHUNKS as usize;
    let g = Gpu::new().unwrap();
    let forms = [
        AttnKernels::with_forms(&g, false, true).unwrap(),
        AttnKernels::with_forms(&g, false, false).unwrap(),
    ];
    assert!(forms[0].xp_sparse && !forms[1].xp_sparse);
    let mut st = Staging::new(&g, 1 << 22).unwrap();
    #[cfg(feature = "kernel-tuning")]
    let grids = std::env::var("DECODE_GRIDS").unwrap_or_default();
    // The sweep downloads about a gigabyte of partials. Let Gpu::download
    // stage them into host RAM instead of reading through the PCIe BAR.
    let heap = Heap::Bar;
    #[cfg(feature = "kernel-tuning")]
    let heap = if grids.is_empty() { heap } else { Heap::Device };
    let mut ar = g.arena(heap, 48 << 20).unwrap();
    let mut a = |n: u64| ar.alloc(n).unwrap().addr;
    let step = a(256);
    let sel_words = C * (k as u64 + 4);
    let sel = a(sel_words * 4);
    let q = a(C * 4096 * 4);
    // [F16: 512 B per (cell, kv head), Q8_0: 272 B]
    let kc = [a(CELLS * 1024), a(CELLS * 544)];
    let vc = [a(CELLS * 1024), a(CELLS * 544)];
    let part_n = C as usize * 16 * nch * 258;
    let part = a(part_n as u64 * 4);
    let base = ar.buffer.addr;
    let mut seed = 11u32;
    let mut rnd = move || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 8) as f32 / (1u32 << 24) as f32
    };
    let put = |st: &mut Staging, at: u64, b: &[u8]| {
        st.upload(&g, &ar.buffer, at - base, b).unwrap();
        st.flush(&g).unwrap();
    };
    let qv: Vec<f32> = (0..C as usize * 4096)
        .map(|_| (rnd() - 0.5) * 6.0)
        .collect();
    put(
        &mut st,
        q,
        &qv.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
    );
    // F16 cells: K and V of both kv heads
    let mut cell16 =
        |n: usize| -> Vec<u16> { (0..n).map(|_| f32_to_f16((rnd() - 0.5) * 4.0)).collect() };
    let k16 = cell16(CELLS as usize * 512);
    let v16 = cell16(CELLS as usize * 512);
    let b16 = |v: &[u16]| v.iter().flat_map(|h| h.to_le_bytes()).collect::<Vec<u8>>();
    put(&mut st, kc[0], &b16(&k16));
    put(&mut st, vc[0], &b16(&v16));
    // Q8_0 cells: 8 f16 scales, 256 i8
    let mut cell8 = |n: usize| -> Vec<u8> {
        let mut o = Vec::with_capacity(n * 272);
        for _ in 0..n {
            for _ in 0..8 {
                o.extend(f32_to_f16(0.004 + rnd() * 0.03).to_le_bytes());
            }
            o.extend((0..256).map(|_| (rnd() * 256.0) as u8));
        }
        o
    };
    let k8 = cell8(CELLS as usize * 2);
    let v8 = cell8(CELLS as usize * 2);
    put(&mut st, kc[1], &k8);
    put(&mut st, vc[1], &v8);
    // the key of (cell, kv head j) as f64, in either format
    let key = |q8: bool, cell: usize, j: usize| -> Vec<f64> {
        if q8 {
            let b = &k8[(cell * 2 + j) * 272..][..272];
            (0..256)
                .map(|d| {
                    let s = f16_to_f64(u16::from_le_bytes([b[2 * (d / 32)], b[2 * (d / 32) + 1]]));
                    s * (b[16 + d] as i8) as f64
                })
                .collect()
        } else {
            k16[(cell * 2 + j) * 256..][..256]
                .iter()
                .map(|h| f16_to_f64(*h))
                .collect()
        }
    };

    #[cfg(feature = "kernel-tuning")]
    let mut trial = AttnKernels::with_xp(&g, false).unwrap();
    let mut cases = 0;
    let mut worst = 0f64;
    for &(pos, nsel) in &CASES {
        // every column: `nsel` ascending blocks below its own count of whole blocks
        let mut sv = vec![0u32; sel_words as usize];
        for c in 0..C as usize {
            let nv = (pos as usize + c + 1) / 4;
            assert!(nsel as usize <= nv && pos as u64 + C <= CELLS);
            let mut ids: Vec<u32> = (0..nv as u32).collect();
            for i in 0..nsel as usize {
                let j = i + (rnd() * (nv - i) as f32) as usize;
                ids.swap(i, j.min(nv - 1));
            }
            ids.truncate(nsel as usize);
            ids.sort_unstable();
            sv[c * (k + 4)..][..ids.len()].copy_from_slice(&ids);
            sv[c * (k + 4) + k] = nsel;
        }
        put(&mut st, step, &pos.to_le_bytes());
        put(
            &mut st,
            sel,
            &sv.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
        );
        for q8 in [false, true] {
            for cols in 1..=C as u32 {
                let run = |ak: &AttnKernels| {
                    let mut rec = g.record(false).unwrap();
                    rec.fill(&ar.buffer, part - base, part_n as u64 * 4, 0);
                    rec.barrier();
                    ak.record_sparse(
                        &mut rec,
                        step,
                        sel,
                        sel + k as u64 * 4,
                        q,
                        (kc[q8 as usize], vc[q8 as usize], q8),
                        part,
                        cols,
                    );
                    rec.barrier_host();
                    g.run(&rec.finish().unwrap()).unwrap();
                    let mut b = vec![0u8; part_n * 4];
                    g.download(&ar.buffer, part - base, &mut b).unwrap();
                    b
                };
                let want = run(&forms[0]);
                let got = run(&forms[1]);
                #[cfg(feature = "kernel-tuning")]
                if q8 && !grids.is_empty() {
                    for shape in grids.split(',') {
                        assert!(shape.starts_with('s'));
                        trial.select_grid(&g, shape).unwrap();
                        assert!(
                            run(&trial) == got,
                            "partial {shape} pos {pos} sel {nsel} cols {cols}"
                        );
                    }
                }
                if got != want {
                    let at = got
                        .chunks(4)
                        .zip(want.chunks(4))
                        .position(|(x, y)| x != y)
                        .unwrap();
                    panic!(
                        "pos {pos} sel {nsel} q8 {q8} cols {cols}: the default differs from the experiment form at float \
                         {at} (column {}, head {}, chunk {}, slot {})",
                        at / (16 * nch * 258),
                        at / (nch * 258) % 16,
                        at / 258 % nch,
                        at % 258
                    );
                }
                // m of chunk 0, column 0, all 16 heads against an f64 sum over the chunk's cells
                let pv: Vec<f32> = got
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                    .collect();
                let n = nsel as usize * 4 + (pos as usize + 1 - (pos as usize + 1) / 4 * 4);
                let cells: Vec<usize> = (0..n.min(64))
                    .map(|i| {
                        if i < nsel as usize * 4 {
                            sv[i / 4] as usize * 4 + i % 4
                        } else {
                            (pos as usize + 1) / 4 * 4 + (i - nsel as usize * 4)
                        }
                    })
                    .collect();
                for h in 0..16 {
                    let qh = &qv[256 * h..][..256];
                    let m = cells
                        .iter()
                        .map(|&cell| {
                            let kk = key(q8, cell, h / 8);
                            (0..256).map(|d| kk[d] * qh[d] as f64).sum::<f64>() / 16.0
                        })
                        .fold(f64::MIN, f64::max);
                    let got_m = pv[h * nch * 258] as f64;
                    let e = (got_m - m).abs() / m.abs().max(1.0);
                    worst = worst.max(e);
                    assert!(
                        e < 1e-5,
                        "pos {pos} sel {nsel} q8 {q8} head {h}: m {got_m} vs f64 {m}"
                    );
                    assert!(pv[h * nch * 258 + 1] >= 1.0, "l of a filled chunk");
                }
                cases += 1;
            }
        }
    }
    println!(
        "attn_sparse: {cases} cases ({} selections × F16 / Q8_0 cells × 1–4 columns): default = experiment form bit for bit; \
         chunk maxima vs f64 worst {worst:.1e}",
        CASES.len()
    );

    #[cfg(feature = "kernel-tuning")]
    {
        trial.destroy(&g);
        if !grids.is_empty() {
            println!("SPARSE_BITS {} {grids}", cases / 2);
            st.destroy(&g);
            for ak in forms {
                ak.destroy(&g);
            }
            g.free(ar.buffer);
            return;
        }
    }

    // timing: hot chains of one dispatch (the cache of the test is 4 MB: no memory wait in it)
    let min_of = |c: &gpu::Commands, n: usize| {
        let mut v: Vec<f64> = (0..n)
            .map(|_| g.run(c).unwrap().unwrap().total_us)
            .collect();
        v.sort_by(f64::total_cmp);
        v[0]
    };
    let reps = 50;
    for pass in 0..3 {
        for &(pos, nsel) in &[(700u32, 175u32), (2594, 512)] {
            let mut sv = vec![0u32; sel_words as usize];
            for c in 0..C as usize {
                for i in 0..nsel as usize {
                    sv[c * (k + 4) + i] = i as u32;
                }
                sv[c * (k + 4) + k] = nsel;
            }
            put(&mut st, step, &pos.to_le_bytes());
            put(
                &mut st,
                sel,
                &sv.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
            );
            for q8 in [false, true] {
                for (fi, ak) in forms.iter().enumerate() {
                    let mut line = format!(
                        "pass {pass} {} {} cells {:>4}, us per dispatch:",
                        if fi == 0 { "xp " } else { "def" },
                        if q8 { "q8_0" } else { "f16 " },
                        nsel * 4 + (pos + 1) % 4
                    );
                    for cols in 1..=C as u32 {
                        let mut rec = g.record_span().unwrap();
                        for _ in 0..reps {
                            ak.record_sparse(
                                &mut rec,
                                step,
                                sel,
                                sel + k as u64 * 4,
                                q,
                                (kc[q8 as usize], vc[q8 as usize], q8),
                                part,
                                cols,
                            );
                            rec.barrier();
                        }
                        let c = rec.finish().unwrap();
                        line += &format!("  {cols}: {:.2}", min_of(&c, 9) / reps as f64);
                    }
                    println!("{line}");
                }
            }
        }
    }
    st.destroy(&g);
    for ak in forms {
        ak.destroy(&g);
    }
    g.free(ar.buffer);
}
