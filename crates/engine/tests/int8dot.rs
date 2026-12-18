//! TODO K9: integer dot products with int8 activations — the micro-benchmark before any of it enters
//! the engine. The routed down projection (`mvr_q4_k`, Q4_K, K 512 × 2048 rows) is where the float
//! arithmetic and the weight conversions are the largest share of the row body (P1: 80 % of 98 ops);
//! `kernels/xp_mvr_q4_k_i8.comp` is that kernel with the lane's 32 activations as int8 (one scale per
//! lane) and one `v_dot4_i32_iu8` per weight word (row body 37 ops). `mvr_q4_k_int8` runs it against the
//! shipped kernel: the error the number format costs on two kinds of input, then cold chains at 8–32
//! slots and 64 / 128 / 256 rows per workgroup (the int8 form pays a prologue per workgroup).
//! `cargo test -p engine --release --test int8dot -- --ignored --nocapture`

use engine::matvec::{Batch, MatVec, MvArgs, Shapes};
use gguf::GgmlType;
use gpu::{Gpu, Heap, Staging, kernels};

const K: usize = 512;
const ROWS: usize = 2048;

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let (mut d, mut n) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        d += (*x as f64 - *y as f64).powi(2);
        n += (*y as f64).powi(2);
    }
    (d / n.max(1e-300)).sqrt()
}

#[test]
#[ignore = "needs the GPU"]
fn mvr_q4_k_int8() {
    let mp = gguf::locate::model_path();
    let m = gguf::Model::open(&mp).unwrap();
    let g = Gpu::new().unwrap();
    let (dw, _) = engine::weights::load(&g, &m, 1 << 30).unwrap();
    let mut mv = MatVec::new(&g).unwrap();
    mv.rows_kernels = true;
    let def = Shapes::from_env();
    let mut ar = g.arena(Heap::Bar, 8 << 20).unwrap();
    let x = ar.alloc((32 * K * 4) as u64).unwrap().addr;
    let y = ar.alloc((32 * ROWS * 4) as u64).unwrap().addr;
    let ids = ar.alloc(32 * 4).unwrap().addr;
    let base = ar.buffer.addr;
    let mut st = Staging::new(&g, 1 << 20).unwrap();
    let mut seed = 7u32;
    let mut uni = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5
    };
    // two kinds of activations: uniform noise, and silu(a) · b of two sums of noise (the shape of what
    // the down projection reads: many values near zero, a few large)
    let flat: Vec<f32> = (0..32 * K).map(|_| uni()).collect();
    let tailed: Vec<f32> = (0..32 * K)
        .map(|_| {
            let a: f32 = (0..6).map(|_| uni()).sum::<f32>() * 3.0;
            let b: f32 = (0..6).map(|_| uni()).sum::<f32>() * 3.0;
            a / (1.0 + (-a).exp()) * b
        })
        .collect();
    let slot_ids: Vec<u8> = (0..32u32).flat_map(|s| (7 * s + 3).to_le_bytes()).collect();
    st.upload(&g, &ar.buffer, ids - base, &slot_ids).unwrap();
    st.flush(&g).unwrap();
    let ts: Vec<_> = (0..40)
        .map(|il| dw.get(&format!("blk.{il}.ffn_down_exps.weight")).unwrap())
        .filter(|t| t.ty == GgmlType::Q4_K)
        .collect();
    assert!(ts.len() >= 30, "{} Q4_K down matrices", ts.len());
    for t in &ts {
        assert_eq!(
            (t.dims[0], t.dims[1]),
            (K as u64, ROWS as u64),
            "{}",
            t.name
        );
    }
    let xp = g
        .kernel("xp_mvr_q4_k_i8", kernels::XP_MVR_Q4_K_I8, def.wave, &[1, 1])
        .unwrap();
    // one product per slot: the shipped kernel (float) or the experiment (int8), `rpg` rows per workgroup
    let record = |rec: &mut gpu::Recorder<'_>,
                  mv: &mut MatVec,
                  t: &engine::weights::DeviceTensor,
                  slots: u32,
                  rpg: u32,
                  int8: bool| {
        let w_stride = t.bytes / t.dims[2];
        if !int8 {
            mv.shapes = Shapes {
                dedup: false,
                mvr_rpg: [def.mvr_rpg[0], rpg],
                ..def
            };
            let bt = Batch {
                slots,
                ids,
                w_stride,
                x_stride: K as u32,
                x_div: 1,
                y_stride: ROWS as u32,
                ..Batch::ONE
            };
            mv.record_batch(rec, t.ty, t.addr, K as u64, ROWS as u32, x, y, &bt);
            return;
        }
        let args = MvArgs {
            w: t.addr,
            x,
            y,
            row_bytes: t.ty.row_bytes(K as u64) as u32,
            units: (K / 64) as u32,
            rows: ROWS as u32,
            x_div: 1,
            ids,
            w_stride,
            x_stride: K as u32,
            y_stride: ROWS as u32,
            x_col: 0,
            y_col: 0,
        };
        rec.dispatch(&xp, [(ROWS as u32).div_ceil(rpg), slots, 1], &args);
    };

    // error of the number format: int8 against the shipped kernel, per slot output (2048 rows)
    for (kind, xs) in [("uniform", &flat), ("silu(a)·b", &tailed)] {
        st.upload(&g, &ar.buffer, x - base, unsafe {
            std::slice::from_raw_parts(xs.as_ptr() as *const u8, xs.len() * 4)
        })
        .unwrap();
        st.flush(&g).unwrap();
        let mut errs: Vec<f64> = Vec::new();
        for t in &ts {
            let mut out = [Vec::new(), Vec::new()];
            for (o, int8) in out.iter_mut().zip([false, true]) {
                let mut rec = g.record(false).unwrap();
                rec.fill(&ar.buffer, y - base, (32 * ROWS * 4) as u64, 0x7fc0_0000);
                rec.barrier();
                record(&mut rec, &mut mv, t, 32, def.mvr_rpg[1], int8);
                rec.barrier_host();
                g.run(&rec.finish().unwrap()).unwrap();
                let mut b = vec![0u8; 32 * ROWS * 4];
                g.download(&ar.buffer, y - base, &mut b).unwrap();
                *o = b
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect::<Vec<f32>>();
            }
            assert!(out[1].iter().all(|v| v.is_finite()), "{}", t.name);
            for s in 0..32 {
                let r = s * ROWS..(s + 1) * ROWS;
                errs.push(rel_l2(&out[1][r.clone()], &out[0][r]));
            }
        }
        errs.sort_by(f64::total_cmp);
        println!(
            "int8 activations against float, {kind}: rel-L2 of a slot's 2048 outputs over {} products: \
             median {:.2e}, 90 % {:.2e}, worst {:.2e}",
            errs.len(),
            errs[errs.len() / 2],
            errs[errs.len() * 9 / 10],
            errs[errs.len() - 1]
        );
        // a wrong decode would be off by the size of the output, not by a rounding step
        assert!(
            errs[errs.len() / 2] < 0.05,
            "{kind}: the int8 form is wrong"
        );
    }

    // cold chains: every layer's matrix once per chain, µs per layer (minimum of 25)
    for pass in 0..3 {
        for rpg in [64u32, 128, 256] {
            for int8 in [false, true] {
                let mut line = format!(
                    "pass {pass} rpg {rpg:<3} {:<5}",
                    if int8 { "int8" } else { "float" }
                );
                for slots in [8u32, 16, 24, 32] {
                    let mut rec = g.record_span().unwrap();
                    for t in &ts {
                        record(&mut rec, &mut mv, t, slots, rpg, int8);
                        rec.barrier();
                    }
                    let c = rec.finish().unwrap();
                    let mut v: Vec<f64> = (0..25)
                        .map(|_| g.run(&c).unwrap().unwrap().total_us)
                        .collect();
                    v.sort_by(f64::total_cmp);
                    line += &format!("  {}: {:6.2}", slots / 8, v[0] / ts.len() as f64);
                }
                println!("{line}");
            }
        }
    }
    mv.shapes = def;
    g.destroy_kernel(xp);
    st.destroy(&g);
    mv.destroy(&g);
    g.free(ar.buffer);
    dw.free(&g);
}
