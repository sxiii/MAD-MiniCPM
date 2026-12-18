//! The prefill's expert GEMMs alone, without the model load (TODO F24): one layer's `ffn_gate_exps` and
//! `ffn_down_exps`, a synthetic chunk in which every expert has a run of `EXP_RUN` pairs (32 / 64 / 128 =
//! what a chunk of 1,024 / 2,048 / 4,096 tokens gives each of the 256 experts on average), the product
//! checked against the CPU on the same operands, then timed. The last submissions of the process are the
//! timed chain and nothing else — what a capture (`MESA_VK_TRACE=rgp`) should see.
//!
//! `cargo test -p engine --release --test exp_chain -- --ignored --nocapture`
//!   EXP_RUN=32,64,128   pairs per expert (multiples of 16, ≤ 128), one case each
//!   EXP_ONLY=gate|down  one of the two products (default both)
//!   EXP_SPLIT=1         the two-product kernels (`gemm_exps_iq4_xs`, `gemm_expi_q4_k`) on split operands
//!                       instead of the served single-f16 ones (`gemm_exp_iq4_xs`, `gemm_exp_q4_k`)
//!   EXP_AHEAD=0|1|2|4   single-f16 kernels: k-steps whose pair tiles are in flight (TODO F25; 0 = load at use)
//!   EXP_WAHEAD=1        with EXP_AHEAD: the next weight block's words loaded before the products (TODO F25)
//!   EXP_EXPERTS=n       upload only the first n experts (every item then reads expert `i % n`); 256
//!   EXP_LAYER=20        trunk layer the weights come from
//!   EXP_REPS=20         timed submissions per case; EXP_CHAIN=n dispatches per submission (1)

use engine::gemm::{Gemm, pad, x_bytes};
use gguf::Model;
use gpu::{Args, Gpu, Heap, Staging, kernels};
use rayon::prelude::*;
use reference::ops::f32_to_f16;

const EXPERTS: u32 = 256;

#[repr(C)]
#[derive(Clone, Copy)]
struct ExpArgs {
    w: u64,
    w_stride: u64,
    items: u64,
    b: u64,
    c: u64,
    row_bytes: u32,
    k: u32,
    c_stride: u32,
    pad: u32,
    b_lo: u64,
    /// `gemm_expi` only: sub-block means of the activations
    s: u64,
}
unsafe impl Args for ExpArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct SubsumArgs {
    x: u64,
    dst: u64,
    stride: u32,
    pairs: u32,
    nb: u32,
    pad: u32,
}
unsafe impl Args for SubsumArgs {}

fn as_bytes<T>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, size_of_val(v)) }
}

fn env_u32(key: &str, default: u32) -> u32 {
    std::env::var(key).map_or(default, |v| {
        v.parse().unwrap_or_else(|_| panic!("{key} = {v}"))
    })
}

/// f16 bits → f32 (the operands the single-f16 kernels multiply).
fn f16_to_f32(h: u16) -> f32 {
    let (s, e, f) = ((h >> 15) as u32, ((h >> 10) & 31) as u32, (h & 1023) as u32);
    let v = match e {
        0 => f as f32 * 2f32.powi(-24),
        31 => f32::INFINITY,
        _ => (1024 + f) as f32 * 2f32.powi(e as i32 - 25),
    };
    if s == 1 { -v } else { v }
}

#[test]
#[ignore = "needs the GPU"]
fn exp_chain() {
    let runs: Vec<u32> = std::env::var("EXP_RUN")
        .unwrap_or("32,64,128".into())
        .split(',')
        .map(|v| v.parse().unwrap())
        .collect();
    assert!(
        runs.iter().all(|r| r % 16 == 0 && (16..=128).contains(r)),
        "EXP_RUN {runs:?}"
    );
    let only = std::env::var("EXP_ONLY").ok();
    let split = std::env::var("EXP_SPLIT").is_ok_and(|v| v == "1");
    let ahead = env_u32("EXP_AHEAD", 0);
    assert!(matches!(ahead, 0 | 1 | 2 | 4), "EXP_AHEAD = {ahead}");
    let wahead = env_u32("EXP_WAHEAD", 0);
    assert!(
        wahead <= 1 && (wahead == 0 || ahead != 0),
        "EXP_WAHEAD = {wahead} needs EXP_AHEAD"
    );
    let nexp = env_u32("EXP_EXPERTS", EXPERTS).clamp(1, EXPERTS);
    let layer = env_u32("EXP_LAYER", 20);
    let reps = env_u32("EXP_REPS", 20).max(1);
    let chain = env_u32("EXP_CHAIN", 1).max(1);
    let m = Model::open(gguf::locate::model_path()).unwrap();
    let g = Gpu::new().unwrap();
    let gm = Gemm::new(&g, split).unwrap();
    let mut st = Staging::new(&g, 64 << 20).unwrap();
    let subsum = g.kernel("pf_subsum", kernels::PF_SUBSUM, 32, &[]).unwrap();
    let max_run = *runs.iter().max().unwrap();
    let max_pairs = EXPERTS * max_run;
    // work list as pf_moe_sort writes it: (expert, first pair, pairs, 0)
    let items = g
        .buffer(Heap::Device, (EXPERTS as u64 * 16).next_multiple_of(256))
        .unwrap();
    println!(
        "layer {layer}, {nexp} expert(s) uploaded, {} kernels, {reps} submissions of {chain} dispatch(es)",
        if split {
            "two-product (split)"
        } else {
            "single-f16 (served)"
        }
    );
    if !split && ahead != 0 {
        println!(
            "EXP_AHEAD={ahead} EXP_WAHEAD={wahead}: pair tiles of {ahead} k-step(s) in flight{}, every value compared with EXP_AHEAD=0",
            if wahead != 0 {
                ", the next weight block loaded before the products"
            } else {
                ""
            }
        );
    }
    println!(
        "{:<26} {:>6} {:>4} {:>5} {:>7} {:>9} {:>10} {:>10} {:>11} {:>9} {:>9}",
        "kernel",
        "type",
        "run",
        "K",
        "pairs",
        "max err",
        "median us",
        "min us",
        "us/1024 tok",
        "GB/s w",
        "TMAC/s"
    );
    for (role, k, rows) in [("gate", 2048u32, 512u32), ("down", 512, 2048)] {
        if only.as_deref().is_some_and(|o| o != role) {
            continue;
        }
        let name = format!("blk.{layer}.ffn_{role}_exps.weight");
        let t = m
            .tensor(&name)
            .unwrap_or_else(|| panic!("no tensor {name}"));
        assert_eq!(
            (t.dims[0] as u32, t.dims[1] as u32, t.dims[2] as u32),
            (k, rows, EXPERTS)
        );
        let rb = t.ty.row_bytes(k as u64);
        let stride = rb * rows as u64;
        let (kname, spv): (&'static str, &[u8]) = match (t.ty, split) {
            (gguf::GgmlType::IQ4_XS, false) => ("gemm_exp_iq4_xs", kernels::GEMM_EXP_IQ4_XS),
            (gguf::GgmlType::IQ4_XS, true) => ("gemm_exps_iq4_xs", kernels::GEMM_EXPS_IQ4_XS),
            (gguf::GgmlType::Q4_K, false) => ("gemm_exp_q4_k", kernels::GEMM_EXP_Q4_K),
            (gguf::GgmlType::Q4_K, true) => ("gemm_expi_q4_k", kernels::GEMM_EXPI_Q4_K),
            (ty, _) => panic!("{name}: no expert GEMM for {ty:?}"),
        };
        let with_s = kname == "gemm_expi_q4_k";
        // the single-f16 kernels take SPLIT as constant 0; the two-product ones have none
        let kern = if split {
            g.kernel(kname, spv, 32, &[])
        } else {
            g.kernel(kname, spv, 32, &[0, ahead, wahead])
        }
        .unwrap();
        // the form without load-ahead, to compare every result bit with (TODO F25)
        let kern0 = (!split && ahead != 0).then(|| g.kernel(kname, spv, 32, &[0, 0]).unwrap());
        let wbuf = g
            .buffer(Heap::Device, (stride * nexp as u64).next_multiple_of(256))
            .unwrap();
        st.upload(&g, &wbuf, 0, m.rows(t, 0, nexp as u64 * rows as u64))
            .unwrap();
        // activations of the largest case; smaller runs use its first pairs
        let x: Vec<f32> = (0..max_pairs as usize * k as usize)
            .into_par_iter()
            .map(|i| {
                let h = (i as u32).wrapping_mul(2_654_435_761) ^ 0x5bd1_e995;
                let h = (h ^ (h >> 15)).wrapping_mul(0x2c1b_3c6d);
                (h >> 8) as f32 / (1u32 << 23) as f32 - 1.0
            })
            .collect();
        let xbuf = g.buffer(Heap::Device, x.len() as u64 * 4).unwrap();
        st.upload(&g, &xbuf, 0, as_bytes(&x)).unwrap();
        st.flush(&g).unwrap();
        let bbuf = g.buffer(Heap::Device, 2 * x_bytes(max_pairs, k)).unwrap();
        let b_lo = bbuf.addr + x_bytes(max_pairs, k);
        let sbuf = g
            .buffer(
                Heap::Device,
                (max_pairs as u64 * (k as u64 / 256) * 32).next_multiple_of(256),
            )
            .unwrap();
        let cbuf = g
            .buffer(Heap::Device, max_pairs as u64 * rows as u64 * 4)
            .unwrap();
        g.once(|r| {
            gm.record_pack_as(r, xbuf.addr, k, k, max_pairs, bbuf.addr, b_lo, split);
            if with_s {
                r.dispatch(
                    &subsum,
                    [(max_pairs * (k / 256) * 8).div_ceil(256), 1, 1],
                    &SubsumArgs {
                        x: xbuf.addr,
                        dst: sbuf.addr,
                        stride: k,
                        pairs: max_pairs,
                        nb: k / 256,
                        pad: 0,
                    },
                );
            }
        })
        .unwrap();
        for &run in &runs {
            let pairs = EXPERTS * run;
            assert_eq!(pad(pairs), pairs);
            let list: Vec<u32> = (0..EXPERTS)
                .flat_map(|i| [i % nexp, i * run, run, 0])
                .collect();
            st.upload(&g, &items, 0, as_bytes(&list)).unwrap();
            st.flush(&g).unwrap();
            let args = ExpArgs {
                w: wbuf.addr,
                w_stride: stride,
                items: items.addr,
                b: bbuf.addr,
                c: cbuf.addr,
                row_bytes: rb as u32,
                k,
                c_stride: rows,
                pad: 0,
                b_lo: if split { b_lo } else { 0 },
                s: if with_s { sbuf.addr } else { 0 },
            };
            let c_len = pairs as usize * rows as usize * 4;
            let plain = kern0.as_ref().map(|k0| {
                g.once(|r| {
                    r.fill(&cbuf, 0, cbuf.size, 0x7fc0_0000);
                    r.barrier();
                    r.dispatch(k0, [EXPERTS, rows / 64, 1], &args);
                })
                .unwrap();
                let mut c = vec![0u8; c_len];
                g.download(&cbuf, 0, &mut c).unwrap();
                c
            });
            g.once(|r| {
                r.fill(&cbuf, 0, cbuf.size, 0x7fc0_0000); // NaN: unwritten cells fail the check
                r.barrier();
                r.dispatch(&kern, [EXPERTS, rows / 64, 1], &args);
            })
            .unwrap();
            if let Some(plain) = plain {
                let mut c = vec![0u8; c_len];
                g.download(&cbuf, 0, &mut c).unwrap();
                let differ = c
                    .chunks_exact(4)
                    .zip(plain.chunks_exact(4))
                    .filter(|(a, b)| a != b)
                    .count();
                assert_eq!(
                    differ,
                    0,
                    "{kname} run {run}: {differ} of {} values differ from EXP_AHEAD=0",
                    c_len / 4
                );
            }
            // check: a few experts, their first and last pair, every row
            let mut worst = 0f64;
            for item in [0u32, 1, 97, 255] {
                let e = item % nexp;
                let w = quant::dequantize_rows(&m, t, e as u64 * rows as u64, rows as u64);
                for pair in [item * run, item * run + run - 1] {
                    let mut c = vec![0f32; rows as usize];
                    g.download(&cbuf, pair as u64 * rows as u64 * 4, unsafe {
                        std::slice::from_raw_parts_mut(c.as_mut_ptr() as *mut u8, rows as usize * 4)
                    })
                    .unwrap();
                    let xp = &x[pair as usize * k as usize..][..k as usize];
                    for (row, &got) in c.iter().enumerate() {
                        let wr = &w[row * k as usize..][..k as usize];
                        let (mut s, mut sa) = (0f64, 0f64);
                        for (&wv, &xv) in wr.iter().zip(xp) {
                            // single f16: the product of the rounded operands; split: of the exact ones
                            let (a, b) = if split {
                                (wv as f64, xv as f64)
                            } else {
                                (
                                    f16_to_f32(f32_to_f16(wv)) as f64,
                                    f16_to_f32(f32_to_f16(xv)) as f64,
                                )
                            };
                            s += a * b;
                            sa += (a * b).abs();
                        }
                        assert!(
                            got.is_finite(),
                            "{kname} run {run}: pair {pair} row {row} not written"
                        );
                        worst = worst.max((got as f64 - s).abs() / sa.max(1e-30));
                    }
                }
            }
            assert!(worst < 6e-6, "{kname} run {run}: error {worst:e} of Σ|w·x|");
            // the timed chain: nothing but the product
            let mut r = g.record(true).unwrap();
            for _ in 0..chain {
                r.dispatch(&kern, [EXPERTS, rows / 64, 1], &args);
                r.barrier();
            }
            let c = r.finish().unwrap();
            let mut us: Vec<f64> = (0..reps)
                .map(|_| g.run(&c).unwrap().unwrap().total_us / chain as f64)
                .collect();
            us.sort_by(f64::total_cmp);
            let med = us[us.len() / 2];
            let tokens = pairs as f64 / 8.0;
            println!(
                "{:<26} {:>6} {:>4} {:>5} {:>7} {:>9.1e} {:>10.0} {:>10.0} {:>11.0} {:>9.1} {:>9.2}",
                format!("{kname} ({role})"),
                format!("{:?}", t.ty),
                run,
                k,
                pairs,
                worst,
                med,
                us[0],
                med * 1024.0 / tokens,
                (stride * EXPERTS as u64) as f64 / 1e9 / (med * 1e-6),
                pairs as f64 * rows as f64 * k as f64 / 1e12 / (med * 1e-6),
            );
        }
        for b in [wbuf, xbuf, bbuf, sbuf, cbuf] {
            g.free(b);
        }
        g.destroy_kernel(kern);
        if let Some(k0) = kern0 {
            g.destroy_kernel(k0);
        }
    }
}
