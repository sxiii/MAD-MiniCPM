//! todo/2026-12-09-prefill.md F13: gate + up + SwiGLU of the prefill's routed experts in one kernel
//! (`gemm_expgu_iq4_xs.comp`) against the three dispatches of today (`gemm_exp_iq4_xs` for gate and for
//! up, `swiglu_pack16`), single f16, one layer's real expert tensors and a synthetic chunk in which every
//! expert has a run of `EXP_RUN` pairs (as `--test exp_chain`): the f16 tiles of h compared, then both
//! timed as one submission each. (h: one f16 step off where the two roundings of
//! `swiglu_pack16` and the one rounding of the fused kernel disagree, about 6e-5 of the values.)
//! `cargo test -p engine --release --test exp_gu -- --ignored --nocapture`
//!   EXP_RUN=32,64,128   pairs per expert (multiples of 16, ≤ 128), one case each
//!   EXP_LAYER=20        trunk layer the weights come from
//!   EXP_REPS=20         timed submissions per case
use engine::gemm::{Gemm, pad, x_bytes};
use gguf::Model;
use gpu::{Args, Gpu, Heap, Staging, kernels};
use rayon::prelude::*;

const EXPERTS: u32 = 256;
const FF: u32 = 512;
const K: u32 = 2048;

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
}
unsafe impl Args for ExpArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct SwigluPackArgs {
    g: u64,
    u: u64,
    dst: u64,
    stride: u32,
    n: u32,
    n_pad: u32,
    kg: u32,
}
unsafe impl Args for SwigluPackArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct GuArgs {
    wg: u64,
    wu: u64,
    w_stride: u64,
    items: u64,
    b: u64,
    h: u64,
    row_bytes: u32,
    k: u32,
    rows: u32,
    pad: u32,
}
unsafe impl Args for GuArgs {}

fn as_bytes<T>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, size_of_val(v)) }
}

fn env_u32(key: &str, default: u32) -> u32 {
    std::env::var(key).map_or(default, |v| {
        v.parse().unwrap_or_else(|_| panic!("{key} = {v}"))
    })
}

#[test]
#[ignore = "needs the GPU"]
fn gu_vs_three() {
    compare(&[]);
}

/// KT3. The reference here is the original fused kernel. Exercise both
/// even and odd counts of pair tiles, including a wave with no live pairs.
#[cfg(feature = "kernel-tuning")]
#[test]
#[ignore = "needs the GPU"]
fn gu_grid_bits() {
    let skip = std::env::var("GU_WG_SKIP").unwrap_or_default();
    let sizes: Vec<u32> = [64, 128]
        .into_iter()
        .filter(|wg| !skip.split(',').any(|v| v == wg.to_string()))
        .collect();
    assert!(!sizes.is_empty());
    compare(&sizes);
}

fn compare(sizes: &[u32]) {
    let runs: Vec<u32> = std::env::var("EXP_RUN")
        .unwrap_or("32,64,128".into())
        .split(',')
        .map(|v| v.parse().unwrap())
        .collect();
    assert!(
        runs.iter().all(|r| r % 16 == 0 && (16..=128).contains(r)),
        "EXP_RUN {runs:?}"
    );
    let (layer, reps) = (env_u32("EXP_LAYER", 20), env_u32("EXP_REPS", 20).max(1));
    let m = Model::open(gguf::locate::model_path()).unwrap();
    let g = Gpu::new().unwrap();
    let gm = Gemm::new(&g, false).unwrap();
    let mut st = Staging::new(&g, 64 << 20).unwrap();
    // the served kernels: single f16, pair tiles one k-step ahead
    let exp = g
        .kernel("gemm_exp_iq4_xs", kernels::GEMM_EXP_IQ4_XS, 32, &[0, 1, 0])
        .unwrap();
    let pack = g
        .kernel("swiglu_pack16", kernels::SWIGLU_PACK16, 32, &[])
        .unwrap();
    let fused = g
        .kernel("gemm_expgu_iq4_xs", kernels::GEMM_EXPGU_IQ4_XS, 32, &[])
        .unwrap();
    let mut wbufs = Vec::new();
    let mut geom = (0u64, 0u64);
    for role in ["gate", "up"] {
        let name = format!("blk.{layer}.ffn_{role}_exps.weight");
        let t = m
            .tensor(&name)
            .unwrap_or_else(|| panic!("no tensor {name}"));
        assert_eq!(
            (t.dims[0] as u32, t.dims[1] as u32, t.dims[2] as u32),
            (K, FF, EXPERTS)
        );
        assert_eq!(t.ty, gguf::GgmlType::IQ4_XS, "{name}");
        let rb = t.ty.row_bytes(K as u64);
        geom = (rb, rb * FF as u64);
        let b = g
            .buffer(
                Heap::Device,
                (geom.1 * EXPERTS as u64).next_multiple_of(256),
            )
            .unwrap();
        st.upload(&g, &b, 0, m.rows(t, 0, EXPERTS as u64 * FF as u64))
            .unwrap();
        st.flush(&g).unwrap();
        wbufs.push(b);
    }
    let (rb, stride) = geom;
    let max_run = *runs.iter().max().unwrap();
    let max_pairs = EXPERTS * max_run;
    let x: Vec<f32> = (0..max_pairs as usize * K as usize)
        .into_par_iter()
        .map(|i| {
            let h = (i as u32).wrapping_mul(2_654_435_761) ^ 0x5bd1_e995;
            let h = (h ^ (h >> 15)).wrapping_mul(0x2c1b_3c6d);
            (h >> 8) as f32 / (1u32 << 23) as f32 - 1.0
        })
        .collect();
    let buf = |bytes: u64| g.buffer(Heap::Device, bytes.next_multiple_of(256)).unwrap();
    let xbuf = buf(x.len() as u64 * 4);
    for (i, piece) in as_bytes(&x).chunks(32 << 20).enumerate() {
        st.upload(&g, &xbuf, (i as u64) << 25, piece).unwrap();
        st.flush(&g).unwrap();
    }
    let bbuf = buf(x_bytes(max_pairs, K));
    let c_bytes = max_pairs as u64 * FF as u64 * 4;
    let (gbuf, ubuf) = (buf(c_bytes), buf(c_bytes));
    let h_bytes = x_bytes(max_pairs, FF);
    let (h_ref, h_new) = (buf(h_bytes), buf(h_bytes));
    let items = buf(EXPERTS as u64 * 16);
    g.once(|r| gm.record_pack_as(r, xbuf.addr, K, K, max_pairs, bbuf.addr, 0, false))
        .unwrap();
    println!(
        "layer {layer}, single f16, {reps} submissions; three = gate, up (pair tiles one step ahead), barrier, swiglu_pack16"
    );
    for &run in &runs {
        let pairs = EXPERTS * run;
        assert_eq!(pad(pairs), pairs);
        let list: Vec<u32> = (0..EXPERTS).flat_map(|i| [i, i * run, run, 0]).collect();
        st.upload(&g, &items, 0, as_bytes(&list)).unwrap();
        st.flush(&g).unwrap();
        let exp_args = |w: u64, c: u64| ExpArgs {
            w,
            w_stride: stride,
            items: items.addr,
            b: bbuf.addr,
            c,
            row_bytes: rb as u32,
            k: K,
            c_stride: FF,
            pad: 0,
            b_lo: 0,
        };
        let three = |r: &mut gpu::Recorder<'_>| {
            r.dispatch(
                &exp,
                [EXPERTS, FF / 64, 1],
                &exp_args(wbufs[0].addr, gbuf.addr),
            );
            r.dispatch(
                &exp,
                [EXPERTS, FF / 64, 1],
                &exp_args(wbufs[1].addr, ubuf.addr),
            );
            r.barrier();
            r.dispatch(
                &pack,
                [pairs * (FF / 16) / 256, 1, 1],
                &SwigluPackArgs {
                    g: gbuf.addr,
                    u: ubuf.addr,
                    dst: h_ref.addr,
                    stride: FF,
                    n: pairs,
                    n_pad: pairs,
                    kg: FF / 16,
                },
            );
        };
        let dispatch = |r: &mut gpu::Recorder<'_>, k: &gpu::Kernel, rows, out| {
            r.dispatch(
                k,
                [EXPERTS, FF / rows, 1],
                &GuArgs {
                    wg: wbufs[0].addr,
                    wu: wbufs[1].addr,
                    w_stride: stride,
                    items: items.addr,
                    b: bbuf.addr,
                    h: out,
                    row_bytes: rb as u32,
                    k: K,
                    rows: FF,
                    pad: 0,
                },
            );
        };
        let one = |r: &mut gpu::Recorder<'_>| dispatch(r, &fused, 64, h_new.addr);
        // NaN patterns of different bits in the two outputs: a tile the fused kernel leaves out differs
        g.once(|r| {
            r.fill(&h_ref, 0, h_ref.size, 0x7e01_7e01);
            r.fill(&h_new, 0, h_new.size, 0x7e02_7e02);
            r.barrier();
            if sizes.is_empty() {
                three(r);
            }
            one(r);
        })
        .unwrap();
        let n = x_bytes(pairs, FF) as usize;
        let (mut want, mut got) = (vec![0u8; n], vec![0u8; n]);
        for (i, (a, b)) in want
            .chunks_mut(32 << 20)
            .zip(got.chunks_mut(32 << 20))
            .enumerate()
        {
            if sizes.is_empty() {
                g.download(&h_ref, (i as u64) << 25, a).unwrap();
            }
            g.download(&h_new, (i as u64) << 25, b).unwrap();
        }
        if !sizes.is_empty() {
            for &wg in sizes {
                let k = g
                    .kernel(
                        "gemm_expgu_iq4_xs",
                        kernels::XP_GEMM_EXPGU_IQ4_XS,
                        32,
                        &[wg],
                    )
                    .unwrap();
                g.once(|r| {
                    r.fill(&h_ref, 0, h_ref.size, 0x7e01_7e01);
                    r.barrier();
                    dispatch(r, &k, wg / 4, h_ref.addr);
                })
                .unwrap();
                for (i, dst) in want.chunks_mut(32 << 20).enumerate() {
                    g.download(&h_ref, (i as u64) << 25, dst).unwrap();
                }
                assert!(want == got, "expert output mismatch at run {run}, wg {wg}");
                println!("GU_BITS {wg} {run} {}", n / 2);
                g.destroy_kernel(k);
            }
            continue;
        }
        // The gate and up sums are the same bits; the last product of the SwiGLU is rounded once here (fused
        // with the f16 conversion) and twice in swiglu_pack16: a value may be one f16 step away, no more.
        let (mut differ, mut far) = (0usize, 0usize);
        for (a, b) in want.chunks_exact(2).zip(got.chunks_exact(2)) {
            let (a, b) = (
                u16::from_le_bytes([a[0], a[1]]),
                u16::from_le_bytes([b[0], b[1]]),
            );
            if a != b {
                differ += 1;
                far += (a.abs_diff(b) != 1) as usize;
            }
        }
        let nonzero = want
            .chunks_exact(2)
            .filter(|a| a[0] != 0 || a[1] != 0)
            .count();
        println!(
            "run {run:>3}: {differ} of {} f16 values of h differ ({:.1e}), {far} by more than one step ({nonzero} not zero)",
            n / 2,
            differ as f64 / (n / 2) as f64
        );
        assert!(nonzero > n / 4, "the reference h is empty");
        assert!(
            far == 0 && differ * 2000 < n / 2,
            "run {run}: the fused kernel differs"
        );
        let time = |f: &dyn Fn(&mut gpu::Recorder<'_>)| {
            let mut r = g.record(true).unwrap();
            f(&mut r);
            r.barrier();
            let c = r.finish().unwrap();
            let mut us: Vec<f64> = (0..reps)
                .map(|_| g.run(&c).unwrap().unwrap().total_us)
                .collect();
            us.sort_by(f64::total_cmp);
            (us[us.len() / 2], us[0])
        };
        let (t0, _) = time(&three);
        let (f1, fmin) = time(&one);
        let (t1, _) = time(&three);
        let (f2, _) = time(&one);
        let (t, f) = ((t0 + t1) / 2.0, (f1 + f2) / 2.0);
        println!(
            "time run {run:>3}: three {t0:.0}, {t1:.0} us; fused {f1:.0}, {f2:.0} us (min {fmin:.0}) = {:+.1} %; per layer of a {}-token chunk {:.0} -> {:.0} us",
            (f / t - 1.0) * 100.0,
            pairs / 8,
            t,
            f
        );
    }
    for b in wbufs
        .into_iter()
        .chain([xbuf, bbuf, gbuf, ubuf, h_ref, h_new, items])
    {
        g.free(b);
    }
    for k in [exp, pack, fused] {
        g.destroy_kernel(k);
    }
    st.destroy(&g);
    gm.destroy(&g);
}
