//! `swiglu_pack16.comp` (TODO F11) against `swiglu.comp` followed by `pack16.comp`: the same f16 tiles
//! bit for bit, on values that cover the gate's range, the f16 subnormals and a partly filled tile.
//! Then the time of both forms at the pair counts of a 1,024- and a 2,048-token chunk.
//! `cargo test -p engine --release --test swiglu_pack -- --ignored --nocapture`

use engine::gemm::{Gemm, pad, x_bytes};
use gpu::{Args, Gpu, Heap, Staging, kernels};

const FF: u32 = 512;

#[repr(C)]
#[derive(Clone, Copy)]
struct Swiglu {
    g: u64,
    u: u64,
    h: u64,
    n: u32,
    pad: u32,
}
unsafe impl Args for Swiglu {}

#[repr(C)]
#[derive(Clone, Copy)]
struct Fused {
    g: u64,
    u: u64,
    dst: u64,
    stride: u32,
    n: u32,
    n_pad: u32,
    kg: u32,
}
unsafe impl Args for Fused {}

fn as_bytes<T>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, size_of_val(v)) }
}

/// Deterministic values: most in the range the gate and up products have, some large, some tiny
/// (results below the smallest normal f16), zeros and negative zeros.
fn values(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let a = ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0;
            match (s >> 33) % 16 {
                0 => a * 40.0,
                1 => a * 3e-3,
                2 => a * 1e-6,
                3 => 0.0 * a,
                _ => a * 4.0,
            }
        })
        .collect()
}

#[test]
#[ignore = "needs the GPU"]
fn swiglu_pack_bits() {
    let g = Gpu::new().unwrap();
    let gm = Gemm::new(&g, false).unwrap();
    let swiglu = g.kernel("swiglu", kernels::SWIGLU, 32, &[]).unwrap();
    let fused = g
        .kernel("swiglu_pack16", kernels::SWIGLU_PACK16, 32, &[])
        .unwrap();
    let mut st = Staging::new(&g, 64 << 20).unwrap();
    let max = 16384u32;
    let f32_bytes = max as u64 * FF as u64 * 4;
    let [gate, up, h] = [0; 3].map(|_| g.buffer(Heap::Device, f32_bytes).unwrap());
    let [two, one] = [0; 2].map(|_| g.buffer(Heap::Device, x_bytes(max, FF)).unwrap());
    let (gv, uv) = (
        values((max * FF) as usize, 1),
        values((max * FF) as usize, 2),
    );
    st.upload(&g, &gate, 0, as_bytes(&gv)).unwrap();
    st.upload(&g, &up, 0, as_bytes(&uv)).unwrap();
    let old = |r: &mut gpu::Recorder<'_>, n: u32| {
        // the prefill's SwiGLU works in place on the gate; here it keeps the gate for the other form
        let cnt = n * FF;
        let a = Swiglu {
            g: gate.addr,
            u: up.addr,
            h: h.addr,
            n: cnt,
            pad: 0,
        };
        r.dispatch(&swiglu, [cnt / 256, 1, 1], &a);
        r.barrier();
        gm.record_pack(r, h.addr, FF, FF, n, two.addr, 0);
    };
    let new = |r: &mut gpu::Recorder<'_>, n: u32| {
        let n_pad = pad(n);
        let a = Fused {
            g: gate.addr,
            u: up.addr,
            dst: one.addr,
            stride: FF,
            n,
            n_pad,
            kg: FF / 16,
        };
        r.dispatch(&fused, [n_pad * (FF / 16) / 256, 1, 1], &a);
    };
    for n in [1u32, 63, 64, 1000, 8192, 8200, 16384] {
        let bytes = x_bytes(n, FF) as usize;
        // stale tiles must not pass for results
        g.once(|r| {
            r.fill(&two, 0, bytes as u64, 0x1111_1111);
            r.fill(&one, 0, bytes as u64, 0x2222_2222);
        })
        .unwrap();
        g.once(|r| {
            old(r, n);
            new(r, n);
        })
        .unwrap();
        let (mut a, mut b) = (vec![0u8; bytes], vec![0u8; bytes]);
        g.download(&two, 0, &mut a).unwrap();
        g.download(&one, 0, &mut b).unwrap();
        let differ = a.chunks(2).zip(b.chunks(2)).filter(|(x, y)| x != y).count();
        let nonzero = a.chunks(2).filter(|x| x != &[0, 0]).count();
        println!(
            "{n:>6} pairs: {} f16 values, {nonzero} not zero, {differ} differ",
            bytes / 2
        );
        assert!(nonzero > (n * FF) as usize / 2, "the tiles are empty");
        assert_eq!(differ, 0, "{n} pairs: the fused tiles differ");
    }
    let time = |f: &dyn Fn(&mut gpu::Recorder<'_>)| {
        let reps = 8;
        let mut rec = g.record_span().unwrap();
        for _ in 0..reps {
            f(&mut rec);
            rec.barrier();
        }
        let cmd = rec.finish().unwrap();
        g.run(&cmd).unwrap();
        let mut v: Vec<f64> = (0..7)
            .map(|_| g.run(&cmd).unwrap().unwrap().total_us / reps as f64)
            .collect();
        v.sort_by(f64::total_cmp);
        v[3]
    };
    for n in [8192u32, 16384] {
        let (two_us, one_us) = (time(&|r| old(r, n)), time(&|r| new(r, n)));
        println!(
            "{n:>6} pairs: swiglu + pack16 {two_us:6.1} µs, swiglu_pack16 {one_us:6.1} µs \
             ({:+.1} µs per layer, {:+.2} ms per chunk of 40 layers)",
            one_us - two_us,
            (one_us - two_us) * 40.0 / 1000.0
        );
    }
    for k in [swiglu, fused] {
        g.destroy_kernel(k);
    }
    gm.destroy(&g);
    for b in [gate, up, h, two, one] {
        g.free(b);
    }
}
