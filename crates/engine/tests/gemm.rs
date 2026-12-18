//! Prefill GEMM (TODO 7.2) on real weights: decode and pack bit for bit against the CPU, the product
//! against an f64 reference on the same f16 operands, and the distance to the exact (f32 operand) product.
//! `cargo test -p engine --release --test gemm -- --ignored --nocapture`

use engine::gemm::{Gemm, TILE, pad, w_bytes, x_bytes};
use gguf::Model;
use gpu::{Gpu, Heap, Staging};
use rayon::prelude::*;
use reference::ops::f32_to_f16;

fn as_bytes<T>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, size_of_val(v)) }
}

fn download<T: Clone + Default>(g: &Gpu, b: &gpu::Buffer, n: usize) -> Vec<T> {
    let mut v = vec![T::default(); n];
    g.download(b, 0, unsafe {
        std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, n * size_of::<T>())
    })
    .unwrap();
    v
}

/// `[tile of 64][k / 16][member][16]` from member-major `src[member][k]`, zero padded to whole tiles.
fn tiles(src: &[u16], k: usize) -> Vec<u16> {
    let n = src.len() / k;
    let np = n.next_multiple_of(TILE as usize);
    let t = TILE as usize;
    let mut out = vec![0u16; np * k];
    out.par_chunks_mut(t * k).enumerate().for_each(|(g, o)| {
        for kb in 0..k / 16 {
            for r in 0..t {
                if g * t + r < n {
                    let s = (g * t + r) * k + kb * 16;
                    o[(kb * t + r) * 16..][..16].copy_from_slice(&src[s..s + 16]);
                }
            }
        }
    });
    out
}

/// Inverse of [`tiles`] for the first `n` members.
fn untile(src: &[u16], k: usize, n: usize) -> Vec<u16> {
    let t = TILE as usize;
    let mut out = vec![0u16; n * k];
    out.par_chunks_mut(k).enumerate().for_each(|(m, o)| {
        let (g, r) = (m / t, m % t);
        for kb in 0..k / 16 {
            o[kb * 16..][..16].copy_from_slice(&src[g * t * k + (kb * t + r) * 16..][..16]);
        }
    });
    out
}

/// (values that differ, subnormal values one step apart). The GPU's f32 -> f16 conversion truncates in
/// the subnormal range (|v| < 6.1e-5) instead of rounding to nearest: at most 6e-8 absolute, accepted.
fn f16_diff(gpu: &[u16], cpu: &[u16]) -> (usize, usize) {
    let (mut bad, mut sub) = (0, 0);
    for (&a, &b) in gpu.iter().zip(cpu) {
        if a != b {
            if b & 0x7c00 == 0 && (a as i32 - b as i32).abs() == 1 {
                sub += 1;
            } else {
                bad += 1;
            }
        }
    }
    (bad, sub)
}

/// `inc/f16split.glsl` on the CPU: hi part (f32, exact in f16) of a split operand.
fn split_hi(v: f32) -> f32 {
    if v.abs() < 1.0 / 16384.0 {
        return (v + 0.75) - 0.75;
    }
    let c = v * 8193.0;
    c - (c - v)
}

/// The f16 parts the kernels must write for `v`: (hi, lo) if split, else (f16(v), unused).
fn parts(v: f32, split: bool) -> (u16, u16) {
    if !split {
        return (f32_to_f16(v), 0);
    }
    let h = split_hi(v);
    (f32_to_f16(h), f32_to_f16((v - h) * 4096.0))
}

#[test]
#[ignore = "needs the GPU"]
fn gemm_vs_reference() {
    let m = Model::open(gguf::locate::model_path()).unwrap();
    // first tensor of every (type, K) pair among the matrices of shard 1 (the LM head and the token
    // embedding never go through the prefill GEMM)
    let mut cases: Vec<&gguf::TensorInfo> = Vec::new();
    for t in m.tensors() {
        if t.shard != 0
            || t.dims.len() < 2
            || t.name.contains("conv1d")
            || t.dims[0] % 256 != 0
            || (t.dims.len() == 2 && t.n_rows() > 16384)
        {
            continue;
        }
        if !cases.iter().any(|c| c.ty == t.ty && c.dims[0] == t.dims[0]) {
            cases.push(t);
        }
    }
    let g = Gpu::new().unwrap();
    let split = std::env::var("PF_SPLIT").is_ok_and(|v| v == "1");
    let gm = Gemm::new(&g, split).unwrap();
    let mut st = Staging::new(&g, 64 << 20).unwrap();
    let nt = 128u32; // tokens in the checked product
    let nb = 512u32; // tokens in the timed product
    println!(
        "{:<34} {:>7} {:>5} {:>6} {:>9} {:>9} {:>9} {:>9} {:>8} {:>8} {:>7}",
        "tensor",
        "type",
        "K",
        "rows",
        "err f16",
        "fmt max",
        "fmt rms",
        "G MAC",
        "dec us",
        "mul us",
        "TMAC/s"
    );
    for t in cases {
        let k = t.dims[0] as u32;
        let (r0, rows) = if t.dims.len() == 3 {
            (7 * t.dims[1], t.dims[1] as u32)
        } else {
            (0, t.n_rows() as u32)
        };
        let rp = pad(rows);
        let rb = t.ty.row_bytes(k as u64);
        let wbuf = g
            .buffer(Heap::Device, (rb * rows as u64).next_multiple_of(256))
            .unwrap();
        st.upload(&g, &wbuf, 0, m.rows(t, r0, rows as u64)).unwrap();
        let mut seed = 7u32;
        let x: Vec<f32> = (0..nb * k)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 8) as f32 / (1u32 << 23) as f32 - 1.0
            })
            .collect();
        let xbuf = g.buffer(Heap::Device, (nb * k) as u64 * 4).unwrap();
        st.upload(&g, &xbuf, 0, as_bytes(&x)).unwrap();
        st.flush(&g).unwrap();
        let abuf = g.buffer(Heap::Device, 2 * w_bytes(rows, k)).unwrap();
        let bbuf = g.buffer(Heap::Device, 2 * x_bytes(nb, k)).unwrap();
        let blo = bbuf.addr + x_bytes(nb, k);
        let cbuf = g.buffer(Heap::Device, nb as u64 * rp as u64 * 4).unwrap();
        g.once(|r| {
            r.fill(&abuf, 0, abuf.size, 0x7e00_7e00);
            r.fill(&bbuf, 0, bbuf.size, 0x7e00_7e00);
            r.fill(&cbuf, 0, cbuf.size, 0x7fc0_0000);
            r.barrier();
            gm.record_decode(r, t.ty, wbuf.addr, k, rows, abuf.addr);
            gm.record_pack(r, xbuf.addr, k, k, nt, bbuf.addr, blo);
            r.barrier();
            gm.record_mul(r, abuf.addr, rows, k, bbuf.addr, blo, nt, cbuf.addr, rp);
        })
        .unwrap();
        // decode and pack, bit for bit
        let wf = quant::dequantize_rows(&m, t, r0, rows as u64);
        let (w16, w16l): (Vec<u16>, Vec<u16>) = wf.par_iter().map(|&v| parts(v, split)).unzip();
        let (x16, x16l): (Vec<u16>, Vec<u16>) = x[..(nt * k) as usize]
            .par_iter()
            .map(|&v| parts(v, split))
            .unzip();
        let a_all: Vec<u16> = download(&g, &abuf, 2 * (rp * k) as usize);
        let a_gpu = a_all[..(rp * k) as usize].to_vec();
        let a_cpu = tiles(&w16, k as usize);
        let (bad, mut sub) = f16_diff(&a_gpu, &a_cpu);
        assert_eq!(
            bad,
            0,
            "{}: {bad} of {} decoded weights differ",
            t.name,
            a_cpu.len()
        );
        if split {
            // lo tiles, bit for bit (a subnormal hi is exact; a lo below 6.1e-5 may truncate)
            assert_eq!(sub, 0, "{}: hi parts one step apart", t.name);
            let (bad, s) = f16_diff(&a_all[(rp * k) as usize..], &tiles(&w16l, k as usize));
            assert_eq!(bad, 0, "{}: {bad} lo parts of the weights differ", t.name);
            sub = s;
            let bl: Vec<u16> = download(&g, &bbuf, 2 * (nb * k) as usize);
            let (bad, _) = f16_diff(
                &bl[(nb * k) as usize..][..(pad(nt) * k) as usize],
                &tiles(&x16l, k as usize),
            );
            assert_eq!(
                bad, 0,
                "{}: {bad} lo parts of the activations differ",
                t.name
            );
        }
        let b_gpu: Vec<u16> = download(&g, &bbuf, (pad(nt) * k) as usize);
        let b_cpu = tiles(&x16, k as usize);
        let (bad, subx) = f16_diff(&b_gpu, &b_cpu);
        if bad > 0 {
            let xt = tiles(
                &x[..(nt * k) as usize]
                    .iter()
                    .map(|v| (v.to_bits() >> 16) as u16)
                    .collect::<Vec<_>>(),
                k as usize,
            );
            let xl = tiles(
                &x[..(nt * k) as usize]
                    .iter()
                    .map(|v| v.to_bits() as u16)
                    .collect::<Vec<_>>(),
                k as usize,
            );
            for (i, (a, b)) in b_gpu
                .iter()
                .zip(&b_cpu)
                .enumerate()
                .filter(|(_, (a, b))| a != b)
                .take(8)
            {
                println!(
                    "  [{i}] gpu {a:04x} cpu {b:04x} f32 bits {:04x}{:04x}",
                    xt[i], xl[i]
                );
            }
        }
        assert_eq!(bad, 0, "{}: packed activations differ", t.name);
        if sub + subx > 0 {
            println!("  ({sub} weights, {subx} activations: f16 subnormals one step apart)");
        }
        // the product is checked on the operands the GPU really used
        let w16 = untile(&a_gpu, k as usize, rows as usize);
        let x16 = untile(&b_gpu, k as usize, nt as usize);
        // product
        let c: Vec<f32> = download(&g, &cbuf, (nt * rp) as usize);
        let wr: Vec<f32> = w16.iter().map(|&h| quant::f16_to_f32(h)).collect();
        let xr: Vec<f32> = x16.iter().map(|&h| quant::f16_to_f32(h)).collect();
        let ku = k as usize;
        // (max err vs the f16-operand product, max and Σ² of the distance to the exact product), each
        // relative to Σ|w·x|
        let (e16, fmax, fsq) = (0..nt as usize)
            .into_par_iter()
            .map(|n| {
                let (mut e16, mut fmax, mut fsq) = (0f64, 0f64, 0f64);
                for r in 0..rp as usize {
                    let got = c[n * rp as usize + r] as f64;
                    if r >= rows as usize {
                        assert_eq!(got, 0.0, "padding row {r} not zero");
                        continue;
                    }
                    let (mut s16, mut sx, mut sa) = (0f64, 0f64, 0f64);
                    for i in 0..ku {
                        s16 += wr[r * ku + i] as f64 * xr[n * ku + i] as f64;
                        let p = wf[r * ku + i] as f64 * x[n * ku + i] as f64;
                        sx += p;
                        sa += p.abs();
                    }
                    assert!(got.is_finite(), "{} token {n} row {r}", t.name);
                    e16 = e16.max((got - s16).abs() / sa.max(1e-30));
                    let f = (got - sx).abs() / sa.max(1e-30);
                    fmax = fmax.max(f);
                    fsq += f * f;
                }
                (e16, fmax, fsq)
            })
            .reduce(
                || (0.0, 0.0, 0.0),
                |a, b| (a.0.max(b.0), a.1.max(b.1), a.2 + b.2),
            );
        if split {
            assert!(fmax < 6e-6, "{}: split product vs exact {fmax:e}", t.name);
        } else {
            assert!(e16 < 6e-6, "{}: product error {e16:e}", t.name);
            assert!(fmax < 2e-3, "{}: format distance {fmax:e}", t.name);
        }
        // timing at 512 tokens: decode alone, product alone (span, dependent chains)
        g.once(|r| gm.record_pack(r, xbuf.addr, k, k, nb, bbuf.addr, blo))
            .unwrap();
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
        let dec = time(&|r| gm.record_decode(r, t.ty, wbuf.addr, k, rows, abuf.addr));
        let macs = rp as f64 * nb as f64 * k as f64;
        let mut tl = String::new();
        for tile in [(4, 4), (2, 2), (1, 1), (4, 1), (1, 4), (2, 4), (4, 2)] {
            if split && tile == (4, 4) {
                continue;
            }
            gm.tile_override.set(Some(tile));
            let us =
                time(&|r| gm.record_mul(r, abuf.addr, rows, k, bbuf.addr, blo, nb, cbuf.addr, rp));
            tl += &format!(" {}x{} {:6.1}", tile.0, tile.1, us);
        }
        gm.tile_override.set(None);
        let mul =
            time(&|r| gm.record_mul(r, abuf.addr, rows, k, bbuf.addr, blo, nb, cbuf.addr, rp));
        println!(
            "{:<34} {:>7} {:>5} {:>6} {:>9.1e} {:>9.1e} {:>9.1e} {:>9.2} {:>8.1} {:>8.1} {:>7.1} |{tl}",
            t.name,
            t.ty.name(),
            k,
            rows,
            e16,
            fmax,
            (fsq / (nt as f64 * rows as f64)).sqrt(),
            macs / 1e9,
            dec,
            mul,
            macs / mul / 1e6
        );
        for b in [wbuf, xbuf, abuf, bbuf, cbuf] {
            g.free(b);
        }
    }
    gm.destroy(&g);
}
