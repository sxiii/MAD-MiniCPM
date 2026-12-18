//! TODO N3, step 1: the raw rate of an s8 × s8 → i32 cooperative-matrix product on this driver against
//! the f16 product of the prefill GEMM, in the same loop and the same operand layout (`xp_gemm_i8.comp`
//! against `gemm_f16.comp`, 4 × 4 tiles per wave). Synthetic operands, no model file. The integer product
//! is checked exactly on sampled cells, the f16 one against an f64 sum; then both are timed.
//! `cargo test -p engine --release --test i8_gemm -- --ignored --nocapture`
use gpu::{Args, Gpu, Heap, Staging, kernels};
use reference::ops::f32_to_f16;

#[repr(C)]
#[derive(Clone, Copy)]
struct I8Args {
    a: u64,
    b: u64,
    c: u64,
    m: u32,
    n: u32,
    k: u32,
    c_stride: u32,
}
unsafe impl Args for I8Args {}

#[repr(C)]
#[derive(Clone, Copy)]
struct F16Args {
    a: u64,
    b: u64,
    c: u64,
    m: u32,
    n: u32,
    k: u32,
    c_stride: u32,
    a_lo: u64,
    b_lo: u64,
    kseg: u32,
    c_seg: u32,
}
unsafe impl Args for F16Args {}

/// Index of element (r, k) in the tile layout of both kernels: [tile of 64][k / 16][r in tile][16].
fn at(r: usize, k: usize, kk: usize) -> usize {
    (r / 64) * (kk / 16) * 1024 + (k / 16) * 1024 + (r % 64) * 16 + k % 16
}

fn f16_to_f64(h: u16) -> f64 {
    let (s, e, f) = ((h >> 15) as i32, ((h >> 10) & 31) as i32, (h & 1023) as f64);
    let v = if e == 0 {
        f * 2f64.powi(-24)
    } else {
        (1.0 + f / 1024.0) * 2f64.powi(e - 15)
    };
    if s == 1 { -v } else { v }
}

fn upload(g: &Gpu, st: &mut Staging, b: &gpu::Buffer, data: &[u8]) {
    for (i, piece) in data.chunks(32 << 20).enumerate() {
        st.upload(g, b, (i as u64) << 25, piece).unwrap();
        st.flush(g).unwrap();
    }
}

fn median(g: &Gpu, c: &gpu::Commands<'_>) -> (f64, f64) {
    let mut us: Vec<f64> = (0..20)
        .map(|_| g.run(c).unwrap().unwrap().total_us)
        .collect();
    us.sort_by(f64::total_cmp);
    (us[10], us[0])
}

#[test]
#[ignore = "needs the GPU"]
fn i8_against_f16() {
    let g = Gpu::new().unwrap();
    let mut st = Staging::new(&g, 64 << 20).unwrap();
    let ki = g
        .kernel("xp_gemm_i8", kernels::XP_GEMM_I8, 32, &[256, 4, 4])
        .unwrap();
    let kf = g
        .kernel("gemm_f16", kernels::GEMM_F16, 32, &[256, 4, 4, 0])
        .unwrap();
    println!(
        "{:>5} {:>5} {:>5} {:>7} | {:>9} {:>9} {:>8} | {:>9} {:>9} {:>8} | {:>6}",
        "rows",
        "K",
        "tokens",
        "G MAC",
        "f16 us",
        "min",
        "TMAC/s",
        "i8 us",
        "min",
        "TMAC/s",
        "i8/f16"
    );
    // rows × K of the prefill's dense products (qkvz 12288 × 2048, ssm_out 2048 × 4096, a mixer's up
    // 2048 × 256 … here by size class), tokens of one and two served chunks
    for (m, k, n) in [
        (4096usize, 2048usize, 2048usize),
        (2048, 4096, 2048),
        (12288, 2048, 2048),
        (2048, 4096, 4096),
        (2048, 512, 2048),
    ] {
        let mut seed = (m * 31 + k * 7 + n) as u32;
        let mut rnd = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed >> 8
        };
        // operands straight in tile order: the same random stream for both kernels
        let a8: Vec<u8> = (0..m * k).map(|_| rnd() as u8).collect();
        let b8: Vec<u8> = (0..n * k).map(|_| rnd() as u8).collect();
        let to16 = |v: &[u8]| -> Vec<u8> {
            v.iter()
                .flat_map(|&x| f32_to_f16(x as i8 as f32 / 128.0).to_le_bytes())
                .collect()
        };
        let (a16, b16) = (to16(&a8), to16(&b8));
        let bufs: Vec<gpu::Buffer> = [
            a8.len(),
            b8.len(),
            a16.len(),
            b16.len(),
            n * m * 4,
            n * m * 4,
        ]
        .iter()
        .map(|&bytes| {
            g.buffer(Heap::Device, (bytes as u64).next_multiple_of(256))
                .unwrap()
        })
        .collect();
        for (b, d) in bufs.iter().zip([&a8, &b8, &a16, &b16]) {
            upload(&g, &mut st, b, d);
        }
        let grid = [(n as u32 / 64).div_ceil(8), m as u32 / 64, 1];
        let ai = I8Args {
            a: bufs[0].addr,
            b: bufs[1].addr,
            c: bufs[4].addr,
            m: m as u32,
            n: n as u32,
            k: k as u32,
            c_stride: m as u32,
        };
        let af = F16Args {
            a: bufs[2].addr,
            b: bufs[3].addr,
            c: bufs[5].addr,
            m: m as u32,
            n: n as u32,
            k: k as u32,
            c_stride: m as u32,
            a_lo: 0,
            b_lo: 0,
            kseg: 0,
            c_seg: 0,
        };
        g.once(|r| {
            r.dispatch(&ki, grid, &ai);
            r.dispatch(&kf, grid, &af);
        })
        .unwrap();
        // sampled cells: the integer product exactly, the f16 one against f64
        let mut worst = 0f64;
        for s in 0..64usize {
            let (row, tok) = ((s * 977 + 13) % m, (s * 613 + 5) % n);
            let mut cell = [0u8; 4];
            g.download(&bufs[4], ((tok * m + row) * 4) as u64, &mut cell)
                .unwrap();
            let got = i32::from_le_bytes(cell);
            let (mut want, mut wf, mut wa) = (0i64, 0f64, 0f64);
            for kk in 0..k {
                let (x, y) = (a8[at(row, kk, k)] as i8, b8[at(tok, kk, k)] as i8);
                want += x as i64 * y as i64;
                let rd =
                    |v: &[u8], i: usize| f16_to_f64(u16::from_le_bytes([v[2 * i], v[2 * i + 1]]));
                let p = rd(&a16, at(row, kk, k)) * rd(&b16, at(tok, kk, k));
                wf += p;
                wa += p.abs();
            }
            assert_eq!(
                got as i64, want,
                "{m} × {k} × {n}: s8 product at row {row} token {tok}"
            );
            g.download(&bufs[5], ((tok * m + row) * 4) as u64, &mut cell)
                .unwrap();
            worst = worst.max((f32::from_le_bytes(cell) as f64 - wf).abs() / wa);
        }
        assert!(
            worst < 1e-5,
            "{m} × {k} × {n}: f16 product {worst:e} of Σ|a·b|"
        );
        let time = |kern: &gpu::Kernel, args: &dyn Fn(&mut gpu::Recorder<'_>, &gpu::Kernel)| {
            let mut r = g.record(true).unwrap();
            args(&mut r, kern);
            r.barrier();
            let c = r.finish().unwrap();
            median(&g, &c)
        };
        let (fm, f0) = time(&kf, &|r, kern| r.dispatch(kern, grid, &af));
        let (im, i0) = time(&ki, &|r, kern| r.dispatch(kern, grid, &ai));
        let mac = m as f64 * k as f64 * n as f64;
        println!(
            "{m:>5} {k:>5} {n:>5} {:>7.1} | {fm:>9.0} {f0:>9.0} {:>8.1} | {im:>9.0} {i0:>9.0} {:>8.1} | {:>6.2}",
            mac / 1e9,
            mac / 1e12 / (fm * 1e-6),
            mac / 1e12 / (im * 1e-6),
            fm / im
        );
        for b in bufs {
            g.free(b);
        }
    }
    st.destroy(&g);
    g.destroy_kernel(ki);
    g.destroy_kernel(kf);
}
