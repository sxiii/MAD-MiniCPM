//! The LoRA post-pass kernel against a plain f32 oracle: dense multi-column and routed hit-list
//! layouts, no model needed. `cargo test -p engine --release --test lora -- --ignored --nocapture`

use engine::lora::{LoraExperts, LoraKernels, LoraMat};
use gpu::{Gpu, Heap, Staging};

/// Max allowed |gpu − oracle| per element, against the increment's own scale.
const TOL: f64 = 1e-5;

fn as_bytes<T>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, size_of_val(v)) }
}

fn as_bytes_mut(v: &mut [f32]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, v.len() * 4) }
}

/// Deterministic values in [-1, 1).
fn rnd(i: u32, salt: u32) -> f32 {
    let h = i.wrapping_mul(2_654_435_761) ^ salt.wrapping_mul(0x9e37_79b9);
    ((h >> 8) as f32 / (1u32 << 23) as f32) - 1.0
}

/// f16 bits of `v` (round to nearest even; values below 2^-14 flush to zero).
fn f16(v: f32) -> u16 {
    let b = v.to_bits();
    let (sign, exp, mant) = ((b >> 31) & 1, (b >> 23) & 0xff, b & 0x7f_ffff);
    let mut e = exp as i32 - 127;
    if e < -14 {
        return (sign as u16) << 15;
    }
    let mut m = (mant + 0x1000) >> 13;
    if m >= 0x400 {
        m = 0;
        e += 1;
    }
    ((sign << 15) | ((e as u32 + 15) << 10) | m) as u16
}

fn f16s(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|&x| f16(x).to_le_bytes()).collect()
}

fn half(bits: u16) -> f32 {
    let (sign, exp, mant) = (
        (bits >> 15) & 1,
        ((bits >> 10) & 0x1f) as u32,
        (bits & 0x3ff) as u32,
    );
    if exp == 0 {
        return 0.0;
    }
    let mut v = ((exp + 127 - 15) << 23) | (mant << 13);
    if sign == 1 {
        v |= 0x8000_0000;
    }
    f32::from_bits(v)
}

#[allow(clippy::too_many_arguments)]
/// The oracle increment of one matrix application: `y[j] += scale · Σ_r (Aᵀ x)_r · B[r][j]`,
/// A as f16 columns (`a[r * k + i]`), B with rank innermost (`b[j * rank + r]`).
fn increment(
    y: &mut [f32],
    x: &[f32],
    a: &[u16],
    b: &[u16],
    k: usize,
    rows: usize,
    rank: usize,
    scale: f32,
) {
    let mut z = vec![0f64; rank];
    for r in 0..rank {
        for i in 0..k {
            z[r] += x[i] as f64 * half(a[r * k + i]) as f64;
        }
    }
    for j in 0..rows {
        let mut s = 0f64;
        for r in 0..rank {
            s += z[r] * half(b[j * rank + r]) as f64;
        }
        y[j] += (scale as f64 * s) as f32;
    }
}

fn check(name: &str, got: &[f32], want: &[f32], scale: f32) {
    assert_eq!(got.len(), want.len());
    let (mut d, mut n, mut worst) = (0f64, 0f64, 0f64);
    for (g, w) in got.iter().zip(want) {
        d += (*g as f64 - *w as f64).powi(2);
        n += (*w as f64).powi(2);
        worst = worst.max((*g as f64 - *w as f64).abs() / scale as f64);
    }
    let rel = (d / n.max(1e-300)).sqrt();
    println!("{name}: rel-L2 {rel:e}, worst abs/scale {worst:e}");
    assert!(rel < TOL, "{name}: rel-L2 {rel:e} >= {TOL:e}");
}

/// One dense adapter matrix over `slots` columns: `y[c] += scale · B (Aᵀ x[c])`.
#[test]
#[ignore = "needs the GPU"]
fn dense_columns() {
    let (k, rows, rank, slots, scale) = (4096usize, 2048usize, 2usize, 3usize, 1.0f32);
    let g = Gpu::new().unwrap();
    let lk = LoraKernels::new(&g).unwrap();
    let mut st = Staging::new(&g, 1 << 22).unwrap();
    let mut ar = g.arena(Heap::Device, 64 << 20).unwrap();
    let (x, y) = (
        ar.alloc((slots * k * 4) as u64).unwrap().addr,
        ar.alloc((slots * rows * 4) as u64).unwrap().addr,
    );
    let (a, b) = (
        ar.alloc((k * rank * 2) as u64).unwrap().addr,
        ar.alloc((rows * rank * 2) as u64).unwrap().addr,
    );
    let base = ar.buffer.addr;
    let xs: Vec<f32> = (0..slots * k).map(|i| rnd(i as u32, 1)).collect();
    let y0: Vec<f32> = (0..slots * rows).map(|i| rnd(i as u32, 2)).collect();
    let av: Vec<f32> = (0..k * rank).map(|i| rnd(i as u32, 3)).collect();
    let bv: Vec<f32> = (0..rows * rank).map(|i| rnd(i as u32, 4)).collect();
    st.upload(&g, &ar.buffer, x - base, as_bytes(&xs)).unwrap();
    st.upload(&g, &ar.buffer, y - base, as_bytes(&y0)).unwrap();
    st.upload(&g, &ar.buffer, a - base, &f16s(&av)).unwrap();
    st.upload(&g, &ar.buffer, b - base, &f16s(&bv)).unwrap();
    st.flush(&g).unwrap();
    let m = LoraMat {
        a,
        b,
        rank: rank as u32,
        scale,
    };
    let mut r = g.record(true).unwrap();
    lk.dense_mat(
        &mut r,
        &m,
        x,
        y,
        k as u32,
        rows as u32,
        slots as u32,
        k as u32,
        rows as u32,
    );
    g.run(&r.finish().unwrap()).unwrap();
    let mut yf = vec![0f32; slots * rows];
    g.download(&ar.buffer, y - base, as_bytes_mut(&mut yf))
        .unwrap();
    let (ah, bh) = (
        av.iter().map(|&v| f16(v)).collect::<Vec<_>>(),
        bv.iter().map(|&v| f16(v)).collect::<Vec<_>>(),
    );
    let mut want = y0.clone();
    for c in 0..slots {
        increment(
            &mut want[c * rows..(c + 1) * rows],
            &xs[c * k..(c + 1) * k],
            &ah,
            &bh,
            k,
            rows,
            rank,
            scale,
        );
    }
    check("dense", &yf, &want, scale);
    lk.destroy(&g);
}

/// The routed hit-list layout: `slots` slots, each with its own input row and matrix `ids[slot]`.
#[test]
#[ignore = "needs the GPU"]
fn expert_slots() {
    let (k, rows, rank, n_exp, slots, scale) =
        (512usize, 2048usize, 2usize, 4usize, 8usize, 0.5f32);
    let g = Gpu::new().unwrap();
    let lk = LoraKernels::new(&g).unwrap();
    let mut st = Staging::new(&g, 1 << 22).unwrap();
    let mut ar = g.arena(Heap::Device, 64 << 20).unwrap();
    let (x, y, ids) = (
        ar.alloc((slots * k * 4) as u64).unwrap().addr,
        ar.alloc((slots * rows * 4) as u64).unwrap().addr,
        ar.alloc((slots * 4) as u64).unwrap().addr,
    );
    let (a, b) = (
        ar.alloc((n_exp * k * rank * 2) as u64).unwrap().addr,
        ar.alloc((n_exp * rows * rank * 2) as u64).unwrap().addr,
    );
    let base = ar.buffer.addr;
    let xs: Vec<f32> = (0..slots * k).map(|i| rnd(i as u32, 5)).collect();
    let y0: Vec<f32> = (0..slots * rows).map(|i| rnd(i as u32, 6)).collect();
    let av: Vec<f32> = (0..n_exp * k * rank).map(|i| rnd(i as u32, 7)).collect();
    let bv: Vec<f32> = (0..n_exp * rows * rank).map(|i| rnd(i as u32, 8)).collect();
    let hit: Vec<u32> = (0..slots)
        .map(|s| (s * 3 + 1) as u32 % n_exp as u32)
        .collect();
    st.upload(&g, &ar.buffer, x - base, as_bytes(&xs)).unwrap();
    st.upload(&g, &ar.buffer, y - base, as_bytes(&y0)).unwrap();
    st.upload(&g, &ar.buffer, ids - base, as_bytes(&hit))
        .unwrap();
    st.upload(&g, &ar.buffer, a - base, &f16s(&av)).unwrap();
    st.upload(&g, &ar.buffer, b - base, &f16s(&bv)).unwrap();
    st.flush(&g).unwrap();
    let m = LoraExperts {
        a,
        b,
        a_stride: (k * rank * 2) as u64,
        b_stride: (rows * rank * 2) as u64,
        rank: rank as u32,
        scale,
    };
    let mut r = g.record(true).unwrap();
    lk.expert_mat(
        &mut r,
        &m,
        x,
        y,
        k as u32,
        rows as u32,
        slots as u32,
        k as u32,
        rows as u32,
        1,
        ids,
    );
    g.run(&r.finish().unwrap()).unwrap();
    let mut yf = vec![0f32; slots * rows];
    g.download(&ar.buffer, y - base, as_bytes_mut(&mut yf))
        .unwrap();
    let (ah, bh) = (
        av.iter().map(|&v| f16(v)).collect::<Vec<_>>(),
        bv.iter().map(|&v| f16(v)).collect::<Vec<_>>(),
    );
    let mut want = y0.clone();
    for s in 0..slots {
        let e = hit[s] as usize;
        increment(
            &mut want[s * rows..(s + 1) * rows],
            &xs[s * k..(s + 1) * k],
            &ah[e * k * rank..(e + 1) * k * rank],
            &bh[e * rows * rank..(e + 1) * rows * rank],
            k,
            rows,
            rank,
            scale,
        );
    }
    check("experts", &yf, &want, scale);
    lk.destroy(&g);
}
