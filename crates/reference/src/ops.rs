//! Numeric building blocks: matmul over (quantized) GGUF views, RMS norm, activations, and the optional
//! emulation of llama.cpp's CPU activation rounding.
//!
//! `Act::F32` is the oracle: weights are dequantized bit-exactly, activations stay f32, dot products
//! accumulate in f64. `Act::LlamaCpu` additionally rounds the input vector of every matmul the way
//! ggml-cpu does before its integer dot products (`vec_dot_type`): Q8_0 for Q8_0/IQ4_NL weights, Q8_K for
//! K-quants and IQ4_XS, BF16 for BF16 weights, nothing for F32/F16 weights. That mode only exists to
//! tighten the tolerances of the parity tests against llama.cpp's CPU backend.
use gguf::{GgmlType, Model};
use model::View;
use rayon::prelude::*;
use std::borrow::Cow;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Act {
    F32,
    LlamaCpu,
}

/// ggml's `nearest_int`: round half to even via the 1.5·2^23 trick (valid for |x| < 2^22).
fn nearest_int(x: f32) -> i32 {
    let v = x + 12582912.0;
    (v.to_bits() & 0x007f_ffff) as i32 - 0x0040_0000
}

/// Q8_0 round trip as ggml-cpu's x86 `quantize_row_q8_0` (scale stored as fp16, round half to even).
fn round_q8_0(x: &[f32], y: &mut [f32]) {
    for (xb, yb) in x.chunks_exact(32).zip(y.chunks_exact_mut(32)) {
        let amax = xb.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let id = if amax != 0.0 { 127.0 / amax } else { 0.0 };
        let dh = quant::f16_to_f32(f32_to_f16(d));
        for (a, b) in xb.iter().zip(yb) {
            *b = dh * (a * id).round_ties_even();
        }
    }
}

/// Q8_K round trip as `quantize_row_q8_K_ref` (f32 scale, iscale = -127/max with max the signed extreme).
fn round_q8_k(x: &[f32], y: &mut [f32]) {
    for (xb, yb) in x.chunks_exact(256).zip(y.chunks_exact_mut(256)) {
        let (mut amax, mut max) = (0f32, 0f32);
        for &v in xb {
            if v.abs() > amax {
                amax = v.abs();
                max = v;
            }
        }
        if amax == 0.0 {
            yb.fill(0.0);
            continue;
        }
        let iscale = -127.0 / max;
        let d = 1.0 / iscale;
        for (a, b) in xb.iter().zip(yb) {
            *b = d * nearest_int(iscale * a).min(127) as f32;
        }
    }
}

pub fn f32_to_bf16_round(x: f32) -> f32 {
    let u = x.to_bits();
    if x.is_nan() {
        return f32::from_bits((u >> 16 | 64) << 16);
    }
    f32::from_bits(((u + (0x7fff + ((u >> 16) & 1))) >> 16) << 16)
}

/// IEEE binary16, round to nearest even (used for fp16 scales and the F16 KV-cache emulation).
pub fn f32_to_f16(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let man = b & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if man != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = man | 0x80_0000;
        let shift = (14 - e) as u32;
        let half = 1u32 << (shift - 1);
        let rest = m & ((1 << shift) - 1);
        let mut r = m >> shift;
        if rest > half || (rest == half && (r & 1) == 1) {
            r += 1;
        }
        return sign | r as u16;
    }
    let mut r = ((e as u32) << 10) | (man >> 13);
    let rest = man & 0x1fff;
    if rest > 0x1000 || (rest == 0x1000 && (r & 1) == 1) {
        r += 1;
    }
    sign | r as u16
}

pub fn round_f16(x: f32) -> f32 {
    quant::f16_to_f32(f32_to_f16(x))
}

/// The input vector(s) as the dot product of a weight of type `ty` sees them.
pub fn round_act(act: Act, ty: GgmlType, x: &[f32]) -> Cow<'_, [f32]> {
    if act == Act::F32 {
        return Cow::Borrowed(x);
    }
    let mut y = vec![0f32; x.len()];
    match ty {
        GgmlType::Q8_0 | GgmlType::IQ4_NL => round_q8_0(x, &mut y),
        GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q6_K | GgmlType::IQ4_XS => {
            round_q8_k(x, &mut y)
        }
        GgmlType::BF16 => {
            for (a, b) in x.iter().zip(&mut y) {
                *b = f32_to_bf16_round(*a);
            }
        }
        _ => return Cow::Borrowed(x),
    }
    Cow::Owned(y)
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut l = [0f64; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for i in 0..8 {
            l[i] += x[i] as f64 * y[i] as f64;
        }
    }
    let mut s: f64 = l.iter().sum();
    for (x, y) in ra.iter().zip(rb) {
        s += *x as f64 * *y as f64;
    }
    s as f32
}

const ROW_CHUNK: usize = 32;

/// `y[t] = W x[t]` for `t` input vectors stored back to back (`x.len() = t * cols`); returns `t * rows`
/// floats, token-major. Parallel over row chunks.
pub fn matmul(m: &Model, w: &View, x: &[f32], act: Act) -> Vec<f32> {
    let (rows, cols) = (w.rows as usize, w.cols() as usize);
    assert_eq!(x.len() % cols, 0, "{}: input width", w.t.name);
    let t = x.len() / cols;
    let xr = round_act(act, w.ty(), x);
    let mut rt = vec![0f32; rows * t]; // row-major [r][t]
    rt.par_chunks_mut(ROW_CHUNK * t)
        .enumerate()
        .for_each(|(ci, out)| {
            let r0 = ci * ROW_CHUNK;
            let n = out.len() / t;
            let wd = w.dequant_rows(m, r0 as u64, n as u64);
            for (i, wr) in wd.chunks_exact(cols).enumerate() {
                for k in 0..t {
                    out[i * t + k] = dot(wr, &xr[k * cols..(k + 1) * cols]);
                }
            }
        });
    transpose(&rt, rows, t)
}

/// Single-threaded `matmul` (used inside already-parallel loops, e.g. one task per expert).
pub fn matmul_st(m: &Model, w: &View, x: &[f32], act: Act) -> Vec<f32> {
    let (rows, cols) = (w.rows as usize, w.cols() as usize);
    let t = x.len() / cols;
    let xr = round_act(act, w.ty(), x);
    let wd = w.dequant(m);
    let mut y = vec![0f32; t * rows];
    for (r, wr) in wd.chunks_exact(cols).enumerate() {
        for k in 0..t {
            y[k * rows + r] = dot(wr, &xr[k * cols..(k + 1) * cols]);
        }
    }
    y
}

pub fn transpose(a: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut b = vec![0f32; a.len()];
    for r in 0..rows {
        for c in 0..cols {
            b[c * rows + r] = a[r * cols + c];
        }
    }
    b
}

/// `x / sqrt(mean(x^2) + eps)` (sum in f64 as ggml does), times `gamma` if given.
pub fn rms_norm(x: &[f32], gamma: Option<&[f32]>, eps: f32) -> Vec<f32> {
    let ss: f64 = x.iter().map(|&v| v as f64 * v as f64).sum();
    let mean = (ss / x.len() as f64) as f32;
    let scale = 1.0 / (mean + eps).sqrt();
    match gamma {
        Some(g) => x.iter().zip(g).map(|(v, g)| v * scale * g).collect(),
        None => x.iter().map(|v| v * scale).collect(),
    }
}

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

/// ggml's rope cache for NeoX pairs on the first `n_rot` dims: theta_0 = p, theta_{m+1} = theta_m · s with
/// s = base^(-2/n_rot) in f32 (repeated multiplication, as `ggml_mrope_cache_init`). Text positions use the
/// same p for all M-RoPE sections, so this equals the interleaved M-RoPE of the model.
pub fn rope_cache(pos: f32, n_rot: usize, base: f32) -> Vec<(f32, f32)> {
    let s = base.powf(-2.0 / n_rot as f32);
    let mut theta = pos;
    (0..n_rot / 2)
        .map(|_| {
            let cs = (theta.cos(), theta.sin());
            theta *= s;
            cs
        })
        .collect()
}

/// Interleaved M-RoPE (`ggml_mrope_cache_init`, `is_imrope`, sections [11, 11, 10, 0]) for a cell at
/// `(t, y, x)`: pair m takes the angle of axis m % 3 (t, y, x; x only below pair 30, the rest falls to t / y
/// by the same rule), every axis running its own ladder `p · s^m`. With t = y = x this is [`rope_cache`]
/// bit for bit.
pub fn mrope_cache(p: [u32; 3], n_rot: usize, base: f32) -> Vec<(f32, f32)> {
    let s = base.powf(-2.0 / n_rot as f32);
    let mut theta = p.map(|v| v as f32);
    (0..n_rot / 2)
        .map(|m| {
            let axis = match m % 3 {
                1 if m < 33 => 1,
                2 if m < 30 => 2,
                0 if m < 33 => 0,
                _ => unreachable!("sections [11, 11, 10, 0] cover 32 pairs"),
            };
            let cs = (theta[axis].cos(), theta[axis].sin());
            theta.iter_mut().for_each(|t| *t *= s);
            cs
        })
        .collect()
}

/// Rotate pairs (m, m + n_rot/2) of `x` (one head) in place.
pub fn rope_apply(x: &mut [f32], cache: &[(f32, f32)]) {
    let half = cache.len();
    for (m, &(c, s)) in cache.iter().enumerate() {
        let (x0, x1) = (x[m], x[m + half]);
        x[m] = x0 * c - x1 * s;
        x[m + half] = x0 * s + x1 * c;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn f16_round_trip() {
        for &v in &[0.0f32, 1.0, -2.5, 65504.0, 1e-5, 1.2345, -1e-8, 7e4] {
            let h = f32_to_f16(v);
            let back = quant::f16_to_f32(h);
            if v.abs() < 65504.0 && v.abs() > 6e-5 {
                assert!((back - v).abs() / v.abs() < 1e-3, "{v} -> {back}");
            }
        }
        assert_eq!(f32_to_f16(1.0), 0x3c00);
        assert_eq!(f32_to_f16(7e4), 0x7c00);
    }
    #[test]
    fn nearest_int_matches_round_even() {
        for &v in &[0.5f32, 1.5, 2.5, -0.5, -1.5, 126.7, -127.0, 3.49] {
            assert_eq!(nearest_int(v), v.round_ties_even() as i32, "{v}");
        }
    }
}
