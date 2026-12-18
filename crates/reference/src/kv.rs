//! The K/V-cache number formats of TODO F22: the reference emulation of what the engine's KV planes
//! would store, below Q8_0. The Q8 and Q4 forms mirror the engine's deployed `put_q8` read back
//! (`kernels/attn_prep.comp`, `attn_sparse.comp`); Q4_0 is ggml's `quantize_row_q4_0_ref`. Nothing here
//! touches the GPU — the formats are measured on the CPU reference only until a kernel exists.

use super::ops;

/// The number format of the K/V cache. The indexer keys and the pooled keys stay at [`KvFmt::F16`]'s
/// f16 in every quantised format: the engine's indexer cache is f16 whatever the K/V format is
/// (`crates/engine/src/attn.rs`'s `AttnCache::bytes`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvFmt {
    /// No rounding: an f32 cache.
    #[default]
    F32,
    /// f16 — llama.cpp's default cache type.
    F16,
    /// Q8_0 as the engine writes it (TODO A8): per block of 32, d = amax / 127 stored f16, the
    /// quantisation reads the unrounded f32 values and rounds away from zero, the cell reads back as the
    /// sign-extended i8 times the f32 of the f16 d (`kernels/attn_prep.comp`'s `put_q8`,
    /// `attn_sparse.comp`).
    Q8,
    /// The F22 candidate: the engine's Q8 structure at 4 bits — per block of 32, d = amax / 7 stored
    /// f16, round away from zero, clamped to ±7. 18 B a block: a plane cell drops from Q8's 544 B to
    /// 288, K + V per position from 1,088 to 576 (Strata's rotated q4_0 footprint, research/03 §7.2).
    Q4,
    /// ggml's Q4_0 (`quantize_row_q4_0_ref`): per block of 32, d = the signed extreme / −8 stored f16,
    /// nibble = min(15, trunc(x / d + 8.5)), read back (nibble − 8) times the f32 of the f16 d. The
    /// prior art's format; the F22 comparison.
    Q4_0,
}

/// The engine's `put_q8` structure at `qmax` levels (127 for Q8, 7 for the F22 candidate): per block
/// of 32, d = amax / qmax in f32, q = sign · floor(|x| / d + 0.5) — round away from zero, as the
/// kernel — clamped to ±qmax, and the cached value is q times the f32 of the f16 d, the way
/// `attn_sparse.comp` reads the cell back. A block of zeros stays zeros (d = 0, q = 0).
pub fn quant_q(x: &mut [f32], qmax: f32) {
    for xb in x.chunks_exact_mut(32) {
        let amax = xb.iter().fold(0f32, |m, v| m.max(v.abs()));
        if amax == 0.0 {
            continue;
        }
        let d = amax / qmax;
        let id = 1.0 / d;
        let dh = ops::round_f16(d);
        for v in xb.iter_mut() {
            let x0 = *v * id;
            let q = x0.signum() * (x0.abs() + 0.5).floor();
            *v = q.clamp(-qmax, qmax) * dh;
        }
    }
}

/// ggml's Q4_0 (`quantize_row_q4_0_ref`): per block of 32, d = the signed extreme / −8 in f32,
/// nibble = min(15, trunc(x / d + 8.5)), read back (nibble − 8) times the f32 of the f16 d.
pub fn quant_q4_0(x: &mut [f32]) {
    for xb in x.chunks_exact_mut(32) {
        let (mut amax, mut max) = (0f32, 0f32);
        for v in xb.iter() {
            if amax < v.abs() {
                amax = v.abs();
                max = *v;
            }
        }
        if amax == 0.0 {
            continue;
        }
        let d = max / -8.0;
        let id = 1.0 / d;
        let dh = ops::round_f16(d);
        for v in xb.iter_mut() {
            let nib = (*v * id + 8.5).trunc().clamp(0.0, 15.0);
            *v = (nib - 8.0) * dh;
        }
    }
}

/// Round one cell's worth of values to the format's stored precision.
pub fn round(fmt: KvFmt, x: &mut [f32]) {
    match fmt {
        KvFmt::F32 => {}
        KvFmt::F16 => {
            for v in x {
                *v = ops::round_f16(*v);
            }
        }
        KvFmt::Q8 => quant_q(x, 127.0),
        KvFmt::Q4 => quant_q(x, 7.0),
        KvFmt::Q4_0 => quant_q4_0(x),
    }
}

/// The indexer keys and the pooled keys: f16 in every format but F32 (the engine's indexer cache
/// is f16 whatever the K/V format).
pub fn round_idx(fmt: KvFmt, x: &mut [f32]) {
    if !matches!(fmt, KvFmt::F32) {
        for v in x {
            *v = ops::round_f16(*v);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The quantised K/V caches of TODO F22 against the rules they mirror: the engine's `put_q8` read
    /// back (Q8, Q4) and ggml's `quantize_row_q4_0_ref` / `dequantize_row_q4_0_ref` (Q4_0). The scales
    /// are exact in f32 and f16 (d = 0.25), so the assertions pin the rounding, not the reciprocal.
    #[test]
    fn kv_quant_rules() {
        // Q4: amax = 1.75 → d = 0.25, id = 4. The extreme maps to exactly +7; −0.125 is half a step
        // below zero: away from zero it is −1 (ties-to-even would give 0).
        let mut x = vec![0f32; 32];
        x[0] = 1.75;
        x[1] = -0.125;
        x[2] = 0.375; // 1.5 steps → 2
        let mut y = x.clone();
        quant_q(&mut y, 7.0);
        assert_eq!(y[0], 1.75);
        assert_eq!(y[1], -0.25);
        assert_eq!(y[2], 0.5);
        assert!(y[3..].iter().all(|&v| v == 0.0));
        // Q8: the same structure at 127 levels — amax = 31.75 → d = 0.25, the extreme at exactly 127.
        let mut z = vec![0f32; 32];
        z[0] = 31.75;
        z[1] = -0.125; // −0.5 steps → −1
        let mut w = z.clone();
        quant_q(&mut w, 127.0);
        assert_eq!(w[0], 31.75);
        assert_eq!(w[1], -0.25);
        // A block of zeros stays zeros (d = 0).
        let mut z0 = [0f32; 32];
        quant_q(&mut z0, 7.0);
        quant_q4_0(&mut z0);
        assert!(z0.iter().all(|&v| v == 0.0));
        // Q4_0: the signed extreme is −2 → d = 0.25; it dequantises to exactly −2, the opposite side
        // clamps at nibble 15 → +7 steps, ggml's asymmetric range.
        let mut x = vec![0f32; 32];
        x[0] = -2.0;
        x[1] = 2.0;
        x[2] = 1.0;
        let mut y = x.clone();
        quant_q4_0(&mut y);
        assert_eq!(y[0], -2.0); // nibble 0: (0 − 8) · 0.25
        assert_eq!(y[1], 1.75); // nibble 15: (15 − 8) · 0.25 — the clamp
        assert_eq!(y[2], 1.0); // nibble 12: (12 − 8) · 0.25
    }
}
