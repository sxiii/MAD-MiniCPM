//! The product itself: whole, or with K cut into segments.

use super::*;

pub(super) fn is_r9700(name: &str) -> bool {
    let model = name.split_once(" (").map_or(name, |(model, _)| model);
    model.ends_with("Radeon AI PRO R9700")
}

/// Single-F16 products on the R9700. The generic 512-wave threshold keeps
/// small tiles too long on partial chunks. Match the actual projection and
/// padded token count. The mixer has 16 independent K segments.
fn r9700_tile(rows: u32, k: u32, segs: u32, np: u32) -> Option<(u32, u32)> {
    match (rows, k, segs, np) {
        (512, 2048, 1, 448..=960) => Some((2, 2)),
        (2048, 512 | 4096, 1, 128 | 192) => Some((2, 2)),
        // Just past 512 tokens, four token tiles per wave leave most
        // waves in the second workgroup idle. Halve the token dimension.
        (2048, 512 | 4096, 1, 576 | 640) => Some((4, 2)),
        (2048, 512 | 4096, 1, 320..=960)
        | (8192, 256 | 2048, 1, 192)
        | (260, 8192, 16, 192 | 320 | 384) => Some((4, 4)),
        _ => None,
    }
}

impl Gemm {
    /// `c[t][0 .. pad(rows)] = A · b[t]` for `t < pad(n)`: `a` = decoded weight tiles, `b` = packed
    /// activations, `c` f32 with `c_stride ≥ pad(rows)` floats per token (rows beyond `rows` come out 0).
    #[allow(clippy::too_many_arguments)]
    pub fn record_mul(
        &self,
        r: &mut Recorder<'_>,
        a: u64,
        rows: u32,
        k: u32,
        b: u64,
        b_lo: u64,
        n: u32,
        c: u64,
        c_stride: u32,
    ) {
        self.record_mul_seg(r, a, rows, k, b, b_lo, n, c, c_stride, 1, 0);
    }

    /// [`Gemm::record_mul`] with K cut into `segs` equal segments that run in parallel: segment `z` writes
    /// its partial product at `c + z · c_seg` floats, and the reader adds the segments (in order, so the
    /// result does not depend on scheduling). For products with a long K and few rows, which otherwise
    /// run K / 16 serial steps on a handful of waves (mixer down, 260 × 8192: 162 → 60 µs with 4).
    #[allow(clippy::too_many_arguments)]
    pub fn record_mul_seg(
        &self,
        r: &mut Recorder<'_>,
        a: u64,
        rows: u32,
        k: u32,
        b: u64,
        b_lo: u64,
        n: u32,
        c: u64,
        c_stride: u32,
        segs: u32,
        c_seg: u32,
    ) {
        assert!(!self.split || b_lo != 0, "split GEMM needs the lo tiles");
        assert!(segs >= 1 && (k / 16).is_multiple_of(segs));
        let (m, np) = (pad(rows), pad(n));
        assert!(segs == 1 || c_seg as u64 >= (np as u64 - 1) * c_stride as u64 + m as u64);
        assert!(c_stride >= m, "c_stride {c_stride} < padded rows {m}");
        let split = self.split && !self.hi_only.get();
        let correction = self.correction.get().specialization(split);
        let form = self.form.get();
        let (tm, tn) = self.tile_override.get().unwrap_or_else(|| {
            if self.r9700
                && !self.split
                && form == Form::default()
                && let Some(tile) = r9700_tile(rows, k, segs, np)
            {
                return tile;
            }
            wave_tile(m * segs, np, split)
        });
        let wm = form.wm.max(1);
        assert!(
            WAVES.is_multiple_of(wm),
            "gemm form: {wm} of {WAVES} waves along the rows"
        );
        // the straight blocks are written for one product per step and whole blocks of K
        let steps = k / 16 / segs;
        let ahead = if correction == 0 && form.ahead != 0 && steps.is_multiple_of(form.ahead) {
            form.ahead
        } else {
            0
        };
        let shape = MulVariant {
            tm,
            tn,
            correction,
            wm,
            xrows: form.xrows,
            ahead,
        };
        let mut ks = self.mul.borrow_mut();
        let idx = match ks.iter().position(|e| e.0 == shape) {
            Some(i) => i,
            None => {
                let k = r
                    .gpu()
                    .kernel(
                        "gemm_f16",
                        kernels::GEMM_F16,
                        32,
                        &[32 * WAVES, tm, tn, correction, wm, form.xrows as u32, ahead],
                    )
                    .expect("gemm pipeline");
                ks.push((shape, k));
                ks.len() - 1
            }
        };
        let (row_blocks, token_blocks) = (
            (m / (16 * tm)).div_ceil(wm),
            (np / (16 * tn)).div_ceil(WAVES / wm),
        );
        r.dispatch(
            &ks[idx].1,
            if form.xrows {
                [row_blocks, token_blocks, segs]
            } else {
                [token_blocks, row_blocks, segs]
            },
            &MulArgs {
                a,
                b,
                c,
                m,
                n: np,
                k,
                c_stride,
                a_lo: a + w_bytes(rows, k),
                b_lo,
                kseg: if segs == 1 { 0 } else { k / 16 / segs },
                c_seg,
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn match_r9700_model_before_driver_suffix() {
        assert!(is_r9700("AMD Radeon AI PRO R9700 (RADV GFX1201)"));
        assert!(!is_r9700("AMD Radeon AI PRO R9700X"));
        assert!(!is_r9700("AMD Radeon RX 7900 XTX (RADV NAVI31)"));
    }

    #[test]
    fn r9700_partial_chunks_use_padded_widths() {
        let out = |n| r9700_tile(2048, 4096, 1, pad(n));
        assert_eq!(out(64), None);
        assert_eq!(out(65), Some((2, 2)));
        assert_eq!(out(192), Some((2, 2)));
        assert_eq!(out(193), None);
        assert_eq!(out(257), Some((4, 4)));
        assert_eq!(out(512), Some((4, 4)));
        assert_eq!(out(513), Some((4, 2)));
        assert_eq!(out(640), Some((4, 2)));
        assert_eq!(out(641), Some((4, 4)));
        assert_eq!(out(960), Some((4, 4)));
        assert_eq!(out(961), None);
        assert_eq!(r9700_tile(512, 2048, 1, 384), None);
        assert_eq!(r9700_tile(512, 2048, 1, 448), Some((2, 2)));
        assert_eq!(r9700_tile(8192, 2048, 1, 192), Some((4, 4)));
        assert_eq!(r9700_tile(260, 8192, 16, 320), Some((4, 4)));
        assert_eq!(r9700_tile(260, 8192, 16, 256), None);
        assert_eq!(r9700_tile(260, 8192, 1, 320), None);
        assert_eq!(r9700_tile(2048, 2048, 1, 320), None);
    }
}
