//! Reader for the tensor files written by `tools/tensor-dump` (llama.cpp graph tensors) and comparison
//! metrics used by the parity tests.
use std::path::Path;

#[derive(Debug, Clone)]
pub struct Tensor {
    pub ne: [i64; 4],
    pub f: Vec<f32>,
    /// Set for i32 tensors (`f` then holds the values converted to f32 as well).
    pub i: Option<Vec<i32>>,
}

pub fn read(path: impl AsRef<Path>) -> std::io::Result<Tensor> {
    let b = std::fs::read(path.as_ref())?;
    let u = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    if b.len() < 48 || u(0) != 0x504d_4454 || u(4) != 1 {
        return Err(std::io::Error::other(format!(
            "{}: not a tensor-dump file",
            path.as_ref().display()
        )));
    }
    let kind = u(8);
    let mut ne = [0i64; 4];
    for (k, n) in ne.iter_mut().enumerate() {
        *n = i64::from_le_bytes(b[16 + 8 * k..24 + 8 * k].try_into().unwrap());
    }
    let words = b[48..].chunks_exact(4).map(|c| c.try_into().unwrap());
    if kind == 1 {
        let i: Vec<i32> = words.map(i32::from_le_bytes).collect();
        let f = i.iter().map(|&v| v as f32).collect();
        Ok(Tensor { ne, f, i: Some(i) })
    } else {
        let f = words.map(f32::from_le_bytes).collect();
        Ok(Tensor { ne, f, i: None })
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Diff {
    /// ||a - b|| / ||b||
    pub rel_l2: f64,
    pub max_abs: f64,
    /// max |b|, for scale
    pub ref_max: f64,
}

impl std::fmt::Display for Diff {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "rel_l2 {:.2e}  max_abs {:.2e}  (ref max {:.3e})",
            self.rel_l2, self.max_abs, self.ref_max
        )
    }
}

pub fn diff(ours: &[f32], reference: &[f32]) -> Diff {
    assert_eq!(ours.len(), reference.len(), "length mismatch");
    let (mut num, mut den, mut max_abs, mut ref_max) = (0f64, 0f64, 0f64, 0f64);
    for (&a, &b) in ours.iter().zip(reference) {
        let d = a as f64 - b as f64;
        num += d * d;
        den += b as f64 * b as f64;
        max_abs = max_abs.max(d.abs());
        ref_max = ref_max.max((b as f64).abs());
    }
    Diff {
        rel_l2: if den > 0.0 {
            (num / den).sqrt()
        } else {
            num.sqrt()
        },
        max_abs,
        ref_max,
    }
}

/// KL(p_ref || p_ours) of the softmax of two logit vectors, in nats.
pub fn kl_logits(ours: &[f32], reference: &[f32]) -> f64 {
    let lse = |x: &[f32]| {
        let m = x.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b)) as f64;
        m + x.iter().map(|&v| (v as f64 - m).exp()).sum::<f64>().ln()
    };
    let (la, lb) = (lse(ours), lse(reference));
    reference
        .iter()
        .zip(ours)
        .map(|(&b, &a)| {
            let lpb = b as f64 - lb;
            let lpa = a as f64 - la;
            lpb.exp() * (lpb - lpa)
        })
        .sum()
}

pub fn argmax(x: &[f32]) -> usize {
    let mut best = 0;
    for (i, &v) in x.iter().enumerate() {
        if v > x[best] {
            best = i;
        }
    }
    best
}
