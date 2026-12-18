//! CPU reference of the matrix-vector kernels.

use super::*;

/// CPU reference: rows `[r0, r0 + n)` of `t` (a 3-D expert tensor counts as `n_experts × rows`
/// consecutive rows) dotted with `x` in f64 after bit-exact dequantisation. Returns the dot
/// products and Σ|w·x| per row (the scale for error bounds).
pub fn reference(m: &Model, t: &TensorInfo, r0: u64, n: u64, x: &[f32]) -> (Vec<f64>, Vec<f64>) {
    let k = t.row_len() as usize;
    assert_eq!(x.len(), k);
    let chunk = 256u64;
    let parts: Vec<(Vec<f64>, Vec<f64>)> = (0..n.div_ceil(chunk))
        .into_par_iter()
        .map(|c| {
            let a = r0 + c * chunk;
            let cnt = chunk.min(r0 + n - a);
            let w = quant::dequantize_rows(m, t, a, cnt);
            let mut dots = Vec::with_capacity(cnt as usize);
            let mut abs = Vec::with_capacity(cnt as usize);
            for row in w.chunks_exact(k) {
                let (mut s, mut sa) = (0f64, 0f64);
                for (wi, xi) in row.iter().zip(x) {
                    let p = *wi as f64 * *xi as f64;
                    s += p;
                    sa += p.abs();
                }
                dots.push(s);
                abs.push(sa);
            }
            (dots, abs)
        })
        .collect();
    let mut dots = Vec::with_capacity(n as usize);
    let mut abs = Vec::with_capacity(n as usize);
    for (d, a) in parts {
        dots.extend(d);
        abs.extend(a);
    }
    (dots, abs)
}
