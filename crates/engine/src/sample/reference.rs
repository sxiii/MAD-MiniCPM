//! CPU reference of the sampler chain.

use super::*;

/// CPU reference result.
#[derive(Clone, Debug, PartialEq)]
pub struct RefSample {
    pub token: u32,
    pub ids: Vec<u32>,
    pub probs: Vec<f32>,
    /// Smallest |running sum − target| / sum over the candidates of the dist step: how close the uniform
    /// draw came to a decision boundary (1.0 when there was no draw).
    pub margin: f64,
}

/// CPU reference of the chain, on a copy of `logits`, following llama-sampler.cpp step by step.
/// Candidates are ordered by logit, lower token id first on ties; `top_k` is clamped to 1..=64 like the GPU.
pub fn reference(logits: &[f32], p: &SampleParams) -> RefSample {
    let mut l = logits.to_vec();
    // penalties
    if p.n_hist > 0 {
        let h = &p.hist[..p.n_hist as usize];
        for (i, &tok) in h.iter().enumerate() {
            if h[..i].contains(&tok) {
                continue;
            }
            let cnt = h.iter().filter(|&&t| t == tok).count();
            let v = &mut l[tok as usize];
            *v = if *v <= 0.0 {
                *v * p.repeat
            } else {
                *v / p.repeat
            };
            *v -= cnt as f32 * p.freq + p.present;
        }
    }
    // top_k (sorted, lower id first on ties; NaN never selected)
    let mut c: Vec<(f32, u32)> = l
        .iter()
        .enumerate()
        .filter(|(_, v)| !v.is_nan())
        .map(|(i, &v)| (v, i as u32))
        .collect();
    let k = if p.top_k <= 0 || p.top_k > KEEP as i32 {
        KEEP as usize
    } else {
        p.top_k as usize
    };
    let by = |a: &(f32, u32), b: &(f32, u32)| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1));
    if c.len() > k {
        c.select_nth_unstable_by(k - 1, by);
        c.truncate(k);
    }
    c.sort_by(by);
    // top_p: f32 softmax, f32 cumulative sum
    if p.top_p < 1.0 {
        let e: Vec<f32> = c.iter().map(|x| (x.0 - c[0].0).exp()).collect();
        let sum: f32 = e.iter().fold(0f32, |a, &b| a + b);
        let mut cum = 0f32;
        for (i, ei) in e.iter().enumerate() {
            cum += ei / sum;
            if cum >= p.top_p {
                c.truncate(i + 1);
                break;
            }
        }
    }
    // min_p
    if p.min_p > 0.0 {
        let minl = c[0].0 + p.min_p.ln();
        let n = 1 + c[1..].iter().take_while(|x| x.0 >= minl).count();
        c.truncate(n);
    }
    // temperature
    if p.temp <= 0.0 {
        c.truncate(1);
    } else {
        c.iter_mut().for_each(|x| x.0 /= p.temp);
    }
    // dist
    let ids: Vec<u32> = c.iter().map(|x| x.1).collect();
    if c.len() == 1 {
        return RefSample {
            token: ids[0],
            ids,
            probs: vec![1.0],
            margin: 1.0,
        };
    }
    let e: Vec<f32> = c.iter().map(|x| (x.0 - c[0].0).exp()).collect();
    let sum: f64 = e.iter().map(|&v| v as f64).sum();
    let tgt = sum * p.rnd;
    let (mut run, mut sel, mut margin) = (0f64, None, f64::INFINITY);
    for (i, &ei) in e.iter().enumerate() {
        run += ei as f64;
        margin = margin.min((run - tgt).abs() / sum);
        if sel.is_none() && run >= tgt {
            sel = Some(i);
        }
    }
    let sel = sel.unwrap_or(c.len() - 1);
    RefSample {
        token: ids[sel],
        ids,
        probs: e.iter().map(|&v| (v as f64 / sum) as f32).collect(),
        margin,
    }
}
