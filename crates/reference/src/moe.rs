//! Routed experts and the shared expert.

use std::collections::BTreeMap;

use super::*;

impl Reference<'_> {
    /// Routed experts + shared expert (section 7).
    pub(crate) fn moe(&self, m: &Moe, il: usize, x: &[f32], tr: &mut Trace) -> Vec<f32> {
        let w = self.w;
        let c = &w.cfg;
        let t_n = x.len() / D;
        let (ne, nu) = (c.n_expert, c.n_expert_used);
        let logits = self.mm(&m.router, x);
        tr.put_l("ffn_moe_logits", il, &logits);
        let mut probs = vec![0f32; logits.len()];
        for (lr, pr) in logits.chunks_exact(ne).zip(probs.chunks_exact_mut(ne)) {
            let mx = lr.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
            let e: Vec<f64> = lr.iter().map(|&v| ((v - mx) as f64).exp()).collect();
            let s: f64 = e.iter().sum();
            for (p, v) in pr.iter_mut().zip(e) {
                *p = (v / s) as f32;
            }
        }
        tr.put_l("ffn_moe_probs", il, &probs);
        let mut sel = vec![0usize; t_n * nu];
        let mut wts = vec![0f32; t_n * nu];
        for t in 0..t_n {
            let pr = &probs[t * ne..(t + 1) * ne];
            let mut idx: Vec<usize> = (0..ne).collect();
            idx.sort_by(|&a, &b| pr[b].total_cmp(&pr[a]).then(a.cmp(&b)));
            let sum: f32 = idx[..nu].iter().map(|&e| pr[e]).sum();
            let den = sum.max(6.103_515_6e-5);
            for n in 0..nu {
                sel[t * nu + n] = idx[n];
                wts[t * nu + n] = pr[idx[n]] / den;
            }
        }
        if tr.on {
            let sf: Vec<f32> = sel.iter().map(|&e| e as f32).collect();
            tr.put_l("ffn_moe_topk", il, &sf);
            tr.put_l("ffn_moe_weights_norm", il, &wts);
        }
        // group (token, slot) pairs by expert; one task per expert
        let mut by_e: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (k, &e) in sel.iter().enumerate() {
            by_e.entry(e).or_default().push(k);
        }
        let act = self.opts.act;
        let md = &w.model;
        let results: Vec<(Vec<usize>, Vec<f32>)> = by_e
            .into_par_iter()
            .map(|(e, ks)| {
                let xs: Vec<f32> = ks
                    .iter()
                    .flat_map(|&k| x[(k / nu) * D..(k / nu + 1) * D].iter().copied())
                    .collect();
                let gt = matmul_st(md, &m.gate.expert(e as u64), &xs, act);
                let up = matmul_st(md, &m.up.expert(e as u64), &xs, act);
                let hn: Vec<f32> = gt.iter().zip(&up).map(|(&g, &u)| silu(g) * u).collect();
                (ks, matmul_st(md, &m.down.expert(e as u64), &hn, act))
            })
            .collect();
        let mut ys = vec![0f32; t_n * nu * D]; // [t][slot][i]
        for (ks, y) in results {
            for (n, &k) in ks.iter().enumerate() {
                ys[k * D..(k + 1) * D].copy_from_slice(&y[n * D..(n + 1) * D]);
            }
        }
        let mut moe = vec![0f32; t_n * D];
        for t in 0..t_n {
            for n in 0..nu {
                let wv = wts[t * nu + n];
                let y = &ys[(t * nu + n) * D..(t * nu + n + 1) * D];
                for i in 0..D {
                    moe[t * D + i] += wv * y[i];
                }
            }
        }
        tr.put_l("ffn_moe_out", il, &moe);
        let g = self.mm(&m.sh_gate, x);
        let u = self.mm(&m.sh_up, x);
        let hn: Vec<f32> = g.iter().zip(&u).map(|(&a, &b)| silu(a) * b).collect();
        let sh = self.mm(&m.sh_down, &hn);
        tr.put_l("ffn_shexp", il, &sh);
        let sgl = self.mm(&m.sh_gate_inp, x); // T × 1
        tr.put_l("shared_expert_gate", il, &sgl);
        let sg: Vec<f32> = sgl.iter().map(|&v| sigmoid(v)).collect();
        tr.put_l("shared_expert_gate_sigmoid", il, &sg);
        let mut shg = sh;
        for t in 0..t_n {
            for i in 0..D {
                shg[t * D + i] *= sg[t];
            }
        }
        tr.put_l("ffn_shexp_gated", il, &shg);
        let out: Vec<f32> = moe.iter().zip(&shg).map(|(a, b)| a + b).collect();
        tr.put_l("ffn_out", il, &out);
        out
    }
}
