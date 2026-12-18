//! Gated delta-net layer.

use super::*;

impl Reference<'_> {
    /// Gated delta-net layer (section 5).
    pub(crate) fn gdn(
        &self,
        st: &mut GdnState,
        g: &Gdn,
        il: usize,
        x: &[f32],
        tr: &mut Trace,
    ) -> Vec<f32> {
        let w = self.w;
        let c = &w.cfg;
        let t_n = x.len() / D;
        let (sd, hk, hv) = (c.ssm_state, c.ssm_groups, c.ssm_dt_rank);
        let key_dim = sd * hk;
        let conv_dim = 2 * key_dim + c.ssm_inner;
        let eps = self.eps();

        let qkv = self.mm(&g.qkv, x); // T × 8192
        let z = self.mm(&g.z, x); // T × 4096
        if tr.on {
            let mut cat = Vec::with_capacity(t_n * (conv_dim + c.ssm_inner));
            for t in 0..t_n {
                cat.extend_from_slice(&qkv[t * conv_dim..(t + 1) * conv_dim]);
                cat.extend_from_slice(&z[t * c.ssm_inner..(t + 1) * c.ssm_inner]);
            }
            tr.put_l("linear_attn_qkvz", il, &cat);
            tr.put_l("z", il, &z);
        }
        let beta_raw = self.mm(&g.beta, x); // T × 32
        let alpha = self.mm(&g.alpha, x); // T × 32
        tr.put_l("beta", il, &beta_raw);
        tr.put_l("alpha", il, &alpha);
        let dt_bias = vecf(w, &g.dt_bias);
        let a = vecf(w, &g.a);
        let beta: Vec<f32> = beta_raw.iter().map(|&v| sigmoid(v)).collect();
        let sp: Vec<f32> = alpha
            .iter()
            .enumerate()
            .map(|(k, &v)| softplus(v + dt_bias[k % hv]))
            .collect();
        let gate: Vec<f32> = sp.iter().enumerate().map(|(k, &v)| v * a[k % hv]).collect();
        tr.put_l("beta_sigmoid", il, &beta);
        tr.put_l("a_softplus", il, &sp);
        tr.put_l("gate", il, &gate);

        // causal conv, kernel 4, over [3 history | T new]
        let cw = vecf(w, &g.conv1d); // w[k + 4 ch]
        let kc = c.ssm_conv_kernel;
        let mut seq = st.conv.clone();
        seq.extend_from_slice(&qkv);
        let mut raw = vec![0f32; t_n * conv_dim];
        for t in 0..t_n {
            for ch in 0..conv_dim {
                let mut y = 0f32;
                for k in 0..kc {
                    y += cw[k + kc * ch] * seq[(t + k) * conv_dim + ch];
                }
                raw[t * conv_dim + ch] = y;
            }
        }
        st.conv = seq[seq.len() - (kc - 1) * conv_dim..].to_vec();
        let cv: Vec<f32> = raw.iter().map(|&v| silu(v)).collect();
        tr.put_l("conv_output_raw", il, &raw);
        tr.put_l("conv_output_silu", il, &cv);

        // l2-normalised q, k; v as is
        let mut q = vec![0f32; t_n * key_dim];
        let mut k = vec![0f32; t_n * key_dim];
        let mut v = vec![0f32; t_n * c.ssm_inner];
        for t in 0..t_n {
            let row = &cv[t * conv_dim..(t + 1) * conv_dim];
            for h in 0..hk {
                for (dst, off) in [(&mut q, 0), (&mut k, key_dim)] {
                    let src = &row[off + h * sd..off + (h + 1) * sd];
                    let ss: f64 = src.iter().map(|&u| u as f64 * u as f64).sum();
                    // rms_norm(x, eps/128)/sqrt(128) as llama.cpp computes it
                    let mean = (ss / sd as f64) as f32;
                    let sc = 1.0 / (mean + eps / sd as f32).sqrt() / (sd as f32).sqrt();
                    for i in 0..sd {
                        dst[t * key_dim + h * sd + i] = src[i] * sc;
                    }
                }
            }
            v[t * c.ssm_inner..(t + 1) * c.ssm_inner].copy_from_slice(&row[2 * key_dim..]);
        }
        tr.put_l("q_conv_predelta", il, &q);
        tr.put_l("k_conv_predelta", il, &k);
        tr.put_l("v_conv_predelta", il, &v);
        if tr.on {
            tr.put_l("state_predelta", il, &st.s);
        }

        // delta rule, one value head per task
        let hs = sd * sd;
        let scale = 1.0 / (sd as f32).sqrt();
        let mut o = vec![0f32; t_n * c.ssm_inner];
        let outs: Vec<Vec<f32>> = st
            .s
            .par_chunks_mut(hs)
            .enumerate()
            .map(|(j, s)| {
                let h = j % hk;
                let mut oj = vec![0f32; t_n * sd];
                let mut d = vec![0f32; sd];
                for t in 0..t_n {
                    let decay = gate[t * hv + j].exp();
                    let b = beta[t * hv + j];
                    let kk = &k[t * key_dim + h * sd..t * key_dim + (h + 1) * sd];
                    let qq = &q[t * key_dim + h * sd..t * key_dim + (h + 1) * sd];
                    let vv = &v[t * c.ssm_inner + j * sd..t * c.ssm_inner + (j + 1) * sd];
                    s.iter_mut().for_each(|x| *x *= decay);
                    for r in 0..sd {
                        let sr = &s[r * sd..(r + 1) * sd];
                        let kv: f32 = sr.iter().zip(kk).map(|(a, b)| a * b).sum();
                        d[r] = (vv[r] - kv) * b;
                    }
                    for r in 0..sd {
                        let sr = &mut s[r * sd..(r + 1) * sd];
                        for i in 0..sd {
                            sr[i] += kk[i] * d[r];
                        }
                    }
                    for r in 0..sd {
                        let sr = &s[r * sd..(r + 1) * sd];
                        oj[t * sd + r] = sr.iter().zip(qq).map(|(a, b)| a * b).sum::<f32>() * scale;
                    }
                }
                oj
            })
            .collect();
        for (j, oj) in outs.iter().enumerate() {
            for t in 0..t_n {
                o[t * c.ssm_inner + j * sd..t * c.ssm_inner + (j + 1) * sd]
                    .copy_from_slice(&oj[t * sd..(t + 1) * sd]);
            }
        }
        tr.put_l("attn_output", il, &o);
        if tr.on {
            tr.put_l("new_state", il, &st.s);
        }

        // gated RMS norm per head, then the output projection
        let nw = vecf(w, &g.norm);
        let mut nrm = vec![0f32; o.len()];
        let mut y = vec![0f32; o.len()];
        for (hix, oh) in o.chunks_exact(sd).enumerate() {
            let n = rms_norm(oh, None, eps);
            for i in 0..sd {
                nrm[hix * sd + i] = n[i];
                y[hix * sd + i] = n[i] * nw[i] * sigmoid(z[hix * sd + i]);
            }
        }
        tr.put_l("norm", il, &nrm);
        tr.put_l("final_output", il, &y);
        let out = self.mm(&g.out, &y);
        tr.put_l("linear_attn_out", il, &out);
        out
    }
}
