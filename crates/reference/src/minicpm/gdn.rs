//! The gated delta net as a [`super::MiniRef`] method: llama.cpp
//! `build_layer_attn_linear` + `delta-net-base`, plain fp32.

use super::*;

impl<'a> MiniRef<'a> {
    /// Gated delta net, mirroring llama.cpp `build_layer_attn_linear` + `delta-net-base`.
    pub(super) fn gdn(&self, st: &mut GdnState, g: &model::Gdn, x: Vec<f32>) -> Vec<f32> {
        let c = &self.w.cfg;
        let eps = self.eps();
        let (sd, hk, hv) = (c.ssm_state, c.ssm_groups, c.ssm_dt_rank);
        let key_dim = sd * hk;
        let conv_dim = 2 * key_dim + c.ssm_inner;
        let t_n = x.len() / D;

        let qkv = self.mm(&g.qkv, &x); // T × 8192 = [q 2048 | k 2048 | v 4096]
        let z = self.mm(&g.z, &x); // T × 4096
        let beta_raw = self.mm(&g.beta, &x); // T × 32
        let alpha = self.mm(&g.alpha, &x); // T × 32
        let dt_bias = self.vecf(&g.dt_bias);
        let a = self.vecf(&g.a);
        let beta: Vec<f32> = beta_raw.iter().map(|&v| sigmoid(v)).collect();
        let sp: Vec<f32> = alpha
            .iter()
            .enumerate()
            .map(|(k, &v)| softplus(v + dt_bias[k % hv]))
            .collect();
        let gate: Vec<f32> = sp.iter().enumerate().map(|(k, &v)| v * a[k % hv]).collect();

        // causal conv (kernel 4) over [history | new], then silu
        let cw = self.vecf(&g.conv1d); // w[k + kc*ch]
        let kc = c.ssm_conv_kernel;
        let mut seq = st.conv.clone();
        seq.extend_from_slice(&qkv);
        let mut raw = vec![0f32; t_n * conv_dim];
        for t in 0..t_n {
            for ch in 0..conv_dim {
                let mut acc = 0f32;
                for k in 0..kc {
                    acc += cw[k + kc * ch] * seq[(t + k) * conv_dim + ch];
                }
                raw[t * conv_dim + ch] = acc;
            }
        }
        st.conv = seq[seq.len() - (kc - 1) * conv_dim..].to_vec();
        let cv: Vec<f32> = raw.iter().map(|&v| silu(v)).collect();

        // l2-normalised q, k (llama.cpp build_gdn_l2_norm: rms(x, eps/128)/sqrt(128)); v as is
        let mut q = vec![0f32; t_n * key_dim];
        let mut k = vec![0f32; t_n * key_dim];
        let mut v = vec![0f32; t_n * c.ssm_inner];
        for t in 0..t_n {
            let row = &cv[t * conv_dim..(t + 1) * conv_dim];
            for h in 0..hk {
                for (dst, off) in [(&mut q, 0usize), (&mut k, key_dim)] {
                    let src = &row[off + h * sd..off + (h + 1) * sd];
                    let ss: f64 = src.iter().map(|&u| u as f64 * u as f64).sum();
                    let mean = (ss / sd as f64) as f32;
                    let sc = 1.0 / (mean + eps / sd as f32).sqrt() / (sd as f32).sqrt();
                    for i in 0..sd {
                        dst[t * key_dim + h * sd + i] = src[i] * sc;
                    }
                }
            }
            v[t * c.ssm_inner..(t + 1) * c.ssm_inner].copy_from_slice(&row[2 * key_dim..]);
        }

        // delta rule, one 128×128 state per value head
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

        // gated RMS norm per head, then the output projection.
        // NOTE: qwen35moe gates with silu(z) (build_norm_gated); qwen4exp uses sigmoid(z) —
        // the one numerical difference between the two GDN flavors (qwen4exp.cpp:723).
        let nw = self.vecf(&g.norm);
        let mut y = vec![0f32; o.len()];
        for (hix, oh) in o.chunks_exact(sd).enumerate() {
            let n = rms_norm(oh, None, eps);
            for i in 0..sd {
                y[hix * sd + i] = n[i] * nw[i] * silu(z[hix * sd + i]);
            }
        }
        self.mm(&g.out, &y)
    }
}
