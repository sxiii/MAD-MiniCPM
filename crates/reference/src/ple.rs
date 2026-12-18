//! PLE injection.

use super::*;

impl Reference<'_> {
    /// PLE injection at the top of layer 1 (section 3.3).
    pub(crate) fn ple(
        &self,
        st: &mut State,
        p: &Ple,
        pos0: usize,
        res: &mut [f32],
        tr: &mut Trace,
    ) {
        let w = self.w;
        let t_n = res.len() / DW;
        let eps = self.eps();
        let mut emb = Vec::with_capacity(t_n * D);
        for t in 0..t_n {
            let i = pos0 + t;
            let prev = [
                i.checked_sub(1).map(|k| st.toks[k]),
                i.checked_sub(2).map(|k| st.toks[k]),
            ];
            let rows = model::ple::rows(&w.cfg, st.toks[i], prev);
            emb.extend(model::ple::embedding(w, &rows));
        }
        tr.put("ple_embd", &emb);
        let key = self.mm(&p.key, &emb); // T × 8192
        let value = self.mm(&p.value, &emb); // T × 2048
        let (nk, nq, nc) = (
            vecf(w, &p.norm_key),
            vecf(w, &p.norm_query),
            vecf(w, &p.norm_conv),
        );
        let conv_w = vecf(w, &p.conv1d); // w[k + 4 ch]
        let mut gates = vec![0f32; t_n * HC];
        let mut gated = vec![0f32; t_n * DW];
        let mut x = vec![0f32; t_n * DW]; // conv input
        for t in 0..t_n {
            for s in 0..HC {
                let o = t * DW + s * D;
                let k = rms_norm(&key[o..o + D], Some(&nk[s * D..(s + 1) * D]), eps);
                let q = rms_norm(&res[o..o + D], Some(&nq[s * D..(s + 1) * D]), eps);
                let sc = ops::dot(&k, &q) / (D as f32).sqrt();
                let sg = if sc > 0.0 {
                    1.0
                } else if sc < 0.0 {
                    -1.0
                } else {
                    0.0
                };
                let g = sigmoid(sg * sc.abs().max(1e-6).sqrt());
                gates[t * HC + s] = g;
                for i in 0..D {
                    gated[o + i] = value[t * D + i] * g;
                }
                let n = rms_norm(&gated[o..o + D], Some(&nc[s * D..(s + 1) * D]), eps);
                x[o..o + D].copy_from_slice(&n);
            }
        }
        tr.put_l("ple_gate", 1, &gates);
        tr.put_l("ple_gated_value", 1, &gated);
        // dilated causal conv: history (9 vectors) followed by this chunk
        let hist = 9;
        let mut seq = st.ple_conv.clone();
        seq.extend_from_slice(&x);
        let mut conv_out = vec![0f32; t_n * DW];
        for t in 0..t_n {
            for c in 0..DW {
                let mut y = 0f32;
                for k in 0..4 {
                    let tt = hist + t - (3 - k) * 3;
                    y += conv_w[k + 4 * c] * seq[tt * DW + c];
                }
                conv_out[t * DW + c] = silu(y);
            }
        }
        tr.put_l("ple_conv_out", 1, &conv_out);
        st.ple_conv = seq[seq.len() - hist * DW..].to_vec();
        for i in 0..res.len() {
            res[i] += gated[i] + conv_out[i];
        }
    }
}
