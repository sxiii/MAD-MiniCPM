//! The MTP draft block.

use super::*;

/// State of the MTP context: block 40's own KV + indexer cache, one cell per position fed so far.
#[derive(Default)]
pub struct MtpState {
    pub attn: AttnCache,
}

impl MtpState {
    pub fn n_past(&self) -> usize {
        self.attn.k.len() / 512
    }
    /// Drop every cell at position >= `pos` (rejected drafts).
    pub fn truncate(&mut self, pos: usize, ratio: usize) {
        let a = &mut self.attn;
        a.k.truncate(pos * 512);
        a.v.truncate(pos * 512);
        a.idx_raw.truncate(pos * 128);
        a.idx_pooled.truncate(pos / ratio * 128);
    }
}

impl Reference<'_> {
    /// MTP block (section 9.1): tokens `toks` at the next positions of `st`, each paired with the hidden
    /// row `h` (`T × 8192`, the target's `h_nextn` of the previous position, or the MTP's own output when
    /// drafting). Returns logits for the requested rows and the MTP output rows `h_out` (`T × 8192`).
    pub fn forward_mtp(
        &self,
        st: &mut MtpState,
        toks: &[u32],
        h: &[f32],
        want: Logits,
        tr: &mut Trace,
    ) -> Output {
        let w = self.w;
        let m = &w.mtp;
        let l = &m.layer;
        let il = l.il;
        let t_n = toks.len();
        assert_eq!(h.len(), t_n * DW);
        let eps = self.eps();
        let pos0 = st.n_past();
        tr.reset_occurrences();
        let enorm = vecf(w, &m.enorm);
        let hnorm = vecf(w, &m.hnorm);
        // per stream: [rms(e)*enorm ; rms(h_s)*hnorm_s] -> eh_proj
        let mut cat = Vec::with_capacity(t_n * HC * 2 * D);
        for (t, &tok) in toks.iter().enumerate() {
            let e = w.token_embd.dequant_rows(&w.model, tok as u64, 1);
            let en = rms_norm(&e, Some(&enorm), eps);
            for s in 0..HC {
                let o = t * DW + s * D;
                cat.extend_from_slice(&en);
                cat.extend(rms_norm(
                    &h[o..o + D],
                    Some(&hnorm[s * D..(s + 1) * D]),
                    eps,
                ));
            }
        }
        let mut res = self.mm(&m.eh_proj, &cat); // (T*HC) × 2048 = T × 8192
        tr.put("mtp_eh_proj", &res);
        let (x, inj) = self.hc_mix(&res, &l.hc_attn, il, tr);
        let Mixer::Attn(at) = &l.mixer else {
            unreachable!()
        };
        // text positions: the MTP context of a sequence with images is the engine's business (TODO V6)
        let pos: Vec<[u32; 3]> = (0..(pos0 + t_n) as u32).map(|p| [p; 3]).collect();
        let a = self.attn(&mut st.attn, at, il, &pos, &x, tr);
        hc_combine(&mut res, &a, &inj);
        let (x, inj) = self.hc_mix(&res, &l.hc_ffn, il, tr);
        let f = self.moe(&l.moe, il, &x, tr);
        hc_combine(&mut res, &f, &inj);
        tr.put("mtp_h_out", &res);
        let rows: Vec<usize> = match want {
            Logits::None => vec![],
            Logits::Last => vec![t_n - 1],
            Logits::All => (0..t_n).collect(),
        };
        let mut logits = Vec::new();
        if !rows.is_empty() {
            let sel: Vec<f32> = rows
                .iter()
                .flat_map(|&t| res[t * DW..(t + 1) * DW].iter().copied())
                .collect();
            let fin = self.mixer_final(&sel, &m.head_norm, &m.head_down, &m.head_up);
            logits = self.mm(&w.output, &fin);
        }
        Output {
            logits,
            rows,
            h_nextn: res,
        }
    }
}
