//! CPU reference of the DFlash2 drafter (TODO DF1): feature injection, one block forward with the two-tap
//! convolutions, the target's LM head and the pair-score lattice with its greedy walk.
//!
//! The math follows llama.cpp `src/models/dflash.cpp`, `src/models/dflash2.cpp` and the driver in
//! `common/speculative.cpp` (MIT); `tests/dflash.rs` checks every step against that build's graph tensors.
//!
//! A block is `[anchor, MASK × n]` at positions `p0 .. p0 + n`, where `p0` is the first position the target
//! has not decoded. Its context is the cache of injected cells at positions `< p0`; row `i ≥ 1` proposes the
//! token at position `p0 + i`, i.e. the i-th token after the anchor.

use crate::Trace;
use crate::ops::{Act, matmul, rms_norm, rope_apply, rope_cache, silu};

mod lattice;
pub use lattice::*;
use model::Weights;
use model::draft::{DraftLayer, DraftWeights};
use rayon::prelude::*;

/// The drafter's feature of one target layer: the mean of the 4 hyper-connection streams of the residual at
/// that layer's input, before its PLE (`T × 8192` -> `T × 2048`; llama.cpp's `hc_stream_mean`).
pub fn stream_mean(res: &[f32]) -> Vec<f32> {
    res.chunks_exact(8192)
        .flat_map(|r| (0..2048).map(|i| (0..4).map(|s| r[s * 2048 + i]).sum::<f32>() / 4.0))
        .collect()
}

/// The drafter's K/V cache: per layer one cell per injected position, `n_head_kv × head_dim` wide.
#[derive(Default, Clone)]
pub struct DflashState {
    pub k: Vec<Vec<f32>>,
    pub v: Vec<Vec<f32>>,
    /// Positions injected so far (0 .. n).
    pub n: usize,
}

impl DflashState {
    /// Drop every cell at position >= `pos`.
    pub fn truncate(&mut self, pos: usize) {
        for c in self.k.iter_mut().chain(self.v.iter_mut()) {
            let w = c.len() / self.n.max(1);
            c.truncate(pos * w);
        }
        self.n = self.n.min(pos);
    }
}

pub struct BlockOut {
    /// `rows × 2048`: the drafter's final normed hidden rows (row 0 = the anchor).
    pub hidden: Vec<f32>,
    /// `rows × vocab`: the target's LM head on `hidden`.
    pub logits: Vec<f32>,
    pub lattice: Lattice,
}

pub struct Dflash<'w> {
    pub d: &'w DraftWeights,
    /// The target: token embedding and LM head.
    pub t: &'w Weights,
    pub act: Act,
    /// Attention reads K and V rounded to fp16 (llama.cpp's cache type).
    pub kv_f16: bool,
    /// Matrices dequantised once ([`Dflash::dense`]), by tensor name.
    dense: std::collections::HashMap<String, Vec<f32>>,
}

impl<'w> Dflash<'w> {
    pub fn new(d: &'w DraftWeights, t: &'w Weights, act: Act) -> Self {
        Dflash {
            d,
            t,
            act,
            kv_f16: false,
            dense: Default::default(),
        }
    }

    /// The f32 oracle with every matrix of the drafter and the target's LM head dequantised once
    /// (≈ 3.2 GiB): the same sums as [`Dflash::new`] with `Act::F32`, without a dequantisation per call.
    /// For replays over thousands of blocks.
    pub fn dense(d: &'w DraftWeights, t: &'w Weights) -> Self {
        let mut s = Self::new(d, t, Act::F32);
        let mut views: Vec<(&gguf::Model, &model::View)> = vec![(&t.model, &t.output)];
        views.extend([&d.fc, &d.sel_hidden].map(|v| (&d.model, v)));
        for l in &d.layers {
            let m = [
                &l.q,
                &l.k,
                &l.v,
                &l.out,
                &l.gate,
                &l.up,
                &l.down,
                &l.attn_conv_proj,
                &l.ffn_conv_proj,
            ];
            views.extend(m.map(|v| (&d.model, v)));
        }
        s.dense = views
            .par_iter()
            .map(|(m, v)| (v.t.name.clone(), v.dequant(m)))
            .collect();
        s
    }

    /// `matmul` of `v` (a tensor of model `m`) on token-major rows `x`.
    fn mm_of(&self, m: &gguf::Model, v: &model::View, x: &[f32]) -> Vec<f32> {
        let Some(w) = self.dense.get(&v.t.name) else {
            return matmul(m, v, x, self.act);
        };
        let (rows, cols) = (v.rows as usize, v.cols() as usize);
        let mut y = vec![0f32; x.len() / cols * rows];
        y.par_chunks_mut(256).enumerate().for_each(|(c, out)| {
            for (j, o) in out.iter_mut().enumerate() {
                let (t, r) = ((c * 256 + j) / rows, (c * 256 + j) % rows);
                *o = crate::ops::dot(&w[r * cols..(r + 1) * cols], &x[t * cols..(t + 1) * cols]);
            }
        });
        y
    }

    fn mm(&self, v: &model::View, x: &[f32]) -> Vec<f32> {
        self.mm_of(&self.d.model, v, x)
    }
    fn vecf(&self, v: &model::View) -> Vec<f32> {
        v.dequant(&self.d.model)
    }
    fn norm_rows(&self, x: &[f32], gamma: &model::View, width: usize) -> Vec<f32> {
        let g = self.vecf(gamma);
        x.chunks_exact(width)
            .flat_map(|r| rms_norm(r, Some(&g), self.d.cfg.rms_eps))
            .collect()
    }
    /// Per-head RMS norm with `gamma`, then RoPE at `pos0 + row` (all 64 pairs on the one text axis).
    fn norm_rope(&self, x: &mut [f32], gamma: &model::View, heads: usize, pos0: usize) {
        let c = &self.d.cfg;
        let hd = c.head_dim;
        let g = self.vecf(gamma);
        for (t, row) in x.chunks_exact_mut(heads * hd).enumerate() {
            let rc = rope_cache((pos0 + t) as f32, hd, c.rope_base);
            for h in row.chunks_exact_mut(hd) {
                let n = rms_norm(h, Some(&g), c.rms_eps);
                h.copy_from_slice(&n);
                rope_apply(h, &rc);
            }
        }
    }

    /// Target features of the next positions (`T × feat_width`, the layers in `target_layers` order) into
    /// the K/V cache of every layer.
    pub fn inject(&self, st: &mut DflashState, feats: &[f32], tr: &mut Trace) {
        let c = &self.d.cfg;
        let fw = c.feat_width();
        assert_eq!(feats.len() % fw, 0);
        if st.k.is_empty() {
            st.k = vec![Vec::new(); c.n_layer];
            st.v = vec![Vec::new(); c.n_layer];
        }
        tr.reset_occurrences();
        let g = self.norm_rows(&self.mm(&self.d.fc, feats), &self.d.enc_norm, c.d);
        tr.put("inp_g_embeddings", &g);
        for (il, l) in self.d.layers.iter().enumerate() {
            let mut k = self.mm(&l.k, &g);
            let v = self.mm(&l.v, &g);
            self.norm_rope(&mut k, &l.k_norm, c.n_head_kv, st.n);
            tr.put_l("Kcur_injected", il, &k);
            tr.put_l("Vcur_injected", il, &v);
            st.k[il].extend_from_slice(&k);
            st.v[il].extend_from_slice(&v);
        }
        st.n += feats.len() / fw;
    }

    /// The two-tap dynamic depthwise convolution over the block: `y[t][c] = Σ_tap (dyn[t][g(c)][tap] +
    /// base[c][tap]) · x[t - tap][c]`, rows before the block read as zero. `side` 0 = before the sublayer,
    /// 1 = after it; both sides share the projection `dynamic` of the sublayer's normed input.
    fn conv(&self, x: &[f32], dynamic: &[f32], base: &[f32], side: usize) -> Vec<f32> {
        let c = &self.d.cfg;
        let (d, kk, groups) = (c.d, c.conv_kernel, c.conv_groups());
        let pw = 2 * kk * groups;
        let rows = x.len() / d;
        let mut y = vec![0f32; x.len()];
        for t in 0..rows {
            for tap in 0..kk.min(t + 1) {
                let o = tap + kk * side;
                for ch in 0..d {
                    let w = dynamic[t * pw + ch / c.conv_group + groups * o] + base[ch + d * o];
                    y[t * d + ch] += w * x[(t - tap) * d + ch];
                }
            }
        }
        y
    }

    fn layer(
        &self,
        st: &DflashState,
        l: &DraftLayer,
        il: usize,
        x: &[f32],
        tr: &mut Trace,
    ) -> Vec<f32> {
        let c = &self.d.cfg;
        let (d, hd, nh, nkv) = (c.d, c.head_dim, c.n_head, c.n_head_kv);
        let rows = x.len() / d;
        let p0 = st.n;

        let xn = self.norm_rows(x, &l.attn_norm, d);
        tr.put_l("noise_norm", il, &xn);
        let dynamic = self.mm(&l.attn_conv_proj, &xn);
        let base = self.vecf(&l.attn_conv_base);
        let xc = self.conv(&xn, &dynamic, &base, 0);
        tr.put_l("attn_conv_in", il, &xc);
        let mut q = self.mm(&l.q, &xc);
        let mut k = self.mm(&l.k, &xc);
        let v = self.mm(&l.v, &xc);
        self.norm_rope(&mut q, &l.q_norm, nh, p0);
        self.norm_rope(&mut k, &l.k_norm, nkv, p0);
        tr.put_l("Qcur", il, &q);
        tr.put_l("Kcur", il, &k);
        tr.put_l("Vcur", il, &v);

        // causal inside the block; of the cache every cell closer than `window` positions
        let kw = nkv * hd;
        let r16 = |x: &[f32]| -> Vec<f32> {
            if self.kv_f16 {
                x.iter().map(|&v| crate::ops::round_f16(v)).collect()
            } else {
                x.to_vec()
            }
        };
        let (k, v) = (r16(&k), r16(&v));
        let (ck, cv) = (&r16(&st.k[il]), &r16(&st.v[il]));
        let scale = 1.0 / (hd as f32).sqrt();
        let mut att = vec![0f32; rows * nh * hd];
        att.par_chunks_mut(nh * hd)
            .enumerate()
            .for_each(|(i, out)| {
                let p = p0 + i;
                let c0 = (p + 1).saturating_sub(c.window);
                for h in 0..nh {
                    let j = h / (nh / nkv);
                    let qh = &q[(i * nh + h) * hd..(i * nh + h + 1) * hd];
                    let key = |cell: usize| -> (&[f32], &[f32]) {
                        let (ks, vs, r) = if cell < p0 {
                            (ck, cv, cell)
                        } else {
                            (&k, &v, cell - p0)
                        };
                        let o = r * kw + j * hd;
                        (&ks[o..o + hd], &vs[o..o + hd])
                    };
                    let s: Vec<f32> = (c0..=p)
                        .map(|cell| crate::ops::dot(qh, key(cell).0) * scale)
                        .collect();
                    let m = s.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
                    let e: Vec<f32> = s.iter().map(|&v| (v - m).exp()).collect();
                    let sum: f32 = e.iter().sum();
                    let o = &mut out[h * hd..(h + 1) * hd];
                    for (n, cell) in (c0..=p).enumerate() {
                        let w = e[n] / sum;
                        for (a, b) in o.iter_mut().zip(key(cell).1) {
                            *a += w * b;
                        }
                    }
                }
            });
        tr.put_l("kqv_out", il, &att);
        let a = self.mm(&l.out, &att);
        let a = self.conv(&a, &dynamic, &base, 1);
        tr.put_l("attn_conv_out", il, &a);
        let ffn_inp: Vec<f32> = a.iter().zip(x).map(|(a, b)| a + b).collect();
        tr.put_l("ffn_inp", il, &ffn_inp);

        let fnorm = self.norm_rows(&ffn_inp, &l.ffn_norm, d);
        tr.put_l("ffn_norm", il, &fnorm);
        let dynamic = self.mm(&l.ffn_conv_proj, &fnorm);
        let base = self.vecf(&l.ffn_conv_base);
        let fc = self.conv(&fnorm, &dynamic, &base, 0);
        tr.put_l("ffn_conv_in", il, &fc);
        let gate = self.mm(&l.gate, &fc);
        let up = self.mm(&l.up, &fc);
        let act: Vec<f32> = gate.iter().zip(&up).map(|(g, u)| silu(*g) * u).collect();
        let f = self.mm(&l.down, &act);
        tr.put_l("ffn_out", il, &f);
        let f = self.conv(&f, &dynamic, &base, 1);
        tr.put_l("ffn_conv_out", il, &f);
        let out: Vec<f32> = f.iter().zip(&ffn_inp).map(|(a, b)| a + b).collect();
        tr.put_l("l_out", il, &out);
        out
    }

    /// One block: the anchor `id_last` and `n_mask` masked rows at positions `st.n ..`.
    pub fn block(&self, st: &DflashState, id_last: u32, n_mask: usize, tr: &mut Trace) -> BlockOut {
        let c = &self.d.cfg;
        assert!(
            n_mask < c.block,
            "a block holds the anchor and {} masks",
            c.block - 1
        );
        tr.reset_occurrences();
        let tw = self.t;
        let mut x = tw.token_embd.dequant_rows(&tw.model, id_last as u64, 1);
        let mask = tw
            .token_embd
            .dequant_rows(&tw.model, c.mask_token as u64, 1);
        for _ in 0..n_mask {
            x.extend_from_slice(&mask);
        }
        tr.put("inp_noise_embd", &x);
        for (il, l) in self.d.layers.iter().enumerate() {
            x = self.layer(st, l, il, &x, tr);
            // teacher forcing (`Trace::force`, key `l_out-N#0`): the next layer starts from the given rows
            if let Some(v) = tr.forced("l_out", il).filter(|v| v.len() == x.len()) {
                x.copy_from_slice(v);
            }
        }
        let hidden = self.norm_rows(&x, &self.d.out_norm, c.d);
        tr.put("result_norm", &hidden);
        let logits = self.mm_of(&tw.model, &tw.output, &hidden);
        tr.put("result_output", &logits);
        let lattice = self.lattice(id_last, &hidden, &logits);
        BlockOut {
            hidden,
            logits,
            lattice,
        }
    }

    /// Top-k candidates per row and `score[pred][succ] = succ_row · (pred_row ⊙ gate) + logit[succ]` with
    /// `gate = sel_hidden · hidden[row]`.
    fn lattice(&self, anchor: u32, hidden: &[f32], logits: &[f32]) -> Lattice {
        let c = &self.d.cfg;
        let (k, rank, vocab) = (c.sel_top_k, c.sel_rank, c.vocab);
        let rows = hidden.len() / c.d;
        let m = &self.d.model;
        let gate = self.mm(&self.d.sel_hidden, hidden);
        let mut cand = Vec::with_capacity((rows - 1) * k);
        let mut score = Vec::with_capacity((rows - 1) * k * k);
        for i in 1..rows {
            let lg = &logits[i * vocab..(i + 1) * vocab];
            let mut order: Vec<u32> = (0..vocab as u32).collect();
            order.select_nth_unstable_by(k - 1, |&a, &b| {
                lg[b as usize].total_cmp(&lg[a as usize]).then(a.cmp(&b))
            });
            order.truncate(k);
            order.sort_by(|&a, &b| lg[b as usize].total_cmp(&lg[a as usize]).then(a.cmp(&b)));
            let preds: Vec<u32> = if i == 1 {
                vec![anchor; k]
            } else {
                cand[(i - 2) * k..(i - 1) * k].to_vec()
            };
            let g = &gate[i * rank..(i + 1) * rank];
            let succ: Vec<Vec<f32>> = order
                .iter()
                .map(|&t| self.d.sel_succ.dequant_rows(m, t as u64, 1))
                .collect();
            for &p in &preds {
                let pr = self.d.sel_pred.dequant_rows(m, p as u64, 1);
                let cond: Vec<f32> = pr.iter().zip(g).map(|(a, b)| a * b).collect();
                for (s, &t) in succ.iter().zip(&order) {
                    score.push(crate::ops::dot(s, &cond) + lg[t as usize]);
                }
            }
            cand.extend_from_slice(&order);
        }
        Lattice {
            top_k: k,
            anchor,
            cand,
            score,
        }
    }
}
