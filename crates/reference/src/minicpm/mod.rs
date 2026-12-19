//! CPU reference forward pass of MiniCPM-V 4.7 35B A3B (`qwen35moe`), plain fp32 with
//! dequantized weights. The math follows `research/01-minicpmv47-spec.md` §3 (derived from
//! llama.cpp `src/models/qwen35moe.cpp` + `delta-net-base.cpp`, MIT).
//!
//! Unlike the qwen4exp reference there are no hyper-connections, no PLE, no sparse-attention
//! indexer and no MTP block: a plain 2048-wide residual, a post-attention norm before the FFN,
//! and full attention every 4th layer. The GDN and MoE math is the same delta-net-base /
//! qwen35moe `build_moe_ffn` the qwen4exp reference already implements (those modules were
//! parity-checked against llama.cpp; qwen35moe shares the same base).
//!
//! Rows and positions (phase 6): `step_row` feeds an external 2048-float embedding row (an image
//! canvas cell's tower output) at an explicit `(t, y, x)` M-RoPE position; the full-attention
//! layers rotate by the per-cell position from [`MiniState::pos`]. Text tokens go through `step`
//! as before (position = index three times, row = the embedding lookup). Processes one
//! token at a time; a prompt is just a loop of steps.

use super::*;
use model::minicpm::{MiniMixer, MiniWeights};
use ops::{matmul, mrope_cache, rms_norm, rope_apply, sigmoid, silu, softplus};

mod gdn;

const D: usize = 2048;

/// Per-layer recurrent state for the full-attention layers: plain f32 K/V cache.
#[derive(Default, Clone)]
pub struct MiniAttnCache {
    pub k: Vec<f32>, // n × 512 (normed + roped)
    pub v: Vec<f32>, // n × 512
}

#[derive(Clone)]
pub struct MiniState {
    /// Token ids fed so far.
    pub toks: Vec<u32>,
    /// M-RoPE position `(t, y, x)` per token; equal to the index three times for text.
    pub pos: Vec<[u32; 3]>,
    pub gdn: Vec<Option<GdnState>>,
    pub attn: Vec<Option<MiniAttnCache>>,
}

impl MiniState {
    pub fn new(w: &MiniWeights) -> MiniState {
        let c = &w.cfg;
        let conv_dim = 2 * c.ssm_state * c.ssm_groups + c.ssm_inner;
        MiniState {
            toks: Vec::new(),
            pos: Vec::new(),
            gdn: (0..c.n_layer)
                .map(|il| {
                    c.is_recurrent(il).then(|| GdnState {
                        s: vec![0.0; c.ssm_state * c.ssm_inner],
                        conv: vec![0.0; (c.ssm_conv_kernel - 1) * conv_dim],
                    })
                })
                .collect(),
            attn: (0..c.n_layer)
                .map(|il| (!c.is_recurrent(il)).then(MiniAttnCache::default))
                .collect(),
        }
    }
    pub fn n_past(&self) -> usize {
        self.toks.len()
    }
}

pub struct MiniRef<'a> {
    w: &'a MiniWeights,
}

impl<'a> MiniRef<'a> {
    pub fn new(w: &'a MiniWeights) -> MiniRef<'a> {
        MiniRef { w }
    }

    fn mm(&self, v: &model::View, x: &[f32]) -> Vec<f32> {
        matmul(&self.w.model, v, x, ops::Act::F32)
    }

    fn vecf(&self, v: &model::View) -> Vec<f32> {
        v.dequant(&self.w.model)
    }

    fn eps(&self) -> f32 {
        self.w.cfg.rms_eps
    }

    /// Per-layer intermediates of one step, for GPU parity bisection (TODO M5): one entry per
    /// layer, in graph order — the mixer input (attn_norm output), the mixer output, the residual
    /// after the mixer, and the MoE FFN output.
    pub fn step(&self, state: &mut MiniState, token: u32) -> Vec<f32> {
        let mut trace = Vec::with_capacity(40);
        self.step_trace(state, token, &mut trace)
    }

    /// [`MiniRef::step`] recording the per-layer intermediates (4 × 2048 floats per layer).
    pub fn step_trace(
        &self,
        state: &mut MiniState,
        token: u32,
        trace: &mut Vec<[f32; 4 * D]>,
    ) -> Vec<f32> {
        let pos0 = state.toks.len();
        self.step_inner(state, token, None, [pos0 as u32; 3], trace)
    }

    /// One cell whose embedding row comes from outside (phase 6): an image canvas cell feeds the
    /// tower's row instead of the lookup, at the explicit M-RoPE position `pos3`. The token id is
    /// not consumed (the row is authoritative); `state.toks` grows by one so the caches count
    /// cells. Otherwise exactly [`MiniRef::step`].
    pub fn step_row(&self, state: &mut MiniState, row: &[f32], pos3: [u32; 3]) -> Vec<f32> {
        self.step_inner(state, 0, Some(row), pos3, &mut Vec::new())
    }

    /// [`MiniRef::step_row`] recording the per-layer intermediates.
    pub fn step_row_trace(
        &self,
        state: &mut MiniState,
        row: &[f32],
        pos3: [u32; 3],
        trace: &mut Vec<[f32; 4 * D]>,
    ) -> Vec<f32> {
        self.step_inner(state, 0, Some(row), pos3, trace)
    }

    fn step_inner(
        &self,
        state: &mut MiniState,
        token: u32,
        row: Option<&[f32]>,
        pos3: [u32; 3],
        trace: &mut Vec<[f32; 4 * D]>,
    ) -> Vec<f32> {
        let pos0 = state.toks.len();
        state.toks.push(token);
        state.pos.push(pos3);

        // token embedding: the external row (image cell) or the dequantized lookup
        let mut h = match row {
            Some(r) => {
                assert_eq!(r.len(), D, "embedding row is {D} floats");
                r.to_vec()
            }
            None => {
                let mut h = self.w.token_embd.dequant_rows(&self.w.model, token as u64, 1);
                h.resize(D, 0.0); // dequant_rows returns rows×cols; one row of 2048
                h
            }
        };

        for (il, l) in self.w.layers.iter().enumerate() {
            // 1. pre-attention norm -> mixer
            let x = rms_norm(&h, Some(&self.vecf(&l.attn_norm)), self.eps());
            let y = match &l.mixer {
                MiniMixer::Gdn(g) => self.gdn(state.gdn[il].as_mut().unwrap(), g, x.clone()),
                MiniMixer::Attn(a) => {
                    let t_n = h.len() / D;
                    self.attn(
                        state.attn[il].as_mut().unwrap(),
                        a,
                        x.clone(),
                        &state.pos[pos0..pos0 + t_n],
                    )
                }
            };
            // 2. plain residual
            let mut res = h.clone();
            for (hi, yi) in res.iter_mut().zip(&y) {
                *hi += yi;
            }
            h = res.clone();
            // 3. post-attention norm -> MoE FFN -> residual
            let p = rms_norm(&h, Some(&self.vecf(&l.post_norm)), self.eps());
            let f = self.moe(&l.moe, &p);
            for (hi, fi) in h.iter_mut().zip(&f) {
                *hi += fi;
            }
            let mut row = [0f32; 4 * D];
            row[..D].copy_from_slice(&x);
            row[D..2 * D].copy_from_slice(&y);
            row[2 * D..3 * D].copy_from_slice(&res);
            row[3 * D..].copy_from_slice(&f);
            trace.push(row);
        }

        // final norm + LM head
        let h = rms_norm(&h, Some(&self.vecf(&self.w.output_norm)), self.eps());
        self.mm(&self.w.output, &h)
    }

    /// Full attention (every 4th layer), mirroring `build_layer_attn`: fused q|gate,
    /// q/k norms, partial mrope, causal attention, sigmoid gate, wo. No indexer.
    /// `pos` carries this step's cells' `(t, y, x)` M-RoPE positions.
    fn attn(&self, cache: &mut MiniAttnCache, a: &model::minicpm::MiniAttn, x: Vec<f32>, pos: &[[u32; 3]]) -> Vec<f32> {
        let c = &self.w.cfg;
        let eps = self.eps();
        let (nh, nkv, hd) = (c.n_head, c.n_head_kv, c.head_dim);
        let t_n = x.len() / D;
        let base = c.rope_freq_base as f32;

        let qf = self.mm(&a.q_gate, &x); // T × 8192 = per head [q 256 | gate 256]
        let mut q = vec![0f32; t_n * nh * hd];
        let mut gate = vec![0f32; t_n * nh * hd];
        for t in 0..t_n {
            for h in 0..nh {
                let src = &qf[t * nh * hd * 2 + h * hd * 2..];
                let (qs, gs) = (&src[..hd], &src[hd..2 * hd]);
                let qn = rms_norm(qs, Some(&self.vecf(&a.q_norm)), eps);
                for i in 0..hd {
                    q[t * nh * hd + h * hd + i] = qn[i];
                    gate[t * nh * hd + h * hd + i] = gs[i];
                }
            }
        }
        let kn = self.vecf(&a.k_norm);
        let kraw = self.mm(&a.k, &x); // T × 512
        let mut k = vec![0f32; t_n * nkv * hd];
        for t in 0..t_n {
            for j in 0..nkv {
                let n = rms_norm(
                    &kraw[t * nkv * hd + j * hd..t * nkv * hd + (j + 1) * hd],
                    Some(&kn),
                    eps,
                );
                k[t * nkv * hd + j * hd..t * nkv * hd + (j + 1) * hd].copy_from_slice(&n);
            }
        }
        let v = self.mm(&a.v, &x); // T × 512

        // partial mrope: each cell rotates by its (t, y, x) from the position table
        for t in 0..t_n {
            let rc = mrope_cache(pos[t], c.rope_dims, base);
            for h in 0..nh {
                rope_apply(&mut q[t * nh * hd + h * hd..t * nh * hd + (h + 1) * hd], &rc);
            }
            for j in 0..nkv {
                rope_apply(&mut k[t * nkv * hd + j * hd..t * nkv * hd + (j + 1) * hd], &rc);
            }
        }
        cache.k.extend_from_slice(&k);
        cache.v.extend_from_slice(&v);

        // causal attention, scale 1/sqrt(hd) (f_attention_scale absent in GGUF)
        let scale = 1.0 / (hd as f32).sqrt();
        let n_past = cache.k.len() / (nkv * hd);
        let mut o = vec![0f32; t_n * nh * hd];
        for t in 0..t_n {
            let end = n_past - t_n + t + 1;
            for h in 0..nh {
                let j = h / (nh / nkv); // GQA group
                let qh = &q[t * nh * hd + h * hd..t * nh * hd + (h + 1) * hd];
                let mut scores = Vec::with_capacity(end);
                for s in 0..end {
                    let kh = &cache.k[s * nkv * hd + j * hd..s * nkv * hd + (j + 1) * hd];
                    scores.push(ops::dot(qh, kh) * scale);
                }
                let mx = scores.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
                let ex: Vec<f64> = scores.iter().map(|&v| ((v - mx) as f64).exp()).collect();
                let sm: f64 = ex.iter().sum();
                for (s, &e) in ex.iter().enumerate() {
                    let p = (e / sm) as f32;
                    let vh = &cache.v[s * nkv * hd + j * hd..s * nkv * hd + (j + 1) * hd];
                    for i in 0..hd {
                        o[t * nh * hd + h * hd + i] += p * vh[i];
                    }
                }
            }
        }
        // output gate, then wo
        for i in 0..o.len() {
            o[i] *= sigmoid(gate[i]);
        }
        self.mm(&a.out, &o)
    }

    /// Routed experts + shared expert, mirroring `build_layer_ffn` (softmax top-8 renormalised,
    /// shared expert gated by sigmoid of `ffn_gate_inp_shexp`).
    fn moe(&self, m: &model::Moe, x: &[f32]) -> Vec<f32> {
        let c = &self.w.cfg;
        let (ne, nu) = (c.n_expert, c.n_expert_used);
        let t_n = x.len() / D;
        let logits = self.mm(&m.router, x); // T × 256
        let mut probs = vec![0f32; logits.len()];
        for (lr, pr) in logits.chunks_exact(ne).zip(probs.chunks_exact_mut(ne)) {
            let mx = lr.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
            let e: Vec<f64> = lr.iter().map(|&v| ((v - mx) as f64).exp()).collect();
            let s: f64 = e.iter().sum();
            for (p, v) in pr.iter_mut().zip(e) {
                *p = (v / s) as f32;
            }
        }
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
        let md = &self.w.model;
        let mut by_e: std::collections::BTreeMap<usize, Vec<usize>> = Default::default();
        for (k, &e) in sel.iter().enumerate() {
            by_e.entry(e).or_default().push(k);
        }
        let results: Vec<(Vec<usize>, Vec<f32>)> = by_e
            .into_par_iter()
            .map(|(e, ks)| {
                let xs: Vec<f32> = ks
                    .iter()
                    .flat_map(|&k| x[(k / nu) * D..(k / nu + 1) * D].iter().copied())
                    .collect();
                let gt = matmul(md, &m.gate.expert(e as u64), &xs, ops::Act::F32);
                let up = matmul(md, &m.up.expert(e as u64), &xs, ops::Act::F32);
                let hn: Vec<f32> = gt.iter().zip(&up).map(|(&g, &u)| silu(g) * u).collect();
                (ks, matmul(md, &m.down.expert(e as u64), &hn, ops::Act::F32))
            })
            .collect();
        let mut ys = vec![0f32; t_n * nu * D];
        for (ks, y) in results {
            for (n, &k) in ks.iter().enumerate() {
                ys[k * D..(k + 1) * D].copy_from_slice(&y[n * D..(n + 1) * D]);
            }
        }
        let mut moe_out = vec![0f32; t_n * D];
        for t in 0..t_n {
            for n in 0..nu {
                let wv = wts[t * nu + n];
                let y = &ys[(t * nu + n) * D..(t * nu + n + 1) * D];
                for i in 0..D {
                    moe_out[t * D + i] += wv * y[i];
                }
            }
        }
        // shared expert with its own sigmoid gate
        let g = self.mm(&m.sh_gate, x);
        let u = self.mm(&m.sh_up, x);
        let hn: Vec<f32> = g.iter().zip(&u).map(|(&a, &b)| silu(a) * b).collect();
        let sh = self.mm(&m.sh_down, &hn);
        let sgl = self.mm(&m.sh_gate_inp, x); // T × 1
        let mut out = moe_out;
        for t in 0..t_n {
            let sg = sigmoid(sgl[t]);
            for i in 0..D {
                out[t * D + i] += sg * sh[t * D + i];
            }
        }
        out
    }
}