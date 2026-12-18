//! CPU reference forward pass of Qwen4-35B-A3B (`qwen4exp`), plain fp32 with dequantized weights.
//!
//! One sequence, processed in chunks of any size (a chunk of T tokens runs layer by layer over all T
//! tokens; the recurrent parts walk the tokens in order). The math follows `research/01-model-spec.md`
//! (derived from llama.cpp `src/models/qwen4exp.cpp`, MIT); every step is checked against llama.cpp graph
//! tensors by the parity tests in `tests/`.
//!
//! Layouts: activations are token-major (`x[t * width + i]`); the wide residual is `res[t][s][i]`
//! (`t * 8192 + 2048 s + i`), matching ggml's `[D, HC, T]`.
pub mod dflash;
pub mod dspark;
pub mod dump;
pub mod minicpm;
pub mod minicpmv_vit;
pub mod ops;
pub mod vit;

mod attn;
mod cells;
pub use cells::*;
mod kv;
pub use kv::KvFmt;
mod gdn;
mod moe;
mod mtp;
mod ple;
pub use mtp::*;
mod trace;
pub use trace::*;

use model::{Attn, Gdn, HcMixer, Mixer, Moe, Ple, View, Weights};
use ops::{Act, matmul, matmul_st, mrope_cache, rms_norm, rope_apply, sigmoid, silu, softplus};
use rayon::prelude::*;

const D: usize = 2048;
const HC: usize = 4;
const DW: usize = D * HC;

#[derive(Debug, Clone, Copy)]
pub struct Opts {
    pub act: Act,
    /// The number format of the K/V cache (TODO F22).
    pub kv: KvFmt,
}

impl Default for Opts {
    fn default() -> Self {
        Opts {
            act: Act::F32,
            kv: KvFmt::F32,
        }
    }
}

#[derive(Clone)]
pub struct GdnState {
    /// Delta-rule state, llama.cpp memory order: `s[i + 128 r + 16384 j] = S_j[i][r]` (i key dim, r value dim).
    pub s: Vec<f32>,
    /// The last 3 conv inputs (pre-conv q|k|v projections), time-major, oldest first.
    pub conv: Vec<f32>,
}

#[derive(Default, Clone)]
pub struct AttnCache {
    pub k: Vec<f32>,          // n × 512 (normed + roped)
    pub v: Vec<f32>,          // n × 512
    pub idx_raw: Vec<f32>,    // n × 128
    pub idx_pooled: Vec<f32>, // complete blocks × 128 (normed + roped)
}

#[derive(Clone)]
pub struct State {
    /// One id per cell; image cells hold `<|image_pad|>` (what PLE hashes).
    pub toks: Vec<u32>,
    /// M-RoPE position `(t, y, x)` per cell; equal to the cell index three times in a text-only sequence.
    pub pos: Vec<[u32; 3]>,
    /// Text position of the next cell.
    pub next_pos: u32,
    /// PLE conv history: the last 9 normalised inputs, time-major, oldest first (zeros at start).
    pub ple_conv: Vec<f32>,
    pub gdn: Vec<Option<GdnState>>,
    pub attn: Vec<Option<AttnCache>>,
}

impl State {
    pub fn new(w: &Weights) -> State {
        let c = &w.cfg;
        let conv_dim = 2 * c.ssm_state * c.ssm_groups + c.ssm_inner;
        State {
            toks: Vec::new(),
            pos: Vec::new(),
            next_pos: 0,
            ple_conv: vec![0.0; 9 * DW],
            gdn: (0..c.n_layer)
                .map(|il| {
                    c.is_recurrent(il).then(|| GdnState {
                        s: vec![0.0; c.ssm_state * c.ssm_inner],
                        conv: vec![0.0; (c.ssm_conv_kernel - 1) * conv_dim],
                    })
                })
                .collect(),
            attn: (0..c.n_layer)
                .map(|il| (!c.is_recurrent(il)).then(AttnCache::default))
                .collect(),
        }
    }
    pub fn n_past(&self) -> usize {
        self.toks.len()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Logits {
    None,
    Last,
    All,
}

pub struct Output {
    /// `rows.len() × vocab`
    pub logits: Vec<f32>,
    pub rows: Vec<usize>,
    /// `T × 8192`: the residual after the last layer (MTP input).
    pub h_nextn: Vec<f32>,
}

pub struct Reference<'w> {
    pub w: &'w Weights,
    pub opts: Opts,
}

fn vecf(w: &Weights, v: &View) -> Vec<f32> {
    v.dequant(&w.model)
}

impl<'w> Reference<'w> {
    pub fn new(w: &'w Weights, opts: Opts) -> Self {
        Reference { w, opts }
    }

    fn mm(&self, v: &View, x: &[f32]) -> Vec<f32> {
        matmul(&self.w.model, v, x, self.opts.act)
    }

    fn eps(&self) -> f32 {
        self.w.cfg.rms_eps
    }

    fn kv_round(&self, x: &mut [f32]) {
        kv::round(self.opts.kv, x)
    }

    /// The indexer keys and the pooled keys: f16 in every format but F32 (the engine's indexer cache
    /// is f16 whatever the K/V format).
    fn kv_round_idx(&self, x: &mut [f32]) {
        kv::round_idx(self.opts.kv, x)
    }

    /// Run one chunk of cells (text tokens and image embeddings with their positions).
    pub fn forward_cells(
        &self,
        st: &mut State,
        cells: &Cells<'_>,
        want: Logits,
        tr: &mut Trace,
    ) -> Output {
        let w = self.w;
        let toks = cells.toks;
        let t_n = toks.len();
        assert_eq!(cells.pos.len(), t_n);
        let pos0 = st.n_past();
        tr.reset_occurrences();

        // embedding and the 4 identical streams
        let e = self.embed(toks, cells.images);
        tr.put("model.input_embed", &e);
        let mut res = vec![0f32; t_n * DW];
        for t in 0..t_n {
            for s in 0..HC {
                res[t * DW + s * D..t * DW + (s + 1) * D].copy_from_slice(&e[t * D..(t + 1) * D]);
            }
        }
        tr.put("hc_init", &res);

        st.toks.extend_from_slice(toks);
        st.pos.extend_from_slice(cells.pos);
        st.next_pos = cells.next_pos;
        for (il, layer) in w.layers.iter().enumerate() {
            if let Some(t) = tr.taps.get_mut(&il) {
                *t = dflash::stream_mean(&res);
            }
            if let Some(p) = &layer.ple {
                self.ple(st, p, pos0, &mut res, tr);
            }
            let (x, inj) = self.hc_mix(&res, &layer.hc_attn, il, tr);
            let a = match &layer.mixer {
                Mixer::Gdn(g) => self.gdn(st.gdn[il].as_mut().unwrap(), g, il, &x, tr),
                Mixer::Attn(at) => {
                    self.attn(st.attn[il].as_mut().unwrap(), at, il, &st.pos, &x, tr)
                }
            };
            hc_combine(&mut res, &a, &inj);
            tr.put_l("hc_combine", il, &res);
            if let Some(v) = tr.forced("hc_combine", il).filter(|v| v.len() == res.len()) {
                res.copy_from_slice(v);
            }
            let (x, inj) = self.hc_mix(&res, &layer.hc_ffn, il, tr);
            let f = self.moe(&layer.moe, il, &x, tr);
            hc_combine(&mut res, &f, &inj);
            tr.put_l("l_last", il, &res);
            if let Some(v) = tr.forced("l_last", il).filter(|v| v.len() == res.len()) {
                res.copy_from_slice(v);
            }
            if tr.last_layer == Some(il) {
                break;
            }
        }
        tr.put("h_nextn", &res);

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
            let fin = self.out_mixer(&sel);
            tr.put("result_norm", &fin);
            logits = self.mm(&w.output, &fin);
        }
        Output {
            logits,
            rows,
            h_nextn: res,
        }
    }

    /// Stream mixer: returns the mixed 2048-vector and the 4 inject logits per token.
    fn hc_mix(&self, res: &[f32], m: &HcMixer, il: usize, tr: &mut Trace) -> (Vec<f32>, Vec<f32>) {
        let t_n = res.len() / DW;
        let gamma = vecf(self.w, &m.norm);
        let xn = self.stream_norm(res, &gamma);
        tr.put_l("hc_norm", il, &xn);
        let mut li = self.mm(&m.down, &xn);
        let mut inj = self.mm(&m.inject, &xn);
        li.iter_mut().for_each(|v| *v /= HC as f32);
        inj.iter_mut().for_each(|v| *v /= HC as f32);
        tr.put_l("hc_inject", il, &inj);
        let lo: Vec<f32> = li.iter().map(|&v| silu(v)).collect();
        let mut g = self.mm(&m.up, &lo);
        tr.put_l("hc_gate", il, &g);
        g.iter_mut().for_each(|v| *v = sigmoid(*v));
        let mixed = weighted_mean(&xn, &g, t_n);
        tr.put_l("hc_mixed", il, &mixed);
        (mixed, inj)
    }

    /// `rms(res[:, s]) * gamma[:, s]` per token and stream.
    fn stream_norm(&self, res: &[f32], gamma: &[f32]) -> Vec<f32> {
        let mut xn = Vec::with_capacity(res.len());
        for (k, x) in res.chunks_exact(D).enumerate() {
            let s = k % HC;
            xn.extend(rms_norm(x, Some(&gamma[s * D..(s + 1) * D]), self.eps()));
        }
        xn
    }

    /// Final mixer (section 4.4): no inject rows.
    fn out_mixer(&self, res: &[f32]) -> Vec<f32> {
        let w = self.w;
        self.mixer_final(res, &w.out_hc_norm, &w.out_hc_down, &w.out_hc_up)
    }

    fn mixer_final(&self, res: &[f32], norm: &View, down: &View, up: &View) -> Vec<f32> {
        let w = self.w;
        let t_n = res.len() / DW;
        let xn = self.stream_norm(res, &vecf(w, norm));
        let lo: Vec<f32> = self
            .mm(down, &xn)
            .iter()
            .map(|&v| silu(v / HC as f32))
            .collect();
        let g: Vec<f32> = self.mm(up, &lo).iter().map(|&v| sigmoid(v)).collect();
        weighted_mean(&xn, &g, t_n)
    }
}

/// `res[t][s][i] += out[t][i] * 2 sigmoid(inject[t][s])`
fn hc_combine(res: &mut [f32], out: &[f32], inj: &[f32]) {
    let t_n = out.len() / D;
    for t in 0..t_n {
        for s in 0..HC {
            let g = 2.0 * sigmoid(inj[t * HC + s]);
            for i in 0..D {
                res[t * DW + s * D + i] += out[t * D + i] * g;
            }
        }
    }
}

/// `mixed[t][i] = (1/HC) Σ_s xn[t][s][i] · g[t][s][i]`
fn weighted_mean(xn: &[f32], g: &[f32], t_n: usize) -> Vec<f32> {
    let mut m = vec![0f32; t_n * D];
    for t in 0..t_n {
        for i in 0..D {
            let mut acc = 0f32;
            for s in 0..HC {
                let k = t * DW + s * D + i;
                acc += xn[k] * g[k];
            }
            m[t * D + i] = acc / HC as f32;
        }
    }
    m
}
