//! The vision tower in plain fp32: the oracle of the GPU tower (`research/01-model-spec.md` §13).
//!
//! Graph as llama.cpp's `tools/mtmd/models/qwen3vl.cpp`: patch embedding (the two temporal kernels summed,
//! a still image is one frame twice) → + bias → + learned position table (48 × 48, bilinear with aligned
//! corners) → 27 pre-LayerNorm blocks (fused biased QKV, 2-D RoPE on q and k, full attention; tanh-GELU
//! MLP) → post LayerNorm → the four patches of each 2 × 2 group concatenated → `mm.0` → GELU → `mm.2`.
//!
//! Patches are processed in merge order: groups row-major, inside a group (dy, dx) = (0,0) (0,1) (1,0)
//! (1,1). The output is one 2048-vector per group, row-major over the `nx × ny` grid.
//!
//! `Act::F32` keeps everything in f32 with f64 dot products. `Act::LlamaCpu` adds what ggml's CPU backend
//! does on top: the input of every BF16 matmul rounded to BF16 and GELU through its fp16 table; it exists
//! to prove the graph against the oracle dumps with a tight tolerance.

use crate::ops::{self, Act};
use gguf::Model;
use model::View;
use rayon::prelude::*;
use vision::geom::{PosTable, patch_yx, rope_2d};
use vision::{Config, prep::Pixels};

pub struct Vit<'m> {
    pub m: &'m Model,
    pub cfg: Config,
    pub act: Act,
}

/// Receives named intermediate tensors (`patch_bias`, `inp_pos_emb`, `layer_out-N`, …), token-major.
pub type Trace<'a> = &'a mut dyn FnMut(&str, &[f32]);

fn gelu(x: f32) -> f32 {
    const A: f32 = 0.044715;
    const S: f32 = 0.797_884_6;
    0.5 * x * (1.0 + (S * x * (1.0 + A * x * x)).tanh())
}

impl<'m> Vit<'m> {
    pub fn new(m: &'m Model, act: Act) -> vision::Result<Vit<'m>> {
        Ok(Vit {
            m,
            cfg: Config::from_gguf(m)?,
            act,
        })
    }

    fn view(&self, name: &str) -> View {
        let t = self
            .m
            .tensor(name)
            .unwrap_or_else(|| panic!("mmproj: missing {name}"));
        View::whole(t)
    }
    fn vec(&self, name: &str) -> Vec<f32> {
        self.view(name).dequant(self.m)
    }

    /// `W x + b` for token-major `x`.
    fn linear(&self, name: &str, x: &[f32]) -> Vec<f32> {
        let w = self.view(&format!("{name}.weight"));
        let b = self.vec(&format!("{name}.bias"));
        let mut y = ops::matmul(self.m, &w, x, self.act);
        for row in y.chunks_exact_mut(b.len()) {
            for (v, b) in row.iter_mut().zip(&b) {
                *v += b;
            }
        }
        y
    }

    fn layer_norm(&self, name: &str, x: &[f32]) -> Vec<f32> {
        let (w, b) = (
            self.vec(&format!("{name}.weight")),
            self.vec(&format!("{name}.bias")),
        );
        let n = w.len();
        let mut y = vec![0f32; x.len()];
        for (xr, yr) in x.chunks_exact(n).zip(y.chunks_exact_mut(n)) {
            let mean = xr.iter().map(|&v| v as f64).sum::<f64>() / n as f64;
            let var = xr.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / n as f64;
            let s = 1.0 / (var + self.cfg.eps as f64).sqrt();
            for i in 0..n {
                yr[i] = ((xr[i] as f64 - mean) * s) as f32 * w[i] + b[i];
            }
        }
        y
    }

    fn gelu(&self, x: &mut [f32]) {
        for v in x {
            *v = match self.act {
                Act::F32 => gelu(*v),
                // ggml_vec_gelu_f32 with GGML_GELU_FP16: a table indexed by the fp16 input
                Act::LlamaCpu if *v <= -10.0 => 0.0,
                Act::LlamaCpu if *v >= 10.0 => *v,
                Act::LlamaCpu => ops::round_f16(gelu(ops::round_f16(*v))),
            };
        }
    }

    /// Patch embedding + bias, then + position table; patches in merge order, `[n][width]`.
    pub fn embed(&self, px: &Pixels, trace: &mut Option<Trace<'_>>) -> Vec<f32> {
        self.embed_pair(px, None, trace)
    }

    /// The same for a frame pair of a video (`research/01` §13.4): the first temporal slice of the patch
    /// embedding on `px`, the second on `second`. Without a second frame both slices meet `px` — a still
    /// image, or the odd last frame of a video.
    pub fn embed_pair(
        &self,
        px: &Pixels,
        second: Option<&Pixels>,
        trace: &mut Option<Trace<'_>>,
    ) -> Vec<f32> {
        if let Some(b) = second {
            assert_eq!(
                (b.w, b.h),
                (px.w, px.h),
                "the frames of a pair have one size"
            );
        }
        let c = &self.cfg;
        let (p, d) = (c.patch, c.width);
        let (pw, ph) = (px.w / p, px.h / p);
        let n = pw * ph;
        // [d][3][16][16], the two temporal slices. ggml's conv_2d multiplies an fp16 im2col with the kernel
        // rounded to fp16, one product per slice; the oracle sums the slices first.
        let llama = self.act == Act::LlamaCpu;
        let mut w = self.vec("v.patch_embd.weight");
        let mut w1 = self.vec("v.patch_embd.weight.1");
        // one product per slice: with ggml's rounding (always), and for two different frames
        let two = llama || second.is_some();
        if llama {
            w.iter_mut()
                .chain(w1.iter_mut())
                .for_each(|v| *v = ops::round_f16(*v));
        } else if !two {
            w.iter_mut().zip(&w1).for_each(|(a, b)| *a += b);
        }
        let px1 = second.unwrap_or(px);
        let bias = self.vec("v.patch_embd.bias");
        let k = 3 * p * p;
        let mut x = vec![0f32; n * d];
        x.par_chunks_mut(d).enumerate().for_each(|(t, out)| {
            let (py, pxx) = patch_yx(t, pw);
            let mut patch = vec![0f32; k]; // [c][ky][kx], as the kernel
            let mut patch1 = vec![0f32; if two { k } else { 0 }];
            for ch in 0..3 {
                for ky in 0..p {
                    for kx in 0..p {
                        let at = ((py * p + ky) * px.w + pxx * p + kx) * 3 + ch;
                        let r = |v: f32| if llama { ops::round_f16(v) } else { v };
                        patch[(ch * p + ky) * p + kx] = r(px.data[at]);
                        if two {
                            patch1[(ch * p + ky) * p + kx] = r(px1.data[at]);
                        }
                    }
                }
            }
            for (i, o) in out.iter_mut().enumerate() {
                *o = ops::dot(&w[i * k..(i + 1) * k], &patch);
                if two {
                    *o += ops::dot(&w1[i * k..(i + 1) * k], &patch1);
                }
                *o += bias[i];
            }
        });
        if let Some(t) = trace {
            t("patch_bias", &x);
        }
        // learned positions
        let table = self.vec("v.position_embd.weight");
        let pos = PosTable {
            table: &table,
            side: c.pos_side,
            d,
            pw,
            ph,
        };
        x.par_chunks_mut(d).enumerate().for_each(|(t, out)| {
            let (py, pxx) = patch_yx(t, pw);
            pos.add(py, pxx, out);
        });
        if let Some(t) = trace {
            t("inp_pos_emb", &x);
        }
        x
    }

    /// 2-D RoPE on q and k of every head of the fused `qkv` rows (`[n][3 · width]`).
    fn rope(&self, qkv: &mut [f32], pw: usize) {
        let (d, hd) = (self.cfg.width, self.cfg.head_dim);
        qkv.par_chunks_mut(3 * d).enumerate().for_each(|(t, row)| {
            let (y, x) = patch_yx(t, pw);
            let cs = rope_2d(y, x, hd / 2);
            for head in row[..2 * d].chunks_exact_mut(hd) {
                for (j, &(co, si)) in cs.iter().enumerate() {
                    let (a, b) = (head[j], head[j + hd / 2]);
                    head[j] = a * co - b * si;
                    head[j + hd / 2] = a * si + b * co;
                }
            }
        });
    }

    /// Full self-attention over the fused `qkv` rows; returns `[n][width]` before `attn_out`.
    fn attend(&self, qkv: &[f32]) -> Vec<f32> {
        let c = &self.cfg;
        let (d, hd, nh) = (c.width, c.head_dim, c.heads);
        let n = qkv.len() / (3 * d);
        let scale = 1.0 / (hd as f64).sqrt();
        let mut out = vec![0f32; n * d];
        out.par_chunks_mut(d).enumerate().for_each(|(t, o)| {
            let mut s = vec![0f64; n];
            for h in 0..nh {
                let q = &qkv[t * 3 * d + h * hd..][..hd];
                let mut max = f64::NEG_INFINITY;
                for (u, s) in s.iter_mut().enumerate() {
                    *s = ops::dot(q, &qkv[u * 3 * d + d + h * hd..][..hd]) as f64 * scale;
                    max = max.max(*s);
                }
                let mut sum = 0.0;
                for s in s.iter_mut() {
                    *s = (*s - max).exp();
                    sum += *s;
                }
                let mut acc = vec![0f64; hd];
                for (u, &p) in s.iter().enumerate() {
                    let v = &qkv[u * 3 * d + 2 * d + h * hd..][..hd];
                    for (a, &v) in acc.iter_mut().zip(v) {
                        *a += p * v as f64;
                    }
                }
                for (o, a) in o[h * hd..][..hd].iter_mut().zip(&acc) {
                    *o = (a / sum) as f32;
                }
            }
        });
        out
    }

    /// Block `il` on the residual `x` (`[n][width]`, merge order) of a grid `pw` patches wide.
    pub fn block(&self, il: usize, x: &mut [f32], pw: usize, trace: &mut Option<Trace<'_>>) {
        let c = &self.cfg;
        let add = |x: &mut [f32], y: &[f32]| x.iter_mut().zip(y).for_each(|(a, b)| *a += b);
        let mut tr = |name: &str, v: &[f32]| {
            if let Some(t) = trace {
                t(&format!("{name}-{il}"), v);
            }
        };
        let b = format!("v.blk.{il}");
        let h = self.layer_norm(&format!("{b}.ln1"), x);
        tr("ln1", &h);
        let mut qkv = self.linear(&format!("{b}.attn_qkv"), &h);
        self.rope(&mut qkv, pw);
        let q: Vec<f32> = qkv
            .chunks_exact(3 * c.width)
            .flat_map(|r| r[..c.width].iter().copied())
            .collect();
        tr("Qcur_rope", &q);
        let a = self.attend(&qkv);
        tr("kqv_out", &a);
        let a = self.linear(&format!("{b}.attn_out"), &a);
        tr("attn_out", &a);
        add(x, &a);
        let h = self.layer_norm(&format!("{b}.ln2"), x);
        let mut u = self.linear(&format!("{b}.ffn_up"), &h);
        tr("ffn_up_b", &u);
        self.gelu(&mut u);
        tr("ffn_gelu", &u);
        add(x, &self.linear(&format!("{b}.ffn_down"), &u));
        tr("layer_out", x);
    }

    /// Post LayerNorm and the merger: `[n][width]` in merge order → `[n / 4][proj]`.
    pub fn project(&self, x: &[f32]) -> Vec<f32> {
        let x = self.layer_norm("v.post_ln", x);
        // merge order makes the 2 × 2 groups contiguous: 4 · width per embedding
        let mut y = self.linear("mm.0", &x);
        self.gelu(&mut y);
        self.linear("mm.2", &y)
    }

    /// The image embeddings `[nx · ny][proj]`, row-major over the grid.
    pub fn forward(&self, px: &Pixels, trace: Option<Trace<'_>>) -> Vec<f32> {
        self.forward_pair(px, None, trace)
    }

    /// The embeddings of one frame pair of a video (see [`Vit::embed_pair`]); the rest of the tower is
    /// that of a picture.
    pub fn forward_pair(
        &self,
        px: &Pixels,
        second: Option<&Pixels>,
        mut trace: Option<Trace<'_>>,
    ) -> Vec<f32> {
        let c = &self.cfg;
        assert_eq!((px.w % c.align(), px.h % c.align()), (0, 0), "image size");
        assert_eq!(px.data.len(), px.w * px.h * 3);
        let pw = px.w / c.patch;
        let mut x = self.embed_pair(px, second, &mut trace);
        for il in 0..c.layers {
            self.block(il, &mut x, pw, &mut trace);
        }
        self.project(&x)
    }
}
