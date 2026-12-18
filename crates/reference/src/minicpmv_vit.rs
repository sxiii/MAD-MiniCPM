//! The MiniCPM-V 4.7 vision tower in plain fp32: the oracle of the GPU tower.
//!
//! Graph as llama.cpp's `tools/mtmd/models/minicpmv.cpp` (`mtmd_graph_minicpmv4_6::build`, the
//! `is_4x == false` path): patch-conv → + learned position rows (SigLIP buckets) → blocks 0..6
//! (separate biased q/k/v/o, no rope, full attention, tanh-GELU MLP) → vit_merger window attention
//! (2 × 2 windows, block-diagonal mask) + 2 × 2 downsample MLP (mean-residual + GELU-tanh FFN over
//! the concatenated window) → blocks 7..26 → post-LN → final merger (gather 2 × 2 → concat 4608 →
//! input-norm → GELU-**erf** FFN → 2048). One tile in, `[cells][2048]` out.
//!
//! [`Vit47::forward_image`] runs the whole slicing pipeline: [`vision::minicpmv::slice_plan`],
//! Pillow-exact resize per tile ([`vision::prep::resize`, bit-exact against mtmd's `resize_pillow`]),
//! normalisation, tower. Suffix rows (`v.tok_embd_sep`) are the caller's business.

use crate::ops::{self, Act};
use gguf::Model;
use model::View;
use rayon::prelude::*;
use vision::minicpmv::{self, Config47, Size};

/// erf, Abramowitz & Stegun 7.1.26 (|error| < 1.5e-7 — far below the BF16 weight noise).
fn erf(x: f32) -> f32 {
    const P: [f32; 5] = [0.254829592, -0.284496736, 1.421413741, -1.453152027, 1.061405429];
    let s = x.signum();
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * x);
    let y = 1.0 - (((((P[4] * t) + P[3]) * t + P[2]) * t + P[1]) * t + P[0]) * t * (-x * x).exp();
    s * y
}
use vision::prep::Pixels;

pub struct Vit47<'m> {
    pub m: &'m Model,
    pub cfg: Config47,
    pub act: Act,
}

/// Receives named intermediate tensors (`pos_embed`, `layer_out-N`, …), token-major.
pub type Trace<'a> = &'a mut dyn FnMut(&str, &[f32]);

fn gelu(x: f32, use_erf: bool) -> f32 {
    if use_erf {
        0.5 * x * (1.0 + erf(x / std::f32::consts::SQRT_2))
    } else {
        const A: f32 = 0.044715;
        const S: f32 = 0.797_884_6;
        0.5 * x * (1.0 + (S * x * (1.0 + A * x * x)).tanh())
    }
}

/// One resized tile and its embeddings.
pub struct Tile {
    pub size: Size,
    pub embd: Vec<f32>, // [cells][proj]
}

impl<'m> Vit47<'m> {
    pub fn new(m: &'m Model, act: Act) -> vision::Result<Vit47<'m>> {
        Ok(Vit47 {
            m,
            cfg: Config47::from_gguf(m)?,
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

    fn layer_norm(&self, name: &str, x: &[f32], width: usize) -> Vec<f32> {
        let (w, b) = (
            self.vec(&format!("{name}.weight")),
            self.vec(&format!("{name}.bias")),
        );
        let n = w.len();
        assert_eq!(n, width);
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

    fn gelu(&self, x: &mut [f32], erf: bool) {
        for v in x {
            *v = gelu(*v, erf);
        }
    }

    /// Patch conv + bias + learned position rows: `[n][width]`, patches row-major.
    fn embed(&self, px: &Pixels, trace: &mut Option<Trace<'_>>) -> Vec<f32> {
        let c = &self.cfg;
        let (p, d) = (c.patch, c.width);
        let (pw, ph) = (px.w / p, px.h / p);
        let n = pw * ph;
        let w = self.vec("v.patch_embd.weight");
        let bias = self.vec("v.patch_embd.bias");
        let k = 3 * p * p;
        let mut x = vec![0f32; n * d];
        x.par_chunks_mut(d).enumerate().for_each(|(t, out)| {
            let (py, pxx) = (t / pw, t % pw);
            let mut patch = vec![0f32; k]; // [c][ky][kx], as the im2col rows
            for ch in 0..3 {
                for ky in 0..p {
                    for kx in 0..p {
                        let at = ((py * p + ky) * px.w + pxx * p + kx) * 3 + ch;
                        patch[(ch * p + ky) * p + kx] = px.data[at];
                    }
                }
            }
            for (i, o) in out.iter_mut().enumerate() {
                *o = ops::dot(&w[i * k..(i + 1) * k], &patch) + bias[i];
            }
        });
        // learned positions: the table is [4900][1152] rows, gathered by SigLIP bucket indices
        let table = self.vec("v.position_embd.weight");
        let pos = minicpmv::positions(ph, pw);
        x.par_chunks_mut(d).enumerate().for_each(|(t, out)| {
            let row = &table[pos[t] * d..][..d];
            out.iter_mut().zip(row).for_each(|(o, &r)| *o += r);
        });
        if let Some(t) = trace {
            t("pos_embed", &x);
        }
        x
    }

    /// Attention over token-major `q`/`k`/`v` rows (`[n][width]`). `window = Some(4)`: attention
    /// restricted to groups of 4 consecutive tokens (the vit_merger block-diagonal mask).
    fn attend(&self, q: &[f32], k: &[f32], v: &[f32], window: Option<usize>) -> Vec<f32> {
        let c = &self.cfg;
        let (d, hd, nh) = (c.width, c.head_dim, c.heads);
        let n = q.len() / d;
        let scale = 1.0 / (hd as f64).sqrt();
        let mut out = vec![0f32; q.len()];
        out.par_chunks_mut(d).enumerate().for_each(|(t, o)| {
            let lo = window.map(|w| t - t % w).unwrap_or(0);
            let hi = window.map(|w| (t - t % w) + w).unwrap_or(n);
            let mut s = vec![0f64; hi - lo];
            for h in 0..nh {
                let qh = &q[t * d + h * hd..][..hd];
                let mut max = f64::NEG_INFINITY;
                for (u, s) in s.iter_mut().enumerate() {
                    *s = ops::dot(qh, &k[(lo + u) * d + h * hd..][..hd]) as f64 * scale;
                    max = max.max(*s);
                }
                let mut sum = 0.0;
                for s in s.iter_mut() {
                    *s = (*s - max).exp();
                    sum += *s;
                }
                let mut acc = vec![0f64; hd];
                for (u, &p) in s.iter().enumerate() {
                    let vv = &v[(lo + u) * d + h * hd..][..hd];
                    for (a, &vv) in acc.iter_mut().zip(vv) {
                        *a += p * vv as f64;
                    }
                }
                for (o, a) in o[h * hd..][..hd].iter_mut().zip(&acc) {
                    *o = (a / sum) as f32;
                }
            }
        });
        out
    }

    /// One pre-LN block on the residual `x` (`[n][width]`).
    fn block(&self, il: usize, x: &mut Vec<f32>, trace: &mut Option<Trace<'_>>) {
        let c = &self.cfg;
        let d = c.width;
        let tr = |trace: &mut Option<Trace<'_>>, name: &str, v: &[f32]| {
            if let Some(t) = trace {
                t(&format!("{name}-{il}"), v);
            }
        };
        let b = format!("v.blk.{il}");
        let h = self.layer_norm(&format!("{b}.ln1"), x, d);
        let q = self.linear(&format!("{b}.attn_q"), &h);
        let k = self.linear(&format!("{b}.attn_k"), &h);
        let v = self.linear(&format!("{b}.attn_v"), &h);
        let a = self.attend(&q, &k, &v, None);
        let a = self.linear(&format!("{b}.attn_out"), &a);
        tr(trace, "attn_out", &a);
        x.iter_mut()
            .zip(&a)
            .for_each(|(a, &b)| *a += b);
        tr(trace, "ffn_inp", x);
        let h = self.layer_norm(&format!("{b}.ln2"), x, d);
        tr(trace, "ffn_inp_normed", &h);
        let mut u = self.linear(&format!("{b}.ffn_up"), &h);
        self.gelu(&mut u, false);
        let dn = self.linear(&format!("{b}.ffn_down"), &u);
        tr(trace, "ffn_out", &dn);
        x.iter_mut()
            .zip(&dn)
            .for_each(|(a, &b)| *a += b);
        tr(trace, "layer_out", x);
    }

    /// The vit_merger at `insert_lid`: window attention + residual, then the 2 × 2 downsample MLP.
    /// `[n_pos][width]` → `[n_ds][width]`.
    fn vit_merger(&self, mut x: Vec<f32>, pw: usize, trace: &mut Option<Trace<'_>>) -> Vec<f32> {
        let c = &self.cfg;
        let (d, n) = (c.width, x.len() / c.width);
        let ph = n / pw;
        // window attention
        let residual = x.clone();
        let h = self.layer_norm("v.vit_merger.ln1", &x, d);
        if let Some(t) = trace {
            t("vit_merger_attn_inp_normed", &h);
        }
        let win = minicpmv::window_idx(pw, ph);
        let reordered: Vec<f32> = win.iter().flat_map(|&t| h[t * d..][..d].to_vec()).collect();
        if let Some(t) = trace {
            t("vit_merger_window_reorder", &reordered);
        }
        let q = self.linear("v.vit_merger.attn_q", &reordered);
        let k = self.linear("v.vit_merger.attn_k", &reordered);
        let v = self.linear("v.vit_merger.attn_v", &reordered);
        let mut a = self.attend(&q, &k, &v, Some(4));
        a = self.linear("v.vit_merger.attn_out", &a);
        if let Some(t) = trace {
            t("vit_merger_attn_out", &a);
        }
        let inv = minicpmv::inv_window_idx(pw, ph);
        x = vec![0f32; x.len()];
        for (t, row) in x.chunks_exact_mut(d).enumerate() {
            for (i, (o, s)) in row.iter_mut().zip(&a[inv[t] * d..][..d]).enumerate() {
                *o = *s + residual[t * d + i];
            }
        }
        if let Some(t) = trace {
            t("vit_merger_attn_residual", &x);
        }
        // 2 × 2 downsample + MLP
        let (hh, hw) = (ph / 2, pw / 2);
        let ds = [
            minicpmv::ds_idx(0, 0, hh, hw, pw),
            minicpmv::ds_idx(0, 1, hh, hw, pw),
            minicpmv::ds_idx(1, 0, hh, hw, pw),
            minicpmv::ds_idx(1, 1, hh, hw, pw),
        ];
        let nds = hh * hw;
        let mut cat = Vec::with_capacity(nds * 4 * d);
        let mut mean = Vec::with_capacity(nds * d);
        for i in 0..nds {
            let ps: Vec<&[f32]> = ds.iter().map(|idx| &x[idx[i] * d..][..d]).collect();
            cat.extend_from_slice(ps[0]);
            cat.extend_from_slice(ps[1]);
            cat.extend_from_slice(ps[2]);
            cat.extend_from_slice(ps[3]);
            let mut m = vec![0f32; d];
            for p in &ps {
                for (a, &b) in m.iter_mut().zip(*p) {
                    *a += b;
                }
            }
            mean.extend(m.iter().map(|&v| v * 0.25));
        }
        let h = self.layer_norm("v.vit_merger.ds_ln", &cat, 4 * d);
        if let Some(t) = trace {
            t("vit_merger_ds_mean_res", &mean);
            t("vit_merger_ds_normed", &h);
        }
        let mut u = self.linear("v.vit_merger.ds_ffn_up", &h);
        self.gelu(&mut u, false);
        let dn = self.linear("v.vit_merger.ds_ffn_down", &u);
        if let Some(t) = trace {
            t("vit_merger_ds_mlp_out", &dn);
        }
        x = mean
            .iter()
            .zip(&dn)
            .map(|(&m, &v)| m + v)
            .collect::<Vec<f32>>();
        if let Some(t) = trace {
            t("vit_merger_ds_out", &x);
        }
        x
    }

    /// Post-LN + the final 2 × 2 merger: `[n_ds][width]` → `[n_out][proj]`.
    fn project(&self, x: &[f32], pw: usize, trace: &mut Option<Trace<'_>>) -> Vec<f32> {
        let c = &self.cfg;
        let (d, proj) = (c.width, c.proj);
        let x = self.layer_norm("v.post_ln", x, d);
        if let Some(t) = trace {
            t("post_ln", &x);
        }
        let n = x.len() / d;
        let (hh, hw) = (n / pw, pw);
        let (mh, mw) = (hh / 2, hw / 2);
        let ds = [
            minicpmv::ds_idx(0, 0, mh, mw, hw),
            minicpmv::ds_idx(0, 1, mh, mw, hw),
            minicpmv::ds_idx(1, 0, mh, mw, hw),
            minicpmv::ds_idx(1, 1, mh, mw, hw),
        ];
        let mut cat = Vec::with_capacity(mh * mw * 4 * d);
        for i in 0..mh * mw {
            for idx in &ds {
                cat.extend_from_slice(&x[idx[i] * d..][..d]);
            }
        }
        let h = self.layer_norm("mm.input_norm", &cat, 4 * d);
        if let Some(t) = trace {
            t("merger_normed", &h);
        }
        let mut u = self.linear("mm.up", &h);
        self.gelu(&mut u, true);
        let y = self.linear("mm.down", &u);
        if let Some(t) = trace {
            t("merger_out", &y);
        }
        assert_eq!(y.len(), mh * mw * proj);
        y
    }

    /// One tile: `[w][h]` pixels (multiple of 56) → `[cells][proj]`, row-major.
    pub fn forward(&self, px: &Pixels, mut trace: Option<Trace<'_>>) -> Vec<f32> {
        let c = &self.cfg;
        assert_eq!((px.w % c.align(), px.h % c.align()), (0, 0), "tile size");
        let pw = px.w / c.patch;
        let mut x = self.embed(px, &mut trace);
        for il in 0..=c.insert_lid {
            self.block(il, &mut x, &mut trace);
        }
        x = self.vit_merger(x, pw, &mut trace);
        for il in (c.insert_lid + 1)..c.layers {
            self.block(il, &mut x, &mut trace);
        }
        self.project(&x, pw / 2, &mut trace)
    }

    /// The full pipeline for one image: slice, resize each tile (Pillow-exact), normalise, run.
    /// Returns the overview tile first, then the slices row-major. Traced tensors are labelled
    /// with the tile index.
    pub fn forward_image(
        &self,
        rgb: &[u8],
        w: usize,
        h: usize,
        mut trace: Option<&mut dyn FnMut(usize, &str, &[f32])>,
    ) -> Vec<Tile> {
        assert_eq!(rgb.len(), w * h * 3);
        let plan = minicpmv::slice_plan(&self.cfg, Size { w, h });
        let tiles = std::iter::once(plan.overview)
            .chain(plan.slices.iter().map(|s| Size { w: s.w, h: s.h }))
            .collect::<Vec<_>>();
        tiles
            .into_iter()
            .enumerate()
            .map(|(ti, size)| {
                let px = self.tile(rgb, w, h, &plan, ti);
                let embd = match trace.as_deref_mut() {
                    Some(t) => {
                        let mut tr = |name: &str, x: &[f32]| t(ti, name, x);
                        self.forward(&px, Some(&mut tr))
                    }
                    None => self.forward(&px, None),
                };
                Tile { size, embd }
            })
            .collect()
    }

    /// Tile `ti` (0 = overview): resize the original (overview) or resize-to-refined-then-crop
    /// (slices, as mtmd does), then normalise.
    fn tile(
        &self,
        rgb: &[u8],
        w: usize,
        h: usize,
        plan: &minicpmv::SlicePlan,
        ti: usize,
    ) -> Pixels {
        let c = &self.cfg;
        let resized = if ti == 0 {
            vision::prep::resize(rgb, w, h, plan.overview.w, plan.overview.h)
        } else {
            let s = plan.slices[ti - 1];
            let refined = vision::prep::resize(rgb, w, h, plan.refined.w, plan.refined.h);
            let mut crop = vec![0u8; s.w * s.h * 3];
            for y in 0..s.h {
                for x in 0..s.w {
                    let from = ((s.y + y) * plan.refined.w + s.x + x) * 3;
                    let to = (y * s.w + x) * 3;
                    crop[to..to + 3].copy_from_slice(&refined[from..from + 3]);
                }
            }
            crop
        };
        let size = match ti {
            0 => plan.overview,
            _ => Size {
                w: plan.slices[ti - 1].w,
                h: plan.slices[ti - 1].h,
            },
        };
        assert_eq!(resized.len(), size.w * size.h * 3);
        let mut data = vec![0f32; resized.len()];
        for (o, p) in data.chunks_exact_mut(3).zip(resized.chunks_exact(3)) {
            for ch in 0..3 {
                o[ch] = (p[ch] as f32 / 255.0 - c.mean[ch]) / c.std[ch];
            }
        }
        Pixels {
            grid: vision::Grid {
                nx: size.w as u32 / c.align() as u32,
                ny: size.h as u32 / c.align() as u32,
            },
            w: size.w,
            h: size.h,
            data,
        }
    }
}