//! The kernel wiring: the recorder functions that graph one tile — GEMM products and packs,
//! the elementwise kernels, the transformer block, both mergers, the final projection, and the
//! `VIT47_BISECT` scan. The argument structs live here because only these functions read them.
//! Pure recording: no host state beyond what [`super::Vit47`] already holds.

use super::{Geom, KG, W, FF, PROJ, floats};
use crate::gemm::pad;
use gpu::{Args, Gpu, Result};

macro_rules! args {
    ($name:ident { $($f:ident : $t:ty),* $(,)? }) => {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct $name { $($f: $t),* }
        unsafe impl Args for $name {}
    };
}
args!(Unfold47Args { px: u64, dst: u64, n: u32, n_pad: u32, pw: u32, w: u32, kg: u32, pad0: u32, pad1: u32 });
args!(AddArgs { c: u64, add: u64, dst: u64, width: u32, c_stride: u32, n: u32, per_token: u32 });
args!(LnArgs { x: u64, c: u64, bias: u64, gamma: u64, beta: u64, dst: u64, n: u32, c_stride: u32, eps: f32 });
args!(Ln32Args { x: u64, c: u64, bias: u64, gamma: u64, beta: u64, dst: u64, n: u32, c_stride: u32, eps: f32, pad: u32 });
args!(Ln46Args { x: u64, gamma: u64, beta: u64, dst: u64, n: u32, n_pad: u32, eps: f32, pad0: u32 });
args!(QkvArgs { c: u64, bias: u64, rope: u64, dst: u64, n: u32, n_pad: u32, scale: f32 });
args!(AttnArgs { qkv: u64, o: u64, n: u32, n_pad: u32, head0: u32, pad: u32 });
args!(GeluArgs { c: u64, bias: u64, dst: u64, n: u32, n_pad: u32, kg: u32, c_stride: u32 });
args!(PermArgs { src: u64, idx: u64, dst: u64, n: u32, width: u32, pad0: u32, pad1: u32 });
args!(QkvPlainArgs { c: u64, bias: u64, dst: u64, n: u32, scale: f32, pad0: u32, pad1: u32 });
args!(WinAttnArgs { qkv: u64, o: u64, nwin: u32, pad0: u32, pad1: u32, pad2: u32 });
args!(DsGatherArgs { x: u64, idx: u64, cat: u64, mean: u64, nds: u32, mean_on: u32, pad0: u32, pad1: u32 });

impl super::Vit47 {
    /// One matrix product: tiles of matrix `mi` × the packed activations at `t` → `c`.
    fn mul(&self, r: &mut gpu::Recorder<'_>, mi: usize, n: u32, c_stride: u32) {
        let m = self.mats[mi];
        let (t, c) = (self.wa + self.lay.t, self.wa + self.lay.c);
        r.barrier();
        self.gemm.record_mul(r, self.wbuf.addr + m.off, m.rows, m.k, t, 0, n, c, c_stride);
        r.barrier();
    }

    /// Packs the f32 `[n][k]` at `src` into the activation tiles.
    fn pack(&self, r: &mut gpu::Recorder<'_>, src: u64, k: u32, n: u32) {
        self.gemm.record_pack(r, src, k, k, n, self.wa + self.lay.t, 0);
    }

    /// `vit_ln` (width 1152, f16 pack), optionally adding the previous GEMM's output + bias to `x`.
    fn ln(&self, r: &mut gpu::Recorder<'_>, n: u32, pending: Option<(u32, u32)>, gamma: u32, beta: u32) {
        let groups = pad(n);
        let (c_addr, bias) = match pending {
            Some((b, _)) => (self.wa + self.lay.c, self.pbuf.addr + b as u64 * 4),
            None => (0, 0),
        };
        r.dispatch(
            &self.k_ln,
            [groups, 1, 1],
            &LnArgs {
                x: self.wa + self.lay.x,
                c: c_addr,
                bias,
                gamma: self.pbuf.addr + gamma as u64 * 4,
                beta: self.pbuf.addr + beta as u64 * 4,
                dst: self.wa + self.lay.t,
                n,
                c_stride: pending.map_or(0, |(_, s)| s),
                eps: self.cfg.eps,
            },
        );
    }

    /// `dst[n][width] = c[n][c_stride] + add[i]` (per_token: `+ add[n][width]`).
    fn add(&self, r: &mut gpu::Recorder<'_>, c: u64, add: u64, dst: u64, width: u32, c_stride: u32, n: u32, per_token: u32) {
        r.dispatch(
            &self.k_add,
            [(n * width).div_ceil(256), 1, 1],
            &AddArgs { c, add, dst, width, c_stride, n, per_token },
        );
    }

    fn gelu(&self, r: &mut gpu::Recorder<'_>, k: u32, c_stride: u32, n: u32, bias: u32, erf: bool) {
        let np = pad(n);
        r.dispatch(
            if erf { &self.k_gelu_erf } else { &self.k_gelu },
            [(np * (k / 16)).div_ceil(256), 1, 1],
            &GeluArgs {
                c: self.wa + self.lay.c,
                bias: self.pbuf.addr + bias as u64 * 4,
                dst: self.wa + self.lay.t,
                n,
                n_pad: np,
                kg: k / 16,
                c_stride,
            },
        );
    }

    /// One pre-LN block over `x` (`[n][1152]`), returning the next LN's pending (bias, stride).
    fn block(&self, r: &mut gpu::Recorder<'_>, mi: usize, il: usize, n: u32, pending: Option<(u32, u32)>) -> (u32, u32) {
        let np = pad(n);
        let [ln1w, ln1b, qkvb, outb, ln2w, ln2b, upb, downb] = self.par.blk[il];
        self.ln(r, n, pending, ln1w, ln1b);
        self.mul(r, mi, n, 3 * W);
        r.dispatch(
            &self.k_qkv,
            [np, 1, 1],
            &QkvArgs {
                c: self.wa + self.lay.c,
                bias: self.pbuf.addr + qkvb as u64 * 4,
                rope: 0, // NOROPE=1: never read
                dst: self.wa + self.lay.qkv,
                n,
                n_pad: np,
                scale: 1.0 / (self.cfg.head_dim as f32).sqrt(),
            },
        );
        r.barrier();
        r.dispatch(
            &self.k_attn,
            [np / 32, self.cfg.heads as u32, 1],
            &AttnArgs {
                qkv: self.wa + self.lay.qkv,
                o: self.wa + self.lay.o,
                n,
                n_pad: np,
                head0: 0,
                pad: 0,
            },
        );
        r.barrier();
        self.pack(r, self.wa + self.lay.o, W, n);
        self.mul(r, mi + 1, n, W);
        self.ln(r, n, Some((outb, W)), ln2w, ln2b);
        self.mul(r, mi + 2, n, pad(FF));
        self.gelu(r, FF, pad(FF), n, upb, false);
        self.mul(r, mi + 3, n, W);
        (downb, W)
    }

    /// The vit_merger over `x` (`[n][1152]`, `pending` = the last block's down GEMM + bias not
    /// yet added), returning the downsampled token count `[nds][1152]` (in `x` again) that the
    /// next blocks and the final merger consume.
    fn merger(&self, r: &mut gpu::Recorder<'_>, g: &Geom, pending: (u32, u32)) -> u32 {
        let (n, nds, np) = (g.n, g.nds, g.np);
        let [mln1w, mln1b, mqkvb, moutb, dslnw, dslnb, dsupb, dsdownb] = self.par.m;
        let (wa, pa) = (self.wa, self.pbuf.addr);
        let scale = 1.0 / (self.cfg.head_dim as f32).sqrt();
        // ln1 (folding the pending residual) → f32, window reorder, qkv GEMM, plain qkv, window attention, out GEMM
        r.dispatch(
            &self.k_ln32,
            [np, 1, 1],
            &Ln32Args {
                x: wa + self.lay.x,
                c: wa + self.lay.c,
                bias: pa + pending.0 as u64 * 4,
                gamma: pa + mln1w as u64 * 4,
                beta: pa + mln1b as u64 * 4,
                dst: wa + self.lay.hr,
                n,
                c_stride: pending.1,
                eps: self.cfg.eps,
                pad: 0,
            },
        );
        r.barrier(); // the permute below reads the hr rows this writes
        r.dispatch(
            &self.k_perm,
            [(n * W).div_ceil(256), 1, 1],
            &PermArgs { src: wa + self.lay.hr, idx: g.buf.addr + g.win, dst: wa + self.lay.o, n, width: W, pad0: 0, pad1: 0 },
        );
        r.barrier();
        self.pack(r, wa + self.lay.o, W, n);
        self.mul(r, self.merger, n, 3 * W);
        r.dispatch(
            &self.k_qkv_plain,
            [(n * 3 * W).div_ceil(256), 1, 1],
            &QkvPlainArgs { c: wa + self.lay.c, bias: pa + mqkvb as u64 * 4, dst: wa + self.lay.wqkv, n, scale, pad0: 0, pad1: 0 },
        );
        r.barrier();
        r.dispatch(
            &self.k_winattn,
            [n / 4, self.cfg.heads as u32, 1],
            &WinAttnArgs { qkv: wa + self.lay.wqkv, o: wa + self.lay.o, nwin: n / 4, pad0: 0, pad1: 0, pad2: 0 },
        );
        r.barrier();
        self.pack(r, wa + self.lay.o, W, n);
        self.mul(r, self.merger + 1, n, W);
        // out bias, inverse permute, residual
        self.add(r, wa + self.lay.c, pa + moutb as u64 * 4, wa + self.lay.o, W, W, n, 0);
        r.barrier(); // the inverse permute reads the o rows this writes
        r.dispatch(
            &self.k_perm,
            [(n * W).div_ceil(256), 1, 1],
            &PermArgs { src: wa + self.lay.o, idx: g.buf.addr + g.inv, dst: wa + self.lay.hr, n, width: W, pad0: 0, pad1: 0 },
        );
        r.barrier();
        self.add(r, wa + self.lay.hr, wa + self.lay.x, wa + self.lay.x, W, W, n, 1);
        r.barrier();
        // 2 × 2 downsample: cat + mean, the 4608 LN, the ds FFN, the mean residual (+ bias)
        r.dispatch(
            &self.k_dsgather,
            [(nds * W).div_ceil(256), 1, 1],
            &DsGatherArgs { x: wa + self.lay.x, idx: g.buf.addr + g.ds_m, cat: wa + self.lay.cat, mean: wa + self.lay.mean, nds, mean_on: 1, pad0: 0, pad1: 0 },
        );
        r.barrier();
        r.dispatch(
            &self.k_ln46,
            [pad(nds), 1, 1],
            &Ln46Args { x: wa + self.lay.cat, gamma: pa + dslnw as u64 * 4, beta: pa + dslnb as u64 * 4, dst: wa + self.lay.t, n: nds, n_pad: pad(nds), eps: self.cfg.eps, pad0: 0 },
        );
        let ru = self.mats[self.merger + 2].rows;
        self.mul(r, self.merger + 2, nds, pad(ru));
        self.gelu(r, ru, pad(ru), nds, dsupb, false);
        self.mul(r, self.merger + 3, nds, W);
        self.add(r, wa + self.lay.c, wa + self.lay.mean, wa + self.lay.x, W, W, nds, 1);
        r.barrier(); // the bias add below reads the x rows the mean add writes
        self.add(r, wa + self.lay.x, pa + dsdownb as u64 * 4, wa + self.lay.x, W, W, nds, 0);
        r.barrier();
        nds
    }

    /// Post-LN + the final 2 × 2 merger: `x` (`[n][1152]`, `pending` not yet added) → the
    /// `[cells][2048]` embeddings at `io + lay.emb`.
    fn project(&self, r: &mut gpu::Recorder<'_>, g: &Geom, n: u32, pending: (u32, u32)) {
        let (wa, pa) = (self.wa, self.pbuf.addr);
        let [postw, postb] = self.par.post;
        let [minvow, minvob, mmupb, mmdownb] = self.par.mm;
        r.dispatch(
            &self.k_ln32,
            [pad(n), 1, 1],
            &Ln32Args {
                x: wa + self.lay.x,
                c: wa + self.lay.c,
                bias: pa + pending.0 as u64 * 4,
                gamma: pa + postw as u64 * 4,
                beta: pa + postb as u64 * 4,
                dst: wa + self.lay.o,
                n,
                c_stride: pending.1,
                eps: self.cfg.eps,
                pad: 0,
            },
        );
        r.barrier(); // the gather below reads the o rows this writes
        r.dispatch(
            &self.k_dsgather,
            [(g.cells * W).div_ceil(256), 1, 1],
            &DsGatherArgs { x: wa + self.lay.o, idx: g.buf.addr + g.ds_p, cat: wa + self.lay.cat, mean: wa + self.lay.mean, nds: g.cells, mean_on: 0, pad0: 0, pad1: 0 },
        );
        r.barrier();
        r.dispatch(
            &self.k_ln46,
            [pad(g.cells), 1, 1],
            &Ln46Args { x: wa + self.lay.cat, gamma: pa + minvow as u64 * 4, beta: pa + minvob as u64 * 4, dst: wa + self.lay.t, n: g.cells, n_pad: pad(g.cells), eps: self.cfg.eps, pad0: 0 },
        );
        let rm = self.mats[self.mm].rows;
        self.mul(r, self.mm, g.cells, pad(rm));
        self.gelu(r, rm, pad(rm), g.cells, mmupb, true);
        self.mul(r, self.mm + 1, g.cells, PROJ);
        self.add(r, wa + self.lay.c, pa + mmdownb as u64 * 4, self.io.addr + self.lay.emb, PROJ, PROJ, g.cells, 0);
        r.barrier_host();
    }

    /// The whole tile: pixels at `io + lay.px`, `n = pw · ph` patches, embeddings at `io + lay.emb`.
    pub(super) fn record(&self, r: &mut gpu::Recorder<'_>, g: &Geom) {
        self.record_upto(r, g, u32::MAX);
    }

    /// The tile up to stage `upto` — the bisection unit of [`Self::encode_bisect`]: stage 0 is
    /// the patch embedding, `1..=insert_lid` the blocks before the merger, `insert_lid + 2` the
    /// merger, the next `layers − insert_lid − 1` the blocks after it, and the last stage the
    /// final merger. `u32::MAX` records everything.
    pub(super) fn record_upto(&self, r: &mut gpu::Recorder<'_>, g: &Geom, upto: u32) {
        let (n, np, pw) = (g.n, g.np, g.pw);
        let (wa, ia) = (self.wa, self.io.addr);
        // patch-14 im2col → tiles → GEMM → + (patch bias + position rows)
        r.dispatch(
            &self.k_unfold,
            [(np * KG).div_ceil(256), 1, 1],
            &Unfold47Args { px: ia + self.lay.px, dst: wa + self.lay.t, n, n_pad: np, pw, w: pw * 14, kg: KG, pad0: 0, pad1: 0 },
        );
        r.barrier();
        self.mul(r, 0, n, W);
        self.add(r, wa + self.lay.c, ia + self.lay.add, wa + self.lay.x, W, W, n, 1);
        r.barrier();
        if upto == 0 {
            return;
        }
        let mut pending = None;
        for il in 0..=self.cfg.insert_lid {
            pending = Some(self.block(r, 1 + 4 * il, il, n, pending));
            if (il + 1) as u32 == upto {
                return;
            }
        }
        let nt = self.merger(r, g, pending.unwrap());
        if (self.cfg.insert_lid + 2) as u32 == upto {
            return;
        }
        // The merger's `x` is complete — mean, FFN and bias all added — so no GEMM output is
        // pending after it. Handing the last block's pending on would make the first post-merger
        // block's ln1 fold the merger's STALE ds_ffn_down output (still in `c`) into `x` with the
        // wrong bias: a double-add of the FFN that poisons every value after it while keeping
        // them all finite.
        let mut pending = None;
        for il in (self.cfg.insert_lid + 1)..self.cfg.layers {
            pending = Some(self.block(r, 1 + 4 * il, il, nt, pending));
            if (il + 2) as u32 == upto {
                return;
            }
        }
        self.project(r, g, nt, pending.unwrap());
    }

    fn stage_name(&self, s: u32) -> String {
        let il = self.cfg.insert_lid as u32;
        if s == 0 {
            "embed".into()
        } else if s <= il + 1 {
            format!("block {}", s - 1)
        } else if s == il + 2 {
            "merger".into()
        } else if s <= self.cfg.layers as u32 + 1 {
            format!("block {}", s - 2)
        } else {
            "project".into()
        }
    }

    /// `VIT47_BISECT=1`: the tower stage by stage, every stage in its own command buffer, and
    /// `x` — the embeddings at the end — checked for non-finite values on the host. The first
    /// bad stage names the kernel group that poisons the tile; later stages would only inherit
    /// it, so the scan stops there.
    pub(super) fn encode_bisect(&mut self, gpu: &Gpu, pw: u32, ph: u32) -> Result<Vec<f32>> {
        let last = (self.cfg.layers + 2) as u32;
        for upto in 0..=last {
            let g = self.geoms.get(&(pw, ph)).unwrap();
            let mut r = gpu.record(false)?;
            self.record_upto(&mut r, g, upto);
            let cmds = r.finish()?;
            gpu.run(&cmds)?;
            let n = if (upto as usize) <= self.cfg.insert_lid + 1 { g.n } else { g.nds };
            let mut xb = vec![0u8; (n * W * 4) as usize];
            gpu.download(&self.work, self.lay.x, &mut xb)?;
            let xs: Vec<f32> = xb.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            if let Some(i) = xs.iter().position(|v| !v.is_finite()) {
                let hi = (i + 4).min(xs.len());
                eprintln!(
                    "bisect: stage {upto} ({}): x[{i}] = {:?} non-finite (row {}, col {} of {n}×{W})",
                    self.stage_name(upto),
                    &xs[i..hi],
                    i / W as usize,
                    i % W as usize
                );
                break;
            }
            if upto == last {
                let cells = g.cells;
                let mut eb = vec![0u8; (cells * PROJ * 4) as usize];
                gpu.download(&self.io, self.lay.emb, &mut eb)?;
                let es: Vec<f32> = eb.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
                match es.iter().position(|v| !v.is_finite()) {
                    Some(i) => {
                        let hi = (i + 4).min(es.len());
                        eprintln!(
                            "bisect: stage {last} (project): emb[{i}] = {:?} non-finite (row {}, col {})",
                            &es[i..hi],
                            i / PROJ as usize,
                            i % PROJ as usize
                        );
                    }
                    None => eprintln!("bisect: all {last} stages finite, embeddings ok"),
                }
            } else {
                let mx = xs.iter().fold(0f32, |m, &v| m.max(v.abs()));
                eprintln!("bisect: stage {upto} ({}) ok — max|x| {mx:.4}", self.stage_name(upto));
            }
        }
        let g = self.geoms.get(&(pw, ph)).unwrap();
        let cells = (g.n / 16) as usize;
        Ok(floats(&mut self.io, self.lay.emb, cells * PROJ as usize).to_vec())
    }
}
