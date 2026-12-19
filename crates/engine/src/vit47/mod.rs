//! The MiniCPM-V 4.7 vision tower on the GPU (phase 5): SoViT-1152 as `reference::minicpmv_vit`
//! (Vit47) runs it — patch-14 conv + SigLIP position rows → blocks 0..=6 (full attention, no RoPE,
//! biased q/k/v/o) → vit_merger (window attention over 2 × 2 windows + 2 × 2 downsample MLP with a
//! mean residual) → blocks 7..27 → post-LN → the final merger (2 × 2 gather → 4608-wide LN →
//! GELU-**erf** FFN → 2048). One tile in, `[cells][2048]` out; slicing and the resize live in
//! [`vision::minicpmv`] on the CPU side.
//!
//! Number format as the qwen3vl tower: every matrix product on the prefill GEMM (`gemm_f16`: f16
//! operands, f32 sums), the tower blocks' attention on `vit_attn` (f16 operands via `vit_qkv` with
//! `NOROPE=1`), everything else f32. The result is gated against the fp32 reference, never assumed
//! equal (`--test minicpmv_vit_gpu`).
//!
//! Per block: `vit_ln` (residual add of the previous GEMM + LayerNorm + f16 pack) → qkv GEMM →
//! `vit_qkv` (bias, no RoPE) → `vit_attn` → pack → out GEMM → `vit_ln` → up GEMM → `vit_gelu`
//! (tanh) → down GEMM. The merger: `vit47_ln32` → `vit47_perm` (window reorder) → qkv GEMM →
//! `vit47_qkv_plain` → `vit47_winattn` (groups of 4) → pack → out GEMM → bias → `vit47_perm`
//! (inverse) → residual → `vit47_dsgather` (2 × 2 cat + mean) → `vit47_ln46` → ds-FFN → mean +
//! bias. The final merger: `vit47_ln32` (post-LN, fused bias) → `vit47_dsgather` → `vit47_ln46` →
//! mm.up → `vit_gelu` (ERF) → mm.down → bias into the embeddings.

//!
//! Split: [`load`] reads the GGUF into tiles and parameters, [`graph`] wires the kernels
//! into the tile graph. This file keeps the types, the tower's own API and the tile prep.
use crate::gemm::{Gemm, pad, w_bytes, x_bytes};
use gguf::Model;
use gpu::{Buffer, Gpu, Heap, Kernel, Result, Staging, kernels};
use rayon::prelude::*;
use std::collections::HashMap;
use vision::minicpmv::{self, Config47};
use vision::prep::Pixels;

mod graph;
mod load;
pub const W: u32 = 1152;
pub const FF: u32 = 4304;
pub const PROJ: u32 = 2048;
/// The patch-14 im2col K (588 pixels) padded to whole groups of 16; the weight columns 588..592
/// are zero, so the padded product equals the true one.
pub const KP: u32 = 592;
const KG: u32 = KP / 16;


/// One matrix inside the tile block (as `vit::weights::Mat`).
#[derive(Debug, Clone, Copy)]
struct Mat {
    off: u64,
    rows: u32,
    k: u32,
}

impl Mat {
    fn bytes(&self) -> u64 {
        w_bytes(self.rows, self.k)
    }
}

/// The small f32 parameters (biases, LayerNorm weights) in one block, offsets in floats.
struct Par {
    data: Vec<f32>,
    /// Per block: ln1 w, ln1 b, qkv b (the q | k | v stack), out b, ln2 w, ln2 b, up b, down b.
    blk: Vec<[u32; 8]>,
    /// vit_merger: ln1 w, ln1 b, qkv b (stack), out b, ds_ln w, ds_ln b, ds_up b, ds_down b.
    m: [u32; 8],
    /// post_ln w, post_ln b.
    post: [u32; 2],
    /// mm.input_norm w, b, mm.up b, mm.down b.
    mm: [u32; 4],
}

/// The per-tile-geometry index tables (u32, one device buffer + the host copy of `pos`).
struct Geom {
    pw: u32,
    n: u32,
    np: u32,
    nds: u32,
    cells: u32,
    buf: Buffer,
    win: u64,
    inv: u64,
    ds_m: u64,
    ds_p: u64,
    pos: Vec<u32>,
}

/// Byte offsets inside the scratch (`work`) and the host block (`io`).
struct Layout {
    x: u64,
    o: u64,
    c: u64,
    t: u64,
    qkv: u64,
    hr: u64,
    wqkv: u64,
    cat: u64,
    mean: u64,
    work: u64,
    px: u64,
    add: u64,
    emb: u64,
    io: u64,
}

impl Layout {
    fn new(max_patches: u32, max_rows: u32, max_k: u32) -> Layout {
        let np = pad(max_patches) as u64;
        let mut off = 0u64;
        let mut take = |bytes: u64| {
            let at = off;
            off += bytes.next_multiple_of(gpu::ALIGN);
            at
        };
        let x = take(np * W as u64 * 4);
        let o = take(np * W as u64 * 4);
        let c = take(np * max_rows as u64 * 4);
        let t = take(x_bytes(pad(max_patches), max_k));
        let qkv = take(np * 3 * 16 * 80 * 2);
        let hr = take(np * W as u64 * 4);
        let wqkv = take(np * 3 * W as u64 * 4);
        let cat = take(np * W as u64 * 4);
        let mean = take((np / 4) * W as u64 * 4);
        let work = off;
        off = 0;
        let mut take = |bytes: u64| {
            let at = off;
            off += bytes.next_multiple_of(gpu::ALIGN);
            at
        };
        let px = take(np * 196 * 3 * 4);
        let add = take(np * W as u64 * 4);
        let emb = take((np / 16) * PROJ as u64 * 4);
        Layout { x, o, c, t, qkv, hr, wqkv, cat, mean, work, px, add, emb, io: off }
    }
}
fn floats(b: &mut Buffer, off: u64, n: usize) -> &mut [f32] {
    assert!(off + n as u64 * 4 <= b.size && off.is_multiple_of(4));
    let p = b.mapped().expect("mapped buffer");
    unsafe { std::slice::from_raw_parts_mut(p.add(off as usize) as *mut f32, n) }
}

fn as_bytes(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, size_of_val(v)) }
}

pub struct Vit47 {
    cfg: Config47,
    gemm: Gemm,
    k_unfold: Kernel,
    k_add: Kernel,
    k_ln: Kernel,
    k_ln32: Kernel,
    k_ln46: Kernel,
    k_qkv: Kernel,
    k_attn: Kernel,
    k_gelu: Kernel,
    k_gelu_erf: Kernel,
    k_perm: Kernel,
    k_qkv_plain: Kernel,
    k_winattn: Kernel,
    k_dsgather: Kernel,
    mats: Vec<Mat>,
    /// Index of the merger's four matrices (qkv, out, ds_up, ds_down) and of mm's two (up, down).
    merger: usize,
    mm: usize,
    par: Par,
    wbuf: Buffer,
    pbuf: Buffer,
    /// The learned position table (f32 [4900][1152]) and the patch bias, on the host.
    pos_table: Vec<f32>,
    patch_bias: Vec<f32>,
    geoms: HashMap<(u32, u32), Geom>,
    work: Buffer,
    wa: u64,
    io: Buffer,
    lay: Layout,
    max_patches: u32,
}

impl Vit47 {
    /// Loads the tower from the mmproj GGUF for tiles of up to `max_patches` patches.
    pub fn new(gpu: &Gpu, m: &Model, max_patches: u32) -> Result<Vit47> {
        let load::Loaded { cfg, lay, mats, merger, mm, par, wbuf, pbuf, pos_table, patch_bias } =
            load::load(gpu, m, max_patches)?;
        let work = gpu.buffer(Heap::Device, lay.work)?;
        let io = gpu.buffer(Heap::Host, lay.io)?;
        let kt = match std::env::var("VIT47_ATTN_KT").as_deref() {
            Err(_) | Ok("4") => 4,
            Ok("8") => 8,
            Ok(v) => panic!("VIT47_ATTN_KT = {v:?}, expected 4 or 8"),
        };
        let k_unfold = gpu.kernel("vit47_unfold", kernels::VIT47_UNFOLD, 32, &[])?;
        let k_add = gpu.kernel("vit_add", kernels::VIT_ADD, 32, &[])?;
        let k_ln = gpu.kernel("vit_ln", kernels::VIT_LN, 32, &[0])?;
        let k_ln32 = gpu.kernel("vit47_ln32", kernels::VIT47_LN32, 32, &[])?;
        let k_ln46 = gpu.kernel("vit47_ln46", kernels::VIT47_LN46, 32, &[])?;
        let k_qkv = gpu.kernel("vit_qkv", kernels::VIT_QKV, 32, &[1])?; // NOROPE
        let k_attn = gpu.kernel("vit_attn", kernels::VIT_ATTN, 32, &[kt, 0])?;
        let k_gelu = gpu.kernel("vit_gelu", kernels::VIT_GELU, 32, &[0])?;
        let k_gelu_erf = gpu.kernel("vit_gelu", kernels::VIT_GELU, 32, &[1])?;
        let k_perm = gpu.kernel("vit47_perm", kernels::VIT47_PERM, 32, &[])?;
        let k_qkv_plain = gpu.kernel("vit47_qkv_plain", kernels::VIT47_QKV_PLAIN, 32, &[])?;
        let k_winattn = gpu.kernel("vit47_winattn", kernels::VIT47_WINATTN, 32, &[])?;
        let k_dsgather = gpu.kernel("vit47_dsgather", kernels::VIT47_DSGATHER, 32, &[])?;
        Ok(Vit47 {
            cfg,
            gemm: Gemm::new(gpu, false)?,
            k_unfold,
            k_add,
            k_ln,
            k_ln32,
            k_ln46,
            k_qkv,
            k_attn,
            k_gelu,
            k_gelu_erf,
            k_perm,
            k_qkv_plain,
            k_winattn,
            k_dsgather,
            mats,
            merger,
            mm,
            par,
            wbuf,
            pbuf,
            pos_table,
            patch_bias,
            geoms: HashMap::new(),
            work,
            wa: 0,
            io,
            lay,
            max_patches,
        })
    }

    pub fn scratch_bytes(&self) -> u64 {
        self.lay.work
    }

    /// The device bytes held: (weights + parameters, scratch).
    pub fn device_bytes(&self) -> (u64, u64) {
        (self.wbuf.size + self.pbuf.size, self.work.size)
    }

    pub fn destroy(self, gpu: &Gpu) {
        for k in [
            self.k_unfold, self.k_add, self.k_ln, self.k_ln32, self.k_ln46, self.k_qkv,
            self.k_attn, self.k_gelu, self.k_gelu_erf, self.k_perm, self.k_qkv_plain,
            self.k_winattn, self.k_dsgather,
        ] {
            gpu.destroy_kernel(k);
        }
        for g in self.geoms.into_values() {
            gpu.free(g.buf);
        }
        gpu.free(self.wbuf);
        gpu.free(self.pbuf);
        gpu.free(self.work);
        gpu.free(self.io);
        self.gemm.destroy(gpu);
    }

    /// The geometry's index tables on the device (cached per (pw, ph)).
    fn geom(&mut self, gpu: &Gpu, pw: u32, ph: u32) -> Result<()> {
        let key = (pw, ph);
        if self.geoms.contains_key(&key) {
            return Ok(());
        }
        let n = pw * ph;
        let nds = (pw / 2) * (ph / 2);
        let cells = (pw / 4) * (ph / 4);
        let pos: Vec<u32> = minicpmv::positions(ph as usize, pw as usize).into_iter().map(|v| v as u32).collect();
        let win: Vec<u32> = minicpmv::window_idx(pw as usize, ph as usize).into_iter().map(|v| v as u32).collect();
        let inv: Vec<u32> = minicpmv::inv_window_idx(pw as usize, ph as usize).into_iter().map(|v| v as u32).collect();
        let mut ds_m = Vec::new();
        let mut ds_p = Vec::new();
        for (or_, oc) in [(0usize, 0usize), (0, 1), (1, 0), (1, 1)] {
            ds_m.extend(minicpmv::ds_idx(or_, oc, (ph / 2) as usize, (pw / 2) as usize, pw as usize).iter().map(|&v| v as u32));
            ds_p.extend(minicpmv::ds_idx(or_, oc, (ph / 4) as usize, (pw / 4) as usize, (pw / 2) as usize).iter().map(|&v| v as u32));
        }
        assert_eq!(pos.len(), n as usize);
        assert_eq!(win.len(), n as usize);
        assert_eq!(inv.len(), n as usize);
        assert_eq!(ds_m.len(), 4 * nds as usize);
        assert_eq!(ds_p.len(), 4 * cells as usize);
        let (o_win, o_inv, o_dm, o_dp) = (
            n as usize,
            2 * n as usize,
            2 * n as usize + 4 * nds as usize,
            2 * n as usize + 8 * nds as usize,
        );
        let mut data: Vec<u32> = Vec::with_capacity(o_dp + 4 * cells as usize);
        data.extend_from_slice(&pos);
        data.extend_from_slice(&win);
        data.extend_from_slice(&inv);
        data.extend_from_slice(&ds_m);
        data.extend_from_slice(&ds_p);
        let mut st = Staging::new(gpu, 1 << 20)?;
        let buf = gpu.buffer(Heap::Device, data.len() as u64 * 4)?;
        // the tables are u32; as_bytes wants f32, so bitcast the patterns through it
        let bits: Vec<f32> = data.iter().map(|&v| f32::from_bits(v)).collect();
        gpu.upload(&mut st, &buf, 0, as_bytes(&bits))?;
        st.flush(gpu)?;
        st.destroy(gpu);
        self.geoms.insert(
            key,
            Geom { pw, n, np: pad(n), nds, cells, buf, win: o_win as u64 * 4, inv: o_inv as u64 * 4, ds_m: o_dm as u64 * 4, ds_p: o_dp as u64 * 4, pos },
        );
        Ok(())
    }


    /// Geometry + the tile's pixels and the bias/position add rows on the device — the prefix of
    /// both [`Self::encode`] and [`Self::bisect_stage`].
    fn prep(&mut self, gpu: &Gpu, px: &Pixels) -> Result<()> {
        assert_eq!((px.w % self.cfg.align(), px.h % self.cfg.align()), (0, 0), "tile size");
        let (pw, ph) = ((px.w / self.cfg.patch) as u32, (px.h / self.cfg.patch) as u32);
        assert!(pw * ph <= self.max_patches, "tile of {} patches, built for {}", pw * ph, self.max_patches);
        self.geom(gpu, pw, ph)?;
        let g = self.geoms.get(&(pw, ph)).unwrap();
        assert_eq!(px.data.len(), px.w * px.h * 3);
        floats(&mut self.io, self.lay.px, px.data.len()).copy_from_slice(&px.data);
        // the patch bias + the SigLIP position rows, per patch (host side, as the qwen3vl tower)
        let pos = g.pos.clone();
        let (table, bias) = (&self.pos_table, &self.patch_bias);
        floats(&mut self.io, self.lay.add, g.n as usize * W as usize)
            .par_chunks_mut(W as usize)
            .enumerate()
            .for_each(|(t, row)| {
                row.copy_from_slice(bias);
                let p = pos[t] as usize;
                for (o, &r) in row.iter_mut().zip(&table[p * 1152..][..1152]) {
                    *o += r;
                }
            });
        self.wa = self.work.addr;
        Ok(())
    }

    /// Encodes one preprocessed tile: `[cells][2048]` embeddings, row-major over the cell grid.
    pub fn encode(&mut self, gpu: &Gpu, px: &Pixels) -> Result<Vec<f32>> {
        self.prep(gpu, px)?;
        let (pw, ph) = ((px.w / self.cfg.patch) as u32, (px.h / self.cfg.patch) as u32);
        let g = self.geoms.get(&(pw, ph)).unwrap();
        if std::env::var("VIT47_BISECT").is_ok() {
            return self.encode_bisect(gpu, pw, ph);
        }
        let mut r = gpu.record(false)?;
        self.record(&mut r, g);
        let cmds = r.finish()?;
        gpu.run(&cmds)?;
        let cells = (g.n / 16) as usize;
        Ok(floats(&mut self.io, self.lay.emb, cells * PROJ as usize).to_vec())
    }

    /// The tower up to stage `upto` (the [`Self::record_upto`] unit) in its own command buffer,
    /// returning `x` — `[n][1152]` f32, the downsampled token count from the merger on — or the
    /// `[cells][2048]` embeddings at the last stage. The host-side numeric bisection unit: after
    /// block `N` the residual carries the attention output but not the FFN's (that is the pending),
    /// so stage `s`'s `x` is the reference's `ffn_inp` of the matching block.
    pub fn bisect_stage(&mut self, gpu: &Gpu, px: &Pixels, upto: u32) -> Result<Vec<f32>> {
        self.prep(gpu, px)?;
        let (pw, ph) = ((px.w / self.cfg.patch) as u32, (px.h / self.cfg.patch) as u32);
        let last = (self.cfg.layers + 2) as u32;
        assert!(upto <= last, "stage {upto} past the last ({last})");
        {
            let g = self.geoms.get(&(pw, ph)).unwrap();
            let mut r = gpu.record(false)?;
            self.record_upto(&mut r, g, upto);
            let cmds = r.finish()?;
            gpu.run(&cmds)?;
        }
        let g = self.geoms.get(&(pw, ph)).unwrap();
        if upto == last {
            let cells = g.cells as usize;
            Ok(floats(&mut self.io, self.lay.emb, cells * PROJ as usize).to_vec())
        } else {
            let n = if (upto as usize) <= self.cfg.insert_lid + 1 { g.n } else { g.nds };
            let mut xb = vec![0u8; (n * W * 4) as usize];
            gpu.download(&self.work, self.lay.x, &mut xb)?;
            Ok(xb.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
        }
    }
}
