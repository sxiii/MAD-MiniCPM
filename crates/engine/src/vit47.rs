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

use crate::gemm::{Gemm, pad, w_bytes, x_bytes};
use crate::vit::weights::f32_to_f16;
use gguf::{GgmlType, Model, TensorInfo};
use gpu::{Args, Buffer, Gpu, Heap, Kernel, Result, Staging, kernels};
use rayon::prelude::*;
use std::collections::HashMap;
use vision::minicpmv::{self, Config47};
use vision::prep::Pixels;

pub const W: u32 = 1152;
pub const FF: u32 = 4304;
pub const PROJ: u32 = 2048;
/// The patch-14 im2col K (588 pixels) padded to whole groups of 16; the weight columns 588..592
/// are zero, so the padded product equals the true one.
pub const KP: u32 = 592;
const KG: u32 = KP / 16;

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

/// The `rows × k` matrix built from `row(r0, n) -> Vec<f32>` (n rows of k) as f16 tiles.
fn fill(out: &mut [u8], rows: usize, k: usize, row: impl Fn(usize, usize) -> Vec<f32> + Sync) {
    let tile = crate::gemm::TILE as usize;
    out.par_chunks_mut(tile * k * 2)
        .enumerate()
        .for_each(|(g, o)| {
            let n = tile.min(rows.saturating_sub(g * tile));
            let w = row(g * tile, n);
            o.fill(0);
            for r in 0..n {
                for kb in 0..k / 16 {
                    for i in 0..16 {
                        let h = f32_to_f16(w[r * k + kb * 16 + i]);
                        o[((kb * tile + r) * 16 + i) * 2..][..2].copy_from_slice(&h.to_le_bytes());
                    }
                }
            }
        });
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

fn tensor(m: &Model, name: &str) -> TensorInfo {
    m.tensor(name).cloned().unwrap_or_else(|| panic!("mmproj: missing {name}"))
}

fn vec_of(m: &Model, name: &str) -> Vec<f32> {
    let t = tensor(m, name);
    quant::dequantize_rows(m, &t, 0, t.n_rows())
}

fn put(par: &mut Par, m: &Model, name: &str) -> u32 {
    let v = vec_of(m, name);
    let at = par.data.len() as u32;
    par.data.extend(v);
    par.data.resize(par.data.len().next_multiple_of(16), 0.0);
    at
}

/// A q | k | v bias stack (the fused GEMM's [3456] output order).
fn put_qkv(par: &mut Par, m: &Model, base: &str) -> u32 {
    let at = par.data.len() as u32;
    for n in ["attn_q.bias", "attn_k.bias", "attn_v.bias"] {
        par.data.extend(vec_of(m, &format!("{base}{n}")));
    }
    par.data.resize(par.data.len().next_multiple_of(16), 0.0);
    at
}

impl Vit47 {
    /// Loads the tower from the mmproj GGUF for tiles of up to `max_patches` patches.
    pub fn new(gpu: &Gpu, m: &Model, max_patches: u32) -> Result<Vit47> {
        let cfg = Config47::from_gguf(m).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(
            (cfg.patch, cfg.width, cfg.ff, cfg.layers, cfg.heads, cfg.head_dim, cfg.insert_lid),
            (14, 1152, 4304, 27, 16, 72, 6),
            "SoViT-1152 as graphed"
        );
        let layers = cfg.layers;
        // the downsample / final-merger FFN widths come from the tensors
        let ds_up = tensor(m, "v.vit_merger.ds_ffn_up.weight");
        let (ru, rk) = (ds_up.n_rows() as u32, ds_up.row_len() as u32);
        let mm_up = tensor(m, "mm.up.weight");
        let (rm, mk) = (mm_up.n_rows() as u32, mm_up.row_len() as u32);
        assert_eq!((rk, mk), (4608, 4608), "the 4608-wide LN feeds the FFNs");
        assert_eq!(ru % 16, 0, "ds_ffn_up rows {ru}");
        assert_eq!(rm % 16, 0, "mm.up rows {rm}");

        let patch_t = tensor(m, "v.patch_embd.weight");
        let (prows, pk) = match patch_t.dims.len() {
            4 => {
                assert_eq!(&patch_t.dims[..], &[14, 14, 3, 1152][..], "patch kernel layout");
                (1152u32, 588u32)
            }
            _ => (patch_t.n_rows() as u32, patch_t.row_len() as u32),
        };
        assert_eq!((prows, pk), (1152, 588), "patch embedding");

        // the matrix list in use order: patch, 27 × (qkv, out, up, down), merger, mm
        let mut plan: Vec<(String, u32, u32)> = vec![("v.patch_embd.weight".into(), W, KP)];
        for il in 0..layers {
            let b = format!("v.blk.{il}");
            plan.push((format!("{b}.attn_qkv"), 3 * W, W));
            plan.push((format!("{b}.attn_out.weight"), W, W));
            plan.push((format!("{b}.ffn_up.weight"), FF, W));
            plan.push((format!("{b}.ffn_down.weight"), W, FF));
        }
        let mg = "v.vit_merger";
        plan.push((format!("{mg}.attn_qkv"), 3 * W, W));
        plan.push((format!("{mg}.attn_out.weight"), W, W));
        plan.push((format!("{mg}.ds_ffn_up.weight"), ru, 4608));
        plan.push((format!("{mg}.ds_ffn_down.weight"), W, ru));
        plan.push(("mm.up.weight".into(), rm, 4608));
        plan.push(("mm.down.weight".into(), PROJ, rm));
        let merger = 1 + 4 * layers;
        let mm = merger + 4;

        let mut mats = Vec::new();
        let mut off = 0u64;
        for (_, rows, k) in &plan {
            let mat = Mat { off, rows: *rows, k: *k };
            off += mat.bytes().next_multiple_of(gpu::ALIGN);
            mats.push(mat);
        }
        let bytes = off;
        let max_rows = mats.iter().map(|m| pad(m.rows)).max().unwrap();
        // the activation tiles hold the widest K of any GEMM — the merger's ds FFN is 17216-wide,
        // far beyond the 4608 the LN/gather rows are
        let max_k = mats.iter().map(|m| m.k).max().unwrap();
        let lay = Layout::new(max_patches, max_rows, max_k);

        // build the tiles
        let mut host = vec![0u8; bytes as usize];
        let deq = |name: &str| {
            let t = tensor(m, name);
            assert!(
                matches!(t.ty, GgmlType::BF16 | GgmlType::F32 | GgmlType::F16),
                "{name}: {}",
                t.ty
            );
            quant::dequantize_rows(m, &t, 0, t.n_rows())
        };
        for ((name, rows, k), mat) in plan.iter().zip(&mats) {
            let dst = &mut host[mat.off as usize..][..mat.bytes() as usize];
            let (rows, k) = (*rows as usize, *k as usize);
            if name.ends_with("attn_qkv") {
                let base = name.trim_end_matches("attn_qkv");
                let parts: Vec<Vec<f32>> = ["attn_q.weight", "attn_k.weight", "attn_v.weight"]
                    .iter()
                    .map(|n| deq(&format!("{base}{n}")))
                    .collect();
                for p in &parts {
                    assert_eq!(p.len(), rows * k / 3, "{base}");
                }
                // the fused GEMM wants the block stack [q rows; k rows; v rows]: fused row R is
                // part R / (rows/3), row R % (rows/3) — the order vit_qkv / vit47_qkv_plain read
                fill(dst, rows, k, |r0, n| {
                    let pr = rows / 3;
                    let mut o = vec![0f32; n * k];
                    for r in 0..n {
                        let fr = r0 + r;
                        let (pi, rj) = (fr / pr, fr % pr);
                        o[r * k..(r + 1) * k]
                            .copy_from_slice(&parts[pi][rj * k..(rj + 1) * k]);
                    }
                    o
                });
            } else if name == "v.patch_embd.weight" {
                let w = deq(name);
                assert_eq!(w.len(), 1152 * 588);
                fill(dst, rows, k, |r0, n| {
                    let mut o = vec![0f32; n * k];
                    for r in 0..n {
                        o[r * k..r * k + 588].copy_from_slice(&w[(r0 + r) * 588..(r0 + r + 1) * 588]);
                    }
                    o
                });
            } else {
                let w = deq(name);
                assert_eq!(w.len(), rows * k, "{name}");
                fill(dst, rows, k, |r0, n| w[r0 * k..(r0 + n) * k].to_vec());
            }
        }
        let mut st = Staging::new(gpu, 64 << 20)?;
        let wbuf = gpu.buffer(Heap::Device, bytes)?;
        gpu.upload(&mut st, &wbuf, 0, &host)?;

        // the f32 parameters
        let mut par = Par { data: Vec::new(), blk: Vec::new(), m: [0; 8], post: [0; 2], mm: [0; 4] };
        for il in 0..layers {
            let b = format!("v.blk.{il}");
            let row = [
                put(&mut par, m, &format!("{b}.ln1.weight")),
                put(&mut par, m, &format!("{b}.ln1.bias")),
                put_qkv(&mut par, m, &format!("{b}.")),
                put(&mut par, m, &format!("{b}.attn_out.bias")),
                put(&mut par, m, &format!("{b}.ln2.weight")),
                put(&mut par, m, &format!("{b}.ln2.bias")),
                put(&mut par, m, &format!("{b}.ffn_up.bias")),
                put(&mut par, m, &format!("{b}.ffn_down.bias")),
            ];
            par.blk.push(row);
        }
        par.m = [
            put(&mut par, m, &format!("{mg}.ln1.weight")),
            put(&mut par, m, &format!("{mg}.ln1.bias")),
            put_qkv(&mut par, m, &format!("{mg}.")),
            put(&mut par, m, &format!("{mg}.attn_out.bias")),
            put(&mut par, m, &format!("{mg}.ds_ln.weight")),
            put(&mut par, m, &format!("{mg}.ds_ln.bias")),
            put(&mut par, m, &format!("{mg}.ds_ffn_up.bias")),
            put(&mut par, m, &format!("{mg}.ds_ffn_down.bias")),
        ];
        par.post = [
            put(&mut par, m, "v.post_ln.weight"),
            put(&mut par, m, "v.post_ln.bias"),
        ];
        par.mm = [
            put(&mut par, m, "mm.input_norm.weight"),
            put(&mut par, m, "mm.input_norm.bias"),
            put(&mut par, m, "mm.up.bias"),
            put(&mut par, m, "mm.down.bias"),
        ];
        let pbuf = gpu.buffer(Heap::Device, par.data.len() as u64 * 4)?;
        gpu.upload(&mut st, &pbuf, 0, as_bytes(&par.data))?;
        st.flush(gpu)?;
        st.destroy(gpu);

        let pos_table = vec_of(m, "v.position_embd.weight");
        let patch_bias = vec_of(m, "v.patch_embd.bias");
        assert_eq!(pos_table.len(), 4900 * 1152);
        assert_eq!(patch_bias.len(), 1152);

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
    fn record(&self, r: &mut gpu::Recorder<'_>, g: &Geom) {
        self.record_upto(r, g, u32::MAX);
    }

    /// The tile up to stage `upto` — the bisection unit of [`Self::encode_bisect`]: stage 0 is
    /// the patch embedding, `1..=insert_lid` the blocks before the merger, `insert_lid + 2` the
    /// merger, the next `layers − insert_lid − 1` the blocks after it, and the last stage the
    /// final merger. `u32::MAX` records everything.
    fn record_upto(&self, r: &mut gpu::Recorder<'_>, g: &Geom, upto: u32) {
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
    fn encode_bisect(&mut self, gpu: &Gpu, pw: u32, ph: u32) -> Result<Vec<f32>> {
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
