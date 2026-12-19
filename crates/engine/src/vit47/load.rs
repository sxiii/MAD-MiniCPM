//! Loading the tower: the mmproj GGUF tensors become one f16 tile block (the use-order matrix
//! list `mats`), the small f32 parameters one buffer (`par`), and the layout is computed from the
//! widest rows and K. `Vit47::new` only builds the kernels and the buffers around this.

use super::{KP, W, FF, PROJ, Layout, Mat, Par, as_bytes};
use crate::gemm::pad;
use crate::vit::weights::f32_to_f16;
use gguf::{GgmlType, Model, TensorInfo};
use gpu::{Buffer, Gpu, Heap, Result, Staging};
use rayon::prelude::*;
use vision::minicpmv::Config47;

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

/// What [`load`] uploads: everything `Vit47::new` copies into the tower struct.
pub(super) struct Loaded {
    pub(super) cfg: Config47,
    pub(super) lay: Layout,
    pub(super) mats: Vec<Mat>,
    pub(super) merger: usize,
    pub(super) mm: usize,
    pub(super) par: Par,
    pub(super) wbuf: Buffer,
    pub(super) pbuf: Buffer,
    pub(super) pos_table: Vec<f32>,
    pub(super) patch_bias: Vec<f32>,
}

pub(super) fn load(gpu: &Gpu, m: &Model, max_patches: u32) -> Result<Loaded> {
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
        Ok(Loaded {
            cfg,
            lay,
            mats,
            merger,
            mm,
            par,
            wbuf,
            pbuf,
            pos_table,
            patch_bias,
        })
    }
