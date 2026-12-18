//! The tower's weights as the GEMM wants them: f16 tiles `[row tile of 64][K / 16][row][16]` built on the
//! host from the BF16 / F32 tensors, and the small f32 parameters (biases, LayerNorm weights) in one block.
//!
//! BF16 → f16 is exact for every value whose exponent an f16 holds (BF16 has 8 significant bits, f16 11);
//! `Tiles::build` counts the values outside that range instead of assuming there are none.

use gguf::{GgmlType, Model, TensorInfo};
use rayon::prelude::*;

/// f32 → f16, round to nearest even (IEEE), overflow to infinity.
pub fn f32_to_f16(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let man = b & 0x007f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if man != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = man | 0x0080_0000;
        let shift = (14 - e) as u32;
        let (q, rem, half) = (m >> shift, m & ((1 << shift) - 1), 1u32 << (shift - 1));
        let up = rem > half || (rem == half && q & 1 == 1);
        return sign | (q + up as u32) as u16;
    }
    let (q, rem) = (man >> 13, man & 0x1fff);
    let up = rem > 0x1000 || (rem == 0x1000 && q & 1 == 1);
    // a carry out of the mantissa moves into the exponent, which is what the sum does
    sign | (((e as u32) << 10 | q) + up as u32) as u16
}

/// One matrix inside the tile block.
#[derive(Debug, Clone, Copy)]
pub struct Mat {
    /// Byte offset of its tiles.
    pub off: u64,
    pub rows: u32,
    pub k: u32,
}

impl Mat {
    pub fn bytes(&self) -> u64 {
        crate::gemm::w_bytes(self.rows, self.k)
    }
}

/// Name of the frame-pair patch embedding in [`Tiles::names`] (not a tensor of the file).
const PAIR: &str = "v.patch_embd.weight (frame pair)";

/// Matrices in the order the tower uses them: patch, then per block qkv, out, up, down, then mm.0, mm.2;
/// behind them the patch embedding of a frame pair ([`Tiles::pair`]).
pub struct Tiles {
    pub mats: Vec<Mat>,
    /// Index of the patch embedding for two different frames (TODO AV5): `[W0 | W1]`, the two temporal
    /// slices side by side, K = 1536. Matrix 0 is their sum, for one frame.
    pub pair: usize,
    pub bytes: u64,
    /// Values that are not exact in f16: (rounded into the subnormal range or to zero, overflowed).
    pub inexact: (u64, u64),
}

fn rows_f32(m: &Model, t: &TensorInfo, r0: usize, n: usize) -> Vec<f32> {
    quant::dequantize_rows(m, t, r0 as u64, n as u64)
}

/// The `rows × k` matrix `row(r)` (f32) as tiles into `out` (`w_bytes(rows, k)` bytes, zero padded rows).
fn fill(
    out: &mut [u8],
    rows: usize,
    k: usize,
    row: impl Fn(usize, usize) -> Vec<f32> + Sync,
) -> (u64, u64) {
    let tile = crate::gemm::TILE as usize;
    out.par_chunks_mut(tile * k * 2)
        .enumerate()
        .map(|(g, o)| {
            let (mut sub, mut over) = (0u64, 0u64);
            let n = tile.min(rows.saturating_sub(g * tile));
            let w = row(g * tile, n);
            o.fill(0);
            for r in 0..n {
                for kb in 0..k / 16 {
                    for i in 0..16 {
                        let v = w[r * k + kb * 16 + i];
                        let h = f32_to_f16(v);
                        sub += (v != 0.0 && h & 0x7c00 == 0) as u64;
                        over += (v.is_finite() && h & 0x7fff == 0x7c00) as u64;
                        o[((kb * tile + r) * 16 + i) * 2..][..2].copy_from_slice(&h.to_le_bytes());
                    }
                }
            }
            (sub, over)
        })
        .reduce(|| (0, 0), |a, b| (a.0 + b.0, a.1 + b.1))
}

impl Tiles {
    /// Names of the matrices in tower order; the patch embedding is the sum of its two temporal slices.
    fn names(layers: usize) -> Vec<String> {
        let mut v = vec!["v.patch_embd.weight".to_string()];
        for il in 0..layers {
            for n in ["attn_qkv", "attn_out", "ffn_up", "ffn_down"] {
                v.push(format!("v.blk.{il}.{n}.weight"));
            }
        }
        v.extend(["mm.0.weight".to_string(), "mm.2.weight".to_string()]);
        v.push(PAIR.to_string());
        v
    }

    /// Offsets and sizes without the data.
    pub fn plan(m: &Model, layers: usize) -> Tiles {
        let mut mats = Vec::new();
        let mut off = 0u64;
        for name in Self::names(layers) {
            let t = m
                .tensor(if name == PAIR {
                    "v.patch_embd.weight"
                } else {
                    &name
                })
                .unwrap_or_else(|| panic!("mmproj: missing {name}"));
            // the patch kernel is [16][16][3][1152]: 768 columns per output channel
            let (rows, k) = match t.dims.len() {
                4 => (t.dims[3] as u32, (t.dims[0] * t.dims[1] * t.dims[2]) as u32),
                _ => (t.n_rows() as u32, t.row_len() as u32),
            };
            let k = if name == PAIR { 2 * k } else { k };
            let mat = Mat { off, rows, k };
            off += mat.bytes().next_multiple_of(gpu::ALIGN);
            mats.push(mat);
        }
        Tiles {
            pair: mats.len() - 1,
            mats,
            bytes: off,
            inexact: (0, 0),
        }
    }

    /// Writes every matrix's tiles into `out` (`plan().bytes` long).
    pub fn build(m: &Model, layers: usize, out: &mut [u8]) -> Tiles {
        let mut t = Self::plan(m, layers);
        assert_eq!(out.len() as u64, t.bytes);
        for (name, mat) in Self::names(layers).iter().zip(&t.mats) {
            let ti = m
                .tensor(if name == PAIR {
                    "v.patch_embd.weight"
                } else {
                    name
                })
                .unwrap();
            assert!(
                matches!(ti.ty, GgmlType::BF16 | GgmlType::F32),
                "{name}: {}",
                ti.ty
            );
            let (rows, k) = (mat.rows as usize, mat.k as usize);
            let dst = &mut out[mat.off as usize..][..mat.bytes() as usize];
            let (sub, over) = if name == PAIR {
                let t1 = m
                    .tensor("v.patch_embd.weight.1")
                    .expect("second temporal slice");
                // a row = the first slice's 768 columns, then the second slice's
                let per = k / 32;
                fill(dst, rows, k, |r0, n| {
                    let a = rows_f32(m, ti, r0 * per, n * per);
                    let b = rows_f32(m, t1, r0 * per, n * per);
                    let half = k / 2;
                    let mut w = vec![0f32; n * k];
                    for r in 0..n {
                        w[r * k..][..half].copy_from_slice(&a[r * half..][..half]);
                        w[r * k + half..][..half].copy_from_slice(&b[r * half..][..half]);
                    }
                    w
                })
            } else if name == "v.patch_embd.weight" {
                let t1 = m
                    .tensor("v.patch_embd.weight.1")
                    .expect("second temporal slice");
                // rows of the 4-D tensor are 16 wide: 48 of them per output channel
                let per = k / 16;
                fill(dst, rows, k, |r0, n| {
                    let mut a = rows_f32(m, ti, r0 * per, n * per);
                    let b = rows_f32(m, t1, r0 * per, n * per);
                    a.iter_mut().zip(&b).for_each(|(x, y)| *x += y);
                    a
                })
            } else {
                fill(dst, rows, k, |r0, n| rows_f32(m, ti, r0, n))
            };
            t.inexact.0 += sub;
            t.inexact.1 += over;
        }
        t
    }
}

/// The small f32 parameters in one block; offsets in floats.
pub struct Params {
    pub data: Vec<f32>,
    /// Per block: ln1 w, ln1 b, qkv b, out b, ln2 w, ln2 b, up b, down b.
    pub blk: Vec<[u32; 8]>,
    pub post_w: u32,
    pub post_b: u32,
    pub mm0_b: u32,
    pub mm2_b: u32,
}

impl Params {
    pub fn build(m: &Model, layers: usize) -> Params {
        let mut data = Vec::new();
        let mut put = |name: &str| -> u32 {
            let t = m
                .tensor(name)
                .unwrap_or_else(|| panic!("mmproj: missing {name}"));
            let off = data.len() as u32;
            data.extend(rows_f32(m, t, 0, t.n_rows() as usize));
            // keep every vector 64-byte aligned
            data.resize(data.len().next_multiple_of(16), 0.0);
            off
        };
        let blk = (0..layers)
            .map(|il| {
                let b = format!("v.blk.{il}");
                [
                    "ln1.weight",
                    "ln1.bias",
                    "attn_qkv.bias",
                    "attn_out.bias",
                    "ln2.weight",
                    "ln2.bias",
                    "ffn_up.bias",
                    "ffn_down.bias",
                ]
                .map(|n| put(&format!("{b}.{n}")))
            })
            .collect();
        let (post_w, post_b) = (put("v.post_ln.weight"), put("v.post_ln.bias"));
        let (mm0_b, mm2_b) = (put("mm.0.bias"), put("mm.2.bias"));
        Params {
            data,
            blk,
            post_w,
            post_b,
            mm0_b,
            mm2_b,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_rounding() {
        assert_eq!(f32_to_f16(1.0), 0x3c00);
        assert_eq!(f32_to_f16(-2.0), 0xc000);
        assert_eq!(f32_to_f16(65504.0), 0x7bff);
        assert_eq!(f32_to_f16(7e4), 0x7c00);
        assert_eq!(f32_to_f16(0.0), 0);
        // ties to even: 1 + 2^-11 is halfway between 0x3c00 and 0x3c01
        assert_eq!(f32_to_f16(1.0 + 1.0 / 2048.0), 0x3c00);
        assert_eq!(f32_to_f16(1.0 + 3.0 / 2048.0), 0x3c02);
        // the carry out of the mantissa
        assert_eq!(f32_to_f16(2.0 - 1.0 / 8192.0), 0x4000);
        // subnormals: 2^-24 is the smallest, half of it rounds to zero (even)
        assert_eq!(f32_to_f16(2f32.powi(-24)), 1);
        assert_eq!(f32_to_f16(2f32.powi(-25)), 0);
        assert_eq!(f32_to_f16(1.5 * 2f32.powi(-24)), 2);
        for i in 0..=0xffffu16 {
            if i & 0x7c00 != 0x7c00 {
                assert_eq!(f32_to_f16(quant::f16_to_f32(i)), i);
            }
        }
    }
}
