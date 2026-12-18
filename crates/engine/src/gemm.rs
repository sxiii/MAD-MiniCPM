//! Prefill GEMM (TODO 7.2): `C[n] = W · x[n]` for a chunk of tokens on the cooperative-matrix (WMMA) path.
//!
//! Number format: weights and activations enter as **f16** (round to nearest even), products accumulate in
//! f32. That differs from the decode path (f32 activations, exact weights), so everything built on this
//! is gated by the comparison against the step path (TODO 7.5), never assumed equal.
//!
//! Three kernels:
//! - `dq_*.comp` (`inc/dq.glsl`): rows of a quantised matrix → f16 tiles `[row tile of 64][K / 16][row][16]`
//!   in a scratch buffer, once per call (bit-identical to the CPU dequantisers before the rounding);
//! - `pack16.comp`: f32 token-major activations → f16 tiles `[token tile of 64][K / 16][token][16]`;
//! - `gemm_f16.comp`: one wave per (64 rows, 64 tokens), 4 × 4 accumulators, sequential operand streams.
//!
//! Measured on the GDN qkvz shape (12288 × 2048, 512 tokens, 12.9 G MAC): 0.52 ms = 24 TMAC/s with tiled
//! operands; 0.9–1.7 ms with row-major operands (`--test gemm`).

use gguf::GgmlType;
use gpu::{Args, Gpu, Kernel, Recorder, Result, kernels};
mod mul;

/// Rows per weight tile and tokens per activation tile.
pub const TILE: u32 = 64;
/// Waves per GEMM workgroup (each wave = one token tile).
const WAVES: u32 = 8;

/// Low-part products retained in a split FP16 matrix product.
#[repr(u32)]
#[derive(Clone, Copy)]
pub(crate) enum Correction {
    Both = 1,
    Weight = 2,
    Activation = 3,
}

impl Correction {
    pub(crate) fn from_env(key: &str) -> Self {
        match std::env::var(key).as_deref() {
            Err(_) | Ok("both") => Self::Both,
            Ok("weight") => Self::Weight,
            Ok("activation") => Self::Activation,
            Ok(value) => panic!("{key} = {value:?}, expected both, weight or activation"),
        }
    }

    pub(crate) fn specialization(self, split: bool) -> u32 {
        if split { self as u32 } else { 0 }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DqArgs {
    w: u64,
    dst: u64,
    row_bytes: u32,
    rows: u32,
    rows_pad: u32,
    kg: u32,
    r: u32,
    split: u32,
}
unsafe impl Args for DqArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct PackArgs {
    x: u64,
    dst: u64,
    stride: u32,
    n: u32,
    n_pad: u32,
    kg: u32,
    lo: u64,
}
unsafe impl Args for PackArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct MulArgs {
    a: u64,
    b: u64,
    c: u64,
    m: u32,
    n: u32,
    k: u32,
    c_stride: u32,
    a_lo: u64,
    b_lo: u64,
    kseg: u32,
    c_seg: u32,
}
unsafe impl Args for MulArgs {}

/// Rows (or tokens) padded to whole tiles.
pub fn pad(n: u32) -> u32 {
    n.next_multiple_of(TILE)
}

/// Bytes of the decoded f16 tiles of a `rows × k` matrix.
pub fn w_bytes(rows: u32, k: u32) -> u64 {
    pad(rows) as u64 * k as u64 * 2
}

/// Bytes of the f16 tiles of `n` tokens of `k` activations.
pub fn x_bytes(n: u32, k: u32) -> u64 {
    pad(n) as u64 * k as u64 * 2
}

/// Generic wave tile (TM, TN) in units of 16 rows / tokens for a padded `m × n` product: the largest tile that
/// still leaves enough waves to fill the GPU (rule from `--test gemm`, see TODO 7.2).
pub fn wave_tile(m: u32, n: u32, split: bool) -> (u32, u32) {
    let waves = |t: u32| (m / (16 * t)) as u64 * (n / (16 * t)) as u64;
    if waves(4) >= 512 {
        // split operands double the accumulators: 4 × 4 would not fit the registers
        if split { (2, 4) } else { (4, 4) }
    } else if waves(2) >= 512 {
        (2, 2)
    } else {
        (1, 1)
    }
}

/// Form of the product kernel (`gemm_f16.comp`, todo/2026-12-09-prefill.md F15). Every form gives the
/// same bits; the default is the form before F15.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Form {
    /// Waves of a workgroup along the rows: 0 or 1 = all eight along the tokens (a block of 64 rows ×
    /// 512 tokens at 4 × 4 tiles), 2 = 128 × 256, 4 = 256 × 128, 8 = 512 × 64.
    pub wm: u32,
    /// Grid x counts the row blocks instead of the token blocks.
    pub xrows: bool,
    /// k-steps per straight block with the next step's operands loaded ahead of the products; 0 = a
    /// loop of one step. Used for single-f16 products whose K range is a multiple of it.
    pub ahead: u32,
}

impl Form {
    /// `PF_GEMM_WM` (1, 2, 4, 8), `PF_GEMM_XROWS` (0, 1), `PF_GEMM_AHEAD` (0, 2, 4, 8, 16).
    pub fn from_env() -> Form {
        let get = |key: &str, allowed: &[u32]| {
            std::env::var(key).map_or(0, |v| match v.parse() {
                Ok(n) if allowed.contains(&n) => n,
                _ => panic!("{key} = {v}, expected one of {allowed:?}"),
            })
        };
        Form {
            wm: get("PF_GEMM_WM", &[1, 2, 4, 8]),
            xrows: get("PF_GEMM_XROWS", &[0, 1]) == 1,
            ahead: get("PF_GEMM_AHEAD", &[0, 2, 4, 8, 16]),
        }
    }
}

#[derive(PartialEq, Eq)]
struct MulVariant {
    tm: u32,
    tn: u32,
    correction: u32,
    wm: u32,
    xrows: bool,
    ahead: u32,
}

pub struct Gemm {
    dq: Vec<(GgmlType, Kernel)>,
    pack: Kernel,
    /// Product kernels by wave tile and correction mode, created on first use.
    mul: std::cell::RefCell<Vec<(MulVariant, Kernel)>>,
    r9700: bool,
    /// Experiments: force this wave tile.
    pub tile_override: std::cell::Cell<Option<(u32, u32)>>,
    /// Split operands (`inc/f16split.glsl`): hi + lo / 4096 for weights and activations, 3 products.
    pub split: bool,
    pub(crate) correction: std::cell::Cell<Correction>,
    /// Experiments (TODO F18): the next products of a split GEMM keep the hi parts only — one product
    /// on 11-bit operands, i.e. single f16 for that product while the others stay split.
    pub(crate) hi_only: std::cell::Cell<bool>,
    /// Form of the product kernel for the products recorded from here on.
    pub form: std::cell::Cell<Form>,
}

impl Gemm {
    /// `split`: operands in two f16 parts (about 22 bits) instead of one (11 bits); 3× the products.
    pub fn new(gpu: &Gpu, split: bool) -> Result<Gemm> {
        let dq = vec![
            (
                GgmlType::F32,
                gpu.kernel("dq_f32", kernels::DQ_F32, 32, &[])?,
            ),
            (
                GgmlType::BF16,
                gpu.kernel("dq_bf16", kernels::DQ_BF16, 32, &[])?,
            ),
            (
                GgmlType::Q8_0,
                gpu.kernel("dq_q8_0", kernels::DQ_Q8_0, 32, &[])?,
            ),
            (
                GgmlType::Q4_K,
                gpu.kernel("dq_q4_k", kernels::DQ_Q4_K, 32, &[])?,
            ),
            (
                GgmlType::Q5_K,
                gpu.kernel("dq_q5_k", kernels::DQ_Q5_K, 32, &[])?,
            ),
            (
                GgmlType::Q6_K,
                gpu.kernel("dq_q6_k", kernels::DQ_Q6_K, 32, &[])?,
            ),
            (
                GgmlType::IQ4_XS,
                gpu.kernel("dq_iq4_xs", kernels::DQ_IQ4_XS, 32, &[])?,
            ),
        ];
        Ok(Gemm {
            dq,
            pack: gpu.kernel("pack16", kernels::PACK16, 32, &[])?,
            mul: std::cell::RefCell::new(Vec::new()),
            r9700: mul::is_r9700(&gpu.name),
            tile_override: std::cell::Cell::new(None),
            split,
            correction: std::cell::Cell::new(Correction::Both),
            hi_only: std::cell::Cell::new(false),
            form: std::cell::Cell::new(Form::default()),
        })
    }

    /// Bytes of weight scratch a `rows × k` matrix needs (hi tiles, then lo tiles if split).
    pub fn w_scratch(&self, rows: u32, k: u32) -> u64 {
        w_bytes(rows, k) * if self.split { 2 } else { 1 }
    }

    /// Decodes rows `[0, rows)` of the matrix at `w` (row length `k`) into f16 tiles at `dst`
    /// ([`Gemm::w_scratch`]; padding rows are zeroed).
    pub fn record_decode(
        &self,
        r: &mut Recorder<'_>,
        ty: GgmlType,
        w: u64,
        k: u32,
        rows: u32,
        dst: u64,
    ) {
        assert_eq!(k % 256, 0, "K must be a multiple of 256");
        assert_eq!(dst % 16, 0);
        let kern = &self
            .dq
            .iter()
            .find(|e| e.0 == ty)
            .unwrap_or_else(|| panic!("gemm: type {ty} not supported"))
            .1;
        let kg = k / 16;
        let rows_pad = pad(rows);
        r.dispatch(
            kern,
            [(rows_pad as u64 * kg as u64).div_ceil(256) as u32, 1, 1],
            &DqArgs {
                w,
                dst,
                row_bytes: ty.row_bytes(k as u64) as u32,
                rows,
                rows_pad,
                kg,
                r: TILE,
                split: self.split as u32,
            },
        );
    }

    /// Packs `n` tokens of f32 activations (`x`, `stride` floats apart, the first `k` of each) into f16
    /// tiles at `dst` ([`x_bytes`]) and, if split, their lo parts at `dst_lo` (same size).
    #[allow(clippy::too_many_arguments)]
    pub fn record_pack(
        &self,
        r: &mut Recorder<'_>,
        x: u64,
        stride: u32,
        k: u32,
        n: u32,
        dst: u64,
        dst_lo: u64,
    ) {
        self.record_pack_as(r, x, stride, k, n, dst, dst_lo, self.split);
    }

    /// [`Gemm::record_pack`] with the lo parts written or not by `split`, whatever this GEMM's own form
    /// (for a consumer other than [`Gemm::record_mul`]).
    #[allow(clippy::too_many_arguments)]
    pub fn record_pack_as(
        &self,
        r: &mut Recorder<'_>,
        x: u64,
        stride: u32,
        k: u32,
        n: u32,
        dst: u64,
        dst_lo: u64,
        split: bool,
    ) {
        assert!(!split || dst_lo != 0, "split GEMM needs the lo tiles");
        assert_eq!(k % 16, 0);
        assert_eq!((x % 16, stride % 4, dst % 16), (0, 0, 0));
        let kg = k / 16;
        let n_pad = pad(n);
        r.dispatch(
            &self.pack,
            [(n_pad as u64 * kg as u64).div_ceil(256) as u32, 1, 1],
            &PackArgs {
                x,
                dst,
                stride,
                n,
                n_pad,
                kg,
                lo: if split { dst_lo } else { 0 },
            },
        );
    }

    pub fn destroy(self, gpu: &Gpu) {
        for (_, k) in self.dq {
            gpu.destroy_kernel(k);
        }
        gpu.destroy_kernel(self.pack);
        for (_, k) in self.mul.into_inner() {
            gpu.destroy_kernel(k);
        }
    }
}
