//! Gated delta-net layer, decode (one token) (TODO 4.7, `research/01` §5).
//!
//! qkvz = W_qkv_gate x  (12288: q 2048 | k 2048 | v 4096 | z 4096);  ba = W_beta_alpha x  (32 | 32)
//! conv:  4-tap causal conv over [3-token window | qkv], SiLU, L2 norm of each 128-wide q/k head
//! delta: per value head j (key head j % 16), state S_j in place:
//!        decay = exp(softplus(alpha + dt_bias) · a), beta = sigmoid(beta logit),
//!        S = decay S;  d = (v − S·k) beta;  S += k d;  o = S·q / sqrt(128)
//! out:   y = rms_norm(o_j) · gamma · sigmoid(z);  result = W_out y
//!
//! v0 is unfused: 6 dispatches (2 mat-vecs, conv, delta, gated norm, mat-vec), 4 barriers.

use crate::matvec::MatVec;
use crate::weights::DeviceWeights;
use gguf::GgmlType;
use gpu::{Args, Gpu, Kernel, Recorder, Result, kernels};

mod record;
pub use record::*;

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct ConvArgs {
    pub(crate) qkv: u64,
    pub(crate) w: u64,
    pub(crate) win: u64,
    pub(crate) out: u64,
    pub(crate) eps: f32,
    pub(crate) pad: u32,
}
unsafe impl Args for ConvArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct DeltaArgs {
    pub(crate) s: u64,
    pub(crate) qkv: u64,
    pub(crate) ba: u64,
    pub(crate) dt_bias: u64,
    pub(crate) a: u64,
    pub(crate) o: u64,
}
unsafe impl Args for DeltaArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct NormArgs {
    pub(crate) o: u64,
    pub(crate) z: u64,
    pub(crate) gamma: u64,
    pub(crate) y: u64,
    pub(crate) eps: f32,
    pub(crate) zs: u32,
    /// 0: sigmoid(z) (qwen4exp), 1: silu(z) (qwen35moe / MiniCPM-V 4.7).
    pub(crate) gate: u32,
    pub(crate) pad2: u32,
    pub(crate) qkv: u64,
    pub(crate) ba: u64,
    pub(crate) st_qkv: u64,
    pub(crate) st_ba: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct ConvWinArgs {
    pub(crate) step: u64,
    pub(crate) qkv: u64,
    pub(crate) w: u64,
    pub(crate) win: u64,
    pub(crate) out: u64,
    pub(crate) store: u64,
    pub(crate) eps: f32,
    pub(crate) cols: u32,
    pub(crate) stride: u32,
    pub(crate) pad: u32,
}
unsafe impl Args for ConvWinArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct DeltaWinArgs {
    pub(crate) s: u64,
    pub(crate) step: u64,
    pub(crate) qkv: u64,
    pub(crate) ba: u64,
    pub(crate) st_qkv: u64,
    pub(crate) st_ba: u64,
    pub(crate) dt_bias: u64,
    pub(crate) a: u64,
    pub(crate) o: u64,
    pub(crate) cols: u32,
    pub(crate) pad: u32,
}
unsafe impl Args for DeltaWinArgs {}

/// Per-layer inputs of the last verify window (TODO 6.4), kept so that the next window can commit the
/// accepted prefix into the state: raw conv inputs f32[cols][8192], conv outputs q | k | v
/// f32[cols][8192], beta / alpha logits f32[cols][64]. `cols` is the engine's verify-window width.
#[derive(Clone, Copy, Debug)]
pub struct GdnStore {
    pub raw: u64,
    pub qkv: u64,
    pub ba: u64,
}

impl GdnStore {
    /// The store of a `cols`-wide verify window.
    pub fn bytes(cols: u64) -> [u64; 3] {
        [cols * 8192 * 4, cols * 8192 * 4, cols * 64 * 4]
    }
    /// The qwen4 engine's 4-column window ([`crate::decode::MAX_COLS`]).
    pub const BYTES: [u64; 3] = [4 * 8192 * 4, 4 * 8192 * 4, 4 * 64 * 4];
}

/// Step-buffer word that holds the number of columns of the previous window to commit.
pub const STEP_COMMIT_WORD: u64 = 2;
unsafe impl Args for NormArgs {}

/// Device addresses and types of one GDN layer's weights.
#[derive(Clone, Copy, Debug)]
pub struct GdnW {
    pub qkvz_ty: GgmlType,
    /// 12288 × 2048 (`attn_qkv_gate`).
    pub qkvz: u64,
    pub ba_ty: GgmlType,
    /// 64 × 2048 (`ssm_beta_alpha`).
    pub ba: u64,
    /// f32 [4 × 8192].
    pub conv: u64,
    /// f32 [32].
    pub dt_bias: u64,
    /// f32 [32] (= −exp(A_log)).
    pub a: u64,
    /// f32 [128].
    pub norm: u64,
    pub out_ty: GgmlType,
    /// 2048 × 4096 (`ssm_out`).
    pub out: u64,
    /// The `ssm_out` adapter matrix, if the loaded LoRA has one.
    pub out_lora: Option<crate::lora::LoraMat>,
}

impl GdnW {
    pub fn from_weights(w: &DeviceWeights, il: usize) -> GdnW {
        let get = |s: &str, dims: &[u64]| {
            let t = w
                .get(&format!("blk.{il}.{s}"))
                .unwrap_or_else(|| panic!("blk.{il}.{s}"));
            assert_eq!(t.dims, dims, "blk.{il}.{s}");
            t
        };
        let f32t = |s: &str, dims: &[u64]| {
            let t = get(s, dims);
            assert_eq!(t.ty, GgmlType::F32, "blk.{il}.{s}");
            t.addr
        };
        let qkvz = get("attn_qkv_gate.weight", &[2048, 12288]);
        let ba = get("ssm_beta_alpha.weight", &[2048, 64]);
        let out = get("ssm_out.weight", &[4096, 2048]);
        GdnW {
            qkvz_ty: qkvz.ty,
            qkvz: qkvz.addr,
            ba_ty: ba.ty,
            ba: ba.addr,
            conv: f32t("ssm_conv1d.weight", &[4, 8192]),
            dt_bias: f32t("ssm_dt.bias", &[32]),
            a: f32t("ssm_a", &[32]),
            norm: f32t("ssm_norm.weight", &[128]),
            out_ty: out.ty,
            out: out.addr,
            out_lora: crate::lora::dense(w, &format!("blk.{il}.ssm_out.weight"), 4096, 2048),
        }
    }
}

/// Recurrent state of one GDN layer: `S` (f32 [32 × 128 × 128], `S[i + 128 r + 16384 j] = S_j[i][r]`)
/// followed by the conv window (f32 [3 × 8192], time-major, oldest first). Zero = empty sequence.
pub struct GdnState;

impl GdnState {
    pub const S_FLOATS: u64 = 32 * 128 * 128;
    pub const WIN_FLOATS: u64 = 3 * 8192;
    pub const BYTES: u64 = (Self::S_FLOATS + Self::WIN_FLOATS) * 4;
    /// Address of the conv window inside a state block at `base`.
    pub fn win(base: u64) -> u64 {
        base + Self::S_FLOATS * 4
    }
}

/// Scratch for one GDN evaluation (device addresses, 16-byte aligned).
#[derive(Clone, Copy, Debug)]
pub struct GdnScratch {
    /// f32[12288] q | k | v | z projections
    pub qkvz: u64,
    /// f32[64]
    pub ba: u64,
    /// f32[8192] conv output: normed q | normed k | v
    pub qkv: u64,
    /// f32[4096] delta-rule output
    pub o: u64,
    /// f32[4096] gated norm output
    pub y: u64,
}

impl GdnScratch {
    pub const BYTES: [u64; 5] = [12288 * 4, 64 * 4, 8192 * 4, 4096 * 4, 4096 * 4];
}
