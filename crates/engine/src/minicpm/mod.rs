//! MiniCPM-V 4.7 35B A3B (`qwen35moe`) GPU decode step — the plain-residual sibling of the qwen4exp
//! pipeline (TODO M-series). Same kernels, different wiring: no hyper-connections, no PLE, no sparse
//! attention indexer, no MTP block.
//!
//! One recorded step: host-side embedding dequant (step buffer) → for each of the 40 layers:
//! RMS(attn_norm) → GDN (30 layers, silu z-gate) or dense GQA attention (every 4th) → residual add →
//! RMS(post_attention_norm) → MoE → residual add → final RMS(output_norm) → LM head → sampler.
//!
//! Differences from the qwen4exp path, and how they are covered:
//! - GDN weights are separate (`attn_qkv` 8192, `attn_gate` 4096, `ssm_beta`/`ssm_alpha` 32 each);
//!   the projections write into the fused scratch layouts (`qkvz` = q|k|v|z, `ba` = beta|alpha), so
//!   the conv / delta / gated-norm kernels run unchanged.
//! - The gated norm takes `gate: 1` (silu) instead of qwen4exp's sigmoid.
//! - Attention is dense causal (no indexer): `attn_sparse` with the `DENSE` specialization reads the
//!   contiguous cells 0..pos, `attn_prep` runs only its 18 non-indexer workgroups, `attn_combine`
//!   merges the chunk partials and applies the output gate. Dense cells cap the context at
//!   256 chunks × 64 = 16,384 (TODO M4: hierarchical merge beyond that).
//! - The token embedding (IQ4_XS, 2048 × 248,144) is dequantized on the host into the step buffer —
//!   one row per token, no dedicated kernel.
//!
//! M-RoPE (phase 6): `attn_prep` runs in its `MROPE` specialization and reads the (t, y, x) position of
//! every cell from a host-visible table (`MiniCpmDecoder::set_positions`), the same contract as the
//! qwen4exp path's vision decoder (`decode::vision`). Text-only sequences keep a table of
//! `(cell, cell, cell)` — `rope_table3` with t = y = x is bit for bit the text `rope_table`, so the
//! text path is unchanged.

use crate::attn::{CombineArgs, PrepArgs, SparseArgs};
use crate::gdn::{ConvArgs, ConvWinArgs, DeltaArgs, DeltaWinArgs, GdnKernels, GdnScratch, GdnState, GdnStore, NormArgs};
use crate::matvec::{Batch, MatVec};
use crate::moe::{MoeKernels, MoeScratch, MoeW};
use crate::sample::{SampleOut, SampleParams, Sampler, cand_bytes};
use crate::weights::DeviceWeights;
use gguf::GgmlType;
use gpu::{Args, Buffer, Commands, Gpu, Heap, Kernel, Recorder, Result, kernels};

/// MiniCPM-V 4.7 35B A3B vocabulary (the sampler takes it as a parameter).
pub const N_VOCAB: u32 = 248_144;
/// Layers with full attention: `il % 4 == 3`.
pub const N_LAYER: usize = 40;
/// Dense attention cells per workgroup (the kernel's fixed chunk).
pub const CHUNK: u32 = 64;
/// Maximum context for the dense form: the model's native 262,144 cells. `attn_combine` merges
/// the chunks in tiles of 256, so the chunk count is unbounded; what bounds a context is the
/// arena budget at load (KV ≈ 20 KB/cell for the trunk, ≈ 10 KB/cell for the drafter).
pub const MAX_CTX: u32 = 4096 * CHUNK;

/// Step-buffer byte offsets (word 0 = position, word 1 = token id, as in the qwen4exp decoder).
pub const STEP_PARAMS: u64 = 64;
pub const STEP_OUT: u64 = 384;
pub const STEP_EMB: u64 = 1024;

/// Verify window (phase 4): up to [`WIN_COLS`] columns — the DSpark round verifies `[anchor, p1..p3]`.
/// Same width as the qwen4exp decoder's `MAX_COLS`; every kernel used here already takes the column
/// count (rms / axpy grid y, `attn_prep` grid y, `attn_sparse` DENSE col = grid y >> 1,
/// `attn_combine` grid y, `gdn_conv_win` / `gdn_delta_win` `cols`, MoE `record_cols`, sampler
/// `record_cols`, batched mat-vecs).
pub const WIN_COLS: u32 = 4;
/// Word 2 of the step buffer: columns of the previous window to commit into the recurrent state
/// (gdn.rs `STEP_COMMIT_WORD`; the window kernels read it before their own columns).
pub const WSTEP_COMMIT: u64 = 8;
/// Words 4..4 + WIN_COLS: the window's token ids (the embed rows are dequantised on the host).
pub const WSTEP_TOK: u64 = 16;
/// Per-column sampler parameters and outputs (strides 8-aligned as [`Sampler::record_cols`] wants).
pub const WSTEP_PARAMS: u64 = STEP_EMB + WIN_COLS as u64 * 2048 * 4;
pub const WSTEP_PARAMS_STRIDE: u64 = 512;
pub const WSTEP_OUT: u64 = WSTEP_PARAMS + WIN_COLS as u64 * WSTEP_PARAMS_STRIDE;
pub const WSTEP_OUT_STRIDE: u64 = 1024;
#[cfg(test)]
const STEP_BYTES: u64 = WSTEP_OUT + WIN_COLS as u64 * WSTEP_OUT_STRIDE;

// ---- batched windows (phase 8, item 9): `seq_cap` sequence slots share one step buffer ----
//
// Slot `s` owns the header words and embedding rows at `s * WSTEP_SLOT`; the per-column sampler
// params and outputs form ONE contiguous region after all slots, indexed by the global column — a
// batch round's column `c` is slot `c` (one column per sequence), so a slot's data is where the
// single-sequence window would have put it. With one slot every offset below equals the constant
// above, byte for byte: the single-sequence layout is the batch layout at `seq_cap = 1`.

/// One sequence slot's region: the header words (position, commit, tokens) and the dequantised
/// embedding rows.
pub const WSTEP_SLOT: u64 = WSTEP_PARAMS;
/// The per-column sampler params of a `cap`-slot buffer (contiguous over the global columns).
pub fn wstep_params(cap: u64) -> u64 {
    cap * WSTEP_SLOT
}
/// The per-column sampler outputs of a `cap`-slot buffer.
pub fn wstep_out(cap: u64) -> u64 {
    wstep_params(cap) + WIN_COLS as u64 * WSTEP_PARAMS_STRIDE
}
/// The whole step buffer of a `cap`-slot decoder.
fn step_bytes(cap: u64) -> u64 {
    wstep_out(cap) + WIN_COLS as u64 * WSTEP_OUT_STRIDE
}

/// `y = rms_norm(x) · w` over one 2048-wide row per column.
#[repr(C)]
#[derive(Clone, Copy)]
struct RmsArgs {
    x: u64,
    w: u64,
    y: u64,
    eps: f32,
    pad: u32,
}
unsafe impl Args for RmsArgs {}

/// `res += y`.
#[repr(C)]
#[derive(Clone, Copy)]
struct AxpyArgs {
    res: u64,
    y: u64,
    n: u32,
    pad: u32,
}
unsafe impl Args for AxpyArgs {}

/// One GDN layer's weights (MiniCPM: separate qkv / z / beta / alpha tensors).
#[derive(Clone, Copy, Debug)]
pub struct MiniGdnW {
    pub qkv_ty: GgmlType,
    /// 8192 × 2048 (`attn_qkv` = q | k | v).
    pub qkv: u64,
    pub z_ty: GgmlType,
    /// 4096 × 2048 (`attn_gate` = z).
    pub z: u64,
    pub beta_ty: GgmlType,
    /// 32 × 2048 (`ssm_beta`).
    pub beta: u64,
    pub alpha_ty: GgmlType,
    /// 32 × 2048 (`ssm_alpha`).
    pub alpha: u64,
    /// f32 [4 × 8192].
    pub conv: u64,
    /// f32 [32].
    pub dt_bias: u64,
    /// f32 [32].
    pub a: u64,
    /// f32 [128].
    pub norm: u64,
    pub out_ty: GgmlType,
    /// 2048 × 4096 (`ssm_out`).
    pub out: u64,
}

impl MiniGdnW {
    pub fn from_weights(w: &DeviceWeights, il: usize) -> MiniGdnW {
        // full GGUF tensor names, no suffix games (`ssm_dt.bias` has no `.weight`)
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
        let qkv = get("attn_qkv.weight", &[2048, 8192]);
        let z = get("attn_gate.weight", &[2048, 4096]);
        let beta = get("ssm_beta.weight", &[2048, 32]);
        let alpha = get("ssm_alpha.weight", &[2048, 32]);
        let out = get("ssm_out.weight", &[4096, 2048]);
        MiniGdnW {
            qkv_ty: qkv.ty,
            qkv: qkv.addr,
            z_ty: z.ty,
            z: z.addr,
            beta_ty: beta.ty,
            beta: beta.addr,
            alpha_ty: alpha.ty,
            alpha: alpha.addr,
            conv: f32t("ssm_conv1d.weight", &[4, 8192]),
            dt_bias: f32t("ssm_dt.bias", &[32]),
            a: f32t("ssm_a", &[32]),
            norm: f32t("ssm_norm.weight", &[128]),
            out_ty: out.ty,
            out: out.addr,
        }
    }
}

/// One attention layer's weights (no indexer tensors).
#[derive(Clone, Copy, Debug)]
pub struct MiniAttnW {
    /// 8192 × 2048 (`attn_q`, per head q 256 | gate 256).
    pub q_ty: GgmlType,
    pub q: u64,
    pub k_ty: GgmlType,
    /// 512 × 2048.
    pub k: u64,
    pub v_ty: GgmlType,
    /// 512 × 2048.
    pub v: u64,
    pub out_ty: GgmlType,
    /// 2048 × 4096.
    pub out: u64,
    /// f32 [256], [256].
    pub q_norm: u64,
    pub k_norm: u64,
}

impl MiniAttnW {
    pub fn from_weights(w: &DeviceWeights, il: usize) -> MiniAttnW {
        let get = |s: &str, dims: &[u64]| {
            let t = w
                .get(&format!("blk.{il}.{s}"))
                .unwrap_or_else(|| panic!("blk.{il}.{s}"));
            assert_eq!(t.dims, dims, "blk.{il}.{s}");
            t
        };
        let f32t = |s: &str, n: u64| {
            let t = get(s, &[n]);
            assert_eq!(t.ty, GgmlType::F32, "blk.{il}.{s}");
            t.addr
        };
        let q = get("attn_q.weight", &[2048, 8192]);
        let k = get("attn_k.weight", &[2048, 512]);
        let v = get("attn_v.weight", &[2048, 512]);
        let out = get("attn_output.weight", &[4096, 2048]);
        MiniAttnW {
            q_ty: q.ty,
            q: q.addr,
            k_ty: k.ty,
            k: k.addr,
            v_ty: v.ty,
            v: v.addr,
            out_ty: out.ty,
            out: out.addr,
            q_norm: f32t("attn_q_norm.weight", 256),
            k_norm: f32t("attn_k_norm.weight", 256),
        }
    }
}

enum Mixer {
    Gdn(MiniGdnW),
    Attn(MiniAttnW),
}

struct Layer {
    attn_norm: u64,
    post_norm: u64,
    mixer: Mixer,
    moe: MoeW,
}

/// Scratch of one attention evaluation (device addresses, 16-byte aligned).
struct AttnScratchBuf {
    /// f32[8192] q | gate per head
    qf: u64,
    /// f32[512], f32[512]
    kf: u64,
    vf: u64,
    /// f32[4096] roped queries
    q: u64,
    /// f32[4096] attention output before the gate
    o: u64,
    /// f32[16][nch][258] chunk partials
    part: u64,
}

/// One sequence of a batched window ([`MiniCpmDecoder::record_wbatch_into`]): its columns
/// `c0..c0 + cols` of the shared scratch, on slot `slot`'s state, store, KV planes and step header.
struct WSlot {
    c0: u32,
    cols: u32,
    slot: usize,
}

/// A MiniCPM decode step: token id in, sampled token id out, one recorded command buffer.
pub struct MiniCpmDecoder<'g, 'm> {
    gpu: &'g Gpu,
    model: &'m gguf::Model,
    embd: gguf::TensorInfo,
    mv: MatVec,
    gdn: GdnKernels,
    moe: MoeKernels,
    sampler: Sampler,
    prep: Kernel,
    dense: Kernel,
    combine: Kernel,
    rms: Kernel,
    axpy: Kernel,
    layers: Vec<Layer>,
    head_ty: GgmlType,
    head: u64,
    output_norm: u64,
    eps: f32,
    rope_scale: f32,
    pub ctx: u32,
    nch: u32,
    timed: bool,
    // buffers
    arena: gpu::Arena,
    step: Buffer,
    /// M-RoPE positions, u32 [cell][4] = (t, y, x, –), host-visible (TODO V6 contract, as in the
    /// qwen4exp decoder's `mpos`); `attn_prep` in its `MROPE` form reads it. Text sequences keep
    /// `(cell, cell, cell)` — bit for bit the text rope.
    mpos: Buffer,
    states: u64,
    kv: u64,
    gdn_s: GdnScratch,
    moe_s: MoeScratch,
    attn_s: AttnScratchBuf,
    xn: u64,
    pn: u64,
    hn: u64,
    mix: u64,
    ffn: u64,
    res: u64,
    logits: u64,
    cand: u64,
    snap: u64,
    /// DSpark feature taps: the inputs of layers 4/12/20/28/36 (5 × 2048 f32), written every step
    feat: u64,
    snap_trace: bool,
    cmd: Option<Commands<'g>>,
    // ---- verify window (phase 4) ----
    /// Recorded windows, indexed by `cols - 1` (1..=[`WIN_COLS`]).
    cmd_win: [Option<Commands<'g>>; WIN_COLS as usize],
    /// The lazy commit of the last window's accepted columns (recorded on first use).
    cmd_flush: Option<Commands<'g>>,
    /// Columns of the last window that became part of the sequence ([`MiniCpmDecoder::accept`]);
    /// the next window (or [`MiniCpmDecoder::flush`]) commits them into the GDN states.
    commit: u32,
    /// Columns of the last window whose acceptance is still open ([`MiniCpmDecoder::accept`]).
    awaiting: u32,
    /// Per GDN layer: the last window's conv inputs / conv outputs / beta-alpha logits
    /// ([`GdnStore`]), for the lazy commit. Strided by sequence: `stores[s * n_gdn + i]` is slot
    /// `s`'s layer `i` (slot-major, so slot 0's states, stores and KV stay the contiguous single-
    /// sequence blocks the prefix cache snapshots).
    stores: Vec<GdnStore>,
    /// Sequence slots of a batched window ([`MiniCpmDecoder::wbatch`]); 1 = the single-sequence
    /// decoder the prefix cache and the spec loop use.
    seq_cap: u32,
    /// Recorded batched windows, keyed by their slot list: a round's slots are the active
    /// sequences' slots, which shrink as sequences retire, so the pattern is part of the
    /// recording (at most 2^[`WIN_COLS`] patterns, recorded lazily).
    cmd_wbatch: Vec<(Vec<usize>, Commands<'g>)>,
    /// Recorded per-slot commit-only passes of [`MiniCpmDecoder::flush_batch`], indexed by the
    /// slot count (lazy).
    cmd_bflush: [Option<Commands<'g>>; WIN_COLS as usize],
    /// [cols][2048] per-token buffers of the window
    wres: u64,
    wxn: u64,
    wpn: u64,
    whn: u64,
    wmix: u64,
    wffn: u64,
    /// [cols][12288 | 64 | 8192 | 4096 | 4096] GDN scratch (the fused qkv|z layout of qwen4exp)
    wgdn: GdnScratch,
    /// [cols] copies of the attention scratch; `part` is [cols][16][nch][258]
    wattn: AttnScratchBuf,
    /// [cols] copies of the MoE scratch (`sgate`: one float per column, all fit in its 16 bytes)
    wmoe: MoeScratch,
    /// [cols][5][2048] DSpark feature taps of the window's columns
    wtaps: u64,
    wlogits: u64,
    wcand: u64,
    /// window parity bisection: `[layer][xn|mix|res|ffn][cols][2048]` f32
    wsnap: u64,
}


mod batch;
mod cache;
mod load;
mod record;
mod step;
#[cfg(test)]
mod tests;
mod wgraph;

pub use batch::WBatchStep;
