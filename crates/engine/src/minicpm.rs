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
/// Maximum context for the dense form: `attn_combine` merges at most 256 chunks.
pub const MAX_CTX: u32 = 256 * CHUNK;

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
const STEP_BYTES: u64 = WSTEP_OUT + WIN_COLS as u64 * WSTEP_OUT_STRIDE;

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
    /// ([`GdnStore`]), for the lazy commit.
    stores: Vec<GdnStore>,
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

impl<'g, 'm> MiniCpmDecoder<'g, 'm> {
    /// Allocates state / KV / scratch for `ctx` cells (≤ [`MAX_CTX`]) and records the step.
    #[allow(clippy::too_many_arguments)]
    pub fn new(gpu: &'g Gpu, w: &DeviceWeights, model: &'m gguf::Model, ctx: u32, eps: f32, rope_base: f32, timed: bool) -> Result<MiniCpmDecoder<'g, 'm>> {
        assert!(ctx >= 1 && ctx <= MAX_CTX, "ctx {ctx} beyond the dense cap {MAX_CTX}");
        let nch = ctx.div_ceil(CHUNK);
        let embd = model.tensor("token_embd.weight").expect("token_embd.weight").clone();
        assert_eq!(embd.dims, vec![2048, N_VOCAB as u64]);
        let head_t = w.get("output.weight").expect("output.weight");
        assert_eq!(head_t.dims, vec![2048, N_VOCAB as u64]);
        let head = head_t;

        let mut layers = Vec::with_capacity(N_LAYER);
        for il in 0..N_LAYER {
            layers.push(Layer {
                attn_norm: f32w(w, il, "attn_norm"),
                post_norm: f32w(w, il, "post_attention_norm"),
                mixer: if il % 4 == 3 {
                    Mixer::Attn(MiniAttnW::from_weights(w, il))
                } else {
                    Mixer::Gdn(MiniGdnW::from_weights(w, il))
                },
                moe: MoeW::from_weights(w, &format!("blk.{il}")),
            });
        }
        let output_norm = {
            let t = w.get("output_norm.weight").expect("output_norm.weight");
            assert_eq!(t.dims, vec![2048]);
            assert_eq!(t.ty, GgmlType::F32);
            t.addr
        };

        // memory plan
        let n_gdn = (N_LAYER as u64) / 4 * 3; // 30
        let n_attn = (N_LAYER as u64) / 4; // 10
        let states_b = n_gdn * GdnState::BYTES;
        let kv_b = n_attn * ctx as u64 * 2 * 2 * 256 * 2; // f16 [cell][2][256] per plane
        let part_b = 16 * nch as u64 * 258 * 4;
        let scratch_b = GdnScratch::BYTES.iter().sum::<u64>()
            + MoeScratch::BYTES.iter().sum::<u64>()
            + 8192 * 4
            + 512 * 4
            + 512 * 4
            + 4096 * 4
            + 4096 * 4
            + part_b
            + 5 * 2048 * 4
            + N_VOCAB as u64 * 4
            + cand_bytes(N_VOCAB);
        // per-layer intermediates for parity bisection: [layer][xn|mix|res|ffn][2048] f32
        let snap_b = N_LAYER as u64 * 4 * 2048 * 4;
        let feat_b = 5 * 2048 * 4;
        // window parity bisection: [layer][slot][cols][2048]
        let wsnap_b = N_LAYER as u64 * 4 * WIN_COLS as u64 * 2048 * 4;
        // verify window (phase 4): per-column copies of every scratch, the GDN commit stores and the taps
        let cw = WIN_COLS as u64;
        let moe_col_b = MoeScratch::BYTES.iter().sum::<u64>() - 16; // sgate: one float per column, shared
        let win_b = cw
            * (GdnScratch::BYTES.iter().sum::<u64>() // wgdn
                + 6 * 2048 * 4 // wres wxn wpn whn wmix wffn
                + (8192 + 512 + 512 + 4096 + 4096) * 4 + 16 * nch as u64 * 258 * 4 // wattn (part included)
                + moe_col_b // wmoe
                + 5 * 2048 * 4 // wtaps
                + N_VOCAB as u64 * 4 // wlogits
                + cand_bytes(N_VOCAB)) // wcand
            + (n_gdn * GdnStore::BYTES.iter().sum::<u64>()); // commit stores
        // slack for the arena's 256-byte alignment padding of the ~35 small allocations
        const SLACK: u64 = 8 << 20;
        gpu.check_budget(Heap::Device, states_b + kv_b + scratch_b + snap_b + feat_b + win_b + wsnap_b + SLACK, 1 << 30)?;
        let mut arena = gpu.arena(Heap::Device, states_b + kv_b + scratch_b + snap_b + feat_b + win_b + wsnap_b + SLACK)?;
        let mut a = |sz: u64| arena.alloc(sz).map(|s| s.addr);

        let states = a(states_b)?;
        let kv = a(kv_b)?;
        let gdn_s = GdnScratch {
            qkvz: a(GdnScratch::BYTES[0])?,
            ba: a(GdnScratch::BYTES[1])?,
            qkv: a(GdnScratch::BYTES[2])?,
            o: a(GdnScratch::BYTES[3])?,
            y: a(GdnScratch::BYTES[4])?,
        };
        let moe_s = MoeScratch {
            logits: a(MoeScratch::BYTES[0])?,
            ids: a(MoeScratch::BYTES[1])?,
            wts: a(MoeScratch::BYTES[2])?,
            g: a(MoeScratch::BYTES[3])?,
            u: a(MoeScratch::BYTES[4])?,
            h: a(MoeScratch::BYTES[5])?,
            ys: a(MoeScratch::BYTES[6])?,
            sg: a(MoeScratch::BYTES[7])?,
            su: a(MoeScratch::BYTES[8])?,
            sh: a(MoeScratch::BYTES[9])?,
            sy: a(MoeScratch::BYTES[10])?,
            sgate: a(MoeScratch::BYTES[11])?,
        };
        let attn_s = AttnScratchBuf {
            qf: a(8192 * 4)?,
            kf: a(512 * 4)?,
            vf: a(512 * 4)?,
            q: a(4096 * 4)?,
            o: a(4096 * 4)?,
            part: a(part_b)?,
        };
        let xn = a(2048 * 4)?;
        let pn = a(2048 * 4)?;
        let hn = a(2048 * 4)?;
        let mix = a(2048 * 4)?;
        let ffn = a(2048 * 4)?;
        let res = a(2048 * 4)?;
        let logits = a(N_VOCAB as u64 * 4)?;
        let cand = a(cand_bytes(N_VOCAB))?;
        let snap = a(snap_b)?;
        let feat = a(feat_b)?;
        let wsnap = a(wsnap_b)?;

        // verify window scratch (phase 4)
        let sgate = a(MoeScratch::BYTES[11])?; // 4 floats fit in the 16 bytes
        let mut wcol = |sz: u64| a(cw * sz);
        let wres = wcol(2048 * 4)?;
        let wxn = wcol(2048 * 4)?;
        let wpn = wcol(2048 * 4)?;
        let whn = wcol(2048 * 4)?;
        let wmix = wcol(2048 * 4)?;
        let wffn = wcol(2048 * 4)?;
        let wgdn = GdnScratch {
            qkvz: wcol(GdnScratch::BYTES[0])?,
            ba: wcol(GdnScratch::BYTES[1])?,
            qkv: wcol(GdnScratch::BYTES[2])?,
            o: wcol(GdnScratch::BYTES[3])?,
            y: wcol(GdnScratch::BYTES[4])?,
        };
        let wattn = AttnScratchBuf {
            qf: wcol(8192 * 4)?,
            kf: wcol(512 * 4)?,
            vf: wcol(512 * 4)?,
            q: wcol(4096 * 4)?,
            o: wcol(4096 * 4)?,
            part: wcol(16 * nch as u64 * 258 * 4)?,
        };
        let wmoe = MoeScratch {
            logits: wcol(MoeScratch::BYTES[0])?,
            ids: wcol(MoeScratch::BYTES[1])?,
            wts: wcol(MoeScratch::BYTES[2])?,
            g: wcol(MoeScratch::BYTES[3])?,
            u: wcol(MoeScratch::BYTES[4])?,
            h: wcol(MoeScratch::BYTES[5])?,
            ys: wcol(MoeScratch::BYTES[6])?,
            sg: wcol(MoeScratch::BYTES[7])?,
            su: wcol(MoeScratch::BYTES[8])?,
            sh: wcol(MoeScratch::BYTES[9])?,
            sy: wcol(MoeScratch::BYTES[10])?,
            sgate, // 4 floats fit in the 16 bytes
        };
        let wtaps = wcol(5 * 2048 * 4)?;
        let wlogits = wcol(N_VOCAB as u64 * 4)?;
        let wcand = wcol(cand_bytes(N_VOCAB))?;
        let mut stores = Vec::with_capacity(n_gdn as usize);
        for _ in 0..n_gdn {
            let st = GdnStore {
                raw: a(GdnStore::BYTES[0])?,
                qkv: a(GdnStore::BYTES[1])?,
                ba: a(GdnStore::BYTES[2])?,
            };
            stores.push(st);
        }

        // Zero the recurrent states and the KV cells at construction: Vulkan device memory is
        // undefined, and a decoder that steps without a first reset() would otherwise start from
        // garbage (the spec bench hit exactly that: the first sample came back u32::MAX).
        {
            let (states, kv, buf) = (states, kv, &arena.buffer);
            let n_gdn = (N_LAYER as u64) / 4 * 3;
            let kv_b = (N_LAYER as u64) / 4 * ctx as u64 * 2 * 2 * 256 * 2;
            gpu.once(|r| {
                r.fill(buf, states - buf.addr, n_gdn * GdnState::BYTES, 0);
                r.fill(buf, kv - buf.addr, kv_b, 0);
            })?;
        }

        let step = gpu.buffer(Heap::Bar, STEP_BYTES)?;
        let rope_scale = (rope_base as f64).powf(-2.0 / 64.0) as f32;

        // M-RoPE table (phase 6): one (t, y, x, –) per cell, host-visible. Text identity first — the
        // MROPE specialization of `attn_prep` reads it for every sequence, image cells overwrite their
        // rows through `set_positions` before they are decoded.
        let mut mpos = gpu.buffer(Heap::Bar, ctx as u64 * 16)?;
        Self::fill_identity(&mut mpos, ctx);

        let d = MiniCpmDecoder {
            gpu,
            model,
            embd,
            mv: MatVec::new(gpu)?,
            gdn: GdnKernels::new(gpu)?,
            moe: MoeKernels::new(gpu)?,
            sampler: Sampler::new(gpu)?,
            // KVQ8 = 0, HOT = 0, MROPE = 1: the position of a cell comes from the `mpos` table
            prep: gpu.kernel("attn_prep", kernels::ATTN_PREP, 32, &[0, 0, 1])?,
            dense: gpu.kernel("attn_sparse_dense", kernels::ATTN_SPARSE, 32, &[0, 0, 0, 0, 1])?,
            combine: gpu.kernel("attn_combine", kernels::ATTN_COMBINE, 32, &[])?,
            rms: gpu.kernel("rms", kernels::RMS, 32, &[])?,
            axpy: gpu.kernel("axpy", kernels::AXPY, 32, &[])?,
            layers,
            head_ty: head.ty,
            head: head.addr,
            output_norm,
            eps,
            rope_scale,
            ctx,
            nch,
            timed,
            arena,
            step,
            mpos,
            states,
            kv,
            gdn_s,
            moe_s,
            attn_s,
            xn,
            pn,
            hn,
            mix,
            ffn,
            res,
            logits,
            cand,
            snap,
            feat,
            wsnap,
            snap_trace: false,
            cmd: None,
            cmd_win: Default::default(),
            cmd_flush: None,
            commit: 0,
            awaiting: 0,
            stores,
            wres,
            wxn,
            wpn,
            whn,
            wmix,
            wffn,
            wgdn,
            wattn,
            wmoe,
            wtaps,
            wlogits,
            wcand,
        };
        Ok(d)
    }

    fn base(&self) -> u64 {
        self.arena.buffer.addr
    }

    /// Zeroes the recurrent and KV state (an empty sequence) and records the step. The M-RoPE
    /// table goes back to the text identity: a fresh sequence starts as text.
    pub fn reset(&mut self) -> Result<()> {
        let n_gdn = (N_LAYER as u64) / 4 * 3;
        let kv_b = (N_LAYER as u64) / 4 * self.ctx as u64 * 2 * 2 * 256 * 2;
        let (states, kv, buf) = (self.states, self.kv, &self.arena.buffer);
        self.gpu.once(|r| {
            r.fill(buf, states - buf.addr, n_gdn * GdnState::BYTES, 0);
            r.fill(buf, kv - buf.addr, kv_b, 0);
        })?;
        // SAFETY: the GPU is idle between the decoder's calls
        Self::fill_identity(&mut self.mpos, self.ctx);
        self.cmd = None;
        self.commit = 0;
        self.awaiting = 0;
        self.record()
    }

    /// Fills the M-RoPE table with the text identity `(cell, cell, cell, –)` per cell.
    fn fill_identity(mpos: &mut Buffer, ctx: u32) {
        // SAFETY: the caller holds the only access (construction or between steps)
        for (cell, w) in unsafe { mpos.bytes_mut() }.chunks_exact_mut(16).enumerate() {
            for a in 0..4 {
                w[4 * a..4 * a + 4].copy_from_slice(&(cell as u32).to_le_bytes());
            }
        }
        assert_eq!(ctx as usize * 16, mpos.size as usize);
    }

    fn record(&mut self) -> Result<()> {
        let mut r = self.gpu.record(self.timed)?;
        self.record_into(&mut r)?;
        self.cmd = Some(r.finish()?);
        Ok(())
    }

    /// The recorded command buffer (for re-use across steps).
    pub fn cmd(&self) -> Option<&Commands<'g>> {
        self.cmd.as_ref()
    }

    /// Sets the M-RoPE positions of the cells from `cell0` on: `pos` for the first `pos.len()` of
    /// them, and every later cell as text continuing at position `next`. Call it before those cells
    /// are decoded (an image's cells carry (t, y, x), text keeps (p, p, p) — which the table already
    /// holds). Cells before `cell0` keep what they had. Mirrors the qwen4exp decoder's
    /// [`crate::decode::Decoder::set_positions`]; no block-alignment requirement here (no indexer).
    pub fn set_positions(&mut self, cell0: u32, pos: &[[u32; 3]], next: u32) {
        let ctx = self.ctx;
        let end = cell0 + pos.len() as u32;
        assert!(end <= ctx && next <= end, "positions beyond the context");
        // SAFETY: the GPU is idle between the decoder's calls
        let b = unsafe { self.mpos.bytes_mut() };
        let mut put = |cell: u32, p: [u32; 3]| {
            for (a, v) in p.iter().enumerate() {
                b[cell as usize * 16 + 4 * a..][..4].copy_from_slice(&v.to_le_bytes());
            }
        };
        for (i, &p) in pos.iter().enumerate() {
            put(cell0 + i as u32, p);
        }
        // the tail continues as text at `next`; refilled unconditionally (≤ ctx cells, once per
        // call) so an earlier call's delta can never linger
        let delta = end - next;
        for cell in end..ctx {
            put(cell, [cell - delta; 3]);
        }
    }

    fn record_into(&self, r: &mut Recorder<'g>) -> Result<()> {
        let step = self.step.addr;
        let (res, xn, pn, hn, mix, ffn) = (self.res, self.xn, self.pn, self.hn, self.mix, self.ffn);
        let rms = |r: &mut Recorder<'_>, x: u64, w: u64, y: u64, eps: f32| {
            r.dispatch(&self.rms, [1, 1, 1], &RmsArgs { x, w, y, eps, pad: 0 });
            r.barrier();
        };
        let axpy = |r: &mut Recorder<'_>, y: u64| {
            r.dispatch(&self.axpy, [8, 1, 1], &AxpyArgs { res, y, n: 2048, pad: 0 });
            r.barrier();
        };
        // il == 0 reads the host-written embedding from the step buffer
        let mut x = step + STEP_EMB;
        let mut gdn_i = 0usize;
        let mut attn_i = 0usize;
        // parity bisection: copy per-layer intermediates to the snapshot region when enabled
        let snapb = &self.arena.buffer;
        let base = self.base();
        let snap = |r: &mut Recorder<'_>, src: u64, il: usize, slot: usize| {
            if self.snap_trace {
                let dst = self.snap + (il * 4 + slot) as u64 * 2048 * 4;
                r.copy(snapb, src - base, snapb, dst - base, 2048 * 4);
                r.barrier();
            }
        };
        // the residual stream starts from the embedding: the axpy always accumulates into `res`,
        // so seed it with the embedding row first (otherwise layer 0 adds y to uninitialized memory)
        r.copy(&self.step, STEP_EMB, &self.arena.buffer, res - self.base(), 2048 * 4);
        r.barrier();
        for (il, l) in self.layers.iter().enumerate() {
            rms(r, x, l.attn_norm, xn, self.eps);
            snap(r, xn, il, 0);
            match &l.mixer {
                Mixer::Gdn(g) => {
                    let state = self.states + gdn_i as u64 * GdnState::BYTES;
                    gdn_i += 1;
                    self.record_gdn(r, g, &self.gdn_s, state, xn, mix)?;
                    r.barrier();
                }
                Mixer::Attn(a) => {
                    let kc = self.kv + attn_i as u64 * self.ctx as u64 * 2 * 2 * 256 * 2;
                    attn_i += 1;
                    self.record_attn(r, a, &self.attn_s, kc, step, xn, mix)?;
                    r.barrier();
                }
            }
            snap(r, mix, il, 1);
            axpy(r, mix);
            snap(r, res, il, 2);
            rms(r, res, l.post_norm, pn, self.eps);
            self.moe.record(r, &self.mv, &l.moe, &self.moe_s, pn, ffn);
            r.barrier();
            snap(r, ffn, il, 3);
            axpy(r, ffn);
            // DSpark feature tap: after layers 3/11/19/27/35, `res` is the input of layer 4/12/20/28/36
            if let Some(t) = il.checked_sub(3).filter(|d| d % 8 == 0).map(|d| d / 8) {
                r.copy(
                    &self.arena.buffer,
                    res - self.base(),
                    &self.arena.buffer,
                    self.feat + t as u64 * 2048 * 4 - self.base(),
                    2048 * 4,
                );
                r.barrier();
            }
            x = res;
        }
        rms(r, res, self.output_norm, hn, self.eps);
        self.mv
            .record(r, self.head_ty, self.head, 2048, N_VOCAB, hn, self.logits);
        r.barrier();
        self.sampler
            .record(r, self.logits, N_VOCAB, self.cand, step + STEP_PARAMS, step + STEP_OUT, false);
        Ok(())
    }

    /// One GDN layer: the four projections write the fused scratch layouts (`qkvz` = q|k|v|z at
    /// 8192, `ba` = beta|alpha at 32), then the shared conv / delta / silu-gated-norm / out kernels.
    fn record_gdn(
        &self,
        r: &mut Recorder<'g>,
        w: &MiniGdnW,
        s: &GdnScratch,
        state: u64,
        x: u64,
        out: u64,
    ) -> Result<()> {
        assert_eq!(state % 16, 0);
        let mv = &self.mv;
        mv.record(r, w.qkv_ty, w.qkv, 2048, 8192, x, s.qkvz);
        mv.record(r, w.z_ty, w.z, 2048, 4096, x, s.qkvz + 8192 * 4);
        r.relabel("gdn_qkvz");
        mv.record(r, w.beta_ty, w.beta, 2048, 32, x, s.ba);
        mv.record(r, w.alpha_ty, w.alpha, 2048, 32, x, s.ba + 32 * 4);
        r.relabel("gdn_ba");
        r.barrier();
        r.dispatch(
            &self.gdn.conv,
            [64, 1, 1],
            &ConvArgs {
                qkv: s.qkvz,
                w: w.conv,
                win: GdnState::win(state),
                out: s.qkv,
                eps: self.eps,
                pad: 0,
            },
        );
        r.barrier();
        r.dispatch(
            &self.gdn.delta,
            [4, 32, 1],
            &DeltaArgs {
                s: state,
                qkv: s.qkv,
                ba: s.ba,
                dt_bias: w.dt_bias,
                a: w.a,
                o: s.o,
            },
        );
        r.barrier();
        r.dispatch(
            &self.gdn.norm,
            [32, 1, 1],
            &NormArgs {
                o: s.o,
                z: s.qkvz + 8192 * 4,
                gamma: w.norm,
                y: s.y,
                eps: self.eps,
                zs: 0,
                gate: 1, // silu (qwen35moe), not qwen4exp's sigmoid
                pad2: 0,
                qkv: 0,
                ba: 0,
                st_qkv: 0,
                st_ba: 0,
            },
        );
        r.barrier();
        mv.record(r, w.out_ty, w.out, 4096, 2048, s.y, out);
        r.relabel("gdn_out");
        Ok(())
    }

    /// One full-attention layer: projections, prep (18 workgroups, no indexer), dense causal
    /// attention over the contiguous cells, chunk merge with the output gate, output projection.
    #[allow(clippy::too_many_arguments)]
    fn record_attn(
        &self,
        r: &mut Recorder<'g>,
        w: &MiniAttnW,
        s: &AttnScratchBuf,
        kv: u64,
        step: u64,
        x: u64,
        out: u64,
    ) -> Result<()> {
        let mv = &self.mv;
        let kc = kv;
        let vc = kv + self.ctx as u64 * 2 * 256 * 2;
        mv.record(r, w.q_ty, w.q, 2048, 8192, x, s.qf);
        mv.record(r, w.k_ty, w.k, 2048, 512, x, s.kf);
        mv.record(r, w.v_ty, w.v, 2048, 512, x, s.vf);
        r.relabel("attn_proj");
        r.barrier();
        r.dispatch(
            &self.prep,
            [18, 1, 1], // q heads 0..15, kv heads 16..17; the indexer workgroups never run
            &PrepArgs {
                step,
                qf: s.qf,
                kf: s.kf,
                vf: s.vf,
                ikf: 0,
                iqf: 0,
                qn: w.q_norm,
                kn: w.k_norm,
                iqn: 0,
                ikn: 0,
                q: s.q,
                iq: 0,
                kc,
                vc,
                ring: 0,
                pooled: 0,
                eps: self.eps,
                rope_scale: self.rope_scale,
                mpos: self.mpos.addr,
            },
        );
        r.barrier();
        r.dispatch(
            &self.dense,
            [self.nch, 2, 1],
            &SparseArgs {
                step,
                sel: 0,
                nsel: 0,
                q: s.q,
                kc,
                vc,
                part: s.part,
                scale: 1.0 / 16.0, // 1 / sqrt(head_dim 256)
                chunk: CHUNK,
                sel_stride: 0,
                ring_end: 0,
                kh: 0,
                vh: 0,
                smap: 0,
                sk: 0,
                sv: 0,
            },
        );
        r.relabel("attn_dense");
        r.barrier();
        r.dispatch(
            &self.combine,
            [16, 1, 1],
            &CombineArgs {
                part: s.part,
                qf: s.qf,
                o: s.o,
                nch: self.nch,
                pad: 0,
            },
        );
        r.barrier();
        mv.record(r, w.out_ty, w.out, 4096, 2048, s.o, out);
        r.relabel("attn_out");
        Ok(())
    }

    /// Decodes token `tok` at position `pos`, samples the next one, returns the sampler output.
    pub fn step(&mut self, tok: u32, pos: u32, p: &SampleParams) -> Result<SampleOut> {
        // host-side embedding row into the step buffer
        let row = quant::dequantize_rows(&self.model, &self.embd, tok as u64, 1);
        self.run_step(&row, tok, pos, p)
    }

    /// Decodes one cell whose embedding row comes from outside (phase 6): an image canvas cell feeds
    /// the tower's row instead of the lookup. `row` is 2048 f32; `tok` only lands in the step
    /// buffer's word 1 (nothing reads it here — the row is authoritative), `pos` is the cell index
    /// the caches advance by (the rope position comes from the [`MiniCpmDecoder::set_positions`]
    /// table, not from `pos`). Otherwise exactly [`MiniCpmDecoder::step`].
    pub fn step_row(&mut self, row: &[f32], tok: u32, pos: u32, p: &SampleParams) -> Result<SampleOut> {
        assert_eq!(row.len(), 2048, "embedding row is 2048 floats");
        self.run_step(row, tok, pos, p)
    }

    fn run_step(&mut self, row: &[f32], tok: u32, pos: u32, p: &SampleParams) -> Result<SampleOut> {
        assert!(pos < self.ctx, "position {pos} beyond the context {}", self.ctx);
        assert_eq!(self.awaiting, 0, "accept() the last window first");
        if self.commit > 0 {
            self.flush()?;
        }
        if self.cmd.is_none() {
            self.record()?;
        }
        // SAFETY: the GPU is idle between steps (run waits for completion).
        let b = unsafe { self.step.bytes_mut() };
        b[0..4].copy_from_slice(&pos.to_le_bytes());
        b[4..8].copy_from_slice(&tok.to_le_bytes());
        let o = STEP_EMB as usize;
        for (i, v) in row.iter().enumerate() {
            b[o + 4 * i..o + 4 * i + 4].copy_from_slice(&v.to_le_bytes());
        }
        let o = STEP_PARAMS as usize;
        b[o..o + p.as_bytes().len()].copy_from_slice(p.as_bytes());
        self.gpu.run(self.cmd.as_ref().unwrap())?;
        let o = STEP_OUT as usize;
        Ok(SampleOut::from_bytes(&b[o..o + SampleOut::BYTES as usize]))
    }

    // ---- verify window (phase 4: DSpark speculation) ----

    /// Records the window of `cols` columns: the same sequence as [`MiniCpmDecoder::record_into`]
    /// with every kernel in its multi-column form on the window scratch. The GDN states, conv
    /// windows and the attention cache are appended for all columns (lazy commit: the first
    /// `step` word 2 columns of the *previous* window commit first, this window's inputs go to the
    /// per-layer stores). Column c is bit-identical to a plain step.
    fn record_window_into(&self, r: &mut Recorder<'g>, cols: u32) -> Result<()> {
        let step = self.step.addr;
        let (wres, wxn, wpn, whn, wmix, wffn) = (self.wres, self.wxn, self.wpn, self.whn, self.wmix, self.wffn);
        // parity bisection: the window's per-layer, per-column intermediates go to `wsnap` when enabled
        // (the same slots and order as the plain step's `snap`: xn | mix | res | ffn)
        let snapb = &self.arena.buffer;
        let base = self.base();
        let wsnap = |r: &mut Recorder<'_>, src: u64, il: usize, slot: usize| {
            if self.snap_trace {
                for c in 0..cols as u64 {
                    let dst = self.wsnap + ((il * 4 + slot) as u64 * cols as u64 + c) * 2048 * 4;
                    r.copy(snapb, src + c * 2048 * 4 - base, snapb, dst - base, 2048 * 4);
                }
                r.barrier();
            }
        };
        let rms = |r: &mut Recorder<'_>, x: u64, w: u64, y: u64, eps: f32| {
            r.dispatch(&self.rms, [1, cols, 1], &RmsArgs { x, w, y, eps, pad: 0 });
            r.barrier();
        };
        let axpy = |r: &mut Recorder<'_>, y: u64| {
            r.dispatch(&self.axpy, [8, cols, 1], &AxpyArgs { res: wres, y, n: 2048, pad: 0 });
            r.barrier();
        };
        // seed the residual stream with the columns' embedding rows (host-dequantised)
        r.copy(&self.step, STEP_EMB, &self.arena.buffer, wres - self.base(), cols as u64 * 2048 * 4);
        r.barrier();
        let mut x = wres;
        let mut gdn_i = 0usize;
        let mut attn_i = 0usize;
        for (il, l) in self.layers.iter().enumerate() {
            rms(r, x, l.attn_norm, wxn, self.eps);
            wsnap(r, wxn, il, 0);
            match &l.mixer {
                Mixer::Gdn(g) => {
                    let state = self.states + gdn_i as u64 * GdnState::BYTES;
                    let store = self.stores[gdn_i];
                    gdn_i += 1;
                    self.record_gdn_win(r, g, &self.wgdn, state, &store, step, wxn, wmix, cols)?;
                    r.barrier();
                }
                Mixer::Attn(a) => {
                    let kc = self.kv + attn_i as u64 * self.ctx as u64 * 2 * 2 * 256 * 2;
                    attn_i += 1;
                    self.record_attn_win(r, a, &self.wattn, kc, step, wxn, wmix, cols)?;
                    r.barrier();
                }
            }
            wsnap(r, wmix, il, 1);
            axpy(r, wmix);
            wsnap(r, wres, il, 2);
            rms(r, wres, l.post_norm, wpn, self.eps);
            self.moe.record_cols(r, &self.mv, &l.moe, &self.wmoe, wpn, wffn, cols);
            r.barrier();
            wsnap(r, wffn, il, 3);
            axpy(r, wffn);
            // DSpark feature tap: after layers 3/11/19/27/35, per column ([cols][5][2048])
            if let Some(t) = il.checked_sub(3).filter(|d| d % 8 == 0).map(|d| d / 8) {
                let base = self.base();
                for c in 0..cols as u64 {
                    r.copy(
                        &self.arena.buffer,
                        wres + c * 2048 * 4 - base,
                        &self.arena.buffer,
                        self.wtaps + (c * 5 + t as u64) * 2048 * 4 - base,
                        2048 * 4,
                    );
                }
                r.barrier();
            }
            x = wres;
        }
        rms(r, wres, self.output_norm, whn, self.eps);
        self.mv.record_batch(
            r,
            self.head_ty,
            self.head,
            2048,
            N_VOCAB,
            whn,
            self.wlogits,
            &Batch::cols(cols, 2048, N_VOCAB),
        );
        r.barrier();
        self.sampler.record_cols(
            r,
            self.wlogits,
            N_VOCAB,
            self.wcand,
            step + WSTEP_PARAMS,
            WSTEP_PARAMS_STRIDE,
            step + WSTEP_OUT,
            WSTEP_OUT_STRIDE,
            cols,
        );
        Ok(())
    }

    /// One GDN layer for the window (the multi-column form of [`MiniCpmDecoder::record_gdn`]):
    /// the four projections write the fused per-column layouts (`qkvz` = q|k|v|z at 12288,
    /// `ba` = beta|alpha at 64), then the window conv / delta / silu-gated-norm kernels — the
    /// accepted prefix of the previous window commits first (`step` word 2), this window's columns
    /// run on the state in registers and leave their inputs in `store` (the norm kernel copies the
    /// delta inputs there for the next commit).
    #[allow(clippy::too_many_arguments)]
    fn record_gdn_win(
        &self,
        r: &mut Recorder<'g>,
        w: &MiniGdnW,
        s: &GdnScratch,
        state: u64,
        store: &GdnStore,
        step: u64,
        x: u64,
        out: u64,
        cols: u32,
    ) -> Result<()> {
        assert_eq!(state % 16, 0);
        let mv = &self.mv;
        // the fused layouts the window kernels read: qkvz [cols][12288] = q|k|v|z, ba [cols][64] =
        // beta|alpha — the column stride is the fused width, not each projection's own (qwen4exp's
        // GdnKernels::record_window_seqs does the same with one fused matvec per group).
        let bt = |y_col: u32| Batch::cols(cols, 2048, y_col);
        mv.record_batch(r, w.qkv_ty, w.qkv, 2048, 8192, x, s.qkvz, &bt(12288));
        mv.record_batch(r, w.z_ty, w.z, 2048, 4096, x, s.qkvz + 8192 * 4, &bt(12288));
        mv.record_batch(r, w.beta_ty, w.beta, 2048, 32, x, s.ba, &bt(64));
        mv.record_batch(r, w.alpha_ty, w.alpha, 2048, 32, x, s.ba + 32 * 4, &bt(64));
        r.barrier();
        r.dispatch(
            &self.gdn.conv_win,
            [64, 1, 1],
            &ConvWinArgs {
                step,
                qkv: s.qkvz,
                w: w.conv,
                win: GdnState::win(state),
                out: s.qkv,
                store: store.raw,
                eps: self.eps,
                cols,
                stride: 12288,
                pad: 0,
            },
        );
        r.barrier();
        r.dispatch(
            &self.gdn.delta_win,
            [4, 32, 1],
            &DeltaWinArgs {
                s: state,
                step,
                qkv: s.qkv,
                ba: s.ba,
                st_qkv: store.qkv,
                st_ba: store.ba,
                dt_bias: w.dt_bias,
                a: w.a,
                o: s.o,
                cols,
                pad: 0,
            },
        );
        r.barrier();
        r.dispatch(
            &self.gdn.norm,
            [32, cols, 1],
            &NormArgs {
                o: s.o,
                z: s.qkvz + 8192 * 4,
                gamma: w.norm,
                y: s.y,
                eps: self.eps,
                zs: 12288,
                gate: 1, // silu (qwen35moe)
                pad2: 0,
                qkv: s.qkv,
                ba: s.ba,
                st_qkv: store.qkv,
                st_ba: store.ba,
            },
        );
        r.barrier();
        mv.record_batch(r, w.out_ty, w.out, 4096, 2048, s.y, out, &Batch::cols(cols, 4096, 2048));
        Ok(())
    }

    /// One attention layer for the window (the multi-column form of [`MiniCpmDecoder::record_attn`]):
    /// every column appends its K/V cell at `pos0 + c` first; the dense attention of column c reads
    /// the contiguous cells 0..=pos0+c, so each column is bit-identical to a plain step. Rejected
    /// columns' cells are rewritten before anything reads them.
    #[allow(clippy::too_many_arguments)]
    fn record_attn_win(
        &self,
        r: &mut Recorder<'g>,
        w: &MiniAttnW,
        s: &AttnScratchBuf,
        kc: u64,
        step: u64,
        x: u64,
        out: u64,
        cols: u32,
    ) -> Result<()> {
        let mv = &self.mv;
        let bt = |rows: u32| Batch::cols(cols, 2048, rows);
        mv.record_batch(r, w.q_ty, w.q, 2048, 8192, x, s.qf, &bt(8192));
        mv.record_batch(r, w.k_ty, w.k, 2048, 512, x, s.kf, &bt(512));
        mv.record_batch(r, w.v_ty, w.v, 2048, 512, x, s.vf, &bt(512));
        r.barrier();
        r.dispatch(
            &self.prep,
            [18, cols, 1],
            &PrepArgs {
                step,
                qf: s.qf,
                kf: s.kf,
                vf: s.vf,
                ikf: 0,
                iqf: 0,
                qn: w.q_norm,
                kn: w.k_norm,
                iqn: 0,
                ikn: 0,
                q: s.q,
                iq: 0,
                kc,
                vc: kc + self.ctx as u64 * 2 * 256 * 2,
                ring: 0,
                pooled: 0,
                eps: self.eps,
                rope_scale: self.rope_scale,
                mpos: self.mpos.addr,
            },
        );
        r.barrier();
        r.dispatch(
            &self.dense,
            [self.nch, 2 * cols, 1],
            &SparseArgs {
                step,
                sel: 0,
                nsel: 0,
                q: s.q,
                kc,
                vc: kc + self.ctx as u64 * 2 * 256 * 2,
                part: s.part,
                scale: 1.0 / 16.0,
                chunk: CHUNK,
                sel_stride: 0,
                ring_end: 0,
                kh: 0,
                vh: 0,
                smap: 0,
                sk: 0,
                sv: 0,
            },
        );
        r.barrier();
        r.dispatch(
            &self.combine,
            [16, cols, 1],
            &CombineArgs {
                part: s.part,
                qf: s.qf,
                o: s.o,
                nch: self.nch,
                pad: 0,
            },
        );
        r.barrier();
        mv.record_batch(r, w.out_ty, w.out, 4096, 2048, s.o, out, &Batch::cols(cols, 4096, 2048));
        Ok(())
    }

    /// Decodes `toks` (1..=[`WIN_COLS`]) at positions `pos ..` in one run, sampling after each
    /// column (`prm` for every column — greedy). The attention cells are appended for all columns;
    /// the GDN states stay at the committed sequence: call [`MiniCpmDecoder::accept`] with the
    /// number of columns that join the sequence before the next window, which commits exactly those.
    pub fn window(&mut self, toks: &[u32], pos: u32, prm: &SampleParams) -> Result<Vec<SampleOut>> {
        let cols = toks.len();
        assert!((1..=WIN_COLS as usize).contains(&cols), "window of {cols} columns");
        assert!(
            pos as usize + cols <= self.ctx as usize,
            "window beyond the context"
        );
        assert_eq!(self.awaiting, 0, "accept() the previous window first");
        if self.cmd_win[cols - 1].is_none() {
            let mut r = self.gpu.record(self.timed)?;
            self.record_window_into(&mut r, cols as u32)?;
            self.cmd_win[cols - 1] = Some(r.finish()?);
        }
        // host side: position, the commit count of the previous window, tokens, embedding rows, params
        let mut emb = Vec::with_capacity(cols * 2048);
        for &t in toks {
            emb.extend(quant::dequantize_rows(&self.model, &self.embd, t as u64, 1));
        }
        // SAFETY: the GPU is idle between runs.
        let b = unsafe { self.step.bytes_mut() };
        b[0..4].copy_from_slice(&pos.to_le_bytes());
        b[WSTEP_COMMIT as usize..WSTEP_COMMIT as usize + 4].copy_from_slice(&self.commit.to_le_bytes());
        for (c, &t) in toks.iter().enumerate() {
            let o = (WSTEP_TOK + 4 * c as u64) as usize;
            b[o..o + 4].copy_from_slice(&t.to_le_bytes());
        }
        let o = STEP_EMB as usize;
        for (i, v) in emb.iter().enumerate() {
            b[o + 4 * i..o + 4 * i + 4].copy_from_slice(&v.to_le_bytes());
        }
        for c in 0..cols {
            let o = (WSTEP_PARAMS + c as u64 * WSTEP_PARAMS_STRIDE) as usize;
            b[o..o + prm.as_bytes().len()].copy_from_slice(prm.as_bytes());
        }
        self.gpu.run(self.cmd_win[cols - 1].as_ref().unwrap())?;
        let outs = (0..cols)
            .map(|c| {
                let o = (WSTEP_OUT + c as u64 * WSTEP_OUT_STRIDE) as usize;
                SampleOut::from_bytes(&b[o..o + SampleOut::BYTES as usize])
            })
            .collect();
        self.commit = 0;
        self.awaiting = cols as u32;
        Ok(outs)
    }

    /// Declares the first `n` columns of the last window part of the sequence (0 = none). The next
    /// window (or [`MiniCpmDecoder::flush`]) commits them into the recurrent state; the other
    /// columns leave no trace (their attention cells are rewritten before anything reads them).
    pub fn accept(&mut self, n: u32) {
        assert!(n <= self.awaiting, "accept({n}) of {} open columns", self.awaiting);
        self.commit = n;
        self.awaiting = 0;
    }

    /// Commits the accepted columns of the last window into the recurrent state now, instead of
    /// leaving it to the next window (a plain [`MiniCpmDecoder::step`] does it by itself).
    pub fn flush(&mut self) -> Result<()> {
        assert_eq!(self.awaiting, 0, "accept() the last window first");
        if self.commit == 0 {
            return Ok(());
        }
        if self.cmd_flush.is_none() {
            let mut r = self.gpu.record(self.timed)?;
            let mut gdn_i = 0usize;
            for l in self.layers.iter() {
                if let Mixer::Gdn(g) = &l.mixer {
                    let state = self.states + gdn_i as u64 * GdnState::BYTES;
                    let store = self.stores[gdn_i];
                    gdn_i += 1;
                    // cols = 0: the commit only — the kernels read the stores and the step word 2
                    r.dispatch(
                        &self.gdn.conv_win,
                        [64, 1, 1],
                        &ConvWinArgs {
                            step: self.step.addr,
                            qkv: self.wgdn.qkvz,
                            w: g.conv,
                            win: GdnState::win(state),
                            out: self.wgdn.qkv,
                            store: store.raw,
                            eps: self.eps,
                            cols: 0,
                            stride: 12288,
                            pad: 0,
                        },
                    );
                    r.dispatch(
                        &self.gdn.delta_win,
                        [4, 32, 1],
                        &DeltaWinArgs {
                            s: state,
                            step: self.step.addr,
                            qkv: self.wgdn.qkv,
                            ba: self.wgdn.ba,
                            st_qkv: store.qkv,
                            st_ba: store.ba,
                            dt_bias: g.dt_bias,
                            a: g.a,
                            o: self.wgdn.o,
                            cols: 0,
                            pad: 0,
                        },
                    );
                }
            }
            r.barrier();
            self.cmd_flush = Some(r.finish()?);
        }
        // SAFETY: the GPU is idle between runs.
        let b = unsafe { self.step.bytes_mut() };
        b[WSTEP_COMMIT as usize..WSTEP_COMMIT as usize + 4].copy_from_slice(&self.commit.to_le_bytes());
        self.gpu.run(self.cmd_flush.as_ref().unwrap())?;
        self.commit = 0;
        Ok(())
    }

    // ---- prefix cache (phase 8, item 8): snapshot and restore of the committed state ----
    //
    // The state of a text sequence is the GDN recurrent states plus the KV cells written so far;
    // both live in the arena at fixed addresses, so a snapshot is a download and a restore an
    // upload — no kernel change. The worker keeps the snapshots of the last conversation and
    // resumes a new prompt from the longest prefix it agrees with (research/01 §15).

    /// The GDN state bytes of the whole model (the worker sizes its slot-A snapshot with this).
    pub fn gdn_snapshot_bytes() -> u64 {
        N_LAYER as u64 / 4 * 3 * GdnState::BYTES
    }

    /// The attention layers (the KV planes).
    pub fn n_attn() -> usize {
        N_LAYER / 4
    }

    /// Target KV bytes of one cell of one attention layer (f16 `[2][256]` per plane).
    pub const KV_CELL: u64 = 2 * 2 * 256 * 2;

    /// Copies the GDN states of all layers into `out` (the worker's slot-A buffer). The caller
    /// must be at a committed boundary: no window column left open or pending.
    pub fn save_gdn(&self, out: &mut [u8]) -> Result<()> {
        assert!(
            self.commit == 0 && self.awaiting == 0,
            "save at a committed boundary"
        );
        let n = Self::gdn_snapshot_bytes() as usize;
        assert_eq!(out.len(), n, "gdn snapshot buffer");
        self.gpu
            .download(&self.arena.buffer, self.states - self.base(), out)
    }

    /// Copies the KV cells `0..len` of every attention layer into `out`, packed per layer
    /// (`len * KV_CELL` bytes each). Same committed-boundary requirement as [`Self::save_gdn`].
    pub fn save_kv(&self, out: &mut [u8], len: u32) -> Result<()> {
        assert!(
            self.commit == 0 && self.awaiting == 0 && len <= self.ctx,
            "save {len} cells at a committed boundary within the context"
        );
        let per = len as u64 * Self::KV_CELL;
        assert_eq!(out.len() as u64, Self::n_attn() as u64 * per, "kv snapshot buffer");
        let buf = &self.arena.buffer;
        for i in 0..Self::n_attn() {
            let src = self.kv - self.base() + i as u64 * self.ctx as u64 * Self::KV_CELL;
            self.gpu
                .download(buf, src, &mut out[i as usize * per as usize..][..per as usize])?;
        }
        Ok(())
    }

    /// Restores the state from a [`Self::save_gdn`] buffer plus a [`Self::save_kv`] blob: the KV
    /// blob is packed at `packed` cells per layer (a later boundary's blob serves an earlier
    /// restore), `len <= packed` cells come back. The sequence restarts at cell `len`; the
    /// M-RoPE table must already hold the text identity (text-only caches — images change it).
    pub fn restore_state(&mut self, gdn: &[u8], kv: &[u8], packed: u32, len: u32) -> Result<()> {
        assert!(len <= self.ctx && packed <= self.ctx && len <= packed, "restore bounds");
        self.upload(self.states - self.base(), gdn)?;
        let per = len as u64 * Self::KV_CELL;
        let packed_per = packed as u64 * Self::KV_CELL;
        for i in 0..Self::n_attn() {
            let src = &kv[i as usize * packed_per as usize..][..per as usize];
            let dst = self.kv - self.base() + i as u64 * self.ctx as u64 * Self::KV_CELL;
            self.upload(dst, src)?;
        }
        self.commit = 0;
        self.awaiting = 0;
        Ok(())
    }

    /// Host→device copy through a fresh host buffer — the mirror of [`Gpu::download`], which the
    /// gpu crate offers only one way (the upload path there needs a [`gpu::Staging`]).
    fn upload(&self, offset: u64, data: &[u8]) -> Result<()> {
        let buf = &self.arena.buffer;
        buf.check("upload", offset, data.len() as u64);
        let st = self.gpu.buffer(Heap::Host, data.len() as u64)?;
        // SAFETY: the buffer is fresh and host-visible; nothing else touches it here
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), st.mapped().unwrap(), data.len());
        }
        let r = self
            .gpu
            .once(|r| r.copy(&st, 0, buf, offset, data.len() as u64));
        self.gpu.free(st);
        r
    }

    /// The DSpark feature taps of the last window: `[cols][5][2048]` f32 at this device address
    /// (column stride [`MiniCpmDecoder::taps_col_stride`] floats) — feed the accepted columns to
    /// the drafter's `inject_cols_into` straight from here.
    pub fn taps_addr(&self) -> u64 {
        self.wtaps
    }

    /// Floats between one window column's taps and the next (5 × 2048).
    pub fn taps_col_stride(&self) -> u32 {
        5 * 2048
    }

    /// The logits of the last step (before penalties, which are off).
    pub fn logits(&self) -> Result<Vec<f32>> {
        let mut b = vec![0u8; N_VOCAB as usize * 4];
        self.gpu
            .download(&self.arena.buffer, self.logits - self.base(), &mut b)?;
        Ok(b
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect())
    }

    /// Toggles the per-layer intermediate recording, re-records the step and invalidates the
    /// window recordings (the snapshot copies are baked into the recorded commands).
    pub fn set_snap(&mut self, on: bool) -> Result<()> {
        self.snap_trace = on;
        self.cmd_win = Default::default();
        self.record()
    }

    /// DSpark feature taps of the last step: the inputs of layers 4/12/20/28/36, 5 × 2048 f32.
    pub fn dump_features(&self) -> Result<Vec<f32>> {
        let mut b = vec![0u8; 5 * 2048 * 4];
        self.gpu
            .download(&self.arena.buffer, self.feat - self.base(), &mut b)?;
        Ok(b
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect())
    }

    /// Per-layer intermediates of the last step: `[layer][xn|mix|res|ffn] × 2048` f32
    /// (see [`reference::minicpm::MiniRef::step_trace`]).
    pub fn dump_snapshots(&self) -> Result<Vec<f32>> {
        let mut b = vec![0u8; N_LAYER * 4 * 2048 * 4];
        self.gpu
            .download(&self.arena.buffer, self.snap - self.base(), &mut b)?;
        Ok(b
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect())
    }

    /// Per-layer intermediates of the last window: `[layer][xn|mix|res|ffn][cols] × 2048` f32,
    /// the same slots as [`MiniCpmDecoder::dump_snapshots`]. Requires `set_snap(true)` before the
    /// window was recorded (or the first [`MiniCpmDecoder::window`] call after it).
    pub fn dump_wsnap(&self, cols: usize) -> Result<Vec<f32>> {
        let mut b = vec![0u8; N_LAYER * 4 * cols * 2048 * 4];
        self.gpu
            .download(&self.arena.buffer, self.wsnap - self.base(), &mut b)?;
        Ok(b
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect())
    }

    pub fn destroy(self) {
        for k in [
            self.prep,
            self.dense,
            self.combine,
            self.rms,
            self.axpy,
        ] {
            self.gpu.destroy_kernel(k);
        }
        self.gdn.destroy(self.gpu);
        self.moe.destroy(self.gpu);
        self.sampler.destroy(self.gpu);
        self.gpu.free(self.step);
        self.gpu.free(self.mpos);
        self.gpu.free(self.arena.buffer);
    }
}

fn f32w(w: &DeviceWeights, il: usize, name: &str) -> u64 {
    let t = w
        .get(&format!("blk.{il}.{name}.weight"))
        .unwrap_or_else(|| panic!("blk.{il}.{name}.weight"));
    assert_eq!(t.dims, vec![2048]);
    assert_eq!(t.ty, GgmlType::F32);
    t.addr
}