//! MiniCPM-V 4.7 DSpark drafter on the GPU (phase 4) — the draft half of speculative decoding:
//! target feature taps → injected K/V → one 15-column noise block → per-column LM head → the
//! sequential Markov bias chain → proposals + confidences.
//!
//! The math mirrors `reference::dspark` (which matches llama.cpp's `dspark.cpp` bit-for-bit on the
//! CPU, see `crates/reference/tests/dspark_parity.rs`):
//! - inject: `g = enc_norm(fc · feats)`; per layer `K = rope256(knorm(wk · g))`, `V = wv · g`,
//!   stored **f16** (llama.cpp keeps its KV cache in fp16 and attention reads it back);
//! - block: 5 dense layers over the anchor + 14 mask embeddings, full-head NeoX rope over 256 dims
//!   (the drafter's degenerate M-RoPE sections only select the temporal position — see
//!   `kernels/inc/rope256.glsl`), non-causal attention over the ctx cells + the whole block;
//! - head: the target's Q6_K LM head, one multi-column mat-vec (the weights are read once for all
//!   15 columns, bit-identical to 15 single-column calls);
//! - Markov chain (greedy, `sample_from_anchor`): every slot's logits get the `w2 · w1[prev]` bias,
//!   `prev` starts at the anchor; confidence on `[hidden_i ; w1[prev_i]]`.
//!
//! All projections run on [`MatVec`] (exact weight decoding, f32 activations — the same kernels and
//! the same summation order as the target decoder's step), so the only precision losses against the
//! CPU reference are the f16 K/V (which llama.cpp also has) and the online-softmax attention.
//!
//! Recording: [`DsparkDrafter::inject_into`] / [`DsparkDrafter::draft_into`] append to a
//! [`Recorder`]; the `_run` helpers record-and-run for the parity tests. A serving loop should
//! record once and replay (the emb / feats buffers are host-written between runs).

use crate::matvec::{unit_weights, Batch, MatVec};
use crate::weights::DeviceWeights;
use gguf::{GgmlType, Model, TensorInfo};
use gpu::{Args, Buffer, Gpu, Heap, Kernel, Recorder, Result, kernels};

/// Draft block: anchor + 14 masked slots.
pub const BLOCK: u32 = 15;
/// Drafter layers.
pub const NL: u32 = 5;
/// Head dim / q heads / kv heads.
pub const HEAD: u32 = 256;
pub const N_Q: u32 = 8;
pub const N_KV: u32 = 2;
/// Vocabulary (the target's; the drafter shares its head).
pub const N_VOCAB: u32 = 248_144;
/// 256-entry vocab chunks of the argmax partials.
pub const NCH: u32 = N_VOCAB.div_ceil(256);

/// Most columns one [`DsparkDrafter::inject_cols_into`] call takes (a verify window's accepted
/// columns; the ik / iv / g0 scratch is sized for this).
pub const INJ_MAX: u64 = 16;

fn miss(e: gguf::Error) -> gpu::Error {
    gpu::Error::Missing(e.to_string())
}

/// The offset of a device address inside its arena buffer (the copy APIs take buffer offsets).
fn base_addr(buf: &gpu::Buffer, addr: u64) -> u64 {
    addr - buf.addr
}

/// `y = rms_norm(x) · w` over `cols` rows of 2048 (same layout as the target decoder's).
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

/// `res += y` over `cols × n`.
#[repr(C)]
#[derive(Clone, Copy)]
struct AxpyArgs {
    res: u64,
    y: u64,
    n: u32,
    pad: u32,
}
unsafe impl Args for AxpyArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct InjectArgs {
    kf: u64,
    vf: u64,
    kn: u64,
    kc: u64,
    vc: u64,
    ctx: u32,
    pos: u32,
    cols: u32,
    kstride: u32,
    eps: f32,
    rope_scale: f32,
}
unsafe impl Args for InjectArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct PrepArgs {
    qf: u64,
    kf: u64,
    vf: u64,
    qn: u64,
    kn: u64,
    q: u64,
    kb: u64,
    vb: u64,
    pos0: u32,
    eps: f32,
    rope_scale: f32,
    pad: u32,
}
unsafe impl Args for PrepArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct AttnArgs {
    q: u64,
    kc: u64,
    vc: u64,
    kb: u64,
    vb: u64,
    o: u64,
    nctx: u32,
    kv_off: u32,
    scale: f32,
    pad: f32,
}
unsafe impl Args for AttnArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct SwigluArgs {
    g: u64,
    u: u64,
    h: u64,
    n: u32,
    pad: u32,
}
unsafe impl Args for SwigluArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct MArgs {
    w1: u64,
    /// f32[256] out. 8-byte fields first: the push-constant block is a scalar (packed) layout,
    /// so a u32 between two u64s would shift `m` by 4 bytes.
    m: u64,
    tok: u32,
    pad: u32,
}
unsafe impl Args for MArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct ArgmaxArgs {
    logits: u64,
    bias: u64,
    part: u64,
    i: u32,
    n: u32,
    nch: u32,
    pad: u32,
}
unsafe impl Args for ArgmaxArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct ReduceArgs {
    part: u64,
    prop: u64,
    w1: u64,
    m: u64,
    i: u32,
    nch: u32,
    pad: u32,
}
unsafe impl Args for ReduceArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct ConfArgs {
    hids: u64,
    m: u64,
    cw: u64,
    conf: u64,
    cb: f32,
    pad: u32,
}
unsafe impl Args for ConfArgs {}

/// The drafter's weights on the device (all Q8_0 except the f32 norms and the f16 conf head).
#[derive(Clone, Copy)]
struct DW {
    fc: u64,
    enc_n: u64,
    out_n: u64,
    /// The five k-norms packed into one f32[5·256] (the inject kernel's single base).
    kn5: u64,
    an: [u64; 5],
    fnorm: [u64; 5],
    q: [u64; 5],
    k: [u64; 5],
    v: [u64; 5],
    o: [u64; 5],
    qn: [u64; 5],
    kn: [u64; 5],
    gate: [u64; 5],
    up: [u64; 5],
    down: [u64; 5],
    w1: u64,
    w2: u64,
    cw: u64,
    cb: f32,
}

impl DW {
    fn open(dft: &DeviceWeights) -> Result<DW> {
        let a = |n: &str, dims: &[u64], ty: GgmlType| -> Result<u64> {
            let t = dft
                .get(n)
                .ok_or_else(|| gpu::Error::Missing(format!("drafter: {n}")))?;
            assert_eq!(&t.dims, dims, "{n}");
            assert_eq!(t.ty, ty, "{n}");
            Ok(t.addr)
        };
        let q8 = |n: &str, dims: &[u64]| a(n, dims, GgmlType::Q8_0);
        let f32t = |n: &str, dims: &[u64]| a(n, dims, GgmlType::F32);
        let mut d = DW {
            fc: q8("fc.weight", &[10240, 2048])?,
            enc_n: f32t("enc.output_norm.weight", &[2048])?,
            out_n: f32t("output_norm.weight", &[2048])?,
            kn5: 0,
            an: [0; 5],
            fnorm: [0; 5],
            q: [0; 5],
            k: [0; 5],
            v: [0; 5],
            o: [0; 5],
            qn: [0; 5],
            kn: [0; 5],
            gate: [0; 5],
            up: [0; 5],
            down: [0; 5],
            w1: q8("markov_w1.weight", &[256, N_VOCAB as u64])?,
            w2: q8("markov_w2.weight", &[256, N_VOCAB as u64])?,
            cw: 0,
            cb: 0.0,
        };
        for il in 0..5usize {
            let p = |s: &str| format!("blk.{il}.{s}.weight");
            d.an[il] = f32t(&p("attn_norm"), &[2048])?;
            d.fnorm[il] = f32t(&p("ffn_norm"), &[2048])?;
            d.q[il] = q8(&p("attn_q"), &[2048, 2048])?;
            d.k[il] = q8(&p("attn_k"), &[2048, 512])?;
            d.v[il] = q8(&p("attn_v"), &[2048, 512])?;
            d.o[il] = q8(&p("attn_output"), &[2048, 2048])?;
            d.qn[il] = f32t(&p("attn_q_norm"), &[256])?;
            d.kn[il] = f32t(&p("attn_k_norm"), &[256])?;
            d.gate[il] = q8(&p("ffn_gate"), &[2048, 6144])?;
            d.up[il] = q8(&p("ffn_up"), &[2048, 6144])?;
            d.down[il] = q8(&p("ffn_down"), &[6144, 2048])?;
        }
        let cw = dft.get("conf_proj.weight").ok_or(gpu::Error::Missing("conf_proj".into()))?;
        assert_eq!(cw.dims, vec![2304]);
        assert_eq!(cw.ty, GgmlType::F16);
        d.cw = cw.addr;
        Ok(d)
    }
}

/// One draft round's output: the 15 proposals and their confidences.
#[derive(Clone, Debug)]
pub struct DsparkOut {
    pub proposals: Vec<u32>,
    pub conf: Vec<f32>,
}

pub struct DsparkDrafter<'g> {
    gpu: &'g Gpu,
    model: &'g Model,
    embd: TensorInfo,
    mask: u32,
    eps: f32,
    rope_scale: f32,
    mv: MatVec,
    w: DW,
    head_ty: GgmlType,
    head: u64,
    ctx: u32,
    timed: bool,
    arena: gpu::Arena,
    emb: Buffer,
    feats: Buffer,
    // device addresses
    kc: u64,
    vc: u64,
    res: u64,
    xn: u64,
    pf: u64,
    qf: u64,
    kf: u64,
    vf: u64,
    q: u64,
    kb: u64,
    vb: u64,
    o: u64,
    attn: u64,
    gate: u64,
    up: u64,
    h: u64,
    dn: u64,
    hids: u64,
    g0: u64,
    gg: u64,
    ik: u64,
    iv: u64,
    logits: u64,
    bias: u64,
    part: u64,
    mbuf: u64,
    prop: u64,
    conf: u64,
    rms: Kernel,
    axpy: Kernel,
    k_inject: Kernel,
    k_prep: Kernel,
    k_attn: Kernel,
    k_swiglu: Kernel,
    k_m: Kernel,
    k_argmax: Kernel,
    k_reduce: Kernel,
    k_conf: Kernel,
}

impl<'g> DsparkDrafter<'g> {
    /// `tgt` / `dft` are the target's and the drafter's [`DeviceWeights`] (loaded separately — the
    /// `blk.*` names collide, so they are never merged). `ctx` cells of injected K/V.
    pub fn new(
        gpu: &'g Gpu,
        tmodel: &'g Model,
        tgt: &DeviceWeights,
        dmodel: &'g Model,
        dft: &DeviceWeights,
        ctx: u32,
        timed: bool,
    ) -> Result<DsparkDrafter<'g>> {
        assert!(ctx >= BLOCK as u32, "ctx must hold the block cells");
        let embd = tmodel
            .tensor("token_embd.weight")
            .cloned()
            .ok_or_else(|| gpu::Error::Missing("token_embd.weight".into()))?;
        let head = tgt.get("output.weight").ok_or(gpu::Error::Missing("output".into()))?;
        assert_eq!(head.dims, vec![2048, N_VOCAB as u64]);
        let mask = dmodel.kv_u64("tokenizer.ggml.mask_token_id").map_err(miss)? as u32;
        let eps = dmodel.kv_f64("dflash.attention.layer_norm_rms_epsilon").map_err(miss)? as f32;
        let rope_base = dmodel.kv_f64("dflash.rope.freq_base").map_err(miss)? as f32;
        let rope_dim = dmodel
            .kv("dflash.rope.dimension_count")
            .and_then(|v| v.as_u64())
            .unwrap_or(dmodel.kv_u64("dflash.attention.key_length").map_err(miss)? as u64) as usize;
        assert_eq!(rope_dim, HEAD as usize, "drafter rope is full-head");
        let rope_scale = (rope_base as f64).powf(-2.0 / HEAD as f64) as f32;

        let mut w = DW::open(dft)?;
        // the conf bias is one scalar; read it on the host from the file (f32 or f16)
        let cbt = dmodel
            .tensor("conf_proj.bias")
            .ok_or_else(|| gpu::Error::Missing("conf_proj.bias".into()))?;
        assert_eq!(cbt.dims, vec![1]);
        w.cb = quant::dequantize_rows(dmodel, cbt, 0, 1)[0];

        // memory plan
        let f16c = |n: u64| n * 2;
        let kv_b = f16c(NL as u64 * ctx as u64 * 2 * HEAD as u64);
        let col = |n: u64, w_: u64| n * w_ * 4;
        let scratch_b = col(BLOCK as u64, 2048) * 9 // res xn pf qf q o attn dn hids
            + col(BLOCK as u64, 512) * 2 // kf vf
            + f16c(col(BLOCK as u64, 512) / 2) // kb vb
            + col(BLOCK as u64, 6144) * 3 // gate up h
            + col(INJ_MAX, 2048) * 2 // g0 gg
            + col(NL as u64 * INJ_MAX, 512) * 2 // ik iv (per layer, up to INJ_MAX columns)
            + col(NL as u64, 256) // kn5
            + col(BLOCK as u64, N_VOCAB as u64) // logits
            + col(1, N_VOCAB as u64) // bias
            + BLOCK as u64 * NCH as u64 * 2 * 4 // part
            + col(BLOCK as u64 + 1, 256) // mbuf
            + 128 + 128; // prop conf
        let slack = 1 << 20;
        gpu.check_budget(Heap::Device, kv_b * 2 + scratch_b + slack, 1 << 28)?;
        let mut arena = gpu.arena(Heap::Device, kv_b * 2 + scratch_b + slack)?;
        let mut a = |sz: u64| arena.alloc(sz).map(|s| s.addr);

        w.kn5 = a(col(NL as u64, 256))?;
        let kc = a(kv_b)?;
        let vc = a(kv_b)?;
        let res = a(col(BLOCK as u64, 2048))?;
        let xn = a(col(BLOCK as u64, 2048))?;
        let pf = a(col(BLOCK as u64, 2048))?;
        let qf = a(col(BLOCK as u64, 2048))?;
        let q = a(col(BLOCK as u64, 2048))?;
        let o = a(col(BLOCK as u64, 2048))?;
        let attn = a(col(BLOCK as u64, 2048))?;
        let dn = a(col(BLOCK as u64, 2048))?;
        let hids = a(col(BLOCK as u64, 2048))?;
        let kf = a(col(BLOCK as u64, 512))?;
        let vf = a(col(BLOCK as u64, 512))?;
        let kb = a(f16c(col(BLOCK as u64, 512) / 2))?;
        let vb = a(f16c(col(BLOCK as u64, 512) / 2))?;
        let gate = a(col(BLOCK as u64, 6144))?;
        let up = a(col(BLOCK as u64, 6144))?;
        let h = a(col(BLOCK as u64, 6144))?;
        let g0 = a(col(INJ_MAX, 2048))?;
        let gg = a(col(INJ_MAX, 2048))?;
        let ik = a(col(NL as u64 * INJ_MAX, 512))?;
        let iv = a(col(NL as u64 * INJ_MAX, 512))?;
        let logits = a(col(BLOCK as u64, N_VOCAB as u64))?;
        let bias = a(col(1, N_VOCAB as u64))?;
        let part = a(BLOCK as u64 * NCH as u64 * 2 * 4)?;
        let mbuf = a(col(BLOCK as u64 + 1, 256))?;
        let prop = a(128)?;
        let conf = a(128)?;
        let emb = gpu.buffer(Heap::Bar, col(BLOCK as u64, 2048))?;
        let feats = gpu.buffer(Heap::Bar, col(NL as u64, 2048))?;

        // pack the five k-norms into one contiguous f32[5·256]
        {
            let kn5 = w.kn5;
            let arena_buf = &arena.buffer;
            let base = arena_buf.addr;
            gpu.once(|r| {
                for il in 0..5usize {
                    let t = dft.get(&format!("blk.{il}.attn_k_norm.weight")).unwrap();
                    r.copy(
                        &dft.arenas[t.arena].buffer,
                        t.offset,
                        arena_buf,
                        kn5 - base + il as u64 * 256 * 4,
                        256 * 4,
                    );
                }
            })?;
        }

        Ok(DsparkDrafter {
            gpu,
            model: tmodel,
            embd,
            mask,
            eps,
            rope_scale,
            mv: MatVec::new(gpu)?,
            w,
            head_ty: head.ty,
            head: head.addr,
            ctx,
            timed,
            arena,
            emb,
            feats,
            kc,
            vc,
            res,
            xn,
            pf,
            qf,
            kf,
            vf,
            q,
            kb,
            vb,
            o,
            attn,
            gate,
            up,
            h,
            dn,
            hids,
            g0,
            gg,
            ik,
            iv,
            logits,
            bias,
            part,
            mbuf,
            prop,
            conf,
            rms: gpu.kernel("rms", kernels::RMS, 32, &[])?,
            axpy: gpu.kernel("axpy", kernels::AXPY, 32, &[])?,
            k_inject: gpu.kernel("dspark_inject", kernels::DSPARK_INJECT, 32, &[])?,
            k_prep: gpu.kernel("dspark_prep", kernels::DSPARK_PREP, 32, &[])?,
            k_attn: gpu.kernel("dspark_attn", kernels::DSPARK_ATTN, 32, &[])?,
            k_swiglu: gpu.kernel("dspark_swiglu", kernels::DSPARK_SWIGLU, 32, &[])?,
            k_m: gpu.kernel("dspark_m", kernels::DSPARK_M, 32, &[])?,
            k_argmax: gpu.kernel("dspark_argmax", kernels::DSPARK_ARGMAX, 32, &[])?,
            k_reduce: gpu.kernel("dspark_reduce", kernels::DSPARK_REDUCE, 32, &[])?,
            k_conf: gpu.kernel("dspark_conf", kernels::DSPARK_CONF, 32, &[])?,
        })
    }

    fn base(&self) -> u64 {
        self.arena.buffer.addr
    }

    /// A mat-vec with the lanes-per-row override for shapes whose unit count is not a power of two
    /// (`fc` K = 10240 → 160 units, `ffn_down` K = 6144 → 96; 16 matches `default_lpr`'s Q8_0 rule).
    fn mv(
        &mut self,
        r: &mut Recorder<'_>,
        ty: GgmlType,
        w: u64,
        k: u64,
        rows: u32,
        x: u64,
        y: u64,
        bt: &Batch,
    ) {
        let units = k / unit_weights(ty);
        let save = self.mv.lpr_override;
        if !units.is_power_of_two() {
            self.mv.lpr_override = Some(16);
        }
        self.mv.record_batch(r, ty, w, k, rows, x, y, bt);
        self.mv.lpr_override = save;
    }

    fn rms(&self, r: &mut Recorder<'_>, x: u64, w: u64, y: u64, cols: u32) {
        r.dispatch(
            &self.rms,
            [1, cols, 1],
            &RmsArgs {
                x,
                w,
                y,
                eps: self.eps,
                pad: 0,
            },
        );
        r.barrier();
    }

    fn axpy(&self, r: &mut Recorder<'_>, y: u64, cols: u32) {
        r.dispatch(
            &self.axpy,
            [8, cols, 1],
            &AxpyArgs {
                res: self.res,
                y,
                n: 2048,
                pad: 0,
            },
        );
        r.barrier();
    }

    /// Inject one committed token's target features (5 × 2048, tap order) at cache cell `pos`.
    /// `feats` is a device address (the target's tap buffer in serving, the BAR staging buffer in
    /// the parity tests).
    pub fn inject_into(&mut self, r: &mut Recorder<'_>, feats: u64, pos: u32) {
        self.inject_cols_into(r, feats, 10240, pos, 1);
    }

    /// Inject `n` committed tokens whose features lie back to back at `taps` ([n][5 · 2048], column
    /// stride `x_col` floats) into the drafter's cache at cells `pos .. pos + n - 1`: the accepted
    /// columns of a verify window, read straight from the target's window tap buffer.
    pub fn inject_cols_into(&mut self, r: &mut Recorder<'_>, taps: u64, x_col: u64, pos: u32, n: u32) {
        assert!((1..=INJ_MAX as u32).contains(&n), "inject up to {INJ_MAX} columns");
        let w = self.w;
        let (g0, gg, ik, iv) = (self.g0, self.gg, self.ik, self.iv);
        let ls = INJ_MAX as u64 * 512 * 4; // per-layer stride of ik / iv
        self.mv(
            r,
            GgmlType::Q8_0,
            w.fc,
            10240,
            2048,
            taps,
            g0,
            &Batch::cols(n, x_col as u32, 2048),
        );
        r.barrier();
        self.rms(r, g0, w.enc_n, gg, n);
        for il in 0..NL as usize {
            let y = ik + il as u64 * ls;
            self.mv(
                r,
                GgmlType::Q8_0,
                w.k[il],
                2048,
                512,
                gg,
                y,
                &Batch::cols(n, 2048, 512),
            );
            self.mv(
                r,
                GgmlType::Q8_0,
                w.v[il],
                2048,
                512,
                gg,
                iv + il as u64 * ls,
                &Batch::cols(n, 2048, 512),
            );
        }
        r.barrier();
        r.dispatch(
            &self.k_inject,
            [NL, N_KV, n],
            &InjectArgs {
                kf: self.ik,
                vf: self.iv,
                kn: self.w.kn5,
                kc: self.kc,
                vc: self.vc,
                ctx: self.ctx,
                pos,
                cols: n,
                kstride: (ls / 4) as u32,
                eps: self.eps,
                rope_scale: self.rope_scale,
            },
        );
        r.barrier();
    }

    /// One draft round: the 15-column block over the embeddings in [`DsparkDrafter::emb`]
    /// (column 0 = anchor, 1..14 = mask, host-written), attention over the `nctx` injected cells,
    /// the head, and the 15-step Markov chain. `anchor` seeds the chain's first `prev`.
    /// The whole round in one recording: the five layers, the head, the Markov chain and the
    /// confidence head, in that order. Every stage is also individually recordable
    /// ([`DsparkDrafter::draft_layer_into`] & co); `draft_run` runs them as separate command
    /// buffers under `DSPARK_BISECT=1` (stages) / `=2` (one layer / slot per run) so the last
    /// marker before a page fault names the faulting stage.
    pub fn draft_into(&mut self, r: &mut Recorder<'_>, pos0: u32, nctx: u32, anchor: u32) {
        self.draft_seed_into(r);
        for il in 0..NL as usize {
            self.draft_layer_into(r, il, pos0, nctx);
        }
        self.draft_head_into(r);
        self.draft_markov_init_into(r, anchor);
        for i in 0..BLOCK {
            self.draft_markov_slot_into(r, i);
        }
        self.draft_conf_into(r);
    }

    /// Seeds the residual stream from the embedding buffer the host wrote.
    pub fn draft_seed_into(&mut self, r: &mut Recorder<'_>) {
        r.copy(
            &self.emb,
            0,
            &self.arena.buffer,
            self.res - self.base(),
            BLOCK as u64 * 2048 * 4,
        );
        r.barrier();
    }

    /// One drafter layer over the 15-column block.
    pub fn draft_layer_into(&mut self, r: &mut Recorder<'_>, il: usize, pos0: u32, nctx: u32) {
        let cols = BLOCK;
        let w = self.w;
        let c15 = Batch::cols(cols, 2048, 2048);
        self.rms(r, self.res, w.an[il], self.xn, cols);
        self.mv(r, GgmlType::Q8_0, w.q[il], 2048, 2048, self.xn, self.qf, &c15);
        self.mv(
            r,
            GgmlType::Q8_0,
            w.k[il],
            2048,
            512,
            self.xn,
            self.kf,
            &Batch::cols(cols, 2048, 512),
        );
        self.mv(
            r,
            GgmlType::Q8_0,
            w.v[il],
            2048,
            512,
            self.xn,
            self.vf,
            &Batch::cols(cols, 2048, 512),
        );
        r.barrier();
        r.dispatch(
            &self.k_prep,
            [12, cols, 1],
            &PrepArgs {
                qf: self.qf,
                kf: self.kf,
                vf: self.vf,
                qn: w.qn[il],
                kn: w.kn[il],
                q: self.q,
                kb: self.kb,
                vb: self.vb,
                pos0,
                eps: self.eps,
                rope_scale: self.rope_scale,
                pad: 0,
            },
        );
        r.barrier();
        r.dispatch(
            &self.k_attn,
            [cols, N_Q, 1],
            &AttnArgs {
                q: self.q,
                kc: self.kc,
                vc: self.vc,
                kb: self.kb,
                vb: self.vb,
                o: self.o,
                nctx,
                kv_off: il as u32 * self.ctx,
                scale: 1.0 / (HEAD as f32).sqrt(),
                pad: 0.0,
            },
        );
        r.barrier();
        self.mv(r, GgmlType::Q8_0, w.o[il], 2048, 2048, self.o, self.attn, &c15);
        r.barrier();
        self.axpy(r, self.attn, cols);
        self.rms(r, self.res, w.fnorm[il], self.pf, cols);
        self.mv(
            r,
            GgmlType::Q8_0,
            w.gate[il],
            2048,
            6144,
            self.pf,
            self.gate,
            &Batch::cols(cols, 2048, 6144),
        );
        self.mv(
            r,
            GgmlType::Q8_0,
            w.up[il],
            2048,
            6144,
            self.pf,
            self.up,
            &Batch::cols(cols, 2048, 6144),
        );
        r.barrier();
        r.dispatch(
            &self.k_swiglu,
            [24, cols, 1],
            &SwigluArgs {
                g: self.gate,
                u: self.up,
                h: self.h,
                n: 6144,
                pad: 0,
            },
        );
        r.barrier();
        self.mv(
            r,
            GgmlType::Q8_0,
            w.down[il],
            6144,
            2048,
            self.h,
            self.dn,
            &Batch::cols(cols, 6144, 2048),
        );
        r.barrier();
        self.axpy(r, self.dn, cols);
    }

    /// The output norm and the target's Q6_K head over the block, one multi-column pass.
    pub fn draft_head_into(&mut self, r: &mut Recorder<'_>) {
        let cols = BLOCK;
        let w = self.w;
        self.rms(r, self.res, w.out_n, self.hids, cols);
        self.mv(
            r,
            self.head_ty,
            self.head,
            2048,
            N_VOCAB,
            self.hids,
            self.logits,
            &Batch::cols(cols, 2048, N_VOCAB),
        );
        r.barrier();
    }

    /// The Markov chain's seed: m_0 = w1[anchor].
    pub fn draft_markov_init_into(&mut self, r: &mut Recorder<'_>, anchor: u32) {
        r.dispatch(
            &self.k_m,
            [1, 1, 1],
            &MArgs {
                w1: self.w.w1,
                m: self.mbuf,
                tok: anchor,
                pad: 0,
            },
        );
        r.barrier();
    }

    /// One Markov slot: bias = w2·m_i, argmax(logits_i + bias), the proposal and m_{i+1}.
    pub fn draft_markov_slot_into(&mut self, r: &mut Recorder<'_>, i: u32) {
        let w = self.w;
        self.mv(
            r,
            GgmlType::Q8_0,
            w.w2,
            256,
            N_VOCAB,
            self.mbuf + i as u64 * 256 * 4,
            self.bias,
            &Batch::ONE,
        );
        r.barrier();
        r.dispatch(
            &self.k_argmax,
            [NCH, 1, 1],
            &ArgmaxArgs {
                logits: self.logits,
                bias: self.bias,
                part: self.part,
                i,
                n: N_VOCAB,
                nch: NCH,
                pad: 0,
            },
        );
        r.barrier();
        r.dispatch(
            &self.k_reduce,
            [1, 1, 1],
            &ReduceArgs {
                part: self.part,
                prop: self.prop,
                w1: w.w1,
                m: self.mbuf + (i + 1) as u64 * 256 * 4,
                i,
                nch: NCH,
                pad: 0,
            },
        );
        r.barrier();
    }

    /// The confidence head.
    pub fn draft_conf_into(&mut self, r: &mut Recorder<'_>) {
        r.dispatch(
            &self.k_conf,
            [BLOCK, 1, 1],
            &ConfArgs {
                hids: self.hids,
                m: self.mbuf,
                cw: self.w.cw,
                conf: self.conf,
                cb: self.w.cb,
                pad: 0,
            },
        );
        r.barrier();
    }

    /// Records-and-runs one inject from host features (the parity path; serving injects straight
    /// from the target's tap buffer with [`DsparkDrafter::inject_into`]).
    pub fn inject_run(&mut self, feats: &[f32], pos: u32) -> Result<()> {
        assert_eq!(feats.len(), NL as usize * 2048);
        // SAFETY: the GPU is idle between runs.
        let b = unsafe { self.feats.bytes_mut() };
        for (i, v) in feats.iter().enumerate() {
            b[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes());
        }
        let addr = self.feats.addr;
        let mut r = self.gpu.record(self.timed)?;
        self.inject_into(&mut r, addr, pos);
        self.gpu.run(&r.finish()?)?;
        Ok(())
    }

    /// Records-and-runs one inject of `n` columns whose features lie back to back at `taps`
    /// ([n][5 · 2048]) into the drafter's cache at `pos .. pos + n - 1` (a verify window's accepted
    /// columns, read from the target's window tap buffer).
    pub fn inject_cols_run(&mut self, taps: &[f32], pos: u32) -> Result<()> {
        let n = taps.len() / (NL as usize * 2048);
        assert!((1..=INJ_MAX as usize).contains(&n));
        let addr = self.feats.addr;
        let sz = taps.len() * 4;
        assert!(sz <= INJ_MAX as usize * NL as usize * 2048 * 4);
        // SAFETY: the GPU is idle between runs.
        let b = unsafe { self.feats.bytes_mut() };
        b[..sz].copy_from_slice(bytemap(taps));
        let mut r = self.gpu.record(self.timed)?;
        self.inject_cols_into(&mut r, addr, NL as u64 * 2048, pos, n as u32);
        self.gpu.run(&r.finish()?)?;
        Ok(())
    }

    /// Records-and-runs an inject of `n` columns whose features lie at the device address `taps`
    /// ([n][x_col floats]) into the drafter's cache at `pos .. pos + n - 1` (a verify window's
    /// accepted columns, read straight from the target's window tap buffer).
    pub fn inject_cols_from(&mut self, taps: u64, x_col: u64, pos: u32, n: u32) -> Result<()> {
        let mut r = self.gpu.record(self.timed)?;
        self.inject_cols_into(&mut r, taps, x_col, pos, n);
        self.gpu.run(&r.finish()?)?;
        Ok(())
    }

    // ---- prefix cache (phase 8, item 8): the drafter's injected K/V ----
    //
    // The drafter's only state across rounds is the injected K/V cache (f16, `[NL][ctx][2][HEAD]`
    // per plane); its K/V cells `0..len` snapshot and restore like the target's KV. The target's
    // re-feed of the shared prefix re-injects the same values, so the restore only has to bring
    // back the cells the new sequence will not re-inject.

    /// Drafter injected-KV bytes of one cell of one layer (f16 `[2][HEAD]`).
    pub const DKV_CELL: u64 = 2 * HEAD as u64 * 2;

    /// The injected-K/V bytes of `len` cells, k plane then v plane (the worker sizes the slot with
    /// this; per layer `len * DKV_CELL` bytes, layers packed).
    pub fn dkv_snapshot_bytes(len: u32) -> u64 {
        NL as u64 * len as u64 * Self::DKV_CELL * 2
    }

    /// Copies the injected K/V cells `0..len` into `out` (k plane first, then v).
    pub fn save_kv(&self, out: &mut [u8], len: u32) -> Result<()> {
        assert!(len <= self.ctx, "drafter snapshot within the context");
        let per = len as u64 * Self::DKV_CELL;
        assert_eq!(
            out.len() as u64,
            NL as u64 * per * 2,
            "dkv snapshot buffer"
        );
        let buf = &self.arena.buffer;
        let half = NL as usize * per as usize;
        for (plane, base) in [(self.kc, 0usize), (self.vc, half)] {
            for il in 0..NL as usize {
                let src =
                    base_addr(buf, plane) + il as u64 * self.ctx as u64 * Self::DKV_CELL;
                self.gpu
                    .download(buf, src, &mut out[base + il * per as usize..][..per as usize])?;
            }
        }
        Ok(())
    }

    /// Restores the injected K/V cells `0..len` from a [`Self::save_kv`] blob (packed at `packed`
    /// cells per layer, `len <= packed`).
    pub fn restore_kv(&self, inp: &[u8], packed: u32, len: u32) -> Result<()> {
        assert!(len <= self.ctx && packed <= self.ctx && len <= packed, "drafter restore bounds");
        let buf = &self.arena.buffer;
        let per = len as u64 * Self::DKV_CELL;
        let packed_per = packed as u64 * Self::DKV_CELL;
        let half = NL as usize * per as usize;
        for (plane, base) in [(self.kc, 0usize), (self.vc, half)] {
            for il in 0..NL as usize {
                let src = &inp[base + il * packed_per as usize..][..per as usize];
                let dst = base_addr(buf, plane) + il as u64 * self.ctx as u64 * Self::DKV_CELL;
                self.upload(dst, src)?;
            }
        }
        Ok(())
    }

    /// Host→device copy through a fresh host buffer (the mirror of [`Gpu::download`]).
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

    /// Dequantises the anchor's and the mask's embedding rows into the emb buffer (the host side
    /// of a draft round: column 0 = anchor, 1..14 = mask).
    fn seed_emb(&mut self, anchor: u32) {
        let rows = quant::dequantize_rows(self.model, &self.embd, anchor as u64, 1);
        let mrow = quant::dequantize_rows(self.model, &self.embd, self.mask as u64, 1);
        // SAFETY: the GPU is idle between runs.
        let b = unsafe { self.emb.bytes_mut() };
        b[0..rows.len() * 4].copy_from_slice(
            bytemap(&rows),
        );
        for c in 1..BLOCK as usize {
            let o = c * 2048 * 4;
            b[o..o + mrow.len() * 4].copy_from_slice(bytemap(&mrow));
        }
    }

    /// A fast draft round producing only the first `n` proposals: the same 15-column block forward
    /// and head, but the Markov chain walks `n` steps instead of 15 — the verify window consumes
    /// `WIN_COLS - 1 = 3` proposals, and every further slot is a full-vocab 272 B-row mat-vec
    /// nobody reads. The conf head is skipped unless `n == BLOCK`. The tail of
    /// [`DsparkOut::proposals`] and all of [`DsparkOut::conf`] are then zero (not valid).
    pub fn draft_run_n(&mut self, anchor: u32, pos0: u32, nctx: u32, n: u32) -> Result<DsparkOut> {
        assert!((1..=BLOCK).contains(&n), "draft_run_n({n})");
        assert!(nctx + BLOCK as u32 <= self.ctx, "context overflow");
        self.seed_emb(anchor);
        let mut r = self.gpu.record(self.timed)?;
        self.draft_seed_into(&mut r);
        for il in 0..NL as usize {
            self.draft_layer_into(&mut r, il, pos0, nctx);
        }
        self.draft_head_into(&mut r);
        self.draft_markov_init_into(&mut r, anchor);
        for i in 0..n {
            self.draft_markov_slot_into(&mut r, i);
        }
        if n == BLOCK {
            self.draft_conf_into(&mut r);
        }
        self.gpu.run(&r.finish()?)?;
        let mut pb = vec![0u8; n as usize * 4];
        self.gpu
            .download(&self.arena.buffer, self.prop - self.base(), &mut pb)?;
        let mut proposals = vec![0u32; BLOCK as usize];
        for (o, c) in pb.chunks_exact(4).enumerate() {
            proposals[o] = u32::from_le_bytes(c.try_into().unwrap());
        }
        let conf = if n == BLOCK {
            let mut cb = vec![0u8; BLOCK as usize * 4];
            self.gpu
                .download(&self.arena.buffer, self.conf - self.base(), &mut cb)?;
            cb.chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect()
        } else {
            vec![0f32; BLOCK as usize]
        };
        Ok(DsparkOut { proposals, conf })
    }

    /// One draft round from the host: dequantises the anchor's and the mask's embedding rows into
    /// the emb buffer, records and runs the round, downloads the proposals and confidences.
    pub fn draft_run(&mut self, anchor: u32, pos0: u32, nctx: u32) -> Result<DsparkOut> {
        assert!(nctx + BLOCK as u32 <= self.ctx, "context overflow");
        self.seed_emb(anchor);
        // DSPARK_BISECT=1: one command buffer per stage, =2: one per layer / Markov slot — the
        // last "bisect:" line before a page fault names the faulting stage. The per-stage runs
        // see the same buffers (res re-seeded from emb), so only the fault localisation matters.
        let bisect: u32 = std::env::var("DSPARK_BISECT")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        // A hard machine hang eats the page cache, so the markers also go to a file that is
        // fsync'd after every line (`DSPARK_BISECT_LOG`, e.g. ~/dumps/logs/dspark-bisect.log).
        let bisect_log = std::env::var("DSPARK_BISECT_LOG").ok();
        let mark = |name: &str| {
            eprintln!("  bisect: {name}");
            if let Some(p) = &bisect_log {
                use std::io::Write;
                if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(p) {
                    let _ = writeln!(f, "{name}");
                    let _ = f.sync_all();
                }
            }
        };
        match bisect {
            0 => {
                let mut r = self.gpu.record(self.timed)?;
                self.draft_into(&mut r, pos0, nctx, anchor);
                self.gpu.run(&r.finish()?)?;
            }
            1 => {
                for (name, stage) in [("layers", 0u32), ("head", 1), ("markov", 2), ("conf", 3)] {
                    mark(name);
                    let mut r = self.gpu.record(self.timed)?;
                    match stage {
                        0 => {
                            self.draft_seed_into(&mut r);
                            for il in 0..NL as usize {
                                self.draft_layer_into(&mut r, il, pos0, nctx);
                            }
                        }
                        1 => self.draft_head_into(&mut r),
                        2 => {
                            self.draft_markov_init_into(&mut r, anchor);
                            for i in 0..BLOCK {
                                self.draft_markov_slot_into(&mut r, i);
                            }
                        }
                        _ => self.draft_conf_into(&mut r),
                    }
                    self.gpu.run(&r.finish()?)?;
                }
            }
            _ => {
                for il in 0..NL as usize {
                    mark(&format!("layer {il}"));
                    let mut r = self.gpu.record(self.timed)?;
                    self.draft_seed_into(&mut r);
                    self.draft_layer_into(&mut r, il, pos0, nctx);
                    self.gpu.run(&r.finish()?)?;
                }
                mark("head");
                let mut r = self.gpu.record(self.timed)?;
                self.draft_head_into(&mut r);
                self.gpu.run(&r.finish()?)?;
                mark("markov init");
                let mut r = self.gpu.record(self.timed)?;
                self.draft_markov_init_into(&mut r, anchor);
                self.gpu.run(&r.finish()?)?;
                for i in 0..BLOCK {
                    mark(&format!("markov slot {i}"));
                    let mut r = self.gpu.record(self.timed)?;
                    self.draft_markov_slot_into(&mut r, i);
                    self.gpu.run(&r.finish()?)?;
                }
                mark("conf");
                let mut r = self.gpu.record(self.timed)?;
                self.draft_conf_into(&mut r);
                self.gpu.run(&r.finish()?)?;
            }
        }
        let mut pb = [0u8; BLOCK as usize * 4];
        self.gpu
            .download(&self.arena.buffer, self.prop - self.base(), &mut pb)?;
        let mut cb = [0u8; BLOCK as usize * 4];
        self.gpu
            .download(&self.arena.buffer, self.conf - self.base(), &mut cb)?;
        Ok(DsparkOut {
            proposals: pb
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect(),
            conf: cb
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect(),
        })
    }

    /// The residual stream after the last drafter layer (parity bisection): f32[15][2048].
    pub fn dump_res(&self) -> Result<Vec<f32>> {
        let mut b = vec![0u8; BLOCK as usize * 2048 * 4];
        self.gpu
            .download(&self.arena.buffer, self.res - self.base(), &mut b)?;
        Ok(b
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect())
    }

    pub fn destroy(self) {
        for k in [
            self.rms,
            self.axpy,
            self.k_inject,
            self.k_prep,
            self.k_attn,
            self.k_swiglu,
            self.k_m,
            self.k_argmax,
            self.k_reduce,
            self.k_conf,
        ] {
            self.gpu.destroy_kernel(k);
        }
        self.mv.destroy(self.gpu);
        self.gpu.free(self.emb);
        self.gpu.free(self.feats);
        self.gpu.free(self.arena.buffer);
    }
}

fn bytemap(v: &[f32]) -> &[u8] {
    // SAFETY: f32 and u8 have the same size/alignment; the slice is only read.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 4) }
}