//! Construction: `MiniCpmDecoder::new` — the state / KV / scratch arenas, the kernel set and
//! the recorded first step. The rest of the decoder lives in the sibling modules.

use super::*;

impl<'g, 'm> MiniCpmDecoder<'g, 'm> {
    /// Allocates state / KV / scratch for `ctx` cells (≤ [`MAX_CTX`]) and records the step.
    /// `seq_cap` (1..=[`WIN_COLS`]) is the number of sequence slots a batched window
    /// ([`MiniCpmDecoder::wbatch`]) may run at once — the GDN states, commit stores, KV cells and
    /// step-buffer slots are strided by it; `1` is the single-sequence decoder.
    #[allow(clippy::too_many_arguments)]
    pub fn new(gpu: &'g Gpu, w: &DeviceWeights, model: &'m gguf::Model, ctx: u32, eps: f32, rope_base: f32, timed: bool, seq_cap: u32) -> Result<MiniCpmDecoder<'g, 'm>> {
        assert!(ctx >= 1 && ctx <= MAX_CTX, "ctx {ctx} beyond the dense cap {MAX_CTX}");
        assert!(
            (1..=WIN_COLS).contains(&seq_cap),
            "seq_cap {seq_cap} beyond the {WIN_COLS}-slot window"
        );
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
        let cap = seq_cap as u64;
        let states_b = cap * n_gdn * GdnState::BYTES;
        let kv_b = cap * n_attn * ctx as u64 * 2 * 2 * 256 * 2; // f16 [cell][2][256] per plane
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
            + (cap * n_gdn * GdnStore::BYTES.iter().sum::<u64>()); // commit stores, one slot set per sequence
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
        let mut stores = Vec::with_capacity((cap * n_gdn) as usize);
        for _ in 0..cap * n_gdn {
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
            let cap = seq_cap as u64;
            let n_gdn = (N_LAYER as u64) / 4 * 3;
            let kv_b = (N_LAYER as u64) / 4 * ctx as u64 * 2 * 2 * 256 * 2;
            gpu.once(|r| {
                r.fill(buf, states - buf.addr, cap * n_gdn * GdnState::BYTES, 0);
                r.fill(buf, kv - buf.addr, cap * kv_b, 0);
            })?;
        }

        let step = gpu.buffer(Heap::Bar, step_bytes(seq_cap as u64))?;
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
            seq_cap,
            cmd_wbatch: Vec::new(),
            cmd_bflush: Default::default(),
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

}
fn f32w(w: &DeviceWeights, il: usize, name: &str) -> u64 {
    let t = w
        .get(&format!("blk.{il}.{name}.weight"))
        .unwrap_or_else(|| panic!("blk.{il}.{name}.weight"));
    assert_eq!(t.dims, vec![2048]);
    assert_eq!(t.ty, GgmlType::F32);
    t.addr
}
