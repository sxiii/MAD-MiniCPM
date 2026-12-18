//! Mixture of experts, decode (one token) (TODO 4.8, `research/01` §7).
//!
//! logits = W_router x (256, f32);  p = softmax(logits);  top-8 by p (lower index on ties);
//! w_n = p_n / max(Σ p_sel, 2^-14);  y_n = W_down,e · (silu(W_gate,e x) ⊙ W_up,e x)
//! shared: s = W_sh_down · (silu(W_sh_gate x) ⊙ W_sh_up x);  out = Σ w_n y_n + sigmoid(w_sg · x) s
//!
//! The selected expert ids stay on the device: the expert mat-vecs read them as data
//! ([`crate::matvec::Batch`] with `ids`), so a recorded command buffer replays for every token.
//! v0 is unfused: 12 dispatches, 5 barriers.

use crate::matvec::{Batch, MatVec};
use crate::weights::{DeviceTensor, DeviceWeights};
use gguf::GgmlType;
use gpu::{Args, Gpu, Kernel, Recorder, Result, kernels};

pub const N_EXPERT: u64 = 256;
pub const N_USED: u32 = 8;
pub const FF: u32 = 512;

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct RouteArgs {
    pub(crate) logits: u64,
    pub(crate) ids: u64,
    pub(crate) wts: u64,
}
unsafe impl Args for RouteArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct SwigluArgs {
    pub(crate) g: u64,
    pub(crate) u: u64,
    pub(crate) h: u64,
    pub(crate) n: u32,
    pub(crate) pad: u32,
}
unsafe impl Args for SwigluArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct CombineArgs {
    pub(crate) ys: u64,
    pub(crate) wts: u64,
    pub(crate) sh: u64,
    pub(crate) sg: u64,
    pub(crate) out: u64,
    pub(crate) sg_stride: u32,
    pub(crate) pad: u32,
    /// u32 per slot: its row in `ys`, or 0 = in place.
    pub(crate) map: u64,
}
unsafe impl Args for CombineArgs {}

/// One weight matrix: type, address, and (for expert tensors) bytes per expert.
#[derive(Clone, Copy, Debug)]
pub struct Mat {
    pub ty: GgmlType,
    pub addr: u64,
    pub stride: u64,
}

impl Mat {
    fn of(t: &DeviceTensor) -> Mat {
        let n = if t.dims.len() == 3 { t.dims[2] } else { 1 };
        assert_eq!(t.bytes % n, 0);
        Mat {
            ty: t.ty,
            addr: t.addr,
            stride: t.bytes / n,
        }
    }
}

/// Device addresses and types of one MoE layer's weights.
#[derive(Clone, Copy, Debug)]
pub struct MoeW {
    /// f32 256 × 2048.
    pub router: Mat,
    /// 256 experts × 512 × 2048.
    pub gate: Mat,
    pub up: Mat,
    /// 256 experts × 2048 × 512.
    pub down: Mat,
    /// 1 × 2048.
    pub sh_gate_inp: Mat,
    /// 512 × 2048.
    pub sh_gate: Mat,
    pub sh_up: Mat,
    /// 2048 × 512.
    pub sh_down: Mat,
    /// The `ffn_down_exps` adapter matrices (one pair per expert), if the loaded LoRA has them.
    pub down_lora: Option<crate::lora::LoraExperts>,
    /// The `ffn_down_shexp` adapter matrix, if the loaded LoRA has one.
    pub sh_lora: Option<crate::lora::LoraMat>,
}

impl MoeW {
    /// `prefix` = `blk.N`, N ≤ 40 (block 40 = the MTP block, same tensor names).
    pub fn from_weights(w: &DeviceWeights, prefix: &str) -> MoeW {
        let get = |s: &str, dims: &[u64]| {
            let t = w
                .get(&format!("{prefix}.{s}.weight"))
                .unwrap_or_else(|| panic!("{prefix}.{s}"));
            assert_eq!(t.dims, dims, "{prefix}.{s}");
            Mat::of(t)
        };
        let router = get("ffn_gate_inp", &[2048, 256]);
        assert_eq!(router.ty, GgmlType::F32);
        MoeW {
            router,
            gate: get("ffn_gate_exps", &[2048, 512, 256]),
            up: get("ffn_up_exps", &[2048, 512, 256]),
            down: get("ffn_down_exps", &[512, 2048, 256]),
            sh_gate_inp: get("ffn_gate_inp_shexp", &[2048]),
            sh_gate: get("ffn_gate_shexp", &[2048, 512]),
            sh_up: get("ffn_up_shexp", &[2048, 512]),
            sh_down: get("ffn_down_shexp", &[512, 2048]),
            down_lora: crate::lora::experts(
                w,
                &format!("{prefix}.ffn_down_exps.weight"),
                512,
                2048,
                256,
            ),
            sh_lora: crate::lora::dense(w, &format!("{prefix}.ffn_down_shexp.weight"), 512, 2048),
        }
    }
}

/// Scratch for one MoE evaluation (device addresses, 16-byte aligned). For a window of `cols` columns
/// every buffer holds `cols` copies back to back (`sgate`: one float per column, 4 fit).
#[derive(Clone, Copy, Debug)]
pub struct MoeScratch {
    /// f32[256]
    pub logits: u64,
    /// u32[8]
    pub ids: u64,
    /// f32[8]
    pub wts: u64,
    /// f32[8 × 512] routed gate, up, and swiglu outputs
    pub g: u64,
    pub u: u64,
    pub h: u64,
    /// f32[8 × 2048] routed expert outputs
    pub ys: u64,
    /// f32[512] shared gate, up, swiglu
    pub sg: u64,
    pub su: u64,
    pub sh: u64,
    /// f32[2048] shared expert output
    pub sy: u64,
    /// f32[1] shared expert gate logit (16 bytes reserved)
    pub sgate: u64,
}

impl MoeScratch {
    pub const BYTES: [u64; 12] = [
        256 * 4,
        8 * 4,
        8 * 4,
        8 * 512 * 4,
        8 * 512 * 4,
        8 * 512 * 4,
        8 * 2048 * 4,
        512 * 4,
        512 * 4,
        512 * 4,
        2048 * 4,
        16,
    ];
}

#[cfg(feature = "kernel-tuning")]
mod tune;

pub struct MoeKernels {
    #[cfg(feature = "kernel-tuning")]
    trials: tune::Routes,
    pub(crate) route: Kernel,
    pub(crate) swiglu: Kernel,
    /// `swiglu` writing f16 tiles for the prefill GEMM (`swiglu_pack16.comp`, TODO F11).
    pub(crate) swiglu_pack: Kernel,
    pub(crate) combine: Kernel,
    pub(crate) lora: crate::lora::LoraKernels,
}

impl MoeKernels {
    pub fn new(gpu: &Gpu) -> Result<MoeKernels> {
        Ok(MoeKernels {
            #[cfg(feature = "kernel-tuning")]
            trials: tune::Routes::new(gpu)?,
            route: gpu.kernel("moe_route", kernels::MOE_ROUTE, 32, &[])?,
            swiglu: gpu.kernel("swiglu", kernels::SWIGLU, 32, &[])?,
            swiglu_pack: gpu.kernel("swiglu_pack16", kernels::SWIGLU_PACK16, 32, &[])?,
            combine: gpu.kernel("moe_combine", kernels::MOE_COMBINE, 32, &[])?,
            lora: crate::lora::LoraKernels::new(gpu)?,
        })
    }

    fn swiglu(&self, r: &mut Recorder<'_>, g: u64, u: u64, h: u64, n: u32) {
        assert_eq!(n % 256, 0);
        r.dispatch(
            &self.swiglu,
            [n / 256, 1, 1],
            &SwigluArgs { g, u, h, n, pad: 0 },
        );
    }

    /// Records the MoE block for one token: reads `x` [2048], writes `out` [2048].
    /// Ends with the `out` write; the caller places the barrier before consumers.
    pub fn record(
        &self,
        r: &mut Recorder<'_>,
        mv: &MatVec,
        w: &MoeW,
        s: &MoeScratch,
        x: u64,
        out: u64,
    ) {
        self.record_cols(r, mv, w, s, x, out, 1)
    }

    /// [`MoeKernels::record`] for `cols` columns (1..=4, verify window, TODO 6.3): `x` and `out` are
    /// [cols][2048] and every scratch buffer holds `cols` copies back to back. The router and the shared
    /// expert use multi-column matvecs. The routed row kernels unpack each selected
    /// expert once for its matching columns, preserving each slot's dot-product order.
    #[allow(clippy::too_many_arguments)]
    pub fn record_cols(
        &self,
        r: &mut Recorder<'_>,
        mv: &MatVec,
        w: &MoeW,
        s: &MoeScratch,
        x: u64,
        out: u64,
        cols: u32,
    ) {
        self.record_parts(r, mv, w, s, x, out, cols, true, true)
    }

    /// [`MoeKernels::record_cols`] with either part left out (timing ablation, TODO B8): `routed` = router,
    /// routing and the routed experts, `shared` = the shared expert and its gate. Barriers and the
    /// combine stay; a left-out part's buffers keep their last values.
    #[allow(clippy::too_many_arguments)]
    pub fn record_parts(
        &self,
        r: &mut Recorder<'_>,
        mv: &MatVec,
        w: &MoeW,
        s: &MoeScratch,
        x: u64,
        out: u64,
        cols: u32,
        routed: bool,
        shared: bool,
    ) {
        // the routed-expert kernels serve at most 4 verification columns at once; wider windows
        // split their columns into groups of 4 below (the dense sections take any width)
        assert!((1..=16).contains(&cols), "1..=16 columns");
        // dense mat-vec for all columns: inputs k floats apart, outputs `rows` floats apart
        let one = |r: &mut Recorder<'_>, m: &Mat, k: u64, rows: u32, x: u64, y: u64| {
            mv.record_batch(
                r,
                m.ty,
                m.addr,
                k,
                rows,
                x,
                y,
                &Batch::cols(cols, k as u32, rows),
            )
        };
        // 1. everything that reads x
        if routed {
            one(r, &w.router, 2048, 256, x, s.logits);
        }
        if shared {
            one(r, &w.sh_gate, 2048, FF, x, s.sg);
            one(r, &w.sh_up, 2048, FF, x, s.su);
            one(r, &w.sh_gate_inp, 2048, 1, x, s.sgate);
        }
        r.barrier();
        // 2. routing; shared expert activation
        if routed {
            let route = &self.route;
            #[cfg(feature = "kernel-tuning")]
            let route = self.trials.current(route);
            r.dispatch(
                route,
                [cols, 1, 1],
                &RouteArgs {
                    logits: s.logits,
                    ids: s.ids,
                    wts: s.wts,
                },
            );
        }
        if shared {
            self.swiglu(r, s.sg, s.su, s.sh, cols * FF);
        }
        r.barrier();
        // 3. routed gate/up over the hit list; shared down
        // slot b = column b / 8, hit b % 8: reads x[b / 8], writes [b][512]. The routed-expert
        // kernels serve 4 verification columns at once (the 32-lane ballot owns 8 slots per
        // column, inc/expert_slots.glsl); a wider window runs its columns in groups of 4 — the
        // same weight traffic, one more launch per extra group (TODO K3 keeps the kernels ≤ 4).
        if routed {
            let mut c0 = 0u32;
            while c0 < cols {
                let gcols = (cols - c0).min(4);
                let goff = c0 as u64;
                let gu = |m: &Mat| Batch {
                    slots: gcols * N_USED,
                    expert_cols: gcols,
                    ids: s.ids + goff * N_USED as u64 * 4,
                    w_stride: m.stride,
                    x_stride: 2048,
                    y_stride: FF,
                    x_div: N_USED,
                    ..Batch::ONE
                };
                let gx = x + goff * 2048 * 4;
                let gy = goff * N_USED as u64 * FF as u64 * 4;
                mv.record_batch(r, w.gate.ty, w.gate.addr, 2048, FF, gx, s.g + gy, &gu(&w.gate));
                mv.record_batch(r, w.up.ty, w.up.addr, 2048, FF, gx, s.u + gy, &gu(&w.up));
                c0 += gcols;
            }
        }
        if shared {
            one(r, &w.sh_down, FF as u64, 2048, s.sh, s.sy);
            if let Some(l) = &w.sh_lora {
                self.lora
                    .dense_mat(r, l, s.sh, s.sy, FF, 2048, cols, FF, 2048);
            }
        }
        r.barrier();
        // 4. routed activation
        if routed {
            self.swiglu(r, s.g, s.u, s.h, cols * N_USED * FF);
        }
        r.barrier();
        // 5. routed down (the same groups of 4 columns as the gate/up above)
        if routed {
            let mut c0 = 0u32;
            while c0 < cols {
                let gcols = (cols - c0).min(4);
                let goff = c0 as u64;
                mv.record_batch(
                    r,
                    w.down.ty,
                    w.down.addr,
                    FF as u64,
                    2048,
                    s.h + goff * N_USED as u64 * FF as u64 * 4,
                    s.ys + goff * N_USED as u64 * 2048 * 4,
                    &Batch {
                        slots: gcols * N_USED,
                        expert_cols: gcols,
                        ids: s.ids + goff * N_USED as u64 * 4,
                        w_stride: w.down.stride,
                        x_stride: FF,
                        y_stride: 2048,
                        ..Batch::ONE
                    },
                );
                c0 += gcols;
            }
            // the lora path runs the whole window's slots in one call; it only exists where the
            // window is at most 4 columns wide (qwen4), so it needs no grouping
            if let Some(l) = &w.down_lora {
                self.lora
                    .expert_mat(r, l, s.h, s.ys, FF, 2048, cols * N_USED, FF, 2048, 1, s.ids);
            }
        }
        r.barrier();
        // 6. weighted sum + gated shared expert
        r.dispatch(
            &self.combine,
            [8, cols, 1],
            &CombineArgs {
                ys: s.ys,
                wts: s.wts,
                sh: s.sy,
                sg: s.sgate,
                out,
                sg_stride: 1,
                pad: 0,
                map: 0,
            },
        );
    }

    pub fn destroy(self, gpu: &Gpu) {
        #[cfg(feature = "kernel-tuning")]
        self.trials.destroy(gpu);
        self.lora.destroy(gpu);
        for k in [self.route, self.swiglu, self.swiglu_pack, self.combine] {
            gpu.destroy_kernel(k);
        }
    }
}
