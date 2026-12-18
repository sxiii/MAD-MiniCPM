//! Output head and sampler on the GPU (TODO 4.10). Only the token id has to go back to the host.
//!
//! head:    final mixer (`output_hc`, [`crate::hc`]) → LM head mat-vec (Q6_K, 248,320 rows) → logits f32
//! sampler: llama.cpp's default chain with dry / typical / xtc / top-n-sigma / dynatemp off and min_keep 0
//!          (`src/llama-sampler.cpp`, `common/sampling.cpp`):
//!          penalties (last ≤ 64 tokens) → top_k → top_p → min_p → temperature → dist.
//!
//! Three dispatches, two barriers: penalties in place on the logits (1 workgroup) → stage 1: 61 workgroups
//! sort 4096 logits each and keep their 64 best → stage 2: one workgroup sorts those 3,904 candidates and
//! runs the chain on the best 64. Consequence: `top_k` must be 1..=64 (`top_k ≤ 0`, "whole vocabulary", is
//! cut to 64 candidates, which only matters when top_p needs more than 64 tokens).
//!
//! All per-token inputs (parameters, the uniform draw, the penalty history) live in [`SampleParams`] in a
//! host-visible buffer, so a recorded command buffer replays for every token and every request. The host
//! draws `rnd` from [`Mt19937`] exactly as llama.cpp's dist sampler does (`std::mt19937(seed)`,
//! `std::uniform_real_distribution<double>(0, 1)`, one draw per sampled token).

use crate::hc::{Hc, HcScratch, MixerW};
use crate::matvec::MatVec;
use crate::weights::DeviceWeights;
use gguf::GgmlType;
use gpu::{Args, Gpu, Kernel, Recorder, Result, kernels};

mod reference;
pub use reference::*;
mod mt19937;
pub use mt19937::*;
mod pick;
pub use pick::Pick;
mod forms;

pub const N_VOCAB: u32 = 248_320;
/// Logits per stage-1 workgroup (`SAMPLE_SLICE` in `kernels/inc/sample.glsl`).
pub const SLICE: u32 = 4096;
/// Candidates kept per workgroup and the largest supported top_k (`SAMPLE_KEEP`).
pub const KEEP: u32 = 64;
pub const MAX_HIST: usize = 64;

/// Sampler inputs, read by the GPU every token (296 bytes, `Params` in `kernels/sample_*.comp`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SampleParams {
    /// ≤ 0: greedy.
    pub temp: f32,
    /// 1..=64; ≤ 0 or > 64 means 64.
    pub top_k: i32,
    /// ≥ 1: off.
    pub top_p: f32,
    /// ≤ 0: off.
    pub min_p: f32,
    pub repeat: f32,
    pub freq: f32,
    pub present: f32,
    /// Number of valid `hist` entries (0 = penalties off).
    pub n_hist: u32,
    /// Uniform draw in [0, 1) for this token.
    pub rnd: f64,
    /// The last `n_hist` tokens (any order).
    pub hist: [u32; MAX_HIST],
}

impl SampleParams {
    /// The benchmark's sampling (`bench/PROTOCOL.md`, llama-swap route): temp 1.0, top_p 0.95, top_k 20,
    /// min_p 0, no penalties.
    pub fn bench() -> SampleParams {
        SampleParams {
            temp: 1.0,
            top_k: 20,
            top_p: 0.95,
            min_p: 0.0,
            repeat: 1.0,
            freq: 0.0,
            present: 0.0,
            n_hist: 0,
            rnd: 0.0,
            hist: [0; MAX_HIST],
        }
    }

    pub fn greedy() -> SampleParams {
        SampleParams {
            temp: 0.0,
            top_k: 1,
            top_p: 1.0,
            ..SampleParams::bench()
        }
    }

    /// llama.cpp disables the penalties sampler when all three are neutral.
    pub fn penalties_on(&self) -> bool {
        self.repeat != 1.0 || self.freq != 0.0 || self.present != 0.0
    }

    pub fn as_bytes(&self) -> &[u8] {
        // SAFETY: repr(C), plain old data, no padding (8 × 4 B, then the f64 at offset 32).
        unsafe {
            std::slice::from_raw_parts(
                self as *const _ as *const u8,
                std::mem::size_of::<SampleParams>(),
            )
        }
    }
}

/// What the GPU writes back (`Out` in `kernels/sample_pick.comp`, 528 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SampleOut {
    pub token: u32,
    /// Candidates left after the chain (1 for greedy).
    pub n: u32,
    /// Top-2 logit margin; written only by the greedy draft sampler ([`Sampler::record_argmax`]).
    pub margin: f32,
    /// The greedy draft sampler's second candidate (`pad1` in `kernels/sample_max2.comp`, TODO O1),
    /// `u32::MAX` when it had none; unwritten elsewhere. Read as [`Pick::alt`].
    pub pad: u32,
    /// Best first.
    pub ids: [u32; KEEP as usize],
    /// Final probabilities (after temperature), same order.
    pub probs: [f32; KEEP as usize],
}

impl SampleOut {
    pub const BYTES: u64 = std::mem::size_of::<SampleOut>() as u64;

    pub fn from_bytes(b: &[u8]) -> SampleOut {
        assert_eq!(b.len() as u64, Self::BYTES);
        // SAFETY: repr(C) plain old data of exactly this size; read_unaligned has no alignment needs.
        unsafe { std::ptr::read_unaligned(b.as_ptr() as *const SampleOut) }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PenArgs {
    logits: u64,
    prm: u64,
}
unsafe impl Args for PenArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct TopkArgs {
    logits: u64,
    cand: u64,
    n_vocab: u32,
    pad: u32,
}
unsafe impl Args for TopkArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct PickArgs {
    cand: u64,
    prm: u64,
    out: u64,
    n_cand: u32,
    pad: u32,
}
unsafe impl Args for PickArgs {}

/// Stage-1 workgroups for `n_vocab` logits.
pub fn groups(n_vocab: u32) -> u32 {
    n_vocab.div_ceil(SLICE)
}

/// Bytes of the candidate buffer (u64 keys) for `n_vocab` logits.
pub fn cand_bytes(n_vocab: u32) -> u64 {
    groups(n_vocab) as u64 * KEEP as u64 * 8
}

/// Device addresses and type of the output head.
#[derive(Clone, Copy, Debug)]
pub struct HeadW {
    pub mixer: MixerW,
    pub ty: GgmlType,
    pub w: u64,
}

impl HeadW {
    pub fn from_weights(w: &DeviceWeights) -> HeadW {
        let t = w.get("output.weight").expect("output.weight");
        assert_eq!(t.dims, vec![2048, N_VOCAB as u64]);
        HeadW {
            mixer: MixerW::from_weights(w, "output_hc"),
            ty: t.ty,
            w: t.addr,
        }
    }
}

pub struct Sampler {
    pen: Kernel,
    topk: Kernel,
    pick: Kernel,
    max1: Kernel,
    max2: Kernel,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Max2Args {
    cand: u64,
    out: u64,
    map: u64,
    groups: u32,
    pad: u32,
}
unsafe impl Args for Max2Args {}

impl Sampler {
    /// The sampler in the form the environment names ([`Sampler::select_from_env`]).
    pub fn new(gpu: &Gpu) -> Result<Sampler> {
        Self::with_select(gpu, Self::select_from_env())
    }

    /// Records the head: residual `res` [4 × 2048] → `mixed` [2048] (scratch) → `logits` [248,320].
    /// Ends with the `logits` write; the caller places the barrier.
    #[allow(clippy::too_many_arguments)]
    pub fn record_head(
        r: &mut Recorder<'_>,
        mv: &MatVec,
        hc: &Hc,
        w: &HeadW,
        s: &HcScratch,
        eps: f32,
        res: u64,
        mixed: u64,
        logits: u64,
    ) {
        hc.record_mix(r, mv, &w.mixer, s, eps, res, mixed, 0);
        r.barrier();
        mv.record(r, w.ty, w.w, 2048, N_VOCAB, mixed, logits);
    }

    /// Records the sampler over `logits` [n_vocab] (modified in place by the penalties).
    /// `prm` points to a [`SampleParams`], `out` to a [`SampleOut`], `cand` to [`cand_bytes`] of scratch.
    /// `penalties = false` skips the penalty dispatch (then `prm.n_hist` is ignored).
    #[allow(clippy::too_many_arguments)]
    pub fn record(
        &self,
        r: &mut Recorder<'_>,
        logits: u64,
        n_vocab: u32,
        cand: u64,
        prm: u64,
        out: u64,
        penalties: bool,
    ) {
        let g = groups(n_vocab);
        assert!(g * KEEP <= SLICE, "too many stage-1 candidates");
        assert_eq!(prm % 8, 0);
        if penalties {
            r.dispatch(&self.pen, [1, 1, 1], &PenArgs { logits, prm });
            r.barrier();
        }
        r.dispatch(
            &self.topk,
            [g, 1, 1],
            &TopkArgs {
                logits,
                cand,
                n_vocab,
                pad: 0,
            },
        );
        r.barrier();
        r.dispatch(
            &self.pick,
            [1, 1, 1],
            &PickArgs {
                cand,
                prm,
                out,
                n_cand: g * KEEP,
                pad: 0,
            },
        );
    }

    /// Greedy pick for the MTP drafts (TODO A5): the largest logit of `logits` [n_vocab] (lowest id on
    /// ties) as [`Sampler::record`] picks it at temperature 0, without the two sorts, plus the top-2
    /// margin in [`SampleOut::margin`]. `map` != 0: the logits are a shortlist head and `map` [n_vocab]
    /// turns the picked slot into a token id. Two dispatches, one barrier; `cand` as for `record`.
    pub fn record_argmax(
        &self,
        r: &mut Recorder<'_>,
        logits: u64,
        n_vocab: u32,
        cand: u64,
        out: u64,
        map: u64,
    ) {
        let g = groups(n_vocab);
        r.dispatch(
            &self.max1,
            [g, 1, 1],
            &TopkArgs {
                logits,
                cand,
                n_vocab,
                pad: 0,
            },
        );
        r.barrier();
        r.dispatch(
            &self.max2,
            [1, 1, 1],
            &Max2Args {
                cand,
                out,
                map,
                groups: g,
                pad: 0,
            },
        );
    }

    /// Records `cols` independent samplers (verify window, TODO 6.3) in three shared stages: column c
    /// reads `logits + c · n_vocab` floats, [`SampleParams`] at `prm + c · prm_stride`, uses the scratch
    /// at `cand + c ·` [`cand_bytes`] and writes its [`SampleOut`] to `out + c · out_stride`.
    #[allow(clippy::too_many_arguments)]
    pub fn record_cols(
        &self,
        r: &mut Recorder<'_>,
        logits: u64,
        n_vocab: u32,
        cand: u64,
        prm: u64,
        prm_stride: u64,
        out: u64,
        out_stride: u64,
        cols: u32,
    ) {
        let g = groups(n_vocab);
        assert!(g * KEEP <= SLICE, "too many stage-1 candidates");
        assert_eq!((prm % 8, prm_stride % 8), (0, 0));
        let col = |c: u32| {
            let c = c as u64;
            (
                logits + c * n_vocab as u64 * 4,
                cand + c * cand_bytes(n_vocab),
                prm + c * prm_stride,
                out + c * out_stride,
            )
        };
        for c in 0..cols {
            let (logits, _, prm, _) = col(c);
            r.dispatch(&self.pen, [1, 1, 1], &PenArgs { logits, prm });
        }
        r.barrier();
        for c in 0..cols {
            let (logits, cand, _, _) = col(c);
            r.dispatch(
                &self.topk,
                [g, 1, 1],
                &TopkArgs {
                    logits,
                    cand,
                    n_vocab,
                    pad: 0,
                },
            );
        }
        r.barrier();
        for c in 0..cols {
            let (_, cand, prm, out) = col(c);
            r.dispatch(
                &self.pick,
                [1, 1, 1],
                &PickArgs {
                    cand,
                    prm,
                    out,
                    n_cand: g * KEEP,
                    pad: 0,
                },
            );
        }
    }

    pub fn destroy(self, gpu: &Gpu) {
        for k in [self.pen, self.topk, self.pick, self.max1, self.max2] {
            gpu.destroy_kernel(k);
        }
    }
}

#[cfg(test)]
mod tests;
