//! Hyper-connection mixer and combine (TODO 4.6, `research/01` §4), decode (one token).
//!
//! mix:     xn = rms per stream · gamma;  li = W_down(+inject) · xn;  lo = silu(li[..256] / 4);
//!          inj = li[256..] / 4;  g = W_up · lo;  mixed = mean_s xn · sigmoid(g)
//! combine: res[:, s] += out · 2 sigmoid(inj[s])
//!
//! v0 is unfused: 5 dispatches per mixer (norm, mat-vec, act, mat-vec, mix) + 1 for combine.

use crate::matvec::{MatVec, unit_weights};
use crate::weights::DeviceWeights;
use gguf::GgmlType;
use gpu::{Args, Gpu, Kernel, Recorder, Result, kernels};

mod fused;
pub use fused::*;

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct NormArgs {
    pub(crate) res: u64,
    pub(crate) gamma: u64,
    pub(crate) xn: u64,
    pub(crate) eps: f32,
    pub(crate) pad: u32,
}
unsafe impl Args for NormArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct ActArgs {
    pub(crate) li: u64,
    pub(crate) lo: u64,
    pub(crate) inj: u64,
    pub(crate) n_inj: u32,
    pub(crate) pad: u32,
}
unsafe impl Args for ActArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct Ptr3 {
    a: u64,
    b: u64,
    c: u64,
}
unsafe impl Args for Ptr3 {}

/// Device addresses and types of one mixer's weights.
#[derive(Clone, Copy, Debug)]
pub struct MixerW {
    /// f32 gamma [2048 × 4], stream-major.
    pub norm: u64,
    pub down_ty: GgmlType,
    /// Rows 0..256 down, then `n_inj` inject rows (260 for block mixers, 256 for the final mixer).
    pub down: u64,
    pub n_inj: u32,
    pub up_ty: GgmlType,
    /// 8192 × 256.
    pub up: u64,
}

impl MixerW {
    /// Bytes of the down(+inject) and up matrices.
    pub fn bytes(&self) -> (u64, u64) {
        (
            (256 + self.n_inj as u64) * self.down_ty.row_bytes(8192),
            8192 * self.up_ty.row_bytes(256),
        )
    }

    /// `prefix` = `blk.N.hc_attn`, `blk.N.hc_ffn`, `blk.40.nextn.hc_head` or `output_hc`.
    pub fn from_weights(w: &DeviceWeights, prefix: &str) -> MixerW {
        let get = |s: &str| {
            w.get(&format!("{prefix}_{s}.weight"))
                .unwrap_or_else(|| panic!("{prefix}_{s}"))
        };
        let norm = get("norm");
        assert_eq!(norm.ty, GgmlType::F32);
        let (down, n_inj) = match w.get(&format!("{prefix}_down_inject.weight")) {
            Some(t) => (t, 4),
            None => (get("down"), 0),
        };
        assert_eq!(down.dims, vec![8192, 256 + n_inj as u64]);
        let up = get("up");
        assert_eq!(up.dims, vec![256, 8192]);
        MixerW {
            norm: norm.addr,
            down_ty: down.ty,
            down: down.addr,
            n_inj,
            up_ty: up.ty,
            up: up.addr,
        }
    }
}

/// Scratch for one mixer evaluation (device addresses, 16-byte aligned).
#[derive(Clone, Copy, Debug)]
pub struct HcScratch {
    /// f32[8192]
    pub xn: u64,
    /// f32[260]
    pub li: u64,
    /// f32[256]
    pub lo: u64,
    /// f32[8192]
    pub g: u64,
}

impl HcScratch {
    pub const BYTES: [u64; 4] = [8192 * 4, 260 * 4, 256 * 4, 8192 * 4];
}

pub struct Hc {
    pub(crate) norm: Kernel,
    pub(crate) act: Kernel,
    pub(crate) mix: Kernel,
    pub(crate) combine: Kernel,
}

impl Hc {
    pub fn new(gpu: &Gpu) -> Result<Hc> {
        Ok(Hc {
            norm: gpu.kernel("hc_norm", kernels::HC_NORM, 32, &[])?,
            act: gpu.kernel("hc_act", kernels::HC_ACT, 32, &[])?,
            mix: gpu.kernel("hc_mix", kernels::HC_MIX, 32, &[])?,
            combine: gpu.kernel("hc_combine", kernels::HC_COMBINE, 32, &[])?,
        })
    }

    /// Records the mixer: reads `res` [8192], writes `mixed` [2048] and (if `w.n_inj > 0`) `inj` [4].
    /// Ends with the `mixed` write; the caller places the barrier before consumers.
    #[allow(clippy::too_many_arguments)]
    pub fn record_mix(
        &self,
        r: &mut Recorder<'_>,
        mv: &MatVec,
        w: &MixerW,
        s: &HcScratch,
        eps: f32,
        res: u64,
        mixed: u64,
        inj: u64,
    ) {
        r.dispatch(
            &self.norm,
            [4, 1, 1],
            &NormArgs {
                res,
                gamma: w.norm,
                xn: s.xn,
                eps,
                pad: 0,
            },
        );
        r.barrier();
        mv.record(r, w.down_ty, w.down, 8192, 256 + w.n_inj, s.xn, s.li);
        r.barrier();
        r.dispatch(
            &self.act,
            [1, 1, 1],
            &ActArgs {
                li: s.li,
                lo: s.lo,
                inj,
                n_inj: w.n_inj,
                pad: 0,
            },
        );
        r.barrier();
        mv.record(r, w.up_ty, w.up, 256, 8192, s.lo, s.g);
        r.barrier();
        r.dispatch(
            &self.mix,
            [8, 1, 1],
            &Ptr3 {
                a: s.xn,
                b: s.g,
                c: mixed,
            },
        );
    }

    /// Records `res[:, s] += out · 2 sigmoid(inj[s])`.
    pub fn record_combine(&self, r: &mut Recorder<'_>, res: u64, out: u64, inj: u64) {
        r.dispatch(
            &self.combine,
            [32, 1, 1],
            &Ptr3 {
                a: res,
                b: out,
                c: inj,
            },
        );
    }

    pub fn destroy(self, gpu: &Gpu) {
        for k in [self.norm, self.act, self.mix, self.combine] {
            gpu.destroy_kernel(k);
        }
    }
}

/// Push block of `kernels/prefetch.comp`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct PrefetchArgs {
    pub(crate) src: u64,
    pub(crate) sink: u64,
    pub(crate) n16: u32,
    pub(crate) per: u32,
}
unsafe impl Args for PrefetchArgs {}

/// Cache warm-up: records a read of `[addr, addr + bytes)` so a later dependent kernel hits L2 / the
/// Infinity Cache. Record it without a barrier next to work it does not depend on.
pub struct Prefetch {
    k: Kernel,
}

impl Prefetch {
    pub fn new(gpu: &Gpu) -> Result<Prefetch> {
        Ok(Prefetch {
            k: gpu.kernel("prefetch", kernels::PREFETCH, 32, &[])?,
        })
    }

    /// `sink` = any 4 writable bytes (never written in practice).
    pub fn record(&self, r: &mut Recorder<'_>, addr: u64, bytes: u64, sink: u64) {
        let a = addr & !15;
        let n16 = ((addr + bytes - a).div_ceil(16)) as u32;
        let per = 8u32;
        let groups = n16.div_ceil(256 * per).max(1);
        r.dispatch(
            &self.k,
            [groups, 1, 1],
            &PrefetchArgs {
                src: a,
                sink,
                n16,
                per,
            },
        );
    }

    pub fn destroy(self, gpu: &Gpu) {
        gpu.destroy_kernel(self.k);
    }
}
