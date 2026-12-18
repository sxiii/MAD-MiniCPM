//! Token embedding + stream init and the layer-1 PLE injection, decode (one token) (TODO 4.11,
//! `research/01` §3).
//!
//! embed:  res[s] = dequant(token_embd[tok]) for the 4 streams (Q5_K row, token id = step word 1)
//! PLE:    key = W_key · e_ple (8192), value = W_value · e_ple (2048), e_ple = the gathered n-gram
//!         embedding of this position (host, [`model::ple`]); per stream: gate from rms-normed key and
//!         residual, gated value, rms-normed conv input, dilated causal conv (taps t-9, t-6, t-3, t) + SiLU;
//!         res[s] += gated + conv. The conv history (9 × 8192) lives on the device.
//!
//! 4 dispatches, 2 barriers (embed, then key ‖ value → mix).

use crate::matvec::MatVec;
use crate::weights::DeviceWeights;
use gguf::GgmlType;
use gpu::{Args, Gpu, Kernel, Recorder, Result, kernels};

/// Bytes of the PLE conv history.
pub const WIN_BYTES: u64 = 9 * 8192 * 4;

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct EmbedArgs {
    pub(crate) step: u64,
    pub(crate) emb: u64,
    pub(crate) res: u64,
}
unsafe impl Args for EmbedArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct MixArgs {
    pub(crate) key: u64,
    pub(crate) value: u64,
    pub(crate) res: u64,
    pub(crate) nk: u64,
    pub(crate) nq: u64,
    pub(crate) nc: u64,
    pub(crate) cw: u64,
    pub(crate) win: u64,
    pub(crate) eps: f32,
    pub(crate) pad: u32,
}
unsafe impl Args for MixArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct MixWinArgs {
    pub(crate) step: u64,
    pub(crate) key: u64,
    pub(crate) value: u64,
    pub(crate) res: u64,
    pub(crate) nk: u64,
    pub(crate) nq: u64,
    pub(crate) nc: u64,
    pub(crate) cw: u64,
    pub(crate) win: u64,
    pub(crate) store: u64,
    pub(crate) eps: f32,
    pub(crate) cols: u32,
}
unsafe impl Args for MixWinArgs {}

/// One sequence's share of a verify window (TODO MA1, [`PleKernels::record_ple_window_seqs`]): its step
/// header (word 2 = columns to commit), conv history and store, and its columns `c0 .. c0 + cols`.
#[derive(Clone, Copy)]
pub struct PleSeq {
    pub step: u64,
    pub win: u64,
    pub store: u64,
    pub c0: u32,
    pub cols: u32,
}

/// Bytes of the PLE window store: the conv inputs of the last verify window, f32[4][8192].
pub const STORE_BYTES: u64 = 4 * 8192 * 4;

/// Device addresses of the token embedding and the layer-1 PLE weights.
#[derive(Clone, Copy, Debug)]
pub struct PleW {
    /// Q5_K [2048 × 248320].
    pub emb: u64,
    pub key_ty: GgmlType,
    /// 8192 × 2048
    pub key: u64,
    pub value_ty: GgmlType,
    /// 2048 × 2048
    pub value: u64,
    /// f32 [8192] each
    pub nk: u64,
    pub nq: u64,
    pub nc: u64,
    /// f16 [8192 × 4]
    pub conv: u64,
}

impl PleW {
    pub fn from_weights(w: &DeviceWeights) -> PleW {
        let t = |n: &str| w.get(n).unwrap_or_else(|| panic!("{n}"));
        let f32t = |n: &str| {
            let x = t(n);
            assert_eq!((x.ty, x.dims.clone()), (GgmlType::F32, vec![8192]), "{n}");
            x.addr
        };
        let (te, pk, pv, pc) = (
            t("token_embd.weight"),
            t("blk.1.ple_key.weight"),
            t("blk.1.ple_value.weight"),
            t("blk.1.ple_conv1d.weight"),
        );
        assert_eq!(
            (te.ty, te.dims.clone()),
            (GgmlType::Q5_K, vec![2048, 248_320])
        );
        assert_eq!(pk.dims, vec![2048, 8192]);
        assert_eq!(pv.dims, vec![2048, 2048]);
        assert_eq!((pc.ty, pc.dims.clone()), (GgmlType::F16, vec![4, 8192]));
        PleW {
            emb: te.addr,
            key_ty: pk.ty,
            key: pk.addr,
            value_ty: pv.ty,
            value: pv.addr,
            nk: f32t("blk.1.ple_norm_key.weight"),
            nq: f32t("blk.1.ple_norm_query.weight"),
            nc: f32t("blk.1.ple_norm_conv.weight"),
            conv: pc.addr,
        }
    }
}

/// Scratch for the PLE projections (16-byte aligned).
#[derive(Clone, Copy, Debug)]
pub struct PleScratch {
    /// f32[8192]
    pub key: u64,
    /// f32[2048]
    pub value: u64,
}

impl PleScratch {
    pub const BYTES: [u64; 2] = [8192 * 4, 2048 * 4];
}

pub struct PleKernels {
    pub(crate) embed: Kernel,
    pub(crate) mix: Kernel,
    pub(crate) mix_win: Kernel,
}

impl PleKernels {
    pub fn new(gpu: &Gpu) -> Result<PleKernels> {
        Ok(PleKernels {
            embed: gpu.kernel("embed", kernels::EMBED, 32, &[])?,
            mix: gpu.kernel("ple_mix", kernels::PLE_MIX, 32, &[])?,
            mix_win: gpu.kernel("ple_mix_win", kernels::PLE_MIX_WIN, 32, &[])?,
        })
    }

    /// Records `res` [4 × 2048] = 4 copies of the embedding of the token in word 1 of `step`.
    pub fn record_embed(&self, r: &mut Recorder<'_>, w: &PleW, step: u64, res: u64) {
        self.record_embed_cols(r, w, step, res, 1)
    }

    /// [`PleKernels::record_embed`] for `cols` columns: the token of column c is word 1 + c of `step`,
    /// `res` is [cols][4 × 2048].
    pub fn record_embed_cols(
        &self,
        r: &mut Recorder<'_>,
        w: &PleW,
        step: u64,
        res: u64,
        cols: u32,
    ) {
        r.dispatch(
            &self.embed,
            [8, cols, 1],
            &EmbedArgs {
                step,
                emb: w.emb,
                res,
            },
        );
    }

    /// Records the PLE injection: reads the gathered embedding `e` [2048] and `res`, adds to `res`,
    /// advances the conv history at `win`. Ends with the `res` write.
    #[allow(clippy::too_many_arguments)]
    pub fn record_ple(
        &self,
        r: &mut Recorder<'_>,
        mv: &MatVec,
        w: &PleW,
        s: &PleScratch,
        eps: f32,
        e: u64,
        win: u64,
        res: u64,
    ) {
        mv.record(r, w.key_ty, w.key, 2048, 8192, e, s.key);
        mv.record(r, w.value_ty, w.value, 2048, 2048, e, s.value);
        r.barrier();
        r.dispatch(
            &self.mix,
            [4, 1, 1],
            &MixArgs {
                key: s.key,
                value: s.value,
                res,
                nk: w.nk,
                nq: w.nq,
                nc: w.nc,
                cw: w.conv,
                win,
                eps,
                pad: 0,
            },
        );
    }

    /// Records the PLE injection for a verify window of `cols` columns (TODO 6.3 / 6.4): `e` is
    /// [cols][2048], `res` [cols][8192], the scratch holds `cols` copies. The conv history at `win` is not
    /// advanced by this window; the kernel first commits the first `step word 2` columns of the previous
    /// window from `store` ([`STORE_BYTES`]) and leaves this window's conv inputs there.
    #[allow(clippy::too_many_arguments)]
    pub fn record_ple_window(
        &self,
        r: &mut Recorder<'_>,
        mv: &MatVec,
        w: &PleW,
        s: &PleScratch,
        eps: f32,
        step: u64,
        e: u64,
        win: u64,
        store: u64,
        res: u64,
        cols: u32,
    ) {
        let seq = PleSeq {
            step,
            win,
            store,
            c0: 0,
            cols,
        };
        self.record_ple_window_seqs(r, mv, w, s, eps, &[seq], e, res, cols)
    }

    /// [`PleKernels::record_ple_window`] for a window whose columns belong to several sequences (TODO
    /// MA1): the key / value mat-vecs once over all columns, `ple_mix_win` once per sequence on its
    /// columns with its conv history, its store and its step header.
    #[allow(clippy::too_many_arguments)]
    pub fn record_ple_window_seqs(
        &self,
        r: &mut Recorder<'_>,
        mv: &MatVec,
        w: &PleW,
        s: &PleScratch,
        eps: f32,
        seqs: &[PleSeq],
        e: u64,
        res: u64,
        cols: u32,
    ) {
        use crate::matvec::Batch;
        assert_eq!(seqs.iter().map(|q| q.cols).sum::<u32>(), cols);
        mv.record_batch(
            r,
            w.key_ty,
            w.key,
            2048,
            8192,
            e,
            s.key,
            &Batch::cols(cols, 2048, 8192),
        );
        mv.record_batch(
            r,
            w.value_ty,
            w.value,
            2048,
            2048,
            e,
            s.value,
            &Batch::cols(cols, 2048, 2048),
        );
        r.barrier();
        for q in seqs {
            let c0 = q.c0 as u64;
            r.dispatch(
                &self.mix_win,
                [4, 1, 1],
                &MixWinArgs {
                    step: q.step,
                    key: s.key + c0 * 8192 * 4,
                    value: s.value + c0 * 2048 * 4,
                    res: res + c0 * 8192 * 4,
                    nk: w.nk,
                    nq: w.nq,
                    nc: w.nc,
                    cw: w.conv,
                    win: q.win,
                    store: q.store,
                    eps,
                    cols: q.cols,
                },
            );
        }
    }

    /// Records only the lazy commit of the PLE conv history (TODO 6.4): the first `step word 2` columns
    /// of the last window go from `store` into `win`.
    pub fn record_commit(
        &self,
        r: &mut Recorder<'_>,
        w: &PleW,
        s: &PleScratch,
        step: u64,
        win: u64,
        store: u64,
    ) {
        r.dispatch(
            &self.mix_win,
            [4, 1, 1],
            &MixWinArgs {
                step,
                key: s.key,
                value: s.value,
                res: 0,
                nk: w.nk,
                nq: w.nq,
                nc: w.nc,
                cw: w.conv,
                win,
                store,
                eps: 0.0,
                cols: 0,
            },
        );
    }

    pub fn destroy(self, gpu: &Gpu) {
        gpu.destroy_kernel(self.embed);
        gpu.destroy_kernel(self.mix);
        gpu.destroy_kernel(self.mix_win);
    }
}
