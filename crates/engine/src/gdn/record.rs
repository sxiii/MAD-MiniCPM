//! GDN kernels and their recording (step, window).

use super::*;

/// One sequence's share of a verify window (TODO MA1, [`GdnKernels::record_window_seqs`]): its state
/// block and commit store, its step header (word 2 = columns of its previous window to commit) and its
/// columns `c0 .. c0 + cols` of the window scratch.
#[derive(Clone, Copy)]
pub struct GdnSeq<'a> {
    pub state: u64,
    pub store: &'a GdnStore,
    pub step: u64,
    pub c0: u32,
    pub cols: u32,
}

#[cfg(feature = "kernel-tuning")]
mod grid;
#[cfg(feature = "kernel-tuning")]
use grid::Grid;

pub struct GdnKernels {
    pub(crate) conv: Kernel,
    pub(crate) delta: Kernel,
    pub(crate) norm: Kernel,
    pub(crate) conv_win: Kernel,
    pub(crate) delta_win: Kernel,
    pub(crate) lora: crate::lora::LoraKernels,
    #[cfg(feature = "kernel-tuning")]
    trials: Vec<(String, Kernel, Grid)>,
    #[cfg(feature = "kernel-tuning")]
    active: Option<usize>,
}

impl GdnKernels {
    pub fn new(gpu: &Gpu) -> Result<GdnKernels> {
        let kernels = GdnKernels {
            #[cfg(feature = "kernel-tuning")]
            trials: Vec::new(),
            #[cfg(feature = "kernel-tuning")]
            active: None,
            conv: gpu.kernel("gdn_conv", kernels::GDN_CONV, 32, &[])?,
            delta: gpu.kernel("gdn_delta", kernels::GDN_DELTA, 32, &[])?,
            norm: gpu.kernel("gdn_gnorm", kernels::GDN_GNORM, 32, &[])?,
            conv_win: gpu.kernel("gdn_conv_win", kernels::GDN_CONV_WIN, 32, &[])?,
            delta_win: gpu.kernel("gdn_delta_win", kernels::GDN_DELTA_WIN, 32, &[])?,
            lora: crate::lora::LoraKernels::new(gpu)?,
        };
        #[cfg(feature = "kernel-tuning")]
        let kernels = {
            let mut k = kernels;
            if let Ok(name) = std::env::var("GDN_WIN") {
                k.select_delta(gpu, &name)?;
            }
            k
        };
        Ok(kernels)
    }

    /// Retain the pipelines for the entire sweep. Older recordings may still name them.
    #[cfg(feature = "kernel-tuning")]
    pub(crate) fn select_delta(&mut self, gpu: &Gpu, name: &str) -> Result<()> {
        self.active = if name == "base" {
            None
        } else if let Some(i) = self.trials.iter().position(|v| v.0 == name) {
            Some(i)
        } else {
            let (k, grid) = grid::build(gpu, name)?;
            self.trials.push((name.to_owned(), k, grid));
            Some(self.trials.len() - 1)
        };
        Ok(())
    }

    #[inline]
    fn window_delta(&self) -> (&Kernel, [u32; 3]) {
        #[cfg(feature = "kernel-tuning")]
        if let Some((_, kernel, Grid::Delta(groups))) = self.active.map(|i| &self.trials[i]) {
            return (kernel, [*groups, 32, 1]);
        }
        (&self.delta_win, [4, 32, 1])
    }

    #[inline]
    fn window_norm(&self) -> (&Kernel, u32) {
        #[cfg(feature = "kernel-tuning")]
        if let Some((_, kernel, Grid::Norm(groups))) = self.active.map(|i| &self.trials[i]) {
            return (kernel, *groups);
        }
        (&self.norm, 32)
    }

    /// Records one GDN layer for one token: reads `x` [2048], advances the state block at `state`,
    /// writes `out` [2048]. Ends with the `out` write; the caller places the barrier before consumers.
    #[allow(clippy::too_many_arguments)]
    pub fn record(
        &self,
        r: &mut Recorder<'_>,
        mv: &MatVec,
        w: &GdnW,
        s: &GdnScratch,
        eps: f32,
        state: u64,
        x: u64,
        out: u64,
    ) {
        assert_eq!(state % 16, 0);
        mv.record(r, w.qkvz_ty, w.qkvz, 2048, 12288, x, s.qkvz);
        mv.record(r, w.ba_ty, w.ba, 2048, 64, x, s.ba);
        r.barrier();
        r.dispatch(
            &self.conv,
            [64, 1, 1],
            &ConvArgs {
                qkv: s.qkvz,
                w: w.conv,
                win: GdnState::win(state),
                out: s.qkv,
                eps,
                pad: 0,
            },
        );
        r.barrier();
        r.dispatch(
            &self.delta,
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
            &self.norm,
            [32, 1, 1],
            &NormArgs {
                o: s.o,
                z: s.qkvz + 8192 * 4,
                gamma: w.norm,
                y: s.y,
                eps,
                zs: 0,
                gate: 0,
                pad2: 0,
                qkv: 0,
                ba: 0,
                st_qkv: 0,
                st_ba: 0,
            },
        );
        r.barrier();
        mv.record(r, w.out_ty, w.out, 4096, 2048, s.y, out);
        if let Some(l) = &w.out_lora {
            self.lora
                .dense_mat(r, l, s.y, out, 4096, 2048, 1, 4096, 2048);
        }
    }

    /// Records one GDN layer for a verify window of `cols` columns (1..=4, TODO 6.3 / 6.4): `x` / `out`
    /// are [cols][2048], the scratch buffers hold `cols` copies back to back. The state block is not
    /// advanced by this window: the kernels first commit the first `step word 2` columns of the previous
    /// window from `store` (lazy commit of the accepted prefix, one state read + write per layer and
    /// round), then run this window's columns on top in registers and leave their inputs in `store`.
    /// Each column is bit-identical to decoding the tokens one by one.
    #[allow(clippy::too_many_arguments)]
    pub fn record_window(
        &self,
        r: &mut Recorder<'_>,
        mv: &MatVec,
        w: &GdnW,
        s: &GdnScratch,
        eps: f32,
        state: u64,
        store: &GdnStore,
        step: u64,
        x: u64,
        out: u64,
        cols: u32,
    ) {
        let seq = GdnSeq {
            state,
            store,
            step,
            c0: 0,
            cols,
        };
        self.record_window_seqs(r, mv, w, s, eps, &[seq], x, out, cols)
    }

    /// [`GdnKernels::record_window`] for a window whose `cols` columns belong to several sequences
    /// (TODO MA1): the projections read the weights once for all columns; the conv, the delta rule and
    /// the store copy run once per sequence on its columns `c0 .. c0 + cols`, with its state block, its
    /// commit store and its step header (word 2 = its columns to commit). One sequence over all columns
    /// records exactly [`GdnKernels::record_window`]'s dispatches.
    #[allow(clippy::too_many_arguments)]
    pub fn record_window_seqs(
        &self,
        r: &mut Recorder<'_>,
        mv: &MatVec,
        w: &GdnW,
        s: &GdnScratch,
        eps: f32,
        seqs: &[GdnSeq<'_>],
        x: u64,
        out: u64,
        cols: u32,
    ) {
        use crate::matvec::Batch;
        assert!((1..=4).contains(&cols), "1..=4 columns");
        assert_eq!(seqs.iter().map(|q| q.cols).sum::<u32>(), cols);
        let bt = |rows: u32, k: u32| Batch::cols(cols, k, rows);
        mv.record_batch(
            r,
            w.qkvz_ty,
            w.qkvz,
            2048,
            12288,
            x,
            s.qkvz,
            &bt(12288, 2048),
        );
        // the three matvecs of the layer get their own timing labels (the recorded commands are
        // unchanged): round_profile and Timings::by_label can then split qkvz, beta/alpha and out
        r.relabel("gdn_qkvz");
        mv.record_batch(r, w.ba_ty, w.ba, 2048, 64, x, s.ba, &bt(64, 2048));
        r.relabel("gdn_ba");
        r.barrier();
        // the sequences' dispatches of one stage touch disjoint memory: no barrier between them
        for q in seqs {
            assert_eq!(q.state % 16, 0);
            let c0 = q.c0 as u64;
            r.dispatch(
                &self.conv_win,
                [64, 1, 1],
                &ConvWinArgs {
                    step: q.step,
                    qkv: s.qkvz + c0 * 12288 * 4,
                    w: w.conv,
                    win: GdnState::win(q.state),
                    out: s.qkv + c0 * 8192 * 4,
                    store: q.store.raw,
                    eps,
                    cols: q.cols,
                    stride: 12288,
                    pad: 0,
                },
            );
        }
        r.barrier();
        for q in seqs {
            let c0 = q.c0 as u64;
            let (delta, grid) = self.window_delta();
            r.dispatch(
                delta,
                grid,
                &DeltaWinArgs {
                    s: q.state,
                    step: q.step,
                    qkv: s.qkv + c0 * 8192 * 4,
                    ba: s.ba + c0 * 64 * 4,
                    st_qkv: q.store.qkv,
                    st_ba: q.store.ba,
                    dt_bias: w.dt_bias,
                    a: w.a,
                    o: s.o + c0 * 4096 * 4,
                    cols: q.cols,
                    pad: 0,
                },
            );
        }
        r.barrier();
        for q in seqs {
            let c0 = q.c0 as u64;
            let (norm, groups) = self.window_norm();
            r.dispatch(
                norm,
                [groups, q.cols, 1],
                &NormArgs {
                    o: s.o + c0 * 4096 * 4,
                    z: s.qkvz + 8192 * 4 + c0 * 12288 * 4,
                    gamma: w.norm,
                    y: s.y + c0 * 4096 * 4,
                    eps,
                    zs: 12288,
                    gate: 0,
                    pad2: 0,
                    qkv: s.qkv + c0 * 8192 * 4,
                    ba: s.ba + c0 * 64 * 4,
                    st_qkv: q.store.qkv,
                    st_ba: q.store.ba,
                },
            );
        }
        r.barrier();
        mv.record_batch(r, w.out_ty, w.out, 4096, 2048, s.y, out, &bt(2048, 4096));
        r.relabel("gdn_out");
        if let Some(l) = &w.out_lora {
            self.lora
                .dense_mat(r, l, s.y, out, 4096, 2048, cols, 4096, 2048);
        }
    }

    /// Records only the lazy commit of one layer (TODO 6.4): the first `step word 2` columns of the last
    /// window go from `store` into the state block (conv window and S). No barrier is needed between the
    /// two dispatches or between layers (disjoint memory).
    #[allow(clippy::too_many_arguments)]
    pub fn record_commit(
        &self,
        r: &mut Recorder<'_>,
        w: &GdnW,
        s: &GdnScratch,
        eps: f32,
        state: u64,
        store: &GdnStore,
        step: u64,
    ) {
        r.dispatch(
            &self.conv_win,
            [64, 1, 1],
            &ConvWinArgs {
                step,
                qkv: s.qkvz,
                w: w.conv,
                win: GdnState::win(state),
                out: s.qkv,
                store: store.raw,
                eps,
                cols: 0,
                stride: 12288,
                pad: 0,
            },
        );
        let (delta, grid) = self.window_delta();
        r.dispatch(
            delta,
            grid,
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
                cols: 0,
                pad: 0,
            },
        );
    }

    pub fn destroy(self, gpu: &Gpu) {
        #[cfg(feature = "kernel-tuning")]
        for (_, k, _) in self.trials {
            gpu.destroy_kernel(k);
        }
        for k in [
            self.conv,
            self.delta,
            self.norm,
            self.conv_win,
            self.delta_win,
        ] {
            gpu.destroy_kernel(k);
        }
        self.lora.destroy(gpu);
    }
}
