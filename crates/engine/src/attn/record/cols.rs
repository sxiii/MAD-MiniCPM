//! The attention layer of a decode step, for one token or a verify window.

use super::*;

impl AttnKernels {
    /// Records one attention layer for the token whose position is word 0 of `step`: reads `x` [2048],
    /// appends to `cache`, writes `out` [2048]. `rope_base` is `rope.freq_base`. Ends with the `out`
    /// write; the caller places the barrier before consumers.
    #[allow(clippy::too_many_arguments)]
    pub fn record(
        &self,
        r: &mut Recorder<'_>,
        mv: &MatVec,
        w: &AttnW,
        s: &AttnScratch,
        cache: &AttnCache,
        eps: f32,
        rope_base: f32,
        step: u64,
        x: u64,
        out: u64,
    ) {
        self.record_cols(r, mv, w, s, cache, eps, rope_base, step, x, out, 1)
    }

    /// [`AttnKernels::record`] for a verify window of `cols` columns (1..=4, TODO 6.3): column c is the
    /// token at position `step word 0 + c`; `x` / `out` are [cols][2048] and every scratch buffer holds
    /// `cols` copies back to back. All columns append their K/V cells, raw keys and closed blocks first;
    /// column c then scores only the blocks complete at its position and attends only cells up to it, so
    /// each column is bit-identical to decoding the tokens one by one. Nothing needs undoing when later
    /// columns are rejected: their cells are rewritten before any accepted token can read them.
    #[allow(clippy::too_many_arguments)]
    pub fn record_cols(
        &self,
        r: &mut Recorder<'_>,
        mv: &MatVec,
        w: &AttnW,
        s: &AttnScratch,
        cache: &AttnCache,
        eps: f32,
        rope_base: f32,
        step: u64,
        x: u64,
        out: u64,
        cols: u32,
    ) {
        let seq = AttnSeq {
            cache,
            step,
            c0: 0,
            cols,
            mpos: self.mpos,
        };
        self.record_cols_seqs(r, mv, w, s, &[seq], eps, rope_base, x, out, cols)
    }

    /// [`AttnKernels::record_cols`] for a window whose `cols` columns belong to several sequences (TODO
    /// MA1): the projections, the merge of the partials and the output mat-vec once over all columns;
    /// cache append, scores, top-k, promotion and the sparse attention once per sequence on its columns
    /// `c0 .. c0 + cols`, with its cache and its step header (word 0 = the position of its first
    /// column). One sequence over all columns records exactly `record_cols`'s dispatches.
    #[allow(clippy::too_many_arguments)]
    pub fn record_cols_seqs(
        &self,
        r: &mut Recorder<'_>,
        mv: &MatVec,
        w: &AttnW,
        s: &AttnScratch,
        seqs: &[AttnSeq<'_>],
        eps: f32,
        rope_base: f32,
        x: u64,
        out: u64,
        cols: u32,
    ) {
        use crate::matvec::Batch;
        assert!((1..=4).contains(&cols), "1..=4 columns");
        assert_eq!(seqs.iter().map(|q| q.cols).sum::<u32>(), cols);
        let ctx = seqs[0].cache.ctx;
        for q in seqs {
            // the columns' score arrays lie `ctx / 4` floats apart in the scratch
            assert_eq!(q.cache.ctx, ctx, "caches of one size");
            assert_eq!(q.cache.ctx % 256, 0);
            assert_eq!(
                q.cache.spec_hot(),
                self.hot,
                "kernels built for another ring size"
            );
        }
        let blocks = ctx / 4;
        let proj = |r: &mut Recorder<'_>, m: &Mat, rows: u32, y: u64| {
            mv.record_batch(
                r,
                m.ty,
                m.addr,
                2048,
                rows,
                x,
                y,
                &Batch::cols(cols, 2048, rows),
            )
        };
        // same expression as `reference::ops::rope_cache` (n_rot = 64)
        let rope_scale = rope_base.powf(-2.0 / 64.0);
        proj(r, &w.q, 8192, s.qf);
        proj(r, &w.k, 512, s.kf);
        proj(r, &w.v, 512, s.vf);
        proj(r, &w.ik, 128, s.ikf);
        proj(r, &w.iq, 512, s.iqf);
        r.barrier();
        // the sequences' dispatches of one stage touch disjoint memory: no barrier between them
        for q in seqs {
            let (c0, cache) = (q.c0 as u64, q.cache);
            r.dispatch(
                self.prep_k(cache.q8),
                [23, q.cols, 1],
                &PrepArgs {
                    step: q.step + STEP_POS,
                    qf: s.qf + c0 * 8192 * 4,
                    kf: s.kf + c0 * 512 * 4,
                    vf: s.vf + c0 * 512 * 4,
                    ikf: s.ikf + c0 * 128 * 4,
                    iqf: s.iqf + c0 * 512 * 4,
                    qn: w.q_norm,
                    kn: w.k_norm,
                    iqn: w.iq_norm,
                    ikn: w.ik_norm,
                    q: s.q + c0 * 4096 * 4,
                    iq: s.iq + c0 * 512 * 4,
                    kc: cache.k(),
                    vc: cache.v(),
                    ring: cache.ring(),
                    pooled: cache.pooled(),
                    eps,
                    rope_scale,
                    mpos: q.mpos,
                },
            );
        }
        r.barrier();
        let scan = if self.single_pass() {
            blocks.min(32768)
        } else {
            blocks
        };
        // a sequence's selection: `TOP_BLOCKS + 4` words per column
        let sel_at = |c0: u64| c0 * (TOP_BLOCKS as u64 + 4) * 4;
        let score_at = |c0: u64| c0 * blocks as u64 * 4;
        for q in seqs {
            let c0 = q.c0 as u64;
            self.record_score_grid(
                r,
                q.step + STEP_POS,
                s.iq + c0 * 512 * 4,
                q.cache.pooled(),
                s.score + score_at(c0),
                blocks,
                scan,
                q.cols,
                self.win_score || (self.win_deep && self.hot != 0 && !self.shallow()),
            );
        }
        r.barrier();
        if let [q] = seqs {
            self.record_topk_tier(r, q.step + STEP_POS, s.score, s.sel, s.nsel(), blocks, cols);
        } else {
            // the sliced top-k has a barrier of its own: one sequence after the other
            for (i, q) in seqs.iter().enumerate() {
                let c0 = q.c0 as u64;
                if i > 0 && !self.single_pass() && blocks > 32768 {
                    r.barrier();
                }
                self.record_topk_tier(
                    r,
                    q.step + STEP_POS,
                    s.score + score_at(c0),
                    s.sel + sel_at(c0),
                    s.nsel() + sel_at(c0),
                    blocks,
                    q.cols,
                );
            }
        }
        r.barrier();
        // slot cache (TODO T3): the selected cold blocks get their slots before they are read
        let deep_slots = |cache: &AttnCache| cache.slots != 0 && !self.shallow();
        if seqs.iter().any(|q| deep_slots(q.cache)) {
            for q in seqs {
                let c0 = q.c0 as u64;
                let (st, sel, nsel) =
                    (q.step + STEP_POS, s.sel + sel_at(c0), s.nsel() + sel_at(c0));
                self.record_promote(r, st, sel, nsel, q.cache, q.cols);
            }
            r.barrier();
        }
        for q in seqs {
            let (c0, cache) = (q.c0 as u64, q.cache);
            self.record_sparse_at(
                r,
                q.step + STEP_POS,
                s.sel + sel_at(c0),
                s.nsel() + sel_at(c0),
                s.q + c0 * 4096 * 4,
                (cache.k(), cache.v(), cache.q8),
                (cache.hk(), cache.hv()),
                if deep_slots(cache) {
                    cache.slot_args()
                } else {
                    (0, 0, 0)
                },
                s.part + c0 * 16 * N_CHUNKS as u64 * PART_FLOATS * 4,
                q.cols,
            );
        }
        r.barrier();
        self.record_combine(r, s.part, s.qf, s.o, cols);
        r.barrier();
        mv.record_batch(
            r,
            w.out.ty,
            w.out.addr,
            4096,
            2048,
            s.o,
            out,
            &Batch::cols(cols, 4096, 2048),
        );
        if let Some(l) = &w.out_lora {
            self.lora
                .dense_mat(r, l, s.o, out, 4096, 2048, cols, 4096, 2048);
        }
    }
}

/// One sequence's share of a verify window (TODO MA1, [`AttnKernels::record_cols_seqs`]): its cache,
/// its step header (word 0 = the position of its first column) and its columns `c0 .. c0 + cols` of
/// the window scratch.
#[derive(Clone, Copy)]
pub struct AttnSeq<'a> {
    pub cache: &'a AttnCache,
    pub step: u64,
    pub c0: u32,
    pub cols: u32,
    /// Its M-RoPE table ([`AttnKernels::mpos`]; 0 for the text forms).
    pub mpos: u64,
}
