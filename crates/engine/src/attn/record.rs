//! Attention kernels and their recording.

use super::*;
mod cols;
#[cfg(feature = "kernel-tuning")]
mod tune;
pub use cols::AttnSeq;

pub struct AttnKernels {
    #[cfg(feature = "kernel-tuning")]
    pub(super) trials: tune::Trials,
    #[cfg(all(feature = "xtx-sparse", not(feature = "kernel-tuning")))]
    pub(super) xtx: Option<super::sparse::XtxSparse>,
    /// `[F16 cache, Q8_0 cache]` variants.
    pub(crate) prep: [Kernel; 2],
    pub(crate) score: Kernel,
    /// `attn_score_win` for 1 … 4 columns (TODO Q6): the scores of a decode window in one grid.
    pub(crate) score_win: [Kernel; 4],
    /// `pf_iq16` / `pf_attn_score` (TODO F6): the scores of a prefill round as one WMMA product,
    /// `[single f16 queries, split queries]`.
    pub(crate) iq16: [Kernel; 2],
    pub(crate) score_mm: [Kernel; 2],
    pub(crate) topk: Kernel,
    /// `attn_topk_wide` (TODO Q7): the top-k of any number of blocks in one workgroup: the slow, simple
    /// form the sliced one is tested against.
    pub(crate) topk_wide: Kernel,
    /// `attn_topk_wide1` / `attn_topk_wide2` (TODO Q7): the top-k of more than 32,768 blocks (contexts
    /// above 131072) as a top-k per slice of 32,768 blocks and a merge. Consumes the score array.
    pub(crate) topk_sliced: [Kernel; 2],
    pub(crate) sparse: [Kernel; 2],
    pub(crate) combine: Kernel,
    /// `ATTN_XP=1` (TODO K4): `topk` / `combine` are the first forms (`kernels/xp_attn_*.comp`), the same
    /// bits (`--test attn attn_xp_same_bits`); only the time differs.
    pub xp: bool,
    /// `ATTN_SPARSE_XP=1` (P4) selects one query pointer per key block, slower in the window.
    pub xp_sparse: bool,
    /// Decode windows score with `attn_score_win` (TODO Q6), the same bits (`--test attn
    /// attn_wide_same_bits`, `--test tier score_win_at_depth`): `win_score` at every depth
    /// (`ATTN_SCORE_WIN=1`), `win_deep` on a tiered cache beyond its shallow limit — the default above
    /// 131072 (TODO N6). A decoder sets both by [`crate::attn::score_win`].
    pub win_score: bool,
    pub win_deep: bool,
    /// Tiered ring size, or zero. The plain forms remain available at shallow depths.
    pub hot: u32,
    pub(crate) ring: Option<[[Kernel; 2]; 3]>,
    /// Tiered caches only (TODO T3): record the plain forms, which are the same bits while the cells
    /// read and written lie below [`shallow_limit`]. Set by `Decoder::tier_before`.
    pub shallow: bool,
    /// `KV_SHALLOW=0`: the ring forms at every depth.
    pub shallow_off: bool,
    /// Tiered caches (TODO DC5): the one-pass top-k while the submission ends at or below 131,072 cells,
    /// where it selects what the sliced form selects; set by `Decoder::tier_before`. `topk_one_on`:
    /// `TOPK_ONE=0` = the sliced form whenever the ring forms are recorded.
    pub topk_one: bool,
    pub topk_one_on: bool,
    /// Sequences with images (TODO V6, [`AttnKernels::set_mrope`]): address of the positions `u32
    /// [cell][4]` = (t, y, x, -) that `attn_prep` rotates by; 0 = the cell index (text, the kernels as built
    /// without it).
    pub mpos: u64,
    /// The LoRA post-pass of the output projection (`attn_output.weight.lora_a/b`).
    pub(crate) lora: crate::lora::LoraKernels,
}

/// `pf_attn_score`: pairs of key tiles a workgroup scores (32 blocks each). 1 is the fastest of 1–16 at
/// every depth (F6b, split, ms per 1,024 tokens at 1.5K / 16K / 30.7K blocks: 1.0 / 5.3 / 8.6 against
/// 3.7 / 6.4 / 10.6 with 4).
pub const SCORE_MM_KT: u32 = 1;
/// Columns `pf_attn_score` scores in one dispatch.
pub const SCORE_MM_COLS: u32 = 64;

/// Step-buffer word that holds the position of the token being decoded.
pub const STEP_POS: u64 = 0;

/// Cells whose V loads `attn_sparse` issues together in its phase 3 (`ATTN_SPARSE_AHEAD` = 0, 2 or 4;
/// TODO F29). 0 = a cell's loads when the cell is accumulated.
pub fn sparse_ahead() -> u32 {
    static AHEAD: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *AHEAD.get_or_init(|| match std::env::var("ATTN_SPARSE_AHEAD").as_deref() {
        Err(_) | Ok("0") => 0,
        Ok("2") => 2,
        Ok("4") => 4,
        Ok(v) => panic!("ATTN_SPARSE_AHEAD = {v}"),
    })
}

impl AttnKernels {
    pub fn new(gpu: &Gpu) -> Result<AttnKernels> {
        let on = |name: &str| std::env::var(name).is_ok_and(|v| v != "0");
        let mut k = Self::with_forms(gpu, on("ATTN_XP"), on("ATTN_SPARSE_XP"))?;
        k.win_score = on("ATTN_SCORE_WIN");
        #[cfg(feature = "kernel-tuning")]
        if let Ok(name) = std::env::var("ATTN_GRID") {
            k.select_grid(gpu, &name)?;
        }
        Ok(k)
    }

    #[cfg(feature = "kernel-tuning")]
    /// Select a test grid before recording commands. Existing recordings keep their pipelines.
    pub fn select_grid(&mut self, gpu: &Gpu, name: &str) -> Result<()> {
        self.trials.select(gpu, name)
    }

    pub fn with_xp(gpu: &Gpu, xp: bool) -> Result<AttnKernels> {
        Self::with_forms(gpu, xp, false)
    }

    /// `xp`: the first forms of top-k and combine; `xp_sparse`: the experiment form of the sparse attention.
    pub fn with_forms(gpu: &Gpu, xp: bool, xp_sparse: bool) -> Result<AttnKernels> {
        let (sname, sspv) = if xp_sparse {
            ("xp_attn_sparse", kernels::XP_ATTN_SPARSE)
        } else {
            ("attn_sparse", kernels::ATTN_SPARSE)
        };
        let (topk, combine) = if xp {
            (
                gpu.kernel("xp_attn_topk", kernels::XP_ATTN_TOPK, 32, &[])?,
                gpu.kernel("xp_attn_combine", kernels::XP_ATTN_COMBINE, 32, &[])?,
            )
        } else {
            (
                gpu.kernel("attn_topk", kernels::ATTN_TOPK, 32, &[])?,
                gpu.kernel("attn_combine", kernels::ATTN_COMBINE, 32, &[])?,
            )
        };
        Ok(AttnKernels {
            #[cfg(feature = "kernel-tuning")]
            trials: Default::default(),
            #[cfg(all(feature = "xtx-sparse", not(feature = "kernel-tuning")))]
            xtx: super::sparse::XtxSparse::new(gpu, xp_sparse)?,
            prep: [
                gpu.kernel("attn_prep", kernels::ATTN_PREP, 32, &[0])?,
                gpu.kernel("attn_prep", kernels::ATTN_PREP, 32, &[1])?,
            ],
            score: gpu.kernel("attn_score", kernels::ATTN_SCORE, 32, &[])?,
            score_win: [
                gpu.kernel("attn_score_win", kernels::ATTN_SCORE_WIN, 32, &[1])?,
                gpu.kernel("attn_score_win", kernels::ATTN_SCORE_WIN, 32, &[2])?,
                gpu.kernel("attn_score_win", kernels::ATTN_SCORE_WIN, 32, &[3])?,
                gpu.kernel("attn_score_win", kernels::ATTN_SCORE_WIN, 32, &[4])?,
            ],
            iq16: [
                gpu.kernel("pf_iq16", kernels::PF_IQ16, 32, &[0])?,
                gpu.kernel("pf_iq16", kernels::PF_IQ16, 32, &[1])?,
            ],
            score_mm: [
                Self::score_mm_kernel(gpu, false, SCORE_MM_KT)?,
                Self::score_mm_kernel(gpu, true, SCORE_MM_KT)?,
            ],
            topk,
            topk_wide: gpu.kernel("attn_topk_wide", kernels::ATTN_TOPK_WIDE, 32, &[])?,
            topk_sliced: [
                gpu.kernel("attn_topk_wide1", kernels::ATTN_TOPK_WIDE1, 32, &[])?,
                gpu.kernel("attn_topk_wide2", kernels::ATTN_TOPK_WIDE2, 32, &[])?,
            ],
            sparse: [
                gpu.kernel(sname, sspv, 32, &[0, 0, 0, sparse_ahead()])?,
                gpu.kernel(sname, sspv, 32, &[1, 0, 0, sparse_ahead()])?,
            ],
            combine,
            xp,
            xp_sparse,
            win_score: false,
            win_deep: false,
            hot: 0,
            ring: None,
            shallow: false,
            shallow_off: false,
            topk_one: false,
            topk_one_on: !std::env::var("TOPK_ONE").is_ok_and(|v| v == "0"),
            mpos: 0,
            lora: crate::lora::LoraKernels::new(gpu)?,
        })
    }

    /// The indexer scores of `cols` columns (column c at position `step word 0 + c`, queries
    /// `iq + c · 512` floats) over the pooled keys: `score + c · blocks` (f32). `win`: `attn_score_win`
    /// (1 … 4 columns, one grid); otherwise `attn_score`, a grid row per column. The same bits.
    #[allow(clippy::too_many_arguments)]
    pub fn record_score(
        &self,
        r: &mut Recorder<'_>,
        step: u64,
        iq: u64,
        pooled: u64,
        score: u64,
        blocks: u32,
        cols: u32,
        win: bool,
    ) {
        self.record_score_grid(r, step, iq, pooled, score, blocks, blocks, cols, win)
    }

    /// [`Self::record_score`] with a grid over the first `scan` blocks only (the columns' score arrays
    /// stay `blocks` apart).
    #[allow(clippy::too_many_arguments)]
    pub fn record_score_grid(
        &self,
        r: &mut Recorder<'_>,
        step: u64,
        iq: u64,
        pooled: u64,
        score: u64,
        blocks: u32,
        scan: u32,
        cols: u32,
        win: bool,
    ) {
        let args = ScoreArgs {
            step,
            iq,
            pooled,
            score,
            scale: 1.0 / (128f32).sqrt(),
            stride: blocks,
        };
        if win {
            assert!((1..=4).contains(&cols), "attn_score_win: 1..=4 columns");
            let k = &self.score_win[cols as usize - 1];
            r.dispatch(k, [scan.div_ceil(64), 1, 1], &args);
        } else {
            #[cfg(feature = "kernel-tuning")]
            if let Some((kernel, tile)) = self.trials.score() {
                return r.dispatch(kernel, [scan.div_ceil(tile), cols, 1], &args);
            }
            r.dispatch(&self.score, [scan.div_ceil(64), cols, 1], &args);
        }
    }

    /// The indexer queries of `cols` columns (`iq`: f32 `[col][512]`) become the f16 tiles of
    /// [`Self::record_score_mm`], in place (8 KB per 4 columns; the last tile is converted whole).
    pub fn record_iq16(&self, r: &mut Recorder<'_>, iq: u64, cols: u32, split: bool) {
        r.dispatch(
            &self.iq16[split as usize],
            [cols.div_ceil(4), 1, 1],
            &Iq16Args { iq },
        );
    }

    /// The scores of [`Self::record_score_grid`] for a prefill round of up to 64 columns as one
    /// product (`pf_attn_score`): `iq16` = the tiles of [`Self::record_iq16`] from the round's
    /// column 0 (a multiple of 4 columns into the chunk). Close to `attn_score`, not the same bits.
    #[allow(clippy::too_many_arguments)]
    pub fn record_score_mm(
        &self,
        r: &mut Recorder<'_>,
        step: u64,
        iq16: u64,
        pooled: u64,
        score: u64,
        blocks: u32,
        scan: u32,
        cols: u32,
        split: bool,
    ) {
        let k = &self.score_mm[split as usize];
        Self::record_score_mm_k(
            r,
            k,
            SCORE_MM_KT,
            step,
            iq16,
            pooled,
            score,
            blocks,
            scan,
            cols,
        )
    }

    /// `pf_attn_score` built with [`Self::score_mm_kernel`] for `kt` pairs of key tiles per workgroup.
    #[allow(clippy::too_many_arguments)]
    pub fn record_score_mm_k(
        r: &mut Recorder<'_>,
        k: &Kernel,
        kt: u32,
        step: u64,
        iq16: u64,
        pooled: u64,
        score: u64,
        blocks: u32,
        scan: u32,
        cols: u32,
    ) {
        assert!(
            (1..=SCORE_MM_COLS).contains(&cols),
            "pf_attn_score: 1..=64 columns"
        );
        r.dispatch(
            k,
            [scan.div_ceil(32 * kt).max(1), 1, 1],
            &ScoreMmArgs {
                step,
                iq16,
                pooled,
                score,
                scale: 1.0 / (128f32).sqrt(),
                stride: blocks,
                cols,
                pad: 0,
            },
        );
    }

    /// `pf_attn_score` with split or single-f16 queries and `kt` pairs of key tiles per workgroup.
    pub fn score_mm_kernel(gpu: &Gpu, split: bool, kt: u32) -> Result<Kernel> {
        gpu.kernel(
            "pf_attn_score",
            kernels::PF_ATTN_SCORE,
            32,
            &[split as u32, kt],
        )
    }

    /// The indexer top-k of `cols` columns (column c at position `step word 0 + c`): scores
    /// `score + c · stride` (f32), selection `sel + c · (TOP_BLOCKS + 4)` words, its count `nsel` at the
    /// same column stride. `stride` = blocks of the context; above 32,768 (context 131072) the sliced
    /// form, which overwrites the scores.
    #[allow(clippy::too_many_arguments)]
    pub fn record_topk(
        &self,
        r: &mut Recorder<'_>,
        step: u64,
        score: u64,
        sel: u64,
        nsel: u64,
        stride: u32,
        cols: u32,
    ) {
        if stride > 32768 {
            self.record_topk_sliced(r, step, score, sel, nsel, stride, cols);
        } else {
            self.record_topk_form(r, step, score, sel, nsel, stride, cols, false);
        }
    }

    /// The top-k of `stride` > 32,768 blocks ([`topk_slices`], at most 16 slices, the last one short
    /// for contexts that are no multiple of 131,072): a top-k per slice, a barrier, the merge. The same
    /// selection as [`Self::record_topk_form`]; the score array holds the slices' candidates afterwards.
    #[allow(clippy::too_many_arguments)]
    pub fn record_topk_sliced(
        &self,
        r: &mut Recorder<'_>,
        step: u64,
        score: u64,
        sel: u64,
        nsel: u64,
        stride: u32,
        cols: u32,
    ) {
        let slices = topk_slices(stride);
        let args = TopkArgs {
            step,
            score,
            sel,
            nsel,
            k: TOP_BLOCKS,
            stride,
            slices,
        };
        r.dispatch(&self.topk_sliced[0], [cols, slices, 1], &args);
        r.barrier();
        r.dispatch(&self.topk_sliced[1], [cols, 1, 1], &args);
    }

    /// [`Self::record_topk`] with the form named: `wide` = `attn_topk_wide` (any number of blocks).
    #[allow(clippy::too_many_arguments)]
    pub fn record_topk_form(
        &self,
        r: &mut Recorder<'_>,
        step: u64,
        score: u64,
        sel: u64,
        nsel: u64,
        stride: u32,
        cols: u32,
        wide: bool,
    ) {
        assert!(
            wide || stride <= 32768,
            "attn_topk holds at most 32 keys per thread"
        );
        let regular = &self.topk;
        #[cfg(feature = "kernel-tuning")]
        let regular = self.trials.topk().unwrap_or(regular);
        r.dispatch(
            if wide { &self.topk_wide } else { regular },
            [cols, 1, 1],
            &TopkArgs {
                step,
                score,
                sel,
                nsel,
                k: TOP_BLOCKS,
                stride,
                slices: 1,
            },
        );
    }
}
