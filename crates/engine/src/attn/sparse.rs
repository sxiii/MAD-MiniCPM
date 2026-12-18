//! The kernel forms for tiered caches (TODO T2, T3), the sparse attention dispatch and the cache append.

use super::slots::SLOTS_MIN;
use super::*;

/// The highest end (position + cells written) of a submission whose kernels may be the plain forms on
/// a tiered cache. Before the first wrap each cell's slot is its index.
/// Tier::before refills the entire prefix and still mirrors the lookahead
/// for a paired submission that needs the ring kernels. The single-pass
/// top-k can cover at most 32,768 four-cell blocks.
pub fn shallow_limit(hot: u32) -> u32 {
    hot.min(131072)
}

/// Whether the submission that ends at cell `end` records the plain forms, given what the last one did.
/// The ring forms are right at every depth, so the way back waits until the sequence is [`HOT_MIN`]
/// cells below the limit: trunk and MTP positions a few cells apart must not flip the recordings.
pub fn shallow_next(now: bool, hot: u32, end: u32) -> bool {
    let limit = shallow_limit(hot);
    if now {
        end <= limit
    } else {
        end + HOT_MIN <= limit
    }
}

impl AttnKernels {
    /// Builds the forms of `prep` and `sparse` for tiered caches whose planes on the card are rings of
    /// `hot` cells ([`AttnCache::spec_hot`]; 0 = untiered, as built). `KV_SHALLOW=0`: they are used at
    /// every depth; otherwise the plain forms while [`AttnKernels::shallow`] is set.
    /// `slots`: the caches' slot cache (TODO T3, [`kv_slots`]; 0 = none): `sparse` reads slots and
    /// `attn_promote` is built.
    pub fn set_hot(&mut self, gpu: &Gpu, hot: u32, slots: u32) -> Result<()> {
        if hot == self.hot {
            return Ok(());
        }
        assert!(!self.xp_sparse, "xp_attn_sparse has no tiered form");
        #[cfg(feature = "kernel-tuning")]
        self.trials.set_tier(gpu, hot, slots)?;
        #[cfg(all(feature = "xtx-sparse", not(feature = "kernel-tuning")))]
        if let Some(xtx) = &mut self.xtx {
            xtx.set_ring(gpu, hot, slots)?;
        }
        for k in self.ring.take().into_iter().flatten().flatten() {
            gpu.destroy_kernel(k);
        }
        if hot != 0 {
            let form = |name: &'static str, spv: &'static [u8], s: &[u32]| -> Result<[Kernel; 2]> {
                Ok([
                    gpu.kernel(name, spv, 32, &[&[0, hot], s].concat())?,
                    gpu.kernel(name, spv, 32, &[&[1, hot], s].concat())?,
                ])
            };
            let prep = form("attn_prep", kernels::ATTN_PREP, &[(self.mpos != 0) as u32])?;
            let sparse = form(
                "attn_sparse",
                kernels::ATTN_SPARSE,
                &[slots, super::record::sparse_ahead()],
            )?;
            // built without a slot cache too (never recorded then)
            let promote = form(
                "attn_promote",
                kernels::ATTN_PROMOTE,
                &[slots.max(SLOTS_MIN)],
            )?;
            self.ring = Some([prep, sparse, promote]);
        }
        self.hot = hot;
        self.shallow_off = std::env::var("KV_SHALLOW").is_ok_and(|v| v == "0");
        self.shallow = !self.shallow_off;
        Ok(())
    }

    /// Switches `attn_prep` to its M-RoPE form reading the positions at `mpos` (TODO V6). Call it before
    /// [`AttnKernels::set_hot`] and before anything is recorded.
    pub fn set_mrope(&mut self, gpu: &Gpu, mpos: u64) -> Result<()> {
        assert!(self.ring.is_none() && mpos != 0);
        let prep = [
            gpu.kernel("attn_prep", kernels::ATTN_PREP, 32, &[0, 0, 1])?,
            gpu.kernel("attn_prep", kernels::ATTN_PREP, 32, &[1, 0, 1])?,
        ];
        for k in std::mem::replace(&mut self.prep, prep) {
            gpu.destroy_kernel(k);
        }
        self.mpos = mpos;
        Ok(())
    }

    /// Whether the recordings take the plain forms on tiered caches now (TODO T3).
    pub fn shallow(&self) -> bool {
        self.hot != 0 && self.shallow
    }

    /// Also covers the interval after the ring wraps and before slicing.
    pub(super) fn single_pass(&self) -> bool {
        self.hot != 0 && (self.shallow || self.topk_one)
    }

    fn form(&self, i: usize, q8: bool) -> &Kernel {
        match &self.ring {
            Some(ring) if !self.shallow() => &ring[i][q8 as usize],
            _ => [&self.prep, &self.sparse][i].get(q8 as usize).unwrap(),
        }
    }

    /// `attn_prep` for the caches served: the ring form, or the plain one (untiered, shallow).
    pub(crate) fn prep_k(&self, q8: bool) -> &Kernel {
        self.form(0, q8)
    }

    /// `attn_sparse`, as [`AttnKernels::prep_k`].
    pub(crate) fn sparse_k(&self, q8: bool) -> &Kernel {
        self.form(1, q8)
    }

    /// [`AttnKernels::record_topk`] for the caches served: while shallow, or while no submission passes
    /// 131,072 cells (TODO DC5), `attn_topk` over score arrays `stride` apart (at most 32,768 blocks are
    /// visible then), the same selection as the sliced form.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_topk_tier(
        &self,
        r: &mut Recorder<'_>,
        step: u64,
        score: u64,
        sel: u64,
        nsel: u64,
        stride: u32,
        cols: u32,
    ) {
        if !self.single_pass() {
            return self.record_topk(r, step, score, sel, nsel, stride, cols);
        }
        let args = TopkArgs {
            step,
            score,
            sel,
            nsel,
            k: TOP_BLOCKS,
            stride,
            slices: 1,
        };
        r.dispatch(&self.topk, [cols, 1, 1], &args);
    }

    /// The sparse attention of `cols` columns over the selection `sel` / `nsel` (column stride
    /// `TOP_BLOCKS + 4` words) and the cache cells at `kc` / `vc` (`q8`: Q8_0 cells): partials into
    /// `part` [cols][16][N_CHUNKS][258].
    #[allow(clippy::too_many_arguments)]
    pub fn record_sparse(
        &self,
        r: &mut Recorder<'_>,
        step: u64,
        sel: u64,
        nsel: u64,
        q: u64,
        (kc, vc, q8): (u64, u64, bool),
        part: u64,
        cols: u32,
    ) {
        assert_eq!(self.hot, 0, "kernels built for tiered caches");
        self.record_sparse_at(
            r,
            step,
            sel,
            nsel,
            q,
            (kc, vc, q8),
            (0, 0),
            (0, 0, 0),
            part,
            cols,
        )
    }

    /// [`AttnKernels::record_sparse`] with the host planes `kh` / `vh` of a tiered cache (0, 0 otherwise)
    /// and its slot map and planes ([`AttnCache::slot_args`]).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_sparse_at(
        &self,
        r: &mut Recorder<'_>,
        step: u64,
        sel: u64,
        nsel: u64,
        q: u64,
        (kc, vc, q8): (u64, u64, bool),
        (kh, vh): (u64, u64),
        (smap, sk, sv): (u64, u64, u64),
        part: u64,
        cols: u32,
    ) {
        let kernel = self.sparse_k(q8);
        #[cfg(all(feature = "xtx-sparse", not(feature = "kernel-tuning")))]
        let kernel = match &self.xtx {
            Some(xtx) if q8 && self.hot != 0 && !self.shallow() => {
                xtx.ring.as_ref().expect("tiered XTX kernel")
            }
            Some(xtx) if q8 => &xtx.plain,
            _ => kernel,
        };
        #[cfg(feature = "kernel-tuning")]
        let kernel = if q8 && !self.xp_sparse {
            self.trials
                .sparse(self.hot != 0 && !self.shallow())
                .unwrap_or(kernel)
        } else {
            kernel
        };
        r.dispatch(
            kernel,
            [N_CHUNKS, 2 * cols, 1],
            &SparseArgs {
                step,
                sel,
                nsel,
                q,
                kc,
                vc,
                part,
                scale: 1.0 / 16.0,
                chunk: CHUNK,
                sel_stride: TOP_BLOCKS + 4,
                ring_end: 0,
                kh,
                vh,
                smap,
                sk,
                sv,
            },
        );
    }

    /// Merges `attn_sparse`'s partials `part` [cols][16][N_CHUNKS][258] and gates with `qf` [cols][8192]
    /// into `o` [cols][4096].
    pub fn record_combine(&self, r: &mut Recorder<'_>, part: u64, qf: u64, o: u64, cols: u32) {
        self.record_combine_n(r, part, qf, o, cols, N_CHUNKS);
    }

    /// The prefill-only independent query kernel packs 128 cells per partial.
    #[inline]
    pub(crate) fn record_combine_n(
        &self,
        r: &mut Recorder<'_>,
        part: u64,
        qf: u64,
        o: u64,
        cols: u32,
        nch: u32,
    ) {
        const { assert!(N_CHUNKS <= 256) };
        debug_assert!((1..=N_CHUNKS).contains(&nch));
        r.dispatch(
            &self.combine,
            [16, cols, 1],
            &CombineArgs {
                part,
                qf,
                o,
                nch,
                pad: 0,
            },
        );
    }

    /// Only the cache append of [`AttnKernels::record`] (TODO Q3): K / V / raw-key projections and the
    /// prep kernel, whose cache writes (workgroups 16, 17, 22) read nothing else — the query workgroups
    /// write scratch nobody reads then. For the MTP block's catch-up cells, whose attention output is
    /// thrown away. Ends with a barrier.
    #[allow(clippy::too_many_arguments)]
    pub fn record_append(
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
    ) {
        // the same calls as the full path's, so the cells are bit-identical
        for (m, rows, y) in [(&w.k, 512, s.kf), (&w.v, 512, s.vf), (&w.ik, 128, s.ikf)] {
            let b = crate::matvec::Batch::cols(1, 2048, rows);
            mv.record_batch(r, m.ty, m.addr, 2048, rows, x, y, &b);
        }
        r.barrier();
        assert_eq!(
            cache.spec_hot(),
            self.hot,
            "kernels built for another ring size"
        );
        r.dispatch(
            self.prep_k(cache.q8),
            [23, 1, 1],
            &PrepArgs {
                step: step + STEP_POS,
                qf: s.qf,
                kf: s.kf,
                vf: s.vf,
                ikf: s.ikf,
                iqf: s.iqf,
                qn: w.q_norm,
                kn: w.k_norm,
                iqn: w.iq_norm,
                ikn: w.ik_norm,
                q: s.q,
                iq: s.iq,
                kc: cache.k(),
                vc: cache.v(),
                ring: cache.ring(),
                pooled: cache.pooled(),
                eps,
                rope_scale: rope_base.powf(-2.0 / 64.0),
                mpos: self.mpos,
            },
        );
        r.barrier();
    }

    pub fn destroy(self, gpu: &Gpu) {
        #[cfg(feature = "kernel-tuning")]
        self.trials.destroy(gpu);
        #[cfg(all(feature = "xtx-sparse", not(feature = "kernel-tuning")))]
        if let Some(xtx) = self.xtx {
            gpu.destroy_kernel(xtx.plain);
            if let Some(k) = xtx.ring {
                gpu.destroy_kernel(k);
            }
        }
        let (ring, win, sliced) = (self.ring, self.score_win, self.topk_sliced);
        let mm = self.iq16.into_iter().chain(self.score_mm);
        let ring = ring.into_iter().flatten().flatten();
        let one = [self.score, self.topk, self.topk_wide, self.combine];
        for k in ring
            .chain(self.prep)
            .chain(self.sparse)
            .chain(one)
            .chain(win)
            .chain(sliced)
            .chain(mm)
        {
            gpu.destroy_kernel(k);
        }
        self.lora.destroy(gpu);
    }
}

/// Dedicated decode kernels. Keep the existing sparse pipelines for prefill and F16.
#[cfg(all(feature = "xtx-sparse", not(feature = "kernel-tuning")))]
pub(super) struct XtxSparse {
    plain: Kernel,
    ring: Option<Kernel>,
}

#[cfg(all(feature = "xtx-sparse", not(feature = "kernel-tuning")))]
impl XtxSparse {
    pub(super) fn new(gpu: &Gpu, xp: bool) -> Result<Option<Self>> {
        if xp || !eligible(&gpu.name) || std::env::var_os("ATTN_SPARSE_AHEAD").is_some() {
            return Ok(None);
        }
        let plain = Self::pipeline(gpu, 0, 0)?;
        eprintln!("engine: RX 7900 XTX Q8 sparse decode s256x4 enabled");
        Ok(Some(Self { plain, ring: None }))
    }

    fn pipeline(gpu: &Gpu, hot: u32, slots: u32) -> Result<Kernel> {
        gpu.kernel(
            "attn_sparse",
            kernels::XP_SPARSE_GRID,
            32,
            &[1, hot, slots, 4, 256],
        )
    }

    fn set_ring(&mut self, gpu: &Gpu, hot: u32, slots: u32) -> Result<()> {
        let next = (hot != 0)
            .then(|| Self::pipeline(gpu, hot, slots))
            .transpose()?;
        if let Some(old) = std::mem::replace(&mut self.ring, next) {
            gpu.destroy_kernel(old);
        }
        Ok(())
    }
}

#[cfg(all(feature = "xtx-sparse", not(feature = "kernel-tuning")))]
fn eligible(name: &str) -> bool {
    name.split_once(" (")
        .map_or(name, |(model, _)| model)
        .ends_with("RX 7900 XTX")
}

#[cfg(all(test, feature = "xtx-sparse", not(feature = "kernel-tuning")))]
#[test]
fn xtx_only() {
    assert!(eligible("AMD Radeon RX 7900 XTX (RADV NAVI31)"));
    assert!(!eligible("AMD Radeon RX 7900 XT (RADV NAVI31)"));
    assert!(!eligible("AMD Radeon RX 7800 XT (RADV NAVI32)"));
    assert!(!eligible("AMD Radeon RX 7900 XTXM"));
}
