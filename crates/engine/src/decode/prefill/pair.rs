//! Q8 WMMA prefill. Pair queries only while the visible blocks form a dense prefix.
//! Once top-k can omit blocks, merging a neighbor's selection changes which cells
//! share a 128-cell partial, even when those extra cells are masked before softmax.
//! Use each query's own ordered selection then. The independent-prefill feature
//! forces that path even for dense rounds. The causal-prefill experiment
//! pairs only fully shared partials and computes each boundary separately.

use super::*;
use crate::attn::{pair_union_shared, pair_union_words};

pub(super) const PARTIALS: u32 = crate::attn::MAX_CELLS.div_ceil(128);

/// The last query sees `end / 4` complete blocks plus up to three tail cells.
fn dense_round(end: u32) -> bool {
    end / 4 <= TOP_BLOCKS
}

/// u32 words per pair in the union scratch (`USTRIDE` of both kernels).
const USTRIDE: u64 = 1028;
/// Bytes of the union scratch of a round.
pub(super) fn union_bytes() -> u64 {
    att_round() as u64 / 2 * USTRIDE * 4
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UnionArgs {
    step: u64,
    sel: u64,
    nsel: u64,
    u: u64,
    sel_stride: u32,
    cols: u32,
}
unsafe impl Args for UnionArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct PairArgs {
    step: u64,
    u: u64,
    q: u64,
    kc: u64,
    vc: u64,
    part: u64,
    scale: f32,
    cols: u32,
    kh: u64,
    vh: u64,
    smap: u64,
    sk: u64,
    sv: u64,
    slots: u32,
    ring_end: u32,
}
unsafe impl Args for PairArgs {}

#[repr(C)]
#[derive(Clone, Copy)]
struct StageArgs {
    ring_end: u32,
    pad: u32,
    sel: u64,
    map: u64,
    count: u64,
    sk: u64,
    sv: u64,
    kh: u64,
    vh: u64,
    sel_stride: u32,
    slots: u32,
}
unsafe impl Args for StageArgs {}

/// Where `pf_stage` keeps a layer's cold blocks (TODO DC3): the stage map (u32 per block of the context),
/// the count of slots given out, and the K and V stage planes of `slots` blocks. It lives in the family
/// region's room beyond the attention scratch, so it costs no memory.
#[derive(Clone, Copy, Debug)]
pub(super) struct Stage {
    pub(super) map: u64,
    pub(super) map_bytes: u64,
    pub(super) count: u64,
    pub(super) sk: u64,
    pub(super) sv: u64,
    pub(super) slots: u32,
}

/// Bytes of a block in one plane (4 cells × 2 kv heads of Q8_0).
const BLOCK_PLANE: u64 = 4 * 2 * 272;
/// Fewer slots than this are not worth the pass.
const STAGE_MIN: u64 = 512;

impl Stage {
    /// The stage in the `bytes` at `base` for a context of `ctx` cells; `None` if fewer than
    /// [`STAGE_MIN`] slots fit. `PF_STAGE_SLOTS=n` caps the slots (tests: blocks that find no slot).
    pub(super) fn place(base: u64, bytes: u64, ctx: u32) -> Option<Stage> {
        let map_bytes = (ctx as u64 / 4 * 4).next_multiple_of(256);
        let room = bytes.checked_sub(map_bytes + 256)?;
        let mut slots = room / (2 * BLOCK_PLANE);
        if let Some(cap) = std::env::var("PF_STAGE_SLOTS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
        {
            slots = slots.min(cap);
        }
        let sk = base + map_bytes + 256;
        (slots >= STAGE_MIN).then_some(Stage {
            map: base,
            map_bytes,
            count: base + map_bytes,
            sk,
            sv: sk + slots * BLOCK_PLANE,
            slots: slots as u32,
        })
    }

    /// TODO DC3: the stage in the family region (at `fam`, `fam_bytes`) beyond the attention scratch's
    /// `used` bytes, on a tiered cache only.
    pub(super) fn in_family(fam: u64, fam_bytes: u64, used: u64, ctx: u32) -> Option<Stage> {
        staged(ctx).then(|| Stage::place(fam + used, fam_bytes - used, ctx))?
    }

    /// The stage `o` bytes on: [`Prefill::plan`] places it by offsets in the scratch, and the scratch
    /// buffer's address makes them the addresses the kernels get.
    pub(super) fn at(self, o: u64) -> Stage {
        Stage {
            map: self.map + o,
            count: self.count + o,
            sk: self.sk + o,
            sv: self.sv + o,
            ..self
        }
    }
}

struct Dense {
    union: Option<Kernel>,
    attn: Kernel,
}

pub(super) struct Pair {
    dense: Option<Dense>,
    attn: Kernel,
    /// Independent queries for a tiered cache (`HOT` = the ring), used unless the chunk is shallow.
    ring: Option<Kernel>,
    /// `pf_stage` for a tiered cache (TODO DC3).
    stage: Option<Kernel>,
}

impl Pair {
    /// `None` with `PF_ATTN_PAIR=0`, `PF_ATTN_WMMA=1` or in exact mode, and when the union's bitmap
    /// does not fit the card's shared memory (a 1,048,576 context, TODO LW5): prefill takes the
    /// `pf_attn_q8` / ring-sparse forms instead. `hot` as for [`Prefill::new`].
    pub(super) fn new(gpu: &Gpu, ctx: u32, hot: u32) -> Result<Option<Pair>> {
        let is = |n: &str, v: &str| std::env::var(n).is_ok_and(|x| x == v);
        if is("PF_ATTN_PAIR", "0") || is("PF_ATTN_WMMA", "1") || is("PF_EXACT", "1") {
            return Ok(None);
        }
        // the union's bitmap: one bit per block of the context, one bitmap per column
        let words = pair_union_words(ctx);
        // gfx1100 gives a workgroup 64 KiB of shared memory; two bitmaps and the wave sums of a
        // 1,048,576 context do not fit (TODO LW5: a two-level union would)
        if pair_union_shared(ctx) > 65_536 {
            return Ok(None);
        }
        let (name, spv) = ("pf_attn_independent", kernels::PF_ATTN_INDEPENDENT);
        let dense = if cfg!(feature = "independent-prefill") {
            None
        } else if cfg!(feature = "causal-prefill") {
            Some(Dense {
                union: None,
                attn: gpu.kernel("pf_attn_causal", kernels::XP_PF_ATTN_CAUSAL, 32, &[0, 0])?,
            })
        } else {
            Some(Dense {
                union: Some(gpu.kernel("pf_pair_union", kernels::PF_PAIR_UNION, 32, &[words])?),
                attn: gpu.kernel("pf_attn_pair", kernels::PF_ATTN_PAIR, 32, &[0, 0])?,
            })
        };
        Ok(Some(Pair {
            dense,
            attn: gpu.kernel(name, spv, 32, &[0, 0])?,
            ring: (hot != 0)
                .then(|| gpu.kernel(name, spv, 32, &[0, hot]))
                .transpose()?,
            stage: (hot != 0)
                .then(|| gpu.kernel("pf_stage", kernels::PF_STAGE, 32, &[hot]))
                .transpose()?,
        }))
    }

    pub(super) fn kernels(self) -> impl Iterator<Item = Kernel> {
        std::iter::once(self.attn)
            .chain(
                self.dense
                    .into_iter()
                    .flat_map(|d| d.union.into_iter().chain([d.attn])),
            )
            .chain(self.ring)
            .chain(self.stage)
    }

    /// `pf_stage` over the selections of the chunk's `cols` columns (`sel`, column stride
    /// `TOP_BLOCKS + 4`) into `st`, whose map is empty and count zero.
    pub(super) fn record_stage(
        &self,
        r: &mut Recorder,
        cache: &AttnCache,
        ring_end: u32,
        sel: u64,
        cols: u32,
        st: &Stage,
    ) {
        r.dispatch(
            self.stage.as_ref().expect("a tiered cache"),
            [cols, 1, 1],
            &StageArgs {
                ring_end,
                pad: 0,
                sel,
                map: st.map,
                count: st.count,
                sk: st.sk,
                sv: st.sv,
                kh: cache.hk(),
                vh: cache.hv(),
                sel_stride: TOP_BLOCKS + 4,
                slots: st.slots,
            },
        );
    }

    /// The sparse attention of `cols` columns of a round: the selection `sel` / `nsel` (column stride
    /// `TOP_BLOCKS + 4`) and the queries `q` [cols][4096] → `part` [cols][16][PARTIALS][258]. `uni` is
    /// [`union_bytes`] of scratch; `deep` = the ring form on a tiered cache; `stage`: the cold cells
    /// `pf_stage` put on the card (TODO DC3).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record(
        &self,
        r: &mut Recorder,
        cache: &AttnCache,
        deep: bool,
        step: u64,
        end: u32,
        ring_end: u32,
        sel: u64,
        q: u64,
        uni: u64,
        part: u64,
        cols: u32,
        stage: Option<&Stage>,
    ) {
        const { assert!(TOP_BLOCKS == 512 && PARTIALS <= N_CHUNKS) };
        let dense = self
            .dense
            .as_ref()
            .filter(|_| dense_round(end) && !(deep && self.ring.is_some()));
        let (attn, tiles, records, groups) = if let Some(d) = dense {
            let pairs = cols.div_ceil(2);
            if let Some(union) = &d.union {
                r.dispatch(
                    union,
                    [pairs, 1, 1],
                    &UnionArgs {
                        step,
                        sel,
                        nsel: sel + TOP_BLOCKS as u64 * 4,
                        u: uni,
                        sel_stride: TOP_BLOCKS + 4,
                        cols,
                    },
                );
                r.barrier();
                (&d.attn, pairs, uni, PARTIALS)
            } else {
                // No union records on dense prefixes. One extra workgroup
                // writes the second query's boundary into its usual slot.
                (&d.attn, pairs, sel, PARTIALS + 1)
            }
        } else {
            let kernel = self.ring.as_ref().filter(|_| deep).unwrap_or(&self.attn);
            (kernel, cols, sel, PARTIALS)
        };
        r.dispatch(
            attn,
            [groups, 2 * tiles, 1],
            &PairArgs {
                step,
                u: records,
                q,
                kc: cache.k(),
                vc: cache.v(),
                part,
                scale: 1.0 / 16.0,
                cols,
                kh: cache.hk(),
                vh: cache.hv(),
                smap: stage.map_or(0, |s| s.map),
                sk: stage.map_or(0, |s| s.sk),
                sv: stage.map_or(0, |s| s.sv),
                slots: stage.map_or(0, |s| s.slots),
                ring_end,
            },
        );
    }
}

#[test]
fn first_sparse_round() {
    assert!(dense_round(2048));
    assert!(dense_round(2051)); // 512 complete blocks and three tail cells
    assert!(!dense_round(2052)); // 513 complete blocks, at least one omitted
    assert!(!dense_round(262144));
}
