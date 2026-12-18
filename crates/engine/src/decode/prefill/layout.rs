//! Where the pieces of a chunk live in the prefill scratch.

use super::*;

/// The prefill scratch for chunks of `t` tokens (TODO B9): each region with its bytes, then the
/// candidates of the family region (one per sublayer family; the region is the largest).
#[derive(Clone, Debug)]
pub struct PrefillPlan {
    pub tokens: u32,
    pub regions: Vec<(&'static str, u64)>,
    pub families: Vec<(&'static str, u64)>,
}

impl PrefillPlan {
    pub fn bytes(&self) -> u64 {
        self.regions.iter().map(|r| r.1).sum()
    }
}

/// Bump allocation of 256-byte aligned pieces.
pub(super) struct Bump(pub(super) u64);
impl Bump {
    pub(super) fn take(&mut self, n: u64) -> u64 {
        let a = self.0;
        self.0 += n.next_multiple_of(256);
        a
    }
}

/// Expert GEMM (TODO 7.3): pair positions (each expert's run padded to 16) and work items of a full chunk.
pub(super) fn max_pairs(tokens: u32) -> u32 {
    (tokens * N_USED + 256 * 15).next_multiple_of(256)
}
pub(super) fn max_items(tokens: u32) -> u32 {
    256 + tokens * N_USED / 128
}

pub(super) const LI: u32 = 320; // pad(260): floats per token of the down(+inject) product
/// K segments of the mixer's down GEMM ([`Gemm::record_mul_seg`]); `li` holds one partial per segment.
pub(super) const DOWN_SEGS: u32 = 16;
pub(super) fn li_seg() -> u32 {
    pf_max() * LI
}

/// Scratch of one GDN layer inside the family region.
pub(super) struct GdnS {
    pub(super) qkvz: u64,
    pub(super) ba: u64,
    pub(super) qkv: u64,
    pub(super) o: u64,
    pub(super) y: u64,
    pub(super) y16: u64,
    pub(super) y16_lo: u64,
}
pub(super) struct AttnS {
    pub(super) qf: u64,
    pub(super) kf: u64,
    pub(super) vf: u64,
    pub(super) ikf: u64,
    pub(super) iqf: u64,
    pub(super) q: u64,
    pub(super) iq: u64,
    pub(super) score: u64,
    pub(super) sel: u64,
    /// Union lists of a round's column pairs (`pair::union_bytes()`).
    pub(super) uni: u64,
    pub(super) part: u64,
    pub(super) o: u64,
    pub(super) o16: u64,
    pub(super) o16_lo: u64,
}
pub(super) struct MoeS {
    pub(super) logits: u64,
    pub(super) sg: u64,
    pub(super) su: u64,
    pub(super) sh: u64,
    pub(super) sh16: u64,
    pub(super) sh16_lo: u64,
    pub(super) sgate: u64,
    pub(super) ids: u64,
    pub(super) wts: u64,
    /// f32 [pair][512] (expert order; the mat-vec path uses the first T · 8 rows in slot order)
    pub(super) g: u64,
    pub(super) u: u64,
    pub(super) h: u64,
    /// f32 [pair][2048]
    pub(super) ys: u64,
    pub(super) pair_of_slot: u64,
    pub(super) slot_of_pair: u64,
    pub(super) items: u64,
    /// f16 pair tiles of the experts' input (K = 2048) and of h (K = 512)
    pub(super) x16p: u64,
    pub(super) h16: u64,
    pub(super) x16p_lo: u64,
    pub(super) h16_lo: u64,
    /// f16 [pair][FF / 256][16]: sub-block means of h for the two-product down GEMM (`pf_subsum`)
    pub(super) hsum: u64,
}
pub(super) struct PleS {
    pub(super) key: u64,
    pub(super) value: u64,
    pub(super) vs: u64,
    pub(super) xs: u64,
}

pub(super) struct MtpS {
    pub(super) cat: u64,
    pub(super) cat16: u64,
    pub(super) cat16_lo: u64,
    pub(super) mres: u64,
    pub(super) kf: u64,
    pub(super) vf: u64,
    pub(super) ikf: u64,
    pub(super) q: u64,
    pub(super) iq: u64,
}
pub(super) fn mtp_s(base: u64, t: u64, batched: bool) -> (MtpS, u64) {
    let mut b = Bump(base);
    let t = if batched {
        t.min(u64::from(MTP_TILE))
    } else {
        t
    };
    let cat_tokens = if batched {
        t.min(u64::from(EXACT_MAX))
    } else {
        t
    };
    let s = MtpS {
        cat: b.take(cat_tokens * 4 * 4096 * 4),
        cat16: b.take(gemm::x_bytes(4 * t as u32, 4096)),
        cat16_lo: b.take(gemm::x_bytes(4 * t as u32, 4096)),
        mres: b.take(t * 8192 * 4),
        kf: b.take(t * 512 * 4),
        vf: b.take(t * 512 * 4),
        ikf: b.take(t * 128 * 4),
        q: b.take(t * 4096 * 4),
        iq: b.take(t * 512 * 4),
    };
    (s, b.0 - base)
}

pub(super) fn gdn_s(base: u64, t: u64, wbig: u64, split: bool) -> (GdnS, u64) {
    let mut b = Bump(base);
    let qkv_bytes = t * 8192 * 4;
    let qkv = b.take(qkv_bytes);
    let out_weight_bytes = gemm::w_bytes(2048, 4096) * if split { 2 } else { 1 };
    let out_bytes = t * 4096 * 4;
    let out = if out_weight_bytes + out_bytes <= W_BYTES * if split { 2 } else { 1 } {
        // DeltaNet runs after the input projections have used their weight tiles.
        wbig + out_weight_bytes
    } else {
        b.take(out_bytes)
    };
    // The norm updates the recurrence output in place. By the time we pack it,
    // the recurrence has consumed qkv and both packed tiles fit in its storage.
    // "Fit" is a property of the tile sizes, not of this file, so it is checked rather than asserted in
    // prose: a tile size that grows past it would write over the projections the next layer reads.
    assert!(
        2 * gemm::x_bytes(t as u32, 4096) <= qkv_bytes,
        "the GDN output's f16 tiles do not fit the projections' storage at {t} tokens"
    );
    let s = GdnS {
        qkvz: b.take(t * 12288 * 4),
        ba: b.take(t * 64 * 4),
        qkv,
        o: out,
        y: out,
        y16: qkv,
        y16_lo: qkv + gemm::x_bytes(t as u32, 4096),
    };
    (s, b.0 - base)
}
/// Whether chunks at context `ctx` may stage cold cells (TODO DC3): the cache is tiered. Then `sel`
/// holds every column's selection, not only a round's.
pub(super) fn staged(ctx: u32) -> bool {
    crate::attn::kv_hot(ctx, true) < ctx
}
pub(super) fn attn_s(base: u64, t: u64, ctx: u32) -> (AttnS, u64) {
    let mut b = Bump(base);
    let rb = att_round() as u64;
    let qf_bytes = t * 8192 * 4;
    let kf_bytes = t * 4096 * 4;
    let o_bytes = t * 4096 * 4; // what `o` (f32[t][4096]) needs, and what stands where kf was
    let qf = b.take(qf_bytes);
    let kf = b.take(kf_bytes);
    let mut kv = Bump(kf);
    let kf = kv.take(t * 512 * 4);
    let vf = kv.take(t * 512 * 4);
    let ikf = kv.take(t * 128 * 4);
    let iqf = kv.take(t * 512 * 4);
    let round = b.take((rb * (ctx as u64 / 4) * 4).max(rb * 16 * N_CHUNKS as u64 * 258 * 4));
    // Prep consumes the K/V and indexer projections before any round writes o.
    // The final pack can reuse qf. Each round consumes score before writing part.
    // `o` stands where the projections were (prep has consumed them) and the packed output tiles stand
    // where the queries were (the rounds have consumed them): both are the sizes this function takes,
    // and the tiles' fit is checked (`plans_for_every_configuration`).
    assert!(
        o_bytes <= kf_bytes,
        "the attention output does not fit the projections' storage at {t} tokens"
    );
    assert!(
        2 * gemm::x_bytes(t as u32, 4096) <= qf_bytes,
        "the attention output's f16 tiles do not fit the queries' storage at {t} tokens"
    );
    let s = AttnS {
        qf,
        kf,
        vf,
        ikf,
        iqf,
        q: b.take(t * 4096 * 4),
        iq: b.take(t * 512 * 4),
        score: round,
        sel: b.take(if staged(ctx) { t } else { rb } * (TOP_BLOCKS as u64 + 4) * 4),
        uni: if cfg!(feature = "causal-prefill") {
            0
        } else {
            b.take(pair::union_bytes())
        },
        part: round,
        o: kf,
        o16: qf,
        o16_lo: qf + gemm::x_bytes(t as u32, 4096),
    };
    (s, b.0 - base)
}
pub(super) fn moe_weight_bytes(split: bool) -> u64 {
    let first = gemm::w_bytes(256, 2048) + 2 * gemm::w_bytes(FF, 2048) + gemm::w_bytes(1, 2048);
    (first + gemm::w_bytes(2048, FF)) * if split { 2 } else { 1 }
}

/// The routed experts' SwiGLU writes its f16 tiles itself (`swiglu_pack16.comp`, TODO F11): single f16
/// operands only; `PF_PACK_FUSE=0` = `swiglu` and `pack16` as two dispatches.
pub(super) fn exp_fuse(split: bool) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    !split && *ON.get_or_init(|| !std::env::var("PF_PACK_FUSE").is_ok_and(|v| v == "0"))
}

pub(super) fn moe_s(base: u64, t: u64, wbig: u64, split: bool) -> (MoeS, u64) {
    let mut b = Bump(base);
    let pairs = max_pairs(t as u32);
    let (nu, ff, mp) = (N_USED as u64, FF as u64, pairs as u64);
    // The down product overwrites the two packed inputs after gate and up finish.
    let packed = gemm::x_bytes(pairs, 2048);
    let ys_bytes = (2 * packed).max(mp * 2048 * 4);
    let ys = b.take(ys_bytes);
    // Routed projections have their own tiled weight loads. The dense shared
    // expert uses only the front of the global decoded-weight scratch.
    let route_bytes = mp * ff * 4;
    let dense = moe_weight_bytes(split);
    let mut tail = Bump(wbig + dense);
    let end = wbig + W_BYTES * if split { 2 } else { 1 };
    let mut route = || {
        if route_bytes <= end - tail.0 {
            tail.take(route_bytes)
        } else {
            b.take(route_bytes)
        }
    };
    let gate = route();
    let up = route();
    // The fused SwiGLU reads gate and up while it writes the tiles: they need a place of their own.
    let h16 = if exp_fuse(split) {
        let bytes = gemm::x_bytes(pairs, FF);
        if bytes <= end - tail.0 {
            tail.take(bytes)
        } else {
            b.take(bytes)
        }
    } else {
        up
    };
    let shared_bytes = t * ff * 4;
    let shared_gate = b.take(shared_bytes);
    let shared_up = b.take(shared_bytes);
    // SwiGLU updates the gate in place. Its pack runs after the up values are dead, and
    // the two packed f16 tiles together occupy the same space as the f32 up values (the routed tiles
    // of the fused form: `h16` above). Each of those "fit" claims is a tile-size invariant, so all three
    // are checked here (`plans_for_every_configuration`); a pair count or a tile size that outgrew one
    // would write over another family's operands.
    assert!(
        2 * packed <= ys_bytes,
        "the experts' packed inputs do not fit their output at {t} tokens"
    );
    assert!(
        gemm::x_bytes(pairs, FF) <= route_bytes,
        "the routed experts' lo tiles do not fit their gate / up storage at {pairs} pairs"
    );
    assert!(
        gemm::x_bytes(t as u32, FF) <= shared_bytes,
        "the shared expert's lo tiles do not fit its up storage at {t} tokens"
    );
    let s = MoeS {
        logits: b.take(t * 256 * 4),
        sg: shared_gate,
        su: shared_up,
        sh: shared_gate,
        sh16: shared_up,
        sh16_lo: shared_up + gemm::x_bytes(t as u32, FF),
        sgate: b.take(t * 64 * 4),
        ids: b.take(t * nu * 4),
        wts: b.take(t * nu * 4),
        g: gate,
        u: up,
        h: gate,
        ys,
        pair_of_slot: b.take(t * nu * 4),
        slot_of_pair: b.take(mp * 4),
        items: b.take(max_items(t as u32) as u64 * 16),
        x16p: ys,
        h16,
        x16p_lo: ys + packed,
        h16_lo: up + gemm::x_bytes(pairs, FF),
        hsum: b.take(mp * (ff / 256) * 32),
    };
    (s, b.0 - base)
}
pub(super) fn ple_s(base: u64, t: u64) -> (PleS, u64) {
    let mut b = Bump(base);
    let key = b.take(t * 8192 * 4);
    let s = PleS {
        key,
        value: b.take(t * 2048 * 4),
        // The PLE mixer reads each key into registers before writing its gated value.
        vs: key,
        xs: b.take((t + 9) * 8192 * 4),
    };
    (s, b.0 - base)
}

impl Prefill {
    /// The scratch at this context for chunks of `t` tokens (no allocation; `PF_F16` as in this
    /// process).
    pub(in crate::decode) fn plan_for(ctx: u32, t: u32) -> PrefillPlan {
        Self::plan(ctx, t).1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The plan is pure arithmetic over offsets — no device, no model — so every context the server can
    /// be started with and every chunk size can be planned here, in `cargo test --workspace`, without a
    /// card. What it checks is the part of `layout.rs` that is a comment and not code: each family's
    /// packed f16 tiles fitting the storage they are written over. The asserts live in `gdn_s`, `attn_s`
    /// and `moe_s`, so planning a configuration runs them; a tile size or a pair count that outgrew one
    /// would otherwise write over another family's operands and show up only as wrong tokens on the card.
    #[test]
    fn plans_for_every_configuration() {
        for &ctx in &[
            16384u32, 32768, 65536, 131072, 262144, 307200, 524288, 1048576,
        ] {
            for &t in &[64u32, 128, 256, 512, 1024, 2048] {
                let (a, plan) = Prefill::plan(ctx, t);
                assert_eq!(plan.tokens, t, "ctx {ctx}, {t} tokens");
                let bytes = plan.bytes();
                assert!(
                    bytes > 0 && bytes % 256 == 0,
                    "ctx {ctx}, {t} tokens: {bytes}"
                );
                // the family region is the largest family, and it is what the chunk's layers share
                let largest = plan.families.iter().map(|f| f.1).max().unwrap();
                assert!(largest <= a.fam_bytes && a.fam_bytes % 256 == 0);
                // the regions the plan carves are inside the scratch it returns
                assert!(bytes >= a.fam_bytes);
            }
        }
    }

    /// The plan never needs less for a bigger chunk, and stays inside a band that a region losing its
    /// size would leave. The exact figure is not pinned: it depends on the number format (`PF_F16`, and
    /// the server serves `f16` while these tests run `split`) and on `PF_MAX_TOK`.
    #[test]
    fn the_plan_grows_with_the_chunk() {
        let mut prev = 0;
        for &t in &[64u32, 128, 256, 512, 1024, 2048] {
            let (_, plan) = Prefill::plan(131072, t);
            let bytes = plan.bytes();
            assert!(
                bytes >= prev,
                "{t} tokens need less than the {prev} B chunk before it"
            );
            assert!(bytes < 600 << 20, "{t} tokens plan {bytes} B");
            prev = bytes;
        }
    }
}

// Both stable sorts scan 16 slots at a time. Only the dense products need
// a 64-column tile. Keep at most one dummy token after the real hits.
pub(super) fn routed_tokens(real: u32) -> u32 {
    real.next_multiple_of(16 / N_USED)
}

#[test]
fn tail_sort_fits_dense_scratch() {
    for real in 1..=4096u32 {
        let n = routed_tokens(real);
        assert!(n == real || n == real + 1);
        assert!((n * N_USED).is_multiple_of(16));
        let padded = real.next_multiple_of(64);
        assert_eq!(gemm::pad(n), padded);
        assert!(max_pairs(n) <= max_pairs(padded));
        assert!(max_items(n) <= max_items(padded));
    }
}
