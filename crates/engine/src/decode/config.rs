//! Decoder constructors and per-sequence capacity.

use super::*;

impl<'g> Decoder<'g> {
    /// Allocates all per-sequence memory for `ctx` cells (F16 KV) and records the step.
    pub fn new(
        gpu: &'g Gpu,
        w: &DeviceWeights,
        ctx: u32,
        eps: f32,
        rope_base: f32,
        timed: bool,
    ) -> Result<Decoder<'g>> {
        // Tests: KV_Q8=1 runs any test of the F16 configuration on the Q8_0 cache.
        let q8 = std::env::var("KV_Q8").is_ok_and(|v| v == "1");
        Self::with_kv(gpu, w, ctx, eps, rope_base, timed, q8)
    }

    /// [`Decoder::new`] with the K/V cache format: `kv_q8` = Q8_0 cells (544 B per cell and layer
    /// instead of 1,024; a number-format change against the F16 parity configuration, TODO A8).
    pub fn with_kv(
        gpu: &'g Gpu,
        w: &DeviceWeights,
        ctx: u32,
        eps: f32,
        rope_base: f32,
        timed: bool,
        kv_q8: bool,
    ) -> Result<Decoder<'g>> {
        let hot = crate::attn::kv_hot(ctx, kv_q8);
        Self::with_tier(gpu, w, ctx, eps, rope_base, timed, kv_q8, hot)
    }

    /// [`Decoder::with_kv`] with the cells per K/V plane on the card: `hot` = `ctx` keeps every cell
    /// there; less makes the planes rings of `hot` cells with the whole history in host memory (TODO T2;
    /// [`crate::attn::kv_hot`] is the default).
    #[allow(clippy::too_many_arguments)]
    pub fn with_tier(
        gpu: &'g Gpu,
        w: &DeviceWeights,
        ctx: u32,
        eps: f32,
        rope_base: f32,
        timed: bool,
        kv_q8: bool,
        hot: u32,
    ) -> Result<Decoder<'g>> {
        Self::with_vision(gpu, w, ctx, eps, rope_base, timed, kv_q8, hot, false)
    }

    /// [`Decoder::with_tier`] for sequences with images (TODO V6): with `vision`, attention rotates by
    /// the positions set with [`Decoder::set_positions`] (4 MiB of BAR memory at 262144 cells) instead of
    /// the cell index, and prefill chunks take embedding rows ([`Decoder::prefill_cells`]). A text
    /// sequence gets the same bits either way; without `vision` the kernels are the ones built before
    /// vision existed.
    #[allow(clippy::too_many_arguments)]
    pub fn with_vision(
        gpu: &'g Gpu,
        w: &DeviceWeights,
        ctx: u32,
        eps: f32,
        rope_base: f32,
        timed: bool,
        kv_q8: bool,
        hot: u32,
        vision: bool,
    ) -> Result<Decoder<'g>> {
        Self::with_seqs(gpu, w, ctx, eps, rope_base, timed, kv_q8, hot, vision, 1)
    }
}

/// [`crate::attn::seq_room`] for this decoder's sequences: (cells, cells on the card) of each of
/// `seqs` resident sequences at a context of `ctx` cells.
pub fn seq_room(ctx: u32, kv_q8: bool, seqs: usize) -> (u32, u32) {
    let n_gdn = (0..N_LAYER).filter(|&i| !is_attn(i)).count() as u64;
    let state = n_gdn * GdnState::BYTES.next_multiple_of(256);
    crate::attn::seq_room(ctx, kv_q8, seqs, state)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attn::{kv_hot, kv_slots, seq_slots};

    /// Two resident sequences take no more card memory than one sequence's caches did.
    #[test]
    fn two_sequences_share_one_cache() {
        if ["KV_HOT", "KV_SLOTS"]
            .iter()
            .any(|v| std::env::var(v).is_ok())
        {
            return;
        }
        assert_eq!(seq_room(131072, true, 1), (131072, 131072));
        assert_eq!(seq_room(131072, true, 2), (65536, 65536));
        assert_eq!(seq_room(98304, true, 1), (98304, 98304));
        assert_eq!(seq_room(98304, true, 2), (49152, 49152));
        assert_eq!(seq_room(65536, false, 2), (32768, 32768));
        let one = kv_hot(262144, true);
        assert_eq!(seq_room(262144, true, 1), (262144, one));
        let (ctx, hot) = seq_room(262144, true, 2);
        assert_eq!(ctx, 262144);
        assert!(hot.is_multiple_of(1024) && hot >= crate::attn::HOT_MIN && 2 * hot < one);
        let card = |hot: u32, slots: u32| {
            11 * (AttnCache::bytes_hot(ctx, true, hot) + AttnCache::slot_bytes(ctx, true, slots))
        };
        let state = 30 * GdnState::BYTES.next_multiple_of(256);
        let (before, after) = (
            card(one, kv_slots(ctx, one)),
            2 * card(hot, seq_slots(ctx, hot, 2)) + state,
        );
        // within one step of the ring (1,024 cells of 11 caches, twice) below what one took
        assert!(
            after <= before && before - after < 2 * 11 * 1024 * 1088 + (1 << 20),
            "{before} {after}"
        );
        println!(
            "262144 with 2 sequences: rings of {hot} cells (one sequence: {one}), {} slots",
            seq_slots(ctx, hot, 2)
        );
    }
}
