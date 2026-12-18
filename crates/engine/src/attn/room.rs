//! Per-sequence KV capacity and ring sizing.

use super::{AttnCache, SLOTS_MIN, kv_slots};

/// A tiered cache must fit the largest prefill chunk before its first round attends.
pub const HOT_MIN: u32 = 4096;
/// Cells per K/V plane on the card for a context of `ctx` cells: `ctx` (every cell there), or the ring of
/// a tiered cache (TODO T2). Tiered above 131072: the ring takes what today's cache at 131072 with Q8_0
/// cells takes less the pooled keys, in steps of 4,096 cells. `KV_HOT=n` (tests): a ring of `n` cells at
/// any context above `n`.
pub fn kv_hot(ctx: u32, q8: bool) -> u32 {
    let hot = match std::env::var("KV_HOT") {
        Ok(v) => v.parse().expect("KV_HOT: cells"),
        Err(_) if ctx > 131072 => {
            // the slot cache (TODO T3) comes out of the same bytes; the ring then in steps of 1,024
            let slots = kv_slots(ctx, 0);
            let card = AttnCache::bytes(131072, true)
                - (ctx as u64 / 4 + 8) * 256
                - AttnCache::slot_bytes(ctx, q8, slots);
            let step = if slots == 0 { 4096 } else { 1024 };
            (card / (2 * AttnCache::cell_bytes(q8)) / step * step) as u32
        }
        Err(_) => ctx,
    };
    if hot >= ctx {
        return ctx;
    }
    assert!(
        hot >= HOT_MIN && hot.is_multiple_of(1024),
        "ring of {hot} cells"
    );
    hot
}

/// Slots per cache ([`kv_slots`]) when the card's cache bytes are shared by `seqs` resident sequences
/// (TODO MA2): the slots are shared out too, down to [`SLOTS_MIN`].
pub fn seq_slots(ctx: u32, hot: u32, seqs: usize) -> u32 {
    let n = kv_slots(ctx, hot);
    if n == 0 || seqs <= 1 {
        return n;
    }
    (n / (seqs as u32).next_power_of_two()).max(SLOTS_MIN)
}

/// (cells, cells per K/V plane on the card) of each of `seqs` resident sequences on the card bytes
/// one sequence's caches take at a context of `ctx` cells (TODO MA2; `seqs` = 1: `ctx` and
/// [`kv_hot`]). An untiered cache is divided: every sequence has `ctx / seqs` cells for one or two seats,
/// all on the card. A tiered cache keeps `ctx` cells per sequence in host memory; the rings share
/// what one ring and its slot cache take, less the pooled keys, the raw-key rings and the slot
/// blocks of the other sequences and their recurrent state (`state` bytes each), in steps of 1,024
/// cells.
pub fn seq_room(ctx: u32, q8: bool, seqs: usize, state: u64) -> (u32, u32) {
    let hot = kv_hot(ctx, q8);
    if seqs <= 1 {
        return (ctx, hot);
    }
    let n = seqs as u64;
    if hot >= ctx {
        let each = ctx / (seqs as u32).next_power_of_two();
        return (each, each);
    }
    if std::env::var("KV_HOT").is_ok() {
        // tests: the ring that was asked for, for every sequence
        return (ctx, hot);
    }
    let cell = 2 * AttnCache::cell_bytes(q8);
    let fixed = AttnCache::bytes_hot(ctx, q8, 0);
    let one =
        AttnCache::bytes_hot(ctx, q8, hot) + AttnCache::slot_bytes(ctx, q8, kv_slots(ctx, hot));
    let slots = AttnCache::slot_bytes(ctx, q8, seq_slots(ctx, hot, seqs));
    // 11 caches share the bytes of the other sequences' state
    let left = one.saturating_sub(n * (fixed + slots) + (n - 1) * state.div_ceil(11));
    let each = (left / n / cell / 1024 * 1024) as u32;
    assert!(
        each >= HOT_MIN,
        "{seqs} sequences: a ring of {each} cells each"
    );
    (ctx, each.min(hot))
}
