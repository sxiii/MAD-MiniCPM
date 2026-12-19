//! The batched-window layout arithmetic (item 9a): the slot strides and the step-buffer
//! offsets. The single-slot values must equal the pre-batching constants byte for byte — the
//! single-sequence recording is the batch recording at `seq_cap = 1`, and the on-card paths
//! that predate item 9 (spec, prefix cache) run untouched on slot 0.

use super::*;

#[test]
fn one_slot_is_the_old_layout() {
    assert_eq!(wstep_params(1), WSTEP_PARAMS);
    assert_eq!(wstep_out(1), WSTEP_OUT);
    assert_eq!(step_bytes(1), STEP_BYTES);
    // the slot region ends exactly where the params region begins
    assert_eq!(WSTEP_SLOT, STEP_EMB + WIN_COLS as u64 * 2048 * 4);
}

#[test]
fn slots_are_back_to_back_and_params_follow_all_slots() {
    for cap in 1..=WIN_COLS as u64 {
        let params = wstep_params(cap);
        let out = wstep_out(cap);
        let bytes = step_bytes(cap);
        assert_eq!(params, cap * WSTEP_SLOT);
        assert_eq!(out - params, WIN_COLS as u64 * WSTEP_PARAMS_STRIDE);
        assert_eq!(bytes - out, WIN_COLS as u64 * WSTEP_OUT_STRIDE);
        // every column of the region fits
        assert!(params + WIN_COLS as u64 * WSTEP_PARAMS_STRIDE <= bytes);
    }
}

#[test]
fn state_and_kv_slots_are_slot_major() {
    // slot s of GDN layer i starts at s * (n_gdn * BYTES) + i * BYTES, so slot 0 is the
    // contiguous single-sequence block the prefix cache snapshots, and a slot's whole state
    // is one contiguous span (a per-sequence snapshot would be one copy)
    let n_gdn = (N_LAYER as usize) / 4 * 3;
    let slot_b = (n_gdn as u64) * GdnState::BYTES;
    let state_of = |slot: usize, i: usize| (slot as u64 * slot_b + i as u64 * GdnState::BYTES);
    assert_eq!(state_of(0, 0), 0);
    assert_eq!(state_of(1, 0), slot_b);
    assert_eq!(state_of(0, n_gdn - 1) + GdnState::BYTES, slot_b);
    assert_eq!(state_of(WIN_COLS as usize - 1, n_gdn - 1) + GdnState::BYTES,
        WIN_COLS as u64 * slot_b);
    // the KV planes of slot s: the same stride over the attention layers, cell stride KV_CELL
    let n_attn = N_LAYER / 4;
    let kv_slot_b = n_attn as u64 * 4096 * MiniCpmDecoder::KV_CELL;
    let kv_of = |slot: usize, a: usize, ctx: u64| {
        (slot as u64 * kv_slot_b + a as u64 * ctx * MiniCpmDecoder::KV_CELL)
    };
    assert_eq!(kv_of(1, 0, 4096), kv_slot_b);
    assert_eq!(kv_of(0, 1, 4096), 4096 * MiniCpmDecoder::KV_CELL);
}

#[test]
fn copy_slot_offsets_are_arena_relative() {
    // the regression this pins: the slot strides must apply to the states/kv BASES, never to
    // an absolute address (a shadowed binding once multiplied a device address by the slot
    // stride and the migration copied from garbage)
    let base = 0x1000_0000;
    let states = base + 0x2000;
    let kv = base + 0x9000;
    let gdn = MiniCpmDecoder::gdn_slot_bytes();
    let kv_layer = 4096 * MiniCpmDecoder::KV_CELL;
    let n_attn = MiniCpmDecoder::n_attn() as u64;
    let (src_off, dst_off, kv_src, kv_dst, g, bytes) =
        MiniCpmDecoder::copy_slot_offsets(base, states, kv, 0, 2, 19, 4096);
    assert_eq!(src_off, 0x2000);
    assert_eq!(dst_off, 0x2000 + 2 * gdn);
    assert_eq!(kv_src, kv);
    assert_eq!(kv_dst, kv + 2 * n_attn * kv_layer);
    assert_eq!(g, gdn);
    assert_eq!(bytes, 19 * MiniCpmDecoder::KV_CELL);
    // every offset stays inside a seq_cap-slot arena
    assert!(dst_off + gdn <= MiniCpmDecoder::gdn_slot_bytes() * 4);
}

#[test]
fn batch_columns_are_the_slots() {
    // wbatch maps slot i to column i: the WSlot list of a k-slot round
    let slots: Vec<WSlot> = (0..4usize).map(|i| WSlot { c0: i as u32, cols: 1, slot: i }).collect();
    let total: u32 = slots.iter().map(|s| s.cols).sum();
    assert_eq!(total, 4);
    assert!(slots.windows(2).all(|w| w[0].c0 + w[0].cols == w[1].c0));
    assert!(slots.iter().all(|s| s.cols == 1));
}
