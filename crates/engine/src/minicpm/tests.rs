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
fn max_ctx_is_the_native_context() {
    // the model's native qwen35moe.context_length; `attn_combine` tiles the chunks, so nothing
    // in the decoder caps the count but the arena budget
    assert_eq!(MAX_CTX, 262_144);
    assert_eq!(MAX_CTX.div_ceil(CHUNK), 4096); // 16 tiles of 256
}

/// The tiled merge of `kernels/attn_combine.comp` as arithmetic: the workgroup max of the chunk
/// maxima, then per tile the shared e/l (−1 for an empty chunk) and the ascending-chunk sums,
/// CB at a time. `part` is f32 [nch][258]: per chunk m, l, then the 256 accumulators. A tile
/// that covers every chunk is the old single-pass form; the tiled form must match it bit for bit.
const CB: usize = 11;
const TILE: usize = 256;
fn merge_tiled(part: &[f32], nch: usize, tile: usize) -> (f32, Vec<f32>) {
    let cell = |c: usize| &part[c * 258..c * 258 + 258];
    let mut mx = f32::NEG_INFINITY;
    for c in 0..nch {
        mx = mx.max(cell(c)[0]);
    }
    let mut sl = 0.0f32;
    let mut sa = vec![0.0f32; 256];
    let mut t0 = 0;
    while t0 < nch {
        let tend = (t0 + tile).min(nch);
        let mut sh_e = vec![-1.0f32; tile];
        let mut sh_l = vec![0.0f32; tile];
        for (i, c) in (t0..tend).enumerate() {
            let m = cell(c)[0];
            sh_e[i] = if m == f32::NEG_INFINITY { -1.0 } else { (m - mx).exp() };
            sh_l[i] = cell(c)[1];
        }
        let mut c0 = t0;
        while c0 < tend {
            for u in 0..CB {
                let c = (c0 + u).min(tend - 1);
                if c0 + u >= tend {
                    break;
                }
                let e = sh_e[c - t0];
                if e < 0.0 {
                    continue;
                }
                sl += e * sh_l[c - t0];
                for d in 0..256 {
                    sa[d] += e * cell(c)[2 + d];
                }
            }
            c0 += CB;
        }
        t0 += tile;
    }
    (sl, sa)
}

#[test]
fn tiled_combine_matches_the_single_pass() {
    let mut state = 0x2545_F491_4481u64;
    let mut rnd = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    };
    for &nch in &[1usize, 64, 255, 256, 257, 1000, 4096] {
        let mut part = vec![0.0f32; nch * 258];
        for c in 0..nch {
            // every 7th chunk empty (m = −inf), as a skipped chunk arrives
            part[c * 258] = if c % 7 == 3 { f32::NEG_INFINITY } else { rnd() as f32 * 4.0 };
            part[c * 258 + 1] = 2.0 + rnd() as f32; // l > 0
            for d in 0..256 {
                part[c * 258 + 2 + d] = rnd() as f32;
            }
        }
        let (sl1, sa1) = merge_tiled(&part, nch, nch.max(TILE)); // the old single-pass form
        let (sl2, sa2) = merge_tiled(&part, nch, TILE);
        assert_eq!(sl1, sl2, "nch {nch}");
        assert_eq!(sa1, sa2, "nch {nch}");
        // the merge of live chunks is finite and keeps the accumulator's range
        assert!(sl2 > 0.0 && sl2.is_finite());
        assert!(sa2.iter().all(|a| a.is_finite()));
    }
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
