//! Gather directly into caller-owned storage. Prompt reuse is local to one
//! disjoint output slice. No decoded rows survive a request or a draft window.
use super::{Config, GROUP, N_HEADS, Weights, group_rows, mixes};
use gguf::GgmlType;

const DIM: usize = 128;
const HALF: usize = GROUP * DIM;
pub const WIDTH: usize = N_HEADS * DIM;

/// Fill a small verification window or a single step, without a cache.
pub fn window_into(w: &Weights, history: &[u32], tokens: &[u32], out: &mut [f32]) {
    fill(
        &w.cfg,
        w.ple_table.ty(),
        w.ple_table.bytes(&w.model),
        history,
        tokens,
        out,
        None,
    );
}

// Only an index into already written output. A slot collision is a miss unless
// the complete pre-modulo hash matches. The two groups have separate slots.
type Index = [[(u64, usize); 256]; 2];

/// Fill a contiguous prompt tile after `history`, reusing repeated groups of
/// eight heads. Callers may process tiles in parallel with separate outputs.
pub fn prompt_into(w: &Weights, history: &[u32], tokens: &[u32], out: &mut [f32]) {
    let mut index: Index = [[(0, usize::MAX); 256]; 2];
    fill(
        &w.cfg,
        w.ple_table.ty(),
        w.ple_table.bytes(&w.model),
        history,
        tokens,
        out,
        Some(&mut index),
    );
}

#[inline]
fn fill(
    cfg: &Config,
    format: GgmlType,
    data: &[u8],
    history: &[u32],
    tokens: &[u32],
    out: &mut [f32],
    mut index: Option<&mut Index>,
) {
    assert_eq!(out.len(), tokens.len() * WIDTH);
    let stride = format.row_bytes(DIM as u64) as usize;
    let mut tail = history.iter().rev().copied();
    let mut prev = [tail.next(), tail.next()];
    for (i, &token) in tokens.iter().enumerate() {
        let keys = mixes(cfg, token, prev);
        prev = [Some(token), prev[0]];
        for (group, key) in keys.into_iter().enumerate() {
            let start = i * WIDTH + group * HALF;
            if let Some(slots) = index.as_deref_mut() {
                let slot = (key ^ (key >> 32)) as u8 as usize;
                let (old, from) = std::mem::replace(&mut slots[group][slot], (key, start));
                if old == key && from < start {
                    out.copy_within(from..from + HALF, start);
                    continue;
                }
            }
            let ids = group_rows(cfg, group, key);
            let rows = ids.map(|id| &data[id as usize * stride..][..stride]);
            // These eight reads usually touch independent pages. Issue the hints
            // together before decoding, so the CPU can overlap the misses.
            #[cfg(target_arch = "x86_64")]
            for row in rows {
                use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
                for line in row.chunks(64) {
                    // SAFETY: SSE is part of x86-64 and each line is a nonempty
                    // slice of the checked, live read-only tensor mapping.
                    unsafe { _mm_prefetch::<_MM_HINT_T0>(line.as_ptr().cast()) }
                }
            }
            for (row, dst) in rows
                .into_iter()
                .zip(out[start..start + HALF].chunks_exact_mut(DIM))
            {
                match format {
                    GgmlType::IQ4_NL => quant::deq_iq4_nl(row, dst),
                    ty => quant::dequantize(ty, row, dst),
                }
            }
        }
    }
}

#[test]
fn groups_match_scalar_rows_despite_collisions_and_resets() {
    let mut cfg = super::tests::cfg();
    cfg.ple_head_vocab.fill(37);
    cfg.ple_head_offsets = (0..16).map(|h| 37 * h).collect();
    // Include a zero hash, repeated halves with different older tokens, and
    // more distinct contexts than slots. Carry history across uneven splits.
    let mut ids = vec![
        0,
        0,
        0,
        0,
        4,
        5,
        6,
        4,
        5,
        6,
        7,
        5,
        6,
        cfg.ple_eos,
        5,
        6,
        cfg.ple_image,
        248057,
    ];
    ids.extend(0..513);
    let reference = super::rows_for_sequence(&cfg, &ids);
    for format in [GgmlType::IQ4_NL, GgmlType::BF16] {
        let stride = format.row_bytes(DIM as u64) as usize;
        let mut bytes = vec![0; 37 * N_HEADS * stride];
        for (i, row) in bytes.chunks_exact_mut(stride).enumerate() {
            for (j, b) in row.iter_mut().enumerate() {
                *b = (i * 13 + j * 7) as u8;
            }
        }
        let mut expected = vec![0.; ids.len() * WIDTH];
        for (&id, dst) in reference
            .iter()
            .flatten()
            .zip(expected.chunks_exact_mut(DIM))
        {
            quant::dequantize(format, &bytes[id as usize * stride..][..stride], dst);
        }
        for step in [1, 4, 127, ids.len()] {
            let mut out = vec![f32::NAN; expected.len()];
            for (i, dst) in out.chunks_mut(step * WIDTH).enumerate() {
                let start = i * step;
                let end = start + dst.len() / WIDTH;
                let mut index = [[(0, usize::MAX); 256]; 2];
                fill(
                    &cfg,
                    format,
                    &bytes,
                    &ids[..start],
                    &ids[start..end],
                    dst,
                    (step > 4).then_some(&mut index),
                );
            }
            assert!(
                out.iter()
                    .zip(&expected)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{format}, step {step}"
            );
        }
    }
}
