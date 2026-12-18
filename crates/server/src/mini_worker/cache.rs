//! The one-conversation prefix cache (phase 8, item 8): the last text-only conversation's decoder
//! state, snapshotted at two committed boundaries — after its prompt (slot A) and after its
//! generation (slot B) — so the next request resumes from the longest prefix it agrees with
//! instead of re-decoding the whole prompt. The engine side is [`MiniCpmDecoder::save_gdn`] & co;
//! the snapshots are plain host vectors (the decoder downloads/uploads them).
//!
//! The resume rule: pick the largest snapshot boundary `b` with `b <= lcp` and `b < prompt.len()`
//! (the last prompt token's step is the first generated sample, so at least one token must be
//! fed). Restore, then feed `prompt[b..]` — the shared part rewrites identical KV cells and
//! re-injects the drafter's taps, so the run is bit-identical to a cold one.
//!
//! Slot A's GDN states go into a *pending* buffer when the prompt is done; both slots commit
//! together at [`PrefixCache::save_b`], so a request that fails mid-generation leaves the
//! previous conversation's cache intact (the KV blobs are written there only).

use super::driver::Driver;
use engine::minicpm::MiniCpmDecoder;
use engine::minicpm_dspark::DsparkDrafter;

/// The snapshots of the last text-only conversation. One conversation at a time: the worker is
/// single-sequence, and a request that is not text-only neither reads nor replaces the cache.
pub(super) struct PrefixCache {
    /// The decoded conversation: the prompt plus everything the engine consumed (research/01 §15).
    tokens: Vec<u32>,
    /// Slot A's boundary (the whole prompt fed); 0 = no slot A. Committed with [`Self::bound_b`].
    bound_a: u32,
    /// Slot B's boundary (the generation done); 0 = no slot B. The KV blobs are packed at it.
    bound_b: u32,
    /// Slot A: the GDN states after the prompt.
    gdn_a: Vec<u8>,
    /// Slot B: the GDN states after the generation.
    gdn_b: Vec<u8>,
    /// The target KV cells `0..bound_b`, packed per layer (slot A restores from these too).
    kv: Vec<u8>,
    /// The drafter's injected K/V cells `0..bound_b` (k then v plane, packed per layer); empty
    /// without a drafter.
    dkv: Vec<u8>,
    /// The GDN states of the request in flight (saved after its prompt, committed at [`Self::save_b`]).
    pending_gdn: Vec<u8>,
    /// Slot A's boundary of the request in flight.
    pending_len: u32,
}

/// Where a restore resumes from: the boundary and whether it is the generation slot.
pub(super) struct Resume {
    pub boundary: u32,
    pub slot_b: bool,
    /// The common prefix length the boundary was chosen for (the report's `prefix_n`).
    pub lcp: u32,
}

impl PrefixCache {
    pub(super) fn new() -> Self {
        PrefixCache {
            tokens: Vec::new(),
            bound_a: 0,
            bound_b: 0,
            gdn_a: Vec::new(),
            gdn_b: Vec::new(),
            kv: Vec::new(),
            dkv: Vec::new(),
            pending_gdn: Vec::new(),
            pending_len: 0,
        }
    }

    /// The restore plan for `prompt`: the largest snapshot boundary the common prefix allows.
    /// `None` = a cold run (nothing cached, or no boundary fits).
    pub(super) fn plan(&self, prompt: &[u32]) -> Option<Resume> {
        // the KV blobs (and so any restore) exist only with the generation slot; the two
        // boundaries commit together, so `bound_b == 0` means nothing is cached
        if self.bound_b == 0 {
            return None;
        }
        let lcp = self.lcp(prompt);
        let n = prompt.len() as u32;
        // the boundary must not pass the divergence, and must leave the last prompt token to feed
        let fits = |b: u32| b > 0 && b <= lcp && b < n;
        if fits(self.bound_b) {
            Some(Resume {
                boundary: self.bound_b,
                slot_b: true,
                lcp,
            })
        } else if fits(self.bound_a) {
            Some(Resume {
                boundary: self.bound_a,
                slot_b: false,
                lcp,
            })
        } else {
            None
        }
    }

    /// The length of the common prefix of the cached conversation and `prompt`.
    fn lcp(&self, prompt: &[u32]) -> u32 {
        let n = self.tokens.len().min(prompt.len());
        self.tokens[..n]
            .iter()
            .zip(&prompt[..n])
            .position(|(&a, &b)| a != b)
            .map_or(n as u32, |p| p as u32)
    }

    /// Slot A, after the whole prompt is fed: the GDN states of the conversation so far, into the
    /// pending buffer. The committed cache does not move until [`Self::save_b`].
    pub(super) fn save_a(&mut self, drv: &Driver<'_, '_>, prompt_len: u32) -> gpu::Result<()> {
        let n = MiniCpmDecoder::gdn_snapshot_bytes() as usize;
        self.pending_gdn.clear();
        self.pending_gdn.resize(n, 0);
        drv.save_gdn(&mut self.pending_gdn)?;
        self.pending_len = prompt_len;
        Ok(())
    }

    /// Slot B, after the generation: the GDN states, the KV and the drafter's injected K/V of the
    /// whole conversation (`len` cells — the worker's cell counter), and the token list; the
    /// pending slot A commits with them. The caller must have flushed the decoder first (a fully
    /// committed boundary).
    pub(super) fn save_b(
        &mut self,
        drv: &Driver<'_, '_>,
        tokens: &[u32],
        len: u32,
    ) -> gpu::Result<()> {
        let gdn_n = MiniCpmDecoder::gdn_snapshot_bytes() as usize;
        let kv_n =
            (MiniCpmDecoder::n_attn() as u64 * len as u64 * MiniCpmDecoder::KV_CELL) as usize;
        let dkv_n = DsparkDrafter::dkv_snapshot_bytes(len) as usize;
        self.gdn_b.clear();
        self.gdn_b.resize(gdn_n, 0);
        self.kv.clear();
        self.kv.resize(kv_n, 0);
        self.dkv.clear();
        self.dkv.resize(dkv_n, 0);
        drv.save_gdn(&mut self.gdn_b)?;
        drv.save_kv(&mut self.kv, &mut self.dkv, len)?;
        // the pending slot A (the prompt boundary of this same request) commits now
        std::mem::swap(&mut self.gdn_a, &mut self.pending_gdn);
        self.bound_a = self.pending_len;
        self.pending_len = 0;
        self.tokens.clear();
        self.tokens.extend_from_slice(tokens);
        self.bound_b = len;
        Ok(())
    }

    /// Restores the planned snapshot; returns the boundary (the cells already decoded).
    pub(super) fn restore(&self, drv: &mut Driver<'_, '_>, r: &Resume) -> gpu::Result<u32> {
        let gdn = if r.slot_b { &self.gdn_b[..] } else { &self.gdn_a[..] };
        drv.restore(gdn, &self.kv, &self.dkv, self.bound_b, r.boundary)?;
        Ok(r.boundary)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A cache with the given token list and boundaries, for the plan tests (the GPU side is
    /// covered on the card; the resume arithmetic is pure).
    fn cache(tokens: &[u32], a: u32, b: u32) -> PrefixCache {
        PrefixCache {
            tokens: tokens.to_vec(),
            bound_a: a,
            bound_b: b,
            gdn_a: Vec::new(),
            gdn_b: Vec::new(),
            kv: Vec::new(),
            dkv: Vec::new(),
            pending_gdn: Vec::new(),
            pending_len: 0,
        }
    }

    #[test]
    fn empty_cache_is_cold() {
        assert!(cache(&[], 0, 0).plan(&[1, 2, 3]).is_none());
    }

    #[test]
    fn no_divergence_takes_slot_b() {
        // the new prompt continues the whole cached conversation
        let c = cache(&[1, 2, 3, 4, 5], 3, 5);
        let r = c.plan(&[1, 2, 3, 4, 5, 6, 7]).unwrap();
        assert_eq!((r.boundary, r.slot_b, r.lcp), (5, true, 5));
    }

    #[test]
    fn divergence_before_b_falls_to_a() {
        // the cached reply (cells 3..5) is not in the new prompt: slot B is past the lcp
        let c = cache(&[1, 2, 3, 4, 5], 3, 5);
        let r = c.plan(&[1, 2, 3, 9, 9]).unwrap();
        assert_eq!((r.boundary, r.slot_b, r.lcp), (3, false, 3));
    }

    #[test]
    fn divergence_before_a_is_cold() {
        let c = cache(&[1, 2, 3, 4, 5], 3, 5);
        assert!(c.plan(&[1, 9, 3, 4, 5, 6]).is_none());
    }

    #[test]
    fn boundary_at_the_prompt_end_is_cold() {
        // the new prompt is exactly the cached prompt: the boundary leaves no token to feed
        let c = cache(&[1, 2, 3, 4], 3, 4);
        assert!(c.plan(&[1, 2, 3]).is_none());
        // the prompt diverges at the cached reply: slot B (4) is past the lcp (3), slot A fits
        let r = c.plan(&[1, 2, 3, 7]).unwrap();
        assert_eq!((r.boundary, r.slot_b), (3, false));
        // the prompt continues the whole conversation: slot B fits (4 <= lcp, 4 < 6)
        let r = c.plan(&[1, 2, 3, 4, 7, 8]).unwrap();
        assert_eq!((r.boundary, r.slot_b), (4, true));
    }

    #[test]
    fn slot_a_needs_slot_b() {
        // the two boundaries commit together: a request that failed mid-generation left the
        // previous cache intact, never a lone slot A over stale KV blobs
        let c = cache(&[1, 2, 3], 3, 0);
        // bound_b == 0 means no KV blob: only slot A could fit, and it must not restore
        assert!(c.plan(&[1, 2, 3, 4]).is_none());
    }

    #[test]
    fn lcp_counts_the_shared_prefix() {
        let c = cache(&[7, 8, 9], 0, 0);
        assert_eq!(c.lcp(&[7, 8, 9, 1]), 3);
        assert_eq!(c.lcp(&[7, 8]), 2);
        assert_eq!(c.lcp(&[]), 0);
        assert_eq!(c.lcp(&[7, 9]), 1);
    }
}