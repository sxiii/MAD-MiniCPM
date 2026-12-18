//! Tiered K/V cache (TODO T2). Each cache group (trunk or MTP) keeps cells below `m` on
//! the host and cells `lo .. hi` in a ring on the card, cell `c` in slot `c % hot`.
//!
//! Before writing `pos .. pos + n`, refill missing ring cells from the host after a cut
//! or restore. The ring must cover `t .. pos` where `t = ring_end(pos, n) − hot`
//! (saturating). Mirror through at least `t` before any writes. This covers every
//! cell the writes evict, even for an unaligned chunk as large as the entire ring.
//! Normally copy whole grains to amortize the transfer over many decode steps.
//!
//! The kernels are the plain ones while a submission ends at or below [`crate::attn::shallow_limit`]
//! (TODO T3). They need the entire prefix in the ring at its original offsets.
//!
//! Parking (TODO T5): a sequence longer than the ring is parked by handing its host blocks over
//! ([`Decoder::park`]) — the cells are not copied. The decoder goes on with other host blocks (the
//! spare ones, new ones, or those of the sequence that comes back), which hold nothing: `m` = 0 with
//! the ring as it was, until a restore inside the parked sequence copies the prefix it keeps
//! ([`Decoder::restore_from`]), a reset empties the sequence, or a parked sequence takes its place
//! ([`Decoder::tier_replaced`]: its cells come back into the ring by the refill above).

use super::*;
use crate::attn::HOT_AHEAD;

/// See the module text.
#[derive(Clone, Copy, Default)]
pub(super) struct Tier {
    m: u32,
    lo: u32,
    hi: u32,
    // A copied park was restored straight into the ring. Delay rebuilding
    // its host history until a submission can actually read or evict it.
    from_ring: bool,
}

/// A range of cells to copy.
type Cells = Option<(u32, u32)>;

/// Exclusive end used to locate the oldest readable ring cell. All prefill rounds
/// see the writes of the entire padded chunk. Decode uses the fixed shader lookahead.
pub(super) fn ring_end(pos: u32, n: u32) -> u32 {
    pos + n.max(HOT_AHEAD)
}

// A rejected speculative column is still a write. After wrap even the
// first cell can differ, so the entire returned payload needs refreshing.
fn retained_prefix(prefix: u32, hot: u32, pos: u32, n: u32) -> u32 {
    if pos + n > hot { 0 } else { prefix.min(pos) }
}

impl Tier {
    pub(super) fn covers(groups: &[Tier; 2], len: u32) -> bool {
        groups.iter().all(|t| t.lo == 0 && t.hi >= len)
    }

    /// The copies to make before kernels run at `pos ..` and write `pos .. pos + n`: (host → ring,
    /// ring → host), in that order. The state is advanced as if they and the write were made.
    fn before(&mut self, hot: u32, pos: u32, n: u32) -> (Cells, Cells) {
        if self.hi > pos {
            // cut back: the ring's cells from `pos` on are not the sequence's
            self.lo = self.lo.min(pos);
        } else if self.hi < pos {
            // nothing of the sequence's end is in the ring (after `tier_replaced`)
            self.lo = pos;
        }
        self.hi = pos;
        assert!(n <= hot);
        let t = ring_end(pos, n).saturating_sub(hot);
        let mut refill = None;
        // After a cut, previously evicted cells can be needed by the plain
        // form. Keep the mirror cutoff t for mixed-depth pairs and the next wrap.
        let first = if pos + n <= crate::attn::shallow_limit(hot) {
            0
        } else {
            t
        };
        if self.lo > first {
            refill = Some((first, self.lo));
            self.lo = first;
        }
        if pos == 0 {
            self.from_ring = false;
        }
        let grain = if self.from_ring {
            t.next_multiple_of(GRAIN).min(pos)
        } else {
            (pos / GRAIN * GRAIN).max(t)
        };
        let mut mirror = None;
        if grain > self.m.max(self.lo) {
            mirror = Some((self.m.max(self.lo), grain));
        }
        self.m = grain;
        self.hi = pos + n;
        self.lo = self.lo.max(self.hi.saturating_sub(hot));
        (refill, mirror)
    }

    /// The ring → host copy after which host memory holds the cells below `len` (those of them the
    /// ring has: the others were never written).
    pub(super) fn sync(&mut self, len: u32) -> Cells {
        let r = (self.m.max(self.lo), len.min(self.hi));
        self.m = self.m.max(len);
        (r.0 < r.1).then_some(r)
    }

    /// Host memory holds the cells below `len` of a sequence and the ring nothing of it.
    fn replaced(len: u32) -> Tier {
        Tier {
            m: len,
            ..Tier::default()
        }
    }

    fn restored_ring(len: u32) -> Tier {
        Tier {
            hi: len,
            from_ring: true,
            ..Tier::default()
        }
    }

    /// The host blocks went away with a parked sequence: the new ones hold nothing, the ring is as
    /// it was. The sequence cannot go on from here (its cold cells are gone) until [`Tier::prefix`].
    fn handed(&mut self) {
        self.m = 0;
    }

    /// Host memory was given the sequence's cells below `len` again, and the sequence is cut back
    /// to `len` or below.
    fn prefix(&mut self, len: u32) {
        self.m = len;
    }
}

pub(super) const TRUNK: usize = 0;
pub(super) const MTP: usize = 1;
const GRAIN: u32 = 1024;

impl<'g> Decoder<'g> {
    /// Cells per K/V plane on the card: the ring of a tiered cache, `None` when every cell is there.
    pub fn kv_hot(&self) -> Option<u32> {
        (self.kv_hot < self.ctx).then_some(self.kv_hot)
    }

    /// The layout of every cache, relative to its buffers (`base` = 0; host offsets from `hk` / `hv`).
    pub(super) fn cache_layout(&self) -> AttnCache {
        AttnCache {
            ctx: self.ctx,
            base: 0,
            q8: self.kv_q8,
            hot: self.kv_hot,
            host: 0,
            slots: self.kv_slots,
            slot: 0,
        }
    }

    /// Slot cache (TODO T3): empties the maps of the group's caches — no block has a slot then.
    /// Their counters of slots given out so far go into [`super::trace::Acc::promoted`] first.
    fn slots_clear(&mut self, which: usize) -> Result<()> {
        let hands = self.slot_hand_sums()?;
        self.trace.promoted[which] += hands[which];
        let c = self.cache_layout();
        let n = self.slotbufs.len();
        let group = if which == TRUNK { 0..n - 1 } else { n - 1..n };
        self.gpu.once(|r| {
            for b in &self.slotbufs[group] {
                r.fill(b, 0, 16, 0);
                r.fill(b, 16, c.s_head_bytes() - 16, u32::MAX);
            }
        })
    }

    /// Copies the K and V cells `from .. to` (at most a ring) of the group's caches between ring and
    /// host memory.
    fn tier_copy(&self, which: usize, from: u32, to: u32, to_host: bool) -> Result<()> {
        self.tier_copy_on(&self.caches, &self.hosts, which, from, to, to_host)
    }

    /// [`Decoder::tier_copy`] on the caches and host blocks of any resident sequence.
    pub(super) fn tier_copy_on(
        &self,
        caches: &[Buffer],
        hosts: &[Buffer],
        which: usize,
        from: u32,
        to: u32,
        to_host: bool,
    ) -> Result<()> {
        if from >= to {
            return Ok(());
        }
        let (hot, c) = (self.kv_hot, self.cache_layout());
        assert!(to - from <= hot, "more cells than the ring holds");
        let cell = AttnCache::cell_bytes(self.kv_q8);
        // (first cell, cells) of the pieces that are contiguous in the ring
        let mut pieces = Vec::new();
        let mut at = from;
        while at < to {
            let n = (to - at).min(hot - at % hot);
            pieces.push((at, n));
            at += n;
        }
        let n = caches.len();
        let group = if which == TRUNK { 0..n - 1 } else { n - 1..n };
        self.gpu.once(|r| {
            for i in group {
                let (card, host) = (&caches[i], &hosts[i]);
                for (co, ho) in [(c.k(), c.hk()), (c.v(), c.hv())] {
                    for &(at, n) in &pieces {
                        let (a, b) = (co + u64::from(at % hot) * cell, ho + u64::from(at) * cell);
                        if to_host {
                            r.copy(card, a, host, b, u64::from(n) * cell);
                        } else {
                            r.copy(host, b, card, a, u64::from(n) * cell);
                        }
                    }
                }
            }
        })
    }

    /// Call before a submission whose attention kernels of group `which` run at positions `pos ..` and
    /// write the cells `pos .. pos + n` (the sequence holds the cells below `pos`). No-op when the
    /// cache is not tiered.
    pub(super) fn tier_before(&mut self, which: usize, pos: u32, n: u32) -> Result<()> {
        if self.kv_hot == self.ctx {
            return Ok(());
        }
        self.packed_prefix = retained_prefix(self.packed_prefix, self.kv_hot, pos, n);
        let t0 = super::trace::mono();
        // TODO T3: the plain kernels while they are the same bits; a change of form drops the recordings
        let a = &mut self.k.attn;
        let shallow = !a.shallow_off && crate::attn::shallow_next(a.shallow, self.kv_hot, pos + n);
        // TODO DC5: the one-pass top-k up to 131,072 cells (exact there) also in the ring forms
        let one = a.topk_one_on && crate::attn::shallow_next(a.topk_one, 131072, pos + n);
        if shallow != a.shallow || one != a.topk_one {
            a.shallow = shallow;
            a.topk_one = one;
            self.rerecord_all()?;
            let s = super::trace::mono() - t0;
            self.trace.flips += 1;
            self.trace.flip_s += s;
            if super::trace::on() {
                let to = if shallow { "shallow" } else { "ring" };
                let f = format!("pos={pos} n={n} group={which} to={to}");
                super::trace::emit("flip", t0, &f, s * 1e3);
            }
        }
        if self.kv_slots != 0 {
            // A slot holds a block of the sequence it was filled on. Blocks get slots only when they are
            // whole below `position of column 0 + HOT_AHEAD − ring`; `slot_top` is the highest such
            // bound so far. A cut back to a position at or above it rewrites no cell that has a slot;
            // one below it (or another sequence in host memory, `tier_replaced`) empties the map.
            if pos < self.slot_top[which] {
                self.slots_clear(which)?;
                self.slot_top[which] = 0;
            }
            let top = (pos + n + HOT_AHEAD).saturating_sub(self.kv_hot);
            self.slot_top[which] = self.slot_top[which].max(top);
        }
        let mut t = self.tier[which];
        let (refill, mirror) = t.before(self.kv_hot, pos, n);
        if let Some((from, to)) = refill {
            self.tier_copy(which, from, to, false)?;
            self.trace.refill += u64::from(to - from);
        }
        if let Some((from, to)) = mirror {
            self.tier_copy(which, from, to, true)?;
            self.trace.mirror += u64::from(to - from);
        }
        self.tier[which] = t;
        self.trace.tier_s += super::trace::mono() - t0;
        Ok(())
    }

    /// The tiered cache's bookkeeping summed over the decoder's life (TODO DC1 / DC2): callers take
    /// the difference of two readings.
    pub fn tier_acc(&self) -> super::trace::Acc {
        self.trace
    }

    /// Blocks promoted into the slot cache over the decoder's life, (trunk caches, MTP cache) (TODO
    /// DC2): one small submission that reads every cache's counter. Zeros without slots.
    pub fn slot_promotions(&self) -> Result<[u64; 2]> {
        let h = self.slot_hand_sums()?;
        Ok([0, 1].map(|g| self.trace.promoted[g] + h[g]))
    }

    /// The `hand` counters of the slot blocks (slots given out since the last clear), summed per group.
    fn slot_hand_sums(&self) -> Result<[u64; 2]> {
        let n = self.slotbufs.len();
        if n == 0 {
            return Ok([0, 0]);
        }
        let mut st = self.gpu.buffer(Heap::Host, 4 * n as u64)?;
        let r = self.gpu.once(|r| {
            for (i, b) in self.slotbufs.iter().enumerate() {
                r.copy(b, 0, &st, 4 * i as u64, 4);
            }
        });
        // SAFETY: the copy has finished (`once` waits); a mapped host buffer of 4 n bytes
        let words: Vec<u64> = unsafe { st.bytes_mut() }
            .chunks_exact(4)
            .map(|w| u32::from_le_bytes(w.try_into().unwrap()) as u64)
            .collect();
        self.gpu.free(st);
        r?;
        Ok([words[..n - 1].iter().sum(), words[n - 1]])
    }

    /// Host memory then holds the cells below `len` of every cache (for [`Decoder::park`]).
    pub(super) fn tier_sync(&mut self, len: u32) -> Result<()> {
        for which in [TRUNK, MTP] {
            let mut t = self.tier[which];
            if let Some((from, to)) = t.sync(len) {
                self.tier_copy(which, from, to, true)?;
            }
            self.tier[which] = t;
        }
        Ok(())
    }

    /// Host memory was given the cells below `len` of another sequence ([`Decoder::unpark`]): the
    /// rings hold nothing of it.
    pub(super) fn tier_replaced(&mut self, len: u32) {
        self.packed_prefix = 0;
        // the slots hold blocks of the sequence that was replaced: the next submission empties the maps
        self.slot_top = [u32::MAX; 2];
        self.tier = [Tier::replaced(len); 2];
    }

    /// Both groups must cover the entire prefix, even after a cut or a seat switch.
    pub(super) fn ring_covers(&self, len: u32) -> bool {
        len <= self.kv_hot && Tier::covers(&self.tier, len)
    }

    pub(super) fn tier_restored_ring(&mut self, len: u32) {
        self.packed_prefix = 0;
        assert!(len <= self.kv_hot);
        self.slot_top = [u32::MAX; 2];
        self.tier = [Tier::restored_ring(len); 2];
    }

    /// The host blocks were handed over with the sequence ([`Decoder::park`]) and the ones in
    /// their place hold nothing.
    pub(super) fn tier_handed(&mut self) {
        for t in &mut self.tier {
            t.handed();
        }
    }

    /// The host blocks were given the cells below `len` of the sequence that was handed over
    /// ([`Decoder::restore_from`]), which is cut back to `len`.
    pub(super) fn tier_prefix(&mut self, len: u32) {
        for t in &mut self.tier {
            t.prefix(len);
        }
    }

    /// Puts `set` in place of the host blocks and gives back the old ones. Every cache gets its
    /// block's address; the recorded command buffers still hold the old ones, so
    /// [`Decoder::rerecord_all`] has to follow.
    pub(super) fn hosts_swap(&mut self, set: Vec<Buffer>) -> Vec<Buffer> {
        assert_eq!(
            set.len(),
            self.hosts.len(),
            "host blocks of another decoder"
        );
        let old = std::mem::replace(&mut self.hosts, set);
        let mut at = self.hosts.iter().map(|b| b.addr);
        for l in &mut self.layers {
            if let Mixer::Attn(_, c) = &mut l.mixer {
                c.host = at.next().unwrap();
            }
        }
        self.mtp.cache.host = at.next().unwrap();
        assert!(at.next().is_none());
        old
    }

    /// Bytes of the spare host blocks: a set that a parked sequence left behind when it came back,
    /// kept for the next sequence that is handed over.
    pub fn host_spare_bytes(&self) -> u64 {
        self.host_spare.iter().map(|b| b.size).sum()
    }

    /// Releases the spare host blocks.
    pub fn host_spare_drop(&mut self) {
        for b in std::mem::take(&mut self.host_spare) {
            self.free_cache(b);
        }
    }
}

#[cfg(test)]
mod tests;
