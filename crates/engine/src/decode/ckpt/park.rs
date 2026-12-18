//! Parking a sequence: its caches leave the card (or are handed over) and come back.

use super::*;

impl<'g> Decoder<'g> {
    /// Bytes per sequence position that [`Decoder::park`] copies (K/V cells and pooled keys of all
    /// caches; the pooled keys alone, 64 B per cache, when the sequence is handed over).
    pub fn park_bytes_per_token(&self) -> u64 {
        self.caches.len() as u64 * (2 * AttnCache::cell_bytes(self.kv_q8) + 64)
    }

    fn parked_cache_layout(&self, len: u32) -> (u64, u64) {
        (
            u64::from(len) * AttnCache::cell_bytes(self.kv_q8),
            u64::from(len).div_ceil(4) * 256,
        )
    }

    // A tiered decoder retains one returned payload. Keep both plane offsets
    // fixed as a conversation grows within a 1024-token allocation. Charge the
    // whole allocation to both budgets but transfer only the live ranges.
    fn capacity(&self, len: u32) -> (u64, u64) {
        let n = if self.kv_hot < self.ctx && len <= self.kv_hot {
            len.next_multiple_of(1024).min(self.kv_hot)
        } else {
            len
        };
        self.parked_cache_layout(n)
    }

    /// Whether [`Decoder::park`] hands the host blocks over at this length instead of copying the
    /// cells: a tiered cache and a sequence longer than its ring (TODO T5).
    pub fn parks_handed(&self, len: u32) -> bool {
        self.kv_hot < self.ctx && len > self.kv_hot
    }

    /// Payload without checkpoints or handed-over planes.
    pub(crate) fn park_payload(&self, len: u32) -> u64 {
        let (cells, pooled) = self.capacity(len);
        let cells = if self.parks_handed(len) { 0 } else { cells };
        (2 * cells + pooled) * self.caches.len() as u64
    }

    /// Copies everything the decoder holds of the first `len` positions into host memory (TODO 7.6): the
    /// K/V cells and pooled indexer keys of every attention cache (trunk and MTP, 12.7 KB per position
    /// with Q8_0 cells) — and hands over the checkpoints up to `len`, which carry the rest (recurrent
    /// state, raw-key rings). The decoder keeps its state but has no checkpoints afterwards. A parked
    /// sequence can be resumed at any of its checkpoints, so take one at `len` first if its end matters.
    /// Fails with `OutOfBudget` when host memory is short; nothing is changed then.
    ///
    /// A sequence longer than the ring of a tiered cache is handed over instead (TODO T5): it takes
    /// the decoder's host blocks along, which hold all its cells, and only the pooled keys are
    /// copied. The decoder goes on with the spare host blocks or new ones (`OutOfBudget` as above)
    /// and keeps of the sequence what the ring holds: go on with [`Decoder::restore_from`],
    /// [`Decoder::reset`] or [`Decoder::unpark`].
    pub fn park(&mut self, len: u32) -> Result<Parked> {
        self.park_for(len, None)
    }

    /// [`Decoder::park`] when `next` is the parked sequence that [`Decoder::unpark`] brings back
    /// right after it: if both are handed over, the decoder takes `next`'s host blocks at once and
    /// needs no others in between.
    pub fn park_for(&mut self, len: u32, next: Option<&mut Parked>) -> Result<Parked> {
        self.park_with(len, next, true, |_| Ok(()))
    }

    /// Reserve the destination before taking the end checkpoint. Only consume a
    /// donor's planes after the copies succeed. A donor can be the sequence
    /// returning immediately or a planned eviction whose planes become scratch.
    pub(crate) fn park_with(
        &mut self,
        len: u32,
        donor: Option<&mut Parked>,
        returning: bool,
        checkpoint: impl FnOnce(&mut Self) -> Result<()>,
    ) -> Result<Parked> {
        assert!(len > 0);
        let c = self.cache_layout();
        let handed = self.parks_handed(len);
        let donor = donor.filter(|p| handed && p.holds_host());
        let fresh = handed && donor.is_none() && self.host_spare.is_empty();
        let n = self.caches.len();
        let (cells, pooled) = self.parked_cache_layout(len);
        let (stride, pool_capacity) = self.capacity(len);
        let size = if handed {
            pooled
        } else {
            2 * stride + pool_capacity
        };
        let block = if fresh {
            AttnCache::host_bytes(self.ctx, self.kv_q8)
        } else {
            0
        };
        let using_spare = handed && donor.is_none() && !fresh;
        // A returned payload can be reused without allocating another set.
        if handed || self.packed_spare.first().is_some_and(|b| b.size != size) {
            self.release_packed();
        }
        let mut kv = std::mem::take(&mut self.packed_spare);
        let need = size * (n - kv.len()) as u64 + block * n as u64;
        if let Err(e) = self.cache_room(need, self.park_keep, using_spare) {
            self.packed_spare = kv;
            return Err(e);
        }
        self.packed_prefix = self.packed_prefix.min(len);
        debug_assert!(
            self.packed_prefix == 0 || (kv.len() == n && self.packed_prefix <= len && !handed)
        );
        // Keep the promised spare out of the free pool during the end checkpoint.
        let mut set = if using_spare {
            std::mem::take(&mut self.host_spare)
        } else {
            Vec::new()
        };
        let result = (|| {
            for _ in kv.len()..n {
                kv.push(self.cache_buffer(size)?);
                if fresh {
                    set.push(self.cache_buffer(block)?);
                }
            }
            checkpoint(self)?;
            // Taking the checkpoint can catch up the draft cache. Count
            // those writes before deciding how much of the spare to keep.
            let unchanged = self.packed_prefix;
            // A complete ring can go directly to the packed buffer. A cut
            // after wrap or an incomplete MTP ring still needs the mirror.
            let via_host = c.tiered() && !self.ring_covers(len);
            if via_host {
                self.tier_sync(len)?;
            }
            self.gpu.once(|r| {
                for (i, (src, dst)) in self.caches.iter().zip(&kv).enumerate() {
                    if handed {
                        r.copy(src, c.pooled(), dst, 0, pooled);
                        continue;
                    }
                    if via_host {
                        r.copy(&self.hosts[i], c.hk(), dst, 0, cells);
                        r.copy(&self.hosts[i], c.hv(), dst, stride, cells);
                    } else if unchanged < len {
                        // The returned buffer already has the unchanged prefix
                        // at the same offsets. Refresh pooled keys in full,
                        // including the block straddling a partial rewrite.
                        let skip = u64::from(unchanged) * AttnCache::cell_bytes(self.kv_q8);
                        r.copy(src, c.k() + skip, dst, skip, cells - skip);
                        r.copy(src, c.v() + skip, dst, stride + skip, cells - skip);
                    }
                    r.copy(src, c.pooled(), dst, 2 * stride, pooled);
                }
            })
        })();
        self.packed_prefix = 0;
        if let Err(e) = result {
            if using_spare {
                self.host_spare = std::mem::take(&mut set);
            }
            for b in kv.into_iter().chain(set) {
                self.free_cache(b);
            }
            return Err(e);
        }
        let mut host = Vec::new();
        if handed {
            if let Some(p) = donor {
                set = std::mem::take(&mut p.host);
                if returning {
                    self.tier_replaced(p.len);
                } else {
                    self.tier_handed();
                }
            } else {
                self.tier_handed();
            }
            host = self.hosts_swap(set);
        }
        self.checkpoint_trim(len, false);
        let p = Parked {
            len,
            kv,
            handed,
            host,
            slots: std::mem::take(&mut self.slots),
        };
        if handed && let Err(e) = self.rerecord_all() {
            self.unpark_drop(p);
            return Err(e);
        }
        Ok(p)
    }

    /// Puts a parked sequence back in place of the current one, whose checkpoints are dropped. The
    /// decoder then stands nowhere: [`Decoder::restore`] one of the parked checkpoints next.
    pub fn unpark(&mut self, p: Parked) -> Result<()> {
        let len = p.len;
        self.unpark_prefix(p, len)
    }

    pub(crate) fn unpark_prefix(&mut self, mut p: Parked, len: u32) -> Result<()> {
        assert!(len > 0 && len <= p.len);
        let c = self.cache_layout();
        let (_, full_pooled) = self.parked_cache_layout(p.len);
        let (_, pooled) = self.parked_cache_layout(len);
        assert_eq!(p.kv.len(), self.caches.len());
        if p.handed {
            // Handed over (TODO T5): its host blocks take the place of the decoder's, which become
            // the spare ones. Nothing but the pooled keys is copied; the cells come back into the
            // ring when the next submission asks for them (`tier_before`).
            assert!(c.tiered(), "parked by another decoder");
            assert_eq!(p.kv[0].size, full_pooled, "parked by another decoder");
            let mut r = Ok(());
            if !p.host.is_empty() {
                let old = self.hosts_swap(std::mem::take(&mut p.host));
                if self.host_spare.is_empty() {
                    self.host_spare = old;
                } else {
                    for b in old {
                        self.free_cache(b);
                    }
                }
                r = self.rerecord_all();
            }
            let r = r.and_then(|_| {
                self.gpu.once(|r| {
                    for (dst, src) in self.caches.iter().zip(&p.kv) {
                        r.copy(src, 0, dst, c.pooled(), pooled);
                    }
                })
            });
            return self.unparked(p, len, r);
        }
        let r = self.restore_packed(&p, len);
        self.unparked(p, len, r)
    }

    /// Every copied park fits in the ring at its original offsets. Restore
    /// the cells directly instead of copying through a second host buffer.
    fn restore_packed(&mut self, p: &Parked, len: u32) -> Result<()> {
        let c = self.cache_layout();
        let (stride, full_pooled) = self.capacity(p.len);
        let (cells, pooled) = self.parked_cache_layout(len);
        assert!(len <= self.kv_hot);
        assert_eq!(
            p.kv[0].size,
            2 * stride + full_pooled,
            "parked by another decoder"
        );
        let result = self.gpu.once(|r| {
            for (dst, src) in self.caches.iter().zip(&p.kv) {
                r.copy(src, 0, dst, c.k(), cells);
                r.copy(src, stride, dst, c.v(), cells);
                r.copy(src, 2 * stride, dst, c.pooled(), pooled);
            }
        });
        if c.tiered() {
            if result.is_ok() {
                self.tier_restored_ring(len);
            } else {
                self.tier_replaced(0);
            }
        }
        result
    }

    /// Brings the first `len` positions of a parked sequence back and leaves `p` as it is: for a
    /// request that shares only a prefix with it, so that the rest of the parked sequence can
    /// still be resumed later. `len` must be one of `p`'s checkpoints; the decoder stands there
    /// afterwards (as after [`Decoder::unpark`] + [`Decoder::restore`]) and has no checkpoints of
    /// its own. A handed-over sequence must hold its blocks. A short branch
    /// can go straight from these blocks into the destination ring.
    pub(crate) fn unpark_copy(&mut self, p: &Parked, len: u32) -> Result<()> {
        assert!(len > 0 && len <= p.len);
        let c = self.cache_layout();
        let (_, full_pooled) = self.parked_cache_layout(p.len);
        let (cells, pooled) = self.parked_cache_layout(len);
        assert_eq!(p.kv.len(), self.caches.len());
        let s = (p.slots.iter())
            .find(|s| s.len == len)
            .expect("no checkpoint at this length");
        let r = if p.handed {
            assert!(c.tiered(), "parked by another decoder");
            assert_eq!(p.kv[0].size, full_pooled, "parked by another decoder");
            assert!(
                !p.host.is_empty(),
                "the decoder runs on this sequence's blocks"
            );
            self.gpu.once(|r| {
                for (i, (dst, src)) in self.caches.iter().zip(&p.kv).enumerate() {
                    if len <= self.kv_hot {
                        r.copy(&p.host[i], c.hk(), dst, c.k(), cells);
                        r.copy(&p.host[i], c.hv(), dst, c.v(), cells);
                    } else {
                        r.copy(&p.host[i], c.hk(), &self.hosts[i], c.hk(), cells);
                        r.copy(&p.host[i], c.hv(), &self.hosts[i], c.hv(), cells);
                    }
                    r.copy(src, 0, dst, c.pooled(), pooled);
                }
            })
        } else {
            self.restore_packed(p, len)
        };
        if p.handed {
            if r.is_err() {
                self.tier_replaced(0);
            } else if len <= self.kv_hot {
                self.tier_restored_ring(len);
            } else {
                self.tier_replaced(len);
            }
        }
        // the decoder's own checkpoints belong to the sequence that was replaced
        self.checkpoint_trim(0, true);
        self.commit = 0;
        self.step_first = None;
        self.awaiting = 0;
        self.h_src = HSrc::Lost;
        r?;
        Self::restore_slot(self.gpu, &self.ckpt_parts(), s)?;
        self.h_src = s.h_src;
        self.mtp_pos = s.mtp_pos;
        Ok(())
    }

    /// Test hook: host memory that parking leaves free (default [`HOST_KEEP`]); a value above
    /// the machine's memory makes every park fail with `OutOfBudget`.
    #[doc(hidden)]
    pub fn set_park_keep(&mut self, bytes: u64) {
        self.park_keep = bytes;
    }

    /// The end of [`Decoder::unpark`]: `r` = how its copies went.
    fn unparked(&mut self, p: Parked, len: u32, r: Result<()>) -> Result<()> {
        if p.handed {
            // The ring will be refilled on the first submission.
            self.tier_replaced(len);
        }
        self.checkpoint_trim(0, true);
        self.commit = 0;
        self.step_first = None;
        self.awaiting = 0;
        self.h_src = HSrc::Lost;
        if !p.handed && self.kv_hot < self.ctx && r.is_ok() && self.packed_spare.is_empty() {
            self.packed_spare = p.kv;
            self.packed_prefix = len;
        } else {
            for b in p.kv {
                self.free_cache(b);
            }
        }
        self.slots = p.slots;
        // A failed copy can leave a mixture of the two sequences in VRAM.
        self.checkpoint_trim(if r.is_ok() { len } else { 0 }, r.is_err());
        self.trim_free_slots();
        r
    }

    /// Releases the memory of a parked sequence that will not come back.
    /// The host blocks of a handed-over sequence become the spare ones if there are none.
    pub fn unpark_drop(&mut self, p: Parked) {
        for b in p.kv {
            self.free_cache(b);
        }
        if self.host_spare.is_empty() {
            self.host_spare = p.host;
        } else {
            for b in p.host {
                self.free_cache(b);
            }
        }
        self.slot_free.extend(p.slots.into_iter().map(|s| s.buf));
        self.trim_free_slots();
    }

    pub(in crate::decode) fn trim_free_slots(&mut self) {
        while self.slot_free.len() + self.slots.len() > CKPT_SLOTS {
            let b = self.slot_free.pop().unwrap();
            self.free_cache(b);
        }
    }
}
