//! Vocabulary shortlist of the draft head.

use super::*;

struct Plan {
    list: Vec<u32>,
    slot_of: Vec<u32>,
}

/// Ordered static IDs and their reverse lookup. Validate the post-filter size
/// against both the sampler slice and the full-vocabulary logits scratch.
fn plan_shortlist(ids: &[u32], ring: u32) -> Result<Option<Plan>> {
    use crate::sample::SLICE;
    if ids.is_empty() && ring == 0 {
        return Ok(None);
    }
    let mut slot_of = vec![u32::MAX; N_VOCAB as usize];
    let mut list: Vec<u32> = Vec::with_capacity(ids.len().min(N_VOCAB as usize));
    for &t in ids {
        if t < N_VOCAB && slot_of[t as usize] == u32::MAX {
            slot_of[t as usize] = list.len() as u32;
            list.push(t);
        }
    }

    let cap = (list.len() as u32).checked_add(ring)
        .map(|n| n / SLICE * SLICE)
        .filter(|&n| n > ring && n <= N_VOCAB)
        .ok_or_else(|| gpu::Error::Missing(format!(
            "invalid draft shortlist with {} unique tokens and {ring} ring slots (slice {SLICE}, vocabulary {N_VOCAB})",
            list.len()
        )))?;
    for &t in &list[(cap - ring) as usize..] {
        slot_of[t as usize] = u32::MAX;
    }
    list.truncate((cap - ring) as usize);
    Ok(Some(Plan { list, slot_of }))
}

impl<'g> Decoder<'g> {
    /// Effective static count after filtering and rounding, before opening a GPU.
    pub fn shortlist_static_len(ids: &[u32], ring: u32) -> Result<usize> {
        Ok(plan_shortlist(ids, ring)?.map_or(0, |p| p.list.len()))
    }

    /// Draft-head shortlist (TODO 6.2): from now on the MTP drafts are picked among `ids` (most
    /// important first; duplicates and ids beyond the vocabulary are dropped) plus a ring of `ring`
    /// tokens added with [`Decoder::shortlist_add`]. The capacity is `ids.len() + ring` rounded down
    /// to whole sampler slices by trimming `ids`. An empty `ids` with `ring == 0` returns to the full
    /// head. Other inputs must leave at least one static token after filtering and
    /// rounding, and the total capacity must fit the full vocabulary.
    /// Only draft quality depends on this: the trunk verifies every token with the full head.
    pub fn set_shortlist(&mut self, ids: &[u32], ring: u32) -> Result<()> {
        // Validate before invalidating an existing shortlist and its commands.
        let plan = plan_shortlist(ids, ring)?;
        self.cmd_draft.clear();
        self.cmd_mtp = None;
        self.seats_stale();
        if let Some(sl) = self.short.take() {
            self.gpu.free(sl.head);
            self.gpu.free(sl.map);
        }
        let Some(Plan { list, slot_of }) = plan else {
            return Ok(());
        };
        let cap = list.len() as u32 + ring;
        let row = self.head.ty.row_bytes(2048);
        assert_eq!(row % 4, 0);
        let head = self.gpu.buffer(Heap::Device, cap as u64 * row)?;
        let mut map = self.gpu.buffer(Heap::Bar, cap as u64 * 4)?;
        {
            // SAFETY: nothing on the GPU uses the new buffer yet. Free ring slots repeat slot 0.
            let b = unsafe { map.bytes_mut() };
            for i in 0..cap as usize {
                let t = list.get(i).copied().unwrap_or(list[0]);
                b[4 * i..4 * i + 4].copy_from_slice(&t.to_le_bytes());
            }
        }
        let args = GatherArgs {
            src: self.head.w,
            dst: head.addr,
            map: map.addr,
            first: 0,
            words: (row / 4) as u32,
        };
        let k = &self.k.gather;
        self.gpu.once(|r| {
            // The frequency list plus ring can exceed 65,535 workgroups in X.
            for first in (0..cap).step_by(65535) {
                let n = (cap - first).min(65535);
                r.dispatch(k, [n, 1, 1], &GatherArgs { first, ..args });
            }
            r.barrier_host();
        })?;
        self.short = Some(Shortlist {
            head,
            map,
            cap,
            n_static: list.len() as u32,
            next: 0,
            slot_of,
            dirty: Vec::new(),
        });
        Ok(())
    }

    /// Whether the draft head can propose `tok`: `None` without a shortlist (the full head), else
    /// whether the shortlist holds it now (TODO B6: a target token outside it rejects the draft for
    /// certain).
    pub fn in_shortlist(&self, tok: u32) -> Option<bool> {
        self.short
            .as_ref()
            .map(|s| tok < N_VOCAB && s.slot_of[tok as usize] != u32::MAX)
    }

    /// (capacity, static slots) of the draft shortlist, if one is set.
    pub fn shortlist(&self) -> Option<(u32, u32)> {
        self.short.as_ref().map(|s| (s.cap, s.n_static))
    }

    /// Makes `tok` draftable: if the shortlist does not hold it, it takes the oldest ring slot (its row
    /// is gathered before the next draft). No-op without a shortlist or without a ring.
    pub fn shortlist_add(&mut self, tok: u32) {
        let Some(sl) = self.short.as_mut() else {
            return;
        };
        let ring = sl.cap - sl.n_static;
        if ring == 0 || tok >= N_VOCAB || sl.slot_of[tok as usize] != u32::MAX {
            return;
        }
        let slot = sl.n_static + sl.next % ring;
        // SAFETY: the GPU is idle between submissions.
        let b = unsafe { sl.map.bytes_mut() };
        let o = 4 * slot as usize;
        if sl.next >= ring {
            let old = u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
            sl.slot_of[old as usize] = u32::MAX;
        }
        b[o..o + 4].copy_from_slice(&tok.to_le_bytes());
        sl.slot_of[tok as usize] = slot;
        sl.next = if sl.next + 1 >= 2 * ring {
            ring
        } else {
            sl.next + 1
        };
        if !sl.dirty.contains(&slot) {
            sl.dirty.push(slot);
        }
    }

    /// Empties the ring: only the static tokens are draftable until [`Decoder::shortlist_add`] fills
    /// it again. The ring outlives [`Decoder::reset`]; a benchmark calls this per request so that a
    /// request does not start with the tokens of the one before it (TODO L8).
    pub fn shortlist_clear_ring(&mut self) {
        let Some(sl) = self.short.as_mut() else {
            return;
        };
        let ring = sl.cap - sl.n_static;
        // SAFETY: the GPU is idle between submissions.
        let b = unsafe { sl.map.bytes_mut() };
        let first: [u8; 4] = b[..4].try_into().unwrap();
        for slot in sl.n_static..sl.n_static + sl.next.min(ring) {
            let o = 4 * slot as usize;
            let old = u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
            sl.slot_of[old as usize] = u32::MAX;
            // a free slot repeats slot 0, as after `set_shortlist`
            b[o..o + 4].copy_from_slice(&first);
            if !sl.dirty.contains(&slot) {
                sl.dirty.push(slot);
            }
        }
        sl.next = 0;
    }

    /// Gathers the rows of the ring slots changed since the last draft.
    pub(super) fn shortlist_sync(&mut self) -> Result<()> {
        let Some(sl) = self.short.as_mut() else {
            return Ok(());
        };
        if sl.dirty.is_empty() {
            return Ok(());
        }
        sl.dirty.sort_unstable();
        let row = self.head.ty.row_bytes(2048);
        let (src, dst, map) = (self.head.w, sl.head.addr, sl.map.addr);
        let (k, dirty) = (&self.k.gather, &sl.dirty);
        self.gpu.once(|r| {
            // one dispatch per run of neighbouring slots
            let mut i = 0;
            while i < dirty.len() {
                let mut j = i + 1;
                while j < dirty.len() && dirty[j] == dirty[j - 1] + 1 {
                    j += 1;
                }
                r.dispatch(
                    k,
                    [(j - i) as u32, 1, 1],
                    &GatherArgs {
                        src,
                        dst,
                        map,
                        first: dirty[i],
                        words: (row / 4) as u32,
                    },
                );
                i = j;
            }
            r.barrier_host();
        })?;
        sl.dirty.clear();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sample::SLICE;
    use crate::spec::SHORTLIST_RING;

    #[test]
    fn validate_after_filtering_and_before_mutation() {
        assert!(plan_shortlist(&[], 0).unwrap().is_none());
        assert!(plan_shortlist(&[], SHORTLIST_RING).is_err());
        assert!(plan_shortlist(&[N_VOCAB], SHORTLIST_RING).is_err());
        assert!(plan_shortlist(&[1], u32::MAX).is_err());
        let mut ids: Vec<_> = (0..SLICE - 1).collect();
        ids.extend([0, N_VOCAB]);
        assert!(plan_shortlist(&ids, SHORTLIST_RING).is_err());
        ids.extend([SLICE - 1, SLICE]);
        let plan = plan_shortlist(&ids, SHORTLIST_RING).unwrap().unwrap();
        assert_eq!(plan.list, (0..SLICE).collect::<Vec<_>>());
        assert_eq!(plan.slot_of[(SLICE - 1) as usize], SLICE - 1);
        assert_eq!(plan.slot_of[SLICE as usize], u32::MAX);
        assert!(plan_shortlist(&ids, N_VOCAB).is_err());
    }

    #[test]
    fn arbitrary_ring_rounds_total_capacity() {
        let plan = plan_shortlist(&[2, 1, 2], SLICE - 1).unwrap().unwrap();
        assert_eq!(plan.list, [2]);
        assert_eq!(plan.slot_of[1], u32::MAX);
        assert_eq!(plan.slot_of[2], 0);
    }
}
