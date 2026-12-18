//! Room on the shelf of parked sequences: the byte budget, thinning, who goes.

use super::*;

impl Session {
    /// Set the budget for future parking decisions (default [`Config::PARK_BUDGET`]).
    /// Counts token IDs, checkpoints and packed attention caches, including pooled keys.
    /// The one set of handed-over host blocks is separate. Free host memory is checked
    /// independently before parking.
    pub fn set_park_budget(&mut self, bytes: u64) {
        self.budget = Some(bytes);
    }

    /// Compute the entire plan, including the end checkpoint, without changing any sequence.
    pub(super) fn plan_park(
        &self,
        dec: &Decoder,
        limit: usize,
        keep: Option<u64>,
        stays: bool,
        keep_live: &[u32],
        attempt: &mut ParkAttempt,
    ) -> std::result::Result<Plan, &'static str> {
        let len = self.fed as u32;
        let budget = attempt.budget_bytes;
        let slot = dec.checkpoint_bytes();
        let base = dec.park_payload(len) + u64::from(len) * 4;
        let mut live = dec.checkpoints();
        let count = live.iter().filter(|&&l| l < len).count();
        attempt.requested_bytes = base + (count + 1).min(CKPT_SLOTS) as u64 * slot;
        if base + slot > budget {
            return Err("shelf_budget");
        }
        let mut replace = None;
        if !live.contains(&len) {
            if live.len() == CKPT_SLOTS {
                let i = checkpoint_victim(&live, |l| keep_live.contains(&l))
                    .ok_or("protected_checkpoints")?;
                replace = Some(live.remove(i));
            }
            live.retain(|&l| l < len);
            live.push(len);
        } else {
            live.retain(|&l| l <= len);
        }
        let incoming = Candidate::new(
            base + live.len() as u64 * slot,
            self.clock + 1,
            dec.parks_handed(len),
            live,
            keep_live,
        );
        let shelf: Vec<_> = self
            .shelf
            .iter()
            .map(|s| {
                Candidate::new(
                    s.bytes(),
                    s.used,
                    s.p.handed(),
                    s.p.checkpoints(),
                    &s.marks.keep_lens(s.seq.len()),
                )
            })
            .collect();
        let mut plan = plan(&shelf, &incoming, limit, budget, keep, stays, slot).ok_or(
            if stays && limit < 2 {
                "shelf_count"
            } else {
                "shelf_budget"
            },
        )?;
        plan.replace = replace;
        Ok(plan)
    }

    /// The new parked sequence owns its buffers. Apply only the changes it requires.
    pub(super) fn commit_park(
        &mut self,
        dec: &mut Decoder,
        st: &mut Stats,
        p: &mut Parked,
        plan: Plan,
        mut attempt: ParkAttempt,
    ) {
        attempt.thinned = plan.thin.iter().map(|(_, drop)| drop.len()).sum();
        attempt.changed_existing =
            !plan.gone.is_empty() || plan.thin.iter().any(|(i, _)| *i < self.shelf.len());
        attempt.record(
            st,
            ParkOutcome::Parked,
            if p.handed() { "handover" } else { "copy" },
        );
        for (i, drop) in plan.thin {
            st.thinned += drop.len();
            let target = if i == self.shelf.len() {
                &mut *p
            } else {
                &mut self.shelf[i].p
            };
            dec.park_thin(target, &drop);
        }
        for i in plan.gone.into_iter().rev() {
            let reason = if p.handed() && self.shelf[i].p.handed() {
                "handover"
            } else if plan.count.contains(&i) {
                "shelf_count"
            } else {
                "shelf_budget"
            };
            self.evict(dec, st, i, reason);
        }
    }

    pub(super) fn evict(
        &mut self,
        dec: &mut Decoder,
        st: &mut Stats,
        i: usize,
        reason: &'static str,
    ) {
        let s = self.shelf.remove(i);
        st.evicted += 1;
        st.cache_events.push(CacheEvent::Evict {
            tokens: s.seq.len(),
            handed: s.p.handed(),
            reason,
        });
        dec.unpark_drop(s.p);
    }
}

/// A slot whose removal joins the two smallest gaps. Always keep the newest.
pub(super) fn checkpoint_victim(l: &[u32], protected: impl Fn(u32) -> bool) -> Option<usize> {
    (0..l.len().saturating_sub(1))
        .filter(|&i| !protected(l[i]))
        .min_by_key(|&i| l[i + 1] - if i == 0 { 0 } else { l[i - 1] })
}

pub(super) struct Plan {
    /// Checkpoint displaced to make the new end checkpoint at the slot limit.
    pub(super) replace: Option<u32>,
    /// Indices into the original shelf. The live sequence follows its last element.
    thin: Vec<(usize, Vec<u32>)>,
    pub(super) gone: Vec<usize>,
    count: Vec<usize>,
}

struct Candidate {
    entry: Entry,
    slots: Vec<u32>,
    keep: Vec<u32>,
}

impl Candidate {
    fn new(bytes: u64, used: u64, handed: bool, slots: Vec<u32>, keep: &[u32]) -> Self {
        Self {
            entry: Entry {
                bytes,
                tokens: slots.last().copied().unwrap_or_default(),
                used,
                handed,
            },
            slots,
            keep: keep.to_vec(),
        }
    }

    fn minimum(&self, slot: u64) -> Entry {
        let count = self
            .slots
            .iter()
            .rev()
            .skip(1)
            .filter(|l| !self.keep.contains(l))
            .count();
        Entry {
            bytes: self.entry.bytes - count as u64 * slot,
            ..self.entry
        }
    }
}

/// First select mandatory and LRU victims using the smallest acceptable entries.
/// Then remove only as many equally sized checkpoints as the survivors need.
fn plan(
    shelf: &[Candidate],
    incoming: &Candidate,
    limit: usize,
    budget: u64,
    keep: Option<u64>,
    stays: bool,
    slot: u64,
) -> Option<Plan> {
    let entries: Vec<_> = shelf
        .iter()
        .map(|s| {
            if Some(s.entry.used) == keep {
                s.entry
            } else {
                s.minimum(slot)
            }
        })
        .collect();
    let min = incoming.minimum(slot);
    let gone = victims(&entries, limit, budget, min.bytes, keep, stays, min.handed)?;
    let mut total = incoming.entry.bytes;
    let mut order = Vec::new();
    for (i, s) in shelf.iter().enumerate() {
        if gone.contains(&i) {
            continue;
        }
        if Some(s.entry.used) != keep {
            order.push((i, s));
        } else if !stays {
            continue;
        }
        total += s.entry.bytes;
    }
    order.sort_by_key(|(_, s)| s.entry.used);
    order.push((shelf.len(), incoming));
    let mut thin = Vec::new();
    for (i, s) in order {
        if total <= budget {
            break;
        }
        let mut slots = s.slots.clone();
        let mut drop = Vec::new();
        while total > budget {
            let Some(j) = checkpoint_victim(&slots, |l| s.keep.contains(&l)) else {
                break;
            };
            drop.push(slots.remove(j));
            total -= slot;
        }
        if !drop.is_empty() {
            thin.push((i, drop));
        }
    }
    debug_assert!(total <= budget);
    let count = if gone.is_empty() {
        Vec::new()
    } else {
        victims(
            &entries,
            limit,
            u64::MAX,
            min.bytes,
            keep,
            stays,
            min.handed,
        )?
    };
    Some(Plan {
        count,
        replace: None,
        thin,
        gone,
    })
}

/// A parked sequence as [`victims`] sees it.
#[derive(Clone, Copy)]
pub(super) struct Entry {
    tokens: u32,
    pub(super) bytes: u64,
    pub(super) used: u64,
    pub(super) handed: bool,
}

/// Approximate replay work saved per intervening switch. Age eventually outweighs
/// length. A tie goes to the older entry, as it does for equally long conversations.
pub(super) fn retention(tokens: u32, used: u64, now: u64) -> (u64, u64) {
    (
        (u64::from(tokens) << 16) / (now.saturating_sub(used) + 1),
        used,
    )
}

/// The shelf entries (ascending indices) that go so that a sequence of `bytes` (handed over:
/// `handed`) can be parked within `limit` sequences and the byte budget — the least valuable
/// first, never the one used at `keep` — or `None` if no choice of them makes room. `stays`: the
/// kept sequence remains on the shelf (otherwise it is about to leave and does not count).
pub(super) fn victims(
    shelf: &[Entry],
    limit: usize,
    budget: u64,
    bytes: u64,
    keep: Option<u64>,
    stays: bool,
    handed: bool,
) -> Option<Vec<usize>> {
    let now = shelf.iter().map(|s| s.used).max().unwrap_or(0);
    let kept = shelf.iter().position(|s| Some(s.used) == keep);
    // a kept sequence that comes back whole leaves the shelf: its bytes are not beside the new one
    // (TODO MA5: counted, two conversations of 47K + 54K tokens passed the budget and one was lost)
    let beside = kept.filter(|_| stays);
    if bytes + beside.map_or(0, |i| shelf[i].bytes) > budget {
        return None;
    }
    let mut gone = Vec::new();
    if handed {
        // One handed-over sequence at most: an older one goes, and its host blocks are the spare
        // ones the decoder goes on with.
        if stays && kept.is_some_and(|i| shelf[i].handed) {
            return None;
        }
        gone.extend((0..shelf.len()).filter(|&i| Some(i) != kept && shelf[i].handed));
    }
    let cap = limit + usize::from(kept.is_some() && !stays);
    loop {
        let left = (0..shelf.len()).filter(|i| !gone.contains(i));
        let held: u64 = (left.clone())
            .filter(|&i| stays || Some(i) != kept)
            .map(|i| shelf[i].bytes)
            .sum();
        if held + bytes <= budget && left.clone().count() < cap {
            break;
        }
        let i = left
            .filter(|&i| Some(i) != kept)
            .min_by_key(|&i| retention(shelf[i].tokens, shelf[i].used, now))?;
        gone.push(i);
    }
    gone.sort_unstable();
    Some(gone)
}

#[cfg(test)]
mod tests;
