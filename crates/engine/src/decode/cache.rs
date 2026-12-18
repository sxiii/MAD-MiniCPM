//! Host-side KV and checkpoint buffer accounting. Moving a buffer between seats,
//! a parked conversation and a free list never changes the charge.

use super::*;

/// Minimum host memory for tiered history, before the first checkpoint or park.
pub fn resident_host_bytes(ctx: u32, hot: u32, q8: bool, seqs: usize) -> u64 {
    if hot >= ctx {
        return 0;
    }
    let caches = (0..N_LAYER).filter(|&i| is_attn(i)).count() + 1;
    seqs as u64 * caches as u64 * AttnCache::host_bytes(ctx, q8)
}

/// All figures are requested Vulkan buffer bytes, excluding allocation padding,
/// model pages, weights, scratch and CPU-side token IDs. Peak includes transitions.
#[derive(Clone, Copy, Default, Debug)]
pub struct HostCacheMemory {
    pub budget_bytes: Option<u64>,
    pub total_bytes: u64,
    pub peak_bytes: u64,
    pub resident_kv_bytes: u64,
    /// Unused full history planes and at most one returned packed payload.
    pub spare_kv_bytes: u64,
    pub active_checkpoint_bytes: u64,
    pub free_checkpoint_bytes: u64,
    /// Reusable buffers freed under pressure since the decoder was created.
    pub reclaimed_bytes: u64,
    /// Checkpoint or parking allocations declined by the optional cap.
    pub refusals: u64,
}

impl HostCacheMemory {
    pub(super) fn new(resident: u64) -> Self {
        Self {
            total_bytes: resident,
            peak_bytes: resident,
            resident_kv_bytes: resident,
            ..Default::default()
        }
    }

    fn available(&self) -> u64 {
        self.budget_bytes
            .unwrap_or(u64::MAX)
            .saturating_sub(self.total_bytes)
    }

    fn check(&mut self, need: u64) -> Result<()> {
        let free = self.available();
        if need > free {
            self.refusals += 1;
            return Err(gpu::Error::OutOfBudget {
                heap: Heap::Host,
                need,
                free,
            });
        }
        Ok(())
    }
}

impl Decoder<'_> {
    /// Set before serving. Existing buffers must fit, including all resident seats.
    pub fn set_host_cache_budget(&mut self, budget: Option<u64>) -> Result<()> {
        if let Some(free) = budget
            && free < self.host_cache.total_bytes
        {
            let packed = self.packed_bytes();
            if free < self.host_cache.total_bytes - packed {
                return Err(gpu::Error::OutOfBudget {
                    heap: Heap::Host,
                    need: self.host_cache.total_bytes - packed,
                    free,
                });
            }
            self.release_packed();
            self.host_cache.reclaimed_bytes += packed;
        }
        self.host_cache.budget_bytes = budget;
        Ok(())
    }

    pub fn host_cache_memory(&self) -> HostCacheMemory {
        HostCacheMemory {
            spare_kv_bytes: self.host_spare_bytes() + self.packed_bytes(),
            active_checkpoint_bytes: self.slots.iter().map(|s| s.buf.size).sum::<u64>()
                + self.other_checkpoint_bytes(),
            free_checkpoint_bytes: self.slot_free.iter().map(|b| b.size).sum(),
            ..self.host_cache
        }
    }

    pub(crate) fn cache_refusals(&self) -> u64 {
        self.host_cache.refusals
    }

    fn packed_bytes(&self) -> u64 {
        self.packed_spare.iter().map(|b| b.size).sum()
    }

    pub(super) fn release_packed(&mut self) {
        self.packed_prefix = 0;
        for b in std::mem::take(&mut self.packed_spare) {
            self.free_cache(b);
        }
    }

    /// Check actual headroom and the independent cache cap. Discard only unused
    /// buffers and only when doing so can make this allocation fit.
    pub(super) fn cache_room(&mut self, need: u64, keep: u64, using_spare: bool) -> Result<()> {
        let free = self.gpu.budget(Heap::Host)?.free();
        let short = need
            .saturating_sub(self.host_cache.available())
            .max(need.saturating_add(keep).saturating_sub(free));
        if short > 0 {
            let slots: u64 = self.slot_free.iter().map(|b| b.size).sum();
            let spare = if using_spare {
                0
            } else {
                self.host_spare_bytes()
            };
            let packed = self.packed_bytes();
            if short <= slots + spare + packed {
                let before = self.host_cache.total_bytes;
                self.release_packed();
                if short > slots + packed {
                    self.host_spare_drop();
                }
                while before - self.host_cache.total_bytes < short {
                    let b = self.slot_free.pop().expect("counted free checkpoint");
                    self.free_cache(b);
                }
                self.host_cache.reclaimed_bytes += before - self.host_cache.total_bytes;
            }
        }
        self.host_cache.check(need)?;
        if short > 0 {
            self.gpu.check_budget(Heap::Host, need, keep)?;
        }
        Ok(())
    }

    pub(super) fn cache_buffer(&mut self, size: u64) -> Result<Buffer> {
        self.host_cache.check(size)?;
        let b = self
            .gpu
            .buffer(Heap::Host, size)
            .map_err(|e| e.host_cache_allocation(size))?;
        self.host_cache.total_bytes += b.size;
        self.host_cache.peak_bytes = self.host_cache.peak_bytes.max(self.host_cache.total_bytes);
        Ok(b)
    }

    pub(super) fn free_cache(&mut self, b: Buffer) {
        self.host_cache.total_bytes -= b.size;
        self.gpu.free(b);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resident_planes_and_exact_host_cap() {
        let gib = 1u64 << 30;
        assert_eq!(resident_host_bytes(131072, 131072, true, 1), 0);
        let one = resident_host_bytes(262144, 106496, true, 1);
        assert_eq!(one, 2992 << 20);
        assert_eq!(resident_host_bytes(262144, 41984, true, 2), 2 * one);
        let mut h = HostCacheMemory::new(2 * one);
        h.budget_bytes = Some(8 * gib);
        assert!(h.check(one).is_err());
        assert_eq!(h.refusals, 1);
        h.check(8 * gib - 2 * one).unwrap();
    }
}
