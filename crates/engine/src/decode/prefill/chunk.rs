//! Choose the serving chunk on each load, after the decoder and draft shortlist are resident.

use super::*;

const LARGE: u32 = 2048;

fn server_chunk(name: &str, format: PrefillFormat, fits: impl FnOnce() -> bool) -> u32 {
    let model = name.split_once(" (").map_or(name, |(model, _)| model);
    if model.ends_with("RX 7900 XTX") && format == PrefillFormat::F16 && fits() {
        LARGE
    } else {
        1024
    }
}

impl Decoder<'_> {
    /// Only explicit overrides are known before loading a model.
    pub fn prefill_chunk() -> Option<u32> {
        format::explicit_chunk()
    }

    /// Keep this scope alive from scratch allocation through decoder teardown.
    #[must_use]
    pub fn select_server_chunk(&self) -> impl Drop + use<> {
        assert!(self.pf.is_none());
        let n = format::explicit_chunk().unwrap_or_else(|| {
            server_chunk(&self.gpu.name, prefill_format(), || {
                let bytes = Self::prefill_plan(self.ctx, LARGE).bytes();
                let fits = fits_large(self.gpu, bytes).unwrap_or(false);
                if !fits {
                    eprintln!("engine: insufficient prefill budget for 2048 tokens, using 1024");
                }
                fits
            })
        });
        format::Load::start(n)
    }
}

fn fits_large(gpu: &Gpu, scratch: u64) -> Result<bool> {
    let device = gpu.budget(Heap::Device)?.free();
    let shared = gpu.heap_index(Heap::Bar)? == gpu.heap_index(Heap::Device)?;
    let bar = if shared {
        None
    } else {
        Some(gpu.budget(Heap::Bar)?.free())
    };
    Ok(has_room(scratch, device, bar))
}

// The token positions and host-written PLE rows live in BAR. With resizable BAR these
// can share the same heap as scratch. Always leave the allocator's device reserve.
fn has_room(scratch: u64, device_free: u64, bar_free: Option<u64>) -> bool {
    let bar = PS_ROUND + 16 * u64::from(LARGE / att_round()) + u64::from(LARGE) * 2048 * 4;
    let device = scratch + gpu::DEVICE_KEEP;
    match bar_free {
        None => device_free >= device + bar,
        Some(free) => device_free >= device && free >= bar,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_promote_xtx_f16_when_it_fits() {
        let xtx = "AMD Radeon RX 7900 XTX (RADV NAVI31)";
        assert_eq!(server_chunk(xtx, PrefillFormat::F16, || true), 2048);
        assert_eq!(server_chunk(xtx, PrefillFormat::F16, || false), 1024);
        for f in [PrefillFormat::Split, PrefillFormat::Dense] {
            assert_eq!(server_chunk(xtx, f, || unreachable!()), 1024);
        }
        for name in ["RX 7900 XT", "RX 7900 XTXM", "AMD Radeon AI PRO R9700"] {
            assert_eq!(
                server_chunk(name, PrefillFormat::F16, || unreachable!()),
                1024
            );
        }
    }

    #[test]
    fn respect_both_heap_layouts_and_device_reserve() {
        let scratch = 420 << 20;
        let need = scratch + gpu::DEVICE_KEEP;
        let bar = Some(32 << 20);
        assert!(has_room(scratch, need, bar));
        assert!(!has_room(scratch, need - 1, bar));
        assert!(!has_room(scratch, need, Some(16 << 20)));
        assert!(!has_room(scratch, need, None));
        assert!(has_room(scratch, need + (32 << 20), None));
    }
}
