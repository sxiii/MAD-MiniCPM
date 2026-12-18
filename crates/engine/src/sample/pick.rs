//! The head of the sampler output (TODO B10).

use super::SampleOut;

/// The head of a [`SampleOut`]: all a speculation round reads (TODO B10). The step buffer lives in
/// uncached BAR memory, where reading the whole 528 bytes costs ≈ 12 µs and these 16 bytes one read.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pick {
    pub token: u32,
    /// Candidates left after the chain (1 for greedy).
    pub n: u32,
    /// Top-2 logit margin (greedy draft sampler only).
    pub margin: f32,
    /// The draft head's second candidate ([`SampleOut::pad`], greedy draft sampler only; TODO O1),
    /// `u32::MAX` when it had none. Garbage in the window sampler's outputs, whose head nobody reads
    /// this way.
    pub alt: u32,
}

impl Pick {
    pub const BYTES: u64 = 16;

    /// From the first [`Pick::BYTES`] of a [`SampleOut`] in memory.
    pub fn from_bytes(b: &[u8]) -> Pick {
        assert!(b.len() as u64 >= Self::BYTES);
        // SAFETY: four plain 4-byte words; read_unaligned has no alignment needs.
        let w = unsafe { std::ptr::read_unaligned(b.as_ptr() as *const [u32; 4]) };
        Pick {
            token: w[0],
            n: w[1],
            margin: f32::from_bits(w[2]),
            alt: w[3],
        }
    }
}

impl SampleOut {
    /// Its head.
    pub fn pick(&self) -> Pick {
        Pick {
            token: self.token,
            n: self.n,
            margin: self.margin,
            alt: self.pad,
        }
    }
}
