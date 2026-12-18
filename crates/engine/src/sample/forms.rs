//! The forms of the sampler's two candidate stages (TODO H3).

use super::*;

impl Sampler {
    /// The selection forms ([`Sampler::with_select`]) unless `SAMPLE_SEL=0`: then the bitonic sorts,
    /// the plain path (the default until TODO H3's card run of 2026-12-08).
    pub fn select_from_env() -> bool {
        std::env::var("SAMPLE_SEL").map_or(true, |v| v != "0")
    }

    /// `select`: stage 1 and stage 2 find their 64 best keys by selection (`sample_topk_sel`,
    /// `sample_pick_sel`: a threshold from bucket maxima, then a rank per candidate; `sample_top64` in
    /// `kernels/inc/sample.glsl`) instead of sorting all 4096 (`sample_topk`, `sample_pick`). The same
    /// keys in the same places, so the same [`SampleOut`] bit for bit (`--test sample_select`).
    pub fn with_select(gpu: &Gpu, select: bool) -> Result<Sampler> {
        let (topk, pick) = if select {
            (
                gpu.kernel("sample_topk_sel", kernels::SAMPLE_TOPK_SEL, 32, &[])?,
                gpu.kernel("sample_pick_sel", kernels::SAMPLE_PICK_SEL, 32, &[])?,
            )
        } else {
            (
                gpu.kernel("sample_topk", kernels::SAMPLE_TOPK, 32, &[])?,
                gpu.kernel("sample_pick", kernels::SAMPLE_PICK, 32, &[])?,
            )
        };
        Ok(Sampler {
            pen: gpu.kernel("sample_pen", kernels::SAMPLE_PEN, 32, &[])?,
            topk,
            pick,
            max1: gpu.kernel("sample_max1", kernels::SAMPLE_MAX1, 32, &[])?,
            max2: gpu.kernel("sample_max2", kernels::SAMPLE_MAX2, 32, &[])?,
        })
    }
}
