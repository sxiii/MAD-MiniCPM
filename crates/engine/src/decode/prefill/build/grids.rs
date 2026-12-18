//! Prefill workgroup overrides are confined to tuning builds. Store the
//! dispatch count with its pipeline so a swap always changes both.
use super::*;

#[cfg(feature = "kernel-tuning")]
fn setting(key: &str, allowed: &[u32]) -> Result<Option<u32>> {
    let Ok(value) = std::env::var(key) else {
        return Ok(None);
    };
    match value.parse::<u32>() {
        Ok(wg) if allowed.contains(&wg) => Ok(Some(wg)),
        _ => Err(gpu::Error::Shader(format!(
            "{key} expects one of {allowed:?}"
        ))),
    }
}

pub(super) fn sort(gpu: &Gpu) -> Result<Kernel> {
    #[cfg(feature = "kernel-tuning")]
    if let Some(wg) = setting("PF_SORT_WG", &[256, 512, 1024])? {
        return gpu.kernel("pf_moe_sort", kernels::XP_PF_MOE_SORT, 32, &[wg]);
    }
    gpu.kernel("pf_moe_sort", kernels::PF_MOE_SORT, 32, &[])
}

pub(super) fn delta(gpu: &Gpu) -> Result<(Kernel, u32)> {
    #[cfg(feature = "kernel-tuning")]
    if let Some(wg) = setting("PF_GDN_WG", &[32, 64, 256, 512])? {
        if std::env::var("PF_GDN_PREP").is_ok_and(|v| v == "1") {
            return Err(gpu::Error::Shader(
                "PF_GDN_WG conflicts with PF_GDN_PREP".into(),
            ));
        }
        let k = gpu.kernel("pf_gdn_delta", kernels::XP_PF_GDN_DELTA, 32, &[wg])?;
        return Ok((k, 512 / wg));
    }
    Ok((
        gpu.kernel("pf_gdn_delta", kernels::PF_GDN_DELTA, 32, &[])?,
        4,
    ))
}

pub(super) fn gate_up(gpu: &Gpu) -> Result<(Kernel, u32)> {
    let name = "gemm_expgu_iq4_xs";
    #[cfg(feature = "kernel-tuning")]
    if let Some(wg) = setting("PF_GU_WG", &[64, 128])? {
        let k = gpu.kernel(name, kernels::XP_GEMM_EXPGU_IQ4_XS, 32, &[wg])?;
        return Ok((k, FF / (wg / 4)));
    }
    Ok((
        gpu.kernel(name, kernels::GEMM_EXPGU_IQ4_XS, 32, &[])?,
        FF / 64,
    ))
}
