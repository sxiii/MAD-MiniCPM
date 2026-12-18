//! Chunk size and number format of the prefill, per decoder thread.

/// Hard limit on the configured prefill chunk size.
pub const PF_MAX: u32 = if cfg!(feature = "kernel-tuning") {
    4096
} else {
    2048
};

// A worker owns one decoder and its scratch for the lifetime of a load.
// Other threads must never change the layout under a recorded dispatch.
thread_local! {
    static SERVING: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}
static CONFIGURED: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();

pub(super) struct Load(std::marker::PhantomData<std::rc::Rc<()>>);
impl Load {
    pub(super) fn start(n: u32) -> Self {
        assert!(
            SERVING.get().is_none(),
            "a server decoder is already active on this thread"
        );
        SERVING.set(Some(n));
        Self(std::marker::PhantomData)
    }
}
impl Drop for Load {
    fn drop(&mut self) {
        SERVING.set(None);
    }
}

#[test]
fn reload_can_shrink_and_grow() {
    for n in [2048, 1024, 2048] {
        let _load = Load::start(n);
        assert_eq!(pf_max(), n);
    }
    assert_eq!(SERVING.get(), None);
}

pub(super) fn configured_chunk() -> Option<u32> {
    std::env::var("PF_MAX_TOK").ok().map(|v| {
        let n: u32 = v.parse().expect("PF_MAX_TOK");
        assert!(
            n.is_multiple_of(64) && (64..=PF_MAX).contains(&n),
            "PF_MAX_TOK = {n}"
        );
        n
    })
}

/// An explicit chunk from either source: `--prefill-chunk` (stored in `CONFIGURED` by
/// [`set_prefill_chunk`]) or `PF_MAX_TOK`. The server's auto-selection must consult this, not
/// the env var alone, or the flag is silently overridden at load. Peeking at `CONFIGURED`
/// without initializing it keeps a later `set_prefill_chunk` legal.
pub(super) fn explicit_chunk() -> Option<u32> {
    resolve_explicit(CONFIGURED.get().copied(), configured_chunk())
}

fn resolve_explicit(configured: Option<Option<u32>>, env: Option<u32>) -> Option<u32> {
    configured.flatten().or(env)
}

/// The server selects a chunk at load. Standalone library users keep the 1,024-token baseline.
pub fn pf_max() -> u32 {
    SERVING
        .get()
        .or_else(|| *CONFIGURED.get_or_init(configured_chunk))
        .unwrap_or(1024)
}

/// Sets this process's chunk size at start (the server's `--prefill-chunk`); before the first use,
/// once. `PF_MAX_TOK` wins when it names the same value; a different one is an error, as with
/// `--kv-hot` / `KV_HOT`. Larger chunks raise prefill throughput (the Strata recipe's `--prefill
/// 8192` was +60% there, on their GEMM library) at the cost of scratch and scheduling granularity.
pub fn set_prefill_chunk(n: u32) -> Result<(), String> {
    if n == 0 || !n.is_multiple_of(64) || n > PF_MAX {
        return Err(format!("chunk {n}: a multiple of 64 from 64 to {PF_MAX}"));
    }
    if let Ok(v) = std::env::var("PF_MAX_TOK")
        && v.parse::<u32>().ok() != Some(n)
    {
        return Err(format!(
            "use either --prefill-chunk {n} or PF_MAX_TOK = {v}"
        ));
    }
    CONFIGURED.set(Some(n)).map_err(|_| {
        format!(
            "the prefill chunk is already in use ({:?})",
            CONFIGURED.get().unwrap()
        )
    })
}

/// Attention columns scored / attended per round (bounds the per-column scratch: scores, partial
/// sums). `ATT_ROUND` raises it — research/09 L3's cheap partial version: 128 / 256 amortise the
/// score, top-k and combine over more queries (19 ms of a 64 ms attention family at shallow depth),
/// and the round buffers grow with it. Power of two, 64..=256; per-column arithmetic is unchanged.
pub(super) fn att_round() -> u32 {
    static R: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *R.get_or_init(|| match std::env::var("ATT_ROUND") {
        Ok(v) => {
            let n: u32 = v.parse().unwrap_or_else(|_| panic!("ATT_ROUND = {v}"));
            assert!(
                n.is_power_of_two() && (64..=256).contains(&n),
                "ATT_ROUND = {n}: 64, 128 or 256"
            );
            n
        }
        Err(_) => 64,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_chunk_prefers_the_flag_over_the_env() {
        // --prefill-chunk stored in CONFIGURED wins; PF_MAX_TOK alone still counts;
        // neither means the server may auto-select.
        assert_eq!(resolve_explicit(Some(Some(512)), None), Some(512));
        assert_eq!(resolve_explicit(Some(Some(512)), Some(512)), Some(512));
        assert_eq!(resolve_explicit(None, Some(2048)), Some(2048));
        assert_eq!(resolve_explicit(Some(None), Some(2048)), Some(2048));
        assert_eq!(resolve_explicit(None, None), None);
    }

    #[test]
    fn chunk_validation_rejects_before_anything_is_set() {
        // every failure path returns before CHUNK is touched, so the process default stays intact
        assert!(set_prefill_chunk(0).is_err());
        assert!(set_prefill_chunk(63).is_err());
        assert!(set_prefill_chunk(65).is_err());
        assert!(set_prefill_chunk(PF_MAX + 64).is_err());
    }
}

/// Number format of the prefill products (TODO F7).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefillFormat {
    /// Operands in two f16 parts (about 22 bits): two or three products per multiply.
    Split,
    /// Dense products on single f16 operands, routed experts in two products.
    Dense,
    /// Single f16 operands everywhere: one product per multiply.
    F16,
}

impl PrefillFormat {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "0" | "split" => Some(Self::Split),
            "dense" => Some(Self::Dense),
            "1" | "f16" => Some(Self::F16),
            _ => None,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Split => "split",
            Self::Dense => "dense",
            Self::F16 => "f16",
        }
    }
}

static PF_FORMAT: std::sync::OnceLock<PrefillFormat> = std::sync::OnceLock::new();

/// Sets this process's format where `PF_F16` does not name one; before the first use, once.
pub fn set_prefill_format(f: PrefillFormat) {
    PF_FORMAT.set(f).expect("the prefill format is already set");
}

/// The format of this process: `PF_F16` (`0` / `split`, `dense`, `1` / `f16`), else what
/// [`set_prefill_format`] gave (the server: `f16`), else split (tests, gates, benchmarks).
pub fn prefill_format() -> PrefillFormat {
    match std::env::var("PF_F16") {
        Ok(v) => PrefillFormat::parse(&v).unwrap_or_else(|| panic!("PF_F16 = {v}")),
        Err(_) => PF_FORMAT.get().copied().unwrap_or(PrefillFormat::Split),
    }
}

/// Check the tuning paths before allocating buffers. Return whether D3 was requested.
#[cfg(feature = "kernel-tuning")]
pub(super) fn check_experiments(t: u64, split: bool, hot: u32, family: u64) -> gpu::Result<bool> {
    use super::{exp_fuse, gdn, gdn_s};
    if hot != 0 && t > u64::from(hot) {
        return Err(gpu::Error::Shader("prefill chunk exceeds KV ring".into()));
    }
    // Without fused packing the routed SwiGLU grid can exceed 65535 workgroups.
    let enabled = |key| std::env::var(key).is_ok_and(|v| v == "1");
    if t > 2048 && (!exp_fuse(split) || enabled("PF_MOE_MV") || enabled("PF_EXACT")) {
        return Err(gpu::Error::Shader(
            "chunks above 2048 require single f16 and fused expert packing".into(),
        ));
    }
    if !enabled("PF_GDN_PREP") {
        return Ok(false);
    }
    if split || enabled("PF_EXACT") {
        return Err(gpu::Error::Shader(
            "PF_GDN_PREP requires single f16 prefill".into(),
        ));
    }
    let used = gdn_s(0, t, 0, split).1;
    if used + t / 16 * gdn::PREP_BYTES > family {
        return Err(gpu::Error::Shader("GDN prep exceeds family scratch".into()));
    }
    Ok(true)
}

#[cfg(all(test, feature = "kernel-tuning"))]
#[test]
fn large_chunks_must_fit_ring_and_use_single_f16() {
    assert!(check_experiments(4096, false, 2048, u64::MAX).is_err());
    assert!(check_experiments(4096, true, 0, u64::MAX).is_err());
}
