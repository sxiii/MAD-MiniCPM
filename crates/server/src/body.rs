//! The request body limit (TODO LW: a whole book goes in one request, not in client chunks).
//!
//! The fixed 64 MiB was sized for "a full context of text is a few MB of JSON"; a 70 MB file
//! arrived in client-side chunks instead. The limit is now `AMD_ENGINE_BODY_LIMIT_MB` (MiB,
//! minimum 1), defaulting to 128 MiB so a large file posts directly. The `Json` extractor
//! buffers the body, and at most `MAX_PENDING` requests are admitted, so the worst case is
//! 8 × the limit in RAM — fine beside the 62 GiB host budget.

/// The body limit in bytes: `AMD_ENGINE_BODY_LIMIT_MB` when set and parseable, else 128 MiB.
pub fn limit_bytes() -> usize {
    let mb = std::env::var("AMD_ENGINE_BODY_LIMIT_MB")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(128);
    mb.saturating_mul(1 << 20).max(1 << 20)
}

#[cfg(test)]
mod tests {
    use super::limit_bytes;

    #[test]
    fn default_is_128_mib() {
        // The env var is process-global; this test only reads it, and no test sets it.
        let v = std::env::var("AMD_ENGINE_BODY_LIMIT_MB").ok();
        let expected = v
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(128)
            .saturating_mul(1 << 20)
            .max(1 << 20);
        assert_eq!(limit_bytes(), expected);
    }
}
