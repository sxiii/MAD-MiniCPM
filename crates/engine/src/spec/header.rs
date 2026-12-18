//! Where the system part of a prompt ends: the positions that get a chunk end and a kept checkpoint
//! ([`super::Session::set_headers`], TODO DC9 / TT1).

/// A header position gets its chunk end and its checkpoint only this many tokens behind the one
/// before it (TODO TT1). The cut costs one more prefill chunk on the pass that first reads the header
/// (about 40–60 ms whatever its size); a resume behind it saves 1,024 tokens (0.2 s) or more. Without
/// the limit every prompt without tools ended its first chunk after the template's own 13-token system
/// block.
pub(super) const MIN: usize = 1024;

/// [`MIN`], or `CKPT_HEADER_MIN` (0 = the first mark alone, wherever it lies: DC9's rule).
pub(super) fn min() -> usize {
    static M: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *M.get_or_init(|| {
        std::env::var("CKPT_HEADER_MIN")
            .ok()
            .map_or(MIN, |v| v.parse().expect("CKPT_HEADER_MIN"))
    })
}

/// The header positions among `marks` (ascending): each at least `min` tokens behind the last one
/// taken, or behind the prompt's start. `min` = 0: the first mark alone.
pub(super) fn points(marks: &[usize], min: usize) -> Vec<usize> {
    if min == 0 {
        return marks.iter().copied().filter(|&m| m > 0).take(1).collect();
    }
    let mut v: Vec<usize> = Vec::new();
    for &m in marks {
        if m >= v.last().copied().unwrap_or(0) + min {
            v.push(m);
        }
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_points() {
        // a prompt of one user message, and one with a short system message: the template's own
        // system block is 13 tokens, no chunk ends there
        assert!(points(&[13, 13], MIN).is_empty());
        assert!(points(&[13, 24], MIN).is_empty());
        // Qwen Code: the tool list ends at 4,893, its system prompt at 8,194
        assert_eq!(points(&[4893, 8194], MIN), [4893, 8194]);
        // tools and no system message of the client: one point
        assert_eq!(points(&[4893, 4893], MIN), [4893]);
        // a short system message behind the tools: its end is not worth a second chunk
        assert_eq!(points(&[4893, 4950], MIN), [4893]);
        // a long system message without tools
        assert_eq!(points(&[13, 5013], MIN), [5013]);
        // DC9 as committed: the second message start, whatever its position
        assert_eq!(points(&[13, 5013], 0), [13]);
        assert!(points(&[], 0).is_empty());
        assert!(points(&[], MIN).is_empty());
    }
}
