//! Which message starts of a prompt the engine is told about.

/// The message starts of `prompt` where its system part can end, ascending (for
/// [`engine::spec::Session::set_headers`]): the second `<|im_start|>` (`turn`) — the template opens every prompt
/// with a system block of its own, which holds the tool list — and the first one that opens a turn
/// other than `system`, behind the client's system message.
pub(super) fn header_marks(prompt: &[u32], turn: u32, system: Option<u32>) -> Vec<usize> {
    let mut starts = (0..prompt.len()).filter(|&i| prompt[i] == turn);
    let first = starts.next();
    let second = starts.next();
    let other = system.and_then(|s| {
        (first.into_iter().chain(second).chain(starts)).find(|&i| prompt.get(i + 1) != Some(&s))
    });
    second.into_iter().chain(other).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn where_the_system_part_ends() {
        // T = <|im_start|>, S / U / A = the roles' tokens
        let (t, s, u, a) = (9, 1, 2, 3);
        // the template's block, then the user turn
        assert_eq!(header_marks(&[t, s, 7, t, u, 7, t, a], t, Some(s)), [3, 3]);
        // tools block, the client's system message, the user turn
        let p = [t, s, 7, 7, t, s, 7, t, u, 7, t, a];
        assert_eq!(header_marks(&p, t, Some(s)), [4, 7]);
        // the role's token unknown: the second message start alone
        assert_eq!(header_marks(&p, t, None), [4]);
        // one message, none
        assert!(header_marks(&[t, s, 7], t, Some(s)).is_empty());
        assert!(header_marks(&[], t, Some(s)).is_empty());
    }
}
