//! Match chat delimiters at token boundaries and caller stop strings anywhere in content.

use super::{Mode, THINK_END, TOOL_END, TOOL_START, TextStream};
use tokenizer::{TokenType, Tokenizer};

#[derive(Clone, Copy)]
pub(super) enum Mark {
    ThinkEnd,
    ToolStart,
    ToolEnd,
    Stop,
}

#[derive(Clone, Copy)]
pub(super) enum Input<'a> {
    Bytes,
    Token(&'a Tokenizer, u32),
    End,
}

impl Input<'_> {
    fn accepts(self, tag: &str) -> bool {
        match self {
            Self::Bytes => true,
            Self::Token(tok, id) => {
                matches!(
                    tok.types[id as usize],
                    TokenType::Control | TokenType::UserDefined
                ) && tok.token_id(tag) == Some(id)
            }
            Self::End => false,
        }
    }
}

impl TextStream {
    fn marks(&self, input: Input<'_>) -> impl Iterator<Item = (&str, Mark)> {
        let stops: &[String] = if self.mode == Mode::Content {
            &self.stops
        } else {
            &[]
        };
        let tag = match self.mode {
            Mode::Think => Some((THINK_END, Mark::ThinkEnd)),
            Mode::Tool => Some((TOOL_END, Mark::ToolEnd)),
            Mode::Content => None,
        };
        let call = (self.tools.is_some() && self.mode != Mode::Tool)
            .then_some((TOOL_START, Mark::ToolStart));
        // A stop at the same offset as a tool opener takes precedence.
        stops.iter().map(|s| (s.as_str(), Mark::Stop)).chain(
            tag.into_iter()
                .chain(call)
                .filter(move |(s, _)| input.accepts(s)),
        )
    }

    pub(super) fn hit(&self, input: Input<'_>) -> Option<(usize, usize, Mark)> {
        self.marks(input)
            .filter_map(|(m, k)| {
                // In a buffered call an earlier spelling in an argument may be literal.
                let pos = if matches!(input, Input::Token(..)) && !matches!(k, Mark::Stop) {
                    self.hold.strip_suffix(m).map(str::len)
                } else {
                    self.hold.find(m)
                };
                pos.map(|i| (i, m.len(), k))
            })
            .min_by_key(|h| h.0)
    }

    /// Keep a buffered call or the longest suffix that can still become a marker.
    pub(super) fn keep(&self, input: Input<'_>) -> usize {
        if matches!(input, Input::End) {
            return 0;
        }
        let n = self.hold.len();
        if self.mode == Mode::Tool && !self.incremental {
            return n;
        }
        self.marks(input)
            .filter_map(|(m, _)| {
                (1..=n.min(m.len() - 1)).rev().find(|&k| {
                    self.hold.is_char_boundary(n - k) && m.starts_with(&self.hold[n - k..])
                })
            })
            .max()
            .unwrap_or(0)
    }
}
