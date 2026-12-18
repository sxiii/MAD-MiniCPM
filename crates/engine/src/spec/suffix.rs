//! Request-local suffix index (TODO C2): proposes the continuation of the longest earlier occurrence of
//! the sequence's last 3–8 tokens, for the trunk to verify like MTP drafts.
//!
//! Fed with prompt tokens and committed tokens only — never with drafts that were not accepted (there is
//! no API for them). One hash map per gram length from the hash of the gram to the position of its last
//! token, most recent occurrence wins. Bounded by the sequence: at most one entry per position and gram
//! length; a proposal costs one lookup per gram length plus a comparison of at most [`KMAX`] tokens.
//! The grams ending at the last position are indexed lazily, so the sequence never matches itself.

use std::collections::HashMap;

/// Shortest and longest gram looked up.
pub const KMIN: usize = 3;
pub const KMAX: usize = 8;

/// A proposal: the matched gram length and the tokens that followed its earlier occurrence.
#[derive(Clone, Debug, PartialEq)]
pub struct Proposal {
    pub k: usize,
    pub tokens: Vec<u32>,
}

/// An overwritten map entry: gram length, hash, the position it held (none: it was new).
type Undo = (u8, u64, Option<u32>);

#[derive(Default)]
pub struct SuffixIndex {
    toks: Vec<u32>,
    /// `maps[k - KMIN]`: hash of the k tokens ending at e → e.
    maps: [HashMap<u64, u32>; KMAX - KMIN + 1],
    /// Grams ending before this position are in the maps.
    done: usize,
    /// The entries overwritten since the oldest [`SuffixIndex::mark`], oldest first.
    undo: Vec<Undo>,
    /// The marks, oldest first: (tokens, `done`, length of `undo`) at each.
    marks: Vec<(usize, usize, usize)>,
}

fn hash(t: &[u32]) -> u64 {
    t.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &x| {
        (h ^ x as u64).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

impl SuffixIndex {
    /// An index over `toks` with the work of its first proposal done (TODO C7: for a prompt, on a host
    /// thread beside the GPU). Proposals are those of an index fed the same tokens.
    pub fn over(toks: Vec<u32>) -> SuffixIndex {
        let mut s = SuffixIndex {
            toks,
            ..Default::default()
        };
        s.catch_up(s.toks.len().saturating_sub(1));
        s
    }

    /// [`SuffixIndex::over`] of the tokens so far and `toks`: appends them and does the first proposal's
    /// work (TODO DC11: an index kept from the last request, fed only the new prompt tokens).
    pub fn extend(&mut self, toks: &[u32]) {
        self.feed(toks);
        self.catch_up(self.toks.len().saturating_sub(1));
    }

    /// Remembers this state on a stack: [`SuffixIndex::rollback`] comes back to it exactly (TODO DC11:
    /// a prompt's index, before the generation or the next prompt feeds it).
    pub fn mark(&mut self) {
        self.marks
            .push((self.toks.len(), self.done, self.undo.len()));
    }

    /// Tokens at the last mark, if any.
    pub fn marked(&self) -> Option<usize> {
        self.marks.last().map(|m| m.0)
    }

    /// Forgets every mark (and the log behind them).
    pub fn unmark(&mut self) {
        self.marks.clear();
        self.undo.clear();
    }

    /// Back to the state of the last [`SuffixIndex::mark`], which it pops (no-op without one), as if
    /// nothing was fed since: the overwritten entries come back, newest first.
    pub fn rollback(&mut self) {
        let Some((len, done, at)) = self.marks.pop() else {
            return;
        };
        for (k, h, old) in self.undo.drain(at..).rev() {
            let m = &mut self.maps[k as usize - KMIN];
            match old {
                Some(e) => m.insert(h, e),
                None => m.remove(&h),
            };
        }
        self.toks.truncate(len);
        self.done = done;
    }

    /// Appends tokens that are part of the sequence (prompt or committed).
    pub fn feed(&mut self, toks: &[u32]) {
        self.toks.extend_from_slice(toks);
    }

    /// The sequence indexed so far.
    pub fn tokens(&self) -> &[u32] {
        &self.toks
    }

    pub fn len(&self) -> usize {
        self.toks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.toks.is_empty()
    }

    /// Cuts the sequence back to `len` tokens (a request that resumes inside the old one). The maps are
    /// rebuilt on the next proposal.
    pub fn truncate(&mut self, len: usize) {
        if len < self.toks.len() {
            self.unmark();
            self.toks.truncate(len);
            if self.done > len.saturating_sub(1) {
                for m in &mut self.maps {
                    m.clear();
                }
                self.done = 0;
            }
        }
    }

    /// Indexes the grams ending at positions `done .. upto`.
    fn catch_up(&mut self, upto: usize) {
        for e in self.done..upto {
            for k in KMIN..=KMAX.min(e + 1) {
                let h = hash(&self.toks[e + 1 - k..=e]);
                let old = self.maps[k - KMIN].insert(h, e as u32);
                if !self.marks.is_empty() {
                    self.undo.push((k as u8, h, old));
                }
            }
        }
        self.done = self.done.max(upto);
    }

    /// Up to `max` tokens that followed the most recent earlier occurrence of the longest suffix of
    /// [`KMIN`] ..= [`KMAX`] tokens; `None` without one.
    pub fn propose(&mut self, max: usize) -> Option<Proposal> {
        let n = self.toks.len();
        if n < KMIN + 1 || max == 0 {
            return None;
        }
        // everything but the grams ending at the last token, which would match themselves
        self.catch_up(n - 1);
        for k in (KMIN..=KMAX.min(n - 1)).rev() {
            let gram = &self.toks[n - k..];
            if let Some(&e) = self.maps[k - KMIN].get(&hash(gram)) {
                let e = e as usize;
                if self.toks[e + 1 - k..=e] == *gram {
                    let end = (e + 1 + max).min(n);
                    return Some(Proposal {
                        k,
                        tokens: self.toks[e + 1..end].to_vec(),
                    });
                }
            }
        }
        None
    }
}

/// Where the next token falls (TODO C4): copies pay off inside tool calls, rarely in thinking.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Region {
    Think = 0,
    Answer = 1,
    Call = 2,
}

impl Region {
    pub fn as_str(self) -> &'static str {
        match self {
            Region::Think => "think",
            Region::Answer => "answer",
            Region::Call => "call",
        }
    }
}

/// When a suffix proposal replaces the MTP drafts of a round (TODO C4).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SuffixPolicy {
    /// Shortest match that is used, per [`Region`] (thinking, answer, tool call); `None` = never.
    pub min_k: [Option<usize>; 3],
    /// Token ids of `<think>`, `</think>`, `<tool_call>`, `</tool_call>`; without them every position is
    /// [`Region::Answer`].
    pub marks: Option<[u32; 4]>,
    /// Depth policy of MTP rounds inside a tool call ([`Region::Call`]) instead of the request's (TODO Z6);
    /// `None` = the same everywhere. Z5: depth 3 + 0.5 / 1 / 2 commits 9.8–9.9 % more tokens per ms than
    /// depth 2 + 0.5 / 1 in MTP rounds of tool calls, −1 … +0.2 % in thinking, −2.5 % in answer text.
    pub call_depth: Option<super::Depth>,
}

impl SuffixPolicy {
    /// Thinking never, answer text from 8 matched tokens, tool calls from 6. First from C1's replay and
    /// C3's costs (a 3-draft suffix round must commit more tokens than MTP does in the same ≈ 11 ms), then
    /// measured per class against the MTP time of the same tokens on the MTP block of 2026-12-07 (TODO M2,
    /// `bench/results/M2-20261207/`): tool calls from 6 take 0.86–0.90 of MTP's time, 4 ties, 3 and 5
    /// lose; thinking loses at every length. Answer text had too few rounds to move its bar.
    pub const AUTO: [Option<usize>; 3] = [None, Some(8), Some(6)];

    /// The same match length everywhere, no regions (`--suffix K`).
    pub fn uniform(k: usize) -> SuffixPolicy {
        SuffixPolicy {
            min_k: [Some(k); 3],
            marks: None,
            call_depth: None,
        }
    }

    /// Inside a tool call MTP rounds draft 3 and verify them by these margins (TODO Z6, part of `auto`
    /// since 2026-12-10): through the endpoint qwen-toolcall +1.6 %, qwen-patch +0.9 %, prose unchanged,
    /// the same text (`bench/results/Z6-20261210/`).
    pub const CALL_MARGINS: [f32; 3] = [0.5, 1.0, 2.0];

    /// [`SuffixPolicy::AUTO`] and [`SuffixPolicy::CALL_MARGINS`] with the marker ids.
    pub fn auto(marks: [u32; 4]) -> SuffixPolicy {
        SuffixPolicy {
            min_k: Self::AUTO,
            marks: Some(marks),
            call_depth: Some(super::Depth::Margins3(Self::CALL_MARGINS)),
        }
    }

    /// The depth policy of an MTP round in `region` ([`SuffixPolicy::call_depth`] inside a tool call, TODO
    /// Z6), else `base`.
    pub fn depth(&self, region: Region, base: super::Depth) -> super::Depth {
        self.call_depth
            .filter(|_| region == Region::Call)
            .unwrap_or(base)
    }

    /// The region after `toks`, starting from `r`.
    pub fn track(&self, mut r: Region, toks: &[u32]) -> Region {
        if let Some([think, think_end, call, call_end]) = self.marks {
            for &t in toks {
                if t == think {
                    r = Region::Think;
                } else if t == call {
                    r = Region::Call;
                } else if t == think_end || t == call_end {
                    r = Region::Answer;
                }
            }
        }
        r
    }
}

impl super::Session {
    /// The suffix index of `prompt`, made on a host thread beside the prompt's GPU work (TODO C7): the
    /// last prompt's index when that prompt is a prefix of this one, fed only the new tokens (TODO
    /// DC11: at 250K a rebuild kept a resent turn waiting 30 ms); otherwise a new one.
    pub(super) fn index_for(&mut self, prompt: &[u32]) -> std::thread::JoinHandle<SuffixIndex> {
        let p = prompt.to_vec();
        let kept = self.index.take();
        std::thread::spawn(move || {
            let Some(mut ix) = kept else {
                return SuffixIndex::over(p);
            };
            // a resent or rewritten turn: back to the prompt before the last one (its mark)
            if !p.starts_with(ix.tokens())
                && ix
                    .marked()
                    .is_some_and(|n| p.starts_with(&ix.tokens()[..n]))
            {
                ix.rollback();
            }
            if !p.starts_with(ix.tokens()) {
                return SuffixIndex::over(p);
            }
            // this state is the one a rewrite of this prompt's turn goes back to
            ix.unmark();
            ix.mark();
            ix.extend(&p[ix.len()..]);
            ix
        })
    }

    /// Keeps a request's suffix index for the next one, back at the state of its prompt.
    pub(super) fn keep_index(&mut self, index: Option<SuffixIndex>) {
        self.index = index.map(|mut ix| {
            ix.rollback();
            ix
        });
    }
}

#[cfg(test)]
mod tests;
