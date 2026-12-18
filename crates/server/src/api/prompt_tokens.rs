use std::collections::HashMap;
use std::mem::size_of_val;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use tokenizer::{TokenType, Tokenizer};

const MARKER: &str = "<|im_start|>";
const MIN_BYTES: usize = 4096;
const MAX_BYTES: usize = 4 << 20;
const MAX_SPANS: usize = 4096;

type Spans = HashMap<Box<str>, Box<[u32]>>;

/// Reuse token IDs for exact rendered spans from the last accepted request.
pub(super) struct PromptTokens {
    marker_id: u32,
    previous: Arc<Mutex<Option<Spans>>>,
    /// Spans taken from the cache / tokenized.
    pub(super) hits: AtomicU64,
    pub(super) misses: AtomicU64,
}

/// The spans of a request that was tokenized through the cache and is not accepted yet.
/// [`Pending::commit`] makes them the cache for the next request; dropping it (the request was
/// rejected: too long for the context, a bad parameter) puts the cache back as it was, so a
/// request that never reaches the engine cannot replace the spans of the conversation before it.
pub struct Pending {
    slot: Arc<Mutex<Option<Spans>>>,
    /// Spans taken over from the cache, new ones, and what the request left in the cache.
    reused: Spans,
    fresh: Spans,
    rest: Spans,
}

impl Pending {
    pub fn commit(mut self) {
        self.rest.clear();
        let mut next = std::mem::take(&mut self.reused);
        next.extend(std::mem::take(&mut self.fresh));
        self.rest = next;
    }
}

impl Drop for Pending {
    fn drop(&mut self) {
        // after `commit`: the new spans; otherwise the old cache, whole again.
        // A poisoned lock (another thread panicked while holding it) must not turn this into a
        // panic inside `drop` — that would abort during unwind. The slot is plain data, so the
        // cache is taken as it is.
        let mut spans = std::mem::take(&mut self.rest);
        spans.extend(std::mem::take(&mut self.reused));
        *self.slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(spans);
    }
}

impl PromptTokens {
    pub(super) fn new(tok: &Tokenizer) -> Option<Self> {
        let marker_id = tok.token_id(MARKER)?;
        let marker = MARKER.as_bytes();
        let is_special = |ty| {
            matches!(
                ty,
                TokenType::Control | TokenType::UserDefined | TokenType::Unknown
            )
        };
        if !is_special(tok.types[marker_id as usize]) {
            return None;
        }
        // Splitting here is exact if the tokenizer always recognizes this marker.
        // Another special token could overlap it, including across either boundary.
        for (index, token) in tok.tokens.iter().enumerate() {
            if !is_special(tok.types[index]) {
                continue;
            }
            let other = token.as_bytes();
            if other.is_empty() {
                return None;
            }
            for shift in 1 - other.len() as isize..marker.len() as isize {
                if shift == 0 && index == marker_id as usize {
                    continue;
                }
                let start = shift.max(0) as usize;
                let skip = (-shift).max(0) as usize;
                let len = (marker.len() - start).min(other.len() - skip);
                if marker[start..start + len] == other[skip..skip + len] {
                    return None;
                }
            }
        }
        Some(Self {
            marker_id,
            previous: Arc::new(Mutex::new(Some(Spans::new()))),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        })
    }

    /// The token IDs of `prompt`, and (when the cache took part) the spans to
    /// [`Pending::commit`] once the request is accepted.
    pub(super) fn encode(&self, tok: &Tokenizer, prompt: &str) -> (Vec<u32>, Option<Pending>) {
        if !(MIN_BYTES..=MAX_BYTES).contains(&prompt.len()) {
            return (tok.encode(prompt, true), None);
        }
        // Leave concurrent callers free to tokenize independently while this one
        // owns the cached spans. Hold the lock only while transferring ownership.
        let previous = self.previous.lock().unwrap().take();
        let Some(previous) = previous else {
            return (tok.encode(prompt, true), None);
        };
        let mut p = Pending {
            slot: self.previous.clone(),
            reused: Spans::new(),
            fresh: Spans::new(),
            rest: previous,
        };
        let mut remaining = MAX_BYTES;
        let mut ids = Vec::new();
        for (index, span) in prompt.split(MARKER).enumerate() {
            if index != 0 {
                ids.push(self.marker_id);
            }
            if span.is_empty() {
                continue;
            }
            if let Some(hit) = p.reused.get(span).or_else(|| p.fresh.get(span)) {
                ids.extend_from_slice(hit);
                continue;
            }
            let room = |bytes: usize, p: &Pending| {
                p.reused.len() + p.fresh.len() < MAX_SPANS && bytes <= remaining
            };
            match p.rest.remove_entry(span) {
                Some((text, tokens)) => {
                    self.hits.fetch_add(1, Ordering::Relaxed);
                    ids.extend_from_slice(&tokens);
                    let bytes = span.len() + size_of_val(tokens.as_ref());
                    if room(bytes, &p) {
                        remaining -= bytes;
                        p.reused.insert(text, tokens);
                    } else {
                        // not part of the next cache, but still of this one if the request is rejected
                        p.rest.insert(text, tokens);
                    }
                }
                None => {
                    let tokens = tok.encode(span, true).into_boxed_slice();
                    self.misses.fetch_add(1, Ordering::Relaxed);
                    ids.extend_from_slice(&tokens);
                    let bytes = span.len() + size_of_val(tokens.as_ref());
                    if room(bytes, &p) {
                        remaining -= bytes;
                        p.fresh.insert(span.into(), tokens);
                    }
                }
            }
        }
        (ids, Some(p))
    }
}
