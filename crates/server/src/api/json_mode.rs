//! `response_format`: nothing constrains the sampler, so a JSON answer can arrive inside a markdown
//! code fence or with text after it. A non-streaming answer is cut down to the JSON itself
//! ([`json_only`]), a streamed one while it flows ([`JsonStream`]).

use serde_json::Value;

/// Whether the request asks for a JSON answer.
pub(super) fn wanted(req: &Value) -> bool {
    req.pointer("/response_format/type")
        .and_then(Value::as_str)
        .is_some_and(|t| t == "json_object" || t == "json_schema")
}

/// A JSON-mode answer without its code fence and without anything written after the JSON value (a
/// system prompt that asks for citations gets them appended). An answer that does not start with a
/// complete object or array is only unfenced.
pub(super) fn json_only(s: &str) -> &str {
    let t = strip_code_fence(s);
    let body = t.trim_start();
    if !body.starts_with(['{', '[']) {
        return t;
    }
    let mut values = serde_json::Deserializer::from_str(body).into_iter::<serde_json::Value>();
    match values.next() {
        Some(Ok(_)) => &body[..values.byte_offset()],
        _ => t,
    }
}

/// Removes a markdown code fence around a JSON answer (`response_format`): the whole answer must be
/// the fence, nothing may come before it. An answer cut off before the closing fence keeps its
/// content.
fn strip_code_fence(s: &str) -> &str {
    let t = s.trim_start();
    let Some(rest) = t.strip_prefix("```") else {
        return s;
    };
    // the language tag ("json") ends the opening line; a lone "```" is no fence
    let Some((_, rest)) = rest.split_once('\n') else {
        return s;
    };
    match rest.trim_end().strip_suffix("```") {
        // an answer cut off before the closing fence
        None => rest.trim(),
        Some(inner) => inner.trim(),
    }
}

/// [`json_only`] for a streamed answer, piece by piece: the opening fence line is never sent, nor is
/// anything after the JSON value (the closing fence, remarks). The end of the value is found by
/// counting brackets outside strings, so what is sent is not checked to be valid JSON. An answer
/// that is no object or array is only unfenced.
pub(super) struct JsonStream(Part);

enum Part {
    /// The start, kept back until it shows whether a fence opens it and what the answer starts with.
    Head(String),
    /// Inside the JSON value: open brackets, inside a string, after a backslash in it.
    Value {
        depth: usize,
        string: bool,
        escape: bool,
    },
    /// An answer that is no object or array. Inside a fence its trailing whitespace and backticks
    /// are kept back: they may be the closing fence.
    Text { fenced: bool, held: String },
    /// The value is complete: the rest is dropped.
    Done,
}

impl JsonStream {
    pub(super) fn new() -> Self {
        Self(Part::Head(String::new()))
    }

    /// The part of `s` (and of what was kept back) to send now.
    pub(super) fn push(&mut self, s: &str) -> String {
        match &mut self.0 {
            Part::Head(head) => {
                head.push_str(s);
                let t = head.trim_start();
                let (fenced, body) = match t.strip_prefix("```") {
                    // the language tag ends the opening line
                    Some(rest) => match rest.split_once('\n') {
                        Some((_, body)) => (true, body.trim_start()),
                        None => return String::new(),
                    },
                    None if "```".starts_with(t) => return String::new(),
                    None => (false, t),
                };
                if body.is_empty() {
                    return String::new();
                }
                let (value, body) = if body.starts_with(['{', '[']) {
                    (true, body.to_string())
                } else if fenced {
                    (false, body.to_string())
                } else {
                    (false, std::mem::take(head))
                };
                self.0 = if value {
                    Part::Value {
                        depth: 0,
                        string: false,
                        escape: false,
                    }
                } else {
                    Part::Text {
                        fenced,
                        held: String::new(),
                    }
                };
                self.push(&body)
            }
            Part::Value {
                depth,
                string,
                escape,
            } => {
                // every byte looked for is ASCII, so none is part of a longer character
                for (i, b) in s.bytes().enumerate() {
                    if *string {
                        match b {
                            _ if *escape => *escape = false,
                            b'\\' => *escape = true,
                            b'"' => *string = false,
                            _ => {}
                        }
                        continue;
                    }
                    match b {
                        b'"' => *string = true,
                        b'{' | b'[' => *depth += 1,
                        b'}' | b']' => {
                            *depth = depth.saturating_sub(1);
                            if *depth == 0 {
                                self.0 = Part::Done;
                                return s[..=i].to_string();
                            }
                        }
                        _ => {}
                    }
                }
                s.to_string()
            }
            Part::Text { fenced: false, .. } => s.to_string(),
            Part::Text { held, .. } => {
                held.push_str(s);
                let keep = held.trim_end_matches(|c: char| c.is_whitespace() || c == '`');
                let tail = held[keep.len()..].to_string();
                held.truncate(keep.len());
                std::mem::replace(held, tail)
            }
            Part::Done => String::new(),
        }
    }

    /// What was kept back, at the end of the answer.
    pub(super) fn finish(&mut self) -> String {
        match std::mem::replace(&mut self.0, Part::Done) {
            // too short to tell (a lone "```" is no fence), or a fence with nothing in it
            Part::Head(head) => strip_code_fence(&head).to_string(),
            Part::Text { held, .. } => {
                let t = held.trim_end();
                t.strip_suffix("```").unwrap_or(t).trim_end().to_string()
            }
            Part::Value { .. } | Part::Done => String::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{JsonStream, json_only, strip_code_fence};

    /// `answer` streamed in pieces of `n` bytes.
    fn streamed(answer: &str, n: usize) -> String {
        let mut st = JsonStream::new();
        let mut out = String::new();
        for piece in answer.as_bytes().chunks(n) {
            out += &st.push(std::str::from_utf8(piece).unwrap());
        }
        out + &st.finish()
    }

    #[test]
    fn a_streamed_answer_is_cut_like_a_whole_one() {
        for answer in [
            "```json\n{\"a\": [1, {\"b\": \"}]`\\\"\"}]}\n```",
            "```json\n{\"a\":1}\n```\n\nThat is all.",
            "  ```JSON\n[1,2]\n```  \n",
            "{\"fee\": 41}\n\n(fee.txt:2)",
            "\n[]",
            "{\"a\":",
            "```json\n{\"a\":",
            "No idea.",
            "```\nNo idea, see `x`\n```\n",
            "```",
            "``",
            "",
        ] {
            for n in [1, 2, 3, 5, 7, 1000] {
                assert_eq!(streamed(answer, n), json_only(answer), "{answer:?} by {n}");
            }
        }
    }

    #[test]
    fn a_streamed_value_is_sent_as_it_arrives() {
        let mut st = JsonStream::new();
        assert_eq!(st.push("```json\n{\"a\""), "{\"a\"");
        assert_eq!(st.push(": 1}\n```"), ": 1}");
        assert_eq!(st.push("\nDone."), "");
        assert_eq!(st.finish(), "");
    }

    #[test]
    fn drops_text_after_the_json() {
        assert_eq!(json_only("{\"fee\": 41}\n\n(fee.txt:2)"), "{\"fee\": 41}");
        assert_eq!(json_only("```json\n[1]\n```\n\nThat is all."), "[1]");
    }

    #[test]
    fn keeps_a_cut_off_or_non_json_answer() {
        assert_eq!(json_only("{\"a\":"), "{\"a\":");
        assert_eq!(json_only("No idea."), "No idea.");
    }

    #[test]
    fn strips_a_json_fence() {
        assert_eq!(strip_code_fence("```json\n{\"a\":1}\n```"), "{\"a\":1}");
    }

    #[test]
    fn strips_a_bare_fence() {
        assert_eq!(strip_code_fence("```\n[1,2]\n```"), "[1,2]");
    }

    #[test]
    fn strips_whitespace_around_the_fence() {
        assert_eq!(
            strip_code_fence("  ```JSON\n{\"a\":1}\n```  \n"),
            "{\"a\":1}"
        );
    }

    #[test]
    fn keeps_plain_json() {
        assert_eq!(strip_code_fence("{\"a\":1}"), "{\"a\":1}");
    }

    #[test]
    fn keeps_the_content_of_a_cut_off_fence() {
        assert_eq!(strip_code_fence("```json\n{\"a\":1}"), "{\"a\":1}");
    }

    #[test]
    fn keeps_text_before_the_fence() {
        let s = "Here you go:\n```json\n{}\n```";
        assert_eq!(strip_code_fence(s), s);
    }

    #[test]
    fn keeps_backticks_inside_the_json() {
        let s = "{\"code\":\"```x```\"}";
        assert_eq!(strip_code_fence(s), s);
    }
}
