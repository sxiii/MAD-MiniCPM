//! Token bytes → the parts of a chat answer: reasoning, content, tool calls.
//!
//! The generation prompt ends in `<think>` when thinking is on, so the answer starts inside its
//! reasoning; `</think>` switches to the content. With tools in the request, `<tool_call>` (in either
//! part) starts a call in the template's format
//!
//! ```text
//! <tool_call>\n<function=NAME>\n(<parameter=ARG>\nVALUE\n</parameter>\n)*</function>\n</tool_call>
//! ```
//! with its arguments as a JSON object: the value of a parameter the tool's schema types as a string is
//! taken as it stands, any other value is read as JSON (Python's `True` / `False` / `None` as JSON's;
//! kept as a string if it is none). A call is
//! held back until its end tag and given out whole, or — [`TextStream::incremental`], for streaming
//! answers — given out in pieces as it arrives (`call.rs`). Reasoning and content lose the whitespace around
//! them (the chat template trims both when it renders the turn as history, so what the client sends
//! back re-renders to the same tokens). Stop strings apply to the content only. Text that could still
//! become a tag or a stop string is held back until it is decided. In generated token streams
//! only the corresponding IDs delimit reasoning and calls. Quoted tags made of ordinary tokens
//! stay literal, even if a real delimiter follows in the same speculative group.

use tokenizer::Tokenizer;

mod call;
mod markers;
use markers::{Input, Mark};
mod tools;
pub use call::CallPart;
pub use tools::ToolTypes;
use tools::parse_call;

#[derive(Debug, PartialEq, Eq, Clone)]
pub struct ToolCall {
    pub name: String,
    /// A JSON object as text.
    pub arguments: String,
}

#[derive(Default, Debug, PartialEq, Eq)]
pub struct Delta {
    pub reasoning: String,
    pub content: String,
    pub tool_calls: Vec<ToolCall>,
    /// Pieces of tool calls, in order ([`TextStream::incremental`]; `tool_calls` is empty then).
    pub call_parts: Vec<CallPart>,
}

impl Delta {
    pub fn is_empty(&self) -> bool {
        self.reasoning.is_empty()
            && self.content.is_empty()
            && self.tool_calls.is_empty()
            && self.call_parts.is_empty()
    }
}

const THINK_END: &str = "</think>";
const TOOL_START: &str = "<tool_call>";
const TOOL_END: &str = "</tool_call>";

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Think,
    Content,
    /// Inside `<tool_call>`.
    Tool,
}

pub struct TextStream {
    /// Bytes that do not end a UTF-8 character yet.
    bytes: Vec<u8>,
    /// Text not yet given out: may be the start of a marker, or is a tool call so far.
    hold: String,
    mode: Mode,
    stops: Vec<String>,
    tools: Option<ToolTypes>,
    stopped: bool,
    /// Nothing of the current part was given out yet: its leading whitespace is dropped.
    at_start: bool,
    /// Whitespace that is only given out when more of the same part follows.
    ws: String,
    n_calls: usize,
    /// Give tool calls out in pieces.
    incremental: bool,
    /// The open call (`incremental`) and, until its name is out, its text so far.
    call: Option<call::Call>,
    call_raw: String,
}

impl TextStream {
    /// `thinking`: the answer starts inside its reasoning. `tools`: parse tool calls for these.
    pub fn new(thinking: bool, stops: Vec<String>, tools: Option<ToolTypes>) -> TextStream {
        TextStream {
            bytes: Vec::new(),
            hold: String::new(),
            mode: if thinking { Mode::Think } else { Mode::Content },
            stops: stops.into_iter().filter(|s| !s.is_empty()).collect(),
            tools,
            stopped: false,
            at_start: true,
            ws: String::new(),
            n_calls: 0,
            incremental: false,
            call: None,
            call_raw: String::new(),
        }
    }

    /// Tool calls come out as [`Delta::call_parts`] while they are written: the name first, then the
    /// text of the arguments. A call that the generation cuts short after its name stays unfinished.
    pub fn incremental(mut self, on: bool) -> TextStream {
        self.incremental = on;
        self
    }

    /// The answer starts inside a tool call: the prompt already ends in `<tool_call>` + `seed` (a
    /// forced call, `tool_choice` "required" or a named function). Needs `tools`.
    pub fn in_call(mut self, seed: &str) -> TextStream {
        assert!(self.tools.is_some());
        self.mode = Mode::Tool;
        self.hold = seed.to_string();
        self
    }

    /// The answer continues text of its first part that the prompt already ends with
    /// (`continue_final_message`): whitespace at its start belongs to the text.
    pub fn continued(mut self) -> TextStream {
        self.at_start = false;
        self
    }

    /// A stop string was found: nothing more comes out.
    pub fn stopped(&self) -> bool {
        self.stopped
    }

    /// Tool calls given out so far.
    pub fn tool_calls(&self) -> usize {
        self.n_calls
    }

    /// Parse a byte stream without token IDs. Here all tag spellings are structural.
    pub fn push(&mut self, bytes: &[u8]) -> Delta {
        let mut out = Delta::default();
        if self.stopped {
            return out;
        }
        self.append(bytes);
        self.scan(Input::Bytes, &mut out);
        out
    }

    /// One delta per worker group. Stops may span ordinary tokens or coincide with a tag.
    pub fn push_tokens(&mut self, tok: &Tokenizer, ids: impl IntoIterator<Item = u32>) -> Delta {
        let mut out = Delta::default();
        for id in ids {
            if self.stopped {
                break;
            }
            self.append(&tok.token_bytes(id));
            self.scan(Input::Token(tok, id), &mut out);
        }
        out
    }

    fn append(&mut self, bytes: &[u8]) {
        self.bytes.extend_from_slice(bytes);
        // the longest prefix of whole characters; invalid sequences become U+FFFD
        loop {
            match std::str::from_utf8(&self.bytes) {
                Ok(s) => {
                    self.hold.push_str(s);
                    self.bytes.clear();
                    break;
                }
                Err(e) => {
                    let n = e.valid_up_to();
                    self.hold
                        .push_str(std::str::from_utf8(&self.bytes[..n]).unwrap());
                    match e.error_len() {
                        Some(bad) => {
                            self.hold.push('\u{fffd}');
                            self.bytes.drain(..n + bad);
                        }
                        None => {
                            self.bytes.drain(..n);
                            break;
                        }
                    }
                }
            }
        }
    }

    /// The generation ended: gives out what was held back (an unfinished character is dropped, an
    /// unfinished tool call comes out as content).
    pub fn finish(&mut self) -> Delta {
        let mut out = Delta::default();
        if !self.stopped {
            self.bytes.clear();
            self.scan(Input::End, &mut out);
        }
        out
    }

    fn scan(&mut self, input: Input<'_>, out: &mut Delta) {
        let end = matches!(input, Input::End);
        loop {
            if let Some((i, len, kind)) = self.hit(input) {
                let head: String = self.hold.drain(..i + len).collect();
                let text = &head[..i];
                // a new part begins: the whitespace before it and at its start is dropped
                let mut fresh = true;
                match kind {
                    Mark::ThinkEnd => {
                        self.emit(text, out);
                        self.mode = Mode::Content;
                    }
                    Mark::ToolStart => {
                        self.emit(text, out);
                        self.mode = Mode::Tool;
                    }
                    Mark::ToolEnd if self.incremental => {
                        let call = self.feed_call(text, true, out);
                        self.mode = Mode::Content;
                        if !call {
                            let raw = std::mem::take(&mut self.call_raw);
                            self.emit(&format!("{TOOL_START}{raw}{TOOL_END}"), out);
                            fresh = false;
                        }
                    }
                    Mark::ToolEnd => {
                        self.mode = Mode::Content;
                        match parse_call(text, self.tools.as_ref().unwrap()) {
                            Some(c) => {
                                out.tool_calls.push(c);
                                self.n_calls += 1;
                            }
                            None => {
                                // not a call after all: it stays content
                                self.emit(&format!("{TOOL_START}{head}"), out);
                                fresh = false;
                            }
                        }
                    }
                    Mark::Stop => {
                        self.emit(text, out);
                        out.content.push_str(&self.ws);
                        self.stopped = true;
                        self.hold.clear();
                        return;
                    }
                }
                if fresh {
                    self.ws.clear();
                    self.at_start = true;
                }
                continue;
            }
            let n = self.hold.len();
            let keep = self.keep(input);
            let head: String = self.hold.drain(..n - keep).collect();
            if self.mode == Mode::Tool && self.incremental {
                // cut short: a call whose name is out stays as it is
                let call = self.feed_call(&head, false, out);
                if end {
                    self.mode = Mode::Content;
                    self.call = None;
                    if !call {
                        let raw = std::mem::take(&mut self.call_raw);
                        self.emit(&format!("{TOOL_START}{raw}"), out);
                    }
                }
            } else if self.mode == Mode::Tool {
                if end {
                    self.mode = Mode::Content;
                    self.emit(&format!("{TOOL_START}{head}"), out);
                }
            } else {
                self.emit(&head, out);
            }
            if end && self.mode == Mode::Content {
                out.content.push_str(&self.ws);
                self.ws.clear();
            }
            return;
        }
    }

    /// More of the open call's body (`last`: all of it). `false`: it is no call so far, its text is
    /// in `call_raw`.
    fn feed_call(&mut self, text: &str, last: bool, out: &mut Delta) -> bool {
        let mut call = self.call.take().unwrap_or_else(|| {
            self.call_raw.clear();
            call::Call::new()
        });
        let was = call.committed();
        if !was {
            self.call_raw.push_str(text);
        }
        call.feed(
            text,
            last,
            self.tools.as_ref().unwrap(),
            &mut out.call_parts,
        );
        let now = call.committed();
        if now && !was {
            self.n_calls += 1;
            self.call_raw.clear();
        }
        self.call = (!last).then_some(call);
        now
    }

    fn emit(&mut self, s: &str, out: &mut Delta) {
        let mut s = s;
        if self.at_start {
            s = s.trim_start();
            if s.is_empty() {
                return;
            }
            self.at_start = false;
        }
        let t = s.trim_end();
        if t.is_empty() {
            self.ws.push_str(s);
            return;
        }
        let dst = if self.mode == Mode::Think {
            &mut out.reasoning
        } else {
            &mut out.content
        };
        dst.push_str(&self.ws);
        dst.push_str(t);
        self.ws.clear();
        self.ws.push_str(&s[t.len()..]);
    }
}

#[cfg(test)]
mod tests;
