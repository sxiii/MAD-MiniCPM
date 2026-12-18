//! One `<tool_call>` body read as it arrives (streaming answers, TODO L5): the name goes out when its
//! tag is complete, the arguments as pieces of the JSON object's text. A value the schema types as a
//! string is streamed (escaped piece by piece); any other value is short and goes out when it has
//! ended, since it must be read as JSON first. The pieces add up to what [`super::parse_call`] gives
//! for the whole body.
//!
//! Once the name is out the call cannot become content again: text between the elements that is not
//! in the format is skipped, and a call that the generation cuts short stays an unfinished fragment
//! (its arguments are no complete JSON, so no client can run it).

use super::ToolTypes;

/// A piece of a streamed tool call.
#[derive(Debug, PartialEq, Eq, Clone)]
pub enum CallPart {
    /// A new call begins: its function name.
    Start(String),
    /// More of the text of the current call's arguments.
    Args(String),
}

const FUNCTION: &str = "<function=";
const FUNCTION_END: &str = "</function>";
const PARAM: &str = "<parameter=";
const CLOSE: &str = "</parameter>";

#[derive(Clone, Copy, PartialEq, Eq)]
enum St {
    /// Before `<function=NAME>`: nothing was given out.
    Head,
    /// Not a call in the format; nothing was given out.
    Broken,
    /// Between parameters.
    Between,
    /// Inside a value; `started`: its first character was looked at (one leading newline is dropped).
    Value {
        string: bool,
        started: bool,
    },
    Done,
}

pub struct Call {
    st: St,
    /// Text not consumed yet.
    buf: String,
    name: String,
    params: usize,
}

/// Where a value ends: at a `</parameter>` that is followed by the next parameter, the end of the
/// function or (`last`) the end of the body — a string value may contain the tag itself.
enum End {
    At(usize),
    /// Not decided; the text before this offset belongs to the value.
    Open(usize),
}

fn value_end(buf: &str, last: bool) -> End {
    let mut from = 0;
    loop {
        let Some(j) = buf[from..].find(CLOSE) else {
            if last {
                return End::Open(buf.len());
            }
            // a tail that may become the tag
            let n = buf.len();
            let k = (1..CLOSE.len().min(n - from + 1))
                .rev()
                .find(|&k| buf.is_char_boundary(n - k) && CLOSE.starts_with(&buf[n - k..]))
                .unwrap_or(0);
            return End::Open(n - k);
        };
        let i = from + j;
        let after = buf[i + CLOSE.len()..].trim_start();
        if after.starts_with(PARAM) || after.starts_with(FUNCTION_END) || (last && after.is_empty())
        {
            return End::At(i);
        }
        if !last && (PARAM.starts_with(after) || FUNCTION_END.starts_with(after)) {
            return End::Open(i);
        }
        from = i + CLOSE.len();
    }
}

/// `s` as the inside of a JSON string.
fn escaped(s: &str) -> String {
    let q = serde_json::to_string(s).unwrap();
    q[1..q.len() - 1].to_string()
}

fn args(out: &mut Vec<CallPart>, s: &str) {
    if s.is_empty() {
        return;
    }
    match out.last_mut() {
        Some(CallPart::Args(a)) => a.push_str(s),
        _ => out.push(CallPart::Args(s.to_string())),
    }
}

impl Call {
    pub fn new() -> Call {
        Call {
            st: St::Head,
            buf: String::new(),
            name: String::new(),
            params: 0,
        }
    }

    /// The name was given out: the call is one, whatever follows.
    pub fn committed(&self) -> bool {
        !matches!(self.st, St::Head | St::Broken)
    }

    /// More of the body; `last`: it ends here (`</tool_call>` came).
    pub fn feed(&mut self, text: &str, last: bool, types: &ToolTypes, out: &mut Vec<CallPart>) {
        self.buf.push_str(text);
        loop {
            match self.st {
                St::Broken | St::Done => return self.buf.clear(),
                St::Head => {
                    let t = self.buf.trim_start();
                    let Some(r) = t.strip_prefix(FUNCTION) else {
                        if last || !FUNCTION.starts_with(t) {
                            self.st = St::Broken;
                        }
                        return;
                    };
                    let Some((name, rest)) = r.split_once('>') else {
                        if last {
                            self.st = St::Broken;
                        }
                        return;
                    };
                    let name = name.trim();
                    if name.is_empty() {
                        self.st = St::Broken;
                        return;
                    }
                    self.name = name.to_string();
                    out.push(CallPart::Start(self.name.clone()));
                    args(out, "{");
                    self.buf = rest.to_string();
                    self.st = St::Between;
                }
                St::Between => {
                    let t = self.buf.trim_start();
                    if let Some(r) = t.strip_prefix(PARAM) {
                        let Some((key, rest)) = r.split_once('>') else {
                            if last {
                                self.close(out);
                            }
                            return;
                        };
                        let key = key.trim();
                        let string = types.is_string(&self.name, key);
                        let mut s = if self.params > 0 { "," } else { "" }.to_string();
                        s += &serde_json::to_string(key).unwrap();
                        s += if string { ":\"" } else { ":" };
                        args(out, &s);
                        self.params += 1;
                        self.buf = rest.to_string();
                        self.st = St::Value {
                            string,
                            started: false,
                        };
                    } else if t.starts_with(FUNCTION_END) {
                        self.close(out);
                    } else if PARAM.starts_with(t) || FUNCTION_END.starts_with(t) {
                        if last {
                            self.close(out);
                        }
                        return;
                    } else {
                        // not in the format: skip to the next possible tag
                        let first = t.chars().next().map_or(0, char::len_utf8);
                        let skip = t[first..].find('<').map_or(t.len(), |i| first + i);
                        let n = self.buf.len() - t.len() + skip;
                        self.buf.drain(..n);
                    }
                }
                St::Value { string, started } => {
                    if !started {
                        if self.buf.is_empty() && !last {
                            return;
                        }
                        if self.buf.starts_with('\n') {
                            self.buf.remove(0);
                        }
                        self.st = St::Value {
                            string,
                            started: true,
                        };
                    }
                    // one newline before the closing tag is not part of the value
                    let cut = |v: &str| v.strip_suffix('\n').unwrap_or(v).len();
                    let end = value_end(&self.buf, last);
                    let (n, closed) = match end {
                        End::At(i) => (cut(&self.buf[..i]), Some(i + CLOSE.len())),
                        End::Open(i) if last => (cut(&self.buf[..i]), Some(self.buf.len())),
                        End::Open(i) => (cut(&self.buf[..i]), None),
                    };
                    if string {
                        args(out, &escaped(&self.buf[..n]));
                        self.buf.drain(..n);
                    }
                    let Some(to) = closed else {
                        return;
                    };
                    if string {
                        args(out, "\"");
                        // the newline and the tag
                        self.buf.drain(..to - n);
                    } else {
                        let raw = &self.buf[..n];
                        let v = super::tools::json_value(raw);
                        args(out, &v.to_string());
                        self.buf.drain(..to);
                    }
                    self.st = St::Between;
                }
            }
        }
    }

    fn close(&mut self, out: &mut Vec<CallPart>) {
        args(out, "}");
        self.st = St::Done;
        self.buf.clear();
    }
}
