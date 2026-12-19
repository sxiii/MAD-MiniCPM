//! The `(|image_pad|>` shield: a request may hold the pad token's text as plain text;
//! rendered under a stand-in, [`Shield::lift`] tells the template's pads from those.

use serde_json::Value;

/// The token's text. A request may hold it as text — a file about this very format, read by a tool —
/// and then it is a plain token, as in llama.cpp (mtmd splits the prompt at its own media marker and
/// tokenizes the text between with special tokens). Before 2026-12-09 such a request was refused,
/// which ended G2's second session at the first source file that names the token.
pub(in crate::api) const PAD: &str = "<|image_pad|>";

/// Tells the template's pads (one per image part) from pads typed as text: the request's strings are
/// rendered with a stand-in for the token's text, so every `<|image_pad|>` of the rendered prompt is
/// the template's; [`Shield::lift`] then puts the text back and says which pad is which.
pub(in crate::api) struct Shield {
    /// A text that no string of the request holds.
    pub(super) stand_in: String,
}

fn any_string(v: &Value, f: &mut impl FnMut(&str) -> bool) -> bool {
    match v {
        Value::String(s) => f(s),
        Value::Array(a) => a.iter().any(|x| any_string(x, f)),
        Value::Object(o) => o.iter().any(|(k, x)| f(k) || any_string(x, f)),
        _ => false,
    }
}

impl Shield {
    /// `None` when no string of the messages and tools holds the token's text (nearly every request:
    /// nothing is copied then).
    pub(in crate::api) fn of(msgs: &[Value], tools: Option<&Value>) -> Option<Shield> {
        let all = || msgs.iter().chain(tools);
        if !all().any(|v| any_string(v, &mut |s| s.contains(PAD))) {
            return None;
        }
        let stand_in = (0..)
            .map(|n| format!("<|text_image_pad_{n}|>"))
            .find(|c| !all().any(|v| any_string(v, &mut |s| s.contains(c.as_str()))))
            .unwrap();
        Some(Shield { stand_in })
    }

    pub(in crate::api) fn text(&self, s: &str) -> String {
        s.replace(PAD, &self.stand_in)
    }

    /// `v` with the stand-in in every string and key.
    pub(in crate::api) fn value(&self, v: &Value) -> Value {
        match v {
            Value::String(s) => Value::String(self.text(s)),
            Value::Array(a) => Value::Array(a.iter().map(|x| self.value(x)).collect()),
            Value::Object(o) => Value::Object(
                o.iter()
                    .map(|(k, x)| (self.text(k), self.value(x)))
                    .collect(),
            ),
            other => other.clone(),
        }
    }

    /// Puts the token's text back into the rendered `prompt`; per pad of the prompt, in order: is
    /// it the template's (an image part)? Without a shield every pad is.
    pub(in crate::api) fn lift(shield: Option<&Shield>, prompt: &mut String) -> Vec<bool> {
        let Some(sh) = shield else {
            return vec![true; prompt.matches(PAD).count()];
        };
        let mut at: Vec<(usize, bool)> =
            prompt.match_indices(PAD).map(|(i, _)| (i, true)).collect();
        at.extend(prompt.match_indices(&sh.stand_in).map(|(i, _)| (i, false)));
        at.sort_unstable();
        *prompt = prompt.replace(&sh.stand_in, PAD);
        at.into_iter().map(|(_, template)| template).collect()
    }
}
