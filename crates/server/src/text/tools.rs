//! The request's tools as far as the answer needs them, and a whole `<tool_call>` body read at once.

use super::ToolCall;
use serde_json::{Map, Value};
use std::collections::HashMap;

/// The value of a parameter that the schema does not type as a string: JSON, else Python's `True` /
/// `False` / `None` (the model writes them now and then — G1's set, 2026-12-09: `replace_all` =
/// `True` in 4 of 5 runs — and a client that checks the schema refuses the string "True" as a
/// boolean), else the text as a string.
pub(super) fn json_value(raw: &str) -> Value {
    serde_json::from_str(raw).unwrap_or_else(|_| match raw.trim() {
        "True" => Value::Bool(true),
        "False" => Value::Bool(false),
        "None" => Value::Null,
        _ => Value::String(raw.to_string()),
    })
}

/// Per tool and parameter: is the value a plain string?
#[derive(Default, Debug)]
pub struct ToolTypes(HashMap<String, HashMap<String, bool>>);

impl ToolTypes {
    /// From the request's `tools` in llama-server's normal form (`template::normalize_tools`).
    /// `None` without tools: `<tool_call>` is then ordinary text.
    pub fn from_tools(tools: &Value) -> Option<ToolTypes> {
        let arr = tools.as_array().filter(|a| !a.is_empty())?;
        let mut m = HashMap::new();
        for t in arr {
            let f = t.get("function").unwrap_or(t);
            let Some(name) = f.get("name").and_then(Value::as_str) else {
                continue;
            };
            let mut params = HashMap::new();
            if let Some(props) = f
                .pointer("/parameters/properties")
                .and_then(Value::as_object)
            {
                for (k, schema) in props {
                    let string = match schema.get("type") {
                        Some(Value::String(t)) => t == "string",
                        // no type: an enum of strings is one
                        None => schema
                            .get("enum")
                            .and_then(Value::as_array)
                            .is_some_and(|e| !e.is_empty() && e.iter().all(Value::is_string)),
                        _ => false,
                    };
                    params.insert(k.clone(), string);
                }
            }
            m.insert(name.to_string(), params);
        }
        Some(ToolTypes(m))
    }

    pub(super) fn is_string(&self, tool: &str, param: &str) -> bool {
        self.0.get(tool).and_then(|p| p.get(param)).copied() == Some(true)
    }
}

/// One `<tool_call>` body. `None` if it is not in the template's format.
pub(super) fn parse_call(body: &str, types: &ToolTypes) -> Option<ToolCall> {
    let rest = body.trim().strip_prefix("<function=")?;
    let (name, mut rest) = rest.split_once('>')?;
    let name = name.trim();
    if name.is_empty() {
        return None;
    }
    let mut args = Map::new();
    loop {
        rest = rest.trim_start();
        let Some(r) = rest.strip_prefix("<parameter=") else {
            break;
        };
        let (key, r) = r.split_once('>')?;
        // The value ends at a closing tag that is followed by the next parameter or the end of the
        // function: a string value may contain the tag itself (a file about this very format).
        const CLOSE: &str = "</parameter>";
        let mut from = 0;
        let end = loop {
            let i = from + r[from..].find(CLOSE)?;
            let after = r[i + CLOSE.len()..].trim_start();
            if after.is_empty()
                || after.starts_with("<parameter=")
                || after.starts_with("</function>")
            {
                break i;
            }
            from = i + CLOSE.len();
        };
        let raw = &r[..end];
        let raw = raw.strip_prefix('\n').unwrap_or(raw);
        let raw = raw.strip_suffix('\n').unwrap_or(raw);
        let key = key.trim();
        let value = if types.is_string(name, key) {
            Value::String(raw.to_string())
        } else {
            json_value(raw)
        };
        args.insert(key.to_string(), value);
        rest = &r[end + CLOSE.len()..];
    }
    let rest = rest.strip_prefix("</function>").unwrap_or(rest);
    if !rest.trim().is_empty() {
        return None;
    }
    Some(ToolCall {
        name: name.to_string(),
        arguments: Value::Object(args).to_string(),
    })
}
