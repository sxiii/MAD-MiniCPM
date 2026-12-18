//! Chat template rendering for Qwen4-35B-A3B (the Jinja template embedded in the GGUF).
//!
//! Request → template variables follow llama-server (`tools/server/server-common.cpp`):
//! `reasoning_effort` "off"/"none" → `enable_thinking = false`; "low"/"high"/"xhigh" → `enable_thinking = true`
//! plus `reasoning_effort`; no effort → `enable_thinking = true` (template default effort "high");
//! any other effort is rejected. Output must equal llama-server's `/apply-template` (tests/vs_server.rs).

use minijinja::value::{Kwargs, Value};
use minijinja::{Environment, Error, ErrorKind};
use serde_json::Value as Json;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Effort {
    Off,
    Low,
    High,
    XHigh,
}

impl Effort {
    /// Parse an OpenAI-style `reasoning_effort` value the way llama-server accepts it for this template.
    pub fn parse(s: &str) -> Result<Effort, String> {
        match s {
            "off" | "none" => Ok(Effort::Off),
            "low" => Ok(Effort::Low),
            "high" => Ok(Effort::High),
            "xhigh" => Ok(Effort::XHigh),
            o => Err(format!(
                "reasoning_effort \"{o}\" is not supported by the chat template, supported levels: low, high, xhigh"
            )),
        }
    }
}

pub struct ChatTemplate {
    env: Environment<'static>,
}

/// Python `json.dumps` style (separators ", " and ": ", non-ASCII kept), optional `indent`.
fn to_python_json(v: &Json, indent: Option<usize>, level: usize, out: &mut String) {
    let nl = |out: &mut String, lvl: usize| {
        if let Some(n) = indent {
            out.push('\n');
            out.extend(std::iter::repeat_n(' ', n * lvl));
        }
    };
    match v {
        Json::Object(m) => {
            if m.is_empty() {
                out.push_str("{}");
                return;
            }
            out.push('{');
            for (i, (k, val)) in m.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                    if indent.is_none() {
                        out.push(' ');
                    }
                }
                nl(out, level + 1);
                out.push_str(&serde_json::to_string(k).unwrap());
                out.push_str(": ");
                to_python_json(val, indent, level + 1, out);
            }
            nl(out, level);
            out.push('}');
        }
        Json::Array(a) => {
            if a.is_empty() {
                out.push_str("[]");
                return;
            }
            out.push('[');
            for (i, val) in a.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                    if indent.is_none() {
                        out.push(' ');
                    }
                }
                nl(out, level + 1);
                to_python_json(val, indent, level + 1, out);
            }
            nl(out, level);
            out.push(']');
        }
        o => out.push_str(&serde_json::to_string(o).unwrap()),
    }
}

fn tojson(v: Value, kwargs: Kwargs) -> Result<Value, Error> {
    let indent: Option<usize> = kwargs.get("indent")?;
    kwargs.assert_all_used()?;
    let j: Json = serde_json::to_value(&v)
        .map_err(|e| Error::new(ErrorKind::InvalidOperation, e.to_string()))?;
    let mut s = String::new();
    to_python_json(&j, indent, 0, &mut s);
    Ok(Value::from_safe_string(s))
}

fn raise_exception(msg: String) -> Result<Value, Error> {
    Err(Error::new(ErrorKind::InvalidOperation, msg))
}

/// Replace the HF `{% generation %}` / `{% endgeneration %}` tags (not Jinja) with no-op blocks that keep
/// the same whitespace control.
fn strip_generation_tags(src: &str) -> String {
    let mut s = src.to_string();
    for (from, to) in [("generation", "if true"), ("endgeneration", "endif")] {
        for (l, r) in [("{%-", "-%}"), ("{%-", "%}"), ("{%", "-%}"), ("{%", "%}")] {
            s = s.replace(&format!("{l} {from} {r}"), &format!("{l} {to} {r}"));
        }
    }
    s
}

impl ChatTemplate {
    pub fn new(source: &str) -> Result<ChatTemplate, String> {
        let mut env = Environment::new();
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.set_trim_blocks(false);
        env.set_lstrip_blocks(false);
        env.set_keep_trailing_newline(false);
        env.add_filter("tojson", tojson);
        env.add_function("raise_exception", raise_exception);
        env.add_template_owned("chat", strip_generation_tags(source))
            .map_err(|e| e.to_string())?;
        Ok(ChatTemplate { env })
    }

    pub fn from_gguf(m: &gguf::Model) -> Result<ChatTemplate, String> {
        ChatTemplate::new(
            m.kv_str("tokenizer.chat_template")
                .map_err(|e| e.to_string())?,
        )
    }

    /// Render a conversation. `messages` and `tools` are OpenAI-format JSON arrays.
    pub fn render(
        &self,
        messages: &Json,
        tools: Option<&Json>,
        effort: Option<Effort>,
        add_generation_prompt: bool,
    ) -> Result<String, String> {
        let (enable_thinking, reasoning_effort) = match effort {
            None => (true, None),
            Some(Effort::Off) => (false, None),
            Some(Effort::Low) => (true, Some("low")),
            Some(Effort::High) => (true, Some("high")),
            Some(Effort::XHigh) => (true, Some("xhigh")),
        };
        let tools = match tools {
            Some(Json::Array(a)) if !a.is_empty() => Value::from_serialize(tools.unwrap()),
            _ => Value::from(()),
        };
        let ctx = minijinja::context! {
            messages => Value::from_serialize(messages),
            tools => tools,
            add_generation_prompt => add_generation_prompt,
            enable_thinking => enable_thinking,
            reasoning_effort => reasoning_effort,
            bos_token => "",
            eos_token => "<|im_end|>",
        };
        let t = self.env.get_template("chat").map_err(|e| e.to_string())?;
        t.render(ctx).map_err(|e| {
            let mut s = e.to_string();
            let mut src = std::error::Error::source(&e);
            while let Some(c) = src {
                s.push_str(&format!(": {c}"));
                src = c.source();
            }
            s
        })
    }
}

/// Tools in llama-server's normal form (`common_chat_tools_to_json_oaicompat`):
/// `{"type": "function", "function": {"name", "description" (default ""), "parameters"}}`.
pub fn normalize_tools(tools: &Json) -> Json {
    let Some(arr) = tools.as_array() else {
        return Json::Null;
    };
    let out: Vec<Json> = arr
        .iter()
        .map(|t| {
            let f = t.get("function").unwrap_or(t);
            let mut func = serde_json::Map::new();
            func.insert(
                "name".into(),
                f.get("name")
                    .cloned()
                    .unwrap_or(Json::String(String::new())),
            );
            func.insert(
                "description".into(),
                f.get("description")
                    .cloned()
                    .unwrap_or(Json::String(String::new())),
            );
            let params = match f.get("parameters") {
                Some(Json::String(s)) => {
                    serde_json::from_str(s).unwrap_or(Json::Object(Default::default()))
                }
                Some(p) => p.clone(),
                None => serde_json::json!({"type": "object", "properties": {}}),
            };
            func.insert("parameters".into(), params);
            serde_json::json!({"type": "function", "function": Json::Object(func)})
        })
        .collect();
    if out.is_empty() {
        Json::Null
    } else {
        Json::Array(out)
    }
}

/// Message fix-ups llama-server applies before rendering: `developer` → `system`, null content → "",
/// tool-call arguments given as a JSON string → object.
pub fn normalize_messages(messages: &Json) -> Json {
    let Some(arr) = messages.as_array() else {
        return messages.clone();
    };
    Json::Array(
        arr.iter()
            .map(|m| {
                let mut m = m.clone();
                if let Some(o) = m.as_object_mut() {
                    if o.get("role").and_then(|r| r.as_str()) == Some("developer") {
                        o.insert("role".into(), Json::String("system".into()));
                    }
                    if o.get("content").is_none_or(|c| c.is_null()) {
                        o.insert("content".into(), Json::String(String::new()));
                    }
                    if let Some(Json::Array(calls)) = o.get_mut("tool_calls") {
                        for c in calls {
                            if let Some(f) = c.get_mut("function")
                                && let Some(Json::String(s)) = f.get("arguments")
                                && let Ok(v) = serde_json::from_str::<Json>(s)
                            {
                                f["arguments"] = v;
                            }
                        }
                    }
                }
                m
            })
            .collect(),
    )
}
