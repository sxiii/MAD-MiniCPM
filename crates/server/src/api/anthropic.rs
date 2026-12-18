//! Anthropic's Messages API (`/v1/messages`, `count_tokens`), which Claude Code speaks: the request
//! becomes a chat completions request, [`chat`] answers it, and the answer is converted back.

use super::*;

mod stream;

/// The prompt's length, which [`chat`] puts on a streaming answer so `message_start` can name it.
pub(super) const PROMPT_HEADER: &str = "x-prompt-tokens";

/// Fields that mean the same in both APIs.
const SAME: [&str; 13] = [
    "max_tokens",
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "presence_penalty",
    "frequency_penalty",
    "repeat_penalty",
    "seed",
    "stream",
    "chat_template_kwargs",
    "thinking_budget_tokens",
    "cache_prompt",
];

pub(super) async fn messages(
    State(app): State<Arc<App>>,
    slot: Extension<Admission>,
    body: Bytes,
) -> Response {
    let req = match parse(&body).and_then(|r| to_chat(&r)) {
        Ok(r) => r,
        Err(e) => return error(e.status, &e.msg),
    };
    let streaming = req.get("stream").and_then(Value::as_bool) == Some(true);
    let r = super::chat::chat(State(app), slot, Bytes::from(req.to_string())).await;
    let status = r.status();
    if status.is_success() && streaming {
        return stream::convert(r);
    }
    let bytes = match axum::body::to_bytes(r.into_body(), 64 << 20).await {
        Ok(b) => b,
        Err(e) => return error(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
    };
    let v: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    if !status.is_success() {
        let msg = v.pointer("/error/message").and_then(Value::as_str);
        return error(status, msg.unwrap_or("request failed"));
    }
    Json(from_chat(&v)).into_response()
}

pub(super) async fn count_tokens(
    State(app): State<Arc<App>>,
    Extension(slot): Extension<Admission>,
    body: Bytes,
) -> Response {
    let counted = tokio::task::spawn_blocking(move || {
        let _slot = slot;
        parse(&body)
            .and_then(|r| to_chat(&r))
            .and_then(|r| prepare(&app, &r).map(|p| p.ids.len()))
    })
    .await
    .unwrap_or_else(|e| Err(Failure::Internal(e.to_string()).into()));
    match counted {
        Ok(n) => Json(json!({"input_tokens": n})).into_response(),
        Err(e) => error(e.status, &e.msg),
    }
}

pub(super) fn error(status: StatusCode, msg: &str) -> Response {
    let kind = if status.is_client_error() {
        "invalid_request_error"
    } else {
        "api_error"
    };
    let body = json!({"type": "error", "error": {"type": kind, "message": msg}});
    (status, Json(body)).into_response()
}

fn blocks(v: &Value) -> &[Value] {
    v.as_array().map_or(&[], Vec::as_slice)
}

fn str_of<'a>(v: &'a Value, key: &str) -> &'a str {
    v.get(key).and_then(Value::as_str).unwrap_or("")
}

/// Text and image blocks as chat completions content: a string when there is only text.
fn content_of(blocks: &[Value]) -> Value {
    let images = blocks.iter().any(|b| str_of(b, "type") == "image");
    if !images {
        let text: Vec<&str> = blocks
            .iter()
            .filter(|b| str_of(b, "type") == "text")
            .map(|b| str_of(b, "text"))
            .collect();
        return Value::String(text.join("\n"));
    }
    let parts = blocks.iter().filter_map(|b| match str_of(b, "type") {
        "text" => Some(json!({"type": "text", "text": str_of(b, "text")})),
        "image" => {
            let s = &b["source"];
            let url = format!(
                "data:{};base64,{}",
                str_of(s, "media_type"),
                str_of(s, "data")
            );
            Some(json!({"type": "image_url", "image_url": {"url": url}}))
        }
        _ => None,
    });
    Value::Array(parts.collect())
}

/// One Anthropic message as the chat completions messages it stands for.
fn push_message(m: &Value, out: &mut Vec<Value>) {
    let role = match str_of(m, "role") {
        "assistant" => "assistant",
        // the template takes a system message only at the start
        _ => "user",
    };
    let content = &m["content"];
    if content.is_string() {
        out.push(json!({"role": role, "content": content}));
        return;
    }
    let list = blocks(content);
    if role == "assistant" {
        let (mut text, mut reasoning, mut calls) = (String::new(), String::new(), Vec::new());
        for b in list {
            match str_of(b, "type") {
                "text" => text.push_str(str_of(b, "text")),
                "thinking" => reasoning.push_str(str_of(b, "thinking")),
                "tool_use" => calls.push(json!({
                    "id": str_of(b, "id"),
                    "type": "function",
                    "function": {"name": str_of(b, "name"), "arguments": b["input"].to_string()},
                })),
                _ => {}
            }
        }
        let mut msg = json!({"role": role, "content": text});
        if !reasoning.is_empty() {
            msg["reasoning_content"] = Value::String(reasoning);
        }
        if !calls.is_empty() {
            msg["tool_calls"] = Value::Array(calls);
        }
        out.push(msg);
        return;
    }
    // tool results answer the calls of the turn before: they come first
    for b in list.iter().filter(|b| str_of(b, "type") == "tool_result") {
        let c = &b["content"];
        let c = match c {
            Value::String(_) => c.clone(),
            _ => content_of(blocks(c)),
        };
        out.push(json!({"role": "tool", "tool_call_id": str_of(b, "tool_use_id"), "content": c}));
    }
    let rest: Vec<Value> = list
        .iter()
        .filter(|b| matches!(str_of(b, "type"), "text" | "image"))
        .cloned()
        .collect();
    if !rest.is_empty() {
        out.push(json!({"role": role, "content": content_of(&rest)}));
    }
}

/// The chat completions request of a Messages request.
fn to_chat(req: &Value) -> Result<Value, ApiError> {
    let list = req
        .get("messages")
        .and_then(Value::as_array)
        .ok_or_else(|| ApiError::bad("\"messages\" must be an array"))?;
    let mut messages = Vec::new();
    let system = match &req["system"] {
        Value::String(s) => s.clone(),
        v => blocks(v)
            .iter()
            .map(|b| str_of(b, "text"))
            // Claude Code's billing line changes on every request and would defeat the prompt cache
            .filter(|t| !t.starts_with("x-anthropic-billing-header"))
            .collect::<Vec<_>>()
            .join("\n\n"),
    };
    if !system.is_empty() {
        messages.push(json!({"role": "system", "content": system}));
    }
    for m in list {
        push_message(m, &mut messages);
    }
    let mut out = json!({"messages": messages});
    for key in SAME {
        if let Some(v) = req.get(key) {
            out[key] = v.clone();
        }
    }
    if let Some(s) = req.get("stop_sequences") {
        out["stop"] = s.clone();
    }
    let tools = blocks(&req["tools"]);
    if !tools.is_empty() {
        out["tools"] = tools
            .iter()
            .map(|t| {
                json!({"type": "function", "function": {
                    "name": str_of(t, "name"),
                    "description": str_of(t, "description"),
                    "parameters": t["input_schema"],
                }})
            })
            .collect();
    }
    let choice = &req["tool_choice"];
    match str_of(choice, "type") {
        "any" => out["tool_choice"] = json!("required"),
        "none" => out["tool_choice"] = json!("none"),
        "tool" => {
            out["tool_choice"] =
                json!({"type": "function", "function": {"name": str_of(choice, "name")}});
        }
        _ => {}
    }
    let thinking = &req["thinking"];
    match str_of(thinking, "type") {
        "disabled" => out["chat_template_kwargs"]["enable_thinking"] = json!(false),
        "enabled" if out.get("thinking_budget_tokens").is_none() => {
            if let Some(n) = thinking.get("budget_tokens") {
                out["thinking_budget_tokens"] = n.clone();
            }
        }
        _ => {}
    }
    let off = out.pointer("/chat_template_kwargs/enable_thinking") == Some(&json!(false));
    let effort = req
        .get("reasoning_effort")
        .or_else(|| req.pointer("/output_config/effort"))
        .and_then(Value::as_str);
    if let (Some(e), false) = (effort, off) {
        out["reasoning_effort"] = json!(match e {
            "medium" => "high",
            "max" => "xhigh",
            e => e,
        });
    }
    Ok(out)
}

fn message_id(chat_id: &str) -> String {
    format!("msg_{}", chat_id.trim_start_matches("chatcmpl-"))
}

fn stop_reason(finish: &str) -> &'static str {
    match finish {
        "tool_calls" => "tool_use",
        "length" => "max_tokens",
        _ => "end_turn",
    }
}

/// The Messages answer of a whole chat completions answer.
fn from_chat(v: &Value) -> Value {
    let m = &v["choices"][0]["message"];
    let mut content = Vec::new();
    if !str_of(m, "reasoning_content").is_empty() {
        content
            .push(json!({"type": "thinking", "thinking": m["reasoning_content"], "signature": ""}));
    }
    if !str_of(m, "content").is_empty() {
        content.push(json!({"type": "text", "text": m["content"]}));
    }
    for c in blocks(&m["tool_calls"]) {
        let input: Value =
            serde_json::from_str(str_of(&c["function"], "arguments")).unwrap_or_else(|_| json!({}));
        content.push(json!({"type": "tool_use", "id": c["id"], "name": c["function"]["name"], "input": input}));
    }
    let u = &v["usage"];
    let prompt = u["prompt_tokens"].as_u64().unwrap_or(0);
    let cached = u["prompt_tokens_details"]["cached_tokens"]
        .as_u64()
        .unwrap_or(0);
    json!({
        "id": message_id(str_of(v, "id")),
        "type": "message",
        "role": "assistant",
        "model": v["model"],
        "content": content,
        "stop_reason": stop_reason(str_of(&v["choices"][0], "finish_reason")),
        "stop_sequence": null,
        "usage": {
            "input_tokens": prompt.saturating_sub(cached),
            "cache_read_input_tokens": cached,
            "cache_creation_input_tokens": 0,
            "output_tokens": u["completion_tokens"],
        },
    })
}

#[cfg(test)]
mod tests;
