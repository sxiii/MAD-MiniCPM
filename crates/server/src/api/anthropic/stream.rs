//! The streaming answer: chat completions chunks in, Messages events out.

use super::*;
use futures_util::{StreamExt, stream};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Block {
    Thinking,
    Text,
    Tool(u64),
}

/// The state of one answer's events.
pub(super) struct Events {
    prompt_tokens: u64,
    started: bool,
    open: Option<Block>,
    index: usize,
    stop: &'static str,
    usage: Value,
}

impl Events {
    pub(super) fn new(prompt_tokens: u64) -> Events {
        Events {
            prompt_tokens,
            started: false,
            open: None,
            index: 0,
            stop: "end_turn",
            usage: json!({"output_tokens": 0}),
        }
    }

    fn close(&mut self, out: &mut Vec<Value>) {
        if self.open.take().is_some() {
            out.push(json!({"type": "content_block_stop", "index": self.index}));
            self.index += 1;
        }
    }

    fn start(&mut self, block: Block, content: Value, out: &mut Vec<Value>) {
        self.close(out);
        self.open = Some(block);
        out.push(
            json!({"type": "content_block_start", "index": self.index, "content_block": content}),
        );
    }

    fn delta(&self, delta: Value, out: &mut Vec<Value>) {
        out.push(json!({"type": "content_block_delta", "index": self.index, "delta": delta}));
    }

    /// The events of one `data:` payload.
    pub(super) fn feed(&mut self, data: &str) -> Vec<Value> {
        let mut out = Vec::new();
        if data == "[DONE]" {
            self.close(&mut out);
            out.push(json!({
                "type": "message_delta",
                "delta": {"stop_reason": self.stop, "stop_sequence": null},
                "usage": self.usage,
            }));
            out.push(json!({"type": "message_stop"}));
            return out;
        }
        let Ok(v) = serde_json::from_str::<Value>(data) else {
            return out;
        };
        if let Some(e) = v.get("error") {
            out.push(
                json!({"type": "error", "error": {"type": "api_error", "message": e["message"]}}),
            );
            return out;
        }
        if !self.started {
            self.started = true;
            out.push(json!({"type": "message_start", "message": {
                "id": message_id(str_of(&v, "id")),
                "type": "message",
                "role": "assistant",
                "model": v["model"],
                "content": [],
                "stop_reason": null,
                "stop_sequence": null,
                "usage": {
                    "input_tokens": self.prompt_tokens,
                    "cache_read_input_tokens": 0,
                    "cache_creation_input_tokens": 0,
                    "output_tokens": 0,
                },
            }}));
        }
        if let Some(t) = v.get("timings") {
            let n = |k: &str| t[k].as_u64().unwrap_or(0);
            self.usage = json!({
                "input_tokens": n("prompt_n"),
                "cache_read_input_tokens": n("cache_n"),
                "output_tokens": n("predicted_n"),
            });
        }
        let choice = &v["choices"][0];
        let d = &choice["delta"];
        let thought = str_of(d, "reasoning_content");
        if !thought.is_empty() {
            if self.open != Some(Block::Thinking) {
                let b = json!({"type": "thinking", "thinking": "", "signature": ""});
                self.start(Block::Thinking, b, &mut out);
            }
            self.delta(
                json!({"type": "thinking_delta", "thinking": thought}),
                &mut out,
            );
        }
        let text = str_of(d, "content");
        if !text.is_empty() {
            if self.open != Some(Block::Text) {
                self.start(Block::Text, json!({"type": "text", "text": ""}), &mut out);
            }
            self.delta(json!({"type": "text_delta", "text": text}), &mut out);
        }
        for c in blocks(&d["tool_calls"]) {
            let i = c["index"].as_u64().unwrap_or(0);
            let f = &c["function"];
            if self.open != Some(Block::Tool(i)) {
                let b = json!({"type": "tool_use", "id": c["id"], "name": f["name"], "input": {}});
                self.start(Block::Tool(i), b, &mut out);
            }
            let args = str_of(f, "arguments");
            if !args.is_empty() {
                self.delta(
                    json!({"type": "input_json_delta", "partial_json": args}),
                    &mut out,
                );
            }
        }
        if let Some(f) = choice["finish_reason"].as_str() {
            self.stop = stop_reason(f);
        }
        out
    }
}

fn event(v: &Value) -> Event {
    Event::default()
        .event(str_of(v, "type"))
        .data(v.to_string())
}

/// A streaming chat completions response as a streaming Messages response.
pub(super) fn convert(r: Response) -> Response {
    let prompt_tokens = r
        .headers()
        .get(PROMPT_HEADER)
        .and_then(|h| h.to_str().ok()?.parse().ok())
        .unwrap_or(0);
    let body = r.into_body().into_data_stream();
    let state = (body, Vec::<u8>::new(), Events::new(prompt_tokens));
    let events = stream::unfold(state, |(mut body, mut buf, mut ev)| async move {
        let chunk = body.next().await?.ok()?;
        buf.extend_from_slice(&chunk);
        let mut out = Vec::new();
        while let Some(end) = buf.windows(2).position(|w| w == b"\n\n") {
            let frame: Vec<u8> = buf.drain(..end + 2).collect();
            let frame = String::from_utf8_lossy(&frame);
            for line in frame.lines() {
                if let Some(data) = line.strip_prefix("data:") {
                    out.extend(ev.feed(data.trim_start()).iter().map(event));
                } else if line.starts_with(':') {
                    out.push(event(&json!({"type": "ping"})));
                }
            }
        }
        Some((out, (body, buf, ev)))
    })
    .flat_map(|v| stream::iter(v.into_iter().map(Ok::<_, Infallible>)));
    Sse::new(events).into_response()
}
