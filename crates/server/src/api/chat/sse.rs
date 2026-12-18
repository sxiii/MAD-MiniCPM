//! The SSE stream of a chat answer, split out of `chat.rs`: the event state machine, the merged
//! starts, and the `--stream-whole` burst (the whole decode held back and sent when it ends).

use super::*;
use axum::response::sse::{Event, KeepAlive, Sse};
use futures_util::stream::{self, StreamExt};
use serde_json::{Value, json};
use std::convert::Infallible;
use std::time::Duration;
use tokio::sync::mpsc::UnboundedReceiver;

/// What [`response`] needs from the request that started the stream.
pub(super) struct StreamOut {
    pub rx: UnboundedReceiver<Msg>,
    pub first: Option<Msg>,
    pub id: String,
    pub created: u64,
    pub prompt_len: usize,
    pub image_tokens: usize,
    pub include_usage: bool,
    pub include_timings: bool,
    /// JSON mode: the content passes through [`json_mode::JsonStream`].
    pub json: bool,
    /// `--stream-whole`.
    pub whole: bool,
    pub model: String,
    pub guard: CancelOnDrop,
    pub slot: Admission,
}

/// The streaming response: headers now, the answer as `text/event-stream` events.
pub(super) fn response(o: StreamOut) -> Response {
    struct St {
        rx: UnboundedReceiver<Msg>,
        first: Option<Msg>,
        started: bool,
        done: bool,
        include_usage: bool,
        include_timings: bool,
        image_tokens: usize,
        n_calls: usize,
        /// JSON mode: the content passes through this ([`json_mode::JsonStream`]).
        json: Option<json_mode::JsonStream>,
        /// The starts of reasoning and content, merged up to [`MERGE`] characters (see the module
        /// docs); `None` once the part is flowing.
        head: [Option<String>; 2],
        /// `--stream-whole`: deltas wait in `pending` and leave in one burst at the end.
        whole: bool,
        pending: Vec<String>,
        role_sent: bool,
        id: String,
        created: u64,
        model: String,
        _guard: CancelOnDrop,
        _slot: Admission,
    }
    impl St {
        fn chunk(&self, choices: Value) -> Value {
            json!({
                "id": self.id,
                "object": "chat.completion.chunk",
                "created": self.created,
                "model": self.model,
                "choices": choices,
            })
        }
        fn delta(&self, delta: Value) -> Value {
            self.chunk(json!([{"index": 0, "delta": delta, "finish_reason": null}]))
        }
        /// Text of part `i` (0 reasoning, 1 content); `flush`: give out a merged start now.
        fn text(&mut self, i: usize, s: &str, flush: bool, out: &mut Vec<String>) {
            let key = ["reasoning_content", "content"][i];
            let s = match self.head[i].take() {
                Some(mut h) => {
                    h.push_str(s);
                    if !flush && h.len() < MERGE {
                        self.head[i] = Some(h);
                        return;
                    }
                    h
                }
                None => s.to_string(),
            };
            if !s.is_empty() {
                out.push(self.delta(json!({key: s})).to_string());
            }
        }
    }
    const MERGE: usize = 64;
    let st = St {
        rx: o.rx,
        first: o.first,
        started: false,
        done: false,
        include_usage: o.include_usage,
        include_timings: o.include_timings,
        image_tokens: o.image_tokens,
        n_calls: 0,
        json: o.json.then(json_mode::JsonStream::new),
        head: [Some(String::new()), Some(String::new())],
        whole: o.whole,
        pending: Vec::new(),
        role_sent: false,
        id: o.id,
        created: o.created,
        model: o.model,
        _guard: o.guard,
        _slot: o.slot,
    };
    let events = stream::unfold(st, |mut st| async move {
        if st.done {
            return None;
        }
        let msg = match st.first.take() {
            Some(m) => Some(m),
            None => st.rx.recv().await,
        };
        let mut out: Vec<String> = Vec::new();
        if !st.started {
            st.started = true;
            if !st.whole {
                st.role_sent = true;
                out.push(
                    st.delta(json!({"role": "assistant", "content": null}))
                        .to_string(),
                );
            }
        }
        match msg {
            Some(Msg::Delta(d)) => {
                // a later part ends the ones before it
                let content = !d.content.is_empty();
                let calls = !d.call_parts.is_empty();
                st.text(0, &d.reasoning, content || calls, &mut out);
                let text = match st.json.as_mut() {
                    Some(j) => j.push(&d.content),
                    None => d.content,
                };
                st.text(1, &text, calls, &mut out);
                if calls {
                    let calls = call_parts_json(&st.id, &mut st.n_calls, d.call_parts);
                    out.push(st.delta(json!({"tool_calls": calls})).to_string());
                }
                if st.whole {
                    // the whole decode leaves in one burst at the end
                    st.pending.append(&mut out);
                }
            }
            Some(Msg::Done {
                stats,
                stopped,
                calls,
            }) => {
                if st.whole {
                    if !st.role_sent {
                        st.role_sent = true;
                        out.push(
                            st.delta(json!({"role": "assistant", "content": null}))
                                .to_string(),
                        );
                    }
                    out.append(&mut st.pending);
                }
                st.text(0, "", true, &mut out);
                let tail = st.json.as_mut().map(|j| j.finish()).unwrap_or_default();
                st.text(1, &tail, true, &mut out);
                let mut last = st.chunk(json!([{
                    "index": 0, "delta": {}, "finish_reason": finish_reason(&stats, stopped, calls)
                }]));
                // the timings blob is ≈ 1.2 KB and some SSE handlers drop a chunk that size:
                // off unless the stream asks for it (`stream_options.include_timings`)
                if st.include_timings {
                    last["timings"] = timings(&stats);
                }
                out.push(last.to_string());
                if st.include_usage {
                    let mut u = st.chunk(json!([]));
                    u["usage"] = usage(&stats, st.image_tokens);
                    out.push(u.to_string());
                }
                out.push("[DONE]".into());
                st.done = true;
            }
            Some(Msg::Failed(f)) => {
                out.push(ApiError::from(f).body().to_string());
                st.done = true;
            }
            None => {
                out.push(
                    ApiError::from(Failure::Internal("the engine thread is gone".into()))
                        .body()
                        .to_string(),
                );
                st.done = true;
            }
        }
        Some((out, st))
    })
    .flat_map(|v| {
        stream::iter(
            v.into_iter()
                .map(|s| Ok::<_, Infallible>(Event::default().data(s))),
        )
    });
    let alive = KeepAlive::new().interval(Duration::from_secs(10));
    let mut r = Sse::new(events).keep_alive(alive).into_response();
    r.headers_mut()
        .insert(anthropic::PROMPT_HEADER, o.prompt_len.into());
    r
}
