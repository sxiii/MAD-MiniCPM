//! The chat completions endpoint. The SSE stream lives in [`sse`].

mod sse;

use super::*;

enum Msg {
    Delta(Delta),
    Done {
        stats: Box<GenStats>,
        stopped: bool,
        /// The answer has tool calls.
        calls: bool,
    },
    Failed(Failure),
}

/// The worker-side end of one chat request.
struct ChatSink {
    app: Arc<App>,
    text: TextStream,
    tx: UnboundedSender<Msg>,
    _slot: Admission,
    finished: bool,
}

impl Drop for ChatSink {
    fn drop(&mut self) {
        // A dead worker drops its receiver (including queued jobs), and a
        // failed send returns the job. Neither path calls Sink::finish.
        if !self.finished {
            self.app.stopped.store(true, Ordering::Release);
            self.app.metrics.complete(None, false);
        }
    }
}

impl Sink for ChatSink {
    fn tokens(&mut self, toks: &[u32]) -> bool {
        let live = &self.app.metrics.live_tokens;
        live.fetch_add(toks.len() as u64, Ordering::Relaxed);
        let d = self.text.push_tokens(&self.app.tok, self.app.visible(toks));
        if !d.is_empty() && self.tx.send(Msg::Delta(d)).is_err() {
            return false;
        }
        !self.text.stopped() && !self.tx.is_closed()
    }

    fn finish(mut self: Box<Self>, result: Result<GenStats, Failure>) {
        self.finished = true;
        self.app
            .metrics
            .complete(result.as_ref().ok(), self.tx.is_closed());
        match result {
            Ok(stats) => {
                let d = self.text.finish();
                if !d.is_empty() {
                    let _ = self.tx.send(Msg::Delta(d));
                }
                let _ = self.tx.send(Msg::Done {
                    stats: Box::new(stats),
                    stopped: self.text.stopped(),
                    calls: self.text.tool_calls() > 0,
                });
            }
            Err(f) => {
                let _ = self.tx.send(Msg::Failed(f));
            }
        }
    }
}

/// Tells the worker that nobody reads the answer any more (the connection is gone).
struct CancelOnDrop(Arc<AtomicBool>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

pub(super) async fn chat(
    State(app): State<Arc<App>>,
    Extension(slot): Extension<Admission>,
    body: Bytes,
) -> Response {
    match chat_inner(app, slot, body).await {
        Ok(r) => r,
        Err(e) => e.into_response(),
    }
}

async fn chat_inner(app: Arc<App>, slot: Admission, body: Bytes) -> Result<Response, ApiError> {
    let req = parse(&body)?;
    // rendering and tokenizing a long conversation takes tens of milliseconds
    let (req, prep, slot) = {
        let app = app.clone();
        tokio::task::spawn_blocking(move || {
            let p = prepare(&app, &req);
            (req, p, slot)
        })
        .await
        .map_err(|e| ApiError::from(Failure::Internal(e.to_string())))?
    };
    let cache_prompt = match req.get("cache_prompt") {
        Some(Value::Bool(v)) => *v,
        None | Some(Value::Null) => true,
        _ => return Err(ApiError::bad("\"cache_prompt\" must be a boolean")),
    };
    let prep = prep?;
    let par = chat_params(&app, &req, &prep)?;
    let Prepared {
        ids,
        sys_end,
        images,
        image_tokens,
        thinking,
        continues,
        tools,
        call_seed,
        spans,
        ..
    } = prep;
    let prompt_len = ids.len();
    // the request is accepted: its spans are the tokenizer cache of the next one
    if let Some(s) = spans {
        s.commit();
    }
    // a streaming answer shows a tool call while it is written (a long `write_file`)
    let tool_id = tools.as_ref().and_then(|_| app.tok.token_id("<tool_call>"));
    let mut text = TextStream::new(thinking, par.stops, tools).incremental(par.stream);
    if continues {
        text = text.continued();
    }
    if let Some(seed) = &call_seed {
        text = text.in_call(seed);
    }

    let (tx, mut rx) = unbounded_channel();
    let cancel = Arc::new(AtomicBool::new(false));
    let guard = CancelOnDrop(cancel.clone());
    app.metrics.requests.fetch_add(1, Ordering::Relaxed);
    app.metrics.pending.fetch_add(1, Ordering::Relaxed);
    let job = Job {
        req: GenRequest {
            cache_prompt,
            prompt: ids,
            sys_end: sys_end.map(|k| k as u32),
            images,
            max_tokens: par.max_tokens,
            sampling: par.sampling,
            seed: par.seed,
            think_budget: par.think_budget.filter(|_| thinking).map(|n| {
                let end = "</think>";
                // a model without the token cannot close the block: no budget
                let end_id = app.tok.token_id(end).unwrap_or(u32::MAX);
                crate::budget::Budget {
                    n,
                    end_id,
                    tool_id,
                    forced: app.tok.encode(&format!("\n{end}\n\n"), true),
                }
            }),
        },
        sink: Box::new(ChatSink {
            app: app.clone(),
            text,
            tx,
            _slot: slot.clone(),
            finished: false,
        }),
        cancel,
        queued: std::time::Instant::now(),
    };
    if app.jobs.send(Command::Gen(job)).is_err() {
        return Err(Failure::Unavailable("the engine thread is gone".into()).into());
    }
    let gone = || ApiError::from(Failure::Internal("the engine thread is gone".into()));
    let id = format!(
        "chatcmpl-{:x}{:04x}",
        now(),
        app.next_id.fetch_add(1, Ordering::Relaxed) & 0xffff
    );
    let created = now();

    // Failures before the first token (load refused, GPU error) get a proper status code — for a
    // streaming request only if they come at once: a client must not wait for the headers while the
    // request sits in the queue or its prompt is decoded.
    let first = if par.stream {
        match tokio::time::timeout(app.stream_wait, rx.recv()).await {
            Ok(m) => Some(m.ok_or_else(gone)?),
            Err(_) => None,
        }
    } else {
        Some(rx.recv().await.ok_or_else(gone)?)
    };
    let first = match first {
        Some(Msg::Failed(f)) => return Err(f.into()),
        m => m,
    };

    if !par.stream {
        let first = first.unwrap();
        let (mut reasoning, mut content) = (String::new(), String::new());
        let mut calls_out = Vec::new();
        let mut msg = first;
        let (stats, stopped, calls) = loop {
            match msg {
                Msg::Delta(d) => {
                    reasoning += &d.reasoning;
                    content += &d.content;
                    calls_out.extend(d.tool_calls);
                }
                Msg::Done {
                    stats,
                    stopped,
                    calls,
                } => break (stats, stopped, calls),
                Msg::Failed(f) => return Err(f.into()),
            }
            msg = rx.recv().await.ok_or_else(gone)?;
        };
        drop(guard);
        if par.json {
            content = json_mode::json_only(&content).to_string();
        }
        let mut message = json!({"role": "assistant", "content": content});
        if !reasoning.is_empty() {
            message["reasoning_content"] = Value::String(reasoning);
        }
        if !calls_out.is_empty() {
            if message["content"] == "" {
                message["content"] = Value::Null;
            }
            message["tool_calls"] = tool_calls_json(&id, &calls_out);
        }
        return Ok(Json(json!({
            "id": id,
            "object": "chat.completion",
            "created": created,
            "model": app.model_id,
            "choices": [{"index": 0, "message": message, "finish_reason": finish_reason(&stats, stopped, calls)}],
            "usage": usage(&stats, image_tokens),
            "timings": timings(&stats),
        }))
        .into_response());
    }

    Ok(sse::response(sse::StreamOut {
        rx,
        first,
        id,
        created,
        prompt_len,
        image_tokens,
        include_usage: par.include_usage,
        include_timings: par.include_timings,
        json: par.json,
        whole: app.stream_whole,
        model: app.model_id.clone(),
        guard,
        slot,
    }))
}
