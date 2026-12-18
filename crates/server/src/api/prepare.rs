//! From the request JSON to the prompt and the sampling parameters.

use super::*;
use cont::{Part, continuation};
mod choice;

/// A chat request as the engine gets it.
pub struct Prepared {
    pub prompt: String,
    pub ids: Vec<u32>,
    /// DC9: the token index at which the leading system messages end — the engine checkpoints it
    /// and protects it from eviction, so a compaction or a rewritten history resumes there.
    pub sys_end: Option<usize>,
    /// The prompt ends inside the reasoning.
    pub thinking: bool,
    /// Thinking is on for this request (picks the sampling defaults).
    pub think_mode: bool,
    /// The prompt ends in text of the final assistant message, which the answer continues.
    pub continues: bool,
    /// The request's tools (`None`: tool calls are not parsed).
    pub tools: Option<ToolTypes>,
    /// A forced tool call: the prompt ends in `<tool_call>` + this text.
    pub call_seed: Option<String>,
    /// The request's images; their cells are in `ids`.
    pub images: Vec<ImageInput>,
    /// Actual image cells after resizing, including cached images. Also available
    /// to /apply-template, which skips tokenization and expansion.
    pub image_tokens: usize,
    /// Commit pending tokenizer spans only once the request is accepted.
    pub spans: Option<prompt_tokens::Pending>,
}

/// Renders the chat template for `req` (`messages`, `tools`, `reasoning_effort`) and tokenizes it.
pub fn prepare(app: &App, req: &Value) -> Result<Prepared, ApiError> {
    let mut spans = None;
    let mut p = prepare_with(app, req, |prompt| {
        match (&app.prompt_tokens, req.get("cache_prompt")) {
            (Some(cache), None | Some(Value::Bool(true) | Value::Null)) => {
                let (ids, pending) = cache.encode(&app.tok, prompt);
                spans = pending;
                ids
            }
            _ => app.tok.encode(prompt, true),
        }
    })?;
    p.spans = spans;
    Ok(p)
}

pub(super) fn render_prompt(app: &App, req: &Value) -> Result<(String, usize), ApiError> {
    let p = prepare_with(app, req, |_| Vec::new())?;
    Ok((p.prompt, p.image_tokens))
}

fn prepare_with(
    app: &App,
    req: &Value,
    encode: impl FnOnce(&str) -> Vec<u32>,
) -> Result<Prepared, ApiError> {
    let msgs = req
        .get("messages")
        .and_then(Value::as_array)
        .filter(|m| !m.is_empty())
        .ok_or_else(|| ApiError::bad("\"messages\" must be a non-empty array"))?;
    for m in msgs {
        // as llama-server (`tools/server/server-common.cpp`): the keys must be there, `null` will do
        let has = |k: &str| m.get(k).is_some();
        if m.get("role").and_then(Value::as_str) != Some("assistant") {
            if !has("content") {
                return Err(ApiError::bad(
                    "All non-assistant messages must contain 'content'",
                ));
            }
        } else if !has("content") && !has("tool_calls") {
            return Err(ApiError::bad(
                "Assistant message must contain either 'content' or 'tool_calls'!",
            ));
        }
    }
    let images = images::collect(app.vision.as_ref(), msgs, app.ctx)?;
    let image_tokens = images
        .iter()
        .map(|(px, _)| px.grid().tokens() as usize)
        .sum();
    let effort = effort::from_request(req)?;
    let choice = req.get("tool_choice");
    let tools = match choice.and_then(Value::as_str) {
        Some("none") => None,
        _ => req
            .get("tools")
            .map(template::normalize_tools)
            .filter(|t| !t.is_null()),
    };
    let msgs = &*with_note(msgs, app.no_tools_note && tools.is_none());
    let cont = continuation(req, msgs)?;
    let call_seed = choice::seed(choice, tools.as_ref())?;
    // Force the opening delimiter at the generation boundary, before any free text.
    let effort = if call_seed.is_some() {
        if cont.is_some() {
            return Err(ApiError::bad(
                "forced tool calls cannot continue a partial message",
            ));
        }
        Some(template::Effort::Off)
    } else {
        effort
    };
    // `<|image_pad|>` typed as text is rendered under a stand-in (`images::Shield`)
    let shield = images::Shield::of(msgs, tools.as_ref());
    let shielded: Option<(Vec<Value>, Option<Value>)> = shield.as_ref().map(|sh| {
        (
            msgs.iter().map(|m| sh.value(m)).collect(),
            tools.as_ref().map(|t| sh.value(t)),
        )
    });
    let (msgs, render_tools) = match &shielded {
        Some((m, t)) => (&m[..], t.as_ref()),
        None => (msgs, tools.as_ref()),
    };
    let cont = cont.map(|(part, reasoning, content)| match &shield {
        Some(sh) => (part, sh.text(&reasoning), sh.text(&content)),
        None => (part, reasoning, content),
    });
    let render = |msgs: &[Value]| {
        app.tpl
            .render(
                &template::normalize_messages(&Value::Array(msgs.to_vec())),
                render_tools,
                effort,
                true,
            )
            .map_err(|e| ApiError::bad(format!("chat template: {e}")))
    };
    let (mut prompt, thinking, think_mode, continues) = match cont {
        None => {
            let p = render(msgs)?;
            let t = p.trim_end().ends_with("<think>");
            (p, t, t, false)
        }
        // As in llama-server's qwen3-coder.cpp, render the earlier turns and append the
        // assistant's partial reply verbatim. Every effort starts the turn with <think>.
        Some((part, reasoning, content)) => {
            let mut p = render(&msgs[..msgs.len() - 1])?;
            let on = !p.ends_with("<think></think>");
            // With `true`, continue content if present. An empty message starts a normal turn.
            let part = part.unwrap_or(if !content.is_empty() || (reasoning.is_empty() && !on) {
                Part::Content
            } else {
                Part::Reasoning
            });
            p.truncate(p.rfind("<think>").unwrap_or(p.len()));
            p.push_str("<think>");
            p.push_str(&reasoning);
            let open = match part {
                Part::Reasoning => !reasoning.is_empty(),
                Part::Content => {
                    p.push_str("</think>");
                    p.push_str(&content);
                    !content.is_empty()
                }
            };
            (p, part == Part::Reasoning, on, open)
        }
    };
    if let Some(seed) = &call_seed {
        prompt.push_str("<tool_call>");
        prompt.push_str(seed);
    }
    let pads = images::Shield::lift(shield.as_ref(), &mut prompt);
    let ids = encode(&prompt);
    // (`/apply-template` renders only: no ids, no cells)
    let (ids, images) = if ids.is_empty() {
        (ids, Vec::new())
    } else {
        images::expand(ids, images, &pads)?
    };
    // DC9: where the system messages end, for the checkpoint the engine protects
    let sys_end = sysend::of(app, msgs, render_tools, effort, &prompt, &ids);
    Ok(Prepared {
        prompt,
        ids,
        sys_end,
        images,
        image_tokens,
        thinking,
        think_mode,
        continues,
        tools: tools.as_ref().and_then(ToolTypes::from_tools),
        call_seed,
        spans: None,
    })
}

fn num(req: &Value, key: &str) -> Result<Option<f64>, ApiError> {
    match req.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_f64()
            .map(Some)
            .ok_or_else(|| ApiError::bad(format!("\"{key}\" must be a number"))),
    }
}

/// Everything of a chat request besides the prompt.
pub(super) struct ChatParams {
    pub(super) max_tokens: usize,
    pub(super) sampling: Sampling,
    pub(super) seed: Option<u32>,
    pub(super) stops: Vec<String>,
    pub(super) stream: bool,
    pub(super) include_usage: bool,
    /// `stream_options.include_timings`: the engine's `timings` blob on the stream's last chunk.
    /// Off by default — the blob is ≈ 1.2 KB and some SSE handlers drop a chunk that size.
    pub(super) include_timings: bool,
    pub(super) think_budget: Option<usize>,
    /// The answer is cut down to its JSON, streamed or not ([`super::json_mode`]).
    pub(super) json: bool,
}
pub(super) fn chat_params(app: &App, req: &Value, p: &Prepared) -> Result<ChatParams, ApiError> {
    if num(req, "n")?.is_some_and(|n| n != 1.0) {
        return Err(ApiError::bad("only \"n\": 1 is supported"));
    }
    let np = p.ids.len();
    if np == 0 {
        return Err(ApiError::bad("the rendered prompt is empty"));
    }
    if np >= app.ctx {
        return Err(ApiError {
            status: StatusCode::BAD_REQUEST,
            kind: "exceed_context_size_error",
            msg: format!(
                "the request ({np} tokens) exceeds the available context size ({} tokens)",
                app.ctx
            ),
        });
    }
    let room = app.ctx - np;
    let mut max_tokens = room;
    for key in ["max_completion_tokens", "max_tokens", "n_predict"] {
        if let Some(n) = num(req, key)? {
            if n.fract() != 0.0 {
                return Err(ApiError::bad(format!("{key} must be a whole number")));
            }
            if n == 0.0 {
                return Err(ApiError::bad(format!("\"{key}\" must be at least 1")));
            }
            if n > 0.0 {
                max_tokens = room.min(n as usize);
            }
            break;
        }
    }
    // Default to zero presence penalty for forced calls so repeated quotes and braces
    // escape the model card's 1.5 penalty for prose. Explicit overrides still apply.
    let card = match (p.think_mode, &p.call_seed) {
        (true, _) => Sampling::THINKING,
        (false, None) => Sampling::PLAIN,
        (false, Some(_)) => Sampling {
            present: 0.0,
            ..Sampling::PLAIN
        },
    };
    let d = app.defaults.apply(card);
    let get = |key: &str, d: f32| {
        let v = num(req, key)?.map_or(d, |v| v as f32);
        if v.is_finite() {
            Ok(v)
        } else {
            Err(ApiError::bad(format!("{key} is out of range")))
        }
    };
    let sampling = Sampling {
        temp: get("temperature", d.temp)?,
        top_p: get("top_p", d.top_p)?,
        top_k: num(req, "top_k")?.map_or(d.top_k, |v| v as i32),
        min_p: get("min_p", d.min_p)?,
        repeat: get("repeat_penalty", d.repeat)?,
        freq: get("frequency_penalty", d.freq)?,
        present: get("presence_penalty", d.present)?,
        // llama-server's field: 0 = off, -1 = the whole context; the GPU sampler sees 64 tokens
        last_n: match num(req, "repeat_last_n")? {
            Some(n) if (0.0..64.0).contains(&n) => n as u32,
            _ => d.last_n,
        },
    };
    let seed = num(req, "seed")?
        .filter(|s| *s >= 0.0)
        .map(|s| s as u64 as u32);
    let stops = match req.get("stop") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(a)) => a
            .iter()
            .map(|s| s.as_str().map(str::to_string))
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| ApiError::bad("\"stop\" must be a string or an array of strings"))?,
        Some(_) => {
            return Err(ApiError::bad(
                "\"stop\" must be a string or an array of strings",
            ));
        }
    };
    Ok(ChatParams {
        max_tokens,
        sampling,
        seed,
        stops,
        stream: req.get("stream").and_then(Value::as_bool) == Some(true),
        include_usage: req
            .pointer("/stream_options/include_usage")
            .and_then(Value::as_bool)
            == Some(true),
        include_timings: req
            .pointer("/stream_options/include_timings")
            .and_then(Value::as_bool)
            == Some(true),
        think_budget: think_budget(req, app.reasoning_budget, max_tokens).map_err(ApiError::bad)?,
        json: super::json_mode::wanted(req),
    })
}
