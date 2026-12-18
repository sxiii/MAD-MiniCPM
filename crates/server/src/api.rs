//! HTTP routes (TODO 8.1), shaped like llama-server's where clients and the bench scripts read them:
//!
//! * `POST /v1/chat/completions` — streaming (SSE) and non-streaming; `reasoning_content` apart from
//!   `content`; `timings` as llama-server reports them on the non-streaming answer (`bench-endpoint`
//!   reads those); on a stream only with `stream_options.include_timings` (the ≈ 1.2 KB blob makes
//!   some SSE handlers drop the chunk that carries it).
//! * `GET /v1/models`, `GET /health`, `GET /metrics` (Prometheus text)
//! * `POST /unload`, `POST /tokenize`, `POST /detokenize`, `POST /apply-template`
//!
//! A request is rendered and tokenized here, then queued for the GPU thread ([`crate::worker::Job`]).
//! Dropping the connection cancels it.
//!
//! The client this is checked against is Qwen Code (0.29.5, OpenAI-compatible provider). What it
//! needs beyond the plain protocol: `chat_template_kwargs.enable_thinking` / `reasoning.effort`;
//! `max_tokens` beyond the room left is clamped, not refused (it never asks for fewer than 4,000);
//! `tool_choice: "required"` for its non-streaming JSON side queries; a streaming answer starts within
//! seconds and is kept alive while the request waits in the queue (its request timeout is 120 s and
//! every timeout is retried); the first content deltas are merged, because its stream reader takes a
//! delta that starts with everything received so far for a cumulative snapshot and cuts it.

use crate::text::{CallPart, Delta, TextStream, ToolCall, ToolTypes};
use crate::worker::{Command, Failure, GenRequest, GenStats, ImageInput, Job, Sampling, Sink};
use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, State};
use axum::http::StatusCode;
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Json, Response};
use axum::routing::{get, post};
use axum::{Extension, Router};

use serde_json::{Value, json};
use std::convert::Infallible;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::Sender;
use std::time::Duration;
use template::ChatTemplate;
use tokenizer::{TokenType, Tokenizer};
use tokio::sync::mpsc::{UnboundedSender, unbounded_channel};

mod defaults;
pub use defaults::SamplingOverrides;
use defaults::*;
mod images;
pub use images::{VisionApi, VisionTower};
mod cont;
mod prepare;
pub use prepare::*;
mod prompt_tokens;
use prompt_tokens::PromptTokens;
mod anthropic;
mod chat;
mod effort;
mod health;
use health::{health, unload};
mod json_mode;
use chat::*;
mod report;
mod tokenize;
use report::*;
mod sysend;
use tokenize::{apply_template, detokenize, tokenize};

/// The name the server answers with when neither `--model-id` / `--alias` nor the GGUF's
/// `general.name` gives one (any requested model name is accepted).
pub const DEFAULT_MODEL_ID: &str = "MAD-Engine";

/// The name a model file reports: its `general.name`, trimmed; `None` when the file carries none.
pub fn model_id_of(m: &model::gguf::Model) -> Option<String> {
    m.kv_str("general.name")
        .ok()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from)
}

#[derive(Default)]
pub struct Metrics {
    pub requests: AtomicU64,
    pub failures: AtomicU64,
    /// The client had left when the worker finished the job without an engine error.
    pub disconnected: AtomicU64,
    /// Queued or running.
    pub pending: AtomicU64,
    pub prompt_tokens: AtomicU64,
    pub cached_tokens: AtomicU64,
    pub predicted_tokens: AtomicU64,
    pub prompt_us: AtomicU64,
    pub predicted_us: AtomicU64,
    pub drafted: AtomicU64,
    pub accepted: AtomicU64,
    /// Tokens produced so far, counted as they come (`/slots`).
    pub live_tokens: AtomicU64,
}

pub struct App {
    pub tok: Tokenizer,
    pub tpl: ChatTemplate,
    prompt_tokens: Option<PromptTokens>,
    /// Image input (TODO V7): set by `main` when the server runs with `--mmproj`.
    pub vision: Option<VisionApi>,
    /// Context cells of the decoder.
    pub ctx: usize,
    /// `--reasoning-budget`: the thinking budget of a request that sends no `thinking_budget_tokens`
    /// (`None`: unlimited). Never more than three quarters of `max_tokens`, so an answer has room.
    pub reasoning_budget: Option<usize>,
    pub unload_timeout: Option<std::time::Duration>,
    /// `--no-tools-note`: a request without tools and without a system message gets one that says
    /// it has no tools.
    pub no_tools_note: bool,
    /// `--stream-whole`: a streaming answer holds its deltas and sends the whole decode in one burst
    /// when generation ends (the SSE protocol is unchanged; only the pacing is).
    pub stream_whole: bool,
    pub eog: Vec<u32>,
    /// Sampling defaults from the command line.
    pub defaults: SamplingOverrides,
    /// Tokens whose text is no part of an answer (control tokens other than the thinking / tool tags).
    hidden: Vec<bool>,
    jobs: Sender<Command>,
    /// The model sits in VRAM.
    pub loaded: Arc<AtomicBool>,
    pub chunk: Arc<std::sync::atomic::AtomicU32>,
    /// Permanent failure, independent of lazy loading and idle unload.
    pub stopped: Arc<AtomicBool>,
    /// A streaming request waits this long for the engine's first event (so a refused load is an HTTP
    /// status) before it answers 200 and reports everything inside the stream.
    pub stream_wait: Duration,
    pub metrics: Metrics,
    /// The engine's settings as `/v1/models` reports them (`meta.engine`), for the benchmark's
    /// environment block (TODO B1). Set by `main`.
    pub config: Value,
    /// The name the endpoint reports (`--model-id` / `--alias`, else the GGUF's `general.name`,
    /// else [`DEFAULT_MODEL_ID`]). Any requested model name is accepted.
    pub model_id: String,
    started: u64,
    next_id: AtomicU64,
}

fn now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

impl App {
    /// Spans of rendered prompts that came from the tokenizer's span cache / were tokenized (for
    /// tests; `None` without the cache).
    #[doc(hidden)]
    pub fn prompt_span_counts(&self) -> Option<(u64, u64)> {
        let c = self.prompt_tokens.as_ref()?;
        Some((
            c.hits.load(Ordering::Relaxed),
            c.misses.load(Ordering::Relaxed),
        ))
    }

    pub fn new(
        m: &model::gguf::Model,
        ctx: usize,
        jobs: Sender<Command>,
        loaded: Arc<AtomicBool>,
    ) -> Result<App, String> {
        let tok = Tokenizer::from_gguf(m)?;
        let prompt_tokens = PromptTokens::new(&tok);
        let tpl = ChatTemplate::from_gguf(m)?;
        let id = |s: &str| tok.token_id(s).ok_or(format!("no token {s}"));
        let eog = vec![id("<|im_end|>")?, id("<|endoftext|>")?];
        const SHOWN: [&str; 4] = ["<think>", "</think>", "<tool_call>", "</tool_call>"];
        let hidden = (0..tok.tokens.len())
            .map(|i| tok.types[i] == TokenType::Control && !SHOWN.contains(&tok.tokens[i].as_str()))
            .collect();
        Ok(App {
            tok,
            tpl,
            prompt_tokens,
            vision: None,
            ctx,
            reasoning_budget: None,
            unload_timeout: None,
            no_tools_note: false,
            stream_whole: false,
            eog,
            defaults: SamplingOverrides::default(),
            hidden,
            jobs,
            loaded,
            chunk: Default::default(),
            stopped: Arc::default(),
            stream_wait: Duration::from_secs(3),
            metrics: Metrics::default(),
            config: json!({}),
            model_id: model_id_of(m).unwrap_or_else(|| DEFAULT_MODEL_ID.to_string()),
            started: now(),
            next_id: AtomicU64::new(0),
        })
    }

    /// Keep token boundaries through chat parsing, including speculative groups.
    fn visible<'a>(&'a self, toks: &'a [u32]) -> impl Iterator<Item = u32> + 'a {
        toks.iter()
            .copied()
            .take_while(|t| !self.eog.contains(t))
            .filter(|&t| !self.hidden[t as usize])
    }
}

// Shared across the POST routes. Keep a permit through preparation, queueing and
// generation, even if a streaming client gets headers early or disconnects.
type Admission = Arc<tokio::sync::OwnedSemaphorePermit>;
const MAX_PENDING: usize = 8;

async fn admit(
    State(slots): State<Arc<tokio::sync::Semaphore>>,
    mut request: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    let Ok(slot) = slots.try_acquire_owned() else {
        let mut r = if request.uri().path().starts_with("/v1/messages") {
            anthropic::error(StatusCode::SERVICE_UNAVAILABLE, "request queue full")
        } else {
            ApiError::from(Failure::Unavailable("request queue full".into())).into_response()
        };
        r.headers_mut().insert(
            axum::http::header::RETRY_AFTER,
            axum::http::HeaderValue::from_static("1"),
        );
        return r;
    };
    let slot = Arc::new(slot);
    request.extensions_mut().insert(slot.clone());
    let response = next.run(request).await;
    drop(slot);
    response
}

pub fn router(app: Arc<App>) -> Router {
    Router::new()
        .route("/v1/chat/completions", post(chat))
        .route("/chat/completions", post(chat))
        .route("/v1/messages", post(anthropic::messages))
        .route("/v1/messages/count_tokens", post(anthropic::count_tokens))
        .route("/tokenize", post(tokenize))
        .route("/detokenize", post(detokenize))
        .route("/apply-template", post(apply_template))
        .route_layer(axum::middleware::from_fn_with_state(
            Arc::new(tokio::sync::Semaphore::new(MAX_PENDING)),
            admit,
        ))
        // An unload can wait behind a long generation. Give it its own
        // bounded queue so it cannot consume a generation slot.
        .route(
            "/unload",
            post(unload).layer(axum::middleware::from_fn_with_state(
                Arc::new(tokio::sync::Semaphore::new(1)),
                admit,
            )),
        )
        .route("/slots", get(slots))
        .route("/v1/models", get(models))
        .route("/models", get(models))
        .route("/health", get(health))
        // llama-swap's preload asks for "/" after /health; it only starts the process, the first
        // chat request loads the model
        .route("/", get(health))
        .route("/metrics", get(metrics))
        // a large file posts in one request; the limit is AMD_ENGINE_BODY_LIMIT_MB (body.rs)
        .layer(DefaultBodyLimit::max(crate::body::limit_bytes()))
        .with_state(app)
}

#[derive(Debug)]
pub struct ApiError {
    status: StatusCode,
    kind: &'static str,
    msg: String,
}

impl ApiError {
    fn bad(msg: impl Into<String>) -> ApiError {
        ApiError {
            status: StatusCode::BAD_REQUEST,
            kind: "invalid_request_error",
            msg: msg.into(),
        }
    }

    fn body(&self) -> Value {
        json!({"error": {"code": self.status.as_u16(), "message": self.msg, "type": self.kind}})
    }
}

impl From<Failure> for ApiError {
    fn from(f: Failure) -> ApiError {
        match f {
            Failure::Unavailable(msg) => ApiError {
                status: StatusCode::SERVICE_UNAVAILABLE,
                kind: "unavailable_error",
                msg,
            },
            Failure::Internal(msg) => ApiError {
                status: StatusCode::INTERNAL_SERVER_ERROR,
                kind: "server_error",
                msg,
            },
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.status, Json(self.body())).into_response()
    }
}

fn parse(body: &Bytes) -> Result<Value, ApiError> {
    let v: Value =
        serde_json::from_slice(body).map_err(|e| ApiError::bad(format!("invalid JSON: {e}")))?;
    if !v.is_object() {
        return Err(ApiError::bad("the request body must be a JSON object"));
    }
    Ok(v)
}

async fn models(State(app): State<Arc<App>>) -> Json<Value> {
    // Listing models must not commit a lazy server to a chunk before it sees the GPU.
    let mut config = app.config.clone();
    let active = app
        .loaded
        .load(Ordering::Acquire)
        .then(|| app.chunk.load(Ordering::Relaxed))
        .filter(|n| *n > 0);
    if config.get("prefill_chunk_tokens").is_some()
        && let Some(n) = active.or_else(engine::decode::Decoder::prefill_chunk)
    {
        config["prefill_chunk_tokens"] = json!(n);
        config["prefill_scratch_bytes"] =
            json!(engine::decode::Decoder::prefill_plan(app.ctx as u32, n).bytes());
    }
    Json(json!({
        "object": "list",
        "data": [{
            "id": app.model_id,
            "object": "model",
            "created": app.started,
            "owned_by": "MAD-Engine",
            "meta": {"n_ctx": app.ctx, "n_vocab": app.tok.tokens.len(), "engine": config},
        }],
    }))
}

/// llama-server's slot view, which clients poll to tell a busy server from a frozen one: one slot,
/// and `n_decoded` grows while an answer is written.
async fn slots(State(app): State<Arc<App>>) -> Json<Value> {
    let m = &app.metrics;
    Json(json!([{
        "id": 0,
        "n_ctx": app.ctx,
        "is_processing": m.pending.load(Ordering::Relaxed) > 0,
        "id_task": m.requests.load(Ordering::Relaxed),
        "next_token": [{"n_decoded": m.live_tokens.load(Ordering::Relaxed)}],
    }]))
}
