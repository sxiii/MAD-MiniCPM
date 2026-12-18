//! OpenAI-compatible server for the engine (TODO Phase 8).
//!
//! * [`api`]: the HTTP routes; a chat request becomes a rendered, tokenized prompt and a [`worker::Job`].
//! * [`worker`]: the job a request hands to the GPU thread, and what comes back.
//! * [`engine_worker`]: that thread — lazy load, one or two resident sequences on one session, idle unload.
//! * [`hud`]: the control-center screen for the server's own terminal (TODO U1).
//! * [`tower`]: the vision tower beside the model — image embeddings for the engine thread.
//! * [`text`]: token bytes → reasoning / content deltas, stop strings.

pub mod api;
pub mod body;
pub mod budget;
pub mod engine_worker;
pub mod hud;
pub mod mini_worker;
pub mod rounds;
pub mod text;
pub mod tower;
pub mod worker;
