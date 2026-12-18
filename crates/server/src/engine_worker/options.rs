//! How the engine thread is set up.

use crate::tower::VisionOptions;
use engine::spec;
use std::sync::Arc;
use std::time::Duration;

pub struct Options {
    pub chunk: std::sync::Arc<std::sync::atomic::AtomicU32>,
    /// Cells of a sequence: up to 131072 on the card or 262144 (tiered K/V cache) — with several resident
    /// sequences what each of them has (`engine::decode::seq_room`).
    pub ctx: u32,
    /// Cells per K/V plane on the card (`ctx`, or the ring of a tiered cache).
    pub hot: u32,
    /// Resident sequences (TODO MA2): conversations kept on the card side by side; 1 = one, the
    /// others wait in host memory.
    pub seqs: usize,
    /// Q8_0 K/V cells (the serving format at 131072) instead of F16.
    pub kv_q8: bool,
    /// MTP drafts per round (0 = no speculation) and the margin gate of the second draft.
    pub depth: spec::Depth,
    /// Suffix drafts (TODO C3 / C4); `None` = off.
    pub suffix: Option<spec::suffix::SuffixPolicy>,
    /// Static draft-head shortlist size (0 = full head) on top of a ring of 8,192 recent tokens.
    pub shortlist: usize,
    /// Free the card after this long without a request (`None` = keep the model loaded).
    pub idle: Option<Duration>,
    /// Load the model when the thread starts instead of with the first request (TODO TT5): that
    /// request then does not wait for the load. A load the card refuses is reported and tried again
    /// by the first request.
    pub preload: bool,
    /// Bytes that must stay free in each heap on top of the weights when loading.
    pub reserve: u64,
    /// Number of parked conversations and their shared byte budget.
    pub park: usize,
    pub park_budget: u64,
    /// All host KV and checkpoint buffers, including spares and temporary overlap.
    pub host_cache_budget: Option<u64>,
    /// Number of trunk blocks with routed experts in host memory.
    pub host_expert_layers: usize,
    /// LoRA adapter GGUF applied on top of the model (`--lora`); `None` = the plain model.
    pub lora: Option<std::path::PathBuf>,
    /// Append one JSON line per generation round to this file (TODO B6); `None` = off.
    pub round_log: Option<std::path::PathBuf>,
    /// Write the expert-heat profile (pick counts per layer and expert, sampled every 8th window)
    /// to this file at shutdown; `None` = off.
    pub expert_heat: Option<std::path::PathBuf>,
    /// Image input (TODO V7): the mmproj file; `None` = text only, nothing of vision is built.
    pub vision: Option<VisionOptions>,
    /// `<|im_start|>` and the token of the role `system` behind it: where a prompt's system part ends,
    /// a checkpoint is kept ([`super::marks::header_marks`], TODO DC9 / TT1); `None` = unknown.
    pub turn_start: Option<u32>,
    pub system_role: Option<u32>,
    /// The control center's shared state (TODO U1); `None` = no HUD. The worker reports its phase,
    /// the tokens it produces and the last request into it.
    pub hud: Option<Arc<std::sync::Mutex<crate::hud::HudState>>>,
}

impl Options {
    /// The measured serving configuration (TODO 6.6 / 7.7): 131072 cells in Q8_0, depth 2 with the
    /// margin gate 0.5 / 1, shortlist 40,960.
    pub fn serving() -> Options {
        Options {
            chunk: Default::default(),
            ctx: 131072,
            hot: engine::attn::kv_hot(131072, true),
            seqs: 1,
            kv_q8: true,
            depth: spec::Depth::SERVING,
            suffix: None,
            shortlist: 40960,
            idle: None,
            preload: false,
            reserve: 1 << 30,
            park: spec::Config::PARK,
            park_budget: spec::Config::PARK_BUDGET,
            host_cache_budget: None,
            host_expert_layers: 0,
            lora: None,
            round_log: None,
            expert_heat: None,
            vision: None,
            turn_start: None,
            system_role: None,
            hud: None,
        }
    }
}
