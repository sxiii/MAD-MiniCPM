//! What a generation is given: its settings for life, and the caller's hooks per call.

use super::*;
use std::sync::atomic::AtomicBool;

/// [`Config`] without its hooks: what a generation needs for its whole life.
#[derive(Clone, Copy)]
pub struct Settings<'a> {
    pub n: usize,
    pub depth: Depth,
    pub params: SampleParams,
    pub eog: &'a [u32],
    pub first_logits: bool,
    pub prompt_window: bool,
    pub prefill: bool,
    pub ckpt_every: usize,
    pub ckpt_gen: usize,
    pub park: usize,
    pub cancel: Option<&'a AtomicBool>,
    pub round_log: bool,
    pub suffix: Option<suffix::SuffixPolicy>,
    pub images: &'a [ImageCells<'a>],
}

/// The caller's side of a generation, lent to each call: the request's random stream (`None` =
/// greedy), the test hook and the streaming hook of [`Config`].
#[derive(Default)]
pub struct Hooks<'h> {
    pub rng: Option<&'h mut Mt19937>,
    pub tamper: Option<Tamper<'h>>,
    pub on_tokens: Option<OnTokens<'h>>,
}

impl<'a> Config<'a> {
    /// The settings and the hooks of this configuration, with the request's random stream.
    pub fn split(self, rng: Option<&'a mut Mt19937>) -> (Settings<'a>, Hooks<'a>) {
        let s = Settings {
            n: self.n,
            depth: self.depth,
            params: self.params,
            eog: self.eog,
            first_logits: self.first_logits,
            prompt_window: self.prompt_window,
            prefill: self.prefill,
            ckpt_every: self.ckpt_every,
            ckpt_gen: self.ckpt_gen,
            park: self.park,
            cancel: self.cancel,
            round_log: self.round_log,
            suffix: self.suffix,
            images: self.images,
        };
        let h = Hooks {
            rng,
            tamper: self.tamper,
            on_tokens: self.on_tokens,
        };
        (s, h)
    }
}
