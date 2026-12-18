//! One complete decode step on the GPU (TODO 4.11): token id in, sampled token id out, everything in
//! between in one recorded command buffer that replays for every token.
//!
//! embed (+ 4 identical streams) → for each of the 40 layers: [layer 1: PLE key/value mat-vecs → PLE
//! injection] → HC mixer (attn side) → GDN or sparse attention → combine → HC mixer (ffn side) → MoE →
//! combine → final mixer + LM head → sampler.
//!
//! Per-token inputs live in the step buffer (BAR, host-mapped): word 0 = position, word 1 = token id,
//! the PLE gathered embedding (computed on the host from the n-gram table, [`model::ple`]), the sampler
//! parameters; the sampler writes its [`SampleOut`] there too. The MTP block is not part of this path.

use crate::attn::{AttnCache, AttnKernels, AttnScratch, AttnW};
use crate::gdn::{GdnKernels, GdnScratch, GdnState, GdnStore, GdnW, STEP_COMMIT_WORD};
use crate::hc::{Combine, Hc, HcFused, HcFusedScratch, HcScratch, MixerW};
use crate::matvec::{Batch, MatVec};
use crate::moe::{MoeKernels, MoeScratch, MoeW};
use crate::ple::{PleKernels, PleScratch, PleW, STORE_BYTES, WIN_BYTES};
use crate::sample::{HeadW, N_VOCAB, Pick, SampleOut, SampleParams, Sampler, cand_bytes};
use crate::weights::DeviceWeights;
use gguf::GgmlType;
use gpu::{Arena, Args, Buffer, Commands, Gpu, Heap, Kernel, Recorder, Result, kernels};
use std::collections::HashMap;

mod prefill;
pub use prefill::{
    PF_MAX, PrefillFormat, PrefillPlan, pf_max, prefill_format, set_prefill_chunk,
    set_prefill_format,
};

mod cache;
pub use cache::{HostCacheMemory, resident_host_bytes};
mod ckpt;
mod commit;
mod config;
mod scratch;
mod seat;
pub use ckpt::*;
pub use config::seq_room;
mod build;
mod debug;
pub use debug::Snapshots;
use debug::{SNAP_IQ, SNAP_IQ_BYTES, SNAP_SEL, SNAP_SEL_BYTES};
mod experts;
pub use experts::{ExpertIds, Heat};
mod memory;
mod mixer;
pub use memory::MemoryReport;
mod mtp;
mod pair;
pub use pair::DraftAsk;
mod shortlist;
mod split;
pub use split::STEP_SEQ_B;
mod step;
mod tier;
pub mod trace;
mod vision;
mod window;

pub const N_LAYER: usize = 40;
mod layout;
pub use layout::*;
/// A recorded step: commands, kernel-family sections, and the residual buffer that ends up holding h_nextn.
type Recorded<'g> = (Commands<'g>, Vec<(&'static str, usize)>, u64);

pub fn is_attn(il: usize) -> bool {
    il % 4 == 3
}

enum Mixer {
    Gdn(GdnW, u64),
    Attn(AttnW, AttnCache),
}

struct Layer {
    hc_attn: MixerW,
    hc_ffn: MixerW,
    mixer: Mixer,
    moe: MoeW,
}

struct Kernels {
    mv: MatVec,
    hc: Hc,
    hcf: HcFused,
    gdn: GdnKernels,
    moe: MoeKernels,
    attn: AttnKernels,
    smp: Sampler,
    ple: PleKernels,
    mtp_in: Kernel,
    gather: Kernel,
}

/// Draft-head shortlist (TODO 6.2): the LM-head rows of the tokens the drafter may propose, gathered
/// into a short head. Slots `< n_static` are fixed; the rest is a ring of tokens added at run time
/// (prompt and produced tokens). The trunk still verifies with the full head.
struct Shortlist {
    /// Quantised rows, `cap` × the head's row bytes.
    head: Buffer,
    /// u32[cap] slot → token id (host-mapped).
    map: Buffer,
    cap: u32,
    n_static: u32,
    /// Next ring position (counts up; slot = n_static + next % ring size).
    next: u32,
    /// token id → slot, or `u32::MAX`.
    slot_of: Vec<u32>,
    /// Slots whose rows still have to be gathered.
    dirty: Vec<u32>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GatherArgs {
    src: u64,
    dst: u64,
    map: u64,
    first: u32,
    words: u32,
}
unsafe impl Args for GatherArgs {}

#[derive(Clone, Copy)]
struct Scratch {
    hcf: HcFusedScratch,
    gdn: GdnScratch,
    attn: AttnScratch,
    moe: MoeScratch,
    /// f32[8192] × 2: the residual alternates between the two at every mixer.
    res: [u64; 2],
    mixed: u64,
    /// f32[4] × 2: inject logits, alternating per mixer.
    inj: [u64; 2],
    out: u64,
    ple: PleScratch,
    logits: u64,
    cand: u64,
    /// MTP: f32[8192] × 2 residual, f32[4 × 4096] eh_proj input
    m_res: [u64; 2],
    m_cat: u64,
    /// Scratch of the unfused mixer (`HC_PLAIN=1`, TODO K8).
    hc: HcScratch,
}

/// Device addresses of the MTP block (`blk.40` + `nextn.*`) and its own attention cache.
struct Mtp {
    eh_ty: GgmlType,
    eh: u64,
    enorm: u64,
    hnorm: u64,
    hc_attn: MixerW,
    hc_ffn: MixerW,
    attn: AttnW,
    moe: MoeW,
    head: MixerW,
    cache: AttnCache,
}

pub struct Decoder<'g> {
    gpu: &'g Gpu,
    k: Kernels,
    layers: Vec<Layer>,
    head: HeadW,
    ple: PleW,
    s: Scratch,
    /// f32[9 × 8192] PLE conv history.
    ple_win: u64,
    eps: f32,
    rope_base: f32,
    pub ctx: u32,
    /// K/V cache format: Q8_0 cells instead of F16.
    pub kv_q8: bool,
    /// Cells per K/V plane on the card: `ctx`, or the ring of a tiered cache ([`Decoder::kv_hot`]).
    kv_hot: u32,
    /// Tiered cache: the host block of every cache (as `caches`); empty otherwise.
    hosts: Vec<Buffer>,
    /// A second set of host blocks without a sequence (TODO T5, [`Decoder::park`]); mostly empty.
    host_spare: Vec<Buffer>,
    /// One idle set of packed K/V buffers, still charged to the host cache.
    packed_spare: Vec<Buffer>,
    /// Cells in the idle payload still identical to the active sequence.
    packed_prefix: u32,
    host_cache: HostCacheMemory,
    /// Host memory that parking leaves free ([`Decoder::set_park_keep`]).
    park_keep: u64,
    /// Tiered cache: what host memory and the rings hold, trunk caches and MTP cache.
    tier: [tier::Tier; 2],
    /// Slot cache (TODO T3, `attn/slots.rs`): slots per cache (0 = none), the slot block of every
    /// cache (as `caches`), and per group the cell below which blocks may have slots.
    kv_slots: u32,
    slotbufs: Vec<Buffer>,
    slot_top: [u32; 2],
    /// Sequences with images (TODO V6): `u32 [cell][4]` = M-RoPE position (t, y, x, -) of every cell.
    mpos: Option<Buffer>,
    /// (cell, delta): every cell from `cell` on holds the text position `cell - delta` three times.
    mpos_tail: (u32, u32),
    step: Buffer,
    scratch: Arena,
    states: Arena,
    caches: Vec<Buffer>,
    cmd: Option<Commands<'g>>,
    timed: bool,
    /// Timestamps only around the whole step ([`Decoder::set_span`]).
    span: bool,
    /// Timing ablation: kernel families left out of every recording ([`Decoder::set_skip`]).
    skip: String,
    /// Debug: per-layer residual and indexer selection copies ([`Decoder::enable_snapshots`]).
    snap: Option<Buffer>,
    /// (kernel family, first dispatch index) in recording order.
    sections: Vec<(&'static str, usize)>,
    /// The residual buffer that holds `h_nextn` after a step.
    res_final: u64,
    mtp: Mtp,
    /// MTP cache cells through the whole attention instead of the append only ([`Decoder::set_mtp_full_cell`]).
    mtp_full_cell: bool,
    /// Debug MTP step (`mtp_debug`), recorded on first use.
    cmd_mtp: Option<Commands<'g>>,
    /// Verify window: scratch with [`MAX_COLS`] copies of every per-token buffer, back to back.
    ws: Scratch,
    wscratch: Arena,
    /// Per layer (GDN layers only): the inputs of the last window, for the lazy commit.
    gdn_stores: Vec<Option<GdnStore>>,
    ple_store: u64,
    /// Window steps for 1..=4 columns, recorded on first use, with the buffer holding `h_nextn`.
    cmd_win: [Option<(Commands<'g>, u64)>; MAX_COLS],
    /// The same without LM head and sampler ([`Decoder::window_quiet`]).
    cmd_winq: [Option<(Commands<'g>, u64)>; MAX_COLS],
    /// Columns of the last window still to be committed into the recurrent state (by the next window).
    commit: u32,
    /// Columns of the last window whose acceptance is still open ([`Decoder::accept`]).
    awaiting: u32,
    /// (columns, h_nextn buffer) of the last window.
    win_last: (u32, u64),
    /// Commit-only commands ([`Decoder::flush`]), recorded on first use.
    cmd_flush: Option<Commands<'g>>,
    /// Where the hidden row of the last sequence position lives ([`Decoder::draft`]).
    h_src: HSrc,
    /// Position of column 0 of the last window.
    win_pos: u32,
    /// The MTP cache holds the cells of positions `< mtp_pos` (later cells are leftovers of drafts).
    mtp_pos: u32,
    /// Draft commands by (address of the first hidden row, catch-up steps, depth), recorded on first use.
    cmd_draft: HashMap<(u64, u32, u32), Commands<'g>>,
    /// The step without LM head and sampler ([`Decoder::step_quiet`]), recorded on first use.
    cmd_quiet: Option<Commands<'g>>,
    /// Draft-head shortlist ([`Decoder::set_shortlist`]); `None` = drafts use the full LM head.
    short: Option<Shortlist>,
    /// State checkpoints of the sequence ([`Decoder::checkpoint`]), ascending by length; every one is a
    /// prefix of what the decoder holds.
    slots: Vec<Slot>,
    /// Released slot memory, reused by the next checkpoint.
    slot_free: Vec<Buffer>,
    /// Chunked prefill ([`Decoder::prefill`]): kernels and scratch, allocated on first use.
    pf: Option<Box<prefill::Prefill>>,
    /// (tokens, h_nextn buffer) of the last prefill chunk.
    pf_last: (u32, u64),
    /// Host time of the step-buffer writes and shortlist syncs so far ([`Decoder::host_times`]).
    host: HostTimes,
    /// Expert-overlap telemetry ([`Decoder::set_expert_log`]); `None` = off.
    elog: Option<experts::ExpertLog<'g>>,
    /// Tiered-cache bookkeeping time and cells, for the submission trace (`PF_TRACE`, TODO DC1).
    trace: trace::Acc,
    /// Debug (TODO DC1): every prefill chunk copies each round's selected blocks of the 10 trunk
    /// attention layers here ([`Decoder::set_pf_sel_dump`]).
    pf_sel: Option<Buffer>,
    /// A second sequence for windows over two sequences (TODO MA1, [`Decoder::split_on`]).
    split: Option<split::Split<'g>>,
    /// Resident sequences (TODO MA2, `decode/seat.rs`): the ones the decoder is not working on, by
    /// index (`None` at `seat`, its own); empty when built for one sequence.
    seats: Vec<Option<seat::Seat<'g>>>,
    /// Per resident sequence: where its pieces of the shared scratch wait while it is away.
    homes: Vec<Buffer>,
    seat: usize,
    /// The resident sequence that shares windows with the decoder's (TODO MA3, `decode/pair.rs`).
    pair: Option<pair::Pair<'g>>,
    /// Pairs that were on, with their recordings, by (the decoder's sequence, the other).
    pair_idle: Vec<(usize, pair::Pair<'g>)>,
    /// The sequence was left after a window at this length ([`Decoder::seq_switch`]): alone it
    /// would go on from the window, where a prompt takes one quiet step before its chunks
    /// ([`Decoder::prefill_ready`]) — so it does here, and gets the same bits.
    step_first: Option<u32>,
}

/// Host time inside the decoder that [`gpu::HostClock`] does not show (TODO B4). Cumulative over the
/// decoder's life: callers take the difference of two readings.
#[derive(Clone, Copy, Default, Debug)]
pub struct HostTimes {
    /// Writing a step's inputs into the host-mapped step buffer (positions, token ids, PLE rows,
    /// sampler parameters) in [`Decoder::step`], [`Decoder::window`], [`Decoder::draft`] and
    /// [`Decoder::flush`].
    pub write_s: f64,
    /// Shortlist ring rows gathered into the draft head before a draft (one-off command buffer:
    /// recording, submit, wait, free), and the [`gpu::HostClock`] share of it.
    pub sync_s: f64,
    pub sync_gpu: gpu::HostClock,
    /// Reading the sampler outputs ([`SampleOut`]) back from the step buffer after a step, window or
    /// draft (host-mapped device memory: uncached reads).
    pub readback_s: f64,
}

/// Where `h_nextn` of the last position of the sequence is, i.e. the hidden input of the next MTP step.
#[derive(Clone, Copy, PartialEq, Debug)]
enum HSrc {
    /// Empty sequence: zeros.
    Zero,
    /// After a plain step at position `next - 1`: the step's final residual.
    Plain { next: u32 },
    /// After a window at `pos0` with `n` ≥ 1 accepted columns: column `n - 1` of the window residual.
    Win { pos0: u32, n: u32 },
    /// After a prefill chunk that ended at position `next - 1`: the last token of the chunk residual.
    Chunk { next: u32 },
    /// Unknown (window not accepted yet, or rejected whole).
    Lost,
}

/// How far one MTP step runs.
#[derive(Clone, Copy)]
enum MtpRun {
    /// Only until the attention cache holds the cell (catch-up of a position nobody drafts from).
    Cell,
    /// The whole block and the head; the greedy [`SampleOut`] goes to this address.
    Draft(u64),
}

impl<'g> Decoder<'g> {
    /// See [`HostTimes`].
    pub fn host_times(&self) -> HostTimes {
        self.host
    }

    /// The device's [`gpu::HostClock`] (all submissions, not only this decoder's).
    pub fn gpu_clock(&self) -> gpu::HostClock {
        self.gpu.clock()
    }

    pub fn destroy(mut self) {
        let g = self.gpu;
        self.cmd = None;
        self.cmd_quiet = None;
        self.cmd_mtp = None;
        self.cmd_win = [None, None, None, None];
        self.cmd_winq = [None, None, None, None];
        self.cmd_flush = None;
        self.cmd_draft.clear();
        self.split_off();
        self.pair = None;
        self.pair_idle.clear();
        self.seats_free();
        self.elog_destroy();
        g.free(self.step);
        if let Some(b) = self.mpos.take() {
            g.free(b);
        }
        g.free(self.wscratch.buffer);
        if let Some(b) = self.snap.take() {
            g.free(b);
        }
        if let Some(b) = self.pf_sel.take() {
            g.free(b);
        }
        for s in self.slots.drain(..) {
            g.free(s.buf);
        }
        for b in self.slot_free.drain(..) {
            g.free(b);
        }
        if let Some(sl) = self.short.take() {
            g.free(sl.head);
            g.free(sl.map);
        }
        if let Some(pf) = self.pf.take() {
            pf.destroy(g);
        }
        g.free(self.scratch.buffer);
        g.free(self.states.buffer);
        for b in self.caches {
            g.free(b);
        }
        for b in (self.hosts.into_iter())
            .chain(self.host_spare)
            .chain(self.packed_spare)
            .chain(self.slotbufs)
        {
            g.free(b);
        }
        let k = self.k;
        k.mv.destroy(g);
        k.hc.destroy(g);
        k.hcf.destroy(g);

        k.gdn.destroy(g);
        k.moe.destroy(g);
        k.attn.destroy(g);
        k.smp.destroy(g);
        k.ple.destroy(g);
        g.destroy_kernel(k.mtp_in);
        g.destroy_kernel(k.gather);
    }
}
