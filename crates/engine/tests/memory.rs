//! Full device-memory footprint next to the desktop (TODO 4.9 addendum, `research/05` §6): weights plus
//! every per-sequence buffer at both configurations, all touched, then the heap budget and the GTT
//! counter (spill detector) are read. The attention caches and the prefill scratch are sized by the
//! code that allocates them (`AttnCache::bytes`, `Decoder::prefill_plan_bytes`; TODO L9); the other rows
//! are the plan's round figures.
//! `cargo test -p engine --release --test memory -- --ignored --nocapture`
//! `cargo test -p engine --release --test memory plan_sizes -- --nocapture` prints the plan (no GPU).

use engine::attn::{AttnCache, AttnKernels, AttnScratch};
use engine::decode::Decoder;
use engine::gdn::{GdnKernels, GdnState};
use engine::hc::Hc;
use engine::matvec::MatVec;
use engine::moe::MoeKernels;
use engine::weights::load;
use gpu::{ARENA_MAX, Arena, Gpu, Heap, gib};

/// Headroom the loader demands on top of the plan (`research/05` §8).
const MARGIN: u64 = 256 << 20;
const MIB: u64 = 1 << 20;

fn gtt_used() -> u64 {
    std::fs::read_to_string("/sys/class/drm/card1/device/mem_info_gtt_used")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(0)
}

/// Per-sequence buffers of `research/05` §3–§5 for one configuration, as (name, bytes) on heap 0.
fn plan(ctx: u32, q8: bool) -> Vec<(&'static str, u64)> {
    let attn = AttnCache::bytes(ctx, q8);
    let attn_scratch: u64 = AttnScratch::bytes(ctx).iter().sum();
    vec![
        ("attention caches (10 trunk + MTP)", 11 * attn),
        ("GDN states + conv windows (30)", 30 * GdnState::BYTES),
        ("GDN replay buffers", 6 * MIB),
        ("PLE conv window", 9 * 8192 * 4),
        ("decode activations", 8 * MIB + attn_scratch),
        ("logits + sampler", 2 * MIB),
        ("verify window", 32 * MIB),
        ("prefill scratch", Decoder::prefill_plan_bytes(ctx)),
    ]
}

const CONFIGS: [(&str, u32, bool); 2] = [
    ("131072 + q8_0 KV (serving)", 131072, true),
    ("65536 + F16 KV (parity)", 65536, false),
];

/// The plan of both configurations, without the GPU.
#[test]
fn plan_sizes() {
    for (label, ctx, q8) in CONFIGS {
        let items = plan(ctx, q8);
        let total: u64 = items.iter().map(|i| i.1).sum();
        println!("{label}: per-sequence buffers {:.3} GiB", gib(total));
        for (n, s) in &items {
            println!("  {n:<36} {:>8.1} MiB", *s as f64 / MIB as f64);
        }
        // the serving cache: 544 B per K or V cell, f16 pooled keys
        let c = ctx as u64;
        let cell = if q8 { 544 } else { 1024 };
        assert_eq!(items[0].1, 11 * (2 * c * cell + (c / 4) * 256 + 8 * 256));
        assert!(items[7].1 > 256 * MIB, "prefill scratch {}", items[7].1);
    }
}

/// The prefill scratch by region at chunk sizes 64 … 16384 (TODO B9, without the GPU): which part of
/// it does not shrink with the chunk. Sizes beyond PF_MAX are projections
/// only. Use PF_F16=1 for the serving format.
/// `cargo test -p engine --release --test memory prefill_regions -- --nocapture`
#[test]
fn prefill_regions() {
    for ctx in [131072, 262144] {
        print_regions(ctx);
    }
}

fn print_regions(ctx: u32) {
    let sizes = [64u32, 256, 512, 1024, 2048, 4096, 8192, 16384];
    let plans: Vec<_> = sizes
        .iter()
        .map(|&t| Decoder::prefill_plan(ctx, t))
        .collect();
    let label = format!("{ctx} ctx, MiB per chunk size");
    let mut head = format!("{label:<40}");
    for t in sizes {
        head += &format!("{t:>9}");
    }
    println!("{head}");
    let mib = |b: u64| b as f64 / MIB as f64;
    for (i, (name, _)) in plans[0].regions.iter().enumerate() {
        let mut l = format!("{name:<40}");
        for p in &plans {
            assert_eq!(p.regions[i].0, *name);
            l += &format!("{:9.1}", mib(p.regions[i].1));
        }
        println!("{l}");
    }
    for (i, (name, _)) in plans[0].families.iter().enumerate() {
        let mut l = format!("  family candidate {name:<23}");
        for p in &plans {
            l += &format!("{:9.1}", mib(p.families[i].1));
        }
        println!("{l}");
    }
    let mut l = format!("{:<40}", "total");
    for p in &plans {
        l += &format!("{:9.1}", mib(p.bytes()));
    }
    println!("{l}");
    // the serving size (PF_MAX_TOK unset = 1024) is what the decoder allocates
    if std::env::var("PF_MAX_TOK").is_err() && std::env::var("PF_F16").is_err() {
        assert_eq!(plans[3].bytes(), Decoder::prefill_plan_bytes(ctx));
    }
}

/// [`MemoryReport`] sums and lines on a synthetic report (TODO B9, without the GPU).
#[test]
fn memory_report_lines() {
    use engine::decode::MemoryReport;
    use gpu::{HeapBudget, Held};
    let held = |b: u64| Held {
        bytes: b,
        buffers: 1,
        peak: b,
    };
    let r = MemoryReport {
        rows: vec![
            ("weights", Heap::Device, 20 << 30),
            ("weights", Heap::Bar, 333 * MIB),
            ("step buffer", Heap::Bar, 128 << 10),
            ("checkpoints", Heap::Host, 66 * MIB),
        ],
        held: [
            (Heap::Device, held(20 << 30)),
            (Heap::Bar, held(333 * MIB + (128 << 10))),
            (Heap::Host, held(66 * MIB)),
        ],
        budget: [
            (
                Heap::Device,
                Some(HeapBudget {
                    size: 23 << 30,
                    budget: 22 << 30,
                    usage: 20 << 30,
                }),
            ),
            (Heap::Bar, None),
            (Heap::Host, None),
        ],
        park_per_token: 12_700,
        checkpoints: 1,
        prefill: Some(Decoder::prefill_plan(131072, 1024)),
    };
    assert_eq!(r.sum(Heap::Bar), 333 * MIB + (128 << 10));
    let lines = r.lines();
    for l in &lines {
        println!("{l}");
    }
    let row = |name: &str| {
        lines
            .iter()
            .find(|l| l.trim_start().starts_with(name))
            .unwrap()
    };
    assert!(row("weights").contains("20480.0") && row("weights").contains("333.0"));
    assert!(row("free").contains("2048.0") && row("free").contains('-'));
    assert!(
        lines
            .iter()
            .any(|l| l.contains("family region = largest of"))
    );
}

/// Runs each configuration in its own process: amdgpu releases freed buffers lazily, and a second
/// configuration allocated in the same process went to GTT (measured: +1452 MiB).
#[test]
#[ignore = "needs the GPU"]
fn full_footprint() {
    for cfg in ["serving", "parity"] {
        let o = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["footprint_one", "--exact", "--ignored", "--nocapture"])
            .env("MEM_CONFIG", cfg)
            .output()
            .unwrap();
        print!("{}", String::from_utf8_lossy(&o.stdout));
        assert!(
            o.status.success(),
            "{cfg}: {}",
            String::from_utf8_lossy(&o.stderr)
        );
    }
}

#[test]
#[ignore = "child of full_footprint"]
fn footprint_one() {
    let Ok(cfg) = std::env::var("MEM_CONFIG") else {
        return;
    };
    let mp = gguf::locate::model_path();
    let m = gguf::Model::open(&mp).unwrap();
    let g = Gpu::new().unwrap();
    let gtt0 = gtt_used();
    let b0 = g.budget(Heap::Device).unwrap();
    println!(
        "before load: heap 0 budget {:.2} GiB, usage {:.2} GiB (desktop + this process), GTT {:.0} MiB",
        gib(b0.budget),
        gib(b0.usage),
        gtt0 as f64 / MIB as f64
    );
    let (dw, _) = load(&g, &m, MARGIN).unwrap();
    // every pipeline the decode path has today (driver overhead)
    let mv = MatVec::new(&g).unwrap();
    let hk = Hc::new(&g).unwrap();
    let gk = GdnKernels::new(&g).unwrap();
    let mk = MoeKernels::new(&g).unwrap();
    let ak = AttnKernels::new(&g).unwrap();
    let step = g.buffer(Heap::Bar, MIB).unwrap();

    for (label, ctx, q8) in CONFIGS.into_iter().filter(|c| c.0.contains(cfg.as_str())) {
        let items = plan(ctx, q8);
        let total: u64 = items.iter().map(|i| i.1).sum();
        // pack into ≤ 2 GiB arenas, then touch every byte
        let mut arenas: Vec<Arena> = Vec::new();
        for &(_, mut left) in &items {
            while left > 0 {
                let n = left.min(ARENA_MAX);
                let mut a = g.arena(Heap::Device, n).unwrap();
                a.alloc(n).unwrap();
                arenas.push(a);
                left -= n;
            }
        }
        g.once(|r| {
            for a in &arenas {
                r.fill(&a.buffer, 0, a.buffer.size, 0);
            }
        })
        .unwrap();
        let b = g.budget(Heap::Device).unwrap();
        let bar = g.budget(Heap::Bar).unwrap();
        let gtt = gtt_used();
        let free = b.free();
        println!("\n{label}: per-sequence buffers {:.3} GiB", gib(total));
        for (n, s) in &items {
            println!("  {n:<36} {:>8.1} MiB", *s as f64 / MIB as f64);
        }
        println!(
            "  heap 0: usage {:.3} GiB of budget {:.3} GiB → free {:.3} GiB (margin {:.2} GiB: {}); \
             BAR free {:.3} GiB; GTT {:+.0} MiB since start",
            gib(b.usage),
            gib(b.budget),
            gib(free),
            gib(MARGIN),
            if free >= MARGIN { "met" } else { "MISSED" },
            gib(bar.free()),
            (gtt as f64 - gtt0 as f64) / MIB as f64
        );
        assert!(
            gtt <= gtt0 + 64 * MIB,
            "GTT grew by {} MiB: spill",
            (gtt - gtt0) / MIB
        );
        for a in arenas {
            g.free(a.buffer);
        }
    }

    g.free(step);
    ak.destroy(&g);
    mk.destroy(&g);
    gk.destroy(&g);
    hk.destroy(&g);
    mv.destroy(&g);
    dw.free(&g);
}

/// Tiered K/V cache (TODO T2): above 131072 the K/V planes on the card are rings sized so that a cache
/// takes no more than today's at 131072 with Q8_0 cells; the history lies in host memory, one buffer
/// per cache under the 2 GiB allocation limit. What still grows on the card with the context is the
/// pooled keys (inside the cache's size), the score scratch and the prefill scratch.
#[test]
fn tier_sizes() {
    use engine::attn::{HOT_MIN, kv_hot};
    assert!(std::env::var("KV_HOT").is_err(), "KV_HOT changes the plan");
    let at131 = AttnCache::bytes(131072, true);
    assert_eq!(kv_hot(65536, true), 65536);
    assert_eq!(kv_hot(131072, true), 131072);
    let base: u64 = plan(131072, true).iter().map(|r| r.1).sum();
    assert!(
        std::env::var("KV_SLOTS").is_err(),
        "KV_SLOTS changes the plan"
    );
    // the slot cache of 4,096 blocks per cache (TODO T3) comes out of the ring: 17.3–18.0 MiB
    for (ctx, hot) in [(262144u32, 106496u32), (524288, 90112), (1048576, 59392)] {
        assert_eq!(kv_hot(ctx, true), hot, "ring at {ctx}");
        assert!(hot >= HOT_MIN && hot % 1024 == 0);
        let slots = engine::attn::kv_slots(ctx, hot);
        assert_eq!(slots, 4096);
        let card = AttnCache::bytes_hot(ctx, true, hot) + AttnCache::slot_bytes(ctx, true, slots);
        assert!(
            card <= at131 && at131 - card < 2 * 4096 * 544,
            "cache at {ctx}: {card}"
        );
        let host = AttnCache::host_bytes(ctx, true);
        assert_eq!(host, 2 * ctx as u64 * 544);
        assert!(host <= 2 << 30, "one host buffer per cache");
        let mut rows = plan(ctx, true);
        rows[0].1 = 11 * card;
        let total: u64 = rows.iter().map(|r| r.1).sum();
        println!(
            "ctx {ctx}: ring {hot} cells, card {:.1} MiB per cache, host {:.2} GiB for 11 caches; per-sequence card \
             memory {:.1} MiB ({:+.1} against 131072)",
            card as f64 / MIB as f64,
            11.0 * host as f64 / (1u64 << 30) as f64,
            total as f64 / MIB as f64,
            (total as f64 - base as f64) / MIB as f64
        );
    }
}
