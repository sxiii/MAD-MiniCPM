//! Weight placement (CPU) and the full upload + verification on the GPU (ignored by default:
//! `cargo test -p engine --release --test load -- --ignored --nocapture`).

use engine::weights::{load_experts, plan, verify};
use gguf::Model;
use gpu::{ARENA_MAX, Gpu, Heap, gib};

fn model() -> Model {
    Model::open(gguf::locate::model_path()).unwrap()
}

#[test]
fn placement_plan() {
    if gguf::locate::model().is_none() {
        return eprintln!("model absent, skipped");
    }
    let m = model();
    let p = plan(&m);
    // 911 shard-1 tensors, all placed; the shard-2 PLE table is not
    assert_eq!(p.placements.len(), 911);
    assert!(
        p.placements
            .iter()
            .all(|pl| m.tensors()[pl.tensor].shard == 0)
    );
    let bar: Vec<_> = p
        .placements
        .iter()
        .filter(|pl| pl.heap == Heap::Bar)
        .collect();
    assert_eq!(bar.len(), 1);
    assert_eq!(m.tensors()[bar[0].tensor].name, "token_embd.weight");
    for a in &p.arenas {
        assert!(a.1 <= ARENA_MAX && a.1 % 256 == 0);
    }
    // no overlaps inside an arena
    let mut by_arena: Vec<Vec<(u64, u64)>> = vec![Vec::new(); p.arenas.len()];
    for pl in &p.placements {
        assert_eq!(pl.offset % 256, 0);
        by_arena[pl.arena].push((pl.offset, pl.offset + pl.bytes));
    }
    for v in &mut by_arena {
        v.sort();
        for w in v.windows(2) {
            assert!(w[0].1 <= w[1].0);
        }
    }
    let file: u64 = m
        .tensors()
        .iter()
        .filter(|t| t.shard == 0)
        .map(|t| t.n_bytes())
        .sum();
    let placed = p.bytes(Heap::Device) + p.bytes(Heap::Bar);
    println!(
        "arenas {}  device {:.3} GiB  bar {:.3} GiB  padding {} KiB",
        p.arenas.len(),
        gib(p.bytes(Heap::Device)),
        gib(p.bytes(Heap::Bar)),
        (placed - file) / 1024
    );
    assert!(placed - file < 1 << 20, "alignment waste too large");
}

#[test]
#[ignore = "needs the GPU"]
fn upload_and_verify_all() {
    let m = model();
    let g = Gpu::new().unwrap();
    let layers = std::env::var("TEST_HOST_EXPERT_LAYERS").map_or(0, |v| v.parse().unwrap());
    let (w, r) = load_experts(&g, &m, 1 << 30, layers).unwrap();
    assert_eq!(r.host_bytes > 0, layers > 0);
    println!(
        "host experts: {layers} layers, {:.3} GiB",
        gib(r.host_bytes)
    );
    println!(
        "loaded {} tensors in {} arenas: device {:.3} GiB, bar {:.3} GiB in {:.2} s = {:.2} GB/s",
        r.tensors,
        r.arenas,
        gib(r.device_bytes),
        gib(r.bar_bytes),
        r.upload_s,
        (r.device_bytes + r.bar_bytes + r.host_bytes) as f64 / r.upload_s / 1e9
    );
    let b = g.budget(Heap::Device).unwrap();
    println!(
        "heap 0 after load: usage {:.3} GiB, free {:.3} GiB",
        gib(b.usage),
        gib(b.free())
    );
    let v = verify(&g, &m, &w).unwrap();
    println!(
        "verified {} tensors, {:.3} GiB: GPU hash {:.3} s ({:.0} GB/s), CPU hash {:.2} s, mismatches {:?}",
        v.checked,
        gib(v.bytes),
        v.gpu_s,
        v.bytes as f64 / v.gpu_s / 1e9,
        v.cpu_s,
        v.mismatches
    );
    assert!(v.mismatches.is_empty());
    let t = w.get("blk.0.ffn_down_exps.weight").unwrap();
    assert_eq!(t.addr % 256, 0);
    w.free(&g);
}

#[test]
fn host_experts_keep_every_tensor() {
    if gguf::locate::model().is_none() {
        return eprintln!("model absent, skipped");
    }
    let m = model();
    let total = |p: &engine::weights::Plan| {
        p.bytes(Heap::Device) + p.bytes(Heap::Bar) + p.bytes(Heap::Host)
    };
    let base = plan(&m);
    for bar in [true, false] {
        let mut previous = 0;
        for n in 0..=40 {
            let p = engine::weights::plan_experts(&m, bar, n);
            let host = p.bytes(Heap::Host);
            assert_eq!(p.bytes(Heap::Bar) > 0, bar);
            assert_eq!(p.placements.len(), base.placements.len());
            assert_eq!(total(&p), total(&base));
            assert_eq!(
                p.placements.iter().filter(|t| t.heap == Heap::Host).count(),
                n * 3
            );
            assert!(if n == 0 { host == 0 } else { host > previous });
            previous = host;
            let mut seen = std::collections::HashSet::new();
            let mut ends = vec![0; p.arenas.len()];
            for t in &p.placements {
                let (heap, size) = p.arenas[t.arena];
                let info = &m.tensors()[t.tensor];
                assert!(seen.insert(t.tensor));
                assert_eq!(info.shard, 0);
                assert_eq!(heap, t.heap);
                assert_eq!(info.n_bytes(), t.bytes);
                assert_eq!(t.offset % gpu::ALIGN, 0);
                assert!(ends[t.arena] <= t.offset);
                ends[t.arena] = t.offset + t.bytes;
                assert!(ends[t.arena] <= size && size <= ARENA_MAX);
                if heap == Heap::Host {
                    assert!(info.name.ends_with("_exps.weight"));
                    assert!(
                        info.name
                            .split('.')
                            .nth(1)
                            .unwrap()
                            .parse::<usize>()
                            .unwrap()
                            < n
                    );
                }
            }
            if bar && [0, 8, 10, 12, 18, 20, 22, 24].contains(&n) {
                println!(
                    "{n} layers: {:.3} GiB VRAM, {:.3} GiB host",
                    gib(total(&p) - host),
                    gib(host)
                );
            }
        }
    }
}
