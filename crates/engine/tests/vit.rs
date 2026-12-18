//! The GPU vision tower against the fp32 reference (TODO V5), on the oracle's test images
//! (`tools/vision/refs.sh`), with the weights on the card and streamed from host memory.
//! `cargo test -p engine --release --test vit -- --ignored --nocapture --test-threads=1`
//!
//! Tolerance: the tower runs on f16 operands (GEMM and attention), the reference in f32: measured 6.7e-4 to
//! 3.5e-3 relative (TODO.md V5); the limit is 1e-2, about llama.cpp's own f16-attention distance.

use engine::vit::{Home, Vit};
use gpu::Gpu;
use reference::dump::{self, diff};
use reference::ops::Act;
use std::path::{Path, PathBuf};
use std::time::Instant;
use vision::prep::{self, Pixels};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../refs/vision")
}

fn mmproj() -> Option<gguf::Model> {
    let p = gguf::locate::mmproj_path();
    gguf::Model::open(p).ok()
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot = |x: &[f32], y: &[f32]| {
        x.iter()
            .zip(y)
            .map(|(&p, &q)| p as f64 * q as f64)
            .sum::<f64>()
    };
    dot(a, b) / (dot(a, a) * dot(b, b)).sqrt()
}

fn image(cfg: &vision::Config, name: &str, limits: (u32, u32)) -> Option<Pixels> {
    let png = std::fs::read(root().join(format!("img/{name}.png"))).ok()?;
    let u = |o: usize| u32::from_be_bytes(png[o..o + 4].try_into().unwrap());
    let rgb = std::fs::read(root().join(format!("img/{name}.rgb"))).ok()?;
    Some(prep::preprocess(
        cfg,
        &rgb,
        u(16),
        u(20),
        limits.0,
        limits.1,
    ))
}

/// The fp32 reference's embeddings, kept on disk between runs (the 1024-token image takes a minute).
fn oracle(m: &gguf::Model, name: &str, px: &Pixels) -> Vec<f32> {
    let path = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("vit-f32-{name}-{}x{}.bin", px.w, px.h));
    if let Ok(b) = std::fs::read(&path) {
        return b
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
    }
    let y = reference::vit::Vit::new(m, Act::F32)
        .unwrap()
        .forward(px, None);
    let bytes: Vec<u8> = y.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(&path, bytes).unwrap();
    y
}

const CASES: &[(&str, (u32, u32))] = &[
    ("small100", (8, 4096)),
    ("tall300", (8, 4096)),
    ("wide1000", (8, 4096)),
    ("sq768", (8, 4096)),
    ("hd1920", (1024, 1024)),
];

#[test]
#[ignore = "GPU"]
fn tower_vs_reference() {
    let Some(m) = mmproj() else {
        return eprintln!("mmproj absent, skipped");
    };
    let gpu = Gpu::new().unwrap();
    let only = std::env::var("VIT_CASE").ok();
    for home in [Home::Device, Home::Stream] {
        let t0 = Instant::now();
        let mut vit = Vit::new(&gpu, &m, 1024, home).unwrap();
        let (wb, sb) = vit.device_bytes();
        println!(
            "{home:?}: loaded in {:.2} s, card: weights {:.1} MiB, scratch {:.1} MiB; inexact f16 weights: {} subnormal, {} overflow",
            t0.elapsed().as_secs_f64(),
            wb as f64 / 1048576.0,
            sb as f64 / 1048576.0,
            vit.inexact.0,
            vit.inexact.1
        );
        assert_eq!(vit.inexact.1, 0, "weights overflow f16");
        for &(name, limits) in CASES {
            if only.as_deref().is_some_and(|o| o != name) {
                continue;
            }
            let Some(px) = image(&vit.cfg, name, limits) else {
                continue;
            };
            let want = oracle(&m, name, &px);
            let (got, _) = vit.encode(&gpu, &px, false).unwrap();
            assert!(
                got.iter().all(|v| v.is_finite()),
                "{name}: non-finite embeddings"
            );
            let d = diff(&got, &want);
            let cos = cosine(&got, &want);
            // every bit of the embeddings as one number: an image must not change when the tower learns
            // something else (TODO AV5 compared it before and after the frame-pair patch embedding)
            let bits = got.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, v| {
                (h ^ v.to_bits() as u64).wrapping_mul(0x0000_0100_0000_01b3)
            });
            println!("{home:?} {name:>9} embeddings {bits:016x}");
            // wall time of whole encodes (host staging + GPU), then one profile
            let mut ms: Vec<f64> = (0..5)
                .map(|_| {
                    let t = Instant::now();
                    vit.encode(&gpu, &px, false).unwrap();
                    t.elapsed().as_secs_f64() * 1e3
                })
                .collect();
            ms.sort_by(f64::total_cmp);
            println!(
                "{home:?} {name:>9} {:>4} tokens ({} x {}): vs f32 reference {d}  cosine {cos:.6} | {:.1} ms (min {:.1})",
                px.grid.tokens(),
                px.grid.nx,
                px.grid.ny,
                ms[2],
                ms[0]
            );
            if let Ok(l) = dump::read(root().join(name).join("embd.bin")) {
                let (dl, cl) = (diff(&got, &l.f), cosine(&got, &l.f));
                let own = dump::read(root().join(format!("{name}-fa/embd.bin")))
                    .map(|fa| {
                        format!(
                            "; llama.cpp f16 attention against itself {:.2e}",
                            diff(&fa.f, &l.f).rel_l2
                        )
                    })
                    .unwrap_or_default();
                println!(
                    "{:>24} vs llama.cpp CPU {:.2e}  cosine {cl:.6}{own}",
                    "", dl.rel_l2
                );
            }
            if std::env::var("VIT_PROFILE").is_ok() {
                let (_, t) = vit.encode(&gpu, &px, true).unwrap();
                let t = t.unwrap();
                println!(
                    "{:>24} profile, {:.1} ms of GPU time:",
                    "",
                    t.total_us / 1e3
                );
                for (label, us, count) in t.by_label() {
                    println!("{:>28} {label:<12} {:>8.2} ms  {count:>4} x", "", us / 1e3);
                }
            }
            assert!(cos > 0.9999 && d.rel_l2 < 1e-2, "{name}: {d}, cosine {cos}");
        }
        vit.destroy(&gpu);
    }
}

/// TODO V10: where `vit_attn` spends its time. One 1008-token image, weights on the card, the kernel in
/// its forms: key tiles per chunk 4 / 8, and the ablations (wrong output, timing only). Prints the
/// profile's `vit_attn` and `gemm_f16` lines and the whole encode; the full forms must still match the
/// reference.
#[test]
#[ignore = "GPU"]
fn attn_forms() {
    let Some(m) = mmproj() else {
        return eprintln!("mmproj absent, skipped");
    };
    let gpu = Gpu::new().unwrap();
    let mut vit = Vit::new(&gpu, &m, 1024, Home::Device).unwrap();
    let Some(px) = image(&vit.cfg, "hd1920", (1024, 1024)) else {
        return;
    };
    let want = oracle(&m, "hd1920", &px);
    for (kt, abl, heads, what) in [
        (4, 0, 16, "all heads at once"),
        (4, 0, 8, "8 heads per dispatch"),
        (4, 0, 4, "4 heads per dispatch"),
        (4, 0, 2, "2 heads per dispatch"),
        (4, 0, 1, "1 head per dispatch"),
        (4, 3, 16, "keys always cached"),
        (4, 1, 2, "2 heads, no softmax arithmetic"),
        (4, 2, 2, "2 heads, no output products"),
        (8, 0, 2, "2 heads per dispatch"),
    ] {
        vit.set_attn_form(&gpu, kt, abl, heads).unwrap();
        let (got, _) = vit.encode(&gpu, &px, false).unwrap();
        let mut ms: Vec<f64> = (0..5)
            .map(|_| {
                let t = Instant::now();
                vit.encode(&gpu, &px, false).unwrap();
                t.elapsed().as_secs_f64() * 1e3
            })
            .collect();
        ms.sort_by(f64::total_cmp);
        let t = vit.encode(&gpu, &px, true).unwrap().1.unwrap();
        let of = |l: &str| {
            t.by_label()
                .iter()
                .find(|e| e.0 == l)
                .map_or(0.0, |e| e.1 / 1e3)
        };
        let d = diff(&got, &want);
        println!(
            "KT {kt} ABL {abl} heads {heads} ({what}): encode {:.1} ms; profile vit_attn {:.1} ms, gemm_f16 {:.1}, total {:.1}; vs reference {:.2e}",
            ms[2],
            of("vit_attn"),
            of("gemm_f16"),
            t.total_us / 1e3,
            d.rel_l2
        );
        if abl == 0 {
            assert!(
                d.rel_l2 < 1e-2 && cosine(&got, &want) > 0.9999,
                "KT {kt}: {d}"
            );
        }
    }
    vit.destroy(&gpu);
}

/// TODO V11: a streamed tower with part of its weights on the card (`Vit::keep_on_card`): the same bits
/// as streaming everything, and the encode time by the share kept (0, a quarter, 512 MiB, everything).
#[test]
#[ignore = "GPU"]
fn card_part() {
    let Some(m) = mmproj() else {
        return eprintln!("mmproj absent, skipped");
    };
    let gpu = Gpu::new().unwrap();
    let cfg = vision::Config::from_gguf(&m).unwrap();
    for (name, limits) in [("hd1920", (1024, 1024)), ("tall300", (8, 4096))] {
        let Some(px) = image(&cfg, name, limits) else {
            return;
        };
        let mut first: Option<Vec<f32>> = None;
        for budget_mib in [0u64, 212, 512, 1024] {
            let mut vit = Vit::new(&gpu, &m, 1024, Home::Stream).unwrap();
            let kept = vit.keep_on_card(&gpu, budget_mib << 20).unwrap();
            assert!(kept <= budget_mib << 20);
            let (got, _) = vit.encode(&gpu, &px, false).unwrap();
            let mut ms: Vec<f64> = (0..7)
                .map(|_| {
                    let t = Instant::now();
                    vit.encode(&gpu, &px, false).unwrap();
                    t.elapsed().as_secs_f64() * 1e3
                })
                .collect();
            ms.sort_by(f64::total_cmp);
            println!(
                "{name} ({} tokens), budget {budget_mib} MiB: {:.1} of {:.1} MiB of weights on the card, encode {:.1} ms (min {:.1})",
                px.grid.tokens(),
                kept as f64 / 1048576.0,
                vit.weight_bytes() as f64 / 1048576.0,
                ms[3],
                ms[0]
            );
            match &first {
                None => first = Some(got),
                Some(f) => assert!(
                    f.iter().zip(&got).all(|(a, b)| a.to_bits() == b.to_bits()),
                    "{name}: weights on the card change the embeddings"
                ),
            }
            vit.destroy(&gpu);
        }
    }
}
