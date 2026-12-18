//! The MiniCPM-V 4.7 SoViT tower on the GPU against the fp32 reference (`reference::minicpmv_vit`).
//! `cargo test -p engine --release --test minicpmv_vit_gpu -- --ignored --nocapture`
//!
//! Runs on the card. A synthetic deterministic 112 × 112 tile (8 × 8 patches → 64 tokens →
//! 16 downsampled → 4 cells) goes through both towers from the same normalised pixels; the gate
//! is the qwen3vl tower's (f16 operands vs f32 reference): rel_l2 < 1e-2, cosine > 0.999.
//!
//! Env: `MMPROJ` (default the repo's `mmproj-model-f16.gguf`), `VIT47_ATTN_KT` (the attention
//! kernel's queries-per-thread, as in the tower itself).

use engine::vit47::Vit47;
use gpu::Gpu;
use reference::minicpmv_vit::Vit47 as RefVit47;
use reference::ops::Act;
use std::path::{Path, PathBuf};
use std::time::Instant;
use vision::prep::Pixels;

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let (mut s, mut t) = (0f64, 0f64);
    for (&p, &q) in a.iter().zip(b) {
        let (p, q) = (p as f64, q as f64);
        s += (p - q) * (p - q);
        t += q * q;
    }
    (s / t).sqrt()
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

#[test]
#[ignore = "GPU"]
fn tower_vs_reference() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mmproj = std::env::var("MMPROJ")
        .map(PathBuf::from)
        .unwrap_or_else(|_| root.join("mmproj-model-f16.gguf"));
    if !mmproj.exists() {
        eprintln!("{} absent — skipped", mmproj.display());
        return;
    }
    let m = gguf::Model::open(&mmproj).unwrap();
    let cfg = vision::minicpmv::Config47::from_gguf(&m).unwrap();

    // a deterministic tile: an LCG over pixels, normalised per channel as `tile()` does
    let (w, h) = (112usize, 112usize);
    let mut s = 0x0123_4567_89ab_cdefu64;
    let mut next = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (s >> 33) as f32 / (1u64 << 31) as f32
    };
    let mut data = vec![0f32; w * h * 3];
    for (o, v) in data.iter_mut().enumerate() {
        let px = (next() * 256.0).floor().clamp(0.0, 255.0);
        *v = (px / 255.0 - cfg.mean[o % 3]) / cfg.std[o % 3];
    }
    let px = Pixels {
        grid: vision::Grid {
            nx: (w / cfg.align()) as u32,
            ny: (h / cfg.align()) as u32,
        },
        w,
        h,
        data,
    };

    let gpu = Gpu::new().unwrap();
    let t0 = Instant::now();
    let mut tower = Vit47::new(&gpu, &m, 64).unwrap();
    let (wb, sb) = tower.device_bytes();
    println!(
        "loaded in {:.2} s; weights {:.1} MiB, scratch {:.1} MiB",
        t0.elapsed().as_secs_f64(),
        wb as f64 / 1048576.0,
        sb as f64 / 1048576.0
    );

    let mut ms: Vec<f64> = Vec::new();
    let mut got = Vec::new();
    for _ in 0..3 {
        let t = Instant::now();
        got = tower.encode(&gpu, &px).unwrap();
        ms.push(t.elapsed().as_secs_f64() * 1e3);
    }
    ms.sort_by(f64::total_cmp);
    if !got.iter().all(|v| v.is_finite()) {
        let bad = got.iter().filter(|v| !v.is_finite()).count();
        let first = got.iter().position(|v| !v.is_finite()).unwrap();
        let hi = (first + 8).min(got.len());
        eprintln!(
            "non-finite: {bad} of {} values; first at {first} (cell {}, col {}): {:?}",
            got.len(),
            first / 2048,
            first % 2048,
            &got[first..hi]
        );
        panic!("non-finite embeddings (rerun with VIT47_BISECT=1 for the stage bisection)");
    }
    let cells = (w / cfg.align()) * (h / cfg.align());
    assert_eq!(got.len(), cells * 2048, "{cells} cells × 2048");

    let t1 = Instant::now();
    let want = RefVit47::new(&m, Act::F32).unwrap().forward(&px, None);
    println!(
        "reference: {:.2} s; GPU encode: {:.1} ms (min {:.1})",
        t1.elapsed().as_secs_f64(),
        ms[2],
        ms[0]
    );
    assert_eq!(got.len(), want.len());

    let (rl2, cos) = (rel_l2(&got, &want), cosine(&got, &want));
    println!("embeddings {cells} cells: rel_l2 {rl2:.2e}, cosine {cos:.6}");
    // f16 operands through 27 blocks + two mergers vs the fp32 oracle: the qwen3vl gate, and a
    // graph error would be order 1
    assert!(rl2 < 1e-2, "rel_l2 {rl2:.2e}");
    assert!(cos > 0.999, "cosine {cos:.6}");
}