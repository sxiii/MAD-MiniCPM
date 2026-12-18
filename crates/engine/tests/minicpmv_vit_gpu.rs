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

    // `VIT47_BISECT=1`: the numeric stage bisection — every stage against the reference's traced
    // intermediates. After block N the GPU residual carries the attention output but not the FFN's
    // (that is the pending the next ln folds), so stage s's `x` is the reference's `ffn_inp-N`.
    let bisect = std::env::var("VIT47_BISECT").is_ok();
    let mut ms: Vec<f64> = Vec::new();
    let mut got = Vec::new();
    let mut want = Vec::new();
    if bisect {
        let mut traces: std::collections::HashMap<String, Vec<f32>> = Default::default();
        let w = {
            let mut tr = |name: &str, v: &[f32]| {
                traces.insert(name.to_string(), v.to_vec());
            };
            RefVit47::new(&m, Act::F32).unwrap().forward(&px, Some(&mut tr))
        };
        want = w;
        let (il, last) = (cfg.insert_lid as u32, (cfg.layers + 2) as u32);
        for upto in 0..=last {
            let gx = tower.bisect_stage(&gpu, &px, upto).unwrap();
            let name = match upto {
                0 => "pos_embed".to_string(),
                s if s <= il + 1 => format!("ffn_inp-{}", s - 1),
                s if s == il + 2 => "vit_merger_ds_out".to_string(),
                s if s <= last - 1 => format!("ffn_inp-{}", s - 2),
                _ => "merger_out (embeddings)".to_string(),
            };
            let rv: &[f32] = if upto == last { &want } else { &traces[&name] };
            let bad = gx.iter().filter(|v| !v.is_finite()).count();
            let (rl2, cos) = (rel_l2(&gx, rv), cosine(&gx, rv));
            let mx = gx.iter().fold(0f32, |m, &v| m.max(v.abs()));
            println!(
                "bisect: stage {upto:>2} vs {name:>26}: rel_l2 {rl2:.2e}  cos {cos:.6}  max|x| {mx:.3}  non-finite {bad}"
            );
            if bad > 0 {
                let first = gx.iter().position(|v| !v.is_finite()).unwrap();
                let hi = (first + 4).min(gx.len());
                eprintln!("  first non-finite at {first}: {:?}", &gx[first..hi]);
                panic!("stage {upto} ({name}) produced non-finite values");
            }
            if upto == last {
                got = gx;
            }
        }
    } else {
        for _ in 0..3 {
            let t = Instant::now();
            got = tower.encode(&gpu, &px).unwrap();
            ms.push(t.elapsed().as_secs_f64() * 1e3);
        }
        ms.sort_by(f64::total_cmp);
    }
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

    if !bisect {
        let t1 = Instant::now();
        want = RefVit47::new(&m, Act::F32).unwrap().forward(&px, None);
        println!(
            "reference: {:.2} s; GPU encode: {:.1} ms (min {:.1})",
            t1.elapsed().as_secs_f64(),
            ms[2],
            ms[0]
        );
    }
    assert_eq!(got.len(), want.len());

    let (rl2, cos) = (rel_l2(&got, &want), cosine(&got, &want));
    println!("embeddings {cells} cells: rel_l2 {rl2:.2e}, cosine {cos:.6}");
    // f16 operands through 27 blocks + two mergers vs the fp32 oracle: the qwen3vl gate, and a
    // graph error would be order 1
    assert!(rl2 < 1e-2, "rel_l2 {rl2:.2e}");
    assert!(cos > 0.999, "cosine {cos:.6}");
}