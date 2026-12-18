//! Per-layer GPU vs CPU bisection for the MiniCPM decode step.
//! `cargo test -p engine --release --test minicpm_layer_diff -- --ignored --nocapture`
//!
//! Runs the prompt "The capital of France is" through the GPU graph (recording per-layer
//! intermediates: mixer input x, mixer output y, residual after the mixer, MoE output f) and
//! through the CPU-parity reference, then prints the relative L2 error per layer / stage. The
//! first layer×stage that diverges localizes the bug to one kernel / wiring section in a single
//! card run.

use engine::minicpm::MiniCpmDecoder;
use engine::sample::SampleParams;
use engine::weights::load;
use gpu::Gpu;
use reference::minicpm::{MiniRef, MiniState};

const N_LAYER: usize = 40;
const D: usize = 2048;
const STAGES: [&str; 4] = ["x", "y", "res", "ffn"];

fn model_path() -> Option<std::path::PathBuf> {
    if let Ok(p) = std::env::var("MINICPM_GGUF") {
        return Some(std::path::PathBuf::from(p));
    }
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let p = root.join("MiniCPM-V-4_7-35B-A3B-IQ4_XS.gguf");
    p.exists().then_some(p)
}

fn top10(logits: &[f32]) -> String {
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    idx.iter()
        .take(10)
        .map(|&i| format!("{i}({:.2})", logits[i]))
        .collect::<Vec<_>>()
        .join(" ")
}

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let mut num = 0f64;
    let mut den = 0f64;
    for (i, j) in a.iter().zip(b) {
        let d = (*i as f64) - (*j as f64);
        num += d * d;
        den += (*i as f64) * (*i as f64);
    }
    num.sqrt() / (den.sqrt() + 1e-12)
}

#[test]
#[ignore = "needs the GPU"]
fn minicpm_layer_diff() {
    let Some(path) = model_path() else {
        eprintln!("skip: MiniCPM GGUF not found");
        return;
    };
    let model = gguf::Model::open(&path).unwrap();
    let cfg = model::Config::from_gguf(&model).unwrap();
    assert!(cfg.minicpm, "not a qwen35moe model");
    let tok = tokenizer::Tokenizer::from_gguf(&model).unwrap();
    let ids = tok.encode("The capital of France is", false);
    eprintln!("prompt ids: {ids:?}");

    // ---- GPU ----
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &model, 1 << 30).unwrap();
    let mut dec = MiniCpmDecoder::new(
        &g, &dw, &model, 4096, cfg.rms_eps, cfg.rope_freq_base as f32, false, 1,
    )
    .unwrap();
    dec.reset().unwrap();
    dec.set_snap(true).unwrap();
    let prm = SampleParams::greedy();
    let mut out = dec.step(ids[0], 0, &prm).unwrap();
    for (i, &id) in ids.iter().enumerate().skip(1) {
        out = dec.step(id, i as u32, &prm).unwrap();
    }
    let gpu_logits = dec.logits().unwrap();
    let gpu_snap = dec.dump_snapshots().unwrap();
    eprintln!("GPU top-1: {} (predicted {})", out.token, top10(&gpu_logits));
    eprintln!("oracle top-5: 11751(17.94) 264(16.48) 799(15.77) 279(15.39) 524(14.35)");

    // ---- CPU reference ----
    let w = model::minicpm::MiniWeights::open(&path).unwrap();
    let r = MiniRef::new(&w);
    let mut st = MiniState::new(&w);
    let mut trace: Vec<[f32; 4 * D]> = Vec::new();
    let mut cpu_logits = Vec::new();
    for &id in &ids {
        cpu_logits = r.step_trace(&mut st, id, &mut trace);
    }
    // the GPU snapshot is from the last step — keep only its 40 entries
    let trace = &trace[trace.len() - N_LAYER..];
    eprintln!("CPU top-10: {}", top10(&cpu_logits));

    // ---- per-layer rel-L2 ----
    eprintln!("\nlayer | {:>10} {:>10} {:>10} {:>10}", "x", "y", "res", "ffn");
    let mut first_bad: Option<(usize, usize, f64)> = None;
    for il in 0..N_LAYER {
        let mut cells = [0f64; 4];
        for (slot, c) in cells.iter_mut().enumerate().take(4) {
            let cpu = &trace[il][slot * D..(slot + 1) * D];
            let gpub = &gpu_snap[(il * 4 + slot) * D..(il * 4 + slot + 1) * D];
            *c = rel_l2(cpu, gpub);
        }
        let bad = cells.iter().enumerate().any(|(s, &v)| {
            v > 0.05 && first_bad.is_none() && {
                first_bad = Some((il, s, v));
                true
            }
        });
        eprintln!(
            "{:5} | {:10.4} {:10.4} {:10.4} {:10.4}{}",
            il,
            cells[0],
            cells[1],
            cells[2],
            cells[3],
            if bad { "  <== first divergence" } else { "" }
        );
    }
    match first_bad {
        Some((il, s, v)) => eprintln!(
            "\nFIRST DIVERGENCE: layer {il}, stage {} (rel-L2 {v:.4})",
            STAGES[s]
        ),
        None => eprintln!("\nno divergence found (all layers rel-L2 < 0.05)"),
    }

    // ---- DSpark feature taps: GPU feat buffer vs CPU res+ffn of layers 3/11/19/27/35 ----
    let gpu_feat = dec.dump_features().unwrap();
    eprintln!("\nfeature taps (inputs of layers 4/12/20/28/36):");
    for (t, &il) in [3usize, 11, 19, 27, 35].iter().enumerate() {
        let mut cpu = vec![0f32; D];
        for i in 0..D {
            cpu[i] = trace[il][2 * D + i] + trace[il][3 * D + i]; // res + f
        }
        let gpu = &gpu_feat[t * D..(t + 1) * D];
        eprintln!("  layer {:2}: rel-L2 {:.6}", il + 1, rel_l2(&cpu, gpu));
    }
    dec.destroy();
    dw.free(&g);
}