//! MiniCPM decode throughput on card.
//! `cargo test -p engine --release --test minicpm_bench -- --ignored --nocapture`
//!
//! Warm-up: the prompt tokens plus 8 greedy steps. Measured: 128 greedy steps.
//! Reports tok/s and the decoded text for a sanity eyeball.

use engine::minicpm::MiniCpmDecoder;
use engine::sample::SampleParams;
use engine::weights::load;
use gpu::Gpu;
use std::time::Instant;

fn model_path() -> Option<std::path::PathBuf> {
    if let Ok(p) = std::env::var("MINICPM_GGUF") {
        return Some(std::path::PathBuf::from(p));
    }
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let p = root.join("MiniCPM-V-4_7-35B-A3B-IQ4_XS.gguf");
    p.exists().then_some(p)
}

#[test]
#[ignore = "needs the GPU"]
fn minicpm_bench() {
    let Some(path) = model_path() else {
        eprintln!("skip: MiniCPM GGUF not found");
        return;
    };
    let model = gguf::Model::open(&path).unwrap();
    let cfg = model::Config::from_gguf(&model).unwrap();
    assert!(cfg.minicpm, "not a qwen35moe model");
    let tok = tokenizer::Tokenizer::from_gguf(&model).unwrap();
    let ids = tok.encode("The capital of France is", false);

    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &model, 1 << 30).unwrap();
    let mut dec = MiniCpmDecoder::new(
        &g, &dw, &model, 4096, cfg.rms_eps, cfg.rope_freq_base as f32, false, 1,
    )
    .unwrap();
    dec.reset().unwrap();

    let prm = SampleParams::greedy();
    // warm-up: prompt + a few greedy steps (state must advance either way)
    let mut out = dec.step(ids[0], 0, &prm).unwrap();
    for (i, &id) in ids.iter().enumerate().skip(1) {
        out = dec.step(id, i as u32, &prm).unwrap();
    }
    let mut gen_ids = vec![out.token];
    let mut pos = ids.len() as u32;
    for _ in 0..8 {
        out = dec.step(*gen_ids.last().unwrap(), pos, &prm).unwrap();
        gen_ids.push(out.token);
        pos += 1;
    }

    // measured: 128 greedy steps
    const N: u32 = 128;
    let t0 = Instant::now();
    let mut steps = 0u32;
    for _ in 0..N {
        out = dec.step(*gen_ids.last().unwrap(), pos, &prm).unwrap();
        if out.token == cfg.eos || out.token == cfg.pad {
            break;
        }
        gen_ids.push(out.token);
        pos += 1;
        steps += 1;
    }
    let dt = t0.elapsed().as_secs_f64();
    let tps = steps as f64 / dt;
    eprintln!("bench: {} steps in {:.3} s → {:.1} tok/s (ctx {})", steps, dt, tps, pos);

    // per-step histogram via a second short run with timing is future work; text for eyeball
    let text = tok.decode(&gen_ids);
    eprintln!("text: {:?}", String::from_utf8_lossy(&text));

    dec.destroy();
    dw.free(&g);
}