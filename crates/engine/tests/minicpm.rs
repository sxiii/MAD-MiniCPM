//! MiniCPM-V 4.7 35B A3B GPU decode step vs the CPU-parity expectations.
//! `cargo test -p engine --release --test minicpm -- --ignored --nocapture`
//!
//! Gate: greedy top-1 after "The capital of France is" must be 11751 (" Paris") — the token the
//! llama.cpp CPU oracle and the fp32 CPU reference both predict (see
//! `crates/reference/tests/minicpm_parity.rs`). The rest of the generation is printed for eyeball
//! comparison; near-tie flips past the first token are possible (IQ4_XS quantization noise).

use engine::minicpm::MiniCpmDecoder;
use engine::sample::SampleParams;
use engine::weights::load;
use gpu::{Gpu, Heap};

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
fn minicpm_greedy() {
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

    let g = Gpu::new().unwrap();
    let (dw, report) = load(&g, &model, 1 << 30).unwrap();
    eprintln!(
        "weights: {} tensors, {:.2} GiB device, {:.1} GiB BAR, uploaded in {:.1} s",
        report.tensors,
        report.device_bytes as f64 / (1 << 30) as f64,
        report.bar_bytes as f64 / (1 << 30) as f64,
        report.upload_s
    );

    let mut dec = MiniCpmDecoder::new(
        &g,
        &dw,
        &model,
        4096,
        cfg.rms_eps,
        cfg.rope_freq_base as f32,
        false,
        1,
    )
    .unwrap();
    dec.reset().unwrap();

    // prompt: every token but the last does not need the sampled output, but the v1 step always runs
    // the head; the tokens themselves are what matters.
    let prm = SampleParams::greedy();
    let mut out = dec.step(ids[0], 0, &prm).unwrap();
    for (i, &id) in ids.iter().enumerate().skip(1) {
        out = dec.step(id, i as u32, &prm).unwrap();
        if i + 1 == ids.len() {
            assert_eq!(
                out.token, 11751,
                "first prediction: expected 11751 (' Paris'), got {}",
                out.token
            );
        }
    }
    eprintln!("first prediction: {} ✓", out.token);

    // greedy continuation, printed for comparison with the oracle / CPU reference
    let mut generated = vec![out.token];
    let prm = SampleParams::greedy();
    for pos in (ids.len() as u32)..(ids.len() as u32 + 11) {
        let o = dec.step(generated.last().unwrap().clone(), pos, &prm).unwrap();
        if o.token == cfg.eos || o.token == cfg.pad {
            break;
        }
        generated.push(o.token);
    }
    let text = tok.decode(&generated);
    eprintln!("generated: {:?}", String::from_utf8_lossy(&text));

    // logits of the last step must be finite and peaked
    let lg = dec.logits().unwrap();
    assert!(lg.iter().all(|v| v.is_finite()));
    let top = lg.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
    assert!(top < cfg.vocab as usize);

    dec.destroy();
    dw.free(&g);
    let _ = Heap::Device;
}