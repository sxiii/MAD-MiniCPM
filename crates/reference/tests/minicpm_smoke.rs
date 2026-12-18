//! Smoke test for the qwen35moe CPU reference: one forward step on the real MiniCPM-V 4.7
//! 35B A3B GGUF, then (behind `--ignored`/`cargo test --release -- --ignored`) a short greedy
//! generation to eyeball coherence. CPU-only; skipped when the file is absent.
use model::minicpm::MiniWeights;
use reference::minicpm::{MiniRef, MiniState};

fn model_path() -> Option<std::path::PathBuf> {
    if let Ok(p) = std::env::var("MINICPM_GGUF") {
        return Some(std::path::PathBuf::from(p));
    }
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let p = root.join("MiniCPM-V-4_7-35B-A3B-IQ4_XS.gguf");
    p.exists().then_some(p)
}

fn setup() -> Option<(MiniWeights, tokenizer::Tokenizer)> {
    let path = model_path()?;
    let w = MiniWeights::open(&path).expect("load weights");
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).expect("tokenizer");
    Some((w, tok))
}

#[test]
fn one_step_finite_logits() {
    let Some((w, tok)) = setup() else {
        eprintln!("skip: MiniCPM GGUF not found");
        return;
    };
    let ids = tok.encode("The capital of France is", false);
    assert!(!ids.is_empty());
    let r = MiniRef::new(&w);
    let mut st = MiniState::new(&w);
    for (i, &id) in ids.iter().enumerate() {
        let logits = r.step(&mut st, id);
        assert_eq!(logits.len(), w.cfg.vocab);
        if i == ids.len() - 1 {
            assert!(logits.iter().all(|v| v.is_finite()), "non-finite logits");
            let top = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i)
                .unwrap();
            eprintln!("greedy next after prompt: {top:?} {:?}", String::from_utf8_lossy(&tok.decode(&[top as u32])));
            assert!(top as u32 != w.cfg.pad && top as u32 != w.cfg.eos);
        }
    }
    assert_eq!(st.n_past(), ids.len());
}

#[test]
#[ignore] // ~30-60 s on CPU: greedy generation, print for eyeball check
fn greedy_generation() {
    let Some((w, tok)) = setup() else {
        eprintln!("skip: MiniCPM GGUF not found");
        return;
    };
    let prompt = "The capital of France is";
    let mut ids = tok.encode(prompt, false);
    let r = MiniRef::new(&w);
    let mut st = MiniState::new(&w);
    let mut logits = Vec::new();
    for &id in &ids {
        logits = r.step(&mut st, id);
    }
    let mut generated = Vec::new();
    for _ in 0..12 {
        let next = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as u32)
            .unwrap();
        if next == w.cfg.eos {
            break;
        }
        ids.push(next);
        generated.push(next);
        logits = r.step(&mut st, next);
    }
    eprintln!("prompt: {prompt:?}\ngenerated: {:?}", String::from_utf8_lossy(&tok.decode(&generated)));
    assert!(!generated.is_empty(), "no tokens generated");
    assert!(generated.iter().all(|&t| (t as usize) < w.cfg.vocab));
}