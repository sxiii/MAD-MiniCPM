//! CPU probe for the phase-7 echo: what does the fp32 reference predict after the prompt the
//! server renders for a chat message under the GGUF chat template (effort None → thinking on)?
//!
//! The server's text chat echoed 'The capital of France is' instead of answering ' Paris'. This
//! probe answers whether that is the model's real distribution for the templated prompt (it is —
//! top-1 'The' by a 16-logit margin) or a worker bug. It also probes the interrogative form and a
//! neutral prompt, and prints the greedy continuations.
//!
//! `cargo test -p reference --release --test minicpm_template_probe -- --ignored --nocapture`

use model::minicpm::MiniWeights;
use reference::minicpm::{MiniRef, MiniState};

/// ' Paris' + the echo pieces + the raw-prompt oracle's top-5 tail + 'Paris' + the suspect.
const WATCH: &[u32] = &[11751, 760, 6511, 314, 9338, 369, 264, 799, 279, 524, 15897, 57590];

fn model_path() -> std::path::PathBuf {
    if let Ok(p) = std::env::var("MINICPM_GGUF") {
        return std::path::PathBuf::from(p);
    }
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join("MiniCPM-V-4_7-35B-A3B-IQ4_XS.gguf")
}

/// The argmax after the llama-sampler chain the server runs: penalties per unique history token
/// (repeat 1.0 and freq 0.0 are no-ops, so only `present` bites), then top_k 20 / top_p 0.8 /
/// min_p 0 — none of which demote the argmax — then temp ≤ 0 takes it.
fn penalised_argmax(logits: &[f32], hist: &[u32], present: f32) -> u32 {
    let mut l = logits.to_vec();
    for &t in hist {
        l[t as usize] -= present;
    }
    l.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i as u32)
        .unwrap()
}

/// Greedy continuation: `seed` is the token the prompt's logits predict (already sampled, not yet
/// fed); it is fed here, then the argmax follows until a header token ends the turn or the
/// budget runs out. `st`/`r` must be in the post-prompt state.
fn greedy_cont(r: &MiniRef, st: &mut MiniState, seed: u32, n: usize) -> Vec<u32> {
    let mut generated = vec![seed];
    let mut l = r.step(st, seed);
    for _ in 0..n {
        let mut idx: Vec<usize> = (0..l.len()).collect();
        idx.sort_by(|&a, &b| l[b].total_cmp(&l[a]));
        let next = idx[0] as u32;
        if next == 248046 || next == 248069 {
            break; // a header token: the turn is over
        }
        generated.push(next);
        l = r.step(st, next);
    }
    generated
}

fn top(logits: &[f32], tok: &tokenizer::Tokenizer, n: usize, title: &str) -> Vec<u32> {
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    println!("{title}:");
    for &i in idx.iter().take(n) {
        let s = tok.decode(&[i as u32]);
        println!(
            "  {i:>6} {:>9.3}  {:?}",
            logits[i],
            String::from_utf8_lossy(&s)
        );
    }
    vec![idx[0] as u32]
}

#[test]
#[ignore] // ~20 s on CPU for the three prompts
fn template_prompt_probe() {
    let path = model_path();
    if !path.exists() {
        eprintln!("skip: MiniCPM GGUF not found");
        return;
    }
    let w = MiniWeights::open(&path).expect("load weights");
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).expect("tokenizer");
    let tpl = template::ChatTemplate::from_gguf(&w.model).expect("chat template");
    let r = MiniRef::new(&w);

    for (i, content) in [
        "The capital of France is",
        "What is the capital of France?",
        "How are you?",
        "What is 2+2?",
    ]
    .into_iter()
    .enumerate()
    {
        let msgs = template::normalize_messages(&serde_json::json!([
            {"role": "user", "content": content}
        ]));
        let prompt = tpl.render(&msgs, None, None, true).expect("render");
        // parse_special, as the server does (app.tok.encode(prompt, true))
        let ids = tok.encode(&prompt, true);
        eprintln!("[{i}] {content:?} -> {} tokens: {ids:?}", ids.len());

        let mut st = MiniState::new(&w);
        let mut logits = Vec::new();
        for &id in &ids {
            logits = r.step(&mut st, id);
        }
        let nan_n = logits.iter().filter(|v| v.is_nan()).count();
        eprintln!("  NaN logits: {nan_n}");
        let seed = top(&logits, &tok, 5, &format!("[{i}] top-5"))[0];
        if i == 0 {
            println!("watched tokens:");
            for &t in WATCH {
                let s = tok.decode(&[t]);
                println!(
                    "  {t:>6} {:>9.3}  {:?}",
                    logits[t as usize],
                    String::from_utf8_lossy(&s)
                );
            }
            // the worker's history at the first generated sample: the whole prompt
            let plain = penalised_argmax(&logits, &ids, 0.0);
            let card = penalised_argmax(&logits, &ids, 1.5);
            let dec = |t: u32| String::from_utf8_lossy(&tok.decode(&[t])).to_string();
            println!("  winner no penalty: {plain} ({})", dec(plain));
            println!("  winner PLAIN card (present 1.5): {card} ({})", dec(card));
        }
        let cont = greedy_cont(&r, &mut st, seed, 15);
        println!(
            "[{i}] greedy continuation: {:?} -> {:?}",
            cont,
            String::from_utf8_lossy(&tok.decode(&cont))
        );
    }
}