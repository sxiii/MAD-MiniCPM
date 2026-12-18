//! Needle retrieval at depth as a standing check (TODO NR6): a constant put into llama.cpp source at a
//! given depth, asked for by name after the code, the answer teacher-forced.
//!
//! Three prompts in the served form (131072 context, Q8_0 K/V, prefill on single f16 operands unless
//! `PF_F16` says otherwise; run it with `PF_MAX_TOK=2048` for the route's chunks): 16K tokens with the
//! needle at half depth, 64K with it at a tenth, 125K with it at nine tenths. Thinking off, so the
//! first token after the prompt is the answer's.
//!
//! What must hold is taken from NR3's traces (21 cases on the engine, 18 of them on llama.cpp's CPU
//! build as well): once the first digit is there, every later digit is the model's first choice and
//! the four together cost less than 0.003 nats, on both engines. The first digit is another matter:
//! the model sometimes prefers to open the answer with another token (first-token log-probability
//! down to −3.2 here and −5.1 in llama.cpp, the digit ranked second to fourth) although it has read
//! the needle. So the test asks for the later digits — first choice each, their sum above [`FLOOR`]
//! — and for the first digit among the [`FIRST_RANKS`] best; a needle that was not read gives digits
//! at about −2.3 each.
//!
//! An occasional check, not a gate (TODO NR6): about a minute on the free card.
//!
//! `cargo test -p engine --release --test needle -- --ignored --nocapture`

use engine::decode::{Decoder, PrefillFormat, pf_max, set_prefill_format};
use engine::sample::SampleParams;
use engine::weights::load;
use gpu::Gpu;

const CTX: u32 = 131072;
/// Lowest sum of the log-probabilities of the digits after the first.
const FLOOR: f64 = -0.5;
/// The first digit must be among this many best tokens.
const FIRST_RANKS: usize = 8;
/// (prompt tokens, about; share of the haystack's lines in front of the needle; name; value)
const CASES: [(usize, f64, &str, &str); 3] = [
    (16_000, 0.5, "kHeronRetryBudget", "48213"),
    (64_000, 0.1, "kFjordRetryBudget", "73906"),
    (125_000, 0.9, "kOchreRetryBudget", "26754"),
];
/// Characters per token of `long250k.txt` (858,257 characters, 249,978 tokens).
const CHARS_PER_TOKEN: f64 = 858_257.0 / 249_978.0;

/// The user message: llama.cpp source cut at a line to about `size` tokens, the needle in it.
fn message(body: &str, size: usize, at: f64, name: &str, value: &str) -> String {
    assert!(!body.contains(value), "{value} occurs in the haystack");
    let budget = (size as f64 * CHARS_PER_TOKEN) as usize - 1600;
    let (mut kept, mut used) = (Vec::new(), 0);
    for line in body.split_inclusive('\n') {
        if used + line.len() > budget {
            break;
        }
        used += line.len();
        kept.push(line);
    }
    let row = (at * kept.len() as f64) as usize;
    format!(
        "Below are C++ source files from llama.cpp in one code block. Read the files, then answer the \
         question after the code block.\n\n```cpp\n{}static const int {name} = {value};\n{}```\n\n\
         Question: with what value is the constant `{name}` defined in the code above? Answer with the \
         number only.",
        kept[..row].concat(),
        kept[row..].concat()
    )
}

#[test]
#[ignore = "needs the model and the free card"]
fn needle_logprob() {
    if std::env::var("PF_F16").is_err() {
        set_prefill_format(PrefillFormat::F16);
    }
    let w = model::Weights::open(gguf::locate::model_path()).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let tpl = template::ChatTemplate::from_gguf(&w.model).unwrap();
    let text = std::fs::read_to_string(gguf::locate::prompt_path("long250k")).unwrap();
    let body = text.split_once("```cpp\n").unwrap().1;
    let body = &body[..body.rfind("```").unwrap()];

    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &w.model, 1 << 30).unwrap();
    let mut dec = Decoder::with_kv(
        &g,
        &dw,
        CTX,
        w.cfg.rms_eps,
        w.cfg.rope_freq_base as f32,
        false,
        true,
    )
    .unwrap();
    dec.prefill_alloc().unwrap();
    let greedy = SampleParams::greedy();
    let mut failed = Vec::new();
    for (size, at, name, value) in CASES {
        let msg =
            serde_json::json!([{"role": "user", "content": message(body, size, at, name, value)}]);
        let prompt = tpl
            .render(
                &template::normalize_messages(&msg),
                None,
                Some(template::Effort::Off),
                true,
            )
            .unwrap();
        let mut ids = tok.encode(&prompt, true);
        let np = ids.len();
        let forced = tok.encode(value, false);
        ids.extend(&forced);
        assert!(ids.len() < CTX as usize, "{np} tokens");
        let rows = model::ple::rows_for_sequence(&w.cfg, &ids);
        let ples = |p: usize, n: usize| -> Vec<f32> {
            rows[p..p + n]
                .iter()
                .flat_map(|r| model::ple::embedding(&w, r))
                .collect()
        };
        dec.reset().unwrap();
        let mut pos = 0usize;
        while pos < np - 1 {
            let n = (np - 1 - pos).min(pf_max() as usize);
            dec.prefill(&ids[pos..pos + n], pos as u32, &ples(pos, n), false)
                .unwrap();
            pos += n;
        }
        let (mut first, mut sum, mut ranks) = (0.0f64, 0.0f64, Vec::new());
        for &want in &forced {
            dec.step(ids[pos], pos as u32, &ples(pos, 1), &greedy)
                .unwrap();
            let logits = dec.logits().unwrap();
            let m = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
            let z: f64 = logits.iter().map(|&l| (l as f64 - m).exp()).sum();
            let l = logits[want as usize];
            let lp = l as f64 - m - z.ln();
            if ranks.is_empty() {
                first = lp;
            } else {
                sum += lp;
            }
            ranks.push(logits.iter().filter(|&&x| x > l).count());
            pos += 1;
        }
        println!(
            "{name} = {value} at {at} of {np} tokens: first digit {first:.3}, the others {sum:.4}, ranks {ranks:?}"
        );
        if sum < FLOOR || ranks[0] >= FIRST_RANKS || ranks[1..].iter().any(|&r| r != 0) {
            failed.push(name);
        }
    }
    assert!(failed.is_empty(), "needles not read: {failed:?}");
}
