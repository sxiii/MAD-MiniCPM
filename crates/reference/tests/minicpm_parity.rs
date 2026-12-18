//! Logit-level parity gate vs the llama.cpp CPU oracle (IQ4_XS, n_gpu_layers=0).
//!
//! The oracle (`/tmp/minicpm-oracle/oracle.cpp`, built against the prebuilt libllama in
//! ~/ai-models/llama.cpp/build/bin) recorded these top-5 (id, logit) values for three probe
//! prompts. Findings from the parity bisection (2026-12-17):
//!
//!   * Tokenizer: exact match (ids + pieces).
//!   * Logit vectors: same top-k ordering, |Δlogit| <= ~0.25 across 5/8/17-token prompts.
//!   * Greedy top-1 can flip on near-ties (e.g. 'The' 15.633 vs 'Paris' 15.604 at the
//!     8-token probe) because the oracle runs quantized IQ4_XS matmuls while this reference
//!     dequantizes to fp32. That is expected noise, NOT a state bug: the delta-rule head
//!     mapping (v-head j -> k-head j % H_k), decay/update/output ordering, scalar per-head
//!     gate, l2-norm (rms(eps/n)/sqrt(n)), silu z-gate and MoE renorm clamp were all
//!     verified line-by-line against ggml_compute_forward_gated_delta_net_one_chunk,
//!     qwen35moe.cpp and models.h.
//!
//! Gate: the oracle's top-1 must appear in our top-2, and our logits for the oracle's
//! top-5 ids must stay within 0.5 of the recorded values. CPU-only; skipped when the file
//! is absent.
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

/// Recorded oracle output: (prompt, oracle top-5 as (id, logit)).
const PROBES: &[(&str, &[(u32, f32)])] = &[
    (
        "The capital of France is",
        &[(11751, 17.944), (264, 16.480), (799, 15.767), (279, 15.388), (524, 14.353)],
    ),
    (
        "The capital of France is Paris.\n",
        &[(57590, 15.637), (760, 15.523), (2064, 14.051), (40, 13.813), (1919, 13.453)],
    ),
    (
        "The capital of France is Paris.\nParis is a city in northern France on the",
        &[(14367, 24.033), (10629, 20.663), (181474, 18.784), (500, 13.848), (198, 13.760)],
    ),
];

#[test]
#[ignore] // ~60-90 s on CPU for all three probes
fn golden_logit_parity() {
    let Some(path) = model_path() else {
        eprintln!("skip: MiniCPM GGUF not found");
        return;
    };
    let w = MiniWeights::open(&path).expect("load weights");
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).expect("tokenizer");
    let r = MiniRef::new(&w);

    for (prompt, oracle_top5) in PROBES {
        let ids = tok.encode(prompt, false);
        let mut st = MiniState::new(&w);
        let mut logits = Vec::new();
        for &id in &ids {
            logits = r.step(&mut st, id);
        }

        // (a) our logits for the oracle's top-5 ids must be close to the recorded values
        for &(id, olog) in *oracle_top5 {
            let mine = logits[id as usize];
            let d = (mine - olog).abs();
            eprintln!("  probe {prompt:?}: token {id} oracle {olog:.3} ours {mine:.3} Δ {d:.3}");
            assert!(d < 0.5, "logit drift too large for token {id}: {mine} vs {olog}");
        }

        // (b) the oracle's top-1 must survive in our top-2 (near-tie flips allowed)
        let oracle_top1 = oracle_top5[0].0 as usize;
        let mut idx: Vec<usize> = (0..logits.len()).collect();
        idx.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
        let our_rank = idx.iter().position(|&i| i == oracle_top1).unwrap();
        eprintln!("  probe {prompt:?}: oracle top-1 {oracle_top1} at our rank {}", our_rank + 1);
        assert!(
            our_rank < 2,
            "oracle top-1 {oracle_top1} fell to rank {} in our distribution",
            our_rank + 1
        );
    }
}