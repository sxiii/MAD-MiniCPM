//! Phase 3.9: one batch = token by token = chunked, on the same 40-token prompt. Exercises the GDN state and
//! conv windows, the PLE predecessor lookup and conv history, the KV cache and indexer block pooling across
//! chunk boundaries (chunk sizes 1, 3, 5, 16 cut blocks of 4 and conv windows at every offset).
//! The per-token math does not depend on the chunking (same dot products in the same order), so the results
//! must be bit-identical.
use reference::{Logits, Opts, Reference, State, Trace, dump};

#[test]
fn batch_equals_incremental_and_chunked() {
    let mp = gguf::locate::model_path();
    if !mp.exists() {
        return eprintln!("model absent, skipped");
    }
    let w = model::Weights::open(&mp).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    // contains an EOS (PLE window reset) in the middle
    let ids = tok.encode(
        "Rust ownership: every value has one owner.<|endoftext|>When the owner goes out of scope, the \
         value is dropped; borrowing lets code use a value without taking it.",
        true,
    );
    assert!(ids.len() >= 32, "{} tokens", ids.len());
    let v = w.cfg.vocab;
    let r = Reference::new(&w, Opts::default());
    let run = |chunk: usize| -> (Vec<f32>, Vec<f32>) {
        let mut st = State::new(&w);
        let mut logits = Vec::new();
        let mut h = Vec::new();
        for c in ids.chunks(chunk) {
            let o = r.forward(&mut st, c, Logits::All, &mut Trace::off());
            logits.extend(o.logits);
            h.extend(o.h_nextn);
        }
        (logits, h)
    };
    let (base, base_h) = run(ids.len());
    assert_eq!(base.len(), ids.len() * v);
    for chunk in [1, 3, 5, 16] {
        let (l, h) = run(chunk);
        let dl = dump::diff(&l, &base);
        let dh = dump::diff(&h, &base_h);
        let worst_kl = l
            .chunks(v)
            .zip(base.chunks(v))
            .map(|(a, b)| dump::kl_logits(a, b))
            .fold(0f64, f64::max);
        eprintln!(
            "chunk {chunk:2}: logits {dl}; h_nextn rel_l2 {:.1e}; worst KL {worst_kl:.1e}",
            dh.rel_l2
        );
        assert!(l == base && h == base_h, "chunk {chunk} not bit-identical");
    }
}
