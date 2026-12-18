//! The gathered PLE embedding (`ple_embd` in llama.cpp) for a 13-token prompt must match llama-debug's dump
//! (printed corner values to 4 decimals and the full-tensor sum). Skipped if the reference is absent.
use std::process::Command;

#[test]
fn ple_embd_matches_llama_debug() {
    let bin = gguf::locate::reference_build().join("bin/llama-debug");
    let mp = gguf::locate::model_path();
    if !bin.exists() || !mp.exists() {
        return eprintln!("reference absent, skipped");
    }
    let prompt = "Hi there<|endoftext|>A B C D, and then the quick brown fox";
    let out = Command::new(&bin)
        .arg("-m")
        .arg(&mp)
        .args([
            "-ngl",
            "0",
            "-t",
            "16",
            "-c",
            "512",
            "--tensor-filter",
            "^ple_embd$",
            "-p",
            prompt,
        ])
        .output()
        .unwrap();
    let text =
        String::from_utf8_lossy(&out.stdout).to_string() + &String::from_utf8_lossy(&out.stderr);
    // take the last ple_embd dump (the real prompt; the first is a warm-up graph)
    let start = text.rfind("ple_embd = ").expect("no ple_embd dump");
    let block = &text[start..];
    let sum: f64 = block
        .lines()
        .find_map(|l| l.trim().strip_prefix("sum = "))
        .unwrap()
        .parse()
        .unwrap();
    let rows: Vec<Vec<f64>> = block
        .lines()
        .take_while(|l| !l.trim().starts_with("sum ="))
        .filter(|l| l.trim().starts_with('[') && l.contains("..."))
        .map(|l| {
            l.replace(['[', ']'], "")
                .split(',')
                .filter_map(|x| x.trim().parse::<f64>().ok())
                .collect()
        })
        .collect();

    let w = model::Weights::open(&mp).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let ids = tok.encode(prompt, false); // llama-debug does not parse specials in -p
    let n = ids.len();
    let all = model::ple::rows_for_sequence(&w.cfg, &ids);
    let embs: Vec<Vec<f32>> = all.iter().map(|r| model::ple::embedding(&w, r)).collect();
    let our_sum: f64 = embs.iter().flatten().map(|&v| v as f64).sum();
    eprintln!("{n} tokens, sum ours {our_sum:.6} ref {sum:.6}");
    assert!((our_sum - sum).abs() < 1e-3, "sum differs");
    // printed rows: first 3 and last 3 tokens, each with first 3 and last 3 values
    let toks: Vec<usize> = (0..3).chain(n - 3..n).collect();
    assert_eq!(rows.len(), 6);
    for (r, &t) in rows.iter().zip(&toks) {
        let vals: Vec<f32> = embs[t][..3]
            .iter()
            .chain(&embs[t][2045..])
            .copied()
            .collect();
        for (a, b) in vals.iter().zip(r) {
            assert!((*a as f64 - b).abs() < 6e-5, "token {t}: ours {a} ref {b}");
        }
    }
}
