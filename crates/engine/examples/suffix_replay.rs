//! TODO C1: offline replay of a suffix drafter on real coding-agent sessions (no GPU, no engine change).
//!
//!   cargo run -p engine --release --example suffix_replay -- [DIR …]   (default ~/.qwen/projects)
//!
//! Reads Qwen Code chat logs (`<project>/chats/*.jsonl`), rebuilds every session as one token stream in
//! the model's chat format (user text, tool results as `<tool_response>`, assistant turns as thinking +
//! `</think>` + content + XML tool calls + `<|im_end|>`), tokenized with the model's tokenizer. The
//! assistant turns are the produced positions; everything before a position is what a request-local
//! index would hold (the history is re-sent with every request, so the whole session so far).
//!
//! At every produced position p: the longest k ∈ 3..=8 whose last k tokens before p occurred earlier
//! (most recent occurrence), its continuation as the proposal, and how many proposed tokens equal the
//! real ones. Then a round simulation: a round at p with a proposal verifies up to N drafts and commits
//! the accepted prefix + 1 (the bonus sample); without one it is left to MTP (counted apart). Only
//! aggregate numbers are printed; nothing of the text.

use engine::spec::suffix::{KMIN, SuffixIndex};
use serde_json::Value;
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Context,
    Think,
    Content,
    Call,
}

struct Stream {
    toks: Vec<u32>,
    kind: Vec<Kind>,
}

impl Stream {
    /// Ends an open assistant turn: its `<|im_end|>` is produced, the newline is template.
    fn close(&mut self, tok: &tokenizer::Tokenizer) {
        if matches!(
            self.kind.last(),
            Some(Kind::Think | Kind::Content | Kind::Call)
        ) {
            self.push(tok, "<|im_end|>", Kind::Content);
            self.push(tok, "\n", Kind::Context);
        }
    }

    fn push(&mut self, tok: &tokenizer::Tokenizer, text: &str, k: Kind) {
        let t = tok.encode(text, true);
        self.kind.extend(std::iter::repeat_n(k, t.len()));
        self.toks.extend(t);
    }
}

fn arg_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        o => o.to_string(),
    }
}

/// Sessions of one chat log, in file order, each as a token stream.
fn sessions(tok: &tokenizer::Tokenizer, path: &Path) -> Vec<Stream> {
    let mut by: Vec<(String, Stream)> = Vec::new();
    for l in std::fs::read_to_string(path).unwrap_or_default().lines() {
        let Ok(d) = serde_json::from_str::<Value>(l) else {
            continue;
        };
        let ty = d["type"].as_str().unwrap_or("");
        if !matches!(ty, "user" | "assistant" | "tool_result") {
            continue;
        }
        let sid = d["sessionId"].as_str().unwrap_or("").to_string();
        let i = match by.iter().position(|e| e.0 == sid) {
            Some(i) => i,
            None => {
                by.push((
                    sid,
                    Stream {
                        toks: Vec::new(),
                        kind: Vec::new(),
                    },
                ));
                by.len() - 1
            }
        };
        let s = &mut by[i].1;
        if ty != "assistant" {
            s.close(tok);
        }
        let parts = d["message"]["parts"]
            .as_array()
            .cloned()
            .unwrap_or_default();
        match ty {
            "user" => {
                let text: String = parts.iter().filter_map(|p| p["text"].as_str()).collect();
                s.push(
                    tok,
                    &format!("<|im_start|>user\n{text}<|im_end|>\n"),
                    Kind::Context,
                );
            }
            "tool_result" => {
                for p in &parts {
                    let out = arg_text(&p["functionResponse"]["response"]["output"]);
                    s.push(
                        tok,
                        &format!(
                            "<|im_start|>user\n<tool_response>\n{out}\n</tool_response><|im_end|>\n"
                        ),
                        Kind::Context,
                    );
                }
            }
            _ => {
                // one record = one part of an assistant turn; a turn opens with its first record
                let opening = !matches!(
                    s.kind.last(),
                    Some(Kind::Think | Kind::Content | Kind::Call)
                );
                if opening {
                    s.push(tok, "<|im_start|>assistant\n<think>\n", Kind::Context);
                }
                for p in &parts {
                    if let Some(f) = p.get("functionCall") {
                        let mut c = format!(
                            "<tool_call>\n<function={}>\n",
                            f["name"].as_str().unwrap_or("")
                        );
                        if let Some(a) = f["args"].as_object() {
                            for (k, v) in a {
                                c += &format!("<parameter={k}>\n{}\n</parameter>\n", arg_text(v));
                            }
                        }
                        c += "</function>\n</tool_call>";
                        s.push(tok, &c, Kind::Call);
                    } else if let Some(t) = p["text"].as_str() {
                        if p["thought"].as_bool() == Some(true) {
                            s.push(tok, t, Kind::Think);
                        } else {
                            s.push(tok, &format!("\n</think>\n\n{t}"), Kind::Content);
                        }
                    }
                }
            }
        }
    }
    by.into_iter()
        .map(|mut e| {
            e.1.close(tok);
            e.1
        })
        .collect()
}

/// Per produced position: (kind, match length k or 0, accepted prefix of its proposal, at most 16).
fn replay(s: &Stream) -> Vec<(Kind, usize, usize)> {
    let t = &s.toks;
    let mut ix = SuffixIndex::default();
    ix.feed(&t[..1.min(t.len())]);
    let mut out = Vec::new();
    for p in 1..t.len() {
        if s.kind[p] == Kind::Context {
            out.push((Kind::Context, 0, 0));
        } else {
            let (k, acc) = match ix.propose(16) {
                Some(pr) => {
                    let acc = pr
                        .tokens
                        .iter()
                        .zip(&t[p..])
                        .zip(&s.kind[p..])
                        .take_while(|((a, b), kd)| a == b && **kd != Kind::Context)
                        .count();
                    (pr.k, acc)
                }
                None => (0, 0),
            };
            out.push((s.kind[p], k, acc));
        }
        ix.feed(&t[p..=p]);
    }
    out
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let dirs: Vec<PathBuf> = if a.is_empty() {
        vec![PathBuf::from(std::env::var_os("HOME").unwrap_or_default()).join(".qwen/projects")]
    } else {
        a.iter().map(PathBuf::from).collect()
    };
    let w = model::Weights::open(benchrun::default_model()).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let mut files: Vec<PathBuf> = Vec::new();
    for d in &dirs {
        for p in std::fs::read_dir(d).into_iter().flatten().flatten() {
            for c in std::fs::read_dir(p.path().join("chats"))
                .into_iter()
                .flatten()
                .flatten()
            {
                if c.path().extension().is_some_and(|e| e == "jsonl") {
                    files.push(c.path());
                }
            }
        }
    }
    files.sort();
    let mut all: Vec<Vec<(Kind, usize, usize)>> = Vec::new();
    let (mut n_sess, mut n_ctx) = (0, 0usize);
    for f in &files {
        for s in sessions(&tok, f) {
            if s.kind.iter().any(|&k| k != Kind::Context) {
                n_sess += 1;
                n_ctx += s.kind.iter().filter(|&&k| k == Kind::Context).count();
                all.push(replay(&s));
            }
        }
    }
    let produced: Vec<(Kind, usize, usize)> = all
        .iter()
        .flatten()
        .copied()
        .filter(|e| e.0 != Kind::Context)
        .collect();
    println!(
        "# C1 suffix replay: {} logs, {n_sess} sessions with answers, {} produced tokens, {n_ctx} context tokens",
        files.len(),
        produced.len()
    );
    let kinds = [
        (Kind::Think, "thinking"),
        (Kind::Content, "answer"),
        (Kind::Call, "tool calls"),
    ];
    println!(
        "\nper produced position: share with a match of ≥ k earlier tokens; mean accepted tokens of its proposal (cap 3 / 16)"
    );
    for (kind, name) in
        std::iter::once((None, "all")).chain(kinds.iter().map(|&(k, n)| (Some(k), n)))
    {
        let v: Vec<_> = produced
            .iter()
            .filter(|e| kind.is_none_or(|k| e.0 == k))
            .collect();
        if v.is_empty() {
            continue;
        }
        let mut line = format!("  {name:<10} {:>7} tok |", v.len());
        for k in [KMIN, 4, 5, 6, 8] {
            let m: Vec<_> = v.iter().filter(|e| e.1 >= k).collect();
            let a3 = m.iter().map(|e| e.2.min(3)).sum::<usize>() as f64 / m.len().max(1) as f64;
            let a16 = m.iter().map(|e| e.2).sum::<usize>() as f64 / m.len().max(1) as f64;
            line += &format!(
                " k≥{k}: {:4.1} % acc {a3:.2}/{a16:.2} |",
                100.0 * m.len() as f64 / v.len() as f64
            );
        }
        println!("{line}");
    }
    println!(
        "\nper session (largest first): produced tokens, tool-call share, share with k ≥ 5, accepted (cap 3) there"
    );
    let mut per: Vec<(usize, f64, f64, f64)> = all
        .iter()
        .map(|v| {
            let p: Vec<_> = v.iter().filter(|e| e.0 != Kind::Context).collect();
            let calls = p.iter().filter(|e| e.0 == Kind::Call).count();
            let m: Vec<_> = p.iter().filter(|e| e.1 >= 5).collect();
            let acc = m.iter().map(|e| e.2.min(3)).sum::<usize>() as f64 / m.len().max(1) as f64;
            let n = p.len().max(1) as f64;
            (p.len(), calls as f64 / n, m.len() as f64 / n, acc)
        })
        .collect();
    per.sort_by_key(|e| std::cmp::Reverse(e.0));
    for (n, c, h, a) in &per {
        println!(
            "  {n:>7} tok  calls {:4.1} %  k≥5 {:4.1} %  acc {a:.2}",
            100.0 * c,
            100.0 * h
        );
    }
    // TODO C4: what a 3-draft suffix round commits, by region and exact match length
    println!(
        "\ncommitted tokens of a 3-draft suffix round (accepted + 1) by region and exact match length k (positions)"
    );
    for (kind, name) in kinds {
        let mut line = format!("  {name:<10}");
        for k in KMIN..=8 {
            let v: Vec<_> = produced
                .iter()
                .filter(|e| e.0 == kind && e.1 == k)
                .collect();
            let c = v.iter().map(|e| e.2.min(3) + 1).sum::<usize>() as f64 / v.len().max(1) as f64;
            line += &format!(" k={k}: {c:.2} ({:>5})", v.len());
        }
        println!("{line}");
    }
    // TODO C5: rounds under C4's region rule (thinking never, answer k ≥ 8, tool call k ≥ 6) at wider caps
    println!(
        "\nC4 rule (answer k ≥ 8, tool call k ≥ 6), suffix rounds by draft cap N: tokens per round, share of produced tokens"
    );
    // n_wide = the cap for tool-call positions with k ≥ 8 (the most reliable proposals), n elsewhere
    for (n, n_wide) in [
        (3usize, 3usize),
        (4, 4),
        (5, 5),
        (7, 7),
        (11, 11),
        (15, 15),
        (3, 7),
        (3, 11),
        (3, 15),
    ] {
        let (mut rounds, mut toks, mut total) = (0usize, 0usize, 0usize);
        let (mut wide_r, mut wide_t) = (0usize, 0usize);
        for s in &all {
            let mut p = 0;
            while p < s.len() {
                let (kind, k, acc) = s[p];
                let kmin = match kind {
                    Kind::Context => {
                        p += 1;
                        continue;
                    }
                    Kind::Think => usize::MAX,
                    Kind::Content => 8,
                    Kind::Call => 6,
                };
                total += 1;
                if k >= kmin {
                    let end = (p..s.len())
                        .take_while(|&i| s[i].0 != Kind::Context)
                        .count();
                    let wide = kind == Kind::Call && k >= 8;
                    let c = (acc.min(if wide { n_wide } else { n }) + 1).min(end);
                    if wide {
                        wide_r += 1;
                        wide_t += c;
                    }
                    rounds += 1;
                    toks += c;
                    total += c - 1;
                    p += c;
                } else {
                    p += 1;
                }
            }
        }
        println!(
            "  N {n:>2} (tool call k ≥ 8: {n_wide:>2}): {rounds:>6} rounds, {:.2} tokens each, {:4.1} % of produced tokens; k ≥ 8 call rounds {wide_r}, {:.2} tokens each",
            toks as f64 / rounds.max(1) as f64,
            100.0 * toks as f64 / total.max(1) as f64,
            wide_t as f64 / wide_r.max(1) as f64
        );
    }
    println!(
        "\nround simulation: a proposal with match ≥ kmin is verified (N drafts, commit accepted + 1); other positions go to MTP"
    );
    for n in [3usize, 8, 16] {
        for kmin in [KMIN, 5, 8] {
            let (mut rounds, mut tok_s, mut zero, mut covered, mut total) =
                (0usize, 0usize, 0usize, 0usize, 0usize);
            for s in &all {
                let mut p = 0;
                while p < s.len() {
                    if s[p].0 == Kind::Context {
                        p += 1;
                        continue;
                    }
                    total += 1;
                    if s[p].1 >= kmin {
                        let acc = s[p].2.min(n);
                        // the round commits acc + 1 tokens, never beyond the answer
                        let end = (p..s.len())
                            .take_while(|&i| s[i].0 != Kind::Context)
                            .count();
                        let c = (acc + 1).min(end);
                        rounds += 1;
                        tok_s += c;
                        zero += (acc == 0) as usize;
                        covered += c;
                        total += c - 1;
                        p += c;
                    } else {
                        p += 1;
                    }
                }
            }
            println!(
                "  N {n:>2}, k ≥ {kmin}: {rounds:>6} suffix rounds, {:.2} tokens each, {:4.1} % with nothing accepted; {:4.1} % of produced tokens committed by them",
                tok_s as f64 / rounds.max(1) as f64,
                100.0 * zero as f64 / rounds.max(1) as f64,
                100.0 * covered as f64 / total.max(1) as f64
            );
        }
    }
}
