//! CPU probe for the phase-8 prefix cache (item 8): does the chat template keep the prefix
//! property across growing conversations? The bench's multiturn mode grows the user history one
//! message at a time; the cache hits when `template([u1..k])` is a token prefix of
//! `template([u1..k+1])` (the worker's `PrefixCache::plan` then finds a snapshot boundary inside
//! the new prompt's common prefix).
//!
//! `cargo test -p reference --release --test minicpm_cache_probe -- --ignored --nocapture`

use model::gguf::Model;

fn model_path() -> std::path::PathBuf {
    if let Ok(p) = std::env::var("MINICPM_GGUF") {
        return std::path::PathBuf::from(p);
    }
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join("MiniCPM-V-4_7-35B-A3B-IQ4_XS.gguf")
}

/// The rendered prompt string for `msgs` under the GGUF template.
fn render_str(tpl: &template::ChatTemplate, msgs: serde_json::Value, agp: bool) -> String {
    let msgs = template::normalize_messages(&msgs);
    tpl.render(&msgs, None, None, agp).expect("render")
}

/// The token ids of the rendered prompt (parse_special, as the server does).
fn render_ids(tok: &tokenizer::Tokenizer, tpl: &template::ChatTemplate, msgs: serde_json::Value, agp: bool) -> Vec<u32> {
    let s = render_str(tpl, msgs, agp);
    tok.encode(&s, true)
}

/// The length of the common token prefix.
fn lcp(a: &[u32], b: &[u32]) -> usize {
    a.iter()
        .zip(b)
        .position(|(&x, &y)| x != y)
        .unwrap_or_else(|| a.len().min(b.len()))
}

/// The token strings around the divergence, for the byte-level story.
fn token_around(tok: &tokenizer::Tokenizer, ids: &[u32], at: usize) -> String {
    let lo = at.saturating_sub(2);
    let hi = (at + 3).min(ids.len());
    ids[lo..hi]
        .iter()
        .map(|&t| format!("{t}:{:?}", tok.decode(&[t])))
        .collect::<Vec<_>>()
        .join(" ")
}

/// The whole token list as `(id, decoded)` strings.
fn tokens(tok: &tokenizer::Tokenizer, ids: &[u32]) -> Vec<String> {
    ids.iter()
        .map(|&t| format!("{t}:{:?}", String::from_utf8_lossy(&tok.decode(&[t]))))
        .collect()
}

fn user_msg(t: u32) -> serde_json::Value {
    serde_json::json!({"role": "user", "content": format!("Turn {t}: tell me a fun fact.")})
}

#[test]
#[ignore] // needs the GGUF on disk; ~1 s without the forward pass
fn multiturn_prefix_property() {
    let path = model_path();
    if !path.exists() {
        eprintln!("skip: MiniCPM GGUF not found");
        return;
    }
    let model = Model::open(&path).expect("open gguf");
    let tok = tokenizer::Tokenizer::from_gguf(&model).expect("tokenizer");
    let tpl = template::ChatTemplate::from_gguf(&model).expect("chat template");

    // the bench's multiturn history: growing user-only messages
    let mut prev: Vec<u32> = Vec::new();
    let mut prev_str = String::new();
    for turn in 1..=4 {
        let msgs: Vec<serde_json::Value> = (0..turn).map(user_msg).collect();
        let s = render_str(&tpl, serde_json::Value::Array(msgs.clone()), true);
        let ids = render_ids(&tok, &tpl, serde_json::Value::Array(msgs), true);
        if turn == 1 {
            eprintln!("turn {turn}: {} tokens", ids.len());
            eprintln!("  str: {s:?}");
        } else {
            let l = lcp(&prev, &ids);
            eprintln!(
                "turn {turn}: {} tokens, lcp with turn {} = {l}{}",
                ids.len(),
                turn - 1,
                if l == prev.len() {
                    " — FULL prefix, slot A fits"
                } else {
                    " — DIVERGES, cold"
                }
            );
            if l != prev.len() {
                eprintln!("  prev tokens at lcp: {}", token_around(&tok, &prev, l));
                eprintln!("  curr tokens at lcp: {}", token_around(&tok, &ids, l));
                eprintln!("  prev: {prev_str:?}");
                eprintln!("  curr: {s:?}");
            }
        }
        prev = ids;
        prev_str = s;
    }
}

#[test]
#[ignore]
fn reply_feedback_makes_the_cache_hit() {
    // The bench's multiturn loop with the reply fed back (the standard chat loop):
    //   cached conversation = encode(render([u1], true)) ++ the reply's tokens
    //   next request        = encode(render([u1, a1=reply, u2], true))
    // The template renders an assistant message as the generation tail + its content, so the
    // cached tokens must be a token prefix of the request: at least the whole previous prompt
    // (slot A's boundary), and the whole conversation (slot B) when the reply re-encodes as
    // the model generated it.
    let path = model_path();
    if !path.exists() {
        eprintln!("skip: MiniCPM GGUF not found");
        return;
    }
    let model = Model::open(&path).expect("open gguf");
    let tok = tokenizer::Tokenizer::from_gguf(&model).expect("tokenizer");
    let tpl = template::ChatTemplate::from_gguf(&model).expect("chat template");
    let reply = "Fun fact one.";

    let p1 = render_ids(&tok, &tpl, serde_json::json!([user_msg(1)]), true);
    // the simulated cache: the server prompt of turn 1 plus the reply's tokens (the model's
    // generated tokens, approximated by encoding the reply text)
    let mut cached = p1.clone();
    cached.extend_from_slice(&tok.encode(reply, true));
    let req2 = render_ids(
        &tok,
        &tpl,
        serde_json::json!([user_msg(1), {"role": "assistant", "content": reply}, user_msg(2)]),
        true,
    );
    let l = lcp(&cached, &req2);
    eprintln!(
        "cached = {} tokens (prompt {} + reply {}), request = {} tokens, lcp = {}",
        cached.len(),
        p1.len(),
        cached.len() - p1.len(),
        req2.len(),
        l
    );
    assert!(
        l >= p1.len(),
        "slot A (the whole previous prompt) must fit: lcp {l} < prompt {}",
        p1.len()
    );
    eprintln!(
        "slot A fits (boundary {} <= lcp {l}); slot B {} (lcp == cached {})",
        p1.len(),
        if l == cached.len() { "fits" } else { "does NOT fit — the reply re-tokenised differently" },
        cached.len()
    );
    if l != cached.len() {
        eprintln!("  cached tokens: {}", tokens(&tok, &cached).join(" "));
        eprintln!("  request tokens: {}", tokens(&tok, &req2).join(" "));
    }
}

#[test]
#[ignore]
fn assistant_turns_too() {
    // a client that feeds the assistant replies back: [u1, a1, u2] must also keep the prefix
    let path = model_path();
    if !path.exists() {
        eprintln!("skip: MiniCPM GGUF not found");
        return;
    }
    let model = Model::open(&path).expect("open gguf");
    let tok = tokenizer::Tokenizer::from_gguf(&model).expect("tokenizer");
    let tpl = template::ChatTemplate::from_gguf(&model).expect("chat template");
    let a1 = render_ids(
        &tok,
        &tpl,
        serde_json::json!([
            user_msg(1),
            {"role": "assistant", "content": "Fun fact one."}
        ]),
        true,
    );
    let a1s = render_str(
        &tpl,
        serde_json::json!([
            user_msg(1),
            {"role": "assistant", "content": "Fun fact one."}
        ]),
        true,
    );
    let u2 = render_ids(
        &tok,
        &tpl,
        serde_json::json!([
            user_msg(1),
            {"role": "assistant", "content": "Fun fact one."},
            user_msg(2)
        ]),
        true,
    );
    let u2s = render_str(
        &tpl,
        serde_json::json!([
            user_msg(1),
            {"role": "assistant", "content": "Fun fact one."},
            user_msg(2)
        ]),
        true,
    );
    let l = lcp(&a1, &u2);
    eprintln!(
        "[u1,a1] = {} tokens, [u1,a1,u2] = {} tokens, lcp = {l}",
        a1.len(),
        u2.len()
    );
    if l != a1.len() {
        eprintln!("  prev tokens: {}", tokens(&tok, &a1).join(" "));
        eprintln!("  curr tokens: {}", tokens(&tok, &u2).join(" "));
    }
}