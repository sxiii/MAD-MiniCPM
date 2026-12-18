//! MTP speculation end to end (TODO 6.1 part 2, 6.5): the produced tokens must not depend on speculation.
//!
//! 1. Plain greedy generation (no MTP) gives the tokens A.
//! 2. A plain pass over prompt + A that calls `Decoder::draft(.., 3)` before every generated position
//!    gives the reference drafts of every position (MTP cache filled one position at a time).
//! 3. Speculative generation at depth 1, 2, 3 must produce A again, and the drafts of each round must
//!    equal the reference drafts of its position — which proves the catch-up after windows (accepted
//!    columns only, trunk rows as hidden input) leaves the MTP cache exactly as the plain pass does.
//! 4. The same with forced rejections: one draft of every round is replaced by a wrong token, cycling
//!    through the draft positions (and "none").
//! 5. Sampling (temp 1.0, top-p 0.95, top-k 20, mt19937 seed): speculation on = off, with and without
//!    forced rejections; the same with penalties over the last 64 tokens (repeat 1.1, frequency 0.2,
//!    presence 1.5), where every window column needs the history of its own position.
//!
//! 6. With `SPEC_SHORTLIST=40960` the drafts come from the short head (TODO 6.2): the drafts change, the
//!    produced tokens must not. (The reference drafts of step 2 use the same shortlist: prompt and A are
//!    in its ring from the first run on.)
//!
//! `cargo test -p engine --release --test spec -- --ignored --nocapture`  (SPEC_N = tokens, 192)
//!
//! `spec_equals_plain` reset the card in 3 of 4 runs next to the desktop (2026-12-05, TODO-history.md) and in
//! none without it: it refuses to start while a Wayland compositor runs (`SPEC_ON_DESKTOP=1` overrides; use
//! `tools/console-repro.sh`). To narrow the cause: `SPEC_PROMPTS=reason`, `SPEC_DEPTHS=2,3` (empty =
//! no speculative runs), `SPEC_NO_REF=1` (no reference pass, so drafts are not compared),
//! `SPEC_MODES=greedy` (or `sampled`, `penalties`).
//!
//! On a tiered cache (TODO T2 / T3): `KV_HOT=4096 KV_Q8=1` (`KV_SLOTS=2048` for the slot cache) with
//! `SPEC_PROMPTS=long@20000` — the first 20,000 characters of `long.txt`, a prompt past the ring, so that
//! the ring forms run, cells are read from host memory and every run cuts the sequence back to 0.

use engine::decode::Decoder;
use engine::sample::{Mt19937, N_VOCAB, SampleParams};
use engine::spec::{
    Config, Depth, DraftSource, Generated, ParkOutcome, Session, generate, generate_in,
};
use engine::weights::load;
use gpu::Gpu;

const CTX: u32 = 65536;

fn report(name: &str, g: &Generated) {
    let s = &g.stats;
    let n = g.tokens.len();
    let at: Vec<String> = (0..3)
        .filter(|&i| s.drafted_at[i] > 0)
        .map(|i| format!("{}/{}", s.accepted_at[i], s.drafted_at[i]))
        .collect();
    println!(
        "  {name:<28} {n} tokens, {} rounds + {} plain steps, drafts accepted {}/{} [{}], {:.2} tokens/round; \
         {:.2} ms/token = {:.1} tok/s (draft {:.2} + trunk {:.2} + host PLE {:.2} ms per round)",
        s.rounds,
        s.plain_steps,
        s.accepted,
        s.drafted,
        at.join(" "),
        n as f64 / (s.rounds + s.plain_steps).max(1) as f64,
        1e3 * s.gen_s / n as f64,
        n as f64 / s.gen_s,
        1e3 * s.draft_s / (s.rounds + s.plain_steps).max(1) as f64,
        1e3 * s.trunk_s / (s.rounds + s.plain_steps).max(1) as f64,
        1e3 * s.ple_s / (s.rounds + s.plain_steps).max(1) as f64,
    );
}

#[test]
#[ignore = "needs the GPU"]
fn spec_equals_plain() {
    const COMPOSITORS: [&str; 8] = [
        "Hyprland",
        "sway",
        "kwin_wayland",
        "gnome-shell",
        "niri",
        "river",
        "labwc",
        "weston",
    ];
    let desktop = std::fs::read_dir("/proc").unwrap().flatten().any(|e| {
        std::fs::read_to_string(e.path().join("comm"))
            .is_ok_and(|c| COMPOSITORS.contains(&c.trim()))
    });
    assert!(
        !desktop || std::env::var_os("SPEC_ON_DESKTOP").is_some(),
        "A Wayland compositor is running: this test has reset the GPU next to the desktop (TODO-history.md, 2026-12-05). \
         Run tools/console-repro.sh from a text console; SPEC_ON_DESKTOP=1 overrides."
    );
    let depths: Vec<usize> = std::env::var("SPEC_DEPTHS").map_or(vec![1, 2, 3], |s| {
        s.split(',')
            .filter(|d| !d.is_empty())
            .map(|d| d.parse().unwrap())
            .collect()
    });
    let reference = std::env::var_os("SPEC_NO_REF").is_none();
    let modes = std::env::var("SPEC_MODES").unwrap_or("greedy,sampled,penalties".into());
    let n: usize = std::env::var("SPEC_N").map_or(192, |s| s.parse().unwrap());
    // TODO C6: also with suffix proposals — K = flat match length (3 = the most suffix rounds), auto = the
    // serving policy; "" = MTP drafts only
    let suffix_modes = std::env::var("SPEC_SUFFIX").unwrap_or("3,auto".into());
    let mp = gguf::locate::model_path();
    let w = model::Weights::open(&mp).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let tpl = template::ChatTemplate::from_gguf(&w.model).unwrap();
    // `name@n`: the first n characters of the file
    let chat = |name: &str| {
        let (file, cut) = name.split_once('@').unwrap_or((name, ""));
        let mut text = gguf::locate::prompt(file);
        if !cut.is_empty() {
            text = text.chars().take(cut.parse().unwrap()).collect();
        }
        let msgs = serde_json::json!([{"role": "user", "content": text}]);
        let p = tpl
            .render(&template::normalize_messages(&msgs), None, None, true)
            .unwrap();
        tok.encode(&p, true)
    };
    let one = |s: &str| tok.encode(s, true)[0];
    let eog = [one("<|im_end|>"), one("<|endoftext|>")];
    let mut suffixes: Vec<(String, Option<engine::spec::suffix::SuffixPolicy>)> =
        vec![(String::new(), None)];
    for m in suffix_modes.split(',').filter(|m| !m.is_empty()) {
        let p = match m {
            "auto" => engine::spec::suffix::SuffixPolicy::auto([
                one("<think>"),
                one("</think>"),
                one("<tool_call>"),
                one("</tool_call>"),
            ]),
            k => engine::spec::suffix::SuffixPolicy::uniform(k.parse().unwrap()),
        };
        suffixes.push((format!(" suffix {m}"), Some(p)));
    }
    let shortlist = std::env::var("SPEC_SHORTLIST").map_or(0, |v| {
        engine::spec::parse_shortlist(&v, depths.iter().copied().max().unwrap_or(0))
            .expect("invalid SPEC_SHORTLIST")
    });
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &w.model, 1 << 30).unwrap();
    let mut dec = Decoder::new(
        &g,
        &dw,
        CTX,
        w.cfg.rms_eps,
        w.cfg.rope_freq_base as f32,
        false,
    )
    .unwrap();
    // SPEC_SHORTLIST = static tokens of the draft shortlist (+ a ring of 8192); unset = full head
    if shortlist > 0 {
        let sp = tok.special_ids();
        dec.set_shortlist(
            &engine::spec::shortlist_ids(&sp, shortlist),
            engine::spec::SHORTLIST_RING,
        )
        .unwrap();
        println!(
            "draft shortlist: {:?} (capacity, static), {} control tokens",
            dec.shortlist().unwrap(),
            sp.len()
        );
    }
    let mut bad = 0usize;
    let names = std::env::var("SPEC_PROMPTS").unwrap_or("reason,copy".into());
    for name in names.split(',') {
        let ids = chat(name);
        let np = ids.len();
        println!("{name}: prompt {np} tokens");
        // TODO T2: a tiered run has to leave the plain forms and overwrite ring cells
        if let Some(hot) = dec.kv_hot() {
            println!("  K/V ring of {hot} cells");
            assert!(np as u32 > hot, "prompt of {np} tokens inside the ring");
        }
        for label in ["greedy", "sampled", "penalties"] {
            if !modes.split(',').any(|m| m == label) {
                continue;
            }
            let sampled = label != "greedy";
            let params = match label {
                "greedy" => SampleParams::greedy(),
                "sampled" => SampleParams::bench(),
                // the window columns need the history of their own position (TODO 8.2)
                _ => SampleParams {
                    repeat: 1.1,
                    freq: 0.2,
                    present: 1.5,
                    n_hist: 64,
                    ..SampleParams::bench()
                },
            };
            let run = |dec: &mut Decoder,
                       depth: usize,
                       force: bool,
                       suffix: Option<engine::spec::suffix::SuffixPolicy>| {
                let mut rng = Mt19937::new(3);
                // forced rejection: round r spoils draft r % (depth + 1) (none when that is `depth`)
                let mut spoil = |r: usize, d: &mut Vec<u32>| {
                    let i = r % (d.len() + 1);
                    if i < d.len() {
                        d[i] = (d[i] + 1 + (r as u32 * 7919) % (N_VOCAB - 1)) % N_VOCAB;
                    }
                };
                let g = generate(
                    &w,
                    dec,
                    &ids,
                    sampled.then_some(&mut rng),
                    Config {
                        n,
                        depth: Depth::fixed(depth),
                        suffix,
                        images: &[],
                        params,
                        eog: &eog,
                        tamper: if force { Some(&mut spoil) } else { None },
                        first_logits: false,
                        prompt_window: true,
                        prefill: false,
                        ckpt_every: 0,
                        ckpt_gen: 0,
                        park: 0,
                        on_tokens: None,
                        cancel: None,
                        round_log: true,
                    },
                )
                .unwrap();
                // TODO B6: the round log agrees with the counters and the tokens
                engine::spec::check_log(&g, np).unwrap();
                g
            };
            let plain = run(&mut dec, 0, false, None);
            report(&format!("{label} plain"), &plain);
            let a = &plain.tokens;
            // reference drafts (greedy case only; the drafts do not depend on the sampler)
            let mut want: Vec<Vec<u32>> = Vec::new();
            if !sampled && reference {
                let mut seq = ids.clone();
                seq.extend(a);
                dec.reset().unwrap();
                let greedy = SampleParams::greedy();
                for pos in 0..seq.len() - 1 {
                    let depth = if pos + 1 >= np { 3 } else { 0 };
                    let (d, _) = dec.draft(seq[pos], pos as u32, depth).unwrap();
                    if depth > 0 {
                        want.push(d.iter().map(|o| o.token).collect());
                    }
                    let prev = [
                        pos.checked_sub(1).map(|i| seq[i]),
                        pos.checked_sub(2).map(|i| seq[i]),
                    ];
                    let e = model::ple::embedding(&w, &model::ple::rows(&w.cfg, seq[pos], prev));
                    let (o, _) = dec.step(seq[pos], pos as u32, &e, &greedy).unwrap();
                    if pos + 1 >= np && o.token != seq[pos + 1] {
                        bad += 1;
                        println!("  reference pass: position {pos} differs from the plain run");
                    }
                }
                // how good the drafts are, independent of the round structure
                let mut hit = [0usize; 3];
                for (i, d) in want.iter().enumerate() {
                    for (j, t) in d.iter().enumerate() {
                        hit[j] += (a.get(i + j) == Some(t)) as usize;
                    }
                }
                println!(
                    "  drafts vs the greedy continuation over {} positions: draft 1 {} right, draft 2 {}, draft 3 {}",
                    want.len(),
                    hit[0],
                    hit[1],
                    hit[2]
                );
            }
            for &depth in &depths {
                for force in [false, true] {
                    for (sname, suffix) in &suffixes {
                        let got = run(&mut dec, depth, force, *suffix);
                        report(
                            &format!(
                                "{label} depth {depth}{}{sname} ({} suffix rounds, {} of their drafts accepted)",
                                if force { " forced rej." } else { "" },
                                got.stats.suffix_rounds,
                                got.stats.suffix_accepted
                            ),
                            &got,
                        );
                        if got.tokens != *a {
                            bad += 1;
                            let i = got.tokens.iter().zip(a).position(|(x, y)| x != y);
                            println!(
                                "    TOKENS DIFFER from plain decoding (first at {i:?}; {} vs {} tokens)",
                                got.tokens.len(),
                                a.len()
                            );
                        }
                        // TODO C6: cancellation around a suffix round (greedy). Stopped right after the
                        // first suffix round (the sink says stop) and right before it (the cancel flag):
                        // the tokens so far are plain decoding's, and a retry on the same session with
                        // them as history produces the rest — in the second case starting with that
                        // suffix round.
                        if !sampled && !force && suffix.is_some() && got.tokens == *a {
                            let first = got
                                .stats
                                .log
                                .iter()
                                .find(|r| r.source == DraftSource::Suffix && r.pos as usize >= np)
                                .map(|r| (r.pos as usize + 1 - np, r.accepted as usize + 1))
                                .filter(|&(before, taken)| before + taken < a.len());
                            if first.is_none() {
                                println!(
                                    "    cancellation: no suffix round inside the answer, not exercised"
                                );
                            }
                            let (before, taken) = first.unwrap_or((0, 0));
                            let cuts = [("after", before + taken, false), ("before", before, true)];
                            for (how, cut, flag) in cuts.into_iter().filter(|_| first.is_some()) {
                                let cancel = std::sync::atomic::AtomicBool::new(false);
                                let mut sess = Session::default();
                                let mut seen = 0usize;
                                let mut sink = |t: &[u32]| {
                                    seen += t.len();
                                    if seen >= cut && flag {
                                        cancel.store(true, std::sync::atomic::Ordering::Relaxed);
                                    }
                                    seen < cut || flag
                                };
                                let cfg = |n: usize| Config {
                                    n,
                                    depth: Depth::fixed(depth),
                                    suffix: *suffix,
                                    images: &[],
                                    params,
                                    eog: &eog,
                                    tamper: None,
                                    first_logits: false,
                                    prompt_window: true,
                                    prefill: false,
                                    ckpt_every: 0,
                                    ckpt_gen: 0,
                                    park: 0,
                                    on_tokens: None,
                                    cancel: Some(&cancel),
                                    round_log: true,
                                };
                                let part = generate_in(
                                    &w,
                                    &mut dec,
                                    &mut sess,
                                    &ids,
                                    None,
                                    Config {
                                        on_tokens: Some(&mut sink),
                                        ..cfg(n)
                                    },
                                )
                                .unwrap();
                                cancel.store(false, std::sync::atomic::Ordering::Relaxed);
                                let mut again = ids.clone();
                                again.extend(&part.tokens);
                                let m = part.tokens.len();
                                let rest =
                                    generate_in(&w, &mut dec, &mut sess, &again, None, cfg(n - m))
                                        .unwrap();
                                sess.destroy(&mut dec);
                                let last = part.stats.log.last().map(|r| r.source);
                                let next = rest.stats.log.first().map(|r| r.source);
                                let ok = part.cancelled
                                    && m == cut
                                    && part.tokens[..] == a[..m]
                                    && rest.tokens[..] == a[m..]
                                    && rest.stats.reused == again.len() - 1
                                    && if flag {
                                        next == Some(DraftSource::Suffix)
                                    } else {
                                        last == Some(DraftSource::Suffix)
                                    };
                                println!(
                                    "    cancelled {how} the suffix round at token {before}: {m} tokens kept, \
                                     retry reused {} of {} and gave {} more (round before {last:?}, next {next:?}){}",
                                    rest.stats.reused,
                                    again.len(),
                                    rest.tokens.len(),
                                    if ok { "" } else { " — WRONG" }
                                );
                                bad += !ok as usize;
                            }
                        }
                        if !sampled && reference {
                            let wrong = got
                                .drafts
                                .iter()
                                .filter(|(p, d)| want[*p as usize - (np - 1)][..d.len()] != d[..])
                                .count();
                            if wrong > 0 {
                                bad += 1;
                                println!(
                                    "    DRAFTS DIFFER from the plain MTP pass in {wrong} of {} rounds",
                                    got.drafts.len()
                                );
                            }
                        }
                    }
                }
            }
        }
    }
    dec.destroy();
    dw.free(&g);
    assert_eq!(bad, 0);
}

/// The prompt of the next request of a tool-using conversation: the user message, the produced
/// assistant turn (split at `</think>` like a server would, re-rendered by the chat template) and a
/// tool result.
fn next_turn(
    tpl: &template::ChatTemplate,
    tok: &tokenizer::Tokenizer,
    user: &str,
    answer: &[u32],
    eog: &[u32],
    tool: &str,
) -> Vec<u32> {
    let a = match answer.split_last() {
        Some((l, rest)) if eog.contains(l) => rest,
        _ => answer,
    };
    let text = String::from_utf8_lossy(&tok.decode(a)).into_owned();
    let (think, content) = text.split_once("</think>").unwrap_or((&text, ""));
    let msgs = serde_json::json!([
        {"role": "user", "content": user},
        {"role": "assistant", "reasoning_content": think, "content": content},
        {"role": "tool", "content": tool},
    ]);
    let p = tpl
        .render(&template::normalize_messages(&msgs), None, None, true)
        .unwrap();
    tok.encode(&p, true)
}

/// TODO 7.0: a request that resumes from what the decoder holds must give exactly what a fresh run over
/// its whole prompt gives — first-token logits bit for bit, the greedy tokens, and (full draft head)
/// the drafts of every round, which proves the MTP cache and its hidden row sit at the same boundary.
///
/// Turn 1 = prompt → answer (speculation with forced rejections, so the decoder ends with window state
/// pending). Turn 2 = the conversation re-rendered with a shortened answer + a tool result: this prompt
/// leaves the old sequence inside the answer → resumed from the checkpoint at the end of turn 1's
/// prompt. (An answer never ends where the history's rendering of it does: the template trims thinking
/// and content, so "\n</think>\n\n" becomes "</think>". Only an answer cut inside its thinking
/// re-renders token for token.) Turn 3 = turn 2's whole sequence + more text → resumed from the sequence end. The long
/// prompt puts the checkpoint beyond 2,052 tokens, where the indexer selection depends on the pooled
/// keys (and so on the restored raw-key rings).
///
/// The turns feed their prompts through quiet windows of 4 tokens (TODO 7.1), the fresh runs through
/// single steps: equality also proves the windowed prompt path.
///
/// `cargo test -p engine --release --test spec two_turns -- --ignored --nocapture`
#[test]
#[ignore = "needs the GPU"]
fn two_turns() {
    let mp = gguf::locate::model_path();
    let w = model::Weights::open(&mp).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let tpl = template::ChatTemplate::from_gguf(&w.model).unwrap();
    let file = |f: &str| gguf::locate::prompt(f);
    let one = |s: &str| tok.encode(s, true)[0];
    let eog = [one("<|im_end|>"), one("<|endoftext|>")];
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &w.model, 1 << 30).unwrap();
    let mut dec = Decoder::new(
        &g,
        &dw,
        CTX,
        w.cfg.rms_eps,
        w.cfg.rope_freq_base as f32,
        false,
    )
    .unwrap();
    let long: String = file("long.txt").chars().take(9000).collect();
    let tool = file("doc.txt");
    let mut bad = 0usize;
    for (name, user) in [("reason", file("reason.txt")), ("long-head", long)] {
        let msgs = serde_json::json!([{"role": "user", "content": user}]);
        let p1 = tok.encode(
            &tpl.render(&template::normalize_messages(&msgs), None, None, true)
                .unwrap(),
            true,
        );
        for depth in 0..=2usize {
            let go = |dec: &mut Decoder,
                      sess: &mut Session,
                      ids: &[u32],
                      n: usize,
                      force: bool,
                      pw: bool| {
                let mut spoil = |r: usize, d: &mut Vec<u32>| {
                    let i = r % (d.len() + 1);
                    if i < d.len() {
                        d[i] = (d[i] + 1 + (r as u32 * 7919) % (N_VOCAB - 1)) % N_VOCAB;
                    }
                };
                generate_in(
                    &w,
                    dec,
                    sess,
                    ids,
                    None,
                    Config {
                        n,
                        depth: Depth::fixed(depth),
                        suffix: None,
                        images: &[],
                        params: SampleParams::greedy(),
                        eog: &eog,
                        tamper: if force { Some(&mut spoil) } else { None },
                        first_logits: true,
                        prompt_window: pw,
                        prefill: false,
                        ckpt_every: 0,
                        ckpt_gen: 0,
                        park: 0,
                        on_tokens: None,
                        cancel: None,
                        round_log: false,
                    },
                )
                .unwrap()
            };
            let mut sess = Session::default();
            let t1 = go(&mut dec, &mut sess, &p1, 96, true, true);
            // the client sends the answer without its last 8 tokens: the history leaves the old
            // sequence before its end whatever the template does with the text
            let p2 = next_turn(&tpl, &tok, &user, &t1.tokens[..88], &eog, &tool);
            let same = p1.iter().zip(&p2).take_while(|(a, b)| a == b).count();
            let r2 = go(&mut dec, &mut sess, &p2, 64, false, true);
            let mut p3 = p2.clone();
            p3.extend(&r2.tokens);
            p3.extend(tok.encode(
                "<|im_end|>\n<|im_start|>user\nSummarise that in one sentence.<|im_end|>\n<|im_start|>assistant\n<think>\n",
                true,
            ));
            let r3 = go(&mut dec, &mut sess, &p3, 64, false, true);
            println!(
                "{name} depth {depth}: turn 1 {} + {} tokens; turn 2 {} tokens, first {same} equal to turn 1's prompt, \
                 reused {} (checkpoint at {} = block offset {}), first token after {:.3} s; turn 3 {} tokens, reused {}, first token after {:.3} s",
                p1.len(),
                t1.tokens.len(),
                p2.len(),
                r2.stats.reused,
                p1.len() - 1,
                (p1.len() - 1) % 4,
                r2.stats.first_s,
                p3.len(),
                r3.stats.reused,
                r3.stats.first_s
            );
            if r2.stats.reused != p1.len() - 1 || r3.stats.reused != p2.len() + r2.tokens.len() - 1
            {
                bad += 1;
                println!("  NOT RESUMED where expected");
            }
            for (turn, ids, r) in [(2, &p2, &r2), (3, &p3, &r3)] {
                let f = go(&mut dec, &mut Session::default(), ids, 64, false, false);
                assert_eq!(f.stats.reused, 0);
                let (lr, lf) = (
                    r.first_logits.as_ref().unwrap(),
                    f.first_logits.as_ref().unwrap(),
                );
                let dl = lr
                    .iter()
                    .zip(lf)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                let dt = r.tokens.iter().zip(&f.tokens).position(|(a, b)| a != b);
                let dd = r.drafts != f.drafts;
                println!(
                    "  turn {turn}: fresh run first token after {:.3} s; {} tokens; logits differing {dl}, first token difference {dt:?}, drafts {}",
                    f.stats.first_s,
                    f.tokens.len(),
                    if dd { "DIFFER" } else { "equal" }
                );
                if dl > 0 || r.tokens != f.tokens || dd {
                    bad += 1;
                }
            }
        }
    }
    dec.destroy();
    dw.free(&g);
    assert_eq!(bad, 0);
}

/// TODO 7.6: checkpoints inside the prompt and the answer, and sequences parked in host memory. Every
/// request of the script below must give exactly what a fresh run over its whole prompt gives (first
/// logits bit for bit, tokens, drafts), and must resume where the comment says.
///
/// Part 1, prompt through quiet windows / steps (bit-identical to the fresh runs' steps), checkpoints
/// every 96 prompt tokens (more than the slots: thinning) and every 32 produced tokens, 2 parked:
///   A1  conversation A (2,475 tokens) → 96 tokens, with forced rejections
///   A2  A + its answer cut 8 tokens short + a tool result → from a checkpoint inside the answer
///   B1  the first 600 tokens of A + 1,100 others → A is parked, B starts from A's checkpoint before 600
///   A3  A2's whole sequence + more → B is parked, A comes back and resumes at its end
///   B2  B1 with an edited ending → B comes back at its earlier matching checkpoint
///   C1  a third conversation (reason), nothing shared → B is parked too; then A4 = A3 + more → A comes
///       back (C is too short to be worth parking)
/// Part 2, prompt through prefill chunks (depth 0 and 1): a prompt, then the same with another ending
/// → from the checkpoint a chunk left at 2,048. The fresh run cuts the same chunks, so this is exact too.
/// Then the first prompt again, cancelled after its first and after its second chunk: the retry resumes at
/// 1,024 and at 2,048.
///
/// `cargo test -p engine --release --test spec slots -- --ignored --nocapture`
#[test]
#[ignore = "needs the GPU"]
fn slots() {
    let mp = gguf::locate::model_path();
    let w = model::Weights::open(&mp).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let tpl = template::ChatTemplate::from_gguf(&w.model).unwrap();
    let file = |f: &str| gguf::locate::prompt(f);
    let one = |s: &str| tok.encode(s, true)[0];
    let eog = [one("<|im_end|>"), one("<|endoftext|>")];
    let chat = |user: &str| {
        let msgs = serde_json::json!([{"role": "user", "content": user}]);
        tok.encode(
            &tpl.render(&template::normalize_messages(&msgs), None, None, true)
                .unwrap(),
            true,
        )
    };
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &w.model, 1 << 30).unwrap();
    let mut dec = Decoder::new(
        &g,
        &dw,
        CTX,
        w.cfg.rms_eps,
        w.cfg.rope_freq_base as f32,
        false,
    )
    .unwrap();
    let long: String = file("long.txt").chars().take(9000).collect();
    let tool = file("doc.txt");
    let pa = chat(&long);
    // B's own text: what follows A's part of the file
    let tail: String = file("long.txt").chars().skip(9000).take(5000).collect();
    let tail = tok.encode(&tail, false);
    assert!(tail.len() > 1100, "{} tokens", tail.len());
    let pc = chat(&file("reason.txt"));
    let more = |text: &str| {
        tok.encode(
            &format!(
                "<|im_end|>\n<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think>\n"
            ),
            true,
        )
    };
    // (prefill, session features on, forced rejections)
    let cancel = std::sync::atomic::AtomicBool::new(false);
    let go = |dec: &mut Decoder,
              sess: &mut Session,
              ids: &[u32],
              depth: usize,
              n: usize,
              mode: (bool, bool, bool)| {
        let (prefill, on, force) = mode;
        let mut spoil = |r: usize, d: &mut Vec<u32>| {
            let i = r % (d.len() + 1);
            if i < d.len() {
                d[i] = (d[i] + 1 + (r as u32 * 7919) % (N_VOCAB - 1)) % N_VOCAB;
            }
        };
        generate_in(
            &w,
            dec,
            sess,
            ids,
            None,
            Config {
                n,
                depth: Depth::fixed(depth),
                suffix: None,
                images: &[],
                params: SampleParams::greedy(),
                eog: &eog,
                tamper: if force { Some(&mut spoil) } else { None },
                first_logits: true,
                prompt_window: on && !prefill,
                prefill,
                ckpt_every: if !on {
                    0
                } else if prefill {
                    1024
                } else {
                    96
                },
                ckpt_gen: if on { 32 } else { 0 },
                park: if on { 2 } else { 0 },
                on_tokens: None,
                cancel: Some(&cancel),
                round_log: false,
            },
        )
        .unwrap()
    };
    let mut bad = 0usize;
    let mut check = |dec: &mut Decoder,
                     name: &str,
                     depth: usize,
                     prefill: bool,
                     ids: &[u32],
                     r: &Generated,
                     want: &dyn Fn(usize) -> bool,
                     swap: (bool, bool)| {
        let f = go(
            dec,
            &mut Session::default(),
            ids,
            depth,
            r.tokens.len(),
            (prefill, false, false),
        );
        let (lr, lf) = (
            r.first_logits.as_ref().unwrap(),
            f.first_logits.as_ref().unwrap(),
        );
        let dl = lr
            .iter()
            .zip(lf)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let dt = r.tokens.iter().zip(&f.tokens).position(|(a, b)| a != b);
        let dd = r.drafts != f.drafts;
        let s = &r.stats;
        let ok = dl == 0
            && r.tokens == f.tokens
            && !dd
            && want(s.reused)
            && (s.parked, s.unparked) == swap;
        println!(
            "  {name} depth {depth}: {} prompt tokens, reused {}, parked {} / unparked {} ({:.1} ms), {} checkpoints ({:.1} ms each), \
             first token after {:.3} s (fresh {:.3} s); logits differing {dl}, first token difference {dt:?}, drafts {} → {}",
            ids.len(),
            s.reused,
            s.parked,
            s.unparked,
            1e3 * s.swap_s,
            s.ckpts,
            1e3 * s.ckpt_s / s.ckpts.max(1) as f64,
            s.first_s,
            f.stats.first_s,
            if dd { "DIFFER" } else { "equal" },
            if ok { "ok" } else { "FAILED" }
        );
        bad += !ok as usize;
    };
    for depth in 0..=2usize {
        let on = (false, true, false);
        let mut sess = Session::default();
        let a1 = go(&mut dec, &mut sess, &pa, depth, 96, (false, true, true));
        println!(
            "depth {depth}: A1 {} + {} tokens, {} checkpoints, held {:?}",
            pa.len(),
            a1.tokens.len(),
            a1.stats.ckpts,
            dec.checkpoints()
        );
        let p_a2 = next_turn(&tpl, &tok, &long, &a1.tokens[..88], &eog, &tool);
        let s1: Vec<u32> = pa.iter().chain(&a1.tokens).copied().collect();
        let same = s1.iter().zip(&p_a2).take_while(|(a, b)| a == b).count();
        let a2 = go(&mut dec, &mut sess, &p_a2, depth, 64, on);
        let mut p_b1 = pa[..600].to_vec();
        p_b1.extend(&tail);
        p_b1.extend(more("Ignore the text above. Name three prime numbers."));
        let b1 = go(&mut dec, &mut sess, &p_b1, depth, 64, on);
        let b_cut = p_b1.len() - 16;
        let b_resume = dec.checkpoint_at(b_cut as u32).unwrap() as usize;
        let mut p_a3 = p_a2.clone();
        p_a3.extend(&a2.tokens);
        p_a3.extend(more("Summarise that in one sentence."));
        let a3 = go(&mut dec, &mut sess, &p_a3, depth, 64, on);
        let mut p_b2 = p_b1[..b_cut].to_vec();
        p_b2.push((p_b1[b_cut] + 1) % N_VOCAB);
        p_b2.extend(more("And three more."));
        let b2 = go(&mut dec, &mut sess, &p_b2, depth, 64, on);
        let c1 = go(&mut dec, &mut sess, &pc, depth, 64, on);
        let mut p_a4 = p_a3.clone();
        p_a4.extend(&a3.tokens);
        p_a4.extend(more("Shorter."));
        let a4 = go(&mut dec, &mut sess, &p_a4, depth, 64, on);
        println!(
            "  parked at the end: {:.0} MiB of host memory",
            sess.parked_bytes() as f64 / (1 << 20) as f64
        );
        sess.destroy(&mut dec);
        let n1 = pa.len() - 1;
        // A2 leaves A1's sequence inside the answer: from the last answer checkpoint before that point
        check(
            &mut dec,
            "A2",
            depth,
            false,
            &p_a2,
            &a2,
            &|r| r > n1 && r <= same && same - r < 32 + 4,
            (false, false),
        );
        check(
            &mut dec,
            "B1",
            depth,
            false,
            &p_b1,
            &b1,
            &|r| r > 600 - 2 * 96 - 4 && r <= 600,
            (true, false),
        );
        check(
            &mut dec,
            "A3",
            depth,
            false,
            &p_a3,
            &a3,
            &|r| r == p_a2.len() + a2.tokens.len() - 1,
            (true, true),
        );
        check(
            &mut dec,
            "B2",
            depth,
            false,
            &p_b2,
            &b2,
            &|r| r == b_resume,
            (true, true),
        );
        check(
            &mut dec,
            "C1",
            depth,
            false,
            &pc,
            &c1,
            &|r| r == 0,
            (true, false),
        );
        check(
            &mut dec,
            "A4",
            depth,
            false,
            &p_a4,
            &a4,
            &|r| r == p_a3.len() + a3.tokens.len() - 1,
            (false, true),
        );
    }
    for depth in 0..=1usize {
        let on = (true, true, false);
        let mut sess = Session::default();
        let x1 = go(&mut dec, &mut sess, &pa, depth, 32, on);
        println!(
            "prefill, depth {depth}: X1 {} tokens, {} checkpoints, held {:?}",
            pa.len(),
            x1.stats.ckpts,
            dec.checkpoints()
        );
        let mut p_x2 = pa[..2200].to_vec();
        p_x2.extend(&pc[pc.len().saturating_sub(275)..]);
        // A disconnect after restoring the 2048-token checkpoint must leave the
        // live prefix and its token IDs consistent for the retry.
        cancel.store(true, std::sync::atomic::Ordering::Relaxed);
        let interrupted = go(&mut dec, &mut sess, &p_x2, depth, 64, on);
        assert!(interrupted.cancelled && interrupted.tokens.is_empty());
        assert_eq!(interrupted.stats.reused, 2048);
        cancel.store(false, std::sync::atomic::Ordering::Relaxed);
        let x2 = go(&mut dec, &mut sess, &p_x2, depth, 64, on);
        sess.destroy(&mut dec);
        check(
            &mut dec,
            "X2",
            depth,
            true,
            &p_x2,
            &x2,
            &|r| r == 2048,
            (false, false),
        );
        // A disconnect between two chunks of a fresh prompt (TODO L2): the session keeps the chunks that
        // finished, the retry goes on from there without a restore and gives what a fresh run gives.
        // The flag is set by a timer, at 20 % and at 60 % of the prompt time (chunks end at 41 % and 83 %).
        let mut sess = Session::default();
        let t_prompt = go(&mut dec, &mut sess, &pa, depth, 1, on).stats.prompt_s;
        sess.destroy(&mut dec);
        // the first chunk ends at 1,024, or at 2,048 with `PF_MAX_TOK=2048` (TODO F3)
        let first = (engine::decode::pf_max() as usize).min(2048);
        for (share, at) in [(0.2, first), (0.6, 2048)] {
            let mut sess = Session::default();
            let interrupted = std::thread::scope(|s| {
                s.spawn(|| {
                    std::thread::sleep(std::time::Duration::from_secs_f64(share * t_prompt));
                    cancel.store(true, std::sync::atomic::Ordering::Relaxed);
                });
                go(&mut dec, &mut sess, &pa, depth, 64, on)
            });
            cancel.store(false, std::sync::atomic::Ordering::Relaxed);
            assert!(interrupted.cancelled && interrupted.tokens.is_empty());
            assert!(interrupted.first_logits.is_none());
            println!(
                "  cancel after {:.0} ms of {:.0} ms prompt time: held {:?}",
                1e3 * share * t_prompt,
                1e3 * t_prompt,
                dec.checkpoints()
            );
            let r = go(&mut dec, &mut sess, &pa, depth, 64, on);
            sess.destroy(&mut dec);
            check(
                &mut dec,
                &format!("cancelled at {at}, retry"),
                depth,
                true,
                &pa,
                &r,
                &|r| r == at,
                (false, false),
            );
        }
    }
    dec.destroy();
    dw.free(&g);
    assert_eq!(bad, 0);
}

/// A `cache_prompt:false` request must not destroy the live sequence: the worker clears its session
/// and the cold successor resets the decoder, so without parking first the next request sharing the
/// prefix re-prefills all of it (observed 2026-12-09: 54,628 tokens destroyed, next request at 0%
/// hit, ~22 s wasted). Both halves in one run:
///   old path — `Session::clear()` then a cold request: re-feeding A re-prefills it (reused == 0);
///   fixed    — `Session::park_live` before the clear: re-feeding A resumes from the parked
///              sequence instead (unparked, reused past SWAP_MIN = 1,024).
///
/// `cargo test -p engine --release --test spec cache_prompt_reset -- --ignored --nocapture`
#[test]
#[ignore = "needs the GPU"]
fn cache_prompt_reset() {
    let mp = gguf::locate::model_path();
    let w = model::Weights::open(&mp).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let tpl = template::ChatTemplate::from_gguf(&w.model).unwrap();
    let one = |s: &str| tok.encode(s, true)[0];
    let eog = [one("<|im_end|>"), one("<|endofmessage|>")];
    let chat = |user: &str| {
        let msgs = serde_json::json!([{"role": "user", "content": user}]);
        tok.encode(
            &tpl.render(&template::normalize_messages(&msgs), None, None, true)
                .unwrap(),
            true,
        )
    };
    // Past SWAP_MIN (1,024): a live sequence this long is worth parking.
    let long: String = gguf::locate::prompt("long.txt")
        .chars()
        .take(9000)
        .collect();
    let prompt_a = chat(&long);
    let prompt_b = chat(&gguf::locate::prompt("reason.txt"));
    assert!(
        prompt_a.len() > 1024,
        "{} prompt tokens: past SWAP_MIN",
        prompt_a.len()
    );
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &w.model, 1 << 30).unwrap();
    let mut dec = Decoder::new(
        &g,
        &dw,
        CTX,
        w.cfg.rms_eps,
        w.cfg.rope_freq_base as f32,
        false,
    )
    .unwrap();
    let cancel = std::sync::atomic::AtomicBool::new(false);
    let go = |dec: &mut Decoder, sess: &mut Session, ids: &[u32]| {
        generate_in(
            &w,
            dec,
            sess,
            ids,
            None,
            Config {
                n: 2,
                depth: Depth::fixed(0),
                suffix: None,
                images: &[],
                params: SampleParams::greedy(),
                eog: &eog,
                tamper: None,
                first_logits: false,
                prompt_window: true,
                prefill: false,
                ckpt_every: 512,
                ckpt_gen: 0,
                park: 2,
                on_tokens: None,
                cancel: Some(&cancel),
                round_log: false,
            },
        )
        .unwrap()
    };

    // The old path: A feeds the live sequence; a cache_prompt:false request clears the session and
    // its cold successor resets the decoder; re-feeding A finds nothing left to resume.
    let mut sess = Session::default();
    go(&mut dec, &mut sess, &prompt_a);
    sess.clear();
    go(&mut dec, &mut Session::default(), &prompt_b);
    let r_old = go(&mut dec, &mut sess, &prompt_a);
    assert_eq!(
        r_old.stats.reused, 0,
        "the clear + reset destroyed the live sequence: A re-prefilled from scratch"
    );
    assert!(!r_old.stats.unparked);

    // The fix: park the live sequence before the clear. The cold request still resets the decoder,
    // but re-feeding A resumes from the parked sequence instead of re-prefilling.
    let mut sess2 = Session::default();
    go(&mut dec, &mut sess2, &prompt_a);
    assert_eq!(sess2.park_live(&mut dec, 0).unwrap(), ParkOutcome::Skipped);
    dec.set_park_keep(u64::MAX);
    assert_eq!(
        sess2.park_live(&mut dec, Config::PARK).unwrap(),
        ParkOutcome::Refused
    );
    assert_eq!(sess2.parked(), 0);
    dec.set_park_keep(4 << 30);
    assert_eq!(
        sess2.park_live(&mut dec, Config::PARK).unwrap(),
        ParkOutcome::Parked
    );
    sess2.clear();
    go(&mut dec, &mut Session::default(), &prompt_b);
    let r_new = go(&mut dec, &mut sess2, &prompt_a);
    assert!(r_new.stats.unparked, "the parked sequence was not resumed");
    assert!(
        r_new.stats.reused >= 1024,
        "resumed at {} of {} prompt tokens",
        r_new.stats.reused,
        prompt_a.len()
    );

    sess.destroy(&mut dec);
    sess2.destroy(&mut dec);
    dec.destroy();
    dw.free(&g);
}
