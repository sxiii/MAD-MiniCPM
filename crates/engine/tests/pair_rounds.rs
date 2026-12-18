//! Research (TODO MA3): do two sequences decode faster in shared rounds than one after the other?
//! Real speculation rounds, greedy, fixed depth, 65536 cells (run with `KV_Q8=1`: the second sequence's
//! caches need the room), the serving shortlist.
//! `KV_Q8=1 cargo test -p engine --release --test pair_rounds -- --ignored --nocapture`
//!
//! Two texts behind a common first line; `PAIR_PROMPT` tokens of each are the prompt, `PAIR_N` tokens
//! are generated.
//! * solo: each text alone on the decoder, MTP depth 1, 2 and 3 (windows of 2, 3, 4 columns);
//! * pair: both at once — one submission with both sequences' drafts, one window with both sequences'
//!   columns: depth 0 (1 + 1 columns), 1 (2 + 2), the same with two drafts made, and gated: a first
//!   draft gets its column when its top-2 margin reaches 0.5 / 0.2, and a sequence whose two drafts
//!   are sure (`PAIR_M2`, 1.0) takes the column the other leaves (1 + 1 … 3 + 1 columns).
//!
//! Every arm must produce the solo depth-2 tokens (greedy: the tokens do not depend on depth or on the
//! window's shape). Reported per arm: tokens, rounds, tokens per round, ms per round (median and mean
//! after the first 16 rounds, which record their command buffers), tokens per second.
//! `PAIR_TEXTS=a,b` picks the workloads (default `reason,novel`).

use engine::decode::Decoder;
use engine::sample::SampleParams;
use engine::weights::load;
use gpu::Gpu;
use std::time::Instant;

const CTX: u32 = 65536;
/// Rounds left out of the timing: the first uses of the recordings.
const WARM: usize = 16;

fn env(name: &str, default: usize) -> usize {
    std::env::var(name).map_or(default, |v| v.parse().expect(name))
}

/// Drafts verified per sequence: fixed, or by the margins with this threshold for a first draft.
type Verify = Result<(usize, usize), f32>;

struct Run {
    tokens: Vec<Vec<u32>>,
    /// (seconds, tokens produced) per round.
    rounds: Vec<(f64, usize)>,
}

impl Run {
    fn report(&self, name: &str) -> f64 {
        let r = &self.rounds[WARM.min(self.rounds.len() / 2)..];
        let (s, n): (f64, usize) = r.iter().fold((0.0, 0), |a, x| (a.0 + x.0, a.1 + x.1));
        let mut ms: Vec<f64> = r.iter().map(|x| 1e3 * x.0).collect();
        ms.sort_by(f64::total_cmp);
        let rate = n as f64 / s;
        println!(
            "PAIR {name:<22} tokens {:>5}  rounds {:>4}  tok/round {:.2}  round ms median {:.2} mean {:.2}  tok/s {:.1}",
            self.tokens.iter().map(Vec::len).sum::<usize>(),
            self.rounds.len(),
            n as f64 / r.len() as f64,
            ms[ms.len() / 2],
            1e3 * s / r.len() as f64,
            rate
        );
        rate
    }
}

/// The tokens the round keeps: the trunk's samples up to and with the first that is no draft.
fn taken(drafts: &[u32], samples: &[u32]) -> Vec<u32> {
    let mut t = Vec::new();
    for (i, &s) in samples.iter().enumerate() {
        t.push(s);
        if drafts.get(i) != Some(&s) {
            break;
        }
    }
    t
}

#[test]
#[ignore = "needs the GPU"]
fn pair_rounds() {
    let mp = gguf::locate::model_path();
    let w = model::Weights::open(&mp).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let names = std::env::var("PAIR_TEXTS").unwrap_or_else(|_| "reason,novel".into());
    let names: Vec<&str> = names.split(',').collect();
    assert_eq!(names.len(), 2, "PAIR_TEXTS: two workloads");
    let (np, n_gen) = (env("PAIR_PROMPT", 1024), env("PAIR_N", 384));
    let head = "Read the following text, then continue it.\n\n";
    let texts: Vec<Vec<u32>> = names
        .iter()
        .map(|n| tok.encode(&format!("{head}{}", gguf::locate::prompt(n)), true))
        .collect();
    // short workloads: the prompt is what the shorter one has
    let np = np.min(texts[0].len()).min(texts[1].len());
    let texts: Vec<Vec<u32>> = texts.into_iter().map(|t| t[..np].to_vec()).collect();
    // the common start, in whole 4-column windows; both prompts have an even number of tokens after it
    let common = texts[0]
        .iter()
        .zip(&texts[1])
        .take_while(|(a, b)| a == b)
        .count();
    let k = common / 4 * 4;
    assert!(k >= 4, "common start {common}");
    println!("pair_rounds: {names:?}, prompt {np} tokens ({k} common), {n_gen} generated");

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
    let ids = engine::spec::draft_vocab(&tok.special_ids(), 40960 - tok.special_ids().len());
    dec.set_shortlist(&ids, 8192).unwrap();
    let greedy = SampleParams::greedy();
    // the gathered PLE rows of `toks` behind `seq`
    let ples = |seq: &[u32], toks: &[u32]| {
        let mut ctx: Vec<u32> = seq[seq.len().saturating_sub(2)..].to_vec();
        let mut out = Vec::with_capacity(toks.len() * 2048);
        for &t in toks {
            let n = ctx.len();
            let prev = [
                n.checked_sub(1).map(|i| ctx[i]),
                n.checked_sub(2).map(|i| ctx[i]),
            ];
            out.extend(model::ple::embedding(
                &w,
                &model::ple::rows(&w.cfg, t, prev),
            ));
            ctx.push(t);
        }
        out
    };
    // feeds `seq[from .. to]` to the decoder's sequence in windows of 4, the MTP cache along
    let feed = |dec: &mut Decoder, seq: &[u32], from: usize, to: usize| {
        let mut pos = from;
        while pos < to {
            let n = (to - pos).min(4);
            dec.draft(seq[pos], pos as u32, 0).unwrap();
            let pl = ples(&seq[..pos], &seq[pos..pos + n]);
            dec.window(&seq[pos..pos + n], pos as u32, &pl, &vec![greedy; n])
                .unwrap();
            dec.accept(n as u32);
            pos += n;
        }
    };

    // ---- solo
    let solo = |dec: &mut Decoder, prompt: &[u32], depth: usize| -> Run {
        dec.reset().unwrap();
        for &t in prompt {
            dec.shortlist_add(t);
        }
        feed(dec, prompt, 0, np - 1);
        let mut seq = prompt.to_vec();
        let mut rounds = Vec::new();
        while seq.len() - np < n_gen {
            let t = Instant::now();
            let pos = seq.len() - 1;
            let (d, _) = dec.draft(seq[pos], pos as u32, depth).unwrap();
            let drafts: Vec<u32> = d.iter().map(|p| p.token).collect();
            let mut toks = vec![seq[pos]];
            toks.extend(&drafts);
            let pl = ples(&seq[..pos], &toks);
            let (o, _) = dec
                .window(&toks, pos as u32, &pl, &vec![greedy; toks.len()])
                .unwrap();
            let samples: Vec<u32> = o.iter().map(|p| p.token).collect();
            let tk = taken(&drafts, &samples);
            dec.accept(tk.len() as u32);
            for &t in &tk {
                dec.shortlist_add(t);
            }
            seq.extend(&tk);
            rounds.push((t.elapsed().as_secs_f64(), tk.len()));
        }
        Run {
            tokens: vec![seq[np..].to_vec()],
            rounds,
        }
    };
    let mut want: Vec<Vec<u32>> = Vec::new();
    let mut solo_rate = [0f64; 3];
    for depth in [2usize, 1, 3] {
        let mut both = Run {
            tokens: Vec::new(),
            rounds: Vec::new(),
        };
        for (i, p) in texts.iter().enumerate() {
            let r = solo(&mut dec, p, depth);
            r.report(&format!("solo d{depth} {}", names[i]));
            if depth == 2 {
                want.push(r.tokens[0].clone());
            } else {
                let n = want[i].len().min(r.tokens[0].len());
                assert_eq!(
                    r.tokens[0][..n],
                    want[i][..n],
                    "solo d{depth} {}: other tokens",
                    names[i]
                );
            }
            both.tokens.extend(r.tokens);
            // the two sessions one after the other: each without its own first rounds
            both.rounds.extend(r.rounds.into_iter().skip(WARM));
        }
        both.rounds.splice(0..0, vec![(0.0, 0); WARM]);
        solo_rate[depth - 1] = both.report(&format!("solo d{depth} in turn"));
    }

    // ---- pair: (drafts of the first, drafts of the second)
    let mut pair_rate = Vec::new();
    let mut bad = Vec::new();
    // (name, drafts made per sequence, drafts verified: fixed, or by the margins with this threshold
    // for a first draft)
    let arms: [(&str, usize, Verify); 5] = [
        ("d0 + d0", 0, Ok((0, 0))),
        ("d1 + d1", 1, Ok((1, 1))),
        ("d1 + d1, 2 drafted", 2, Ok((1, 1))),
        ("gated 0.5", 2, Err(0.5)),
        ("gated 0.2", 2, Err(0.2)),
    ];
    let m2: f32 = std::env::var("PAIR_M2").map_or(1.0, |v| v.parse().expect("PAIR_M2"));
    for (arm, d_max, verify) in arms {
        dec.reset().unwrap();
        for &t in texts.iter().flatten() {
            dec.shortlist_add(t);
        }
        feed(&mut dec, &texts[0], 0, k);
        dec.split_on().unwrap();
        let mut seqs: Vec<Vec<u32>> = texts.to_vec();
        // the prompts, 2 + 2 columns a window
        let mut pos = k;
        while pos < np - 1 {
            let n = (np - 1 - pos).min(2);
            let (a, b) = (&seqs[0], &seqs[1]);
            dec.draft_pair((a[pos], pos as u32), (b[pos], pos as u32), 0)
                .unwrap();
            let mut pl = ples(&a[..pos], &a[pos..pos + n]);
            pl.extend(ples(&b[..pos], &b[pos..pos + n]));
            dec.window_split(
                (&a[pos..pos + n], pos as u32),
                (&b[pos..pos + n], pos as u32),
                &pl,
                &vec![greedy; 2 * n],
            )
            .unwrap();
            dec.accept(n as u32);
            dec.accept_split(n as u32);
            pos += n;
        }
        let mut rounds = Vec::new();
        let (mut draft_s, mut ple_s, mut win_s) = (0f64, 0f64, 0f64);
        let mut shapes = std::collections::BTreeMap::<(usize, usize), usize>::new();
        while seqs.iter().any(|s| s.len() - np < n_gen) {
            let t = Instant::now();
            let (pa, pb) = (seqs[0].len() - 1, seqs[1].len() - 1);
            let (d, _) = dec
                .draft_pair((seqs[0][pa], pa as u32), (seqs[1][pb], pb as u32), d_max)
                .unwrap();
            let t_draft = t.elapsed().as_secs_f64();
            // Gated: a first draft gets its column when its margin reaches the threshold; a sequence
            // whose two drafts are sure takes the column the other one leaves.
            let (da, db) = verify.unwrap_or_else(|m1| {
                let sure = |q: usize| d[q][0].margin >= m1;
                let two = |q: usize| sure(q) && d[q][1].margin >= m2;
                match (sure(0), sure(1)) {
                    (true, true) => (1, 1),
                    (false, false) => (0, 0),
                    (true, false) => (1 + two(0) as usize, 0),
                    (false, true) => (0, 1 + two(1) as usize),
                }
            });
            *shapes.entry((da + 1, db + 1)).or_default() += 1;
            let drafts: Vec<Vec<u32>> = [da, db]
                .iter()
                .zip(&d)
                .map(|(&n, d)| d.iter().take(n).map(|p| p.token).collect())
                .collect();
            let cols: Vec<Vec<u32>> = (0..2)
                .map(|q| {
                    let mut c = vec![*seqs[q].last().unwrap()];
                    c.extend(&drafts[q]);
                    c
                })
                .collect();
            let t_ple = Instant::now();
            let mut pl = ples(&seqs[0][..pa], &cols[0]);
            pl.extend(ples(&seqs[1][..pb], &cols[1]));
            let (t_ple, t_win) = (t_ple.elapsed().as_secs_f64(), Instant::now());
            let (o, _) = dec
                .window_split(
                    (&cols[0], pa as u32),
                    (&cols[1], pb as u32),
                    &pl,
                    &vec![greedy; cols[0].len() + cols[1].len()],
                )
                .unwrap();
            if rounds.len() >= WARM {
                draft_s += t_draft;
                ple_s += t_ple;
                win_s += t_win.elapsed().as_secs_f64();
            }
            let samples: Vec<u32> = o.iter().map(|p| p.token).collect();
            let (sa, sb) = samples.split_at(cols[0].len());
            let (ta, tb) = (taken(&drafts[0], sa), taken(&drafts[1], sb));
            dec.accept(ta.len() as u32);
            dec.accept_split(tb.len() as u32);
            for &t in ta.iter().chain(&tb) {
                dec.shortlist_add(t);
            }
            seqs[0].extend(&ta);
            seqs[1].extend(&tb);
            rounds.push((t.elapsed().as_secs_f64(), ta.len() + tb.len()));
        }
        let r = Run {
            tokens: seqs.iter().map(|s| s[np..].to_vec()).collect(),
            rounds,
        };
        for (i, t) in r.tokens.iter().enumerate() {
            let n = want[i].len().min(t.len());
            let same = t[..n]
                .iter()
                .zip(&want[i])
                .take_while(|(a, b)| a == b)
                .count();
            if same != n {
                bad.push(format!(
                    "pair {arm}, {}: leaves the solo tokens at {same} of {n}",
                    names[i]
                ));
            }
        }
        let n = (r.rounds.len() - WARM) as f64 / 1e3;
        pair_rate.push((arm, r.report(&format!("pair {arm}"))));
        println!(
            "PAIR   ms per round: drafts {:.2}, PLE rows {:.2}, window {:.2}; windows by columns {shapes:?}",
            draft_s / n,
            ple_s / n,
            win_s / n
        );
    }
    if bad.is_empty() {
        println!("pair_rounds: every arm produced the solo depth-2 tokens");
    }
    let best = solo_rate.iter().cloned().fold(0.0, f64::max);
    for (arm, rate) in pair_rate {
        println!(
            "PAIR pair {arm}: {rate:.1} tok/s together = {:+.1} % against solo depth 2 in turn ({:.1}), {:+.1} % against the best solo depth ({best:.1})",
            100.0 * (rate / solo_rate[1] - 1.0),
            solo_rate[1],
            100.0 * (rate / best - 1.0)
        );
    }
    dec.destroy();
    dw.free(&g);
    assert!(bad.is_empty(), "{bad:#?}");
}
