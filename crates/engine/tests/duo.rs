//! Two generations on one decoder (TODO MA3): each on its own resident sequence, sharing every
//! window while both produce tokens ([`engine::spec::Duo`]).
//!
//! `two_agents_equal_solo` — every job's tokens and first-token logits (bit for bit) are those of
//! the same job alone: greedy and sampled with a seed per job, drafts spoiled on one side, one job
//! stopped by its callback, one much shorter than the other, one that arrives with a long prompt
//! while the other produces tokens, suffix drafts — each with the card shared from the first token
//! on (`Duo::long` = 0), and once with the serving schedule.
//!
//! Q8_0 cells, 2 × 65536 (`KV_HOT=4096 KV_SLOTS=2048`: rings of 4,096 cells; `DUO_CTX=262144`: the
//! route's rings). `cargo test -p engine --release --test duo -- --ignored --nocapture`

use engine::decode::Decoder;
use engine::sample::{Mt19937, N_VOCAB, SampleParams};
use engine::spec::suffix::SuffixPolicy;
use engine::spec::{Config, Depth, Duo, Gen, Generated, Phase, Session, generate_in};
use engine::weights::load;
use gpu::Gpu;
use std::time::Instant;

/// One request of a case.
#[derive(Clone)]
struct Job {
    name: &'static str,
    prompt: Vec<u32>,
    n: usize,
    /// Sampled with this seed (`None` = greedy).
    seed: Option<u32>,
    /// Its drafts are spoiled in two rounds of three.
    spoil: bool,
    /// Its callback ends it after this many tokens.
    stop: Option<usize>,
    suffix: Option<SuffixPolicy>,
}

#[allow(clippy::ptr_arg)]
fn spoil(r: usize, d: &mut Vec<u32>) {
    let i = r % (d.len() + 1);
    if i < d.len() {
        d[i] = (d[i] + 1 + (r as u32 * 7919) % (N_VOCAB - 1)) % N_VOCAB;
    }
}

fn config<'a>(
    j: &Job,
    eog: &'a [u32],
    tamper: &'a mut dyn FnMut(usize, &mut Vec<u32>),
    on: &'a mut dyn FnMut(&[u32]) -> bool,
) -> Config<'a> {
    Config {
        n: j.n,
        depth: Depth::SERVING,
        suffix: j.suffix,
        images: &[],
        params: match j.seed {
            Some(_) => SampleParams::bench(),
            None => SampleParams::greedy(),
        },
        eog,
        tamper: if j.spoil { Some(tamper) } else { None },
        first_logits: true,
        prompt_window: true,
        prefill: true,
        ckpt_every: 2048,
        ckpt_gen: 64,
        park: 3,
        on_tokens: Some(on),
        cancel: None,
        round_log: false,
    }
}

/// Logits that differ in their bits, and whether the tokens are the same.
fn same(a: &Generated, b: &Generated) -> (usize, bool) {
    let d = match (&a.first_logits, &b.first_logits) {
        (Some(x), Some(y)) => (x.iter().zip(y))
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count(),
        (None, None) => 0,
        _ => usize::MAX,
    };
    (d, a.tokens == b.tokens)
}

#[test]
#[ignore = "needs the GPU"]
fn two_agents_equal_solo() {
    let w = model::Weights::open(gguf::locate::model_path()).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let tpl = template::ChatTemplate::from_gguf(&w.model).unwrap();
    let one = |s: &str| tok.encode(s, true)[0];
    let eog = [one("<|im_end|>"), one("<|endoftext|>")];
    let chat = |user: &str| {
        let msgs = serde_json::json!([{"role": "user", "content": user}]);
        let p = tpl
            .render(&template::normalize_messages(&msgs), None, None, true)
            .unwrap();
        tok.encode(&p, true)
    };
    let file =
        |f: &str, chars: usize| -> String { gguf::locate::prompt(f).chars().take(chars).collect() };
    let job = |name: &'static str, prompt: Vec<u32>, n: usize| Job {
        name,
        prompt,
        n,
        seed: None,
        spoil: false,
        stop: None,
        suffix: None,
    };
    let copy = job("copy", chat(&file("copy.txt", usize::MAX)), 128);
    let reason = job("reason", chat(&file("reason.txt", usize::MAX)), 128);
    let head = job("long-head", chat(&file("long.txt", 9000)), 160);
    let long = job("long-24k", chat(&file("long.txt", 24_000)), 96);
    // (case, first job, second job, tokens of the first before the second arrives)
    let cases: Vec<(&str, Job, Job, usize)> = vec![
        ("greedy", copy.clone(), reason.clone(), 0),
        (
            "sampled",
            Job {
                seed: Some(11),
                ..reason.clone()
            },
            Job {
                seed: Some(12),
                ..head.clone()
            },
            0,
        ),
        (
            "spoiled drafts",
            Job {
                spoil: true,
                ..reason.clone()
            },
            copy.clone(),
            0,
        ),
        (
            "one stopped",
            Job {
                stop: Some(20),
                ..copy.clone()
            },
            Job {
                seed: Some(5),
                ..reason.clone()
            },
            0,
        ),
        (
            "one short",
            head.clone(),
            Job {
                n: 24,
                ..reason.clone()
            },
            16,
        ),
        (
            "a prompt beside rounds",
            Job {
                n: 256,
                seed: Some(3),
                ..reason.clone()
            },
            long.clone(),
            40,
        ),
        // the serving schedule: the prompt behind a generation waits until that one is long
        (
            "a long answer first",
            Job {
                n: 640,
                seed: Some(7),
                ..reason.clone()
            },
            long.clone(),
            40,
        ),
        (
            "suffix drafts",
            Job {
                suffix: Some(SuffixPolicy::uniform(8)),
                n: 192,
                ..copy.clone()
            },
            Job {
                suffix: Some(SuffixPolicy::uniform(8)),
                seed: Some(9),
                ..head.clone()
            },
            16,
        ),
    ];
    let total: u32 = std::env::var("DUO_CTX").map_or(131072, |v| v.parse().unwrap());
    let (ctx, hot) = engine::decode::seq_room(total, true, 2);
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &w.model, 1 << 30).unwrap();
    let c = &w.cfg;
    let (eps, base) = (c.rms_eps, c.rope_freq_base as f32);
    let mut dec = Decoder::with_seqs(&g, &dw, ctx, eps, base, false, true, hot, false, 2).unwrap();
    dec.prefill_alloc().unwrap();
    let ids = engine::spec::draft_vocab(&eog, 40960 - eog.len());
    dec.set_shortlist(&ids, 8192).unwrap();
    println!("two_agents_equal_solo: 2 sequences of {ctx} cells, {hot} on the card each");
    let mut failed = Vec::new();
    for (case, ja, jb, delay) in &cases {
        // each job alone
        let solo: Vec<(Generated, f64)> = [ja, jb]
            .iter()
            .map(|j| {
                let mut rng = j.seed.map(Mt19937::new);
                let (mut seen, mut t) = (0, spoil);
                let mut on = |t: &[u32]| {
                    seen += t.len();
                    j.stop.is_none_or(|s| seen < s)
                };
                let t0 = Instant::now();
                let mut alone = Session::for_decoder(&dec);
                let out = generate_in(
                    &w,
                    &mut dec,
                    &mut alone,
                    &j.prompt,
                    rng.as_mut(),
                    config(j, &eog, &mut t, &mut on),
                )
                .unwrap();
                alone.destroy(&mut dec);
                (out, t0.elapsed().as_secs_f64())
            })
            .collect();
        // ... and together
        let mut sess = Session::for_decoder(&dec);
        let (mut ra, mut rb) = (ja.seed.map(Mt19937::new), jb.seed.map(Mt19937::new));
        let (mut seen_a, mut seen_b) = (0, 0);
        let (mut ta, mut tb) = (spoil, spoil);
        let mut on_a = |t: &[u32]| {
            seen_a += t.len();
            ja.stop.is_none_or(|s| seen_a < s)
        };
        let mut on_b = |t: &[u32]| {
            seen_b += t.len();
            jb.stop.is_none_or(|s| seen_b < s)
        };
        let (sa, mut ha) = config(ja, &eog, &mut ta, &mut on_a).split(ra.as_mut());
        let (sb, mut hb) = config(jb, &eog, &mut tb, &mut on_b).split(rb.as_mut());
        let t0 = Instant::now();
        let mut duo = Duo::default();
        if *case != "a long answer first" {
            // share the card from the first token on
            duo.long = 0;
        }
        let mut ga = Gen::start(&w, &mut dec, &mut sess, &ja.prompt, sa).unwrap();
        while ga.phase() != Phase::Done && (ga.phase() == Phase::Prompt || ga.produced() < *delay) {
            duo.step_one(&mut dec, &mut sess, &mut ga, &mut ha).unwrap();
        }
        let mut out: [Option<Generated>; 2] = [None, None];
        let (mut a, mut b) = (Some(ga), None);
        if a.as_ref().is_some_and(|g| g.phase() != Phase::Done) {
            let first = a.as_ref().unwrap();
            b = Some(Gen::start_beside(&w, &mut dec, &mut sess, first, &jb.prompt, sb).unwrap());
        }
        let (mut shared, mut steps) = (0, 0);
        while a.is_some() || b.is_some() {
            if let (Some(x), None) = (a.as_ref(), b.as_ref())
                && x.phase() == Phase::Done
            {
                // the first was over before the second could start beside it
                out[0] = Some(
                    duo.finish(&mut dec, &mut sess, a.take().unwrap(), None)
                        .unwrap(),
                );
                b = Some(Gen::start(&w, &mut dec, &mut sess, &jb.prompt, sb).unwrap());
                continue;
            }
            match (a.as_mut(), b.as_mut()) {
                (Some(x), Some(y)) => {
                    shared += usize::from((x.phase(), y.phase()) == (Phase::Rounds, Phase::Rounds));
                    duo.step(&mut dec, &mut sess, (x, &mut ha), (y, &mut hb))
                }
                (Some(x), None) => duo.step_one(&mut dec, &mut sess, x, &mut ha),
                (None, Some(y)) => duo.step_one(&mut dec, &mut sess, y, &mut hb),
                (None, None) => unreachable!(),
            }
            .unwrap();
            steps += 1;
            if a.as_ref().is_some_and(|g| g.phase() == Phase::Done) {
                let done = a.take().unwrap();
                out[0] = Some(duo.finish(&mut dec, &mut sess, done, b.as_ref()).unwrap());
            }
            if b.as_ref().is_some_and(|g| g.phase() == Phase::Done) {
                let done = b.take().unwrap();
                out[1] = Some(duo.finish(&mut dec, &mut sess, done, a.as_ref()).unwrap());
            }
        }
        let span = t0.elapsed().as_secs_f64();
        sess.destroy(&mut dec);
        let alone: f64 = solo.iter().map(|s| s.1).sum();
        let n: usize = out.iter().flatten().map(|o| o.tokens.len()).sum();
        println!(
            "two_agents {case}: {n} tokens in {span:.2} s together ({steps} steps, {shared} shared rounds), {alone:.2} s one after the other ({:+.1} %)",
            100.0 * (span / alone - 1.0)
        );
        for (q, j) in [ja, jb].iter().enumerate() {
            let (o, s) = (out[q].as_ref().unwrap(), &solo[q].0);
            let eq = same(o, s);
            let st = &o.stats;
            println!(
                "  {:<10} prompt {:>5} tokens {:>3} (alone {:>3}) rounds {:>3} + {:>2} steps, accepted {}/{}, first token {:>6.1} ms (alone {:>6.1}), \
                 seq {} resume {:<10} logits differing {} tokens equal {}",
                j.name,
                j.prompt.len(),
                o.tokens.len(),
                s.tokens.len(),
                st.rounds,
                st.plain_steps,
                st.accepted,
                st.drafted,
                1e3 * st.first_s,
                1e3 * s.stats.first_s,
                st.seq,
                st.resume.as_str(),
                eq.0,
                eq.1
            );
            if eq != (0, true) || o.eog != s.eog {
                failed.push(format!("{case}: {} is not what it is alone", j.name));
            }
        }
        // (with short chunks the first job may be over before the second one's prompt is in)
        if shared == 0 && *delay != 40 {
            failed.push(format!("{case}: no shared round"));
        }
    }
    dec.destroy();
    dw.free(&g);
    assert!(failed.is_empty(), "{failed:#?}");
}
