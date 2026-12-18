//! TODO DF3: the DFlash2 drafter's input features of real engine output, for an offline replay.
//!
//!   cargo run -p engine --release --example dflash_taps -- --out DIR [--prompts copy,long,reason]
//!       [--seeds 1] [--n 512] [--ctx 131072] [--window 2048]
//!
//! Per prompt and seed: the prompt up to its last `window` tokens goes through prefill chunks, the rest
//! and the generated tokens through plain steps (the benchmark's sampling, so the text is what the
//! serving path emits with any draft source). After every step the residual after layers 19, 23, 27, 31
//! and 35 is read back (`Decoder::snapshots`) and its stream mean kept: the inputs of the drafter's
//! target layers 20 … 36. Written to `DIR/<prompt>-s<seed>.taps`:
//!   "DFTP", u32 version 1, u32 prompt tokens, u32 tokens, u32 first tapped position, u32 tapped
//!   positions, u32 feature width (10240); the token ids (u32); the feature rows (f32), one per position
//!   from the first tapped one to the last decoded one (the last token is sampled, not decoded).
//! `examples/dflash_replay` reads them. Workloads: `*.txt` as one user message, `*.json` as a chat
//! request (messages, tools, reasoning_effort).

use engine::decode::Decoder;
use engine::sample::{Mt19937, SampleParams};
use engine::weights::load;
use gpu::Gpu;
use std::io::Write;
use std::path::Path;
use std::time::Instant;

/// The drafter's target layers (`dflash.target_layers`): their inputs are the residuals after these - 1.
const TARGET_LAYERS: [usize; 5] = [20, 24, 28, 32, 36];

fn arg(a: &[String], name: &str, default: &str) -> String {
    a.iter()
        .position(|x| x == name)
        .and_then(|i| a.get(i + 1))
        .cloned()
        .unwrap_or_else(|| default.to_string())
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    const VALUES: [&str; 6] = ["--out", "--prompts", "--seeds", "--n", "--ctx", "--window"];
    let mut i = 1;
    while i < a.len() {
        assert!(VALUES.contains(&a[i].as_str()), "unknown option {}", a[i]);
        i += 2;
    }
    let out = arg(&a, "--out", "");
    assert!(!out.is_empty(), "--out DIR");
    let prompts = arg(&a, "--prompts", "copy,long,reason");
    let seeds: Vec<u32> = arg(&a, "--seeds", "1")
        .split(',')
        .map(|s| s.parse().expect("--seeds"))
        .collect();
    let n: usize = arg(&a, "--n", "512").parse().expect("--n");
    let ctx: u32 = arg(&a, "--ctx", "131072").parse().expect("--ctx");
    let window: usize = arg(&a, "--window", "2048").parse().expect("--window");
    std::fs::create_dir_all(&out).unwrap();

    let w = model::Weights::open(benchrun::default_model()).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let tpl = template::ChatTemplate::from_gguf(&w.model).unwrap();
    let one = |s: &str| {
        let v = tok.encode(s, true);
        assert_eq!(v.len(), 1, "{s}");
        v[0]
    };
    let eog = [one("<|im_end|>"), one("<|endoftext|>")];
    let render = |name: &str| -> Vec<u32> {
        let path = gguf::locate::workload(name).unwrap_or_else(|| panic!("no workload {name}"));
        let text = std::fs::read_to_string(&path).unwrap();
        let p = if path.extension().is_some_and(|e| e == "json") {
            let req: serde_json::Value = serde_json::from_str(&text).unwrap();
            let effort = req["reasoning_effort"]
                .as_str()
                .map(|s| template::Effort::parse(s).unwrap());
            tpl.render(
                &template::normalize_messages(&req["messages"]),
                req.get("tools"),
                effort,
                true,
            )
            .unwrap()
        } else {
            let msgs = serde_json::json!([{"role": "user", "content": text}]);
            tpl.render(&template::normalize_messages(&msgs), None, None, true)
                .unwrap()
        };
        tok.encode(&p, true)
    };

    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &w.model, 1 << 30).unwrap();
    let mut dec = Decoder::with_kv(
        &g,
        &dw,
        ctx,
        w.cfg.rms_eps,
        w.cfg.rope_freq_base as f32,
        false,
        true,
    )
    .unwrap();
    dec.enable_snapshots().unwrap();
    let pf = engine::decode::pf_max() as usize;
    let ple = |seq: &[u32], pos: usize| {
        let prev = [
            pos.checked_sub(1).map(|i| seq[i]),
            pos.checked_sub(2).map(|i| seq[i]),
        ];
        model::ple::embedding(&w, &model::ple::rows(&w.cfg, seq[pos], prev))
    };

    for name in prompts.split(',') {
        let ids = render(name);
        let np = ids.len();
        if np + n > ctx as usize {
            println!("{name}: {np} prompt tokens + {n} do not fit {ctx}, skipped");
            continue;
        }
        for &seed in &seeds {
            let t0 = Instant::now();
            dec.reset().unwrap();
            let mut rng = Mt19937::new(seed);
            let base = SampleParams::bench();
            let mut seq = ids.clone();
            // chunks while a full window of prompt tokens is still left for the tapped steps
            let w0_want = np.saturating_sub(window + 1);
            let mut pos = 0;
            while pos < w0_want {
                let c = pf.min(w0_want - pos);
                if !dec.prefill_fits(pos as u32, c as u32) {
                    break;
                }
                let ples: Vec<f32> = (pos..pos + c).flat_map(|p| ple(&seq, p)).collect();
                dec.prefill(&seq[pos..pos + c], pos as u32, &ples, false)
                    .unwrap();
                pos += c;
            }
            // what the chunks did not take goes through untapped quiet steps
            while pos < w0_want {
                dec.step_quiet(seq[pos], pos as u32, &ple(&seq, pos))
                    .unwrap();
                pos += 1;
            }
            let w0 = pos;
            let t_prompt = t0.elapsed().as_secs_f64();
            let mut feats: Vec<f32> = Vec::new();
            let mut stop = "length";
            loop {
                let e = ple(&seq, pos);
                if pos + 1 < np {
                    dec.step_quiet(seq[pos], pos as u32, &e).unwrap();
                } else {
                    let p = SampleParams {
                        rnd: rng.uniform(),
                        ..base
                    };
                    let (o, _) = dec.step(seq[pos], pos as u32, &e, &p).unwrap();
                    seq.push(o.token);
                }
                let sn = dec.snapshots().unwrap();
                for il in TARGET_LAYERS {
                    let r = &sn.res[il - 1];
                    feats.extend(
                        (0..2048).map(|i| (r[i] + r[2048 + i] + r[4096 + i] + r[6144 + i]) * 0.25),
                    );
                }
                pos += 1;
                if pos == seq.len() {
                    // the token just sampled is the last one: not decoded
                    unreachable!("a step past the sequence");
                }
                if pos + 1 == seq.len() && pos >= np {
                    if eog.contains(&seq[pos]) {
                        stop = "eog";
                        break;
                    }
                    if seq.len() - np == n {
                        break;
                    }
                }
            }
            let tapped = pos - w0;
            assert_eq!(feats.len(), tapped * 10240);
            assert_eq!(seq.len(), pos + 1);
            let path = Path::new(&out).join(format!("{name}-s{seed}.taps"));
            let mut f = std::io::BufWriter::new(std::fs::File::create(&path).unwrap());
            f.write_all(b"DFTP").unwrap();
            for v in [
                1u32,
                np as u32,
                seq.len() as u32,
                w0 as u32,
                tapped as u32,
                10240,
            ] {
                f.write_all(&v.to_le_bytes()).unwrap();
            }
            for t in &seq {
                f.write_all(&t.to_le_bytes()).unwrap();
            }
            for v in &feats {
                f.write_all(&v.to_le_bytes()).unwrap();
            }
            f.flush().unwrap();
            println!(
                "{name} seed {seed}: prompt {np} tok ({w0} through chunks, {:.1} s), {} generated ({stop}), \
                 {tapped} positions tapped, {:.1} s -> {}",
                t_prompt,
                seq.len() - np,
                t0.elapsed().as_secs_f64(),
                path.display()
            );
        }
    }
    dec.destroy();
}
