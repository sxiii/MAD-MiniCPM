//! MiniCPM verify window vs plain steps, and the DSpark speculation round driver (phase 4).
//! `cargo test -p engine --release --test minicpm_spec -- --ignored --nocapture`
//!
//! `minicpm_win_parity`: the same tokens through plain steps and through verify windows (full and
//! partial accepts) must come out bit-identical — the window's columns are by design the same
//! arithmetic as the steps, lazy GDN commit included.
//!
//! `minicpm_spec_bench`: prompt (with per-token drafter inject) + speculation rounds; reports
//! tok/s against the 249 tok/s plain-step baseline and the acceptance profile.

use engine::minicpm::{MiniCpmDecoder, WIN_COLS};
use engine::minicpm_dspark::DsparkDrafter;
use engine::minicpm_spec::MiniCpmSpec;
use engine::sample::SampleParams;
use engine::weights::load;
use gpu::Gpu;

fn model_path() -> Option<std::path::PathBuf> {
    if let Ok(p) = std::env::var("MINICPM_GGUF") {
        return Some(std::path::PathBuf::from(p));
    }
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let p = root.join("MiniCPM-V-4_7-35B-A3B-IQ4_XS.gguf");
    p.exists().then_some(p)
}

fn drafter_path() -> Option<std::path::PathBuf> {
    if let Ok(p) = std::env::var("DSPARK_GGUF") {
        return Some(std::path::PathBuf::from(p));
    }
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let p = root.join("dspark-MiniCPM-V-4_7-35B-A3B-Q8_0.gguf");
    p.exists().then_some(p)
}

const PROMPT: &str = "The capital of France is";

#[test]
#[ignore = "needs the GPU"]
fn minicpm_win_parity() {
    let Some(path) = model_path() else {
        eprintln!("skip: MiniCPM GGUF not found");
        return;
    };
    let model = gguf::Model::open(&path).unwrap();
    let cfg = model::Config::from_gguf(&model).unwrap();
    assert!(cfg.minicpm, "not a qwen35moe model");
    let tok = tokenizer::Tokenizer::from_gguf(&model).unwrap();
    let ids = tok.encode(PROMPT, false);
    let prm = SampleParams::greedy();

    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &model, 1 << 30).unwrap();
    let mut dec = MiniCpmDecoder::new(
        &g, &dw, &model, 4096, cfg.rms_eps, cfg.rope_freq_base as f32, false,
    )
    .unwrap();

    // reference: plain steps over the prompt + 12 generated tokens
    dec.reset().unwrap();
    let mut out = dec.step(ids[0], 0, &prm).unwrap();
    for (i, &id) in ids.iter().enumerate().skip(1) {
        out = dec.step(id, i as u32, &prm).unwrap();
    }
    let mut plain = vec![out.token];
    let mut pos = ids.len() as u32;
    for _ in 0..16 {
        out = dec.step(*plain.last().unwrap(), pos, &prm).unwrap();
        plain.push(out.token);
        pos += 1;
    }
    eprintln!("plain:  {plain:?}");

    // windows: replay the prompt with steps, then run the reference's tokens through windows with
    // full / partial / empty accepts. The samples of every column must equal the plain steps'
    // (bit-identical by design), and the committed prefix must continue exactly.
    dec.reset().unwrap();
    let mut out = dec.step(ids[0], 0, &prm).unwrap();
    for (i, &id) in ids.iter().enumerate().skip(1) {
        out = dec.step(id, i as u32, &prm).unwrap();
    }
    assert_eq!(out.token, plain[0], "prompt replay differs");
    let mut taken: Vec<u32> = Vec::new();
    let mut src = 0usize; // index into `plain` of the window's column 0 (the open token)
    // accept pattern per window: full, partial 2, empty, full, partial 1, partial 3
    let pattern = [WIN_COLS, 2, 0, WIN_COLS, 1, 3];
    let mut pi = 0usize;
    while src + 5 < plain.len() && taken.len() < 12 {
        let cols: Vec<u32> = plain[src..src + WIN_COLS as usize].to_vec();
        let outs = dec.window(&cols, pos, &prm).unwrap();
        for (c, o) in outs.iter().enumerate() {
            assert_eq!(
                o.token, plain[src + c + 1],
                "window column {c} sample differs from the plain step"
            );
        }
        let n = pattern[pi % pattern.len()];
        pi += 1;
        dec.accept(n);
        // the window's first n columns join the sequence; the open token moves to plain[src + n]
        pos += n;
        src += n as usize;
        taken.extend_from_slice(&cols[..n as usize]);
    }
    assert_eq!(taken, plain[..taken.len()], "committed prefix differs from the plain run");
    eprintln!("window: {taken:?} (open token plain[{src}] = {} at pos {pos})", plain[src]);

    // flush + plain steps must continue exactly where the windows left off
    dec.flush().unwrap();
    let mut t = plain[src];
    let mut p2 = pos;
    while src + 1 < plain.len() {
        let out = dec.step(t, p2, &prm).unwrap();
        assert_eq!(out.token, plain[src + 1], "step after flush differs");
        t = out.token;
        p2 += 1;
        src += 1;
    }

    dec.destroy();
    dw.free(&g);
}

#[test]
#[ignore = "needs the GPU"]
fn minicpm_spec_bench() {
    let (Some(path), Some(dpath)) = (model_path(), drafter_path()) else {
        eprintln!("skip: MiniCPM or DSpark GGUF not found");
        return;
    };
    let model = gguf::Model::open(&path).unwrap();
    let cfg = model::Config::from_gguf(&model).unwrap();
    assert!(cfg.minicpm, "not a qwen35moe model");
    let dmodel = gguf::Model::open(&dpath).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&model).unwrap();
    let ids = tok.encode(PROMPT, false);
    let prm = SampleParams::greedy();

    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &model, 1 << 30).unwrap();
    let (dft, _) = load(&g, &dmodel, 1 << 28).unwrap();
    let dec = MiniCpmDecoder::new(
        &g, &dw, &model, 4096, cfg.rms_eps, cfg.rope_freq_base as f32, false,
    )
    .unwrap();
    let drafter = DsparkDrafter::new(&g, &model, &dw, &dmodel, &dft, 4096, false).unwrap();
    let mut spec = MiniCpmSpec::new(dec, drafter, vec![cfg.eos, cfg.pad]);

    // prompt: plain steps, each token's taps injected into the drafter's cache
    let mut out = spec.prompt_step(ids[0], 0, &prm).unwrap();
    for (i, &id) in ids.iter().enumerate().skip(1) {
        out = spec.prompt_step(id, i as u32, &prm).unwrap();
    }
    assert_eq!(out.token, 11751, "first prediction: expected 11751 (' Paris')");
    let mut generated = vec![out.token];
    let mut pos = ids.len() as u32;

    // warm-up rounds, then measure
    const N: u32 = 128;
    for _ in 0..4 {
        let anchor = *generated.last().unwrap();
        let r = spec.round(anchor, pos, &prm, pos).unwrap();
        pos += r.taken.len() as u32;
        generated.extend_from_slice(&r.taken);
        if generated.len() as u32 >= N {
            break;
        }
    }
    let t0 = std::time::Instant::now();
    while (generated.len() as u32) < N {
        let anchor = *generated.last().unwrap();
        let r = spec.round(anchor, pos, &prm, pos).unwrap();
        pos += r.taken.len() as u32;
        generated.extend_from_slice(&r.taken);
        if r.taken.iter().any(|&t| t == cfg.eos || t == cfg.pad) {
            break;
        }
    }
    let dt = t0.elapsed().as_secs_f64();
    let produced = generated.len() as u32;
    let tps = produced as f64 / dt;
    let st = &spec.stats;
    eprintln!(
        "bench: {produced} tokens in {:.3} s → {:.1} tok/s (ctx {pos}, {} rounds)",
        dt, tps, st.rounds
    );
    eprintln!(
        "acceptance: drafted {} accepted {} ({:.0}%), mean {:.2}/round, confirmed_at {:?}",
        st.drafted,
        st.accepted,
        100.0 * st.accepted as f64 / st.drafted.max(1) as f64,
        st.mean_taken(),
        st.confirmed_at
    );
    eprintln!(
        "time: draft {:.1} ms/round, window {:.1} ms/round, inject {:.1} ms/round",
        1e3 * st.draft_s / st.rounds.max(1) as f64,
        1e3 * st.window_s / st.rounds.max(1) as f64,
        1e3 * st.inject_s / st.rounds.max(1) as f64,
    );
    let text = tok.decode(&generated);
    eprintln!("text: {:?}", String::from_utf8_lossy(&text));
    assert!(tps > 249.0, "speculation must beat the 249 tok/s baseline, got {tps:.1}");

    spec.dec.destroy();
    spec.drafter.destroy();
    dw.free(&g);
    dft.free(&g);
}