//! The MiniCPM-V canvas through the speculation driver (phase 6 step 5): the drafter's taps see
//! the image cells, and the question is whether its acceptance survives the image context. Runs
//! the same rounds after a text-only prompt (the baseline) and after the canvas prompt, and
//! reports both. Its own test binary on purpose: the runs below load the 17.4 GiB weights, and
//! a leaking neighbour test (panic paths free nothing) must not OOM this one.
//! `cargo test -p engine --release --test minicpmv_canvas_bench -- --ignored --nocapture`
//!
//! Correctness is bounded by the window verify (a bad draft can only cost acceptance), so the
//! test only requires the rounds to run; the acceptance numbers are for eyeballing.

use engine::minicpm::MiniCpmDecoder;
use engine::minicpm_dspark::DsparkDrafter;
use engine::minicpm_spec::MiniCpmSpec;
use engine::minicpmv_img::{assemble, content_id, Sep};
use engine::sample::SampleParams;
use engine::weights::load;
use gpu::Gpu;
use std::path::{Path, PathBuf};
use vision::minicpmv::{slice_plan, Config47, Size};
use vision::prep::Pixels;
use vision::{Grid, VISION_END, VISION_START};

const CTX: u32 = 4096;

/// The repo's convention (as `minicpm.rs`): an env override, then the checkout's root.
fn find(env_key: &str, file: &str) -> Option<PathBuf> {
    if let Ok(p) = std::env::var(env_key) {
        return Some(PathBuf::from(p));
    }
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").join(file);
    p.exists().then_some(p)
}

fn model_path() -> Option<PathBuf> {
    find("MINICPM_GGUF", "MiniCPM-V-4_7-35B-A3B-IQ4_XS.gguf")
}

fn mmp_path() -> Option<PathBuf> {
    find("MMPROJ", "mmproj-model-f16.gguf")
}

fn drafter_path() -> Option<PathBuf> {
    find("DSPARK_GGUF", "dspark-MiniCPM-V-4_7-35B-A3B-Q8_0.gguf")
}

/// Deterministic noise, as the tower parity test.
fn synthetic(w: usize, h: usize) -> Vec<u8> {
    let mut s = 0x0123_4567_89ab_cdefu64;
    let mut next = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (s >> 33) as f32 / (1u64 << 31) as f32
    };
    (0..w * h * 3)
        .map(|_| ((next() * 256.0).floor().clamp(0.0, 255.0)) as u8)
        .collect()
}

#[test]
#[ignore = "needs the GPU"]
fn canvas_spec_bench() {
    let (Some(mpath), Some(mppath), Some(dpath)) = (model_path(), mmp_path(), drafter_path()) else {
        eprintln!(
            "skip: model {:?}, mmproj {:?} or DSpark {:?} not found",
            model_path(),
            mmp_path(),
            drafter_path()
        );
        return;
    };
    let model = gguf::Model::open(&mpath).unwrap();
    let cfg = model::Config::from_gguf(&model).unwrap();
    assert!(cfg.minicpm, "not a qwen35moe model");
    let tok = tokenizer::Tokenizer::from_gguf(&model).unwrap();
    let ids = tok.encode("The capital of France is", false);
    let mm = gguf::Model::open(&mppath).unwrap();
    let cfg47 = Config47::from_gguf(&mm).unwrap();
    let dmodel = gguf::Model::open(&dpath).unwrap();

    // the canvas rows: the GPU tower on the 224² synthetic tile, through the server's tile
    // pipeline (resize to the plan's overview, then normalise)
    let (w_px, h_px) = (224usize, 224usize);
    let rgb = synthetic(w_px, h_px);
    let plan = slice_plan(&cfg47, Size { w: w_px, h: h_px });
    assert!(plan.slices.is_empty(), "a small square image is one tile");
    let sep = Sep::load(&mm, cfg47.proj);
    let at = ids.len() + 1;
    let ov = plan.overview;
    let resized = vision::prep::resize(&rgb, w_px, h_px, ov.w, ov.h);
    let mut data = vec![0f32; resized.len()];
    for (o, p) in data.chunks_exact_mut(3).zip(resized.chunks_exact(3)) {
        for ch in 0..3 {
            o[ch] = (p[ch] as f32 / 255.0 - cfg47.mean[ch]) / cfg47.std[ch];
        }
    }
    let px = Pixels {
        grid: Grid {
            nx: (ov.w / cfg47.align()) as u32,
            ny: (ov.h / cfg47.align()) as u32,
        },
        w: ov.w,
        h: ov.h,
        data,
    };

    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &model, 1 << 30).unwrap();
    let (dft, _) = load(&g, &dmodel, 1 << 28).unwrap();
    let mut vt = engine::vit47::Vit47::new(&g, &mm, 2048).unwrap();
    let gpu_rows = vt.encode(&g, &px).unwrap();
    vt.destroy(&g);
    let cv = assemble(
        &cfg47,
        &plan,
        std::slice::from_ref(&gpu_rows),
        &sep,
        at as u32,
        content_id(w_px, h_px, &rgb),
    );
    let cells_side = cfg47.image_size / cfg47.align();
    assert_eq!(cv.n_tokens, cells_side * cells_side + 1);

    let prm = SampleParams::greedy();
    const N: u32 = 64;

    // one spec run: prompt (with or without the canvas) + rounds until N tokens; reports
    // (tok/s over the rounds, acceptance %, rounds, final ctx). The run's decoder and drafter
    // are destroyed before returning — the second run must fit the same card.
    let bench = |with_image: bool| -> (f64, f64, u64, u32) {
        let dec = MiniCpmDecoder::new(
            &g, &dw, &model, CTX, cfg.rms_eps, cfg.rope_freq_base as f32, false, 1,
        )
        .unwrap();
        let drafter = DsparkDrafter::new(&g, &model, &dw, &dmodel, &dft, CTX, false).unwrap();
        let mut spec = MiniCpmSpec::new(dec, drafter, vec![cfg.eos, cfg.pad]);
        let mut out = spec.prompt_step(ids[0], 0, &prm).unwrap();
        for (i, &id) in ids.iter().enumerate().skip(1) {
            out = spec.prompt_step(id, i as u32, &prm).unwrap();
        }
        let mut cell = ids.len() as u32;
        let first;
        if with_image {
            spec.prompt_step(VISION_START, ids.len() as u32, &prm).unwrap();
            spec.prompt_cells(at as u32, &cv.rows, &cv.pos, at as u32 + cv.n_pos, &prm).unwrap();
            cell = (at + cv.n_tokens) as u32;
            first = spec.prompt_step(VISION_END, cell, &prm).unwrap().token;
            cell += 1;
        } else {
            first = out.token;
        }
        let mut generated = vec![first];
        let t0 = std::time::Instant::now();
        let mut pos = cell;
        while (generated.len() as u32) < N {
            let anchor = *generated.last().unwrap();
            let round = spec.round(anchor, pos, &prm, pos).unwrap();
            pos += round.taken.len() as u32;
            generated.extend_from_slice(&round.taken);
            if round.taken.iter().any(|&t| t == cfg.eos || t == cfg.pad) {
                break;
            }
        }
        let dt = t0.elapsed().as_secs_f64();
        let produced = generated.len() as u32;
        let st = &spec.stats;
        let (tps, acc, rounds) = (
            produced as f64 / dt,
            100.0 * st.accepted as f64 / st.drafted.max(1) as f64,
            st.rounds,
        );
        // free the card for the next run (the decoder and the drafter hold ~2.6 GiB together)
        let MiniCpmSpec { dec, drafter, .. } = spec;
        dec.destroy();
        drafter.destroy();
        (tps, acc, rounds, pos)
    };

    let (tps_txt, acc_txt, rounds_txt, ctx_txt) = bench(false);
    let (tps_img, acc_img, rounds_img, ctx_img) = bench(true);
    println!(
        "text-only: {tps_txt:.1} tok/s, acceptance {acc_txt:.0}% over {rounds_txt} rounds (ctx {ctx_txt})"
    );
    println!(
        "canvas:    {tps_img:.1} tok/s, acceptance {acc_img:.0}% over {rounds_img} rounds (ctx {ctx_img})"
    );
    assert!(rounds_img > 0, "no rounds ran");
    dw.free(&g);
    dft.free(&g);
}