//! The MiniCPM-V 4.7 canvas on the MiniCPM engine (phase 6): one image through the SoViT tower
//! into `MiniCpmDecoder` — M-RoPE position table (`set_positions`) plus external embedding rows
//! (`step_row`) — and the decode continuing from the canvas exactly like the fp32 CPU oracle
//! (`reference::minicpm`'s `step_row`) does. Also: the GPU tower's rows decode like the oracle's,
//! wrong positions demonstrably change the decode (the table is really consumed), and
//! `MiniCpmSpec::prompt_cells` drives the same canvas through the speculation driver.
//! `cargo test -p engine --release --test minicpmv_vit_llm -- --ignored --nocapture --test-threads=1`
//!
//! The geometry itself is unit-tested in `vision::minicpmv` (`canvas_pos`); here a single-tile
//! image keeps the CPU tower cheap — multi-tile canvases are covered by the geometry tests and
//! `reference/tests/minicpmv_vit.rs`.

use engine::minicpm::MiniCpmDecoder;
use engine::minicpm_dspark::DsparkDrafter;
use engine::minicpm_spec::MiniCpmSpec;
use engine::minicpmv_img::{assemble, content_id, Sep};
use engine::sample::SampleParams;
use engine::weights::load;
use gpu::Gpu;
use reference::dump;
use reference::minicpm::{MiniRef, MiniState};
use reference::minicpmv_vit::Vit47 as RefVit47;
use reference::ops::Act;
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

/// CPU-side sanity: where the test looks for its files.
#[test]
fn locate_files() {
    let (model, mmp) = (model_path(), mmp_path());
    println!("model: {model:?}\nmmproj: {mmp:?}");
    assert!(model.is_some() && mmp.is_some(), "the checkout's model files");
}

#[test]
#[ignore = "needs the GPU"]
fn canvas_prompt() {
    let (Some(mpath), Some(mppath)) = (model_path(), mmp_path()) else {
        eprintln!("skip: model {:?} or mmproj {:?} not found", model_path(), mmp_path());
        return;
    };
    let model = gguf::Model::open(&mpath).unwrap();
    let cfg = model::Config::from_gguf(&model).unwrap();
    assert!(cfg.minicpm, "not a qwen35moe model");
    let tok = tokenizer::Tokenizer::from_gguf(&model).unwrap();
    let ids = tok.encode("The capital of France is", false);
    let mm = gguf::Model::open(&mppath).unwrap();
    let cfg47 = Config47::from_gguf(&mm).unwrap();

    // one 224² tile: overview only, no slices
    let (w_px, h_px) = (224usize, 224usize);
    let rgb = synthetic(w_px, h_px);
    let rt = RefVit47::new(&mm, Act::F32).unwrap();
    let tiles: Vec<Vec<f32>> = rt
        .forward_image(&rgb, w_px, h_px, None)
        .into_iter()
        .map(|t| t.embd)
        .collect();
    let plan = slice_plan(&cfg47, Size { w: w_px, h: h_px });
    // ratio ≤ 1: one tile, the overview resized up to the image budget (448²)
    assert!(
        plan.slices.is_empty()
            && plan.overview == Size {
                w: cfg47.image_size,
                h: cfg47.image_size
            },
        "a small square image is one tile at the image budget"
    );
    let sep = Sep::load(&mm, cfg47.proj);

    // the prompt: text, <vision start>, the canvas cells, <vision end>, text
    let post = [198u32, 74455];
    let at = ids.len() + 1; // the first cell: VISION_START sits at pos_0 − 1
    let pos_0 = at as u32;
    let cv = assemble(&cfg47, &plan, &tiles, &sep, pos_0, content_id(w_px, h_px, &rgb));
    let cells_side = cfg47.image_size / cfg47.align();
    assert_eq!(
        cv.n_tokens,
        cells_side * cells_side + 1,
        "one {}×{}-cell tile + the </image> row",
        cells_side,
        cells_side
    );
    assert_eq!(cv.pos.len(), cv.n_tokens);

    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &model, 1 << 30).unwrap();
    let mut dec = MiniCpmDecoder::new(
        &g, &dw, &model, CTX, cfg.rms_eps, cfg.rope_freq_base as f32, false,
    )
    .unwrap();
    let prm = SampleParams::greedy();

    // one full prompt through the decoder (optional M-RoPE for the canvas) + greedy generation
    let run = |dec: &mut MiniCpmDecoder, rows: &[f32], mrope: bool, n_gen: u32| -> (Vec<f32>, Vec<u32>) {
        dec.reset().unwrap();
        dec.step(ids[0], 0, &prm).unwrap();
        for (i, &id) in ids.iter().enumerate().skip(1) {
            dec.step(id, i as u32, &prm).unwrap();
        }
        dec.step(VISION_START, ids.len() as u32, &prm).unwrap();
        if mrope {
            dec.set_positions(at as u32, &cv.pos, at as u32 + cv.n_pos);
        }
        // the canvas cells' samples are meaningless; the rows are what they carry
        for (i, row) in rows.chunks(2048).enumerate() {
            dec.step_row(row, 0, (at + i) as u32, &prm).unwrap();
        }
        let mut cell = (at + rows.len() / 2048) as u32;
        let mut out = dec.step(VISION_END, cell, &prm).unwrap();
        cell += 1;
        for &t in &post {
            out = dec.step(t, cell, &prm).unwrap();
            cell += 1;
        }
        let logits = dec.logits().unwrap();
        let mut gen_toks = vec![out.token];
        for pos in cell..cell + n_gen.saturating_sub(1) {
            out = dec.step(*gen_toks.last().unwrap(), pos, &prm).unwrap();
            gen_toks.push(out.token);
        }
        (logits, gen_toks)
    };

    // 1. the oracle rows at the canvas positions vs the fp32 CPU reference
    let (lg, gen_toks) = run(&mut dec, &cv.rows, true, 4);
    let rw = model::minicpm::MiniWeights::open(&mpath).unwrap();
    let r = MiniRef::new(&rw);
    let mut st = MiniState::new(&rw);
    for &id in &ids {
        r.step(&mut st, id);
    }
    r.step(&mut st, VISION_START);
    for (i, row) in cv.rows.chunks(2048).enumerate() {
        r.step_row(&mut st, row, cv.pos[i]);
    }
    r.step(&mut st, VISION_END);
    for &t in &post[..post.len() - 1] {
        r.step(&mut st, t);
    }
    // the last prompt token's logits: the oracle's first prediction
    let want = r.step(&mut st, post[post.len() - 1]);
    let (kl, rel) = (dump::kl_logits(&lg, &want), dump::diff(&lg, &want).rel_l2);
    println!(
        "{} cells (canvas): GPU vs fp32 oracle KL {kl:.2e}, rel-L2 {rel:.2e}; top-1 {} / {}",
        cv.n_tokens,
        dump::argmax(&lg),
        dump::argmax(&want)
    );
    assert!(kl < 0.1 && rel < 5e-2, "canvas prompt logits");
    assert!(gen_toks.iter().all(|&t| t != cfg.eos && t != cfg.pad), "degenerate generation");

    // 2. the identity positions instead of the canvas: the decode must change (the table is consumed)
    let (lg_bad, _) = run(&mut dec, &cv.rows, false, 0);
    let kl_bad = dump::kl_logits(&lg_bad, &want);
    println!("identity positions instead of (t, y, x): KL {kl_bad:.2e}");
    assert!(
        kl_bad > 10.0 * kl.max(1e-3),
        "the M-RoPE positions did not reach the decode (KL {kl_bad:.2e} vs {kl:.2e})"
    );

    // 3. the GPU tower's rows for the same tile: the server's tile pipeline — resize to the
    // overview, normalise — and the same logits within the tower noise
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
    let mut vt = engine::vit47::Vit47::new(&g, &mm, 2048).unwrap();
    let gpu_rows = vt.encode(&g, &px).unwrap();
    let (lg2, gen_toks2) = run(&mut dec, &gpu_rows, true, 4);
    println!(
        "with the GPU tower's rows: vs fp32 oracle KL {:.2e}, rel-L2 {:.2e}, same tokens: {}",
        dump::kl_logits(&lg2, &want),
        dump::diff(&lg2, &want).rel_l2,
        gen_toks2 == gen_toks
    );
    assert!(dump::kl_logits(&lg2, &want) < 0.5, "GPU tower canvas logits");
    assert_eq!(gen_toks2, gen_toks, "the tower rows changed the decode");
    vt.destroy(&g);

    // 4. the speculation driver: prompt_cells drives the same canvas, the trunk tokens must not move
    let Some(dpath) = drafter_path() else {
        eprintln!("skip spec section: DSpark GGUF not found");
        return;
    };
    let dmodel = gguf::Model::open(&dpath).unwrap();
    let (dft, _) = load(&g, &dmodel, 1 << 28).unwrap();
    let drafter = DsparkDrafter::new(&g, &model, &dw, &dmodel, &dft, CTX, false).unwrap();
    let mut spec = MiniCpmSpec::new(dec, drafter, vec![cfg.eos, cfg.pad]);
    spec.prompt_step(ids[0], 0, &prm).unwrap();
    for (i, &id) in ids.iter().enumerate().skip(1) {
        spec.prompt_step(id, i as u32, &prm).unwrap();
    }
    spec.prompt_step(VISION_START, ids.len() as u32, &prm).unwrap();
    spec.prompt_cells(at as u32, &cv.rows, &cv.pos, at as u32 + cv.n_pos, &prm).unwrap();
    let mut cell = (at + cv.n_tokens) as u32;
    let mut out = spec.prompt_step(VISION_END, cell, &prm).unwrap();
    cell += 1;
    for &t in &post {
        out = spec.prompt_step(t, cell, &prm).unwrap();
        cell += 1;
    }
    let mut spec_gen = vec![out.token];
    let mut pos = cell;
    while spec_gen.len() < gen_toks.len() {
        let anchor = *spec_gen.last().unwrap();
        let round = spec.round(anchor, pos, &prm, pos).unwrap();
        pos += round.taken.len() as u32;
        spec_gen.extend_from_slice(&round.taken);
        if round.taken.iter().any(|&t| t == cfg.eos || t == cfg.pad) {
            break;
        }
    }
    let st = &spec.stats;
    println!(
        "spec: {spec_gen:?} vs plain {gen_toks:?}; acceptance {:.0}% ({} rounds)",
        100.0 * st.accepted as f64 / st.drafted.max(1) as f64,
        st.rounds
    );
    assert_eq!(
        spec_gen.get(..gen_toks.len()),
        Some(gen_toks.as_slice()),
        "speculation changed the tokens"
    );
}

/// Phase 6 step 5: the speculation driver over a canvas prompt — the drafter's taps see the image
/// cells, and the question is whether its acceptance survives the image context. Runs the same
/// rounds after a text-only prompt (the baseline) and after the canvas prompt, and reports both.
/// `cargo test -p engine --release --test minicpmv_vit_llm canvas_spec_bench -- --ignored --nocapture`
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
    // (tok/s over the rounds, acceptance %, rounds, final ctx)
    let bench = |with_image: bool| -> (f64, f64, u64, u32) {
        let dec = MiniCpmDecoder::new(
            &g, &dw, &model, CTX, cfg.rms_eps, cfg.rope_freq_base as f32, false,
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
        (
            produced as f64 / dt,
            100.0 * st.accepted as f64 / st.drafted.max(1) as f64,
            st.rounds,
            pos,
        )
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
}