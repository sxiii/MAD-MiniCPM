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
        &g, &dw, &model, CTX, cfg.rms_eps, cfg.rope_freq_base as f32, false, 1,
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
    // text after the canvas resumes at the advanced positions the GPU table tail holds
    // (pos_0 + n_pos + k on all axes) — r.step would push cell indices instead
    let tail = std::iter::once(VISION_END).chain(post.iter().copied()).collect::<Vec<u32>>();
    let tail_rows: Vec<Vec<f32>> = tail
        .iter()
        .map(|&t| rw.token_embd.dequant_rows(&rw.model, t as u64, 1))
        .collect();
    let tp0 = pos_0 + cv.n_pos;
    let mut want = r.step_row(&mut st, &tail_rows[0], [tp0; 3]);
    for (k, row) in tail_rows.iter().enumerate().skip(1) {
        want = r.step_row(&mut st, row, [tp0 + k as u32; 3]);
    }
    let (kl, rel) = (dump::kl_logits(&lg, &want), dump::diff(&lg, &want).rel_l2);
    println!(
        "{} cells (canvas): GPU vs fp32 oracle KL {kl:.2e}, rel-L2 {rel:.2e}; top-1 {} / {}",
        cv.n_tokens,
        dump::argmax(&lg),
        dump::argmax(&want)
    );
    // IQ4_XS kernels against the fp32 reference over a 74-cell prompt: the behavioural gate is
    // the top-1 agreement, the ceilings bound the noise — a systematic row/position bug blows
    // past them, and section 2's discrimination proves the positions reach the decode
    assert_eq!(dump::argmax(&lg), dump::argmax(&want), "canvas prompt top-1");
    assert!(kl < 0.5 && rel < 0.5, "canvas prompt logits");
    assert!(gen_toks.iter().all(|&t| t != cfg.eos && t != cfg.pad), "degenerate generation");

    // 2. the identity positions instead of the canvas: the identity-positioned oracle matches the
    // identity-positioned GPU within the noise floor, and the correct GPU sits strictly closer to
    // the correct oracle than the identity one is — the position table demonstrably reaches the
    // decode, in both directions
    let (lg_bad, _) = run(&mut dec, &cv.rows, false, 0);
    let mut st_bad = MiniState::new(&rw);
    for &id in &ids {
        r.step(&mut st_bad, id);
    }
    r.step(&mut st_bad, VISION_START);
    for (cell_pos, row) in (at as u32..).zip(cv.rows.chunks(2048)) {
        r.step_row(&mut st_bad, row, [cell_pos; 3]);
    }
    r.step(&mut st_bad, VISION_END);
    for &t in &post[..post.len() - 1] {
        r.step(&mut st_bad, t);
    }
    let want_bad = r.step(&mut st_bad, post[post.len() - 1]);
    let kl_bad = dump::kl_logits(&lg_bad, &want);
    let kl_bad_self = dump::kl_logits(&lg_bad, &want_bad);
    println!(
        "identity positions: vs correct oracle KL {kl_bad:.2e}, vs identity oracle KL {kl_bad_self:.2e} (the correct run: {kl:.2e})"
    );
    assert!(
        kl_bad_self < 0.5,
        "identity-positioned GPU vs identity-positioned oracle"
    );
    assert!(
        kl_bad > 1.5 * kl,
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
    let kl_tower = dump::kl_logits(&lg2, &lg);
    println!(
        "with the GPU tower's rows: vs the CPU-rows GPU run KL {kl_tower:.2e}, same tokens: {}; vs fp32 oracle KL {:.2e}, rel-L2 {:.2e}",
        gen_toks2 == gen_toks,
        dump::kl_logits(&lg2, &want),
        dump::diff(&lg2, &want).rel_l2
    );
    // the two GPU runs differ only in the tower's rows (~1e-3 relative, the phase 5 parity);
    // same tokens is the behavioural gate, the KL between the runs bounds the tower noise's
    // path through the LLM — the KL against the fp32 oracle stacks the tower noise on the
    // IQ4_XS noise (measured 5.3e-1 on the card) and is printed, not gated
    assert_eq!(gen_toks2, gen_toks, "the tower rows changed the decode");
    assert!(kl_tower < 0.5, "GPU tower rows vs CPU rows decode");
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
    // a fresh sequence: the decoder still holds section 3's KV and GDN state
    spec.dec.reset().unwrap();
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
