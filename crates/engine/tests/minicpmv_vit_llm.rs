//! The MiniCPM-V 4.7 canvas on the GPU: one image through the SoViT tower, its suffix rows and
//! the canvas M-RoPE positions into the prefill chunks — and that the decode continues from there
//! like from any prompt, and a session reuses the canvas by its content id.
//! `cargo test -p engine --release --test minicpmv_vit_llm -- --ignored --nocapture --test-threads=1`
//!
//! Oracle: the fp32 reference on the same rows and positions (the CPU tower in
//! `reference::minicpmv_vit` builds them). The geometry itself is unit-tested in
//! `vision::minicpmv` (`canvas_pos`); here only one single-tile image keeps the CPU tower cheap —
//! the multi-tile canvas is covered by the geometry tests and `reference/tests/minicpmv_vit.rs`.

use engine::decode::Decoder;
use engine::minicpmv_img::{assemble, content_id, Sep};
use engine::sample::SampleParams;
use engine::spec::{Canvas, Config, Depth, ImageCells, Session, generate_in};
use engine::weights::load;
use gpu::Gpu;
use reference::minicpmv_vit::Vit47 as RefVit47;
use reference::{dump, ops::Act, Cells, KvFmt, Logits, Reference, State, Trace};
use std::path::{Path, PathBuf};
use vision::minicpmv::{slice_plan, Config47, Size};
use vision::prep::Pixels;
use vision::{Grid, IMAGE_PAD, VISION_END, VISION_START};

const CTX: u32 = 65536;

/// The repo's convention (as `minicpm.rs`): an env override, then the checkout's root.
fn find(env_key: &str, file: &str) -> Option<PathBuf> {
    if let Ok(p) = std::env::var(env_key) {
        return Some(PathBuf::from(p));
    }
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").join(file);
    p.exists().then_some(p)
}

fn config<'a>(n: usize, depth: usize, eog: &'a [u32], images: &'a [ImageCells<'a>]) -> Config<'a> {
    Config {
        n,
        depth: Depth::fixed(depth),
        suffix: None,
        images,
        params: SampleParams::greedy(),
        eog,
        tamper: None,
        first_logits: true,
        prompt_window: true,
        prefill: true,
        ckpt_every: Config::CKPT_EVERY,
        ckpt_gen: 0,
        park: 0,
        on_tokens: None,
        cancel: None,
        round_log: false,
    }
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
    let (model, mmp) = (
        find("MINICPM_GGUF", "MiniCPM-V-4_7-35B-A3B-IQ4_XS.gguf"),
        find("MMPROJ", "mmproj-model-f16.gguf"),
    );
    println!("model: {model:?}\nmmproj: {mmp:?}");
    assert!(model.is_some() && mmp.is_some(), "the checkout's model files");
}

#[test]
#[ignore = "GPU"]
fn canvas_prompt() {
    let (model, mmp) = (
        find("MINICPM_GGUF", "MiniCPM-V-4_7-35B-A3B-IQ4_XS.gguf"),
        find("MMPROJ", "mmproj-model-f16.gguf"),
    );
    if model.is_none() || mmp.is_none() {
        eprintln!("skip: model {model:?} or mmproj {mmp:?} not found");
        return;
    }
    let (model, mmp) = (model.unwrap(), mmp.unwrap());
    let w = match model::Weights::open(&model) {
        Ok(w) => w,
        Err(e) => {
            eprintln!("skip: cannot open {model:?}: {e}");
            return;
        }
    };
    let mm = match gguf::Model::open(&mmp) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("skip: cannot open {mmp:?}: {e}");
            return;
        }
    };
    let cfg = Config47::from_gguf(&mm).unwrap();
    let (w_px, h_px) = (224usize, 224usize);
    let rgb = synthetic(w_px, h_px);

    // the CPU oracle tower: the tile embeddings in chunk order
    let rt = RefVit47::new(&mm, Act::F32).unwrap();
    let tiles: Vec<Vec<f32>> = rt
        .forward_image(&rgb, w_px, h_px, None)
        .into_iter()
        .map(|t| t.embd)
        .collect();
    let plan = slice_plan(&cfg, Size {
        w: w_px,
        h: h_px,
    });
    assert!(
        plan.slices.is_empty() && plan.overview == Size { w: w_px, h: h_px },
        "this test keeps the image a single, unscaled tile"
    );
    let sep = Sep::load(&mm, cfg.proj);

    // the prompt: text, <image>, the canvas cells, </image>, text
    let (pre, post) = ([198u32, 846, 198], [198u32, 74455]);
    let at = pre.len() + 1; // the first cell: VISION_START sits at pos_0 − 1
    let pos_0 = at as u32;
    let cv = assemble(&cfg, &plan, &tiles, &sep, pos_0, content_id(w_px, h_px, &rgb));
    let mut toks = pre.to_vec();
    toks.push(VISION_START);
    toks.extend(std::iter::repeat_n(IMAGE_PAD, cv.n_tokens));
    toks.push(VISION_END);
    toks.extend_from_slice(&post);
    assert_eq!(cv.n_tokens, 4 * 4 + 1, "224² → 4×4 cells + the </image> row");

    // the positions the decoder must see: text, the canvas verbatim, text after `advance`
    let mut pos: Vec<[u32; 3]> = Vec::with_capacity(toks.len());
    let mut p = 0u32;
    for _ in 0..at {
        pos.push([p; 3]);
        p += 1;
    }
    pos.extend_from_slice(&cv.pos);
    p += cv.n_pos;
    for _ in 0..post.len() {
        pos.push([p; 3]);
        p += 1;
    }
    let next_pos = p;
    assert_eq!(pos.len(), toks.len());

    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &w.model, 1 << 30).unwrap();
    let mut dec = Decoder::with_vision(
        &g, &dw, CTX, w.cfg.rms_eps, w.cfg.rope_freq_base as f32, false, false, CTX, true,
    )
    .unwrap();
    let r = Reference::new(&w, reference::Opts {
        act: Act::F32,
        kv: KvFmt::F16,
    });
    let eog = [w.cfg.eos];

    // the fp32 reference on the canvas rows and positions
    let cells = Cells {
        toks: &toks,
        pos: &pos,
        next_pos,
        images: &[(at, &cv.rows)],
    };
    let want = r
        .forward_cells(&mut State::new(&w), &cells, Logits::Last, &mut Trace::off())
        .logits;

    let images = [ImageCells {
        at,
        grid: Grid {
            nx: cv.n_tokens as u32,
            ny: 1,
        },
        id: cv.id,
        rows: &cv.rows,
        canvas: Some(Canvas {
            cells: cv.n_tokens as u32,
            pos: &cv.pos,
            advance: cv.n_pos,
            grid_x: cv.grid.0 as u32,
            grid_y: cv.grid.1 as u32,
        }),
    }];
    let run = |dec: &mut Decoder,
               sess: &mut Session,
               toks: &[u32],
               n: usize,
               depth: usize| {
        generate_in(&w, dec, sess, toks, None, config(n, depth, &eog, &images)).unwrap()
    };

    // 1. plain decode from the canvas
    let a = run(&mut dec, &mut Session::default(), &toks, 8, 0);
    let la = a.first_logits.unwrap();
    let (kl, rel) = (dump::kl_logits(&la, &want), dump::diff(&la, &want).rel_l2);
    println!(
        "{} cells (canvas): GPU vs fp32 reference KL {kl:.2e}, rel-L2 {rel:.2e}; top-1 {} / {}",
        cv.n_tokens,
        dump::argmax(&la),
        dump::argmax(&want)
    );
    assert!(kl < 0.1 && rel < 5e-2, "canvas prompt logits");
    assert_eq!(a.tokens.len(), 8);

    // 2. the GPU tower's rows for the same tile: same logits within the tower noise
    let mut data = vec![0f32; w_px * h_px * 3];
    for (o, v) in data.iter_mut().enumerate() {
        let px = rgb[o] as f32;
        *v = (px / 255.0 - cfg.mean[o % 3]) / cfg.std[o % 3];
    }
    let px = Pixels {
        grid: Grid {
            nx: (w_px / cfg.align()) as u32,
            ny: (h_px / cfg.align()) as u32,
        },
        w: w_px,
        h: h_px,
        data,
    };
    let mut vt = engine::vit47::Vit47::new(&g, &mm, 1024).unwrap();
    let gpu_rows = vt.encode(&g, &px).unwrap();
    // swap the rows: the same canvas, tower rows instead of the oracle's
    let images_gpu = [ImageCells {
        rows: &gpu_rows,
        ..images[0]
    }];
    let run_gpu = |dec: &mut Decoder, sess: &mut Session, toks: &[u32]| {
        generate_in(
            &w,
            dec,
            sess,
            toks,
            None,
            config(8, 0, &eog, &images_gpu),
        )
        .unwrap()
    };
    let b = run_gpu(&mut dec, &mut Session::default(), &toks);
    let lb = b.first_logits.unwrap();
    println!(
        "with the GPU tower's rows: vs fp32 reference KL {:.2e}, rel-L2 {:.2e}, same tokens: {}",
        dump::kl_logits(&lb, &want),
        dump::diff(&lb, &want).rel_l2,
        b.tokens == a.tokens
    );
    assert!(
        dump::kl_logits(&lb, &want) < 0.5,
        "GPU tower canvas logits"
    );
    assert_eq!(b.tokens, a.tokens, "the tower rows changed the decode");

    // 3. sessions: the same image continues the prompt, another id restarts at its first cell
    let mut sess = Session::default();
    let first = run(&mut dec, &mut sess, &toks, 8, 0);
    let mut longer = toks.clone();
    longer.extend(&first.tokens);
    let cont = run(&mut dec, &mut sess, &longer, 1, 0);
    // another content id: the cells cannot be shared, the resume goes before the image
    let other_images = [ImageCells {
        id: cv.id ^ 0xdead_beef,
        ..images[0]
    }];
    let other = generate_in(
        &w,
        &mut dec,
        &mut sess,
        &longer,
        None,
        config(1, 0, &eog, &other_images),
    )
    .unwrap();
    println!(
        "second turn: {} of {} cells reused (same image), {} (another image)",
        cont.stats.reused,
        longer.len(),
        other.stats.reused
    );
    assert!(
        cont.stats.reused >= toks.len() - 1,
        "the canvas was not reused"
    );
    assert!(
        other.stats.reused <= at,
        "another image reused the canvas's cells"
    );
    vt.destroy(&g);
}