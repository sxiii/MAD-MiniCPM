//! The language model on the GPU with an image in the sequence (TODO V6): embedding rows through prefill
//! chunks, M-RoPE positions, the MTP input, session reuse by image identity — and that a text prompt gives
//! the same bits on a decoder built with vision as on one built without.
//! `cargo test -p engine --release --test vit_llm -- --ignored --nocapture --test-threads=1`
//!
//! Oracles: the fp32 reference (`Reference::forward_cells`, checked against llama.cpp in
//! `reference/tests/vit_llm.rs`) and llama.cpp's own logits (`tools/vision/refs.sh`). F16 K/V, 65536 cells.

use engine::decode::Decoder;
use engine::sample::SampleParams;
use engine::spec::{Config, Depth, ImageCells, Session, generate_in};
use engine::vit::{Home, Vit};
use engine::weights::load;
use gpu::Gpu;
use reference::{Cells, KvFmt, Logits, Opts, Reference, State, Trace, dump, ops::Act};
use std::path::{Path, PathBuf};
use vision::{Layout, prep};

const CTX: u32 = 65536;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../refs/vision")
}

/// The oracle's sequence: layout, llama.cpp's image rows, its logits behind the last cell.
struct Case {
    name: &'static str,
    l: Layout,
    rows: Vec<f32>,
    llama_last: Vec<f32>,
    px: prep::Pixels,
}

fn case(cfg: &vision::Config, name: &'static str, img: &str, vocab: usize) -> Option<Case> {
    let dir = root().join(name);
    let logits = dump::read(dir.join("logits.bin")).ok()?.f;
    let png = std::fs::read(root().join(format!("img/{img}.png"))).ok()?;
    let u = |o: usize| u32::from_be_bytes(png[o..o + 4].try_into().unwrap());
    let rgb = std::fs::read(root().join(format!("img/{img}.rgb"))).ok()?;
    let px = prep::preprocess(cfg, &rgb, u(16), u(20), 8, 4096);
    let mut l = Layout::default();
    for line in std::fs::read_to_string(dir.join("seq.txt"))
        .unwrap()
        .lines()
    {
        let mut f = line.split_whitespace();
        match f.next() {
            Some("T") => l.text(&f.map(|v| v.parse().unwrap()).collect::<Vec<u32>>()),
            Some("I") => l.image(px.grid),
            _ => panic!("seq.txt: {line}"),
        }
    }
    Some(Case {
        name,
        l,
        rows: dump::read(dir.join("embd.bin")).unwrap().f,
        llama_last: logits[logits.len() - vocab..].to_vec(),
        px,
    })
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

fn vision_decoder<'g>(
    g: &'g Gpu,
    dw: &engine::weights::DeviceWeights,
    w: &model::Weights,
    vision: bool,
) -> Decoder<'g> {
    Decoder::with_vision(
        g,
        dw,
        CTX,
        w.cfg.rms_eps,
        w.cfg.rope_freq_base as f32,
        false,
        false,
        CTX,
        vision,
    )
    .unwrap()
}

#[test]
#[ignore = "GPU"]
fn image_prompt() {
    let (Ok(w), Ok(mm)) = (
        model::Weights::open(gguf::locate::model_path()),
        gguf::Model::open(gguf::locate::mmproj_path()),
    ) else {
        return eprintln!("model or mmproj absent, skipped");
    };
    let vcfg = vision::Config::from_gguf(&mm).unwrap();
    let v = w.cfg.vocab;
    let cases: Vec<Case> = [("small100", "small100"), ("wide1000-llm", "wide1000")]
        .into_iter()
        .filter_map(|(n, i)| case(&vcfg, n, i, v))
        .collect();
    if cases.is_empty() {
        return eprintln!("no oracle dumps (tools/vision/refs.sh), skipped");
    }
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &w.model, 1 << 30).unwrap();
    let mut dec = vision_decoder(&g, &dw, &w, true);
    let mut vit = Vit::new(&g, &mm, 1024, Home::Stream).unwrap();
    let eog = [w.cfg.eos];
    let r = Reference::new(
        &w,
        Opts {
            act: Act::F32,
            kv: KvFmt::F16,
        },
    );
    let mut text_logits = None;
    for c in &cases {
        let (at, grid) = c.l.images[0];
        let np = c.l.toks.len();
        // the fp32 reference on llama.cpp's rows
        let cells = Cells {
            toks: &c.l.toks,
            pos: &c.l.pos,
            next_pos: c.l.next,
            images: &[(at, &c.rows)],
        };
        let want = r
            .forward_cells(&mut State::new(&w), &cells, Logits::Last, &mut Trace::off())
            .logits;
        let run = |dec: &mut Decoder,
                   sess: &mut Session,
                   toks: &[u32],
                   rows: &[f32],
                   id: u64,
                   n: usize,
                   depth: usize| {
            let images = [ImageCells {
                at,
                grid,
                id,
                rows,
                canvas: None,
            }];
            generate_in(&w, dec, sess, toks, None, config(n, depth, &eog, &images)).unwrap()
        };
        // 1. llama.cpp's rows, plain decoding: the text side alone
        let a = run(
            &mut dec,
            &mut Session::default(),
            &c.l.toks,
            &c.rows,
            1,
            1,
            0,
        );
        let la = a.first_logits.unwrap();
        let (kr, kl) = (
            dump::kl_logits(&la, &want),
            dump::kl_logits(&la, &c.llama_last),
        );
        println!(
            "{:>13} {np} cells ({} image): GPU vs fp32 reference KL {kr:.2e} logits rel-L2 {:.2e}, vs llama.cpp {kl:.2e} / {:.2e}; reference vs llama.cpp {:.2e}; top-1 {} / {} / {}",
            c.name,
            grid.tokens(),
            dump::diff(&la, &want).rel_l2,
            dump::diff(&la, &c.llama_last).rel_l2,
            dump::kl_logits(&want, &c.llama_last),
            dump::argmax(&la),
            dump::argmax(&want),
            dump::argmax(&c.llama_last)
        );
        // 2. the GPU tower's rows
        let (rows, _) = vit.encode(&g, &c.px, false).unwrap();
        let b = run(&mut dec, &mut Session::default(), &c.l.toks, &rows, 2, 1, 0);
        let lb = b.first_logits.unwrap();
        println!(
            "{:>13} with the GPU tower's rows: vs fp32 reference KL {:.2e}, vs llama.cpp {:.2e}, logits rel-L2 to llama.cpp {:.2e}",
            "",
            dump::kl_logits(&lb, &want),
            dump::kl_logits(&lb, &c.llama_last),
            dump::diff(&lb, &c.llama_last).rel_l2
        );
        // 3. speculation cannot change the tokens; the MTP cells of image positions feed the drafts
        let plain = run(
            &mut dec,
            &mut Session::default(),
            &c.l.toks,
            &rows,
            2,
            32,
            0,
        );
        let spec = run(
            &mut dec,
            &mut Session::default(),
            &c.l.toks,
            &rows,
            2,
            32,
            3,
        );
        println!(
            "{:>13} 32 tokens: plain = speculative: {}; drafts accepted {} of {}",
            "",
            plain.tokens == spec.tokens,
            spec.stats.accepted,
            spec.stats.drafted
        );
        assert_eq!(
            plain.tokens, spec.tokens,
            "{}: speculation changed the tokens",
            c.name
        );
        // 4. sessions: the same image continues, another image restarts at its first cell
        let mut sess = Session::default();
        let first = run(&mut dec, &mut sess, &c.l.toks, &rows, 2, 8, 3);
        let mut longer = c.l.toks.clone();
        longer.extend(&first.tokens);
        longer.extend([
            198, 248045, 846, 198, 3895, 30, 248046, 198, 248045, 74455, 198,
        ]);
        let cont = run(&mut dec, &mut sess, &longer, &rows, 2, 1, 3);
        let other = run(&mut dec, &mut sess, &longer, &rows, 3, 1, 3);
        // (a fresh session last: it resets the decoder, which ends `sess`)
        let fresh = run(&mut dec, &mut Session::default(), &longer, &rows, 2, 1, 3);
        println!(
            "{:>13} second turn: {} of {} cells reused (same image), {} (another image, its first cell is {at}); logits KL to a fresh session {:.2e} / {:.2e}",
            "",
            cont.stats.reused,
            longer.len(),
            other.stats.reused,
            dump::kl_logits(
                cont.first_logits.as_ref().unwrap(),
                fresh.first_logits.as_ref().unwrap()
            ),
            dump::kl_logits(
                other.first_logits.as_ref().unwrap(),
                fresh.first_logits.as_ref().unwrap()
            )
        );
        assert!(
            cont.stats.reused >= np - 1,
            "{}: the image's cells were not reused",
            c.name
        );
        assert!(
            other.stats.reused <= at,
            "{}: another image reused the first one's cells",
            c.name
        );
        assert_eq!(cont.tokens, fresh.tokens);
        assert_eq!(other.tokens, fresh.tokens);
        assert!(
            kr < 0.1 && dump::kl_logits(&lb, &c.llama_last) < 0.5,
            "{}: logits",
            c.name
        );
        // a text prompt for the comparison below: this case's text cells, the image left out
        if text_logits.is_none() {
            // (eight times over, so that it is long enough for a prefill chunk)
            let text: Vec<u32> = longer
                .iter()
                .copied()
                .filter(|&t| t != vision::IMAGE_PAD)
                .collect();
            let toks: Vec<u32> = text.iter().cycle().take(text.len() * 8).copied().collect();
            let t = generate_in(
                &w,
                &mut dec,
                &mut Session::default(),
                &toks,
                None,
                config(16, 3, &eog, &[]),
            )
            .unwrap();
            text_logits = Some((toks, t.first_logits.unwrap(), t.tokens));
        }
    }
    vit.destroy(&g);
    dec.destroy();
    // 5. for `text_same_bits` (its own device: two decoders do not fit side by side or in a row)
    let (toks, with, tokens) = text_logits.unwrap();
    let mut out: Vec<u8> = (toks.len() as u32).to_le_bytes().to_vec();
    out.extend((tokens.len() as u32).to_le_bytes());
    out.extend(toks.iter().chain(&tokens).flat_map(|t| t.to_le_bytes()));
    out.extend(with.iter().flat_map(|v| v.to_le_bytes()));
    std::fs::write(text_file(), out).unwrap();
    dw.free(&g);
}

fn text_file() -> PathBuf {
    Path::new(env!("CARGO_TARGET_TMPDIR")).join("vit-llm-text.bin")
}

/// A text prompt on a decoder built without vision gives the bits `image_prompt` got for it on the decoder
/// built with vision (prefill chunk, steps, 16 speculative tokens): the M-RoPE form of `attn_prep` with
/// t = y = x is the text form. Runs after `image_prompt` (same process, `--test-threads=1`).
#[test]
#[ignore = "GPU"]
fn text_same_bits() {
    let Ok(b) = std::fs::read(text_file()) else {
        return eprintln!("no text logits from image_prompt, skipped");
    };
    let w = model::Weights::open(gguf::locate::model_path()).unwrap();
    let u = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let (nt, ng) = (u(0) as usize, u(4) as usize);
    let ids: Vec<u32> = (0..nt + ng).map(|i| u(8 + 4 * i)).collect();
    let with: Vec<u32> = b[8 + 4 * (nt + ng)..]
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &w.model, 1 << 30).unwrap();
    let mut dec = vision_decoder(&g, &dw, &w, false);
    let eog = [w.cfg.eos];
    let t = generate_in(
        &w,
        &mut dec,
        &mut Session::default(),
        &ids[..nt],
        None,
        config(16, 3, &eog, &[]),
    )
    .unwrap();
    let same = t
        .first_logits
        .unwrap()
        .iter()
        .zip(&with)
        .all(|(a, b)| a.to_bits() == *b);
    println!(
        "text prompt of {nt} tokens, decoder without vision against with: logits bit-identical: {same}, tokens equal: {}",
        t.tokens == ids[nt..]
    );
    assert!(
        same && t.tokens == ids[nt..],
        "vision changed a text sequence"
    );
    dec.destroy();
    dw.free(&g);
    std::fs::remove_file(text_file()).ok();
}

/// A clip of `tools/vision/clips.py` as the oracle laid it out (`refs/video/<name>`): the sequence, the
/// frame pairs' cells, llama.cpp's rows and its last logits; and the sampled frames for the GPU tower.
struct Clip {
    l: Layout,
    rows: Vec<f32>,
    llama_last: Vec<f32>,
    px: Vec<prep::Pixels>,
}

fn clip(cfg: &vision::Config, name: &str, vocab: usize, upstream: bool) -> Option<Clip> {
    use vision::video;
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../refs/video");
    let dir = root.join(name);
    let logits = dump::read(dir.join("logits.bin")).ok()?.f;
    let t = std::fs::read_to_string(root.join(format!("clip/{name}.txt"))).ok()?;
    let f: Vec<&str> = t.split_whitespace().collect();
    let (w, h): (u32, u32) = (f[0].parse().unwrap(), f[1].parse().unwrap());
    let rgb = std::fs::read(root.join(format!("clip/{name}.rgb"))).ok()?;
    let frames: Vec<&[u8]> = rgb.chunks_exact((w * h * 3) as usize).collect();
    let idx = video::sample(frames.len() as u32, f[3].parse().unwrap());
    let px: Vec<_> = idx
        .iter()
        .map(|&i| video::preprocess_frame(cfg, frames[i as usize], w, h))
        .collect();
    let (fw, fh) = video::frame_size(idx.len() as u32, w, h);
    let grid = video::grid(fw, fh);
    let lines: Vec<String> = std::fs::read_to_string(dir.join("seq.txt"))
        .unwrap()
        .lines()
        .map(str::to_string)
        .collect();
    let mut l = Layout::default();
    for (i, line) in lines.iter().enumerate() {
        let mut f = line.split_whitespace();
        match f.next() {
            Some("T") => {
                let mut ids: Vec<u32> = f.map(|v| v.parse().unwrap()).collect();
                if upstream && i == 0 {
                    // upstream's form (`research/01` §13.4): the template's <|vision_start|> before the
                    // first stamp and its <|vision_end|> after the last pair's
                    let stamp = video::stamp_tokens(&video::stamp(&idx, 8.0, 0)).len() + 1;
                    ids.insert(ids.len() - stamp, vision::VISION_START);
                }
                if upstream && i == lines.len() - 1 {
                    ids.insert(1, vision::VISION_END);
                }
                l.text(&ids);
            }
            Some("I") => l.cells(
                grid,
                if upstream {
                    video::VIDEO_PAD
                } else {
                    vision::IMAGE_PAD
                },
            ),
            _ => panic!("seq.txt: {line}"),
        }
    }
    Some(Clip {
        l,
        rows: dump::read(dir.join("embd.bin")).unwrap().f,
        llama_last: logits[logits.len() - vocab..].to_vec(),
        px,
    })
}

/// A video in the sequence (TODO AV5): every frame pair is an image to the language model — its rows
/// through prefill chunks, the stamps between the pairs as text — in llama.cpp's form (cells hold
/// `<|image_pad|>`) and in upstream's (`<|video_pad|>`, the template's delimiters around the whole video).
/// Oracle: the fp32 reference on the same cells. The last row of these prompts is a flat distribution
/// that every rounding moves (`reference/tests/video.rs`), so the logits are printed with the reference's
/// own distance between its two number formats as the yardstick; what must hold exactly is asserted:
/// speculation does not change the tokens, a second turn reuses the video's cells, another second frame
/// pair keeps the cells before it and no more.
#[test]
#[ignore = "GPU"]
fn video_prompt() {
    let (Ok(w), Ok(mm)) = (
        model::Weights::open(gguf::locate::model_path()),
        gguf::Model::open(gguf::locate::mmproj_path()),
    ) else {
        return eprintln!("model or mmproj absent, skipped");
    };
    let vcfg = vision::Config::from_gguf(&mm).unwrap();
    let v = w.cfg.vocab;
    let cases: Vec<(&str, bool, Clip)> = [("pairs3", false), ("pairs3", true), ("big4", false)]
        .into_iter()
        .filter_map(|(n, up)| Some((n, up, clip(&vcfg, n, v, up)?)))
        .collect();
    if cases.is_empty() {
        return eprintln!("no oracle dumps (tools/vision/refs-video.sh), skipped");
    }
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &w.model, 1 << 30).unwrap();
    let mut dec = vision_decoder(&g, &dw, &w, true);
    let mut vit = Vit::new(&g, &mm, 1024, Home::Stream).unwrap();
    let eog = [w.cfg.eos];
    for (name, upstream, c) in &cases {
        let np = c.l.toks.len();
        let per = c.l.images[0].1.tokens() as usize * w.cfg.n_embd;
        let pairs = c.l.images.len();
        let form = if *upstream {
            "upstream's form"
        } else {
            "llama.cpp's form"
        };
        // the fp32 reference on llama.cpp's rows, and its own distance between its two formats
        let last = |act: Act| {
            let images: Vec<(usize, &[f32])> = (0..pairs)
                .map(|k| (c.l.images[k].0, &c.rows[k * per..(k + 1) * per]))
                .collect();
            let cells = Cells {
                toks: &c.l.toks,
                pos: &c.l.pos,
                next_pos: c.l.next,
                images: &images,
            };
            Reference::new(
                &w,
                Opts {
                    act,
                    kv: KvFmt::F16,
                },
            )
            .forward_cells(&mut State::new(&w), &cells, Logits::Last, &mut Trace::off())
            .logits
        };
        let (want, rounded) = (last(Act::F32), last(Act::LlamaCpu));
        let yard = dump::kl_logits(&rounded, &want);
        let run = |dec: &mut Decoder,
                   sess: &mut Session,
                   toks: &[u32],
                   rows: &[f32],
                   ids: &[u64],
                   n: usize,
                   depth: usize| {
            let images: Vec<ImageCells> = (0..pairs)
                .map(|k| ImageCells {
                    at: c.l.images[k].0,
                    grid: c.l.images[k].1,
                    id: ids[k],
                    rows: &rows[k * per..(k + 1) * per],
                    canvas: None,
                })
                .collect();
            generate_in(&w, dec, sess, toks, None, config(n, depth, &eog, &images)).unwrap()
        };
        let ids: Vec<u64> = (0..pairs as u64).map(|k| 100 + k).collect();
        // 1. llama.cpp's rows: the text side alone
        let a = run(
            &mut dec,
            &mut Session::default(),
            &c.l.toks,
            &c.rows,
            &ids,
            1,
            0,
        );
        let la = a.first_logits.unwrap();
        println!(
            "{name:>7} {form}: {np} cells ({pairs} pairs of {}): GPU vs fp32 reference KL {:.2e} (the reference's two formats: {yard:.2e}){}; top-1 {} / {}",
            c.l.images[0].1.tokens(),
            dump::kl_logits(&la, &want),
            if *upstream {
                String::new()
            } else {
                format!(", vs llama.cpp {:.2e}", dump::kl_logits(&la, &c.llama_last))
            },
            dump::argmax(&la),
            dump::argmax(&want),
        );
        // 2. the GPU tower's rows, pair by pair
        let mut rows = Vec::with_capacity(c.rows.len());
        for k in 0..pairs {
            let (e, _) = vit
                .encode_pair(&g, &c.px[2 * k], c.px.get(2 * k + 1), false)
                .unwrap();
            rows.extend(e);
        }
        let ids2: Vec<u64> = (0..pairs as u64).map(|k| 200 + k).collect();
        let b = run(
            &mut dec,
            &mut Session::default(),
            &c.l.toks,
            &rows,
            &ids2,
            1,
            0,
        );
        let lb = b.first_logits.unwrap();
        println!(
            "{:>7} with the GPU tower's rows (rel-L2 to llama.cpp's rows {:.2e}): vs fp32 reference KL {:.2e}, top-1 {}",
            "",
            dump::diff(&rows, &c.rows).rel_l2,
            dump::kl_logits(&lb, &want),
            dump::argmax(&lb)
        );
        // 3. speculation cannot change the tokens
        let plain = run(
            &mut dec,
            &mut Session::default(),
            &c.l.toks,
            &rows,
            &ids2,
            32,
            0,
        );
        let spec = run(
            &mut dec,
            &mut Session::default(),
            &c.l.toks,
            &rows,
            &ids2,
            32,
            3,
        );
        println!(
            "{:>7} 32 tokens: plain = speculative: {}; drafts accepted {} of {}",
            "",
            plain.tokens == spec.tokens,
            spec.stats.accepted,
            spec.stats.drafted
        );
        assert_eq!(
            plain.tokens, spec.tokens,
            "{name} {form}: speculation changed the tokens"
        );
        // 4. sessions: the same video continues; another second pair restarts at that pair
        let mut sess = Session::default();
        let first = run(&mut dec, &mut sess, &c.l.toks, &rows, &ids2, 8, 3);
        let mut longer = c.l.toks.clone();
        longer.extend(&first.tokens);
        longer.extend([
            198, 248045, 846, 198, 3895, 30, 248046, 198, 248045, 74455, 198,
        ]);
        let cont = run(&mut dec, &mut sess, &longer, &rows, &ids2, 1, 3);
        let mut ids3 = ids2.clone();
        ids3[1] = 999;
        let other = run(&mut dec, &mut sess, &longer, &rows, &ids3, 1, 3);
        let fresh = run(
            &mut dec,
            &mut Session::default(),
            &longer,
            &rows,
            &ids2,
            1,
            3,
        );
        let at1 = c.l.images[1].0;
        println!(
            "{:>7} second turn: {} of {} cells reused (same video), {} (another second pair, its first cell is {at1}); logits KL to a fresh session {:.2e} / {:.2e}",
            "",
            cont.stats.reused,
            longer.len(),
            other.stats.reused,
            dump::kl_logits(
                cont.first_logits.as_ref().unwrap(),
                fresh.first_logits.as_ref().unwrap()
            ),
            dump::kl_logits(
                other.first_logits.as_ref().unwrap(),
                fresh.first_logits.as_ref().unwrap()
            )
        );
        assert!(
            cont.stats.reused >= np - 1,
            "{name} {form}: the video's cells were not reused"
        );
        assert!(
            other.stats.reused <= at1,
            "{name} {form}: another pair reused the first one's cells"
        );
        assert_eq!(cont.tokens, fresh.tokens);
        assert_eq!(other.tokens, fresh.tokens);
        assert!(
            la.iter().chain(&lb).all(|x| x.is_finite()),
            "{name} {form}: logits"
        );
    }
    vit.destroy(&g);
    dec.destroy();
    dw.free(&g);
}
