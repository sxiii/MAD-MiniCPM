//! Video (TODO AV4, `research/01` §13.4) against llama.cpp's mtmd on the CPU. Oracle:
//! `tools/vision/refs-video.sh` (dumps in `refs/video/`). What is checked:
//!   - `vision::video`: sampling, frame size, stamps, the token sequence and the positions of every clip;
//!   - the tower with two different frames in the patch embedding, pair by pair (and the odd last frame);
//!   - the language model on a sequence with frame pairs: logits, and layer by layer with teacher forcing.
//!
//! The language model's tests take llama.cpp's own embeddings, so they check the text side alone.
//! Skipped when the dumps, the mmproj or the model are missing.
use reference::KvFmt;
use reference::dump::{self, diff};
use reference::ops::Act;
use reference::vit::Vit;
use reference::{Cells, Logits, Opts, Reference, State, Trace};
use std::path::{Path, PathBuf};
use vision::{Grid, IMAGE_PAD, Layout, VISION_END, VISION_START, video};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../refs/video")
}

fn mmproj() -> Option<gguf::Model> {
    let p = gguf::locate::mmproj_path();
    gguf::Model::open(p).ok()
}

fn weights() -> Option<model::Weights> {
    let p = gguf::locate::model_path();
    model::Weights::open(p).ok()
}

/// A clip of `tools/vision/clips.py`: raw frames and "w h n fps".
struct Clip {
    rgb: Vec<u8>,
    w: u32,
    h: u32,
    n: u32,
    fps: f32,
}

impl Clip {
    fn load(name: &str) -> Option<Clip> {
        let t = std::fs::read_to_string(root().join(format!("clip/{name}.txt"))).ok()?;
        let f: Vec<&str> = t.split_whitespace().collect();
        let (w, h, n): (u32, u32, u32) = (
            f[0].parse().unwrap(),
            f[1].parse().unwrap(),
            f[2].parse().unwrap(),
        );
        let rgb = std::fs::read(root().join(format!("clip/{name}.rgb"))).ok()?;
        assert_eq!(rgb.len(), (w * h * n * 3) as usize);
        Some(Clip {
            rgb,
            w,
            h,
            n,
            fps: f[3].parse().unwrap(),
        })
    }
    fn frame(&self, i: u32) -> &[u8] {
        let sz = (self.w * self.h * 3) as usize;
        &self.rgb[i as usize * sz..][..sz]
    }
}

/// seq.txt: `T ids…` and `I tokens advance` lines.
enum Chunk {
    Text(Vec<u32>),
    Media(u32, u32),
}

fn seq(dir: &Path) -> Vec<Chunk> {
    std::fs::read_to_string(dir.join("seq.txt"))
        .unwrap()
        .lines()
        .map(|line| {
            let mut f = line.split_whitespace();
            match f.next() {
                Some("T") => Chunk::Text(f.map(|v| v.parse().unwrap()).collect()),
                Some("I") => Chunk::Media(
                    f.next().unwrap().parse().unwrap(),
                    f.next().unwrap().parse().unwrap(),
                ),
                _ => panic!("seq.txt: {line}"),
            }
        })
        .collect()
}

/// The oracle's sequence as a layout with the frame pairs as cells of `tok`, and the cells of the text.
fn layout(dir: &Path, grid: Grid, tok: u32) -> (Layout, Vec<usize>) {
    let mut l = Layout::default();
    let mut text = Vec::new();
    for c in seq(dir) {
        match c {
            Chunk::Text(ids) => {
                text.extend(l.toks.len()..l.toks.len() + ids.len());
                l.text(&ids);
            }
            Chunk::Media(n, adv) => {
                assert_eq!(
                    (grid.tokens(), grid.advance()),
                    (n, adv),
                    "grid of the oracle"
                );
                l.cells(grid, tok);
            }
        }
    }
    (l, text)
}

fn positions(dir: &Path) -> Vec<[u32; 3]> {
    dump::read(dir.join("pos.bin"))
        .unwrap()
        .i
        .unwrap()
        .chunks_exact(4)
        .map(|p| [p[0] as u32, p[1] as u32, p[2] as u32])
        .collect()
}

/// Sampling, frame size, stamps, the text around the pairs and every cell's position, for all clips —
/// no model.
#[test]
fn sequence_as_mtmd() {
    for name in ["pairs3", "odd5", "limit768", "big4"] {
        let Some(c) = Clip::load(name) else { continue };
        let dir = root().join(name);
        let idx = video::sample(c.n, c.fps);
        let (fw, fh) = video::frame_size(idx.len() as u32, c.w, c.h);
        let cfg = std::fs::read_to_string(dir.join("cfg.txt")).unwrap();
        assert_eq!(
            cfg.trim(),
            format!("{} {fw} {fh} 2", idx.len()),
            "{name}: cfg.txt"
        );
        let np = video::pairs(idx.len() as u32) as usize;
        let stamps: Vec<String> = (0..np).map(|k| video::stamp(&idx, c.fps, k)).collect();
        let media: String = (0..np)
            .map(|k| {
                let frames = if 2 * k + 1 < idx.len() { 2 } else { 1 };
                format!("{}{}", stamps[k], "<__media__>".repeat(frames))
            })
            .collect();
        assert_eq!(
            std::fs::read_to_string(dir.join("media.txt"))
                .unwrap()
                .trim(),
            media,
            "{name}: media.txt"
        );
        // text chunk k ends with stamp k and <|vision_start|>; the chunk after a pair starts with <|vision_end|>
        let chunks = seq(&dir);
        let texts: Vec<&Vec<u32>> = chunks
            .iter()
            .filter_map(|c| match c {
                Chunk::Text(t) => Some(t),
                _ => None,
            })
            .collect();
        assert_eq!(
            texts.len(),
            np + 1,
            "{name}: one text chunk around every pair"
        );
        for k in 0..np {
            let mut want = video::stamp_tokens(&stamps[k]);
            want.push(VISION_START);
            if k > 0 {
                want.insert(0, VISION_END);
                assert_eq!(texts[k], &want, "{name}: text before pair {k}");
            } else {
                assert!(texts[0].ends_with(&want), "{name}: text before pair 0");
            }
        }
        assert_eq!(texts[np][0], VISION_END);
        let (l, _) = layout(&dir, video::grid(fw, fh), IMAGE_PAD);
        assert_eq!(l.pos, positions(&dir), "{name}: positions");
        println!(
            "{name:>9}: {} frames of {} → {} pairs of {} × {}, {} cells, stamps {} … {}",
            idx.len(),
            c.n,
            np,
            fw / 32,
            fh / 32,
            l.toks.len(),
            stamps[0],
            stamps[np - 1]
        );
    }
}

/// The tower pair by pair. With ggml's rounding emulated: the patch embedding of two different frames
/// (and of the odd last frame alone) to f32 rounding, every block from llama.cpp's own input, then
/// free-running; plain f32 free-running (what the GPU tower is held to). Limits as `vit.rs`.
#[test]
fn tower_pairs() {
    let Some(m) = mmproj() else { return };
    for name in ["pairs3", "odd5"] {
        let Some(c) = Clip::load(name) else { continue };
        let dir = root().join(format!("{name}-v"));
        let Ok(want) = dump::read(dir.join("embd.bin")) else {
            continue;
        };
        let idx = video::sample(c.n, c.fps);
        let np = video::pairs(idx.len() as u32) as usize;
        for act in [Act::LlamaCpu, Act::F32] {
            let vit = Vit::new(&m, act).unwrap();
            let px: Vec<_> = idx
                .iter()
                .map(|&i| video::preprocess_frame(&vit.cfg, c.frame(i), c.w, c.h))
                .collect();
            let per = px[0].grid.tokens() as usize * vit.cfg.proj;
            assert_eq!(want.f.len(), np * per, "{name}: embeddings of the oracle");
            let pw = px[0].w / vit.cfg.patch;
            for k in 0..np {
                let (a, b) = (&px[2 * k], px.get(2 * k + 1));
                let rows = &want.f[k * per..(k + 1) * per];
                let read = |tn: &str| dump::read(dir.join(format!("v/{tn}#{k}.bin"))).unwrap().f;
                if act == Act::LlamaCpu {
                    let mut early = 0f64;
                    let mut tr = |tn: &str, x: &[f32]| early = early.max(diff(x, &read(tn)).rel_l2);
                    vit.embed_pair(a, b, &mut Some(&mut tr));
                    assert!(early < 1e-6, "{name} pair {k}: patch embedding {early:.2e}");
                    let mut worst = 0f64;
                    for il in 1..vit.cfg.layers {
                        let mut x = read(&format!("layer_out-{}", il - 1));
                        vit.block(il, &mut x, pw, &mut None);
                        worst = worst.max(diff(&x, &read(&format!("layer_out-{il}"))).rel_l2);
                    }
                    let merger = diff(&vit.project(&read("layer_out-26")), rows).rel_l2;
                    println!(
                        "{name:>7} pair {k} ({} frame(s)) forced: patch embedding {early:.1e}, worst block {worst:.2e}, merger {merger:.2e}",
                        1 + b.is_some() as usize
                    );
                    assert!(
                        worst < 2e-3 && merger < 2e-3,
                        "{name} pair {k}: teacher-forced"
                    );
                }
                let y = vit.forward_pair(a, b, None);
                let d = diff(&y, rows);
                println!("{name:>7} pair {k} {act:?} free: {d}");
                let limit = if act == Act::LlamaCpu { 3e-2 } else { 5e-2 };
                assert!(
                    d.rel_l2 < limit,
                    "{name} pair {k} {act:?}: {:.2e}",
                    d.rel_l2
                );
                // a pair is not its first frame twice: the second slice really reads the second frame
                if act == Act::F32 && b.is_some() && k == 0 {
                    let twice = vit.forward_pair(a, None, None);
                    let apart = diff(&twice, rows).rel_l2;
                    println!(
                        "{name:>7} pair {k}: the first frame in both slices is {apart:.2e} from the oracle"
                    );
                    assert!(
                        apart > 4.0 * d.rel_l2,
                        "{name}: the second frame makes no difference"
                    );
                }
            }
        }
    }
}

fn run(
    w: &model::Weights,
    dir: &Path,
    grid: Grid,
    act: Act,
    chunked: bool,
) -> (f64, f64, usize, usize) {
    let want = dump::read(dir.join("logits.bin")).unwrap();
    let embd = dump::read(dir.join("embd.bin")).unwrap().f;
    let (l, text) = layout(dir, grid, IMAGE_PAD);
    assert_eq!(l.pos, positions(dir), "positions");
    let per = grid.tokens() as usize * w.cfg.n_embd;
    let images: Vec<(usize, &[f32])> = l
        .images
        .iter()
        .enumerate()
        .map(|(k, &(cell, _))| (cell, &embd[k * per..(k + 1) * per]))
        .collect();
    let r = Reference::new(
        w,
        Opts {
            act,
            kv: if act == Act::LlamaCpu {
                KvFmt::F16
            } else {
                KvFmt::F32
            },
        },
    );
    let mut st = State::new(w);
    let v = w.cfg.vocab;
    // one chunk, or the oracle's chunks (a text or a pair each): llama.cpp's own result depends on it
    let mut logits = vec![0f32; l.toks.len() * v];
    let bounds: Vec<(usize, usize)> = if chunked {
        let mut a = 0;
        seq(dir)
            .iter()
            .map(|c| {
                let n = match c {
                    Chunk::Text(t) => t.len(),
                    Chunk::Media(n, _) => *n as usize,
                };
                a += n;
                (a - n, a)
            })
            .collect()
    } else {
        vec![(0, l.toks.len())]
    };
    for (a, b) in bounds {
        let here: Vec<(usize, &[f32])> = images
            .iter()
            .filter(|(cell, _)| (a..b).contains(cell))
            .map(|&(cell, e)| (cell - a, e))
            .collect();
        let cells = Cells {
            toks: &l.toks[a..b],
            pos: &l.pos[a..b],
            next_pos: if b < l.toks.len() {
                l.pos[b][0]
            } else {
                l.next
            },
            images: &here,
        };
        let out = r.forward_cells(&mut st, &cells, Logits::All, &mut Trace::off());
        logits[a * v..b * v].copy_from_slice(&out.logits);
    }
    let (mut sum, mut max, mut top1) = (0f64, 0f64, 0usize);
    for (row, &cell) in text.iter().enumerate() {
        let (ours, theirs) = (
            &logits[cell * v..(cell + 1) * v],
            &want.f[row * v..(row + 1) * v],
        );
        let kl = dump::kl_logits(ours, theirs);
        if std::env::var("VIDEO_ROWS").is_ok() {
            println!(
                "  row {row:>3} cell {cell:>3} tok {:>6} kl {kl:.2e} top-1 {} / {}",
                l.toks[cell],
                dump::argmax(ours),
                dump::argmax(theirs)
            );
        }
        sum += kl;
        max = max.max(kl);
        top1 += (dump::argmax(ours) == dump::argmax(theirs)) as usize;
    }
    (sum / text.len() as f64, max, top1, text.len())
}

/// (mean, max) KL between two of the oracle's own runs: tower with and without flash attention.
fn self_distance(a: &str, b: &str, vocab: usize) -> Option<(f64, f64)> {
    let x = dump::read(root().join(a).join("logits.bin")).ok()?.f;
    let y = dump::read(root().join(b).join("logits.bin")).ok()?.f;
    let kl: Vec<f64> = x
        .chunks_exact(vocab)
        .zip(y.chunks_exact(vocab))
        .map(|(p, q)| dump::kl_logits(p, q))
        .collect();
    Some((
        kl.iter().sum::<f64>() / kl.len() as f64,
        kl.iter().cloned().fold(0.0, f64::max),
    ))
}

/// End to end, free-running. The weak check: after these prompts the model is unsure and every rounding
/// shows — llama.cpp is a mean KL of 0.5–0.9 from itself when only the tower's K and V change to f16, and
/// on the ten text cells before the first pair the reference's own two number formats are up to 4.8 nats
/// apart (`prefix_sensitivity`; the stamp `<0.3 seconds>` right after `user\n`). So the rule is only: no
/// further from llama.cpp than twice llama.cpp's distance to itself, in both formats, and the same
/// logits whether the sequence is decoded in one chunk or in the oracle's (a text or a pair each).
/// `layers_after_video` is the strong check.
#[test]
fn logits_after_video() {
    let Some(w) = weights() else { return };
    for (name, grid) in [
        ("pairs3", Grid { nx: 5, ny: 3 }),
        ("big4", Grid { nx: 12, ny: 8 }),
    ] {
        let Some((own, own_max)) = self_distance(&format!("{name}-fa"), name, w.cfg.vocab) else {
            continue;
        };
        println!(
            "{name:>7} llama.cpp against itself (flash attention in the tower): mean KL {own:.2e}, max {own_max:.2e}"
        );
        let mut one_chunk = 0.0;
        for (act, chunked) in [
            (Act::LlamaCpu, false),
            (Act::LlamaCpu, true),
            (Act::F32, false),
        ] {
            if chunked && name != "pairs3" {
                continue;
            }
            let (mean, max, top1, n) = run(&w, &root().join(name), grid, act, chunked);
            println!(
                "{name:>7} {act:?} {}: {n} text cells, mean KL {mean:.2e}, max KL {max:.2e}, top-1 {top1}/{n}",
                if chunked {
                    "in the oracle's chunks"
                } else {
                    "in one chunk"
                }
            );
            assert!(
                mean <= 2.0 * own,
                "{name} {act:?}: KL mean {mean:.2e} above twice {own:.2e}"
            );
            if chunked {
                assert!(
                    (mean - one_chunk).abs() < 1e-3 * one_chunk,
                    "{name}: {mean:.4e} in chunks, {one_chunk:.4e} in one"
                );
            } else if act == Act::LlamaCpu {
                one_chunk = mean;
            }
        }
    }
}

/// Layer by layer against llama.cpp's graph tensors, chunked as the oracle decoded it (text, pair, text,
/// pair, …), with ggml's rounding emulated and every sub-block started from llama.cpp's residual. A wrong
/// position, embedding row or PLE token at a video cell — or in the text after one — shows as an error
/// of order 0.1 in that layer. Limits as `vit_llm.rs`.
#[test]
fn layers_after_video() {
    let Some(w) = weights() else { return };
    let dir = root().join("pairs3-lf");
    let Ok(embd) = dump::read(dir.join("embd.bin")) else {
        return;
    };
    let grid = Grid { nx: 5, ny: 3 };
    let (l, _) = layout(&dir, grid, IMAGE_PAD);
    let per = grid.tokens() as usize * w.cfg.n_embd;
    let r = Reference::new(
        &w,
        Opts {
            act: Act::LlamaCpu,
            kv: KvFmt::F16,
        },
    );
    let mut st = State::new(&w);
    let want = dump::read(dir.join("logits.bin")).unwrap();
    let mut row0 = 0usize;
    let (mut a, mut pair) = (0usize, 0usize);
    for (c, chunk) in seq(&dir).iter().enumerate() {
        let (b, images): (usize, Vec<(usize, &[f32])>) = match chunk {
            Chunk::Text(t) => (a + t.len(), vec![]),
            Chunk::Media(n, _) => {
                pair += 1;
                (
                    a + *n as usize,
                    vec![(0, &embd.f[(pair - 1) * per..pair * per])],
                )
            }
        };
        let cells = Cells {
            toks: &l.toks[a..b],
            pos: &l.pos[a..b],
            next_pos: if b < l.toks.len() {
                l.pos[b][0]
            } else {
                l.next
            },
            images: &images,
        };
        let mut tr = Trace::all();
        let cdir = dir.join(format!("c{c}"));
        for il in 0..w.cfg.n_layer {
            for n in ["hc_combine", "l_last"] {
                let key = format!("{n}-{il}#0");
                tr.force.insert(
                    key.clone(),
                    dump::read(cdir.join(format!("{key}.bin"))).unwrap().f,
                );
            }
        }
        let out = r.forward_cells(&mut st, &cells, Logits::All, &mut tr);
        if std::env::var("VIDEO_ROWS").is_ok() && images.is_empty() {
            let v = w.cfg.vocab;
            let kl: Vec<String> = (0..b - a)
                .map(|i| {
                    format!(
                        "{:.1e}",
                        dump::kl_logits(
                            &out.logits[i * v..(i + 1) * v],
                            &want.f[(row0 + i) * v..(row0 + i + 1) * v]
                        )
                    )
                })
                .collect();
            println!(
                "c{c}: KL of the logits with every layer forced: {}",
                kl.join(" ")
            );
        }
        if images.is_empty() {
            row0 += b - a;
        }
        let (mut worst, mut worst_attn, mut ple) = ((0f64, String::new()), 0f64, 0f64);
        for key in &tr.order {
            let Ok(t) = dump::read(cdir.join(format!("{key}.bin"))) else {
                continue;
            };
            let ours = &tr.map[key];
            if key.starts_with("indexer_pool_k_new") {
                // llama.cpp's tensor has spare rows behind the new blocks (as in parity.rs)
                worst_attn = worst_attn.max(diff(ours, &t.f[..ours.len()]).rel_l2);
                continue;
            }
            let d = diff(&ours[ours.len() - t.f.len()..], &t.f);
            if key.starts_with("Qcur") || key.starts_with("Kcur") || key.starts_with("indexer_q") {
                worst_attn = worst_attn.max(d.rel_l2);
            }
            if key.starts_with("ple_embd") {
                ple = ple.max(d.rel_l2);
            }
            if (key.starts_with("l_last") || key.starts_with("hc_combine")) && d.rel_l2 > worst.0 {
                worst = (d.rel_l2, key.clone());
            }
        }
        println!(
            "c{c}: {:>2} {} cells, worst residual {:.2e} ({}), layer-3 q / k {worst_attn:.2e}, PLE rows {ple:.2e}",
            b - a,
            if images.is_empty() { "text " } else { "video" },
            worst.0,
            worst.1
        );
        assert!(
            worst.0 < 2e-3 && worst_attn < 1e-4,
            "chunk {c}: {worst:?}, q / k {worst_attn:.2e}"
        );
        a = b;
    }
    assert_eq!(a, l.toks.len());
}

/// How far the reference's two number formats are from each other and from llama.cpp on the ten text
/// cells before the first pair (no video involved yet): what "free-running" costs on this prompt.
#[test]
#[ignore = "a probe, prints only"]
fn prefix_sensitivity() {
    let Some(w) = weights() else { return };
    let dir = root().join("pairs3");
    let Ok(want) = dump::read(dir.join("logits.bin")) else {
        return;
    };
    let Chunk::Text(ids) = &seq(&dir)[0] else {
        panic!()
    };
    let v = w.cfg.vocab;
    let mut outs = Vec::new();
    for (act, kv) in [
        (Act::LlamaCpu, KvFmt::F16),
        (Act::F32, KvFmt::F32),
        (Act::F32, KvFmt::F16),
    ] {
        let r = Reference::new(&w, Opts { act, kv });
        let mut st = State::new(&w);
        outs.push(
            r.forward(&mut st, ids, Logits::All, &mut Trace::off())
                .logits,
        );
    }
    let row = |x: &[f32], i: usize| x[i * v..(i + 1) * v].to_vec();
    for (name, a, b) in [
        ("rounded || llama.cpp", &outs[0], &want.f),
        ("f32 || llama.cpp", &outs[1], &want.f),
        ("f32 + f16 K/V || llama.cpp", &outs[2], &want.f),
        ("rounded || f32", &outs[0], &outs[1]),
    ] {
        let kl: Vec<String> = (0..ids.len())
            .map(|i| format!("{:.1e}", dump::kl_logits(&row(a, i), &row(b, i))))
            .collect();
        println!("{name:>28}: {}", kl.join(" "));
    }
}
