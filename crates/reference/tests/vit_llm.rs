//! The language model on a sequence with an image (TODO V4): embedding rows in place of token embeddings,
//! M-RoPE positions, PLE with `<|image_pad|>`, pooled indexer keys at the block's first member. Oracle:
//! `tools/vision/refs.sh` (llama.cpp CPU, f16 K/V). The image rows are llama.cpp's own, so this checks the
//! text side alone. Skipped when the dumps or the model are missing.
use reference::{Cells, KvFmt, Logits, Opts, Reference, State, Trace, dump, ops::Act};
use std::path::{Path, PathBuf};
use vision::{Grid, Layout, prep};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../refs/vision")
}

fn weights() -> Option<model::Weights> {
    let p = gguf::locate::model_path();
    model::Weights::open(p).ok()
}

/// The oracle's sequence as a layout plus the rows of llama.cpp's logits that belong to text cells.
fn layout(dir: &Path, grid: Grid) -> (Layout, Vec<usize>) {
    let mut l = Layout::default();
    let mut text = Vec::new();
    for line in std::fs::read_to_string(dir.join("seq.txt"))
        .unwrap()
        .lines()
    {
        let mut f = line.split_whitespace();
        match f.next() {
            Some("T") => {
                let ids: Vec<u32> = f.map(|v| v.parse().unwrap()).collect();
                text.extend(l.toks.len()..l.toks.len() + ids.len());
                l.text(&ids);
            }
            Some("I") => {
                let n: u32 = f.next().unwrap().parse().unwrap();
                let adv: u32 = f.next().unwrap().parse().unwrap();
                assert_eq!(
                    (grid.tokens(), grid.advance()),
                    (n, adv),
                    "grid of the oracle"
                );
                l.image(grid);
            }
            _ => panic!("seq.txt: {line}"),
        }
    }
    (l, text)
}

fn case(w: &model::Weights, name: &str, img: (u32, u32), act: Act) -> Option<(f64, f64, usize)> {
    let dir = root().join(name);
    let want = dump::read(dir.join("logits.bin")).ok()?;
    let embd = dump::read(dir.join("embd.bin")).unwrap().f;
    let (wo, ho) = prep::target_size(img.0, img.1, 32, 8, 4096);
    let (l, text) = layout(
        &dir,
        Grid {
            nx: wo / 32,
            ny: ho / 32,
        },
    );
    // positions exactly as llama.cpp fed them
    let pos = dump::read(dir.join("pos.bin")).unwrap().i.unwrap();
    let theirs: Vec<[u32; 3]> = pos
        .chunks_exact(4)
        .map(|p| [p[0] as u32, p[1] as u32, p[2] as u32])
        .collect();
    assert_eq!(l.pos, theirs, "{name}: positions");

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
    let cells = Cells {
        toks: &l.toks,
        pos: &l.pos,
        next_pos: l.next,
        images: &[(l.images[0].0, &embd)],
    };
    let out = r.forward_cells(&mut st, &cells, Logits::All, &mut Trace::off());
    let v = w.cfg.vocab;
    let (mut kl_sum, mut kl_max, mut top1) = (0f64, 0f64, 0usize);
    for (row, &cell) in text.iter().enumerate() {
        let (ours, theirs) = (
            &out.logits[cell * v..(cell + 1) * v],
            &want.f[row * v..(row + 1) * v],
        );
        let kl = dump::kl_logits(ours, theirs);
        if std::env::var("VIT_ROWS").is_ok() {
            println!("  row {row} cell {cell} tok {} kl {kl:.2e}", l.toks[cell]);
        }
        kl_sum += kl;
        kl_max = kl_max.max(kl);
        top1 += (dump::argmax(ours) == dump::argmax(theirs)) as usize;
    }
    let n = text.len();
    println!(
        "{name:>13} {act:?}: {n} text cells, {} image cells, mean KL {:.2e}, max KL {kl_max:.2e}, top-1 {top1}/{n}",
        l.toks.len() - n,
        kl_sum / n as f64
    );
    Some((kl_sum / n as f64, kl_max, n - top1))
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

/// End to end, free-running, the whole sequence in one chunk (the oracle used three). These short prompts
/// over a synthetic image have flat next-token distributions: llama.cpp differs from itself by a mean KL of
/// 4.7e-2 / 1.3e-1 when only the tower's K and V change to f16. Pass rule (as q91b): with ggml's rounding
/// emulated, no further from llama.cpp than llama.cpp is from itself; plain f32 within twice that.
#[test]
fn logits_after_image() {
    let Some(w) = weights() else { return };
    for (name, fa, img) in [
        ("small100", "small100-fa", (100, 60)),
        ("wide1000-llm", "wide1000-fa", (1000, 620)),
    ] {
        let Some((own, own_max)) = self_distance(fa, name, w.cfg.vocab) else {
            continue;
        };
        println!(
            "{name:>13} llama.cpp against itself (flash attention in the tower): mean KL {own:.2e}, max {own_max:.2e}"
        );
        for (act, limit) in [(Act::LlamaCpu, own), (Act::F32, 2.0 * own)] {
            let Some((mean, max, _)) = case(&w, name, img, act) else {
                continue;
            };
            assert!(
                mean <= limit,
                "{name} {act:?}: KL mean {mean:.2e} (max {max:.2e}) above {limit:.2e}"
            );
        }
    }
}

/// Layer by layer against llama.cpp's graph tensors, chunked as the oracle decoded it (text, image, text),
/// with ggml's rounding emulated and every sub-block started from llama.cpp's residual (teacher forcing, as
/// `parity.rs` mode A; free-running, rounding flips reach 1e-2 within a few layers for text as well).
/// A wrong position, embedding or PLE row at an image cell shows as an error of order 0.1 in that layer.
#[test]
fn layers_after_image() {
    let Some(w) = weights() else { return };
    let dir = root().join("small100-lf");
    let Ok(embd) = dump::read(dir.join("embd.bin")) else {
        return;
    };
    let (l, _) = layout(&dir, Grid { nx: 4, ny: 3 });
    let r = Reference::new(
        &w,
        Opts {
            act: Act::LlamaCpu,
            kv: KvFmt::F16,
        },
    );
    let mut st = State::new(&w);
    let (i0, g) = l.images[0];
    let i1 = i0 + g.tokens() as usize;
    for (c, (a, b)) in [(0, i0), (i0, i1), (i1, l.toks.len())]
        .into_iter()
        .enumerate()
    {
        let images: Vec<(usize, &[f32])> = if c == 1 {
            vec![(0, &embd.f[..])]
        } else {
            vec![]
        };
        let next_pos = if b < l.toks.len() {
            l.pos[b][0]
        } else {
            l.next
        };
        let cells = Cells {
            toks: &l.toks[a..b],
            pos: &l.pos[a..b],
            next_pos,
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
        r.forward_cells(&mut st, &cells, Logits::All, &mut tr);
        let (mut worst, mut worst_attn) = ((0f64, String::new()), 0f64);
        for key in &tr.order {
            let Ok(t) = dump::read(cdir.join(format!("{key}.bin"))) else {
                continue;
            };
            let ours = &tr.map[key];
            if key.starts_with("indexer_pool_k_new") {
                // llama.cpp's tensor has spare rows behind the new blocks (as in parity.rs)
                let d = dump::diff(ours, &t.f[..ours.len()]);
                println!("c{c} {key:<24} {d}  ({} blocks)", ours.len() / 128);
                worst_attn = worst_attn.max(d.rel_l2);
                continue;
            }
            let d = dump::diff(&ours[ours.len() - t.f.len()..], &t.f);
            let residual = key.starts_with("l_last") || key.starts_with("hc_combine");
            if !residual {
                println!("c{c} {key:<24} {d}");
            }
            if key.starts_with("Qcur") || key.starts_with("Kcur") || key.starts_with("indexer_q") {
                worst_attn = worst_attn.max(d.rel_l2);
            }
            if residual && d.rel_l2 > worst.0 {
                worst = (d.rel_l2, key.clone());
            }
        }
        println!(
            "c{c}: {} cells, worst residual {:.2e} ({}), layer-3 q / k {worst_attn:.2e}",
            b - a,
            worst.0,
            worst.1
        );
        assert!(
            worst.0 < 2e-3 && worst_attn < 1e-4,
            "chunk {c}: {worst:?}, q / k {worst_attn:.2e}"
        );
    }
}
