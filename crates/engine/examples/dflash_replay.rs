//! TODO DF3: offline replay of the DFlash2 drafter on real engine output (CPU only, no GPU).
//!
//!   cargo run -p engine --release --example dflash_replay -- --out FILE.jsonl [--drafter FILE.gguf]
//!       [--check N] TAPS …
//!
//! Reads the files of `examples/dflash_taps` (tokens and the drafter's input features per position) and
//! runs the CPU reference drafter (`reference::dflash`, f32) the way a serving loop would at every
//! generated position p: the features of the positions before p are in its cache, the block is
//! `[token p, MASK × 7]`, the selector's greedy walk proposes tokens p+1 … p+7. One JSON line per position:
//! the proposals, the selector probability of each, how many leading proposals equal the tokens the
//! engine emitted (`m`), how many tokens followed (`left`) and the region of the position (think,
//! answer, call). Positions are counted from the first tapped one: RoPE is relative, and the window
//! (2,048 cells) is what the taps hold.
//! `--check N`: for a file tapped from position 0, the CPU target reference decodes the first N tokens
//! and its taps are compared with the engine's.

use reference::dflash::{Dflash, DflashState};
use reference::{Logits, Opts, Reference, State, Trace, dump};
use std::io::Write;
use std::time::Instant;

fn arg(a: &[String], name: &str) -> Option<String> {
    a.iter()
        .position(|x| x == name)
        .and_then(|i| a.get(i + 1))
        .cloned()
}

struct Taps {
    np: usize,
    w0: usize,
    toks: Vec<u32>,
    /// One row of 10240 per position `w0 ..`.
    feats: Vec<f32>,
}

fn read_taps(path: &str) -> Taps {
    let b = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    assert_eq!(&b[..4], b"DFTP", "{path}: not a taps file");
    let u = |i: usize| u32::from_le_bytes(b[4 + 4 * i..8 + 4 * i].try_into().unwrap()) as usize;
    let (ver, np, n, w0, tapped, fw) = (u(0), u(1), u(2), u(3), u(4), u(5));
    assert!(
        ver == 1 && fw == 10240 && w0 + tapped + 1 == n,
        "{path}: header"
    );
    let words = |o: usize, k: usize| {
        b[o..o + 4 * k]
            .chunks_exact(4)
            .map(|c| c.try_into().unwrap())
    };
    let o = 28;
    Taps {
        np,
        w0,
        toks: words(o, n).map(u32::from_le_bytes).collect(),
        feats: words(o + 4 * n, tapped * fw)
            .map(f32::from_le_bytes)
            .collect(),
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let out = arg(&a, "--out").expect("--out FILE.jsonl");
    let check: usize = arg(&a, "--check").map_or(0, |v| v.parse().expect("--check N"));
    let mut files = Vec::new();
    let mut i = 1;
    while i < a.len() {
        match a[i].as_str() {
            "--out" | "--drafter" | "--check" => i += 2,
            f if f.starts_with("--") => panic!("unknown option {f}"),
            f => {
                files.push(f.to_string());
                i += 1;
            }
        }
    }
    assert!(!files.is_empty(), "no taps file given");
    let w = model::Weights::open(benchrun::default_model()).unwrap();
    let dpath = arg(&a, "--drafter")
        .map(std::path::PathBuf::from)
        .or_else(|| gguf::locate::dflash(gguf::locate::DFLASH_FILES[0]))
        .expect("no drafter file: --drafter FILE or AMD_DFLASH");
    let dw = model::draft::DraftWeights::open(&dpath).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let one = |s: &str| {
        let v = tok.encode(s, true);
        assert_eq!(v.len(), 1, "{s}");
        v[0]
    };
    let (think, think_end, call, call_end) = (
        one("<think>"),
        one("</think>"),
        one("<tool_call>"),
        one("</tool_call>"),
    );
    let t0 = Instant::now();
    let df = Dflash::dense(&dw, &w);
    eprintln!(
        "drafter {} dequantised in {:.1} s",
        dpath.file_name().unwrap().to_string_lossy(),
        t0.elapsed().as_secs_f64()
    );
    let c = &dw.cfg;
    let (fw, n_mask) = (c.feat_width(), c.block - 1);
    let mut f = std::io::BufWriter::new(std::fs::File::create(&out).unwrap());
    for path in &files {
        let t = read_taps(path);
        let name = std::path::Path::new(path)
            .file_stem()
            .unwrap()
            .to_string_lossy()
            .to_string();
        if check > 0 && t.w0 == 0 {
            let n = check.min(t.toks.len() - 1);
            let r = Reference::new(&w, Opts::default());
            let mut tr = Trace::off();
            tr.taps = c.target_layers.iter().map(|&l| (l, Vec::new())).collect();
            r.forward(&mut State::new(&w), &t.toks[..n], Logits::None, &mut tr);
            for (j, il) in c.target_layers.iter().enumerate() {
                let engine: Vec<f32> = (0..n)
                    .flat_map(|p| t.feats[p * fw + j * c.d..p * fw + (j + 1) * c.d].to_vec())
                    .collect();
                eprintln!(
                    "{name}: taps of layer {il} over {n} positions, engine against the CPU reference: {}",
                    dump::diff(&engine, &tr.taps[il])
                );
            }
        }
        // region of every position: the last marker at or before it
        let mut region = Vec::with_capacity(t.toks.len());
        let mut cur = "answer";
        for &id in &t.toks {
            if id == think {
                cur = "think";
            } else if id == call {
                cur = "call";
            }
            region.push(cur);
            if id == think_end || id == call_end {
                cur = "answer";
            }
        }
        let t0 = Instant::now();
        let mut st = DflashState::default();
        df.inject(&mut st, &t.feats[..(t.np - t.w0) * fw], &mut Trace::off());
        let (mut sum, mut rounds) = (0usize, 0usize);
        for p in t.np..t.toks.len() {
            assert_eq!(st.n, p - t.w0);
            let o = df.block(&st, t.toks[p], n_mask, &mut Trace::off());
            let walk = o.lattice.walk();
            let rest = &t.toks[p + 1..];
            let m = walk
                .iter()
                .zip(rest)
                .take_while(|(a, b)| a.token == **b)
                .count();
            sum += m;
            rounds += 1;
            let line = serde_json::json!({
                "file": name,
                "pos": p,
                "i": p - t.np,
                "region": region[p],
                "m": m,
                "left": rest.len(),
                "prop": walk.iter().map(|x| x.token).collect::<Vec<_>>(),
                "p": walk.iter().map(|x| (x.p * 1e4).round() / 1e4).collect::<Vec<_>>(),
            });
            writeln!(f, "{line}").unwrap();
            if p + 1 < t.toks.len() {
                let r = p - t.w0;
                df.inject(&mut st, &t.feats[r * fw..(r + 1) * fw], &mut Trace::off());
            }
        }
        f.flush().unwrap();
        eprintln!(
            "{name}: {rounds} positions, mean accepted prefix {:.2} of 7, {:.2} s per block",
            sum as f64 / rounds.max(1) as f64,
            t0.elapsed().as_secs_f64() / rounds.max(1) as f64
        );
    }
}
