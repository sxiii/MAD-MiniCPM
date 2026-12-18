//! The float oracle's logits for a token file (TODO 9.1b): `Act::F32`, true f32 K/V, chunks of 64.
//!   logits TOKFILE OUTDIR N FROM [--llama-cpu] [--kv-f16] [--kv-q8] [--kv-q4] [--kv-q4_0] [--chunk C]
//! `--llama-cpu --kv-f16` = the emulation of llama.cpp's CPU backend (activations rounded as ggml does).
//! The `--kv-*` flags pick the K/V cache format (TODO F22); the indexer keys stay f16 in all of them.
//! writes OUTDIR/logits.bin (TDMP, positions FROM .. N-1) and OUTDIR/from. About 0.3 s per token.
use reference::{KvFmt, Logits, Opts, Reference, State, Trace, ops::Act};
use std::io::Write;

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let toks: Vec<u32> = std::fs::read_to_string(&a[0])
        .unwrap()
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|s| !s.is_empty())
        .map(|s| s.parse().unwrap())
        .collect();
    let out = std::path::PathBuf::from(&a[1]);
    let n: usize = a[2].parse().unwrap();
    let from: usize = a.get(3).map_or(0, |s| s.parse().unwrap());
    assert!(from < n && n <= toks.len());
    let mp = gguf::locate::model_path();
    let w = model::Weights::open(&mp).unwrap();
    let vocab = w.cfg.vocab;
    let flag = |k: &str| a.iter().any(|x| x == k);
    let chunk: usize = a
        .iter()
        .position(|x| x == "--chunk")
        .map_or(64, |i| a[i + 1].parse().unwrap());
    let opts = Opts {
        act: if flag("--llama-cpu") {
            Act::LlamaCpu
        } else {
            Act::F32
        },
        kv: if flag("--kv-f16") {
            KvFmt::F16
        } else if flag("--kv-q8") {
            KvFmt::Q8
        } else if flag("--kv-q4") {
            KvFmt::Q4
        } else if flag("--kv-q4_0") {
            KvFmt::Q4_0
        } else {
            KvFmt::F32
        },
    };
    let r = Reference::new(&w, opts);
    let mut st = State::new(&w);
    std::fs::create_dir_all(&out).unwrap();
    let mut f = std::io::BufWriter::new(std::fs::File::create(out.join("logits.bin")).unwrap());
    f.write_all(b"TDMP").unwrap();
    for v in [1u32, 0, 4] {
        f.write_all(&v.to_le_bytes()).unwrap();
    }
    for v in [vocab as i64, (n - from) as i64, 1, 1] {
        f.write_all(&v.to_le_bytes()).unwrap();
    }
    let t0 = std::time::Instant::now();
    let mut pos = 0;
    while pos < n {
        let m = (n - pos).min(chunk);
        let want = if pos + m > from {
            Logits::All
        } else {
            Logits::None
        };
        let o = r.forward(&mut st, &toks[pos..pos + m], want, &mut Trace::off());
        if want == Logits::All {
            assert_eq!(o.rows.len(), m);
            for j in 0..m {
                if pos + j >= from {
                    for v in &o.logits[j * vocab..(j + 1) * vocab] {
                        f.write_all(&v.to_le_bytes()).unwrap();
                    }
                }
            }
        }
        pos += m;
        eprintln!("{pos}/{n}  {:.0} s", t0.elapsed().as_secs_f64());
    }
    f.flush().unwrap();
    std::fs::write(out.join("from"), format!("{from}\n")).unwrap();
}
