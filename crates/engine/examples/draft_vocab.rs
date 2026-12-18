//! Builds the static part of the draft-head shortlist (TODO 6.2): token ids ranked by how often they
//! occur in local text (source code, documentation), most frequent first. CPU only.
//!
//!   cargo run -p engine --release --example draft_vocab -- OUT.u32 DIR [DIR ...]
//!
//! Every 10th file is held out; the coverage of the held-out tokens by the top-N list is printed.
//! A miss only costs a rejected draft (the trunk verifies every token), never a wrong token.
use rayon::prelude::*;
use std::path::{Path, PathBuf};

const EXT: &[&str] = &[
    "rs", "c", "cc", "cpp", "h", "hpp", "py", "md", "txt", "toml", "json", "yaml", "yml", "sh",
    "js", "ts", "tsx", "html", "css", "go", "java", "cmake", "glsl", "comp", "rst", "tex", "lua",
    "zig",
];
/// Bytes read per root directory at most, and per file.
const ROOT_CAP: u64 = 96 << 20;
const FILE_CAP: u64 = 512 << 10;

fn walk(dir: &Path, out: &mut Vec<PathBuf>, left: &mut u64) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    let mut es: Vec<_> = rd.flatten().map(|e| e.path()).collect();
    es.sort();
    for p in es {
        if *left == 0 {
            return;
        }
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
        let Ok(md) = std::fs::symlink_metadata(&p) else {
            continue;
        };
        if md.is_dir() {
            if !name.starts_with('.') && !matches!(name, "target" | "build" | "node_modules") {
                walk(&p, out, left);
            }
        } else if md.is_file()
            && md.len() > 0
            && md.len() <= FILE_CAP
            && p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| EXT.contains(&e))
        {
            *left = left.saturating_sub(md.len());
            out.push(p);
        }
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    assert!(a.len() >= 3, "usage: draft_vocab OUT.u32 DIR [DIR ...]");
    let w = model::Weights::open(gguf::locate::model_path()).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let nv = w.cfg.vocab;
    let mut files = Vec::new();
    for d in &a[2..] {
        let (n0, mut left) = (files.len(), ROOT_CAP);
        walk(Path::new(d), &mut files, &mut left);
        println!(
            "{d}: {} files, {:.1} MB",
            files.len() - n0,
            (ROOT_CAP - left) as f64 / 1e6
        );
    }
    let t0 = std::time::Instant::now();
    let counts: Vec<(Vec<u32>, bool)> = files
        .par_iter()
        .enumerate()
        .filter_map(|(i, p)| {
            let s = String::from_utf8(std::fs::read(p).ok()?).ok()?;
            Some((tok.encode(&s, false), i % 10 == 9))
        })
        .collect();
    let (mut train, mut held) = (vec![0u64; nv], vec![0u64; nv]);
    for (ids, h) in &counts {
        let c = if *h { &mut held } else { &mut train };
        for &t in ids {
            c[t as usize] += 1;
        }
    }
    let (nt, nh): (u64, u64) = (train.iter().sum(), held.iter().sum());
    println!(
        "{} files tokenised in {:.1} s: {nt} training tokens, {nh} held out",
        counts.len(),
        t0.elapsed().as_secs_f64()
    );
    let mut order: Vec<u32> = (0..nv as u32).filter(|&t| train[t as usize] > 0).collect();
    order.sort_by_key(|&t| (std::cmp::Reverse(train[t as usize]), t));
    println!("{} distinct tokens seen", order.len());
    for n in [4096usize, 8192, 16384, 24576, 32768, 49152, 65536, 98304] {
        let n = n.min(order.len());
        let c: u64 = order[..n].iter().map(|&t| held[t as usize]).sum();
        println!(
            "  top {n:>6}: covers {:.3} % of the held-out tokens (misses 1 in {:.0})",
            100.0 * c as f64 / nh as f64,
            nh as f64 / (nh - c).max(1) as f64
        );
    }
    let bytes: Vec<u8> = order.iter().flat_map(|t| t.to_le_bytes()).collect();
    std::fs::write(&a[1], bytes).unwrap();
    println!("wrote {} ({} ids)", a[1], order.len());
}
