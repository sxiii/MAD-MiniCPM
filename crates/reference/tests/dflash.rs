//! Parity of the DFlash2 drafter reference with llama.cpp's CPU backend (TODO DF1).
//!
//! `tools/tensor-dump/dflash-dump` runs the target over a prompt, injects the features of the drafter's
//! target layers and drafts one block; a second round decodes two more tokens and drafts again (the
//! incremental path). Checked here, with llama.cpp's own feature rows as input:
//!   - the injected K and V of every layer, every named graph tensor of the block, the logits,
//!   - the selector lattice (candidate sets and pair scores) and the greedy path,
//!
//! and separately that the target reference's taps (mean of the 4 streams at the input of layers
//! 20/24/28/32/36) are those feature rows.
//!
//! Two runs per case, as in `parity.rs`: A = llama-CPU emulation (Q8 activation rounding, fp16 K/V) with
//! every layer started from llama.cpp's `l_out` of the layer before, which checks the structure to rounding
//! level; C = the f32 oracle free-running, the form the GPU drafter is compared with, which has to reach
//! the same proposals. The emulation is discontinuous (one flipped rounding step moves a row by ≈ 1e-4), so
//! A's bar is the noise of that, not 1e-7; rows whose inputs agree to 1e-7 agree to 1e-7 at their outputs.
//! Skipped when the model, a drafter file or a tool is absent.
use reference::dflash::{Dflash, DflashState, stream_mean};
use reference::{Logits, Opts, Reference, State, Trace, dump, ops::Act};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

const PROMPTS: &[(&str, &str)] = &[
    (
        "chat",
        "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nWrite a Rust \
         function that reverses a string.<|im_end|>\n<|im_start|>assistant\n<think>\n",
    ),
    (
        "code",
        "fn main() {\n    let v: Vec<u32> = (0..10).map(|x| x * x).collect();\n    println!(\"{:?}\", v);\n}\n\
         \nfn square_all(v: &[u32]) -> Vec<u32> {\n    v.iter().map(|x| x * x)",
    ),
];
const ROUNDS: usize = 2;

fn tool() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/tensor-dump/dflash-dump")
}
fn tensor_tool() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/tensor-dump/tensor-dump")
}

/// llama.cpp's residual after the layers before the tapped ones (`l_last-N`, `[2048, 4, T]`).
fn run_residuals(mp: &Path, out: &Path, ids: &[u32], layers: &[usize]) {
    let list: Vec<String> = ids.iter().map(u32::to_string).collect();
    let alt: Vec<String> = layers.iter().map(|l| (l - 1).to_string()).collect();
    let st = Command::new(tensor_tool())
        .arg("-m")
        .arg(mp)
        .arg("-o")
        .arg(out)
        .args(["-t", &list.join(",")])
        .args(["-f", &format!("^l_last-({})$", alt.join("|"))])
        .arg("--no-logits")
        .output()
        .unwrap();
    assert!(
        st.status.success(),
        "tensor-dump failed: {}",
        String::from_utf8_lossy(&st.stderr)
    );
}

struct Lat {
    cand_miss: usize,
    pairs: usize,
    score_worst: f32,
    same_path: bool,
}

/// Our lattice against llama.cpp's rows: 16 candidate ids (unordered), then `score[pred][succ]`.
fn lattice_diff(lat: &[f32], ours: &reference::dflash::Lattice, path: &[u32], d: usize) -> Lat {
    let k = ours.top_k;
    let mut r = Lat {
        cand_miss: 0,
        pairs: 0,
        score_worst: 0.0,
        same_path: false,
    };
    let mut prev: Vec<u32> = vec![path[0]; k];
    for i in 1..=ours.rows() {
        let row = &lat[i * d..(i + 1) * d];
        let theirs: Vec<u32> = row[..k].iter().map(|&v| v as u32).collect();
        let mut m = BTreeMap::new();
        for (p, &pt) in prev.iter().enumerate() {
            for (s, &stok) in theirs.iter().enumerate() {
                m.insert((pt, stok), row[k + p * k + s]);
            }
        }
        let mine = &ours.cand[(i - 1) * k..i * k];
        r.cand_miss += mine.iter().filter(|t| !theirs.contains(t)).count();
        let my_prev: Vec<u32> = if i == 1 {
            vec![path[0]; k]
        } else {
            ours.cand[(i - 2) * k..(i - 1) * k].to_vec()
        };
        for (p, &pt) in my_prev.iter().enumerate() {
            for (s, &stok) in mine.iter().enumerate() {
                if let Some(&v) = m.get(&(pt, stok)) {
                    r.score_worst = r.score_worst.max((ours.row_scores(i, p)[s] - v).abs());
                    r.pairs += 1;
                }
            }
        }
        prev = theirs;
    }
    let walk: Vec<u32> = ours.walk().iter().map(|p| p.token).collect();
    r.same_path = walk == path[1..];
    r
}

fn run_dump(mp: &Path, dp: &Path, out: &Path, ids: &[u32]) {
    let list: Vec<String> = ids.iter().map(u32::to_string).collect();
    let st = Command::new(tool())
        .arg("-m")
        .arg(mp)
        .arg("-d")
        .arg(dp)
        .arg("-o")
        .arg(out)
        .args(["-t", &list.join(",")])
        .args(["--rounds", &ROUNDS.to_string()])
        .output()
        .unwrap();
    assert!(
        st.status.success(),
        "dflash-dump failed: {}",
        String::from_utf8_lossy(&st.stderr)
    );
}

/// Worst relative distance of our traced tensors to the dumped ones in `dir` (those that exist there).
fn worst(tr: &Trace, dir: &Path) -> (f64, String, usize) {
    let mut w = (0f64, String::new(), 0);
    for key in &tr.order {
        let Ok(t) = dump::read(dir.join(format!("{key}.bin"))) else {
            continue;
        };
        if t.f.len() != tr.map[key].len() {
            continue;
        }
        let d = dump::diff(&tr.map[key], &t.f).rel_l2;
        if std::env::var_os("DFLASH_VERBOSE").is_some() {
            let rows = if t.ne[1] == 8 || t.ne[2] == 8 { 8 } else { 1 };
            let n = t.f.len() / rows;
            let per: Vec<String> = (0..rows)
                .map(|r| {
                    let o = r * n..(r + 1) * n;
                    format!(
                        "{:.0e}",
                        dump::diff(&tr.map[key][o.clone()], &t.f[o]).rel_l2
                    )
                })
                .collect();
            eprintln!("    {key:24} {d:.2e}  {}", per.join(" "));
        }
        w.2 += 1;
        if d > w.0 {
            w = (d, key.clone(), w.2);
        }
    }
    w
}

#[test]
fn dflash_matches_llama_cpp_cpu() {
    let mp = gguf::locate::model_path();
    if !mp.exists() || !tool().exists() || !tensor_tool().exists() {
        return eprintln!("model or a tool under tools/tensor-dump/ absent, skipped");
    }
    let w = model::Weights::open(&mp).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let base = Path::new(env!("CARGO_TARGET_TMPDIR")).join("dflash");
    let mut failures = Vec::new();
    let mut ran = 0;
    for file in gguf::locate::DFLASH_FILES {
        let Some(dp) = gguf::locate::dflash(file) else {
            eprintln!("{file} absent, skipped");
            continue;
        };
        let dw = model::draft::DraftWeights::open(&dp).unwrap();
        let c = &dw.cfg;
        let n_mask = c.block - 1;
        for (name, text) in PROMPTS {
            let ids = tok.encode(text, true);
            let dir = base.join(file).join(name);
            run_dump(&mp, &dp, &dir, &ids);
            ran += 1;
            let feats0 = dump::read(dir.join("r0/feats.bin")).unwrap().f;
            let fw = c.feat_width();
            let layer_rows = |x: &[f32], j: usize| -> Vec<f32> {
                x.chunks_exact(fw)
                    .flat_map(|r| r[j * c.d..(j + 1) * c.d].to_vec())
                    .collect()
            };

            // the taps: llama.cpp's feature rows are the stream mean of its residual before the layer,
            // and the reference's taps are that of its own residual
            run_residuals(&mp, &dir.join("res"), &ids, &c.target_layers);
            let r = Reference::new(&w, Opts::default());
            let mut st = State::new(&w);
            let mut tr = Trace::all();
            tr.only = c
                .target_layers
                .iter()
                .map(|l| format!("l_last-{}", l - 1))
                .collect();
            tr.taps = c.target_layers.iter().map(|&l| (l, Vec::new())).collect();
            r.forward(&mut st, &ids, Logits::None, &mut tr);
            let (mut tap_def, mut tap_own, mut tap_free) = (0f64, 0f64, 0f64);
            for (j, il) in c.target_layers.iter().enumerate() {
                let key = format!("l_last-{}#0", il - 1);
                let theirs = dump::read(dir.join("res/c0").join(format!("{key}.bin"))).unwrap();
                let f = layer_rows(&feats0, j);
                tap_def = tap_def.max(dump::diff(&stream_mean(&theirs.f), &f).rel_l2);
                tap_own = tap_own.max(dump::diff(&tr.taps[il], &stream_mean(&tr.map[&key])).rel_l2);
                tap_free = tap_free.max(dump::diff(&tr.taps[il], &f).rel_l2);
            }

            let mut emu = Dflash::new(&dw, &w, Act::LlamaCpu);
            emu.kv_f16 = true;
            let oracle = Dflash::new(&dw, &w, Act::F32);
            // the replay's form of the oracle (weights dequantised once) is the oracle
            let dense = (file == gguf::locate::DFLASH_FILES[0] && *name == "chat")
                .then(|| Dflash::dense(&dw, &w));
            let (mut sa, mut sc) = (DflashState::default(), DflashState::default());
            for round in 0..ROUNDS {
                let rd = dir.join(format!("r{round}"));
                let feats = dump::read(rd.join("feats.bin")).unwrap().f;
                let path: Vec<u32> = std::fs::read_to_string(rd.join("path.txt"))
                    .unwrap()
                    .split_whitespace()
                    .map(|v| v.parse().unwrap())
                    .collect();
                let lat = dump::read(rd.join("lattice.bin")).unwrap().f;

                // A: emulation, every layer from llama.cpp's l_out of the layer before
                let mut tr = Trace::all();
                emu.inject(&mut sa, &feats, &mut tr);
                let inj = worst(&tr, &rd.join("inject"));
                let mut tr = Trace::all();
                for il in 0..c.n_layer {
                    let key = format!("l_out-{il}#0");
                    let t = dump::read(rd.join("block").join(format!("{key}.bin"))).unwrap();
                    tr.force.insert(key, t.f);
                }
                let out = emu.block(&sa, path[0], n_mask, &mut tr);
                let blk = worst(&tr, &rd.join("block"));
                let la = lattice_diff(&lat, &out.lattice, &path, c.d);

                // C: the f32 oracle on its own
                oracle.inject(&mut sc, &feats, &mut Trace::off());
                let mut tr = Trace::all();
                tr.only = vec!["result_output".into()];
                let out = oracle.block(&sc, path[0], n_mask, &mut tr);
                if let Some(d) = &dense {
                    let o2 = d.block(&sc, path[0], n_mask, &mut Trace::off());
                    assert_eq!(o2.logits, out.logits, "dense oracle");
                    assert_eq!(o2.lattice.score, out.lattice.score, "dense oracle");
                }
                let free = worst(&tr, &rd.join("block"));
                let lc = lattice_diff(&lat, &out.lattice, &path, c.d);
                let p: Vec<String> = out
                    .lattice
                    .walk()
                    .iter()
                    .map(|p| format!("{:.2}", p.p))
                    .collect();

                eprintln!(
                    "{file} {name:5} r{round} {:3} cells | taps: definition {tap_def:.1e}, own {tap_own:.1e}, \
                     free-running {tap_free:.1e} | A emul+force: inject {:.1e} ({} tensors), block worst {:.1e} \
                     ({}, {} tensors), {} candidates differ, {} pair scores within {:.1e}, path {} | C f32 \
                     free: logits {:.1e}, {} candidates differ, pair scores within {:.1e}, path {} | p {}",
                    sa.n,
                    inj.0,
                    inj.2,
                    blk.0,
                    blk.1,
                    blk.2,
                    la.cand_miss,
                    la.pairs,
                    la.score_worst,
                    if la.same_path { "equal" } else { "DIFFERS" },
                    free.0,
                    lc.cand_miss,
                    lc.score_worst,
                    if lc.same_path { "equal" } else { "DIFFERS" },
                    p.join(" "),
                );
                let ok = tap_def < 1e-5
                    && tap_own < 1e-6
                    && tap_free < 0.3
                    && inj.0 < 1e-4
                    && inj.2 == 1 + 2 * c.n_layer
                    && blk.0 < 2e-2
                    && blk.2 >= 12 * c.n_layer
                    && la.cand_miss <= 1
                    && la.score_worst < 5e-2
                    && la.same_path
                    && lc.same_path;
                if !ok {
                    failures.push(format!("{file} {name} r{round}"));
                }
            }
        }
    }
    assert!(failures.is_empty(), "outside tolerance: {failures:?}");
    if ran == 0 {
        eprintln!("no drafter file found, skipped");
    }
}
