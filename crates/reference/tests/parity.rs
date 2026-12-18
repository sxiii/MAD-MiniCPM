//! Parity of the CPU reference with llama.cpp's CPU backend (Phase 3.1–3.7).
//!
//! For each prompt, `tools/tensor-dump` records llama.cpp's residual after every sub-block, the MoE expert
//! ids, the indexer tensors of layer 3 and the last-token logits (f32 KV cache on both sides). Then:
//!   A. llama-CPU emulation + teacher forcing (each layer starts from llama.cpp's residual): checks the
//!      structure of every layer to rounding level.
//!   B. f32 oracle + teacher forcing: the per-layer distance caused by llama.cpp's Q8 activation rounding.
//!   C. f32 oracle free-running: end-to-end agreement of the last-token distribution.
//! Skipped when the model or the tool binary is absent. Tolerances: see TODO-history.md Phase 3.1.
use reference::{KvFmt, Logits, Opts, Reference, State, Trace, dump, ops::Act};
use std::path::{Path, PathBuf};
use std::process::Command;

const PROMPTS: &[(&str, &str)] = &[
    (
        "eos",
        "Hi there<|endoftext|>A B C D, and then the quick brown fox",
    ),
    (
        "chat",
        "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nWrite a Rust \
         function that reverses a string.<|im_end|>\n<|im_start|>assistant\n<think>\n",
    ),
    (
        "code",
        "fn main() {\n    let v: Vec<u32> = (0..10).map(|x| x * x).collect();\n    println!(\"{:?}\", v);\n}\n",
    ),
    (
        "cjk",
        "日本語の文章と中文句子，混在している。Ünïcödé façade — naïve café.",
    ),
    (
        "long",
        "The history of computing is a story of abstraction layered upon abstraction. Early machines were \
         programmed by physically rewiring circuits; later, stored programs allowed instructions to live in \
         memory alongside data. Assembly languages gave mnemonic names to opcodes, and compilers translated \
         higher-level notations into machine code. Each step traded some control for productivity, and each \
         generation of engineers learned to trust the layer beneath them. Today a single line of a scripting \
         language may set in motion millions of transistors switching billions of times per second, guided \
         by operating systems, virtual machines, just-in-time compilers and microcode, none of which the \
         programmer needs to see. Yet performance engineering repeatedly forces us to peel those layers back: \
         to count cache lines, to align memory, to reason about the width of a vector register or the depth \
         of a pipeline. The best systems programmers move fluidly between levels, and the best tools make \
         that movement cheap.",
    ),
];

fn paths() -> Option<(PathBuf, PathBuf)> {
    let mp = gguf::locate::model_path();
    let tool = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/tensor-dump/tensor-dump");
    (mp.exists() && tool.exists()).then_some((mp, tool))
}

fn run_dump(tool: &Path, mp: &Path, out: &Path, ids: &[u32]) {
    let list: Vec<String> = ids.iter().map(u32::to_string).collect();
    let st = Command::new(tool)
        .arg("-m")
        .arg(mp)
        .arg("-o")
        .arg(out)
        .args(["-t", &list.join(",")])
        .args(["-f", r"^(l_last|hc_combine|ffn_moe_topk)-\d+$"])
        .args(["-f", r"^indexer_(pool_k_new|score|k_raw)-3$"])
        .output()
        .unwrap();
    assert!(
        st.status.success(),
        "tensor-dump failed: {}",
        String::from_utf8_lossy(&st.stderr)
    );
}

fn residual_force(dir: &Path, n_layer: usize) -> std::collections::BTreeMap<String, Vec<f32>> {
    let mut m = std::collections::BTreeMap::new();
    for il in 0..n_layer {
        for n in ["hc_combine", "l_last"] {
            let key = format!("{n}-{il}#0");
            m.insert(
                key.clone(),
                dump::read(dir.join(format!("{key}.bin"))).unwrap().f,
            );
        }
    }
    m
}

struct Run {
    worst_residual: (f64, String),
    /// layer-3 indexer: rel_l2 of the pooled keys and of the visible block scores
    indexer: (f64, f64),
    topk_mismatch: usize,
    kl: f64,
    argmax: (usize, usize),
}

fn run(
    w: &model::Weights,
    dir: &Path,
    ids: &[u32],
    act: Act,
    force: bool,
    last_logits: &[f32],
) -> Run {
    // llama.cpp's flash attention reads K/V as F16 (default cache type): emulated in the llama-CPU mode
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
    let mut tr = Trace::all();
    tr.only = (0..w.cfg.n_layer)
        .flat_map(|il| ["hc_combine", "l_last", "ffn_moe_topk"].map(|n| format!("{n}-{il}")))
        .chain(["indexer_pool_k_new-3".into(), "indexer_score_ours-3".into()])
        .collect();
    if force {
        tr.force = residual_force(dir, w.cfg.n_layer);
    }
    let out = r.forward(&mut st, ids, Logits::Last, &mut tr);
    let mut worst = (0f64, String::new());
    let mut topk_mismatch = 0;
    let nu = w.cfg.n_expert_used;
    let indexer = indexer_diff(dir, &tr, ids.len());
    for key in tr.order.iter().filter(|k| !k.starts_with("indexer")) {
        let t = dump::read(dir.join(format!("{key}.bin"))).unwrap();
        // llama.cpp drops the non-output rows before the last layer's FFN: compare the tail
        let ours = &tr.map[key][tr.map[key].len() - t.f.len()..];
        if key.starts_with("ffn_moe_topk") {
            for (a, b) in ours.chunks(nu).zip(t.f.chunks(nu)) {
                let (mut a, mut b) = (a.to_vec(), b.to_vec());
                a.sort_by(f32::total_cmp);
                b.sort_by(f32::total_cmp);
                topk_mismatch += (a != b) as usize;
            }
        } else {
            let d = dump::diff(ours, &t.f).rel_l2;
            if d > worst.0 {
                worst = (d, key.clone());
            }
        }
    }
    Run {
        indexer,
        worst_residual: worst,
        topk_mismatch,
        kl: dump::kl_logits(&out.logits, last_logits),
        argmax: (dump::argmax(&out.logits), dump::argmax(last_logits)),
    }
}

/// llama.cpp pools a padded number of blocks and stores scores as `[n_pool_padded, T]` with -inf for
/// invisible blocks; ours are the complete blocks and, per token, the scores of its visible blocks.
fn indexer_diff(dir: &Path, tr: &Trace, n_tok: usize) -> (f64, f64) {
    let pooled = &tr.map["indexer_pool_k_new-3#0"];
    let rp = dump::read(dir.join("indexer_pool_k_new-3#0.bin")).unwrap();
    let dp = dump::diff(pooled, &rp.f[..pooled.len()]).rel_l2;
    let rs = dump::read(dir.join("indexer_score-3#0.bin")).unwrap();
    let width = rs.ne[0] as usize;
    let mut theirs = Vec::new();
    for t in 0..n_tok {
        theirs.extend_from_slice(&rs.f[t * width..t * width + (t + 1) / 4]);
    }
    let ds = dump::diff(&tr.map["indexer_score_ours-3#0"], &theirs).rel_l2;
    (dp, ds)
}

#[test]
fn reference_matches_llama_cpp_cpu() {
    let Some((mp, tool)) = paths() else {
        return eprintln!("model or tools/tensor-dump/tensor-dump absent, skipped");
    };
    let w = model::Weights::open(&mp).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let base = Path::new(env!("CARGO_TARGET_TMPDIR")).join("parity");
    let mut failures = Vec::new();
    for (name, text) in PROMPTS {
        let ids = tok.encode(text, true);
        let dir = base.join(name);
        run_dump(&tool, &mp, &dir, &ids);
        let all = dump::read(dir.join("logits.bin")).unwrap().f;
        let last = all[all.len() - w.cfg.vocab..].to_vec();
        let dir = dir.join("c0");

        // A: emulation + forcing
        let a = run(&w, &dir, &ids, Act::LlamaCpu, true, &last);
        // B: oracle + forcing
        let b = run(&w, &dir, &ids, Act::F32, true, &last);
        // C: oracle free-running
        let c = run(&w, &dir, &ids, Act::F32, false, &last);

        eprintln!(
            "{name:5} {:3} tok | A emul+force: worst {:.1e} ({}) topk-miss {} kl {:.1e} indexer {:.1e}/{:.1e} | \
             B f32+force: worst {:.1e} ({}) topk-miss {} kl {:.1e} argmax {:?} | C f32 free: kl {:.1e} argmax {:?}",
            ids.len(),
            a.worst_residual.0,
            a.worst_residual.1,
            a.topk_mismatch,
            a.kl,
            a.indexer.0,
            a.indexer.1,
            b.worst_residual.0,
            b.worst_residual.1,
            b.topk_mismatch,
            b.kl,
            b.argmax,
            c.kl,
            c.argmax
        );
        let mut check = |ok: bool, what: String| {
            if !ok {
                failures.push(format!("{name}: {what}"));
            }
        };
        check(
            a.worst_residual.0 < 2e-3,
            format!("A residual {:?}", a.worst_residual),
        );
        check(a.kl < 1e-9, format!("A kl {}", a.kl));
        check(a.topk_mismatch == 0, format!("A topk {}", a.topk_mismatch));
        check(
            a.indexer.0 < 1e-3 && a.indexer.1 < 1e-3,
            format!("A indexer {:?}", a.indexer),
        );
        check(a.argmax.0 == a.argmax.1, "A argmax".into());
        check(
            b.worst_residual.0 < 0.1,
            format!("B residual {:?}", b.worst_residual),
        );
        check(b.kl < 1e-2, format!("B kl {}", b.kl));
        check(c.kl < 0.25, format!("C kl {}", c.kl));
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
