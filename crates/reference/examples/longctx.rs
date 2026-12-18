//! Phase 3.10: long-context check of the sparse indexer against a tensor-dump directory.
//! The dump must hold `l_last-N`, `hc_combine-N` for the forced layers, `indexer_top_k-L`, `indexer_score-L`
//! and the last-token logits (`--no-logits`). The reference runs in chunks, with the residual of layers
//! 0..=L forced to llama.cpp's, so the indexer input of layer L is exact; layers after L run free.
//!   longctx DIR IDS_FILE [--layer L] [--chunk N] [--llama-cpu]
use reference::{KvFmt, Logits, Opts, Reference, State, Trace, dump, ops::Act};
use std::collections::BTreeSet;

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let dir = std::path::PathBuf::from(&a[0]);
    let ids: Vec<u32> = std::fs::read_to_string(&a[1])
        .unwrap()
        .trim()
        .split(',')
        .map(|s| s.parse().unwrap())
        .collect();
    let arg = |k: &str, d: usize| {
        a.iter()
            .position(|x| x == k)
            .map(|i| a[i + 1].parse().unwrap())
            .unwrap_or(d)
    };
    let (layer, chunk) = (arg("--layer", 3), arg("--chunk", 512));
    let emul = a.iter().any(|x| x == "--llama-cpu");
    let opts = Opts {
        act: if emul { Act::LlamaCpu } else { Act::F32 },
        kv: if emul { KvFmt::F16 } else { KvFmt::F32 },
    };
    let mp = gguf::locate::model_path();
    let w = model::Weights::open(&mp).unwrap();
    let c0 = dir.join("c0");
    let mut forced = Vec::new();
    for il in 0..=layer {
        for n in ["hc_combine", "l_last"] {
            let key = format!("{n}-{il}#0");
            forced.push((
                key.clone(),
                dump::read(c0.join(format!("{key}.bin"))).unwrap().f,
            ));
        }
    }
    let r = Reference::new(&w, opts);
    let mut st = State::new(&w);
    let (mut chosen, mut scores) = (Vec::new(), Vec::new());
    let mut last = Vec::new();
    let t0 = std::time::Instant::now();
    for (ci, ch) in ids.chunks(chunk).enumerate() {
        let mut tr = Trace::all();
        tr.only = vec![
            format!("indexer_topk_ours-{layer}"),
            format!("indexer_score_ours-{layer}"),
        ];
        let p0 = ci * chunk * 8192;
        for (k, v) in &forced {
            tr.force
                .insert(k.clone(), v[p0..p0 + ch.len() * 8192].to_vec());
        }
        let is_last = (ci + 1) * chunk >= ids.len();
        let out = r.forward(
            &mut st,
            ch,
            if is_last { Logits::Last } else { Logits::None },
            &mut tr,
        );
        chosen.extend_from_slice(&tr.map[&format!("indexer_topk_ours-{layer}#0")]);
        scores.extend_from_slice(&tr.map[&format!("indexer_score_ours-{layer}#0")]);
        last = out.logits;
        eprintln!(
            "chunk {ci}: {} tokens, {:.0} s total",
            ch.len(),
            t0.elapsed().as_secs_f64()
        );
    }

    // scores: llama [P, T] with -inf for invisible blocks; ours per token its visible blocks
    let rs = dump::read(c0.join(format!("indexer_score-{layer}#0.bin"))).unwrap();
    let pw = rs.ne[0] as usize;
    let mut theirs = Vec::new();
    for t in 0..ids.len() {
        theirs.extend_from_slice(&rs.f[t * pw..t * pw + (t + 1) / 4]);
    }
    println!(
        "indexer scores layer {layer}: {}",
        dump::diff(&scores, &theirs)
    );

    // top-k sets for tokens with more than 512 visible blocks
    let rk = dump::read(c0.join(format!("indexer_top_k-{layer}#0.bin"))).unwrap();
    let kw = rk.ne[0] as usize;
    let ki = rk.i.unwrap();
    let n_top = w.cfg.idx_top_k / w.cfg.compress_ratio;
    let (mut n_tok, mut equal, mut worst, mut missing) = (0, 0, n_top, 0);
    for (j, t) in (0..ids.len()).filter(|t| (t + 1) / 4 > n_top).enumerate() {
        let ours: BTreeSet<i32> = chosen[j * n_top..(j + 1) * n_top]
            .iter()
            .map(|&b| b as i32)
            .collect();
        let th: BTreeSet<i32> = ki[t * kw..t * kw + n_top].iter().copied().collect();
        let common = ours.intersection(&th).count();
        n_tok += 1;
        equal += (common == n_top) as usize;
        worst = worst.min(common);
        missing += n_top - common;
    }
    println!(
        "indexer top-{n_top} sets ({kw} cols in dump): {n_tok} tokens with selection, {equal} identical, worst overlap {worst}/{n_top}, {missing} block picks differ in total"
    );
    let ll = dump::read(dir.join("logits.bin")).unwrap().f;
    println!(
        "last-token logits: argmax ours {} ref {}  KL {:.2e}",
        dump::argmax(&last),
        dump::argmax(&ll),
        dump::kl_logits(&last, &ll)
    );
}
