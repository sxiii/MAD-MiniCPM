//! Which cells the sparse attention selects at depth (TODO T0): the input of a tiered K/V cache design.
//!
//!   cargo run -p engine --release --example sel_trace -- [--depths 32000,64000,126000] [--steps 384]
//!       [--prompt bench/workloads/long128k.txt] [--out bench/results/T0-<stamp>]
//!
//! Serving cache setup (131072 context, Q8_0 K/V), plain steps. The prompt text goes through prefill up
//! to each depth in turn; from there `steps` teacher-forced single steps on the text's own next tokens,
//! each with the debug selection copy ([`Decoder::snapshots`]): the selected blocks of the 10 trunk
//! attention layers. The text is one document, so a step's selection is also what a prefill column at
//! that position selects.
//!
//! Per depth, pooled over layers and per layer:
//! - recency: the share of selected blocks that lie within the last H tokens (a ring of the H most
//!   recent cells would hold them); the tail cells of the open block are always recent and not counted;
//! - LRU: the hit rate of a per-layer block cache of 1× … 32× the selection (512 blocks), least recently
//!   selected out first, after a warm-up of 64 steps;
//! - turnover: the share of a step's blocks the step before did not select.
//!
//! `<out>/sel-<depth>.bin`: per step u32 position, then per layer u32 n and n u32 block ids (LE).
//! `<out>/sel_trace.jsonl`: the numbers above.

use engine::decode::Decoder;
use engine::sample::SampleParams;
use engine::weights::load;
use gpu::Gpu;
use serde_json::json;
use std::collections::HashMap;
use std::io::Write as _;
use std::path::PathBuf;
use std::time::Instant;

const CTX: u32 = 131072;
const LAYERS: usize = 10;
const K: usize = 512;
const WARM: usize = 64;
const HORIZONS: [usize; 9] = [4096, 8192, 16384, 32768, 49152, 65536, 81920, 98304, 114688];
const LRU_X: [usize; 6] = [1, 2, 4, 8, 16, 32];

fn arg(a: &[String], k: &str, d: &str) -> String {
    a.iter()
        .position(|x| x == k)
        .map_or(d.to_string(), |i| a[i + 1].clone())
}

/// Block cache of `cap` entries, least recently selected out first: `last[block]` = step of its last use.
struct Lru {
    cap: usize,
    last: HashMap<u32, usize>,
    hits: u64,
    asked: u64,
}

impl Lru {
    fn touch(&mut self, step: usize, blocks: &[u32], count: bool) {
        for &b in blocks {
            let hit = self.last.insert(b, step).is_some();
            if count {
                self.asked += 1;
                self.hits += hit as u64;
            }
        }
        if self.last.len() > self.cap {
            let mut v: Vec<(usize, u32)> = self.last.iter().map(|(b, s)| (*s, *b)).collect();
            v.sort_unstable();
            for (_, b) in &v[..self.last.len() - self.cap] {
                self.last.remove(b);
            }
        }
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let depths: Vec<usize> = arg(&a, "--depths", "32000,64000,126000")
        .split(',')
        .map(|s| s.parse().unwrap())
        .collect();
    assert!(depths.windows(2).all(|w| w[0] < w[1]), "depths ascending");
    let steps: usize = arg(&a, "--steps", "384").parse().unwrap();
    assert!(steps > WARM + 1);
    let prompt = arg(&a, "--prompt", "bench/workloads/long128k.txt");
    let out = PathBuf::from(arg(
        &a,
        "--out",
        &format!("bench/results/T0-{}", benchrun::stamp()),
    ));
    std::fs::create_dir_all(&out).unwrap();
    let model_path = benchrun::default_model();
    let w = model::Weights::open(&model_path).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let ids = tok.encode(&std::fs::read_to_string(&prompt).unwrap(), true);
    let need = depths.last().unwrap() + steps;
    assert!(
        ids.len() >= need && need < CTX as usize,
        "{prompt}: {} tokens, need {need} inside {CTX}",
        ids.len()
    );
    let rows = model::ple::rows_for_sequence(&w.cfg, &ids);
    let ples = |p: usize, n: usize| -> Vec<f32> {
        rows[p..p + n]
            .iter()
            .flat_map(|r| model::ple::embedding(&w, r))
            .collect()
    };

    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &w.model, 1 << 30).unwrap();
    let mut dec = Decoder::with_kv(
        &g,
        &dw,
        CTX,
        w.cfg.rms_eps,
        w.cfg.rope_freq_base as f32,
        false,
        true,
    )
    .unwrap();
    dec.prefill_alloc().unwrap();
    dec.enable_snapshots().unwrap();
    let mut jl = benchrun::Jsonl::create(
        out.join("sel_trace.jsonl"),
        &model_path,
        json!({
            "runner": "examples/sel_trace", "ctx": CTX, "kv": "q8_0", "prompt": prompt,
            "prompt_tokens": ids.len(), "depths": depths, "steps": steps, "warm": WARM,
            "horizons": HORIZONS, "lru_x": LRU_X,
        }),
    )
    .unwrap();
    println!(
        "# T0 selection trace | ctx {CTX} Q8_0 | {prompt}: {} tokens | {steps} steps per depth",
        ids.len()
    );

    let greedy = SampleParams::greedy();
    let mut pos = 0usize;
    for &depth in &depths {
        let tp = Instant::now();
        while pos < depth {
            let n = (depth - pos).min(engine::decode::pf_max() as usize);
            dec.prefill(&ids[pos..pos + n], pos as u32, &ples(pos, n), false)
                .unwrap();
            pos += n;
        }
        let pf_s = tp.elapsed().as_secs_f64();
        let mut bin = std::io::BufWriter::new(
            std::fs::File::create(out.join(format!("sel-{depth}.bin"))).unwrap(),
        );
        // [layer][horizon] selected blocks inside the horizon; [layer] selected blocks
        let mut inside = vec![[0u64; HORIZONS.len()]; LAYERS];
        let mut total = vec![0u64; LAYERS];
        let mut fresh = vec![0u64; LAYERS];
        let mut lru: Vec<Vec<Lru>> = (0..LAYERS)
            .map(|_| {
                LRU_X
                    .iter()
                    .map(|x| Lru {
                        cap: x * K,
                        last: HashMap::new(),
                        hits: 0,
                        asked: 0,
                    })
                    .collect()
            })
            .collect();
        let mut before: Vec<Vec<u32>> = vec![Vec::new(); LAYERS];
        let ts = Instant::now();
        for s in 0..steps {
            dec.step(ids[pos], pos as u32, &ples(pos, 1), &greedy)
                .unwrap();
            let sel = dec.snapshots().unwrap().sel;
            assert_eq!(sel.len(), LAYERS);
            bin.write_all(&(pos as u32).to_le_bytes()).unwrap();
            let count = s >= WARM;
            for (l, blocks) in sel.iter().enumerate() {
                assert_eq!(blocks.len(), K.min((pos + 1) / 4), "layer {l} at {pos}");
                bin.write_all(&(blocks.len() as u32).to_le_bytes()).unwrap();
                for b in blocks {
                    bin.write_all(&b.to_le_bytes()).unwrap();
                }
                for c in &mut lru[l] {
                    c.touch(s, blocks, count);
                }
                if count {
                    total[l] += blocks.len() as u64;
                    for &b in blocks {
                        // tokens between the block's first cell and the position
                        let age = pos - b as usize * 4;
                        for (hi, h) in HORIZONS.iter().enumerate() {
                            inside[l][hi] += (age < *h) as u64;
                        }
                    }
                    fresh[l] += blocks
                        .iter()
                        .filter(|b| before[l].binary_search(b).is_err())
                        .count() as u64;
                }
                before[l] = blocks.clone();
            }
            pos += 1;
        }
        let step_s = ts.elapsed().as_secs_f64();
        bin.flush().unwrap();

        let pct = |n: u64, d: u64| 100.0 * n as f64 / d.max(1) as f64;
        let all: u64 = total.iter().sum();
        println!(
            "\n## depth {depth}: prefill {pf_s:.1} s, {steps} steps {step_s:.1} s, {} counted",
            steps - WARM
        );
        println!("selected blocks within the last H tokens, % (pooled | layers 3, 7, …, 39):");
        for (hi, h) in HORIZONS.iter().enumerate() {
            if *h >= depth + 4096 {
                continue;
            }
            let pooled: u64 = inside.iter().map(|r| r[hi]).sum();
            let per: Vec<String> = (0..LAYERS)
                .map(|l| format!("{:5.1}", pct(inside[l][hi], total[l])))
                .collect();
            println!("  H {h:>6}: {:5.1} | {}", pct(pooled, all), per.join(" "));
        }
        println!("LRU block cache hit rate, % (pooled | layers):");
        for (xi, x) in LRU_X.iter().enumerate() {
            let (h, n) = lru
                .iter()
                .fold((0, 0), |a, r| (a.0 + r[xi].hits, a.1 + r[xi].asked));
            let per: Vec<String> = lru
                .iter()
                .map(|r| format!("{:5.1}", pct(r[xi].hits, r[xi].asked)))
                .collect();
            println!(
                "  {x:>2}× ({:>5} blocks): {:5.1} | {}",
                x * K,
                pct(h, n),
                per.join(" ")
            );
        }
        let per: Vec<String> = (0..LAYERS)
            .map(|l| format!("{:5.1}", pct(fresh[l], total[l])))
            .collect();
        println!(
            "turnover, % of a step's blocks not selected the step before: {:5.1} | {}",
            pct(fresh.iter().sum(), all),
            per.join(" ")
        );
        jl.row(json!({
            "depth": depth, "prefill_s": pf_s, "step_s": step_s, "counted_steps": steps - WARM,
            "selected": total,
            "inside": inside.iter().map(|r| r.to_vec()).collect::<Vec<_>>(),
            "lru": lru.iter().map(|r| r.iter().map(|c| json!([c.hits, c.asked])).collect::<Vec<_>>())
                .collect::<Vec<_>>(),
            "fresh": fresh,
        }))
        .unwrap();
    }
    jl.end(json!({})).unwrap();
    dec.destroy();
    dw.free(&g);
}
