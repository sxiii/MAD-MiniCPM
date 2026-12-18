//! Greedy generation vs llama.cpp (`tensor-dump --gen N` output). Each step is fed llama.cpp's token, so
//! all N steps are compared even after a divergence; a step disagrees when our argmax differs.
//!   generate DIR ID,ID,... [--llama-cpu] [--kv-f16] [--n N]
use reference::{KvFmt, Logits, Opts, Reference, State, Trace, dump, ops::Act};

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let dir = std::path::PathBuf::from(&a[0]);
    let prompt: Vec<u32> = a[1].split(',').map(|s| s.parse().unwrap()).collect();
    let opts = Opts {
        act: if a.iter().any(|x| x == "--llama-cpu") {
            Act::LlamaCpu
        } else {
            Act::F32
        },
        kv: if a.iter().any(|x| x == "--kv-f16") {
            KvFmt::F16
        } else {
            KvFmt::F32
        },
    };
    let steps: Vec<(u32, f32, u32, f32)> = std::fs::read_to_string(dir.join("gen.txt"))
        .unwrap()
        .lines()
        .map(|l| {
            let f: Vec<&str> = l.split_whitespace().collect();
            (
                f[0].parse().unwrap(),
                f[1].parse().unwrap(),
                f[2].parse().unwrap(),
                f[3].parse().unwrap(),
            )
        })
        .collect();
    let n = a
        .iter()
        .position(|x| x == "--n")
        .map(|i| a[i + 1].parse().unwrap())
        .unwrap_or(steps.len())
        .min(steps.len());
    let mp = gguf::locate::model_path();
    let w = model::Weights::open(&mp).unwrap();
    let r = Reference::new(&w, opts);
    let mut st = State::new(&w);
    let t0 = std::time::Instant::now();
    let mut out = r.forward(&mut st, &prompt, Logits::Last, &mut Trace::off());
    let t_prompt = t0.elapsed().as_secs_f64();
    let (mut first_miss, mut misses) = (None, 0);
    let t1 = std::time::Instant::now();
    for (i, &(lid, l1, lid2, l2)) in steps.iter().take(n).enumerate() {
        let lg = &out.logits;
        let ours = dump::argmax(lg) as u32;
        let mut sorted: Vec<f32> = lg.clone();
        sorted.sort_by(|x, y| y.total_cmp(x));
        if ours != lid {
            misses += 1;
            first_miss.get_or_insert(i);
            println!(
                "step {i:3}: ours {ours} ({:.3})  llama {lid} ({l1:.3}, 2nd {lid2} {l2:.3}, margin {:.3})  our logit for llama's pick {:.3}, our margin {:.3}",
                lg[ours as usize],
                l1 - l2,
                lg[lid as usize],
                sorted[0] - sorted[1]
            );
        }
        out = r.forward(&mut st, &[lid], Logits::Last, &mut Trace::off());
    }
    println!(
        "{} prompt tokens in {t_prompt:.1} s; {n} steps in {:.1} s; disagreements {misses}/{n}, first at {:?}",
        prompt.len(),
        t1.elapsed().as_secs_f64(),
        first_miss
    );
}
