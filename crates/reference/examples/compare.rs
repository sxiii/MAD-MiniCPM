//! Run the reference on a token list and compare every traced tensor with a tensor-dump directory.
//!   cargo run --release -p reference --example compare -- DUMPDIR ID,ID,... [--llama-cpu] [--kv-f16] [--chunk N]
use reference::{KvFmt, Logits, Opts, Reference, State, Trace, dump, ops::Act};

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let dir = std::path::PathBuf::from(&a[0]);
    let toks: Vec<u32> = a[1].split(',').map(|s| s.parse().unwrap()).collect();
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
    let chunk = a
        .iter()
        .position(|x| x == "--chunk")
        .map(|i| a[i + 1].parse().unwrap())
        .unwrap_or(toks.len());
    let mp = gguf::locate::model_path();
    let w = model::Weights::open(&mp).unwrap();
    let r = Reference::new(&w, opts);
    let mut st = State::new(&w);
    let mut logits = Vec::new();
    for (ci, ch) in toks.chunks(chunk).enumerate() {
        let mut tr = Trace::all();
        if a.iter().any(|x| x == "--force") {
            let cdir = dir.join(format!("c{ci}"));
            for il in 0..w.cfg.n_layer {
                for n in ["hc_combine", "l_last"] {
                    let key = format!("{n}-{il}#0");
                    if let Ok(t) = dump::read(cdir.join(format!("{key}.bin"))) {
                        tr.force.insert(key, t.f);
                    }
                }
            }
        }
        let t0 = std::time::Instant::now();
        let out = r.forward(&mut st, ch, Logits::All, &mut tr);
        eprintln!(
            "chunk {ci}: {} tokens in {:.1} s",
            ch.len(),
            t0.elapsed().as_secs_f64()
        );
        logits.extend(out.logits);
        let cdir = dir.join(format!("c{ci}"));
        for key in &tr.order {
            let p = cdir.join(format!("{key}.bin"));
            let Ok(t) = dump::read(&p) else { continue };
            let full = &tr.map[key];
            // llama.cpp may drop non-output rows in the last layer: compare the tail
            let ours = &full[full.len().saturating_sub(t.f.len())..];
            if ours.len() != t.f.len() {
                println!(
                    "{key:40} SHAPE ours {} ref {} {:?}",
                    ours.len(),
                    t.f.len(),
                    t.ne
                );
                continue;
            }
            if t.i.is_some() {
                let same = ours.iter().zip(&t.f).filter(|(a, b)| a == b).count();
                println!("{key:40} ids equal {same}/{}", ours.len());
            } else {
                println!("{key:40} {}", dump::diff(ours, &t.f));
                if a.iter().any(|x| x == "--detail") {
                    let n = ch.len() * ours.len() / full.len();
                    let wdt = ours.len() / n;
                    let per: Vec<String> = (0..n)
                        .map(|k| {
                            format!(
                                "{:.0e}",
                                dump::diff(
                                    &ours[k * wdt..(k + 1) * wdt],
                                    &t.f[k * wdt..(k + 1) * wdt]
                                )
                                .rel_l2
                            )
                        })
                        .collect();
                    println!("{:40}   per token: {}", "", per.join(" "));
                }
            }
        }
    }
    if let Ok(t) = dump::read(dir.join("logits.bin")) {
        let v = w.cfg.vocab;
        for (k, (o, rf)) in logits.chunks(v).zip(t.f.chunks(v)).enumerate() {
            println!(
                "logits[{k}] argmax ours {} ref {}  kl {:.2e}  {}",
                dump::argmax(o),
                dump::argmax(rf),
                dump::kl_logits(o, rf),
                dump::diff(o, rf)
            );
        }
    }
}
