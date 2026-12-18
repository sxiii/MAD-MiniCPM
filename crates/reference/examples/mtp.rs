//! Phase 3.11: MTP block vs llama.cpp (`tools/tensor-dump/mtp-dump` output).
//!   mtp DIR ID,ID,... [--llama-cpu]
use reference::{KvFmt, Logits, MtpState, Opts, Reference, State, Trace, dump, ops::Act};

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let dir = std::path::PathBuf::from(&a[0]);
    let ids: Vec<u32> = a[1].split(',').map(|s| s.parse().unwrap()).collect();
    let emul = a.iter().any(|x| x == "--llama-cpu");
    let opts = Opts {
        act: if emul { Act::LlamaCpu } else { Act::F32 },
        kv: if emul { KvFmt::F16 } else { KvFmt::F32 },
    };
    let mp = gguf::locate::model_path();
    let w = model::Weights::open(&mp).unwrap();
    let (v, e, n) = (w.cfg.vocab, 8192, ids.len());
    let r = Reference::new(&w, opts);

    let mut st = State::new(&w);
    let out = r.forward(&mut st, &ids, Logits::Last, &mut Trace::off());
    let id_last = dump::argmax(&out.logits) as u32;
    let tgt_h = dump::read(dir.join("tgt_h.bin")).unwrap().f;
    println!(
        "target h_nextn (all rows): {}",
        dump::diff(&out.h_nextn, &tgt_h)
    );

    // catch-up: fed llama.cpp's target h rows so that only the MTP block is under test
    let mut hin = vec![0f32; n * e];
    hin[e..].copy_from_slice(&tgt_h[..(n - 1) * e]);
    let mut ms = MtpState::default();
    let mut tr = Trace::all();
    let mo = r.forward_mtp(&mut ms, &ids, &hin, Logits::All, &mut tr);
    for key in &tr.order {
        let Ok(t) = dump::read(dir.join("catchup").join(format!("{key}.bin"))) else {
            continue;
        };
        if t.f.len() == tr.map[key].len() {
            println!("  {key:32} {}", dump::diff(&tr.map[key], &t.f));
            if a.iter().any(|x| x == "--detail") {
                let o = &tr.map[key];
                let wd = o.len() / n;
                let per: Vec<String> = (0..n)
                    .map(|k| {
                        format!(
                            "{:.0e}",
                            dump::diff(&o[k * wd..(k + 1) * wd], &t.f[k * wd..(k + 1) * wd]).rel_l2
                        )
                    })
                    .collect();
                println!("  {:32}   per token: {}", "", per.join(" "));
            }
        }
    }
    let ml = dump::read(dir.join("mtp_logits.bin")).unwrap().f;
    let mh = dump::read(dir.join("mtp_h.bin")).unwrap().f;
    println!("MTP catch-up h_out: {}", dump::diff(&mo.h_nextn, &mh));
    let (mut agree, mut worst_kl) = (0, 0f64);
    for (o, rf) in mo.logits.chunks(v).zip(ml.chunks(v)) {
        agree += (dump::argmax(o) == dump::argmax(rf)) as usize;
        worst_kl = worst_kl.max(dump::kl_logits(o, rf));
    }
    println!("MTP catch-up logits: argmax equal {agree}/{n}, worst KL {worst_kl:.2e}");

    // draft chain from our own target output (as the engine would run it)
    let want: Vec<u32> = std::fs::read_to_string(dir.join("drafts.txt"))
        .unwrap()
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .collect();
    let mut ms = MtpState::default();
    let mut hin = vec![0f32; n * e];
    hin[e..].copy_from_slice(&out.h_nextn[..(n - 1) * e]);
    r.forward_mtp(&mut ms, &ids, &hin, Logits::None, &mut Trace::off());
    let mut got = vec![id_last];
    let (mut tok, mut h) = (id_last, out.h_nextn[(n - 1) * e..].to_vec());
    for _ in 1..want.len() {
        let o = r.forward_mtp(&mut ms, &[tok], &h, Logits::Last, &mut Trace::off());
        tok = dump::argmax(&o.logits) as u32;
        h = o.h_nextn;
        got.push(tok);
    }
    println!(
        "drafts (id_last, d1..): ours {got:?}  llama {want:?}  {}",
        if got == want { "EQUAL" } else { "DIFFER" }
    );
}
