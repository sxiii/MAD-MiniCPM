//! DSpark drafter parity vs llama.cpp's CPU backend, tensor-dump style.
//! `cargo test -p reference --release --test dspark_parity -- --ignored --nocapture`
//!
//! Oracle dump (CPU-only):
//! `tools/tensor-dump/dspark-dump -m <target> -d <dspark gguf> -o /tmp/dspark-dump
//!  -t 760,6511,314,9338,369`
//!
//! The drafter runs here on **llama's own feature rows** (feats.bin), so a mismatch is the drafter
//! math, not the target taps. Proposals are compared against path.txt (the sampler's argmax of the
//! biased logits per block row); per-layer `l_out` rel-L2 localises the first diverging layer.

use model::minicpm::MiniWeights;
use reference::dspark::{Dspark, DsparkState, DsparkWeights};
use reference::minicpm::{MiniRef, MiniState};

fn path(name: &str) -> Option<std::path::PathBuf> {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let p = root.join(name);
    p.exists().then_some(p)
}

/// Read a TDMP f32 dump: returns (ne0, ne1, data), flat index = ne0 index + ne0 * ne1 index.
fn read_dump(p: &std::path::Path) -> (usize, usize, Vec<f32>) {
    let b = std::fs::read(p).unwrap();
    let hdr = u32::from_le_bytes(b[0..4].try_into().unwrap());
    assert_eq!(hdr, 0x504d4454, "not a TDMP file: {:?}", p);
    let ne: [i64; 4] = unsafe { *(b[16..48].as_ptr().cast::<[i64; 4]>()) };
    let data: Vec<f32> = b[48..]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(data.len(), (ne[0] * ne[1]) as usize);
    (ne[0] as usize, ne[1] as usize, data)
}

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let mut num = 0f64;
    let mut den = 0f64;
    for (i, j) in a.iter().zip(b) {
        let d = (*i as f64) - (*j as f64);
        num += d * d;
        den += (*i as f64) * (*i as f64);
    }
    num.sqrt() / (den.sqrt() + 1e-12)
}

#[test]
#[ignore]
fn dspark_block_parity() {
    let (tp, dp) = (
        path("MiniCPM-V-4_7-35B-A3B-IQ4_XS.gguf").unwrap(),
        path("dspark-MiniCPM-V-4_7-35B-A3B-Q8_0.gguf").unwrap(),
    );
    let dump_env = std::env::var("DSPARK_DUMP").unwrap_or("/tmp/dspark-dump".into());
    let dump = std::path::PathBuf::from(&dump_env);
    assert!(dump.join("r0/path.txt").exists(), "run dspark-dump first (see header)");

    let tgt = MiniWeights::open(&tp).unwrap();
    let dw = DsparkWeights::open(&dp).unwrap();
    let d = Dspark { w: &dw };
    let tok = tokenizer::Tokenizer::from_gguf(&tgt.model).unwrap();

    // llama's own feature rows for the prompt tokens → inject at 0..n-1
    let (nf, nl, feats) = read_dump(&dump.join("r0/feats.bin"));
    assert_eq!(nf, 5 * 2048);
    let mut st = DsparkState::default();
    for i in 0..nl {
        d.inject(&mut st, &feats[i * nf..(i + 1) * nf], i as u64);
    }

    // the anchor: the target's argmax after the prompt (the prompt ids match the -t list)
    let ids = tok.encode("The capital of France is", false);
    assert_eq!(ids.len(), nl, "dump prompt length");
    let r = MiniRef::new(&tgt);
    let mut ms = MiniState::new(&tgt);
    let mut logits = Vec::new();
    for &id in &ids {
        logits = r.step(&mut ms, id);
    }
    let id_last = logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0 as u32;

    let nums: Vec<u32> = std::fs::read_to_string(dump.join("r0/path.txt"))
        .unwrap()
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .collect();
    eprintln!("anchor: mine {} / dump {}", id_last, nums[0]);
    assert_eq!(id_last, nums[0], "anchor mismatch");
    let oracle = &nums[1..];

    let mut l_outs = Vec::new();
    let out = d.propose_trace(&st, &tgt, id_last, nl as u64, &mut l_outs);
    eprintln!("proposals: {:?}", out.proposals);
    eprintln!("oracle:    {:?}", oracle);
    let text = tok.decode(&out.proposals);
    eprintln!("text:      {:?}", String::from_utf8_lossy(&text));

    // per-layer l_out: dump is [2048, 15] (flat r + 2048·c), mine is [15][2048]
    eprintln!("\nl_out rel-L2 per layer:");
    let mut first_bad = None;
    for il in 0..5 {
        let (n0, n1, lg) = read_dump(&dump.join(format!("r0/block/l_out-{il}#0.bin")));
        assert_eq!((n0, n1), (2048, 15));
        let mut mine = vec![0f32; 2048 * 15];
        for c in 0..15 {
            for rr in 0..2048 {
                mine[rr + 2048 * c] = l_outs[il][c * 2048 + rr];
            }
        }
        let v = rel_l2(&lg, &mine);
        let bad = v > 0.02 && first_bad.is_none();
        if bad {
            first_bad = Some(il);
        }
        eprintln!("  layer {il}: {v:.6}{}", if bad { "  <== first divergence" } else { "" });
    }
    if let Some(il) = first_bad {
        eprintln!("FIRST DIVERGENCE at drafter layer {il}");
    }

    // conf
    let (_, _, conf_dump) = read_dump(&dump.join("r0/conf.bin"));
    let conf_theirs: Vec<f32> = (0..15).map(|i| conf_dump[i * 2048]).collect();
    eprintln!("conf mine:   {:?}", out.conf.iter().map(|c| (c * 100.0).round() / 100.0).collect::<Vec<_>>());
    eprintln!("conf oracle: {:?}", conf_theirs.iter().map(|c| (c * 100.0).round() / 100.0).collect::<Vec<_>>());

    assert_eq!(out.proposals, oracle, "proposals differ from the oracle");
}