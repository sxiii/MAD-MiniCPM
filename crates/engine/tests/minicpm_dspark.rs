//! GPU DSpark drafter parity against the llama.cpp CPU oracle dump (phase 4).
//! `cargo test -p engine --release --test minicpm_dspark -- --ignored --nocapture`
//!
//! Oracle: `tools/tensor-dump/dspark-dump -m <target> -d <drafter> -o /tmp/dspark-dump
//!  -t 760,6511,314,9338,369 --rounds 1` — this test replays round 0: the five dumped feature rows
//!  are injected at positions 0..5, then the block is drafted at position 5 with the dumped anchor.
//! The proposals must match `path.txt` exactly and the confidences the dump's `conf.bin`.
//!
//! Env: `MINICPM_GGUF`, `DSPARK_GGUF`, `DSPARK_DUMP` (default /tmp/dspark-dump).

use engine::minicpm_dspark::{DsparkDrafter, BLOCK};
use engine::weights::load;
use gpu::Gpu;

fn path(name: &str) -> Option<std::path::PathBuf> {
    if let Ok(p) = std::env::var(name) {
        return Some(std::path::PathBuf::from(p));
    }
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let p = root.join(name);
    p.exists().then_some(p)
}

/// TDMP f32 dump: (ne, data), flat index = i0 + ne0·(i1 + ne1·i2).
fn read_dump(p: &std::path::Path) -> ([i64; 4], Vec<f32>) {
    let b = std::fs::read(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
    assert_eq!(u32::from_le_bytes(b[0..4].try_into().unwrap()), 0x504d4454);
    let ne: [i64; 4] = unsafe { *(b[16..48].as_ptr().cast::<[i64; 4]>()) };
    let data: Vec<f32> = b[48..]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    (ne, data)
}

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let mut num = 0f64;
    let mut den = 0f64;
    for (i, j) in a.iter().zip(b) {
        let d = (*i as f64) - (*j as f64);
        num += d * d;
        den += (*j as f64) * (*j as f64);
    }
    num.sqrt() / (den.sqrt() + 1e-12)
}

#[test]
#[ignore = "needs the GPU and the GGUFs"]
fn dspark_gpu_parity() {
    let Some(tp) = path("MINICPM_GGUF").or(path("MiniCPM-V-4_7-35B-A3B-IQ4_XS.gguf")) else {
        eprintln!("skip: target GGUF not found");
        return;
    };
    let Some(dp) = path("DSPARK_GGUF").or(path("dspark-MiniCPM-V-4_7-35B-A3B-Q8_0.gguf")) else {
        eprintln!("skip: drafter GGUF not found");
        return;
    };
    let dump = std::path::PathBuf::from(
        std::env::var("DSPARK_DUMP").unwrap_or("/tmp/dspark-dump".into()),
    );
    let r0 = dump.join("r0");
    assert!(r0.join("path.txt").exists(), "run dspark-dump first");

    let tmodel = gguf::Model::open(&tp).unwrap();
    let dmodel = gguf::Model::open(&dp).unwrap();
    let g = Gpu::new().unwrap();
    let (dw, _) = load(&g, &tmodel, 1 << 30).unwrap();
    let (dww, _) = load(&g, &dmodel, 1 << 28).unwrap();

    // the dump's round 0: five prompt tokens injected at 0..5, block at 5
    let (fne, feats) = read_dump(&r0.join("feats.bin"));
    assert_eq!(fne[0], 5 * 2048);
    let nctx = fne[1] as usize;
    let path_txt = std::fs::read_to_string(r0.join("path.txt")).unwrap();
    let oracle: Vec<u32> = path_txt
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .collect();
    let anchor = oracle[0];
    let oracle_prop: Vec<u32> = oracle[1..].to_vec();
    assert_eq!(oracle_prop.len(), BLOCK as usize);

    let mut d = DsparkDrafter::new(&g, &tmodel, &dw, &dmodel, &dww, 64, false).unwrap();
    for i in 0..nctx {
        d.inject_run(&feats[i * fne[0] as usize..(i + 1) * fne[0] as usize], i as u32)
            .unwrap();
    }
    let out = d.draft_run(anchor, nctx as u32, nctx as u32).unwrap();
    eprintln!("anchor:  {anchor}");
    eprintln!("proposals: {:?}", out.proposals);
    eprintln!("oracle:    {:?}", oracle_prop);
    assert_eq!(
        out.proposals, oracle_prop,
        "proposals differ from the llama.cpp oracle"
    );

    // confidences: conf.bin is the [2048, 15] broadcast of the per-slot scalar
    let (cne, cdata) = read_dump(&r0.join("conf.bin"));
    assert_eq!(cne[0], 2048);
    let mut worst = 0f32;
    for i in 0..BLOCK as usize {
        let c = cdata[i * cne[0] as usize];
        worst = worst.max((c - out.conf[i]).abs());
    }
    eprintln!("conf worst |Δ|: {worst:.4}");
    eprintln!("conf mine:   {:?}", out.conf.iter().map(|c| (*c * 100.0).round() / 100.0).collect::<Vec<_>>());
    assert!(worst < 0.02, "confidence differs: {worst}");

    // residual stream after the last layer vs the dump's l_out-4 (f16 KV + softmax noise allowed)
    let (lne, ldata) = read_dump(&r0.join("block/l_out-4#0.bin"));
    assert_eq!(lne[0], 2048);
    let res = d.dump_res().unwrap();
    let mut t = vec![0f32; BLOCK as usize * 2048];
    for c in 0..BLOCK as usize {
        for r in 0..2048 {
            t[c * 2048 + r] = ldata[r + 2048 * c];
        }
    }
    let rl = rel_l2(&res, &t);
    eprintln!("l_out rel-L2 (GPU vs dump): {rl:.6}");
    assert!(rl < 0.05, "l_out diverged: {rl}");

    d.destroy();
    dww.free(&g);
    dw.free(&g);
    eprintln!("dspark_gpu_parity ok");
}