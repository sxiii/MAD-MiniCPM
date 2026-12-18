//! The MiniCPM-V 4.7 fp32 tower against llama.cpp's mtmd on the CPU.
//! `cargo test -p reference --release --test minicpmv_vit -- --ignored --nocapture`
//!
//! Oracle dump (CPU-only):
//! `tools/tensor-dump/vision-dump -m <target> --mmproj <mmproj> -o <dir>/small-f --threads 8
//!  --no-llm --image small.rgb 400 300 -f pos_embed -f layer_out -f vit_merger -f post_ln
//!  -f merger_normed -f merger_out -f ffn_inp -f attn_out`
//!
//! Env: `MINICPMV_DUMP` (dir with `small-f/` and `small.rgb`, default `~/dumps/minicpm-vision`),
//! `MMPROJ` (default the repo's `mmproj-model-f16.gguf`). Skipped when the dump is missing.
use reference::dump::{self, diff};
use reference::minicpmv_vit::Vit47;
use reference::ops::Act;
use std::path::{Path, PathBuf};

fn dumps() -> PathBuf {
    std::env::var("MINICPMV_DUMP")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            Path::new(&std::env::var("HOME").unwrap())
                .join("dumps/minicpm-vision")
        })
}

#[test]
#[ignore]
fn minicpmv_small_parity() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mmproj = std::env::var("MMPROJ")
        .map(PathBuf::from)
        .unwrap_or_else(|_| root.join("mmproj-model-f16.gguf"));
    let dir = dumps().join("small-f");
    let rgb_path = dumps().join("small.rgb");
    if !dir.join("embd.bin").exists() || !rgb_path.exists() {
        eprintln!("no dump in {} — skipped", dumps().display());
        return;
    }
    let m = gguf::Model::open(mmproj).unwrap();
    let vit = Vit47::new(&m, Act::F32).unwrap();
    let rgb = std::fs::read(&rgb_path).unwrap();
    assert_eq!(rgb.len(), 400 * 300 * 3);

    // seq.txt: "I 64 2" — 63 cells + 1 suffix row
    let seq = std::fs::read_to_string(dir.join("seq.txt")).unwrap();
    let words: Vec<&str> = seq.split_whitespace().collect();
    let pos = words.iter().position(|w| *w == "I").unwrap();
    let n_tokens: usize = words[pos + 1].parse().unwrap();
    assert_eq!(n_tokens, 64, "small image: 63 cells + suffix");

    // run with tracing; every dumped tensor is compared
    let mut seen: Vec<(String, f64)> = Vec::new();
    let tiles = vit.forward_image(&rgb, 400, 300, Some(&mut |ti, name, x| {
        if let Ok(t) = dump::read(dir.join(format!("v/{name}#{ti}.bin"))) {
            let d = diff(x, &t.f);
            seen.push((name.to_string(), d.rel_l2));
        }
    }));
    assert_eq!(tiles.len(), 1, "400×300 is a single tile");
    let (cw, ch) = vit.cfg.cells(504, 392);
    assert_eq!((cw, ch), (9, 7));
    assert_eq!(tiles[0].embd.len(), 63 * 2048);

    seen.sort_by(|a, b| a.0.cmp(&b.0));
    for (name, rel) in &seen {
        println!("{name:<28} rel_l2 {rel:.2e}");
    }
    let worst = seen.iter().map(|(_, r)| *r).fold(0f64, f64::max);
    eprintln!("{} traced tensors, worst rel_l2 {worst:.2e}", seen.len());
    assert!(seen.len() > 50, "expected the filtered tensors, saw {}", seen.len());
    // BF16 weights through f32/f64 matmuls: rounding flips accumulate like in the Qwen3-VL tower
    // (1e-4 at pos_embed → a few e-3 at the last matmul); a graph error would be order 1.
    assert!(worst < 1e-2, "worst traced divergence {worst:.2e}");

    // full embeddings: my 63 rows + the suffix row (tok_embd_sep row 0, MTMD_SUFFIX_MINICPMV_OV)
    let want = dump::read(dir.join("embd.bin")).unwrap();
    assert_eq!(want.ne[0], 2048);
    assert_eq!((want.ne[1], want.f.len()), (64, 64 * 2048));
    let sep = m.tensor("v.tok_embd_sep").unwrap();
    let sep = model::View::whole(sep).dequant(&m); // [4][2048] rows
    let mut ours = tiles[0].embd.clone();
    ours.extend_from_slice(&sep[..2048]);
    let d = diff(&ours, &want.f);
    println!("embd {d}");
    assert!(d.rel_l2 < 1e-2, "embd divergence {}", d.rel_l2);
}