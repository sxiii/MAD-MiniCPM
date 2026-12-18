//! The GPU vision tower on frame pairs of a video (TODO AV5, `research/01` §13.4) against the fp32
//! reference (`reference::vit::Vit::forward_pair`), on the oracle's clips (`tools/vision/refs-video.sh`),
//! with the weights on the card and streamed from host memory. Tolerance as `--test vit`: 1e-2.
//! `cargo test -p engine --release --test vit_video -- --ignored --nocapture --test-threads=1`
use engine::vit::{Home, Vit};
use gpu::Gpu;
use reference::dump::{self, diff};
use reference::ops::Act;
use std::path::{Path, PathBuf};
use std::time::Instant;
use vision::video;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../refs/video")
}

fn mmproj() -> Option<gguf::Model> {
    let p = gguf::locate::mmproj_path();
    gguf::Model::open(p).ok()
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot = |x: &[f32], y: &[f32]| {
        x.iter()
            .zip(y)
            .map(|(&p, &q)| p as f64 * q as f64)
            .sum::<f64>()
    };
    dot(a, b) / (dot(a, a) * dot(b, b)).sqrt()
}

/// (frames as RGB8, width, height, fps) of a clip of `tools/vision/clips.py`.
fn clip(name: &str) -> Option<(Vec<Vec<u8>>, u32, u32, f32)> {
    let t = std::fs::read_to_string(root().join(format!("clip/{name}.txt"))).ok()?;
    let f: Vec<&str> = t.split_whitespace().collect();
    let (w, h): (u32, u32) = (f[0].parse().unwrap(), f[1].parse().unwrap());
    let rgb = std::fs::read(root().join(format!("clip/{name}.rgb"))).ok()?;
    let frames = rgb
        .chunks_exact((w * h * 3) as usize)
        .map(<[u8]>::to_vec)
        .collect();
    Some((frames, w, h, f[3].parse().unwrap()))
}

#[test]
#[ignore = "GPU"]
fn pairs_vs_reference() {
    let Some(m) = mmproj() else {
        return eprintln!("mmproj absent, skipped");
    };
    let gpu = Gpu::new().unwrap();
    let cpu = reference::vit::Vit::new(&m, Act::F32).unwrap();
    for home in [Home::Device, Home::Stream] {
        let mut vit = Vit::new(&gpu, &m, 1024, home).unwrap();
        for name in ["pairs3", "odd5", "big4"] {
            let Some((frames, w, h, fps)) = clip(name) else {
                continue;
            };
            let idx = video::sample(frames.len() as u32, fps);
            let px: Vec<_> = idx
                .iter()
                .map(|&i| video::preprocess_frame(&vit.cfg, &frames[i as usize], w, h))
                .collect();
            let theirs = dump::read(root().join(name).join("embd.bin")).ok();
            let per = px[0].grid.tokens() as usize * vit.cfg.proj;
            for k in 0..video::pairs(idx.len() as u32) as usize {
                let (a, b) = (&px[2 * k], px.get(2 * k + 1));
                let want = cpu.forward_pair(a, b, None);
                let (got, _) = vit.encode_pair(&gpu, a, b, false).unwrap();
                assert!(
                    got.iter().all(|v| v.is_finite()),
                    "{name} pair {k}: non-finite embeddings"
                );
                let (d, cos) = (diff(&got, &want), cosine(&got, &want));
                let mut ms: Vec<f64> = (0..5)
                    .map(|_| {
                        let t = Instant::now();
                        vit.encode_pair(&gpu, a, b, false).unwrap();
                        t.elapsed().as_secs_f64() * 1e3
                    })
                    .collect();
                ms.sort_by(f64::total_cmp);
                let llama = theirs.as_ref().map_or(String::new(), |t| {
                    format!(
                        "; vs llama.cpp CPU {:.2e}",
                        diff(&got, &t.f[k * per..(k + 1) * per]).rel_l2
                    )
                });
                println!(
                    "{home:?} {name:>7} pair {k} ({} frame(s), {} x {}): vs f32 reference {d}  cosine {cos:.6}{llama} | {:.1} ms",
                    1 + b.is_some() as usize,
                    a.grid.nx,
                    a.grid.ny,
                    ms[2]
                );
                assert!(
                    cos > 0.9999 && d.rel_l2 < 1e-2,
                    "{name} pair {k}: {d}, cosine {cos}"
                );
                // the second slice reads the second frame: the first frame alone is something else
                if let Some(b) = b {
                    let (alone, _) = vit.encode_pair(&gpu, a, None, false).unwrap();
                    let (swapped, _) = vit.encode_pair(&gpu, b, Some(a), false).unwrap();
                    let (da, ds) = (diff(&alone, &want).rel_l2, diff(&swapped, &want).rel_l2);
                    assert!(
                        da > 0.05 && ds > 0.05,
                        "{name} pair {k}: one frame {da:.2e}, swapped {ds:.2e}"
                    );
                }
            }
        }
        vit.destroy(&gpu);
    }
}
