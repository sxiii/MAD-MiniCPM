//! The fp32 vision tower against llama.cpp's mtmd on the CPU (TODO V3). Oracle: `tools/vision/refs.sh`
//! (dumps in `refs/vision/`, tower with f32 attention). Skipped when the dumps or the mmproj are missing.
use reference::dump::{self, diff};
use reference::ops::Act;
use reference::vit::Vit;
use std::path::{Path, PathBuf};
use vision::prep;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../refs/vision")
}

fn mmproj() -> Option<gguf::Model> {
    let p = gguf::locate::mmproj_path();
    gguf::Model::open(p).ok()
}

fn png_size(path: &Path) -> (u32, u32) {
    let b = std::fs::read(path).unwrap();
    let u = |o: usize| u32::from_be_bytes(b[o..o + 4].try_into().unwrap());
    (u(16), u(20))
}

struct Case {
    dir: PathBuf,
    px: prep::Pixels,
    want: Vec<f32>,
}

fn load(vit: &Vit, name: &str, limits: (u32, u32)) -> Option<Case> {
    let dir = root().join(name);
    let want = dump::read(dir.join("embd.bin")).ok()?;
    let (w, h) = png_size(&root().join(format!("img/{name}.png")));
    let rgb = std::fs::read(root().join(format!("img/{name}.rgb"))).unwrap();
    let px = prep::preprocess(&vit.cfg, &rgb, w, h, limits.0, limits.1);
    assert_eq!(px.grid.tokens() as i64, want.ne[1], "{name}: token count");
    Some(Case {
        dir,
        px,
        want: want.f,
    })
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

/// Free-running tower; prints every traced tensor the dump has and returns (worst traced, embd) rel. error.
fn free(vit: &Vit, name: &str, c: &Case) -> (f64, f64) {
    let mut worst = 0f64;
    let mut trace = |tn: &str, x: &[f32]| {
        if let Ok(t) = dump::read(c.dir.join(format!("v/{tn}#0.bin"))) {
            let d = diff(x, &t.f);
            if !tn.starts_with("layer_out") || tn.ends_with("-0") || tn.ends_with("-26") {
                println!("{name:>10} {tn:<14} {d}");
            }
            worst = worst.max(d.rel_l2);
        }
    };
    let y = vit.forward(&c.px, Some(&mut trace));
    let d = diff(&y, &c.want);
    println!(
        "{name:>10} {:<14} {d}  cosine {:.6}",
        "embd",
        cosine(&y, &c.want)
    );
    (worst, d.rel_l2)
}

/// The graph with ggml's rounding emulated. The pixels and the patch embedding agree to f32 rounding
/// (the preprocessing is bit-exact). Behind the first BF16 matmul the two sides differ by rounding flips:
/// a 1e-7 difference in an activation moves it across a BF16 boundary now and then, which costs a whole
/// BF16 step (measured 1e-5 after one matmul, 3e-4 after one block). So every block is also run from
/// llama.cpp's own input (teacher forcing), where a wrong graph would show as an error of order 1.
#[test]
fn tower_vs_llama_rounded() {
    let Some(m) = mmproj() else { return };
    let vit = Vit::new(&m, Act::LlamaCpu).unwrap();
    for name in ["small100", "tall300", "wide1000", "sq768"] {
        let Some(c) = load(&vit, name, (8, 4096)) else {
            continue;
        };
        let pw = c.px.w / vit.cfg.patch;
        // patch embedding and positions
        let mut early = 0f64;
        let mut tr = |tn: &str, x: &[f32]| {
            let d = diff(
                x,
                &dump::read(c.dir.join(format!("v/{tn}#0.bin"))).unwrap().f,
            );
            println!("{name:>10} {tn:<14} {d}");
            early = early.max(d.rel_l2);
        };
        vit.embed(&c.px, &mut Some(&mut tr));
        assert!(early < 1e-6, "{name}: patch embedding {early:.2e}");
        // teacher-forced blocks
        let mut worst = 0f64;
        for il in 1..vit.cfg.layers {
            let mut x = dump::read(c.dir.join(format!("v/layer_out-{}#0.bin", il - 1)))
                .unwrap()
                .f;
            vit.block(il, &mut x, pw, &mut None);
            let d = diff(
                &x,
                &dump::read(c.dir.join(format!("v/layer_out-{il}#0.bin")))
                    .unwrap()
                    .f,
            );
            worst = worst.max(d.rel_l2);
        }
        let last = dump::read(c.dir.join("v/layer_out-26#0.bin")).unwrap().f;
        let d = diff(&vit.project(&last), &c.want);
        println!(
            "{name:>10} forced: worst block {worst:.2e}, merger {:.2e}",
            d.rel_l2
        );
        assert!(worst < 2e-3 && d.rel_l2 < 2e-3, "{name}: teacher-forced");
        let (traced, embd) = free(&vit, name, &c);
        assert!(
            traced < 3e-2 && embd < 3e-2,
            "{name}: free-running {traced:.2e} / {embd:.2e}"
        );
    }
}

/// Plain f32: what the GPU tower is held to. Its distance to llama.cpp is ggml's rounding of activations
/// to BF16 before every matmul.
#[test]
fn tower_vs_llama_f32() {
    let Some(m) = mmproj() else { return };
    let vit = Vit::new(&m, Act::F32).unwrap();
    for name in ["small100", "wide1000"] {
        let Some(c) = load(&vit, name, (8, 4096)) else {
            continue;
        };
        let (_, embd) = free(&vit, name, &c);
        assert!(embd < 5e-2, "{name}: {embd:.2e}");
    }
}

/// The route's setting (min = max = 1024 tokens), 4032 patches.
#[test]
#[ignore = "about a minute of CPU"]
fn tower_hd() {
    let Some(m) = mmproj() else { return };
    let vit = Vit::new(&m, Act::LlamaCpu).unwrap();
    let Some(mut c) = load(&vit, "hd1920", (1024, 1024)) else {
        return;
    };
    c.dir = root().join("none");
    let (_, embd) = free(&vit, "hd1920", &c);
    assert!(embd < 3e-2, "{embd:.2e}");
}
