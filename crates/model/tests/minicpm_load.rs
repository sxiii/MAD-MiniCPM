//! Load every tensor of the real MiniCPM-V 4.7 35B A3B GGUF into typed views and verify shapes
//! against `research/01-minicpmv47-spec.md` §2. CPU-only; skipped when the file is absent.
use model::minicpm::{MiniMixer, MiniWeights};

fn model_path() -> Option<std::path::PathBuf> {
    if let Ok(p) = std::env::var("MINICPM_GGUF") {
        return Some(std::path::PathBuf::from(p));
    }
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let p = root.join("MiniCPM-V-4_7-35B-A3B-IQ4_XS.gguf");
    p.exists().then_some(p)
}

#[test]
fn minicpm_v47_35b_loads() {
    let Some(path) = model_path() else {
        eprintln!("skip: MiniCPM-V-4_7-35B-A3B-IQ4_XS.gguf not found");
        return;
    };
    let w = MiniWeights::open(&path).expect("load MiniCPM weights");
    let cfg = &w.cfg;
    assert_eq!(cfg.n_layer, 40);
    assert_eq!(w.layers.len(), 40);
    assert_eq!(w.token_embd.rows, 248144);
    assert_eq!(w.output.rows, 248144);

    let mut gdn = 0;
    let mut attn = 0;
    for l in &w.layers {
        match &l.mixer {
            MiniMixer::Gdn(g) => {
                gdn += 1;
                assert_eq!(g.q.rows, 2048);
                assert_eq!(g.v.rows, 4096);
                assert_eq!(g.z.rows, 4096);
                assert_eq!(g.out.rows, 2048);
                assert_eq!(g.out.cols(), 4096);
            }
            MiniMixer::Attn(a) => {
                attn += 1;
                assert_eq!(a.q_gate.rows, 8192);
                assert_eq!(a.out.rows, 2048);
                assert_eq!(a.out.cols(), 4096);
            }
        }
        // MoE geometry identical across layers.
        assert_eq!(l.moe.router.rows, 256);
        assert_eq!(l.moe.gate.n_expert, 256);
    }
    assert_eq!(gdn, 30, "3 GDN layers per 4");
    assert_eq!(attn, 10, "1 full-attention layer per 4");

    // Coverage: the views must explain every tensor in the file (733 tensors expected).
    let refs = w.referenced_tensors();
    let total = w.model.tensors().len();
    assert_eq!(
        refs.len(),
        total,
        "view coverage {}/{} tensors — the loader misses some or the file holds extras",
        refs.len(),
        total
    );
}