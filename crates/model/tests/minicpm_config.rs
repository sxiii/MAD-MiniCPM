//! Config parsing for MiniCPM-V 4.7 35B A3B (GGUF arch `qwen35moe`) against the real file.
//! CPU-only; skipped when the GGUF is absent. Spec: `research/01-minicpmv47-spec.md`.
use model::{Config, gguf::Model};
use std::path::{Path, PathBuf};

fn model_path() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("MINICPM_GGUF") {
        return Some(PathBuf::from(p));
    }
    // Repo root, two levels up from crates/model.
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let p = root.join("MiniCPM-V-4_7-35B-A3B-IQ4_XS.gguf");
    p.exists().then_some(p)
}

#[test]
fn minicpm_v47_35b_config() {
    let Some(path) = model_path() else {
        eprintln!("skip: MiniCPM-V-4_7-35B-A3B-IQ4_XS.gguf not found");
        return;
    };
    let m = Model::open(&path).expect("open GGUF");
    let c = Config::from_gguf(&m).expect("config");
    assert!(c.minicpm, "flavor must be minicpm");
    assert_eq!(c.n_embd, 2048);
    assert_eq!(c.n_layer, 40);
    assert_eq!(c.n_layer_total, 40, "no MTP block in this export");
    assert_eq!(c.n_head, 16);
    assert_eq!(c.n_head_kv, 2);
    assert_eq!(c.head_dim, 256);
    assert_eq!(c.rope_dims, 64);
    assert_eq!(c.rope_sections, [11, 11, 10, 0]);
    assert_eq!(c.rope_section_order, "zyxt");
    assert!((c.rope_freq_base - 1e7).abs() < 1.0);
    assert_eq!(c.n_expert, 256);
    assert_eq!(c.n_expert_used, 8);
    assert_eq!(c.expert_ff, 512);
    assert_eq!(c.shared_ff, 512);
    assert_eq!(c.ssm_conv_kernel, 4);
    assert_eq!(c.ssm_state, 128);
    assert_eq!(c.ssm_groups, 16);
    assert_eq!(c.ssm_dt_rank, 32);
    assert_eq!(c.ssm_inner, 4096);
    assert_eq!(c.vocab, 248144);
    assert_eq!(c.eos, 248046);
    assert_eq!(c.pad, 248044);
    assert_eq!(c.context_train, 262144);
    assert_eq!(c.hc, 1, "no hyper-connections");
    assert_eq!(c.idx_heads, 0, "no sparse-attention indexer");
    assert_eq!(c.ple_layer, usize::MAX, "no PLE");
    // GDN on 3 of every 4 layers, full attention every 4th.
    assert_eq!(c.recurrent.len(), 40);
    for (i, &r) in c.recurrent.iter().enumerate() {
        assert_eq!(r, (i + 1) % 4 != 0, "layer {i} pattern");
    }
    assert_eq!(c.recurrent.iter().filter(|&&r| r).count(), 30);
}