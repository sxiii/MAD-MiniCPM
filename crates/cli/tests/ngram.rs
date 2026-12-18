use model::gguf::{locate, shard_paths};
use std::process::Command;

fn cli() -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_amd-engine"));
    c.env_remove("AMD_ENGINE_NGRAM");
    c
}

#[test]
fn a_bad_ngram_option_must_not_fall_back() {
    for args in [
        vec!["--ngram"],
        vec!["--ngram", "a", "--ngram", "b", "info"],
        vec!["info", "--ngram", "missing"],
        vec!["--ngram", "missing", "quant-check"],
    ] {
        let out = cli().args(args).output().unwrap();
        assert!(!out.status.success());
    }
    let out = cli()
        .args(["info"])
        .env("AMD_ENGINE_NGRAM", "")
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("n-gram"));
}

#[test]
fn info_and_quant_check_use_the_same_table() {
    let Some(path) = locate::model() else { return };
    let table = &shard_paths(&path)[1];
    for op in ["info", "quant-check"] {
        let explicit = cli()
            .env("AMD_ENGINE_NGRAM", "invalid")
            .arg("--ngram")
            .arg(table)
            .arg("--model")
            .arg(&path)
            .arg(op)
            .output()
            .unwrap();
        let from_env = cli()
            .env("AMD_ENGINE_NGRAM", table)
            .arg("--model")
            .arg(&path)
            .arg(op)
            .output()
            .unwrap();
        assert!(explicit.status.success() && from_env.status.success());
        assert_eq!(explicit.stdout, from_env.stdout);
        assert!(String::from_utf8_lossy(&explicit.stdout).contains("replacement"));
    }
    let tok = cli()
        .env("AMD_ENGINE_NGRAM", "invalid")
        .arg("--model")
        .arg(&path)
        .args(["tokenize", "hello"])
        .output()
        .unwrap();
    assert!(tok.status.success());
}
