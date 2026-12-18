//! Exercise startup exactly as a user would, without opening a GPU or a network listener.
use model::gguf::{locate, shard_paths};
use serde_json::Value;
use std::fs;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::process::Command;

struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let path = Path::new(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("profile-{name}-{}", std::process::id()));
        fs::create_dir(&path).unwrap();
        fs::create_dir(path.join("models")).unwrap();
        Self(path)
    }

    fn server(&self) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_amd-engine-server"));
        cmd.current_dir(&self.0)
            .arg("--print-config")
            .env("HOME", &self.0)
            .env("XDG_DATA_HOME", self.0.join("share"));
        for k in [
            "AMD_ENGINE_MODEL",
            "AMD_ENGINE_NGRAM",
            "PF_F16",
            "PF_MAX_TOK",
            "KV_HOT",
            "KV_SLOTS",
        ] {
            cmd.env_remove(k);
        }
        cmd
    }

    fn pair(&self, name: &str, source: &Path) -> PathBuf {
        let first = self.0.join(format!("models/{name}-00001-of-00002.gguf"));
        for (src, dst) in shard_paths(source).iter().zip(shard_paths(&first)) {
            symlink(src, dst).unwrap();
        }
        first
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

fn config(cmd: &mut Command) -> Value {
    let output = cmd.output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

fn error(cmd: &mut Command) -> String {
    let output = cmd.output().unwrap();
    assert_eq!(output.status.code(), Some(2));
    String::from_utf8(output.stderr).unwrap()
}

#[test]
fn invalid_ngram_selection_fails_before_gpu_startup() {
    let dir = Folder::new("bad-table");
    for bad in ["missing.gguf", "", "models"] {
        assert!(error(dir.server().env("AMD_ENGINE_NGRAM", bad)).contains("n-gram"));
    }
    assert!(error(dir.server().arg("--ngram")).contains("needs a value"));
    assert!(error(dir.server().args(["--ngram", "one", "--ngram", "two"])).contains("duplicate"));
}

#[test]
fn selected_table_is_reported_without_disclosing_paths_or_changing_profile() {
    let Some(source) = locate::model().and_then(|p| std::path::absolute(p).ok()) else {
        return;
    };
    let dir = Folder::new("table");
    let first = dir.pair(
        locate::MODEL_FILE
            .strip_suffix("-00001-of-00002.gguf")
            .unwrap(),
        &source,
    );
    let table = dir.0.join("secret-table.gguf_file");
    symlink(&shard_paths(&first)[1], &table).unwrap();
    let stock = config(&mut dir.server());
    assert_eq!(stock["ngram"]["source"], "bundled");
    assert_eq!(stock["kv"], "q8_0");
    assert_eq!(stock["prefill_format"], "f16");
    let large = config(dir.server().args(["--ctx", "262144", "--device", "absent"]));
    assert_eq!(large["kv"], "q8_0");
    assert_eq!(large["prefill_format"], "f16");
    let mut selected = config(dir.server().env("AMD_ENGINE_NGRAM", &table));
    assert_eq!(selected["ngram"]["source"], "replacement");
    assert!(!selected["ngram"].to_string().contains("secret-table"));
    assert!(selected["ngram"]["file_sha256"].is_null());
    let explicit = config(
        dir.server()
            .env("AMD_ENGINE_NGRAM", "missing")
            .arg("--ngram")
            .arg(&table),
    );
    assert_eq!(explicit, selected);
    selected["ngram"]["source"] = "bundled".into();
    assert_eq!(selected, stock);
    assert!(
        error(
            dir.server()
                .env("AMD_ENGINE_NGRAM", &table)
                .args(["--ngram", "bad"])
        )
        .contains("bad")
    );
    assert!(error(dir.server().arg("--ngram").arg(&first)).contains("exactly one"));
}
