//! Shared by the two command-line binaries. Source archives can build without Git.
use std::{path::Path, process::Command};

fn git(args: &[&str]) -> Option<String> {
    let output = Command::new("git").args(args).output().ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

fn revision() -> Option<String> {
    if !Path::new("../../.git").exists() {
        return None;
    }
    // Linked worktrees have a private HEAD and shared branch refs.
    let watch = |name| {
        if let Some(path) = git(&["rev-parse", "--git-path", name]) {
            println!("cargo:rerun-if-changed={path}");
        }
    };
    watch("HEAD");
    if let Some(branch) = git(&["symbolic-ref", "-q", "HEAD"]) {
        watch(&branch);
    }
    git(&["rev-parse", "--short=12", "HEAD"])
}

fn main() {
    println!("cargo:rerun-if-changed=../build-version.rs");
    let commit = revision().unwrap_or_else(|| "unknown".into());
    println!(
        "cargo:rustc-env=ENGINE_VERSION={} ({commit})",
        env!("CARGO_PKG_VERSION")
    );
}
