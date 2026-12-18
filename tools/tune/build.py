"""Build exactly the release test artifacts and SPIR-V used by the tuner."""

import hashlib
import json
import os
import shutil
import subprocess
import tarfile
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tree(path):
    h = hashlib.sha256()
    for f in sorted(path.rglob("*")):
        if f.is_file():
            h.update(
                f.relative_to(path).as_posix().encode() + b"\0" + digest(f).encode()
            )
    return h.hexdigest()


def attention_mode(independent, causal):
    if independent and causal:
        raise ValueError("choose a single prefill mode")
    return "independent" if independent else "causal" if causal else "dense-pairs"


def build(dest, blocking, independent, causal=False):
    mode = attention_mode(independent, causal)
    dest.mkdir(parents=True, exist_ok=True)
    env = dict(
        os.environ,
        CARGO_TARGET_DIR=str(Path("target/xtx-bundle").resolve()),
        RUSTFLAGS=f"--remap-path-prefix={Path.home()}=/home/user --remap-path-prefix={Path.cwd()}=/src/amd-engine",
    )
    suites = sorted(
        {
            line.split("\t")[1]
            for line in Path("tools/tune/manifest.tsv").read_text().splitlines()[1:]
        }
    )
    features = ["--features", "gpu/blocking-wait"] if blocking else []
    artifacts = {}
    for args in (
        ["build", "-p", "gpu", "--example", "shaderstats"],
        [
            "test",
            "--no-run",
            "--features",
            "kernel-tuning",
            "-p",
            "engine",
            "--lib",
            *(v for s in suites if s != "engine" for v in ("--test", s)),
        ],
    ):
        cmd = [
            "cargo",
            *args,
            "--locked",
            "--release",
            "--message-format=json-render-diagnostics",
            *features,
            *(
                ["--features", mode + "-prefill"]
                if mode != "dense-pairs" and args[0] == "test"
                else []
            ),
        ]
        data = subprocess.check_output(cmd, env=env, text=True)
        for msg in map(json.loads, data.splitlines()):
            if msg["reason"] == "compiler-artifact" and msg.get("executable"):
                artifacts[msg["target"]["name"]] = msg["executable"]
            if msg["reason"] == "build-script-executed":
                out = Path(msg["out_dir"])
                if (out / "mv_q8_0.spv").is_file():
                    for src in out.glob("*.spv"):
                        shutil.copyfile(src, dest / src.name)
    for name in [*suites, "shaderstats"]:
        subprocess.run(["strip", "-o", dest / name, artifacts[name]], check=True)
    assert (dest / "mv_q8_0.spv").is_file()
    meta = {
        "kernels": tree(Path("kernels")),
        "attention": mode,
        "wait": "blocking" if blocking else "poll",
        "files": {
            f.name: digest(f)
            for f in sorted(dest.iterdir())
            if f.name in (*suites, "shaderstats") or f.suffix == ".spv"
        },
    }
    (dest / "build.json").write_text(json.dumps(meta, indent=2) + "\n")


def bundle(archive, dest):
    """Package only the public workload, tuner and identified build products."""
    meta = json.loads((dest / "build.json").read_text())
    with tarfile.open(archive, "x:gz") as out:
        for name in sorted([*meta["files"], "build.json"]):
            out.add(dest / name, arcname="bin/" + name)
        for file in (
            "tools/tune.sh",
            "tools/tune-report.py",
            "bench/workloads/long.txt",
            "tools/tune/manifest.tsv",
            "tools/tune/build.py",
            "tools/tune/flight.py",
            "tools/tune/metrics.py",
            "tools/tune/runner.py",
            "tools/tune/gates.py",
        ):
            out.add(file)
