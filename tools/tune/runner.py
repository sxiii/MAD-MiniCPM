"""Resumable real-card sweeps. No clock changes or runtime configuration writes."""

import argparse
import csv
import datetime
import fcntl
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from build import attention_mode, build, bundle, digest
from flight import GRIDS, PREFILL_GRIDS, filters, screen
from gates import with_checks
from metrics import gemms, grid_coverage

HERE = Path(__file__).resolve().parent
SHARDS = (
    "9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832",
    "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
)
NAME = "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def model_info():
    dirs = [
        Path("models"),
        Path(os.getenv("XDG_DATA_HOME", Path.home() / ".local/share")) / "amd-engine",
        Path.home() / "Downloads",
    ]
    model = os.getenv("AMD_ENGINE_MODEL") or next(
        (p / NAME for p in dirs if (p / NAME).is_file()), None
    )
    check(model, "set AMD_ENGINE_MODEL to the first shard")
    model = Path(model).resolve()
    check(model.name.endswith("00001-of-00002.gguf"), "need two shards")
    cache = Path.home() / ".cache/amd-engine/sha256.json"
    hashes = json.loads(cache.read_text()) if cache.exists() else {}
    for i, expected in enumerate(SHARDS, 1):
        p = model.with_name(model.name.replace("00001-of-00002", f"0000{i}-of-00002"))
        h = hashes.get(str(p), {})
        st = p.stat()
        if h.get("size") == st.st_size and h.get("mtime_ns") == st.st_mtime_ns:
            sha = h["sha256"]
        else:
            sha = subprocess.check_output(["sha256sum", p], text=True).split()[0]
        check(sha == expected, f"unexpected model digest for {p.name}")
    return str(model)


TARGETS = {
    "xtx": ("7900 XTX (RADV NAVI31)", "navi31"),
    "r9700": ("Radeon AI PRO R9700 (RADV GFX1201)", "gfx1201"),
}


def identify(card, target):
    expected, family = TARGETS[target]
    device = card.resolve().name
    info = subprocess.check_output(
        ["vulkaninfo"], stderr=subprocess.DEVNULL, text=True, timeout=45
    )
    sections = re.split(r"(?m)^GPU(\d+):\s*$", info)
    candidates = []
    for idx, part in zip(sections[1::2], sections[2::2], strict=True):
        props = dict(re.findall(r"(?m)^\s*(\w+)\s*=\s*(.+)$", part))
        if expected not in props.get("deviceName", ""):
            continue
        bus = "{:04x}:{:02x}:{:02x}.{}".format(
            *(int(props["pci" + k], 0) for k in ("Domain", "Bus", "Device", "Function"))
        )
        if bus == device:
            candidates.append(
                {
                    "index": idx,
                    "family": family,
                    "pci": bus,
                    "device": props["deviceName"],
                    "driver": props["driverVersion"],
                    "mesa": props["driverInfo"],
                    "uuid": props["pipelineCacheUUID"],
                }
            )
    check(len(candidates) == 1, f"no unique {expected} at specified PCI address")
    return candidates[0]


def check_card(card, power):
    check(
        (card / "power_dpm_force_performance_level").read_text().strip() == power,
        f"expected power level {power} (use --cloud for automatic clocks)",
    )
    check(
        int((card / "mem_info_vram_used").read_text()) < 3 * 1024**3,
        "card busy, free it first",
    )


def plan(only):
    with (HERE / "manifest.tsv").open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    names = {r["family"] for r in rows}
    check(not only or only <= names, "unknown sweep family")
    if only and only.intersection({"chunk", "pad-candidate", "deep-candidate"}):
        only = only | {"gemm", "pad", "deep"}
    if only and only.intersection(PREFILL_GRIDS):
        only = only | {"pad", "deep"}
    if only and "gu" in only:
        only = only | {"gu-bits"}
    if only:
        only = only | {f"{family}-bits" for family in GRIDS if family in only}
    for row in rows:
        k = row["family"]
        if only and k not in only:
            continue
        if not only and row["rule"] in ("window-set", "split-control"):
            continue
        env = (
            {}
            if row["environment"] == "-"
            else dict(
                v.replace(":", ",").split("=") for v in row["environment"].split(",")
            )
        )
        count = (
            2
            if row["rule"]
            in (
                "window",
                "window-set",
                "chain",
                "same-product",
                "same-tiles",
                "chunk",
                *PREFILL_GRIDS,
            )
            else 1
        )
        for n in range(count):
            yield f"{k}-{n + 1}", row["suite"], row["test"], env, row["rule"]


def run(args, jobs):
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    b = args.bin.resolve()
    meta = json.loads((b / "build.json").read_text())
    check(
        meta["attention"] == attention_mode(args.independent, args.causal),
        "attention feature mismatch, check --independent or --causal",
    )
    check(
        meta["wait"] == ("blocking" if args.cloud else "poll"),
        "wait mode mismatch, check --cloud",
    )
    for name, h in meta["files"].items():
        check(digest(b / name) == h, f"modified binary or shader {name}")
    card = Path("/sys/class/drm") / args.card / "device"
    check(re.fullmatch("card[0-9]+", args.card), "expected cardN")
    lock = Path.home() / ".cache/amd-engine" / ("tune-" + args.card + ".lock")
    lock.parent.mkdir(exist_ok=True, parents=True)
    guard = lock.open("a")
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    power = "auto" if args.cloud else "high"
    check_card(card, power)
    gpu = identify(card, args.gpu)
    model = model_info()
    prompt = Path(os.getenv("AMD_ENGINE_WORKLOADS", "bench/workloads")).resolve()
    key = dict(
        gpu,
        power=power,
        model=SHARDS[0],
        ple=SHARDS[1],
        prompt=digest(prompt / "long.txt"),
        kernels=meta["kernels"],
        build=digest(b / "build.json"),
        wait=meta["wait"],
        attention=meta["attention"],
        manifest=digest(HERE / "manifest.tsv"),
        screen=digest(HERE / "flight.py"),
        runner=digest(HERE / "runner.py"),
        gates=digest(HERE / "gates.py"),
        metrics=digest(HERE / "metrics.py"),
        rayon=os.getenv("RAYON_NUM_THREADS"),
    )
    keyfile = out / "key.json"
    if keyfile.exists():
        check(
            json.loads(keyfile.read_text()) == key,
            "measurement key changed, choose a new --out",
        )
    else:
        check(
            not (list(out.glob("*.ok")) or list(out.glob("*.failed"))),
            "missing key for existing results",
        )
        keyfile.write_text(json.dumps(key, indent=2) + "\n")
    check(not (out / "STOP").exists(), "STOP present, inspect failure before resuming")
    pending = out / "IN_PROGRESS"
    check(not pending.exists(), "inspect IN_PROGRESS and partial log before resuming")
    stats = out / "shaderstats.tsv"
    stamp = out / "shaderstats.sha256"
    if stamp.exists():
        check(stamp.read_text().strip() == digest(stats), "changed shader screen")
    else:
        tmp = stats.with_suffix(".partial")
        screen(b, tmp, gpu["family"])
        tmp.replace(stats)
        stamp.write_text(digest(stats) + "\n")
    knobs = filters(stats, args.independent, args.causal)
    env = {
        k: v
        for k, v in os.environ.items()
        if k
        in (
            "HOME",
            "PATH",
            "VK_DRIVER_FILES",
            "VK_ICD_FILENAMES",
            "XDG_RUNTIME_DIR",
            "RAYON_NUM_THREADS",
            "XDG_CACHE_HOME",
        )
    }
    env.update(
        AMD_ENGINE_MODEL=model,
        AMD_ENGINE_WORKLOADS=str(prompt),
        AMD_ENGINE_DEVICE=gpu["index"],
    )
    failures = []
    for tag, suite, test, extra, rule in with_checks(jobs, out):
        path = out / (tag + ".log")
        done = out / (tag + ".ok")
        failed = path.with_suffix(".failed")
        if failed.exists():
            check(
                not done.exists() and failed.read_text().strip() == digest(path),
                f"conflicting result {tag}",
            )
            failures.append(tag)
            continue
        if done.exists():
            check(done.read_text().strip() == digest(path), f"changed result {tag}")
            print(f"resume {tag}")
            continue
        check(not (out / "STOP").exists(), "stopped")
        check_card(card, power)
        var = {
            "gemm_forms": "GF_FORMS",
            "mv_shapes": "MV_SHAPES_SKIP",
            "window_ab": "TUNE_AB_SKIP",
        }.get(suite)
        custom = {var: knobs[var]} if var else {}
        if extra.get("AB_SET") == "delta":
            custom["GDN_WIN_SHAPES"] = knobs["GDN_WIN_SHAPES"]
        family = tag.split("-")[0] if rule == "grid-bits" else extra.get("AB_SET")
        if family in GRIDS:
            check(knobs[family], f"all {family} candidates rejected")
            custom["DECODE_GRIDS"] = knobs[family]
        if rule in PREFILL_GRIDS or rule == "gu-bits":
            skip = rule.removesuffix("-bits").upper() + "_WG_SKIP"
            custom[skip] = knobs[skip]
        if rule in ("chunk", "final-bits"):
            pair = [(out / f"gemm-{i}.log").read_text() for i in [1, 2]]
            form = next(gemms(pair))["shape"]
            if form == "before":
                print("No repeated GEMM improvement. Skipping", tag)
                continue
            wm, x, a = form.split(".")
            custom.update(PF_GEMM_WM=wm, PF_GEMM_XROWS=x, PF_GEMM_AHEAD=a)
            print("full chunk finalist", form)
        print(time.strftime("%H:%M:%S"), tag, suite, test, flush=True)
        tmp = path.with_suffix(".partial")
        cmd = [
            b / suite,
            "--ignored",
            "--exact",
            test,
            "--nocapture",
            "--test-threads=1",
        ]
        pending.write_text(
            f"Inspect {tag} before resuming. Do not retry a device loss.\n"
        )
        with tmp.open("w") as log:
            result = subprocess.run(
                cmd,
                env=env | extra | custom,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=1800,
                check=False,
            )
        data = tmp.read_text()
        if rule == "grid-bits":
            check(
                grid_coverage(family, data) == set(custom["DECODE_GRIDS"].split(",")),
                f"missing {tag} coverage, see {tmp}",
            )
        # Only a completed numerical comparison can fail without halting
        # subsequent diagnostics. A device error always stops the run.
        mismatch = (
            test == "prefill_pad"
            and result.returncode == 101
            and (
                "test result: FAILED. 0 passed; 1 failed;" in data
                and re.search(
                    r"h_nextn: \d+ tokens compared, [1-9]\d* differ|[1-9]\d* of \d+ repetitions differ",
                    data,
                )
            )
        )
        check(
            (
                mismatch
                or (result.returncode == 0 and "test result: ok. 1 passed;" in data)
            )
            and not re.search(
                r"DeviceLost|DEVICE_LOST|GPU reset|page fault", data, re.IGNORECASE
            ),
            f"{tag} failed, see {tmp}",
        )
        time.sleep(1)
        check_card(card, power)
        tmp.replace(path)
        if mismatch:
            print("Bit comparison failed", tag)
            failures.append(tag)
            done = failed
        done.write_text(digest(path) + "\n")
        pending.unlink()
    print("Measurements complete", out)
    subprocess.run([sys.executable, HERE.parent / "tune-report.py", out], check=True)
    check(not failures, f"bit comparisons failed: {failures}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry", action="store_true")
    parser.add_argument("--cloud", action="store_true")
    prefill = parser.add_mutually_exclusive_group()
    prefill.add_argument(
        "--independent", action="store_true", help="test the independent-prefill build"
    )
    prefill.add_argument("--causal", action="store_true", help="test causal-prefill")
    parser.add_argument("--gpu", choices=TARGETS, default="xtx")
    parser.add_argument("--card", default="card1")
    parser.add_argument(
        "--only", help="comma-separated family names, including individual window sets"
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(
            "bench/results/KT-"
            + datetime.datetime.now(datetime.UTC).date().strftime("%Y%m%d")
        ),
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--bundle", type=Path, help="build a new test archive only, no GPU"
    )
    mode.add_argument("--bin", type=Path, help="use a prebuilt test directory")
    args = parser.parse_args()
    jobs = list(plan(set(args.only.split(",")) if args.only else None))
    if args.dry:
        for tag, suite, test, env, rule in jobs:
            print(tag, suite, test, " ".join(f"{k}={v}" for k, v in env.items()), rule)
        print("windows combines k5,k5b,k6,k10,z1. Optional split control: --only ma")
        return
    if not args.bin:
        args.bin = Path("target/tune-blocking" if args.cloud else "target/tune-poll")
        if args.independent or args.causal:
            mode = attention_mode(args.independent, args.causal)
            args.bin = args.bin.with_name(args.bin.name + "-" + mode)
        build(args.bin, args.cloud, args.independent, args.causal)
    if args.bundle:
        bundle(args.bundle, args.bin)
        print("Wrote", args.bundle)
        return
    run(args, jobs)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as e:
        sys.exit(f"tune: {e}")
