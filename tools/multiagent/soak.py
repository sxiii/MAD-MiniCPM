"""Repeat an identical workload on one server, checking for drift after warmup."""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median

from chaos import PROMPTS
from client import Client, check, report, wait_idle


def sample(pid, device):
    # Report anonymous memory separately. Model pages also count toward RSS.
    proc = Path("/proc") / str(pid)
    status = {
        line.split(":")[0]: line.split()[1]
        for line in (proc / "status").read_text().splitlines()
        if line.startswith(("VmRSS:", "RssAnon:", "Threads:"))
    }
    out = {
        "rss_mib": int(status["VmRSS"]) / 1024,
        "anon_mib": int(status["RssAnon"]) / 1024,
        "fds": len(list((proc / "fd").iterdir())),
        "threads": int(status["Threads"]),
    }
    if device:
        for kind in ("vram", "gtt"):
            out[kind + "_mib"] = (
                int((device / f"mem_info_{kind}_used").read_text()) / 2**20
            )
    return out


def summarize(rows):
    # Compare medians of equally sized early and late windows, not a single request.
    width = max(1, len(rows) // 5)
    keys = (
        "cycle_s",
        "pair_tps",
        "anon_mib",
        "rss_mib",
        "fds",
        "threads",
        "cache_mib",
        "vram_mib",
        "gtt_mib",
    )
    stats = {}
    for key in keys:
        if key not in rows[0]:
            continue
        values = [r[key] for r in rows]
        stats[key] = {
            "early": median(values[:width]),
            "late": median(values[-width:]),
            "max": max(values),
        }
    report(window=width, measurements=stats)
    if len(rows) < 20:
        report(smoke_only=True)
        return
    for key, limit in (
        ("anon_mib", 128),
        ("fds", 8),
        ("threads", 4),
        ("cache_mib", 128),
    ):
        check(
            stats[key]["late"] <= stats[key]["early"] + limit, "growth", key, stats[key]
        )
    speed = stats["pair_tps"]
    check(speed["late"] >= speed["early"] * 0.8, "pair throughput drift", speed)
    cost = stats["cycle_s"]
    check(cost["late"] <= cost["early"] * 1.25, "cycle time drift", cost)


def run(c, args):
    check(
        c.meta["seqs"] == 2 and c.meta["kv_hot"] == 4096 and c.meta["seq_ctx"] == 65536,
        "Set KV_HOT=4096 --seqs 2 --ctx 65536 --kv q8",
    )
    check(c.meta["host_cache_budget_bytes"] is not None, "Set --host-cache-budget")
    check(c.meta["idle_unload_s"] is None, "Keep one model loaded for the entire test")
    controls = {}
    rows = []
    elapsed = 0
    cases = [
        " alpha" * 4700,
        " beta" * 1800,
        " gamma" * 2300,
        " delta" * 5200,
        " alpha" * 4700,
        " gamma" * 2300,
    ]
    start = time.monotonic()

    def pair(i):
        return c.chat(PROMPTS[i], 48, thinking_budget_tokens=1)

    with ThreadPoolExecutor(max_workers=2) as pool:
        cycle = 0
        while elapsed < args.minutes * 60:
            t0 = time.monotonic()
            paused = 0.0
            timings = []
            for p in cases:
                paused += wait_idle(args.idle_file, args.idle_timeout)
                t, response = c.chat(p, 8)
                check(
                    response == controls.setdefault(p, response),
                    "replay changed",
                    p[:12],
                )
                timings.append(t)
            paused += wait_idle(args.idle_file, args.idle_timeout)
            tp = time.monotonic()
            paired = list(pool.map(pair, range(2)))
            pair_time = time.monotonic() - tp
            duration = time.monotonic() - t0 - paused
            check({t["seq"] for t, _ in paired} == {0, 1}, "missing second seat")
            for p, (t, response) in zip(PROMPTS, paired, strict=True):
                check(
                    response == controls.setdefault(p, response),
                    "paired answer changed",
                    p[:12],
                )
                timings.append(t)
            m = c.drained()
            check(
                m["requests_total"] == (cycle + 1) * len(timings),
                "unexpected traffic",
                m,
            )
            check(
                not any(t["load_ms"] for t in (timings if cycle else timings[1:])),
                "reload",
            )
            check(not any(t["park_refused"] for t in timings), "park refused")
            row = dict(
                cycle_s=duration,
                pair_tps=sum(t["predicted_n"] for t, _ in paired) / pair_time,
                cache_mib=timings[-1]["cache_memory"]["total_bytes"] / 2**20,
                peak_mib=timings[-1]["cache_memory"]["peak_bytes"] / 2**20,
                parks=sum(t["parked"] for t in timings),
                restores=sum(t["unparked"] for t in timings),
                evictions=sum(t["evicted_n"] for t in timings),
                **sample(args.pid, args.device),
            )
            check(
                row["parks"] and row["restores"] and row["evictions"],
                "insufficient churn",
                row,
            )
            cycle += 1
            if cycle > args.warmup:
                elapsed += duration
                rows.append(row)
            report(
                cycle=cycle,
                active_s=elapsed,
                wall_s=time.monotonic() - start,
                paused_s=paused,
                **row,
            )
    summarize(rows)
    report(
        passed=True,
        cycles=cycle,
        active_s=elapsed,
        wall_s=time.monotonic() - start,
        metrics=c.drained(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--pid", type=int, required=True, help="PID of this server")
    parser.add_argument(
        "--device", type=Path, help="optional DRM device sysfs directory"
    )
    parser.add_argument(
        "--idle-file", type=Path, help="optional idle signal, 1 when idle"
    )
    parser.add_argument(
        "--idle-timeout", type=int, default=120, help="maximum wait for idle in seconds"
    )
    parser.add_argument("--minutes", type=float, default=120)
    parser.add_argument("--warmup", type=int, default=5)
    args = parser.parse_args()
    check(
        0 < args.minutes <= 1440 and args.warmup >= 0 and args.idle_timeout > 0,
        "invalid duration or warmup",
    )
    run(Client(args.port), args)
