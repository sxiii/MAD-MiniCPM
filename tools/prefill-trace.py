"""Summarize PF_TRACE chunk times against a dedicated cold bench-endpoint run."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median


def number(value):
    x = float(value)
    if not math.isfinite(x) or x < 0:
        raise ValueError(f"invalid time {value}")
    return x


def summarize(log, data, skip):
    env, *rows, end = data
    run = env["run"]
    if (
        env["type"] != "env"
        or end["type"] != "end"
        or end["rows"] != len(rows)
        or not rows
        or run["runner"] != "bench-endpoint"
        or run["two_turn"]
        or run["sampling"]["cache_prompt"]
        or skip < 0
    ):
        raise ValueError("need a complete cold, single-turn endpoint run")
    expected = [(p, i) for p in run["prompts"] for i in run["seeds"]]
    if [(r["prompt"], r["seed"]) for r in rows] != expected:
        raise ValueError("unexpected prompt or seed order")
    limit = run["server"]["entry"]["meta"]["engine"]["prefill_chunk_tokens"]
    if not isinstance(limit, int) or limit <= 0 or limit % 64:
        raise ValueError("invalid prefill limit")
    chunks = iter(
        dict(pair.split("=", 1) for pair in line.split()[2:] if "=" in pair)
        for line in log
        if line.startswith("pf_trace chunk ")
    )
    for _ in range(skip):
        if next(chunks, None) is None:
            raise ValueError("missing warm-up chunks")
    groups = defaultdict(list)
    for row in rows:
        if row["type"] != "row" or row["cache_n"] or row["timings"]["image_n"]:
            raise ValueError("expected cold text requests")
        pos, full, tail, host = 0, 0.0, 0.0, 0.0
        tier, record, submit = 0.0, 0.0, 0.0
        # The final prompt token is consumed by generation. Require a trace of
        # the entire preceding prefix. Quiet windows or steps leave gaps.
        target = row["prompt_n"] - 1
        if target <= 0:
            raise ValueError("no prefill chunk")
        while pos < target:
            c = next(chunks, None)
            if not c or int(c["pos"]) != pos:
                raise ValueError(f"missing or out-of-order chunk at position {pos}")
            n = int(c["n"])
            if n != min(limit, target - pos) or int(c["pad"]) != (n + 63) // 64 * 64:
                raise ValueError(f"unexpected chunk length at position {pos}")
            wait = number(c["wait"])
            wall = number(c["wall"])
            if wall < wait:
                raise ValueError("wait exceeds chunk time")
            if n == limit:
                full += wait
            else:
                tail += wait
            tier += number(c["tier"])
            record += number(c["rec"])
            submit += number(c["submit"])
            host += wall - wait
            pos += n
        # Trace wall times are rounded to hundredths of a millisecond per chunk.
        prompt_ms = number(row["prompt_ms"])
        if full + tail + host > prompt_ms + 0.01 * math.ceil(target / limit):
            raise ValueError("chunk time exceeds reported prompt time")
        groups[row["prompt"]].append(
            {
                "full_wait": full,
                "partial_wait": tail,
                "outside_wait": host,
                "tier": tier,
                "record": record,
                "submit": submit,
                "checkpoint": number(row["timings"]["ckpt_ms"]),
                "prompt": prompt_ms,
                "first_decode": number(row["first_decode_ms"]),
            }
        )
    if next(chunks, None) is not None:
        raise ValueError("extra chunks after endpoint run")
    return {
        label: {
            "requests": len(rs),
            **{k: round(median(r[k] for r in rs), 3) for k in rs[0]},
        }
        for label, rs in groups.items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("jsonl", type=Path)
    parser.add_argument(
        "--skip-chunks", type=int, default=0, help="leading load and warm-up chunks"
    )
    args = parser.parse_args()
    try:
        with args.log.open() as log, args.jsonl.open() as data:
            result = summarize(log, map(json.loads, data), args.skip_chunks)
        print(json.dumps({"median_ms": result}, indent=2))
    except (OSError, ValueError, TypeError, KeyError) as err:
        parser.error(str(err))
