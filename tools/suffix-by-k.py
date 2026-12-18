#!/usr/bin/env python3
"""TODO M2: suffix rounds by region and match length against the MTP rounds of the same region.

    tools/suffix-by-k.py <rounds.jsonl> [...]      (round logs written since 2026-12-07 evening:
                                                    fields match_k and region)

Per region: tokens per ms of its MTP rounds (the bar), then per match length the suffix rounds, their
committed tokens (accepted + 1), their time and tokens per ms. A class below the bar loses against MTP —
as far as MTP does on those positions what it does on the region's average.
"""
import collections
import json
import sys

rounds = collections.defaultdict(list)
for path in sys.argv[1:]:
    for line in open(path):
        r = json.loads(line)
        if "region" not in r:
            sys.exit(f"{path}: no region field (log of an older build)")
        if r["region"] and r["source"] != "none":
            rounds[r["region"], r["source"], r["match_k"]].append((r["accepted"] + 1, r["round_ms"]))
if not rounds:
    sys.exit("no rounds with a region: the server ran without --suffix")
for region in ("think", "answer", "call"):
    for (reg, source, k), v in sorted(rounds.items()):
        if reg != region:
            continue
        tok, ms = sum(t for t, _ in v), sum(m for _, m in v)
        name = "mtp" if source == "mtp" else f"suffix k={k}{'+' if k == 8 else ''}"
        print(f"{region:<7} {name:<12} {len(v):6} rounds  {tok / len(v):5.2f} tokens  "
              f"{ms / len(v):6.2f} ms  {tok / ms:.3f} tokens/ms")
