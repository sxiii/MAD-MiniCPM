#!/usr/bin/env python3
"""Needle results side by side (TODO NR1): one or two files of tools/needle.py --suite rows.

    tools/needle-report.py A.jsonl [B.jsonl] [--names engine,llama.cpp] [--lost FILE]
    tools/needle-report.py --self-test

One file: its classes, greedy and sampled apart, and its retrieval losses (`wrong`, `none`) by size,
position, kind and distractor. Two files: the same for each, then the requests both have (same case
id and seed) as pairs — both kept the needle / only A lost it / only B lost it / both lost it, with
the exact two-sided McNemar p of the two "only" counts — once for retrieval (a loss is `wrong` or
`none`) and once strict (anything but `found`), and the pairs by size, position, kind and distractor.
Last the cases A loses and B keeps, greedy first: the list TODO NR3 starts from (`--lost FILE`
writes their ids, one per line).
"""
import argparse
import json
import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # `python3 -I` leaves it out
from needle import LOSSES, REFUSAL  # noqa: E402

CLASSES = ["found", "found-in-reasoning", "declined", "cut", "wrong", "none"]


def read(path):
    rows, errors = {}, 0
    with open(path) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if r["class"] == "error":
                    errors += 1
                else:
                    # rows written before a refusal wording was known to the tool
                    if r["class"] in LOSSES and REFUSAL.search(r.get("answer") or ""):
                        r["class"] = "declined"
                    rows[(r["id"], r.get("seed"))] = r
    if errors:
        print(f"{path}: {errors} failed requests left out")
    return rows


def mcnemar(b, c):
    """Exact two-sided p for b against c discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def position(r):
    if r.get("border"):
        return "border " + r["border"]
    at = r["at"]
    if r.get("triple"):
        return "triple"
    if isinstance(at, list):
        return "two needles"
    return "tail" if at == "tail" else f"{at:.2f}"


GROUPS = [("size", lambda r: r["size"]), ("position", position), ("kind", lambda r: r["kind"]),
          ("distractor", lambda r: r["distract"])]


def classes(name, rows):
    for label, keep in [("greedy", lambda k: k[1] is None), ("sampled", lambda k: k[1] is not None)]:
        sel = [r for k, r in rows.items() if keep(k)]
        if not sel:
            continue
        n = {c: sum(r["class"] == c for r in sel) for c in CLASSES}
        lost = n["wrong"] + n["none"]
        print(f"{name}, {label}: {len(sel)} requests — " + ", ".join(f"{c} {n[c]}" for c in CLASSES if n[c])
              + f" — retrieval losses {lost} ({100 * lost / len(sel):.1f} %)")


def by_group(name, rows):
    print(f"\n{name}: retrieval losses / requests")
    for title, key in GROUPS:
        cells = {}
        for r in rows.values():
            c = cells.setdefault(key(r), [0, 0])
            c[0] += r["class"] in LOSSES
            c[1] += 1
        print(f"  {title:<10} " + "  ".join(f"{k}: {v[0]}/{v[1]}" for k, v in sorted(cells.items(), key=lambda kv: (isinstance(kv[0], str), kv[0]))))


def pairs(a, b, lost):
    """[both keep, only A lost, only B lost, both lost] over the common requests."""
    n = [0, 0, 0, 0]
    for k in a.keys() & b.keys():
        n[lost(a[k]) + 2 * lost(b[k])] += 1
    return n


def paired(names, a, b):
    common = a.keys() & b.keys()
    other = sorted({k[0] for k in common if (a[k]["secret"], a[k]["line"]) != (b[k]["secret"], b[k]["line"])})
    if other:
        print(f"\nNOT THE SAME PROMPT in both files (secret or needle line differ): {other}")
    print(f"\npairs: {len(common)} requests in both files "
          f"({len(a) - len(common)} only in {names[0]}, {len(b) - len(common)} only in {names[1]})")
    tests = [("retrieval (wrong / none)", lambda r: r["class"] in LOSSES),
             ("strict (not found)", lambda r: r["class"] != "found")]
    for title, lost in tests:
        for label, keep in [("greedy", lambda k: k[1] is None), ("all runs", lambda k: True)]:
            sa = {k: v for k, v in a.items() if keep(k)}
            n = pairs(sa, b, lost)
            print(f"  {title}, {label}: both keep {n[0]}, only {names[0]} loses {n[1]}, "
                  f"only {names[1]} loses {n[2]}, both lose {n[3]}; McNemar p = {mcnemar(n[1], n[2]):.3f}")
    print(f"\npairs by group: only {names[0]} loses / only {names[1]} loses / both lose / pairs (retrieval)")
    for title, key in GROUPS:
        cells = {}
        for k in common:
            cells.setdefault(key(a[k]), {})[k] = a[k]
        out = []
        for g, sub in sorted(cells.items(), key=lambda kv: (isinstance(kv[0], str), kv[0])):
            n = pairs(sub, b, tests[0][1])
            out.append(f"{g}: {n[1]}/{n[2]}/{n[3]}/{sum(n)}")
        print(f"  {title:<10} " + "  ".join(out))


def lost_list(names, a, b, path):
    ids = []
    keys = sorted(a.keys() & b.keys(), key=lambda k: (k[1] is not None, k[0], k[1] or 0))
    for k in keys:
        if a[k]["class"] in LOSSES and b[k]["class"] not in LOSSES:
            run = "greedy" if k[1] is None else f"seed {k[1]}"
            print(f"  {k[0]} ({run}): {names[0]} {a[k]['class']} {a[k]['answer'].strip()[:50]!r}, "
                  f"{names[1]} {b[k]['class']} {b[k]['answer'].strip()[:50]!r}, secret {a[k]['secret']}")
            if k[0] not in ids:
                ids.append(k[0])
    if not ids:
        print("  none")
    if path:
        with open(path, "w") as f:
            f.write("".join(i + "\n" for i in ids))


def self_test():
    assert mcnemar(0, 0) == 1.0 and mcnemar(3, 3) == 1.0
    assert abs(mcnemar(0, 5) - 0.0625) < 1e-12 and abs(mcnemar(1, 7) - 0.0703125) < 1e-12
    row = lambda c: {"class": c}  # noqa: E731
    a = {("x", None): row("found"), ("y", None): row("none"), ("z", None): row("wrong"), ("w", 1): row("cut")}
    b = {("x", None): row("found"), ("y", None): row("found"), ("z", None): row("none"), ("v", None): row("none")}
    assert pairs(a, b, lambda r: r["class"] in LOSSES) == [1, 1, 0, 1]
    assert position({"at": "tail"}) == "tail" and position({"at": 0.5, "border": "across"}) == "border across"
    assert position({"at": [0.2, 0.7]}) == "two needles" and position({"at": 0.1}) == "0.10"
    print("needle-report self-test: ok")


def main():
    if sys.argv[1:] == ["--self-test"]:
        return self_test()
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--names", default="A,B")
    ap.add_argument("--lost", help="write the ids of the cases A loses and B keeps")
    a = ap.parse_args()
    if len(a.files) > 2:
        ap.error("one or two files")
    names = a.names.split(",")
    sets = [read(p) for p in a.files]
    for name, rows in zip(names, sets):
        classes(name, rows)
    for name, rows in zip(names, sets):
        by_group(name, rows)
    if len(sets) == 2:
        paired(names, *sets)
        print(f"\n{names[0]} loses, {names[1]} keeps:")
        lost_list(names, *sets, a.lost)


if __name__ == "__main__":
    main()
