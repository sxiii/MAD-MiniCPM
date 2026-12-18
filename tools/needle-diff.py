#!/usr/bin/env python3
"""The engine's needle trace beside llama.cpp's on the same forced tokens (TODO NR3).

    tools/needle-diff.py --trace OUT/needle_trace.jsonl --llama DIR [--other OUT2/needle_trace.jsonl]
    tools/needle-diff.py --dump-cmd OUT/ids DIR      print the tensor-dump command of every case
    tools/needle-diff.py --self-test

OUT is what `needle_trace` wrote; DIR/<id>/ is `tools/tensor-dump` on OUT/ids/<id>.txt with
`-f 'indexer_(top_k|score)' --kv q8 --logits-from <prompt tokens - 1> --tail <forced tokens + 1>`:
logits.bin and tail/indexer_{score,top_k}-<layer>#0.bin for the step of the last prompt token and of
every forced token. Per case, both sides for the steps that predict the forced tokens:
  logprob  the sum of the forced tokens' log-probabilities, and their ranks
  sel      (step, layer) pairs in which at least one needle block is selected, of steps × 10 layers
  rank     the best rank of a needle block per attention layer at the first step (selected below 512)
and a verdict by the note's four rows:
  both-right     both rank every forced token first: a loss at the endpoint is sampling or harness
  indexer        llama.cpp selects the needle where the engine does not, and the engine's answer is worse
  not-selected   neither selects it in any layer: the model's own limit
  after-select   both select it, the engine's log-probability is lower by more than 1 nat
  same           within 1 nat of each other
`--other`: a second engine trace (another configuration, TODO NR4) instead of llama.cpp.
"""
import argparse
import json
import math
import pathlib
import struct
import sys

LAYERS = [3 + 4 * i for i in range(10)]
K = 512


def read_dump(path):
    """(ne, values) of a tensor-dump file: f32 or i32, ne[0] fastest."""
    b = pathlib.Path(path).read_bytes()
    magic, _, kind, _ = struct.unpack_from("<4I", b, 0)
    assert magic == 0x504D4454, path
    ne = struct.unpack_from("<4q", b, 16)
    n = ne[0] * ne[1] * ne[2] * ne[3]
    return ne, struct.unpack_from(f"<{n}{'i' if kind == 1 else 'f'}", b, 48)


def logprob_rank(row, tok):
    m = max(row)
    z = math.log(sum(math.exp(x - m) for x in row))
    return row[tok] - m - z, sum(x > row[tok] for x in row)


def rank_in(col, b):
    """Rank of block b in a score column: higher first, then the lower block."""
    s = col[b]
    return sum(1 for i, x in enumerate(col) if x > s or (x == s and i < b))


def llama_side(d, meta):
    """The same fields as an engine trace row, from a tensor-dump directory."""
    forced, blocks, np_ = meta["forced"], meta["blocks"], meta["prompt_tokens"]
    ne, logits = read_dump(d / "logits.bin")
    assert ne[1] >= len(forced), (d, ne)
    steps = []
    for j, tok in enumerate(forced):
        lp, rank = logprob_rank(logits[j * ne[0]:(j + 1) * ne[0]], tok)
        nv = (np_ + j) // 4  # the step at position np - 1 + j sees (pos + 1) / 4 blocks
        layers = []
        for layer in LAYERS:
            (kw, kt, _, _), top = read_dump(d / "tail" / f"indexer_top_k-{layer}#0.bin")
            (pw, _, _, _), score = read_dump(d / "tail" / f"indexer_score-{layer}#0.bin")
            assert kt >= len(forced), (d, kt)
            chosen = set(top[j * kw:j * kw + min(K, nv)]) if nv > K else set(range(nv))
            col = score[j * pw:j * pw + nv]
            vis = [b for b in blocks if b < nv]
            layers.append({"layer": layer, "selected": [b in chosen for b in blocks],
                           "rank": [rank_in(col, b) for b in vis], "score": [col[b] for b in vis]})
        steps.append({"logprob": lp, "rank": rank, "layers": layers})
    return {"logprob": sum(s["logprob"] for s in steps), "ranks": [s["rank"] for s in steps], "steps": steps}


def summary(side):
    """(sum of log-probabilities, ranks, selected (step, layer) pairs, best needle rank per layer at step 0)."""
    pairs = sum(any(layer["selected"]) for s in side["steps"] for layer in s["layers"])
    best = [min(layer.get("rank") or [-1]) for layer in side["steps"][0]["layers"]]
    return side["logprob"], side["ranks"], pairs, best


def verdict(a, b):
    """`a` the engine, `b` the reference, as summary() gives them."""
    (lp_a, ranks_a, sel_a, _), (lp_b, ranks_b, sel_b, _) = a, b
    if not any(ranks_a) and not any(ranks_b):
        return "both-right"
    if sel_a == 0 and sel_b == 0:
        return "not-selected"
    if lp_a < lp_b - 1.0:
        return "indexer" if sel_b > sel_a else "after-select"
    return "same"


def self_test():
    assert rank_in([0.5, 2.0, 2.0, 0.0], 2) == 1 and rank_in([0.5, 2.0, 2.0, 0.0], 0) == 2
    lp, r = logprob_rank([0.0, math.log(3.0)], 1)
    assert abs(lp - math.log(0.75)) < 1e-12 and r == 0

    def side(lp, ranks, sel):
        layer = {"selected": [sel], "rank": [3 if sel else 900]}
        return summary({"logprob": lp, "ranks": ranks, "steps": [{"layers": [layer] * 10}]})

    assert verdict(side(-0.1, [0, 0], True), side(-0.2, [0, 0], False)) == "both-right"
    assert verdict(side(-9.0, [5, 0], False), side(-0.2, [0, 0], True)) == "indexer"
    assert verdict(side(-9.0, [5, 0], False), side(-8.0, [4, 0], False)) == "not-selected"
    assert verdict(side(-9.0, [5, 0], True), side(-0.2, [0, 0], True)) == "after-select"
    assert verdict(side(-1.0, [1, 0], True), side(-1.5, [0, 0], True)) == "same"
    assert side(-1.0, [0], True)[2:] == (10, [3] * 10)
    print("needle-diff self-test: ok")


def main():
    if sys.argv[1:] == ["--self-test"]:
        return self_test()
    if len(sys.argv) == 4 and sys.argv[1] == "--dump-cmd":
        ids, out = pathlib.Path(sys.argv[2]), sys.argv[3]
        for f in sorted(ids.glob("*.json")):
            m = json.loads(f.read_text())
            print(f"tools/tensor-dump/tensor-dump -m \"$MODEL\" -o {out}/{m['id']} -T {ids}/{m['id']}.txt "
                  f"-f 'indexer_(top_k|score)' -b 512 --kv q8 --logits-from {m['prompt_tokens'] - 1} "
                  f"--tail {len(m['forced']) + 1}")
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True)
    ap.add_argument("--llama", help="directory of tensor-dump outputs, one per case id")
    ap.add_argument("--other", help="a second needle_trace.jsonl instead of llama.cpp")
    a = ap.parse_args()
    if bool(a.llama) == bool(a.other):
        ap.error("one of --llama and --other")

    def rows(path):
        with open(path) as f:
            return {r["id"]: r for r in map(json.loads, f) if r.get("type") == "case"}

    ours, theirs = rows(a.trace), rows(a.other) if a.other else {}
    ids_dir = pathlib.Path(a.trace).parent / "ids"
    name = "other" if a.other else "llama.cpp"
    counts = {}
    for cid, r in sorted(ours.items()):
        if a.llama:
            d = pathlib.Path(a.llama) / cid
            if not (d / "logits.bin").exists():
                continue
            ref = llama_side(d, json.loads((ids_dir / f"{cid}.json").read_text()))
        elif cid in theirs:
            ref = theirs[cid]
        else:
            continue
        sa, sb = summary(r), summary(ref)
        v = verdict(sa, sb)
        counts[v] = counts.get(v, 0) + 1
        n = len(r["steps"]) * len(LAYERS)
        print(f"{cid}: {v}\n  engine    logprob {sa[0]:8.3f} ranks {sa[1]}  sel {sa[2]}/{n}  rank {sa[3]}\n"
              f"  {name:<9} logprob {sb[0]:8.3f} ranks {sb[1]}  sel {sb[2]}/{n}  rank {sb[3]}")
    print("verdicts: " + (", ".join(f"{k} {v}" for k, v in sorted(counts.items())) or "no case in both"))


if __name__ == "__main__":
    main()
