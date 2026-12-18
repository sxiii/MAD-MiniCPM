#!/usr/bin/env python3
"""TODO O1: the draft-tree headroom of a round log — how often a rejected draft 1 landed on draft 1's
own second candidate, the rate a `[id, d1, d1', d2]` window would convert into commits.

    tools/tree-headroom.py <rounds.jsonl> [...]   (--round-log files of server runs written since
                                                  this build: fields alt1 and rej1)

Per file: the MTP rounds, the rounds whose draft 1 was rejected (`rej1`), of those how many had the
trunk's token equal to the head's second candidate (`alt1`), and the projected change of committed
tokens per round if the tree converted every one of them (each conversion commits the second
candidate's column too: +1 token where the chain committed one). Bar (TODO O1): ≥ +2 % to reopen R3.
"""
import json
import sys


def scan(path):
    mtp = rej = conv = 0
    tokens = 0
    for line in open(path):
        r = json.loads(line)
        if "rej1" not in r:
            sys.exit(f"{path}: no alt1 / rej1 fields (log of an older build)")
        tokens += r["accepted"] + 1
        if r["source"] != "mtp":
            continue
        mtp += 1
        if r["accepted"] == 0 and r["rej1"] != 0:
            rej += 1
            if r["rej1"] == r["alt1"]:
                conv += 1
    return mtp, rej, conv, tokens


def report(tag, mtp, rej, conv, tokens):
    pct = lambda a, b: f"{100.0 * a / b:.1f} %" if b else "n/a"
    gain = 100.0 * conv / tokens if tokens else 0.0
    print(f"{tag}: {mtp} MTP rounds, {rej} draft-1 rejections ({pct(rej, mtp)} of them), "
          f"{conv} on the head's second candidate ({pct(conv, rej)} of the rejections), "
          f"{gain:+.2f} % committed tokens per round if the tree converted them all")


total = [0, 0, 0, 0]
for path in sys.argv[1:]:
    mtp, rej, conv, tokens = scan(path)
    if mtp == 0:
        sys.exit(f"{path}: no MTP rounds: the server ran without speculation")
    report(path, mtp, rej, conv, tokens)
    total = [a + b for a, b in zip(total, (mtp, rej, conv, tokens))]
if len(sys.argv) > 2:
    report("total", *total)