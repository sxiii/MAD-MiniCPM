#!/usr/bin/env python3
"""TODO DF3: what DFlash2 would commit per millisecond, projected from an offline replay.

  tools/dflash-project.py REPLAY.jsonl --rounds ROUNDS.jsonl [ROUNDS.jsonl ...]
        [--draft-ms 2.35,1.2,0.8] [--col-ms 2.0,1.5] [--floors 0.5,0.6,0.7,0.8,0.9]

REPLAY.jsonl: examples/dflash_replay (per generated position: the drafter's 7 proposals, the selector
probability of each, and how many leading proposals the engine's own output confirms).
ROUNDS.jsonl: --round-log files of serving runs on the same prompts (the MTP / suffix rounds as measured:
tokens committed and ms per round, verify ms by window width).

Printed: acceptance by workload and region, calibration of the selector probability, and per workload the
projected committed tokens per second of
  mtp        the logged rounds themselves (what the engine does today), and the same rounds resampled
             per region as the simulation draws them (the number the other columns compare with)
  dfN        DFlash2 every round, N proposals verified
  floor F    DFlash2 every round, the prefix of proposals whose probability is >= F verified, and the
             unverified tail of a fully accepted block reused as the next round's drafts without a draft
  gate F     per region the better of `mtp` and `floor F` (a controller that knows the region)
  oracle     per round the better of an MTP-like round and `floor F` in hindsight (upper bound)
  probe M    DFlash2 drafts every round; from the calibrated selector probabilities the width with the
             best expected tokens per ms is verified if that beats M x the region's MTP rate, otherwise
             an MTP round follows and the DFlash2 draft was extra cost (share of DFlash2 rounds in brackets)
A round costs window(columns) + draft: window(1..4) = the logged median verify ms of that prompt,
window(c > 4) = window(4) + (c - 4) * col-ms (TODO C5's measurement until DF5 measures it), draft = the
given DFlash2 draft ms, or the logged draft ms for MTP rounds. Rounds that are not DFlash2 rounds are
drawn from the logged rounds of the same prompt and region (20 replications, fixed seed).
"""
import argparse
import collections
import json
import random
import statistics


def load(paths):
    rows = []
    for p in paths:
        with open(p) as f:
            rows += [json.loads(line) for line in f if line.strip()]
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("replay")
    ap.add_argument("--rounds", nargs="+", required=True)
    ap.add_argument("--draft-ms", default="2.35,1.2,0.8")
    ap.add_argument("--col-ms", default="2.0,1.5")
    ap.add_argument("--floors", default="0.5,0.6,0.7,0.8,0.9")
    a = ap.parse_args()
    draft_ms = [float(x) for x in a.draft_ms.split(",")]
    col_ms = [float(x) for x in a.col_ms.split(",")]
    floors = [float(x) for x in a.floors.split(",")]

    replay = load([a.replay])
    logged = load(a.rounds)
    # workload = the file name without its seed; prompt length = pos - i
    by_file = collections.defaultdict(list)
    for r in replay:
        by_file[r["file"]].append(r)
    np_of = {f: v[0]["pos"] - v[0]["i"] for f, v in by_file.items()}
    work = lambda f: f.rsplit("-s", 1)[0]
    log_by_np = collections.defaultdict(list)
    for r in logged:
        log_by_np[r["prompt_n"]].append(r)

    print("## Acceptance: leading proposals confirmed by the engine's output, per start position\n")
    print("| workload | region | positions | mean of 7 | >=1 | >=2 | >=3 | >=4 | >=5 | >=6 | 7 |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    groups = collections.defaultdict(list)
    for r in replay:
        if r["left"] >= 7:
            groups[(work(r["file"]), r["region"])].append(r["m"])
            groups[(work(r["file"]), "all")].append(r["m"])
    for k in sorted(groups):
        m = groups[k]
        ge = " | ".join(f"{sum(x >= j for x in m) / len(m):.2f}" for j in range(1, 8))
        print(f"| {k[0]} | {k[1]} | {len(m)} | {statistics.mean(m):.2f} | {ge} |")

    print("\n## Calibration: proposal row j given rows < j confirmed, by selector probability\n")
    print("| probability | rows | confirmed | rate |")
    print("|---|---:|---:|---:|")
    bins = [0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0001]
    cal = collections.defaultdict(lambda: [0, 0])
    for r in replay:
        for j in range(min(7, r["left"])):
            if r["m"] < j:
                break
            b = max(i for i, lo in enumerate(bins[:-1]) if r["p"][j] >= lo)
            cal[b][0] += 1
            cal[b][1] += r["m"] > j
    for b in sorted(cal):
        n, ok = cal[b]
        print(f"| {bins[b]:.2f}-{min(bins[b + 1], 1):.2f} | {n} | {ok} | {ok / n:.3f} |")
    rate_of = {b: ok / n for b, (n, ok) in cal.items()}

    def q(p):
        """Calibrated chance that a proposal of selector probability p is confirmed."""
        return rate_of.get(max(i for i, lo in enumerate(bins[:-1]) if p >= lo), 0.5)

    def simulate(rows, lg, policy, d_ms, c_ms, rng):
        """rows: replay rows of one file by position. Returns (tokens, ms, df rounds, rounds)."""
        win = {}
        for v in range(4):
            ms = [r["verify_ms"] for r in lg if r["verified"] == v]
            if ms:
                win[v + 1] = statistics.median(ms)
        for c in range(1, 5):
            win.setdefault(c, win.get(c - 1, 5.6) + 0.7)
        for c in range(5, 9):
            win[c] = win[4] + (c - 4) * c_ms
        pool = collections.defaultdict(list)
        for r in lg:
            pool[r["region"]].append((r["accepted"] + 1, r["round_ms"]))
            pool["all"].append((r["accepted"] + 1, r["round_ms"]))
        by_pos = {r["pos"]: r for r in rows}
        p, end = rows[0]["pos"], rows[-1]["pos"]
        tok = ms = 0.0
        ndf = nr = 0
        tail = None  # (probabilities of the proposals still unverified, how many of them the output confirms)
        while p <= end:
            r = by_pos[p]
            nr += 1
            kind, floor, fixed = policy(r)
            mtp_c, mtp_ms = rng.choice(pool.get(r["region"]) or pool["all"])
            if tail is not None and kind != "mtp":
                probs, m, cost_d = tail[0], tail[1], 0.0
            else:
                probs, m, cost_d = r["p"], r["m"], d_ms
            tail = None
            if kind == "mtp":
                tok += min(mtp_c, end - p + 1)
                ms += mtp_ms
                p += mtp_c
                continue
            if kind == "probe":
                # the draft is paid; verify the width with the best expected tokens per ms, or fall back
                # to an MTP round (which then carries the DFlash2 draft as extra cost) if that is better
                pl = pool.get(r["region"]) or pool["all"]
                mtp_rate = sum(c for c, _ in pl) / sum(t + cost_d for _, t in pl)
                best_v, best_rate, e, run_q = 0, 0.0, 1.0, 1.0
                for v in range(0, len(probs) + 1):
                    if v > 0:
                        run_q *= q(probs[v - 1])
                        e += run_q
                    if e / (win[v + 1] + cost_d) > best_rate:
                        best_v, best_rate = v, e / (win[v + 1] + cost_d)
                if best_rate <= mtp_rate * floor:
                    tok += min(mtp_c, end - p + 1)
                    ms += mtp_ms + cost_d
                    p += mtp_c
                    continue
                fixed = best_v
                if fixed == 0:
                    ndf += 1
                    tok += 1
                    ms += win[1] + cost_d
                    p += 1
                    continue
            if fixed:
                v = min(fixed, len(probs))
            else:
                v = 0
                while v < len(probs) and probs[v] >= floor:
                    v += 1
            acc = min(m, v)
            df_c, df_ms = acc + 1, win[v + 1] + cost_d
            if kind == "oracle" and mtp_c / mtp_ms > df_c / df_ms:
                tok += min(mtp_c, end - p + 1)
                ms += mtp_ms
                p += mtp_c
                continue
            ndf += 1
            tok += min(df_c, end - p + 1)
            ms += df_ms
            # the bonus sample is the next anchor: if the block proposed it too, its rows after that are
            # still valid drafts for the next round
            if acc == v and m > v and len(probs) > v + 1:
                tail = (probs[v + 1 :], m - v - 1)
            p += df_c
        return tok, ms, ndf, nr

    print("\n## Projection: committed tokens per second\n")
    for c_ms in col_ms:
        for d_ms in draft_ms:
            print(f"\n### DFlash2 draft {d_ms} ms, window column past 4: {c_ms} ms\n")
            names = ["mtp (logged)", "mtp (resampled)", "df3", "df7"] + [f"floor {f}" for f in floors]
            names += [f"gate {f}" for f in floors] + [f"oracle {floors[1]}"]
            names += ["probe 1.0", "probe 1.1", "probe 1.25"]
            print("| workload | " + " | ".join(names) + " | DFlash2 rounds at the best gate |")
            print("|---|" + "---:|" * (len(names) + 1))
            for w in sorted({work(f) for f in by_file}):
                files = [f for f in by_file if work(f) == w]
                lg_all = [r for f in files for r in log_by_np.get(np_of[f], [])]
                if not lg_all:
                    print(f"| {w} | no logged rounds for prompt length {np_of[files[0]]} |")
                    continue
                gen = [r for r in lg_all if r["pos"] >= r["prompt_n"]]
                base = sum(r["accepted"] + 1 for r in gen) / sum(r["round_ms"] for r in gen) * 1e3

                def run(policy):
                    t = m = d = n = 0.0
                    for rep in range(20):
                        rng = random.Random(1000 + rep)
                        for f in files:
                            rows = sorted(by_file[f], key=lambda r: r["pos"])
                            a_, b_, c_, d_ = simulate(rows, lg_all, policy, d_ms, c_ms, rng)
                            t, m, d, n = t + a_, m + b_, d + c_, n + d_
                    return t / m * 1e3, d / n

                cells = [f"{base:.0f}"]
                cells.append(f"{run(lambda r: ('mtp', 0, 0))[0]:.0f}")
                cells.append(f"{run(lambda r: ('df', 0, 3))[0]:.0f}")
                cells.append(f"{run(lambda r: ('df', 0, 7))[0]:.0f}")
                per_floor = {}
                for f in floors:
                    per_floor[f] = run(lambda r, f=f: ("df", f, 0))[0]
                    cells.append(f"{per_floor[f]:.0f}")
                best = (0.0, "")
                regions = sorted({r["region"] for f_ in files for r in by_file[f_]})
                for f in floors:
                    # a region goes to DFlash2 if DFlash2-only beats the logged rate there
                    on = set()
                    for reg in regions:
                        alone, _ = run(lambda r, f=f, reg=reg: ("df", f, 0) if r["region"] == reg else ("mtp", 0, 0))
                        if alone > run(lambda r: ("mtp", 0, 0))[0] * 1.002:
                            on.add(reg)
                    rate, share = run(lambda r, f=f, on=on: ("df", f, 0) if r["region"] in on else ("mtp", 0, 0))
                    cells.append(f"{rate:.0f}")
                    if rate > best[0]:
                        best = (rate, f"{share:.0%} ({', '.join(sorted(on)) or 'none'}, floor {f})")
                cells.append(f"{run(lambda r: ('oracle', floors[1], 0))[0]:.0f}")
                for margin in (1.0, 1.1, 1.25):
                    rate, share = run(lambda r, margin=margin: ("probe", margin, 0))
                    cells.append(f"{rate:.0f} ({share:.0%})")
                print(f"| {w} | " + " | ".join(cells) + f" | {best[1]} |")


if __name__ == "__main__":
    main()
