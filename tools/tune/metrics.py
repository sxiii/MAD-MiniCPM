"""Parse the Rust sweeps and apply paired decision rules. All units are microseconds."""

import re
from collections import defaultdict
from statistics import median

from flight import DENSE, GDN_WINDOWS, GRIDS, PREFILL_GRIDS

# Reference settings for the window's three-column shape (Shapes::DEFAULT).
ROWS = {
    "qkvz": ("256", "64"),
    "ssm_out": ("256", "16"),
    "attn_out": ("256", "16"),
    "exp_gate_up": ("256", "32"),
    "exp_down": ("256", "64"),
}


def shapes(text):
    groups = defaultdict(dict)
    for line in text.splitlines():
        if not line.startswith("SHAPE\t"):
            continue
        _, label, _kernel, l, w, r, wave, mode, *t = line.split("\t")
        if mode == "far":
            continue
        if len(t) != 8:
            raise ValueError(f"bad SHAPE line {line}")
        groups[label][(l, w, r, wave, mode)] = tuple(map(float, t[:4]))
    if set(groups) != set(DENSE) | set(ROWS):
        raise ValueError("incomplete mv_shapes results")
    return groups


def baseline(label):
    if label in DENSE:
        return (str(DENSE[label][-1]), "rule", "-", "32", "window")
    wg, rpg = ROWS[label]
    return ("-", wg, rpg, "32", "slots" if label.startswith("exp_") else "window")


def shape_name(key):
    l, w, r, wave, mode = key
    return f"{mode}:wave{wave}:wg{w}:lpr{l}:rpg{r}"


def choose(runs, ref, eligible, idx=0):
    # Minimize the worse of the two ratios, keeping one common setting.
    first = runs[0]
    if any(set(g) != set(first) for g in runs):
        raise ValueError("different candidate sets")
    pairs = lambda k: [(g[ref], g[k]) for g in runs]

    def worst(k):
        return max(y[idx] / x[idx] for x, y in pairs(k))

    best = min(first, key=worst)
    valid = [k for k in first if k != ref and all(eligible(x, y) for x, y in pairs(k))]
    winner = min(valid, key=worst) if valid else best
    return winner, pairs(winner), bool(valid)


def summarize(family, case, shape, pairs, status):
    x = median(a for a, b in pairs)
    y = median(b for a, b in pairs)
    if min(x, y) <= 0:
        raise ValueError(f"bad measurements {case}")
    return {
        "family": family,
        "kernel": case,
        "shape": shape,
        "default_us": round(x, 3),
        "best_us": round(y, 3),
        "gain_pct": round((1 - y / x) * 100, 3),
        "verdict": status,
    }


def chains(texts):
    scans = list(map(shapes, texts))
    # These shapes share a runtime switch. Price one setting over all of
    # its users instead of reporting mutually exclusive winners.
    shared = {"ssm_out": ("attn_out", 30, 10), "sh_gate": ("attn_k", 80, 10)}
    for label in scans[0]:
        if label in ("attn_out", "attn_k"):
            continue
        name = label
        sets = [scan[label].copy() for scan in scans]
        if label in shared:
            other, a, b = shared[label]
            name += "+" + other
            for group, scan in zip(sets, scans, strict=True):
                for key in group.keys() - scan[other].keys():
                    del group[key]
                for key, times in group.items():
                    group[key] = tuple(
                        a * x + b * y
                        for x, y in zip(times, scan[other][key], strict=True)
                    )
        if label in DENSE:
            # An explicitly requested copy of the default is a noise control.
            _, _, rows, lanes = DENSE[label]
            wg = "64" if rows * lanes < 192 * 256 else "256"
            for group in sets:
                group.pop((str(lanes), wg, "-", "32", "window"), None)
        best, pairs, ok = choose(
            sets,
            baseline(label),
            lambda a, b: b[2] <= a[2] * 0.97 and b[0] <= a[0] * 1.02,
            2,
        )
        status = "test-window" if ok else "keep"
        if ok and label in DENSE and int(best[0]) != DENSE[label][-1]:
            status = "reduction-changed"
        yield summarize(
            "mv-3col", name, shape_name(best), [(a[2], b[2]) for a, b in pairs], status
        )


def pack(texts):
    def parse(text):
        rows = {}
        if "all orders: the same tiles as pack16" not in text:
            raise ValueError("pack bits missing")
        for line in text.splitlines():
            if line.count("/") != 5:
                continue
            n, k, *_ = line.split()
            # Last number per pair is the run rotating over 16 regions.
            values = re.findall(r"/\s*([\d.]+)", line)
            rows[n + "x" + k] = {
                key: (float(x),)
                for key, x in zip(
                    ["pack16", "order0", "order1", "order2", "order3"],
                    values,
                    strict=True,
                )
            }
        if len(rows) != 5:
            raise ValueError("incomplete pack timings")
        return rows

    runs = list(map(parse, texts))
    for label in runs[0]:
        k, pairs, ok = choose(
            [g[label] for g in runs], "pack16", lambda a, b: b[0] <= a[0] * 0.99
        )
        yield summarize(
            "pack",
            label,
            k,
            [(a[0], b[0]) for a, b in pairs],
            "test-chunk" if ok else "keep",
        )


def gemm_table(text):
    if text.count("all forms equal bits") != 8:
        raise ValueError("missing GEMM bit checks")
    times = {
        k: (float(t) * 1e3,)
        for k, t in re.findall(r"chunk: form (before|[0-9.]+)\s+([0-9.]+) ms", text)
    }
    s = float(re.search(r"spread of its three timings ([0-9.]+) ms", text)[1]) * 1e3
    # 1.0.0 is a second timing of the reference form.
    times.pop("1.0.0", None)
    return times, s


def gemms(texts):
    runs, noise = zip(*map(gemm_table, texts), strict=True)
    k, pairs, ok = choose(runs, "before", lambda a, b: b[0] < a[0])
    status = "keep"
    if ok:
        status = (
            "test-chunk"
            if all(a[0] - b[0] > s for (a, b), s in zip(pairs, noise, strict=True))
            else "within-spread"
        )
    yield summarize("prefill", "gemm_f16", k, [(a[0], b[0]) for a, b in pairs], status)


def ab_table(text):
    rows = {}
    for line in text.splitlines():
        if line.startswith("AB "):
            data = re.findall(r"(\d+)\s+\(\s*([+-]\d+)\)", line)
            if len(data) != 4:
                raise ValueError(line)
            rows[line.split()[1]] = [(int(x), int(d)) for x, d in data]
    if "base" not in rows:
        raise ValueError("window baseline missing")
    return rows


def grid_coverage(family, text):
    """The synthetic gate must cover the same shapes as the timed processes."""
    count = {"sparse": 36, "score": 40, "topk": 180, "route": 256}[family]
    checks = re.findall(rf"^{family.upper()}_BITS {count} (\S+)$", text, re.MULTILINE)
    if len(checks) != 1:
        return set()
    return set(checks[0].split(","))


def windows(texts, family="windows"):
    tables = list(map(ab_table, texts))
    if any(set(t) != set(tables[0]) for t in tables):
        raise ValueError("different window sets")
    # Older combined logs predate cross-setting checks. Once present, both
    # processes must cover every setting that preserves reduction order.
    if family == "windows" and any("GRID_BITS " in t for t in texts):
        names = set(tables[0]) - {"base", "lanes", "all"}
        for text in texts:
            checked = re.findall(r"GRID_BITS (\S+) 1600 2565120\b", text)
            if sorted(checked) != sorted(names):
                raise ValueError("missing window output checks")
    if family == "delta":
        names = set(tables[0]) - {"base"}
        if not names or not names.issubset(GDN_WINDOWS):
            raise ValueError("invalid GDN window set")
        for text in texts:
            # Seven windows expose 19 columns of logits and h_nextn.
            words = 19 * (248320 + 8192)
            checked = set(re.findall(rf"DELTA_BITS (\S+) {words}\b", text))
            if checked != names:
                raise ValueError("missing GDN output checks")
    if family in GRIDS:
        names = set(tables[0]) - {"base"}
        if not names or not names <= GRIDS[family].keys():
            raise ValueError("invalid decode grid set")
        depth = {"sparse": 4100, "score": 65540, "topk": 65540, "route": 4100}[family]
        words = 10 * (248320 + 8192)
        for text in texts:
            checked = set(
                re.findall(rf"(?:ATTN|GRID)_BITS (\S+) {depth} {words}\b", text)
            )
            if checked != names:
                raise ValueError("missing decode grid output checks")
    for label in tables[0]:
        if label == "base":
            continue
        comparisons = []
        passed = True
        for t in tables:
            # Paired round deltas, not the difference of two unpaired medians.
            base = t["base"][2][0]
            delta = t[label][2][1]
            passed &= t[label][0][1] <= 0 and delta <= -0.005 * base
            comparisons.append((base, base + delta))
        verdict = "needs-bits" if passed and len(tables) >= 2 else "keep"
        if label in ("lanes", "all"):
            verdict = "reduction-changed"
        # These either match the default or change only width four.
        if label in ("wave4", "narrowA", "narrowB", "rpg4", "lut1"):
            verdict = "control"
        if family == "delta" and label == "128x8":
            verdict = "control"
        if (family, label) in {
            ("score", "i256x8"),
            ("sparse", "s64x0"),
            ("topk", "t32x8"),
        }:
            verdict = "control"
        if family == "ma":
            verdict = "control"
        yield summarize(family, "window-3col", label, comparisons, verdict)


def delta_detail(texts):
    """Retain the individual process deltas, including the one-column veto."""
    for run, text in enumerate(texts, 1):
        table = ab_table(text)
        for label, values in table.items():
            out = {"process": run, "shape": label}
            for cols, (us, delta) in enumerate(values, 1):
                out[f"median_{cols}_us"] = us
                out[f"delta_{cols}_us"] = delta
            out["gain_3_pct"] = round(-100 * values[2][1] / table["base"][2][0], 3)
            yield out


def historical(path):
    # The historical table contains rounded lines. Recompute its joint K4096
    # decision from raw high and auto chains (30 GDN + 10 attention layers).
    hi, auto = [
        shapes((path.parent / f"shapes-{p}.log").read_text()) for p in ("high", "auto")
    ]
    ref = baseline("ssm_out")

    def joint(data, k):
        return 30 * data["ssm_out"][k][2] + 10 * data["attn_out"][k][2]

    best = min((k for k in hi["ssm_out"] if k[3] == "32"), key=lambda k: joint(hi, k))
    picked = []
    if joint(hi, best) <= joint(hi, ref) * 0.97 and joint(auto, best) <= joint(
        auto, ref
    ):
        picked = [f"MVD8_RPG={best[2]}", f"MVD8_WG={best[1]}"]
    for name, extra in [("picked", []), ("picked-nodedup", ["MVR_DEDUP=0"])]:
        line = f"{name}.env: " + " ".join(picked + extra)
        if line not in path.read_text().splitlines():
            raise ValueError("K6 joint pick differs")
        print(line)


def chunk_pairs(texts, prefix):
    pairs = []
    for text in texts:
        rows = re.findall(rf"\b{prefix} (\d+) ([\d.]+) ([\d.]+)", text)
        if [int(n) for n, _, _ in rows] != list(range(1, 9)):
            raise ValueError(f"incomplete {prefix} pairs")
        x = median(float(a) for _, a, _ in rows)
        pairs.append((x, x + median(float(b) - float(a) for _, a, b in rows)))
    return pairs


def workgroups(texts, family):
    kernel, allowed = PREFILL_GRIDS[family]
    label = family.upper()
    sizes = [set(re.findall(rf"\b{label} (\d+) ", t)) for t in texts]
    if not sizes[0] or sizes[0] != sizes[1] or not sizes[0] <= set(map(str, allowed)):
        raise ValueError(f"inconsistent {label} sizes")
    for wg in sorted(sizes[0], key=int):
        pairs = chunk_pairs(texts, label + " " + wg)
        status = "needs-bits" if all(b <= 0.99 * a for a, b in pairs) else "keep"
        yield summarize("prefill", kernel + "-2048", "wg" + wg, pairs, status)


def gu_coverage(text, sizes):
    """Every timed tile must reproduce all 256 experts at all eight lengths."""
    expected = {(int(wg), n, n * 256 * 512) for wg in sizes for n in range(16, 129, 16)}
    rows = re.findall(r"\bGU_BITS (\d+) (\d+) (\d+)\b", text)
    return (
        bool(expected)
        and len(rows) == len(expected)
        and {tuple(map(int, row)) for row in rows} == expected
    )


def chunk(texts, form, pad):
    pairs = chunk_pairs(texts, "CHUNK")
    ok = all(b <= 0.99 * a for a, b in pairs)
    verdict = "verify" if ok and pad else "needs-bits" if ok else "keep"
    return summarize("prefill", "chunk-2048", form, pairs, verdict)


def profile(text, phase):
    if phase == "window":
        table = text.split("GPU us per window (timestamps on)")[1].split(
            "GPU us per window by group"
        )[0]
        times = {
            k: float(v)
            for k, v in re.findall(
                r"^([\w:.]+)\s+\d+\s+\d+\s+(\d+)", table, re.MULTILINE
            )
        }
        total = times.pop("total")
    else:
        total = float(re.search(r"GPU ([\d.]+) ms, per kernel", text)[1]) * 1000
        times = {
            k: float(v)
            for k, v in re.findall(
                r"^ +([\w:.]+) +([\d.]+) us +\d+ x", text, re.MULTILINE
            )
        }
    if not times or total <= 0:
        raise ValueError("incomplete profile")
    return total, times
