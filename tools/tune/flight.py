"""RADV null-device resource screen for the benchmark specializations."""

import csv
import os
import re
import subprocess
from collections import defaultdict
from pathlib import Path

# shader suffix, units, output rows, baseline lanes (matvec.rs, mv_shapes.rs)
DENSE = {
    "router": ("f32", 512, 256, 32),
    "sh_gate": ("q8_0", 32, 512, 32),
    "sh_down": ("q8_0", 8, 2048, 8),
    "beta_alpha": ("q8_0", 32, 64, 32),
    "attn_q": ("q8_0", 32, 8192, 16),
    "attn_k": ("q8_0", 32, 512, 32),
    "idx_q": ("bf16", 256, 512, 32),
    "idx_k": ("bf16", 256, 128, 32),
    "head": ("q6_k", 128, 248320, 32),
}
FORMS = [f"{wm}.{x}.{a}" for a in (0, 4, 16) for x in (0, 1) for wm in (1, 2, 4, 8)] + [
    "1.0.2",
    "1.0.8",
]
COLS = range(1, 5)
DELTA = {f"{wg}x{r}": (wg, r) for wg in (32, 64, 128, 256) for r in (2, 4, 8, 16)}

NORM = {f"norm{wg}": wg for wg in (256, 512, 1024)}
GDN_WINDOWS = (*DELTA, *NORM)
PREFILL_GRIDS = {
    "gdn": ("pf_gdn_delta", (32, 64, 256, 512)),
    "sort": ("pf_moe_sort", (256, 512, 1024)),
    "gu": ("gemm_expgu_iq4_xs", (64, 128)),
}

GRIDS = {
    "topk": {
        f"t{wave}x{loads}": (wave, loads)
        for wave in (32, 64)
        for loads in (4, 8, 16, 32)
    },
    "route": {"r1": (1,), "r2": (2,)},
    "sparse": {f"s{wg}x{a}": (wg, a) for wg in (64, 128, 256) for a in (0, 2, 4)},
    "score": {f"i{wg}x{n}": (wg, n) for wg in (64, 128, 256) for n in (4, 8, 16)},
}


def variants():
    # Build an inverted index so each distinct pipeline compiles only once.
    cases = defaultdict(set)

    def add(owner, k, w, *spec):
        cases[(k, w, *spec)].add(owner)

    add("topk:base", "attn_topk", 32)
    add("route:base", "moe_route", 32)
    for name, (wave, loads) in GRIDS["topk"].items():
        add("topk:" + name, "xp_topk_grid", wave, loads)
    for name, params in GRIDS["route"].items():
        add("route:" + name, "xp_route_grid", 32, *params)
    # Default single-sequence Q8 layouts: plain and the 262144 ring with slots.
    for hot, slots in ((0, 0), (106496, 4096)):
        add("sparse:base", "attn_sparse", 32, 1, hot, slots, 0)
        for name, (wg, a) in GRIDS["sparse"].items():
            add("sparse:" + name, "xp_sparse_grid", 32, 1, hot, slots, a, wg)
    add("score:base", "attn_score", 32)
    for name, (wg, n) in GRIDS["score"].items():
        add("score:" + name, "xp_score_grid", 32, wg, n)
    add("delta:base", "gdn_delta_win", 32)
    for name, (wg, rows) in DELTA.items():
        add("delta:" + name, "xp_gdn_delta_win", 32, wg, rows)
    add("delta:base", "gdn_gnorm", 32)
    for name, wg in NORM.items():
        add("delta:" + name, "xp_gdn_gnorm", 32, wg)
    add("dense-pairs", "pf_attn_pair", 32, 0, 0)
    add("causal", "xp_pf_attn_causal", 32, 0, 0)
    for hot in (0, 8192):
        add("independent", "pf_attn_independent", 32, 0, hot)
    for family, (kernel, sizes) in PREFILL_GRIDS.items():
        add(f"{family}:base", kernel, 32)
        for wg in sizes:
            add(f"{family}:{wg}", "xp_" + kernel, 32, wg)
    for o in range(4):
        add("pack", "pack16_order", 32, o)
    add("pack", "pack16", 32)
    for f in FORMS:
        wm, x, a = map(int, f.split("."))
        for tile in (2, 4):
            add("gemm:" + f, "gemm_f16", 32, 256, tile, tile, 0, wm, x, a)
    for wave in (32, 64):
        for label, (ty, units, rows, base) in DENSE.items():
            for wg in ("rule", 64, 256):
                for lanes in (4, 8, 16, 32):
                    if lanes > units or (
                        wg == "rule" and (wave != 32 or lanes != base)
                    ):
                        continue
                    size = (
                        (64 if rows * lanes < 192 * 256 else 256)
                        if wg == "rule"
                        else wg
                    )
                    unroll = int(units // lanes >= 8 and ty != "q6_k")
                    for c in COLS:
                        add(
                            f"mv:{label}:{wave}:{lanes}:{wg}",
                            "mv_" + ty,
                            wave,
                            lanes,
                            size,
                            unroll,
                            c,
                            0,
                        )
        for c in COLS:
            for r in (16, 32, 64, 128):
                add(f"mv:qkvz:{wave}:{r}:0", "mvd_q5_k", wave, c)
            for label in ("attn_out", "ssm_out"):
                for wg in (128, 256):
                    for r in (8, 16, 32, 64):
                        if wg == 128 and r == 64:
                            continue
                        add(f"mv:{label}:{wave}:{r}:{wg}", "mvd_q8_0", wave, c, wg)
            for label, k in (("exp_gate_up", "mvr_iq4_xs"), ("exp_down", "mvr_q4_k")):
                for mode in ("dedup", "slots"):
                    add(
                        f"mv:{label}:{wave}:{mode}",
                        k,
                        wave,
                        c if mode == "dedup" else 1,
                        1,
                        0,
                    )
    for c in COLS:
        w = 64 if c == 4 else 32
        for r in (3, 4, 5):
            add(f"ab:rpg{r}", "hc_down_q8_0", 32, 8, c, r)
        add("ab:hc_xp", "xp_hc_down_q8_0", 32, 8, c)
        add("ab:hc_xp", "xp_hc_up_q6_k", 32, 16, c)
        for name, lut, byte in [
            ("old", 0, 0),
            ("lut1", 1, 1),
            ("lut", 2, 0),
            ("lut2", 2, 1),
            ("q4b", 0, 1),
        ]:
            add("ab:" + name, "mvr_iq4_xs", w, 1, lut, 0)
            add("ab:" + name, "mvr_q4_k", w, 1, byte, 0)
        for name, size in [("base", w), ("wave64", 64), ("wave4", w)]:
            for ty, units, rows, lpr in DENSE.values():
                size_wg = 64 if rows * lpr < 192 * 256 else 256
                add(
                    "ab:" + name,
                    "mv_" + ty,
                    size,
                    lpr,
                    size_wg,
                    int(ty in ("f32", "bf16")),
                    c,
                    0,
                )
            for k in ("mvr_iq4_xs", "mvr_q4_k"):
                add("ab:" + name, k, size, 1, 1, 0)
            add("ab:" + name, "mvd_q8_0", size, c, 256)
            add("ab:" + name, "mvd_q5_k", size, c)
        for name in ("lanes", "all"):
            for l, size in ((8, 256), (16, 64)):
                add("ab:" + name, "mv_q8_0", w, l, size, 0, c, 0)
                if c == 4:
                    add("ab:" + name, "mv_q8_0", w, l // 2, size, 0, c, l)
        for name in ("shared", "w64sh"):
            for k in ("mvr_iq4_xs", "mvr_q4_k"):
                add("ab:" + name, k, w, c, 1, 0)
        for name in ("w64", "w64sh", "all", "q8"):
            if name != "q8":
                add("ab:" + name, "mvd_q5_k", 64, c)
            add("ab:" + name, "mvd_q8_0", 64, c, 128 if name in ("all", "q8") else 256)
    for name, lpr, wg, vl in (
        ("narrowA", 8, 256, 16),
        ("narrowA", 16, 64, 32),
        ("narrowB", 4, 256, 16),
        ("narrowB", 8, 64, 32),
        ("narrowB", 4, 256, 8),
    ):
        add("ab:" + name, "mv_q8_0", 64, lpr, wg, 0, 4, vl)
    return cases


def screen(bindir, output, family="navi31"):
    env = dict(
        os.environ,
        RADV_FORCE_FAMILY=family,
        AMD_ENGINE_DEVICE="0",
        RADV_DEBUG="shaderstats,nocache",
    )
    cases = variants()
    with output.open("w") as f:
        print(
            "kernel\twave\tspec\tvgprs\tspilled_vgprs\tspilled_sgprs\tscratch\tlds\tstatus\towners",
            file=f,
        )
        for (k, w, *spec), owners in cases.items():
            cmd = [
                bindir / "shaderstats",
                bindir / (k + ".spv"),
                str(w),
                *map(str, spec),
            ]
            text = subprocess.check_output(
                cmd, stderr=subprocess.STDOUT, env=env, text=True, timeout=30
            )
            stats = dict(re.findall(r"^([A-Za-z0-9 ]+):\s*(\d+)", text, re.MULTILINE))
            vg, sv, ss, sc, lds = [
                int(stats[key])
                for key in (
                    "VGPRs",
                    "Spilled VGPRs",
                    "Spilled SGPRs",
                    "Scratch size",
                    "LDS size",
                )
            ]
            if vg <= 0:
                raise ValueError(f"No valid RADV statistics for {k}")
            ok = not (sv or ss or sc or lds > 32768)
            print(
                k,
                w,
                ",".join(map(str, spec)),
                vg,
                sv,
                ss,
                sc,
                lds,
                "ok" if ok else "reject",
                ",".join(sorted(owners)),
                sep="\t",
                file=f,
                flush=True,
            )
    print(f"screened {len(cases)} specializations")


def filters(output, independent=False, causal=False):
    with output.open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    if len(rows) != len(variants()):
        raise ValueError("incomplete shader screen")
    bad = {s for r in rows if r["status"] != "ok" for s in r["owners"].split(",")}
    if causal and "causal" in bad:
        raise ValueError("causal prefill shader rejected")
    if not independent and not causal and "dense-pairs" in bad:
        raise ValueError("dense paired prefill shader rejected")
    if "independent" in bad:
        raise ValueError("independent prefill shader rejected")
    if bad.intersection(
        {
            "pack",
            *(f"{family}:base" for family in PREFILL_GRIDS),
            "delta:base",
            *(f"{family}:base" for family in GRIDS),
            "gemm:1.0.0",
            "ab:base",
            "ab:narrowB",
            "ab:rpg4",
            "ab:lut1",
        }
    ):
        raise ValueError("reference or pack kernel rejected, check shaderstats.tsv")
    return {
        **{
            family: ",".join(k for k in shapes if f"{family}:{k}" not in bad)
            for family, shapes in GRIDS.items()
        },
        "GDN_WIN_SHAPES": ",".join(k for k in GDN_WINDOWS if "delta:" + k not in bad),
        **{
            f"{family.upper()}_WG_SKIP": ",".join(
                str(wg) for wg in sizes if f"{family}:{wg}" in bad
            )
            for family, (_, sizes) in PREFILL_GRIDS.items()
        },
        "MV_SHAPES_SKIP": ",".join(sorted(x[3:] for x in bad if x.startswith("mv:"))),
        "GF_FORMS": ",".join(f for f in FORMS if "gemm:" + f not in bad),
        "TUNE_AB_SKIP": ",".join(sorted(x[3:] for x in bad if x.startswith("ab:"))),
    }


if __name__ == "__main__":
    screen(Path("bin"), Path("shaderstats.tsv"))
    print(filters(Path("shaderstats.tsv")))
