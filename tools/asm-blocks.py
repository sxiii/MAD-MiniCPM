#!/usr/bin/env python3
"""What the loops of a compiled kernel are made of (TODO P1). Reads the dumps that
`SHADERSTATS_ASM=dir tools/shaderstats.sh …` writes (RADV's null winsys, no card) and prints, for the whole
kernel and for every loop of its machine code, the instructions by class.

    tools/asm-blocks.py DIR|FILE …             one table, a row per kernel case and loop
    tools/asm-blocks.py DIR --against DIR2     cases whose code differs between two dumps (e.g. ACO_DEBUG=…)
    --tsv                                      tab-separated

A loop is the block range of a backward branch (`inner` = no other loop inside it); `block` is the
largest basic block of an inner loop (the row walk's body, the block TODO K6 / K10 count). Columns:
  lines   instructions as the dump lists them, `s_delay_alu` included (the count TODO K6 / K10 quote)
  ops     without `s_delay_alu`, `s_clause`, `s_nop`; a dual-issue instruction (`v_dual_*`) counts as two
  data    vector loads through a pointer (`global_load_*`): weights, activations, state
  table   `buffer_load_*`: a constant array the compiler put in memory, one load per access (TODO K10)
  lds     loads from / stores to workgroup-shared memory
  store   vector stores to memory
  wait    `s_waitcnt*`; `barrier` = `s_barrier`
  fp      float arithmetic (the dot, scales, sums);  cvt = conversions
  bits    shifts, bit-field extracts, and / or (quant decode, but address arithmetic too)
  int     integer add / mul (addresses, indices);  sel = compares and selects
  shuf    cross-lane (DPP, `v_permlane*`);  mov = moves and lane reads;  br = branches
  smem    scalar loads (`s_load_*`): values every lane shares, e.g. an activation read through a uniform index
  scal    scalar ALU: loop control, and the 64-bit address of every `smem` load whose index is not a constant
  dual    dual-issue instructions (each two of the ops above)
"""
import re
import sys
from pathlib import Path

PSEUDO = ("s_delay_alu", "s_clause", "s_nop", "s_code_end")
COLS = ["lines", "ops", "data", "table", "lds", "store", "wait", "barrier", "fp", "cvt", "bits", "int",
        "sel", "shuf", "mov", "smem", "scal", "br", "other", "dual"]
BITS = ("v_bfe", "v_bfm", "v_bfi", "v_lshl", "v_lshr", "v_ashr", "v_and", "v_or", "v_xor", "v_xnor", "v_not",
        "v_bcnt", "v_ffb", "v_ctz", "v_clz", "v_bitrev")
INT = ("v_add", "v_sub", "v_mul", "v_mad", "v_min", "v_max", "v_sad", "v_msad", "v_dot")


def classify(m):
    """Class of one mnemonic (a half of a dual-issue instruction comes in without its `dual_`)."""
    if m.endswith("_dpp") or m.startswith("v_permlane"):
        return "shuf"
    m = re.sub(r"_e(32|64)$", "", m)
    if m.startswith("global_load") or m.startswith("scratch_load"):
        return "data"
    if m.startswith("buffer_load"):
        return "table"
    if m.startswith(("global_store", "buffer_store", "scratch_store")):
        return "store"
    if m.startswith("ds_"):
        return "lds"
    if m.startswith("s_wait"):
        return "wait"
    if m == "s_barrier":
        return "barrier"
    if m.startswith(("s_branch", "s_cbranch", "s_endpgm")):
        return "br"
    if m.startswith("s_load"):
        return "smem"
    if m.startswith("s_"):
        return "scal"
    if m.startswith("v_cvt"):
        return "cvt"
    if m.startswith(("v_cmp", "v_cndmask")):
        return "sel"
    if m.startswith(("v_mov", "v_readfirstlane", "v_readlane", "v_writelane", "v_swap")):
        return "mov"
    if re.search(r"_f(16|32|64)$", m) or m.startswith(("v_fma", "v_fmac")):
        return "fp"
    if m.startswith("v_lshl_add"):
        return "int"
    if m.startswith(BITS):
        return "bits"
    if m.startswith(INT):
        return "int"
    return "other"


def parse(path):
    """([(label, [mnemonic, …], [branch target, …])], driver stats) of one dump."""
    blocks, stats, on = [], {}, False
    for line in Path(path).read_text(errors="replace").splitlines():
        if line.startswith("disasm:"):
            on, blocks = True, []          # a dump may hold several listings: the last is the final code
            continue
        if not on:
            continue
        if line.startswith("/* constant data") or line.startswith("Compute Shader"):
            on = False
            continue
        m = re.match(r"^(BB\d+):", line)
        if m:
            blocks.append((m.group(1), [], []))
            continue
        if line.startswith("\t") and blocks:
            text = line.split(";")[0].strip()
            if not text or text.startswith("("):       # "(then repeated n times)"
                continue
            mn = text.split()[0]
            blocks[-1][1].append(text)
            if mn.startswith(("s_branch", "s_cbranch")):
                t = re.search(r"\b(BB\d+)\b", text)
                if t:
                    blocks[-1][2].append(t.group(1))
    for line in Path(path).read_text(errors="replace").splitlines():
        m = re.match(r"^([A-Za-z][A-Za-z \-]+): (-?\d+)$", line)
        if m:
            stats[m.group(1)] = int(m.group(2))
    return blocks, stats


def count(blocks):
    c = dict.fromkeys(COLS, 0)
    for _, ins, _ in blocks:
        for text in ins:
            mn = text.split()[0]
            if mn == "s_nop":              # alignment padding: the driver's count leaves it out too
                continue
            c["lines"] += 1
            if mn in PSEUDO:
                continue
            if mn.startswith("v_dual_"):
                c["dual"] += 1
                for half in text.split("::"):
                    c["ops"] += 1
                    c[classify(half.split()[0].replace("v_dual_", "v_", 1))] += 1
            else:
                c["ops"] += 1
                c[classify(mn)] += 1
    return c


def loops(blocks):
    """[(first, last)] block index ranges of the backward branches, widest per header."""
    pos = {b[0]: i for i, b in enumerate(blocks)}
    best = {}
    for i, (_, _, targets) in enumerate(blocks):
        for t in targets:
            if t in pos and pos[t] <= i:
                best[pos[t]] = max(best.get(pos[t], i), i)
    return sorted(best.items())


def rows(path):
    blocks, stats = parse(path)
    name = Path(path).stem
    out = [(name, "whole", count(blocks), stats)]
    ls = loops(blocks)
    for a, b in ls:
        inner = not any((a2, b2) != (a, b) and a <= a2 and b2 <= b for a2, b2 in ls)
        part = f"{'inner' if inner else 'outer'}:{blocks[a][0]}-{blocks[b][0]}"
        out.append((name, part, count(blocks[a:b + 1]), stats))
        big = max(blocks[a:b + 1], key=lambda blk: len(blk[1]))
        if inner and b > a:
            out.append((name, f"block:{big[0]}", count([big]), stats))
    return out


def files(args):
    fs = []
    for a in args:
        p = Path(a)
        fs += sorted(p.glob("*.txt")) if p.is_dir() else [p]
    return fs


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    tsv = "--tsv" in sys.argv
    if "--against" in sys.argv:
        other = Path(sys.argv[sys.argv.index("--against") + 1])
        args = [a for a in args if Path(a) != other]
        print("case\tops\tdual\tLatency\tInverse Throughput\t(first → second; only cases that differ)")
        same = 0
        for f in files(args):
            g = other / f.name
            if not g.exists():
                continue
            (_, _, c1, s1), (_, _, c2, s2) = rows(f)[0], rows(g)[0]
            if Path(f).read_text(errors="replace").split("disasm:")[-1].split("/* constant")[0] == \
                    Path(g).read_text(errors="replace").split("disasm:")[-1].split("/* constant")[0]:
                same += 1
                continue
            print(f"{f.stem}\t{c1['ops']} → {c2['ops']}\t{c1['dual']} → {c2['dual']}\t"
                  f"{s1.get('Latency')} → {s2.get('Latency')}\t"
                  f"{s1.get('Inverse Throughput')} → {s2.get('Inverse Throughput')}")
        print(f"# {same} case(s) with the same code")
        return
    table = [r for f in files(args) for r in rows(f)]
    if not table:
        sys.exit(__doc__)
    head = ["case", "part"] + COLS
    body = [[n, p] + [str(c[k]) for k in COLS] for n, p, c, _ in table]
    if tsv:
        for r in [head] + body:
            print("\t".join(r))
        return
    w = [max(len(r[i]) for r in [head] + body) for i in range(len(head))]
    for r in [head] + body:
        print("  ".join(v.ljust(w[i]) if i < 2 else v.rjust(w[i]) for i, v in enumerate(r)).rstrip())


if __name__ == "__main__":
    main()
