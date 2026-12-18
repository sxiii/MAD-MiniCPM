#!/usr/bin/env python3
"""Reads the thread-trace streams of an RGP capture made by RADV on gfx1100 (TODO F24).

The packet layout (nibble stream, low nibble first; the low bits of a packet select its type) is the
one of tinygrad's decoder for RDNA3, `tinygrad/renderer/amd/sqtt.py` (MIT, (c) the tiny corp): the
field positions and the names of the instruction classes are taken from there, the code is not.
Nothing here comes from a vendor document; the time unit is not stated in that source either and is
calibrated by the caller against a measured dispatch.

  sqtt_read.py FILE.rgp            per stream: packet counts, instruction classes, time span
  sqtt_read.py walk FILE.rgp [N]   follow every traced wave through the disassembly of the capture's largest
                                   code object (or object N) and charge the time until a wave's next
                                   instruction to the instruction before it; needs llvm-objdump

The walk is tinygrad's `map_insts` idea: a wave starts at the first instruction, every INST / VALUINST /
IMMEDIATE packet of its slot is the next instruction (s_delay_alu, s_wait_alu and s_barrier_wait leave no
packet), a JUMP packet takes the branch. A slot is followed from the point where its packets spell the
code's first instructions (as classes: memory access, branch, other); a packet that finds the slot's wave
on s_endpgm starts the next wave (s_endpgm leaves no packet; the WAVESTART / WAVEEND packets lag the
instructions and are not used). It is checked at every packet: a branch must meet a JUMP / JUMP_NO packet,
a memory access a memory packet, and nothing else may; a slot that fails is counted and looked for again. What a gap means: the time from one instruction's issue to the
next one's of the same wave — the wave's own waits and the turns of the other waves on the same SIMD
both land there. A gap is charged to the instruction before it, except the gap before a s_waitcnt, which
is that wait (its packet comes when the wait is over).
"""
import collections
import re
import subprocess
import sys
import tempfile

from sqtt_packets import INST_OPS, NAMES, chunks, code_objects, decode, streams


def disassemble(elf):
    """{address: (size in bytes, mnemonic, operands, branch target or None)} in address order."""
    with tempfile.NamedTemporaryFile(suffix=".elf") as f:
        f.write(elf)
        f.flush()
        text = subprocess.run(["llvm-objdump", "-d", "--mcpu=gfx1100", f.name], capture_output=True, text=True).stdout
    prog = {}
    for line in text.splitlines():
        m = re.match(r"^\s+(\S+)\s*(.*?)\s*// ([0-9A-F]{12}): ((?:[0-9A-F]{8} ?)+?)\s*(?:<.*>)?$", line)
        if not m:
            continue
        addr = int(m.group(3), 16)
        words = m.group(4).split()
        target = None
        if m.group(1).startswith(("s_cbranch", "s_branch")):
            x = int(words[0], 16) & 0xFFFF
            target = addr + 4 + (x - 0x10000 if x & 0x8000 else x) * 4
        prog[addr] = (4 * len(words), m.group(1), m.group(2), target)
    return prog


SILENT = ("s_delay_alu", "s_wait_alu", "s_barrier_wait")


def klass(mn, ops):
    if mn == "s_waitcnt":
        g, l = "vmcnt" in ops, "lgkmcnt" in ops
        return "wait: global loads + LDS" if g and l else "wait: global loads" if g else "wait: LDS / scalar loads"
    if mn == "s_waitcnt_depctr":
        return "wait: dependency counter"
    if mn == "s_barrier":
        return "barrier"
    if mn.startswith("global_load") or mn.startswith("buffer_load"):
        return "issue: global load"
    if mn.startswith("global_store") or mn.startswith("buffer_store"):
        return "issue: global store"
    if mn.startswith("ds_"):
        return "issue: LDS " + ("read" if "read" in mn or "load" in mn else "write")
    if mn.startswith("s_load"):
        return "issue: scalar load"
    if mn.startswith(("s_cbranch", "s_branch")):
        return "branch"
    if mn.startswith("v_"):
        return "vector arithmetic"
    return "scalar arithmetic"


def kind(mn):
    """Coarse class of an instruction, as far as a packet shows it: memory access, branch, anything else."""
    if mn.startswith(("global_", "buffer_", "ds_", "s_load", "scratch_")):
        return "M"
    if mn.startswith(("s_cbranch", "s_branch")):
        return "J"
    return "X"


def follow(prog, data_list):
    """Walks the traced waves of the streams through one code object; see the module text."""
    addrs = sorted(prog)
    start = addrs[0]
    # the first instructions up to the first branch, as packet classes: a slot is followed from the point
    # where its last packets spell this (a stream can open inside a wave, and a first packet can be missing)
    sig, sig_addrs = [], []
    a = start
    while a in prog and len(sig) < 32:
        size, mn = prog[a][:2]
        if mn not in SILENT:
            if kind(mn) == "J" or mn == "s_endpgm":
                break
            sig.append(kind(mn))
            sig_addrs.append(a)
        a += size
    after_sig = a
    by_class = collections.Counter()
    by_pc = collections.Counter()
    hits = collections.Counter()
    life = []
    n_waves = bad = 0
    errs = collections.Counter()
    span = []
    # code that branches within its first 4 instructions has no such opening: a slot is then followed from
    # its first packet of the stream only, and a slot that fails stays out
    short = len(sig) < 4
    for data in data_list:
        pc = {}      # wave slot -> address of its next instruction (absent: not followed)
        prev = {}    # wave slot -> (time, address) of its last issued instruction
        born = {}
        window = collections.defaultdict(list)   # slot not followed -> its last (class, time)
        seen = set()
        last = 0

        def lose(w, why):
            nonlocal bad
            bad += 1
            errs[why] += 1
            pc.pop(w, None)
            prev.pop(w, None)
            born.pop(w, None)
            window[w] = []

        def step(w, time, cls):
            nonlocal n_waves
            if w not in pc and short:
                if w in seen:
                    return
                seen.add(w)
                pc[w] = start
            if w not in pc:
                win = window[w]
                win.append((cls, time))
                if len(win) > len(sig):
                    del win[0]
                if [c for c, _ in win] == sig:
                    for (c, t), a in zip(win, sig_addrs):
                        hits[a] += 1
                    for i in range(1, len(win)):
                        a0, a1 = sig_addrs[i - 1], sig_addrs[i]
                        gap = win[i][1] - win[i - 1][1]
                        if prog[a1][1].startswith("s_waitcnt"):
                            by_class[klass(*prog[a1][1:3])] += gap
                            by_pc[a1] += gap
                        else:
                            by_class[klass(*prog[a0][1:3])] += gap
                            by_pc[a0] += gap
                    born[w] = win[0][1]
                    prev[w] = (time, sig_addrs[-1])
                    pc[w] = after_sig
                    window[w] = []
                return
            a = pc[w]
            while a in prog and prog[a][1] in SILENT:
                a += prog[a][0]
            if a not in prog:
                lose(w, "packet off the code")
                return
            if prog[a][1] == "s_endpgm":
                # s_endpgm leaves no packet (and the WAVESTART / WAVEEND packets of a slot come later than the
                # instructions around them): a packet that finds the slot's wave at its end is the next wave's first
                n_waves += 1
                life.append(prev[w][0] - born[w])
                by_class["between two waves of a slot"] += time - prev[w][0]
                a = start
                del prev[w]
            size, mn, ops, target = prog[a]
            want = kind(mn)
            if (want == "J") != (cls in ("J", "N")) or (want == "M") != (cls == "M"):
                lose(w, "packet of another class than the instruction")
                step(w, time, cls)
                return
            if w not in prev:
                born[w] = time
            else:
                t0, a0 = prev[w]
                if mn.startswith("s_waitcnt"):
                    # the packet of a s_waitcnt comes when the wait is over: the time before it is the wait
                    by_class[klass(mn, ops)] += time - t0
                    by_pc[a] += time - t0
                else:
                    by_class[klass(*prog[a0][1:3])] += time - t0
                    by_pc[a0] += time - t0
            hits[a] += 1
            prev[w] = (time, a)
            pc[w] = target if cls == "J" else a + size

        for i, raw, time in decode(data):
            name = NAMES[i]
            last = time
            if name == "INST":
                op = INST_OPS.get((raw >> 13) & 0x7F, "")
                if not op.startswith("OTHER_"):
                    cls = "J" if op == "JUMP" else "N" if op == "JUMP_NO" else "M" if ("_RD" in op or "_WR_" in op and "EXEC" not in op) else "X"
                    step((raw >> 8) & 31, time, cls)
            elif name == "VALUINST":
                step((raw >> 7) & 31, time, "X")
            elif name == "IMMEDIATE":
                step((raw >> 7) & 31, time, "X")
            elif name == "IMMEDIATE_MASK":
                for w in range(16):
                    if (raw >> 8) >> w & 1:
                        step(w, time, "X")
        for w, a in pc.items():
            if prog.get(a, ("", ""))[1] == "s_endpgm" and w in born and w in prev:
                n_waves += 1
                life.append(prev[w][0] - born[w])
        span.append(last)
    return by_class, by_pc, hits, life, n_waves, bad, errs, span


def walk(path, pick):
    b = open(path, "rb").read()
    objs = code_objects(b)
    progs = [disassemble(e) for e in objs]
    data_list = [d for _, _, d in streams(b)]
    usable = [i for i, p in enumerate(progs) if any(v[1] == "s_endpgm" for v in p.values())]
    k = pick
    if k is None:
        # the kernel of the capture: the code object the waves follow with the fewest errors
        best = None
        for i in usable:
            if len(progs[i]) < 20:
                continue
            r = follow(progs[i], data_list[:1])
            if r[4] and (best is None or (r[5] / r[4], -r[4]) < best[0]):
                best = ((r[5] / r[4], -r[4]), i)
        k = best[1] if best else max(usable, key=lambda i: len(progs[i]))
    prog = progs[k]
    addrs = sorted(prog)
    print(f"{path}: code object {k} of {len(objs)}, {len(prog)} instructions")
    by_class, by_pc, hits, life, n_waves, bad, errs, span = follow(prog, data_list)
    total = sum(by_class.values())
    life.sort()
    print(f"streams {len(span)}, time span {min(span)} .. {max(span)}; traced waves {n_waves}, walk errors {bad}")
    if errs:
        print("  ", dict(errs))
    if life:
        print(f"wave lifetime (first to last instruction): median {life[len(life) // 2]}, min {life[0]}, max {life[-1]}; sum of gaps {total}")
    print("share of the traced waves' time, by what the wave issued last:")
    for c, t in by_class.most_common():
        print(f"  {100 * t / total:5.1f} %  {c}")
    print("the 25 instructions with the most time behind them (share, times issued, time per issue):")
    for a, t in by_pc.most_common(25):
        print(f"  {100 * t / total:5.1f} %  {hits[a]:8d}  {t / max(1, hits[a]):7.1f}  {a:05x}  {prog[a][1]} {prog[a][2]}")
    print("every instruction (share, times issued, time per issue; '-' = leaves no packet):")
    for a in addrs:
        t = by_pc[a]
        mark = "-" if prog[a][1] in SILENT or prog[a][1] == "s_endpgm" else " "
        print(f"  {100 * t / total:5.1f} %  {hits[a]:8d}  {t / max(1, hits[a]):7.1f} {mark} {a:05x}  {prog[a][1]} {prog[a][2]}")


def main():
    if sys.argv[1] == "walk":
        walk(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else None)
        return
    b = open(sys.argv[1], "rb").read()
    for t, idx, off, size in chunks(b):
        print("chunk type", t, "index", idx, "at", off, "size", size)
    for se, cu, data in streams(b):
        count = collections.Counter()
        ops = collections.Counter()
        waves = set()
        last = 0
        for i, raw, time in decode(data):
            name = NAMES[i]
            count[name] += 1
            last = time
            if name == "INST":
                ops[INST_OPS.get((raw >> 13) & 0x7F, hex((raw >> 13) & 0x7F))] += 1
            elif name == "WAVESTART":
                waves.add(((raw >> 8) & 3, (raw >> 10) & 7 | ((raw >> 7) & 1) << 3, (raw >> 13) & 31))
            elif name == "LAYOUT_HEADER":
                print("  layout", (raw >> 7) & 63, "simd", (raw >> 13) & 3, "group", (raw >> 15) & 7)
        print(f"stream se {se} cu {cu}: {len(data)} bytes, time {last}, {len(waves)} (simd, cu, wave) slots")
        print("  packets", count.most_common())
        print("  inst", ops.most_common())


if __name__ == "__main__":
    main()
