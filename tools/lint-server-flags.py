#!/usr/bin/env python3
r"""Shell scripts must not pass the server an option it does not know.

`amd-engine-server` refuses every unknown argument at start (`crates/server/src/args.rs::check`),
which is right for a server and wrong for a script that was written against an older build: on
2026-12-12 the upstream merge dropped `--mtp-tail` and left it in `runserver.sh`, `tools/dc1.sh` and
`tools/bench-mtp-tail.sh`, so all three died at start-up with "unknown argument" and nothing in
`./check.sh` said so.

This walks every shell script, rejoins the lines a command continues with `\`, finds the commands
that start the server (by name, or through a variable the script assigns the server's path to) and
checks every `--option` of those commands against the options `args.rs` knows.

    tools/lint-server-flags.py            check
    tools/lint-server-flags.py --update   rewrite tools/lint-server-flags.baseline

A path in the baseline is exempt (a script that is kept for its history, say).
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "tools" / "lint-server-flags.baseline"
ARGS_RS = ROOT / "crates" / "server" / "src" / "args.rs"
SERVER_BIN = "amd-engine-server"


def known_options() -> set[str]:
    """Every `--option` of the usage text: VALUES, FLAGS and the two handled inline."""
    src = ARGS_RS.read_text()
    opts = set(re.findall(r'"(--[a-z0-9][a-z0-9-]*)"', src))
    return {o for o in opts if o not in ("--help",)}


def scripts():
    for p in sorted(ROOT.glob("*.sh")) + sorted((ROOT / "tools").glob("*.sh")):
        yield p


def commands(text: str):
    """A script's commands with their continued lines joined."""
    out, cur = [], ""
    for line in text.splitlines():
        if line.rstrip().endswith("\\"):
            cur += line.rstrip()[:-1] + " "
            continue
        cur += line
        out.append(cur)
        cur = ""
    if cur:
        out.append(cur)
    return out


def server_vars(cmds) -> set[str]:
    """Variables a script assigns the server binary to (`server=target/release/amd-engine-server`)."""
    v = set()
    for c in cmds:
        m = re.match(r"\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=(\S*)", c)
        if m and SERVER_BIN in m.group(2):
            v.add(m.group(1))
    return v


def program(cmd: str, vs: set[str]) -> str | None:
    """The command's program: its first word that is not a `VAR=value` prefix, unquoted."""
    for tok in cmd.split():
        if re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", tok):
            continue
        tok = tok.strip("\"'")
        if tok.startswith("${"):
            tok = tok[2:].rstrip("}")
        elif tok.startswith("$"):
            tok = tok[1:]
        return tok if tok in vs or tok == SERVER_BIN else None
    return None


def checks(p: Path, opts: set[str], baseline: set[str]) -> list[str]:
    cmds = commands(p.read_text(errors="replace"))
    vs = server_vars(cmds)
    bad = []
    for c in cmds:
        if program(c, vs) is None:
            continue
        for opt in re.findall(r"(?<!\S)--[a-z0-9][a-z0-9-]*", c):
            if opt not in opts:
                bad.append((opt, " ".join(c.split())[:100]))
    rel = p.relative_to(ROOT).as_posix()
    if rel in baseline:
        return []
    return [f"{rel}: the server refuses {opt} (in: {cmd})" for opt, cmd in bad]


def main() -> int:
    opts = known_options()
    baseline = set()
    if BASE.exists():
        baseline = {l.strip() for l in BASE.read_text().splitlines() if l.strip()}
    if "--update" in sys.argv:
        bad = []
        for p in scripts():
            bad += [c.split(":")[0] for c in checks(p, opts, set())]
        BASE.write_text("\n".join(sorted(set(bad))) + "\n")
        print(f"lint-server-flags: baseline rewritten, {len(set(bad))} entries")
        return 0
    bad = []
    for p in scripts():
        bad += checks(p, opts, baseline)
    for line in bad:
        print(line)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())