#!/bin/sh
# Module lint: every production source file must be reachable through a `mod` declaration.
#
# A `.rs` file that no `mod <name>;` points at is not compiled by anything: it rots, it can
# reference fields and functions that do not exist, and `cargo` never tells you. `decode/pftrace.rs`
# sat like that for two weeks (DC1's first host half, superseded by `decode/trace.rs`) while the
# workspace compiled clean.
#
# Rust 2018 resolution: a `mod x;` in `a/b.rs` names `a/b/x.rs`; in `a/b/lib.rs`, `a/b/main.rs` or
# `a/b/mod.rs` it names `a/b/x.rs`. Inline `mod x { … }` blocks name no file and are ignored.
# Production code only: `lib.rs`, `main.rs`, `build.rs`, `tests/`, `examples/`, `bin/` and the
# throw-away `spike/` are not checked.
#
#   tools/lint-mods.sh              check
#   tools/lint-mods.sh --update     rewrite tools/lint-mods.baseline from the current tree
#
# A path listed in tools/lint-mods.baseline is exempt.
set -e
cd "$(dirname "$0")/.."
BASE=tools/lint-mods.baseline
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

tracked() {
    git ls-files -co --exclude-standard -- '*.rs' | sort
}

# Production files: crates/*/src/**, minus the entry points and the test/example trees.
production() {
    tracked | grep -E '^crates/[^/]+/src/' \
        | grep -vE '/(tests|examples|bin)/|/src/(lib|main|build)\.rs$' | sort
}

# Every tracked .rs file in one awk pass: prints the paths its `mod` declarations name.
declared() {
    tracked | tr '\n' ' ' | xargs awk '
        FNR == 1 {
            f = FILENAME
            dir = f; sub(/\/[^/]*$/, "", dir)
            b = f; sub(/^.*\//, "", b); sub(/\.rs$/, "", b)
            if (b == "lib" || b == "main" || b == "mod") child = dir; else child = dir "/" b
            next
        }
        match($0, /^[ \t]*(pub(\([^)]*\))?[ \t]+)?mod[ \t]+[A-Za-z0-9_]+[ \t]*[;{]/) {
            # a bare regex rule would not set RSTART / RLENGTH
            s = substr($0, RSTART, RLENGTH)
            sub(/^.*mod[ \t]+/, "", s)
            sub(/[ \t]*[;{].*$/, "", s)
            print child "/" s ".rs"
        }' | sort -u
}

if [ "$1" = "--update" ]; then
    production >"$BASE"
    echo "lint-mods: baseline rewritten, $(wc -l <"$BASE") entries"
    exit 0
fi

production >"$TMP/prod"
declared >"$TMP/declared"
comm -23 "$TMP/prod" "$TMP/declared" >"$TMP/orphans"
if [ -f "$BASE" ]; then
    grep -vxF -f "$BASE" "$TMP/orphans" >"$TMP/kept" || true
    mv "$TMP/kept" "$TMP/orphans"
fi
if [ -s "$TMP/orphans" ]; then
    while IFS= read -r f; do
        printf '%s: no `mod` declaration points at it, so nothing compiles it: delete it, or declare it\n' "$f"
    done <"$TMP/orphans"
    exit 1
fi