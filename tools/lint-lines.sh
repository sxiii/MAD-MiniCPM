#!/bin/sh
# File-length lint: a source file has at most LIMIT lines.
#
# Files that were already longer are listed in tools/lint-lines.baseline as "<lines> <path>".
# They may shrink but not grow, so new code goes into new files. A baseline of "-" exempts
# a file (generated tables). Production code only: tests/, examples/ and the throw-away
# spike/ are not checked.
#
#   tools/lint-lines.sh            check
#   tools/lint-lines.sh --update   rewrite the baseline from the current tree (after a split)
set -e
cd "$(dirname "$0")/.."
LIMIT=400
BASE=tools/lint-lines.baseline

files() {
    git ls-files -co --exclude-standard -- \
        '*.rs' '*.comp' '*.glsl' '*.hip' '*.cpp' '*.py' '*.sh' | grep -vE '^spike/|/(tests|examples)/|/tests\.rs$' | sort
}

counts() {
    files | while IFS= read -r f; do
        [ -f "$f" ] && printf '%s %s\n' "$(wc -l <"$f")" "$f"
    done
}

if [ "$1" = "--update" ]; then
    counts | awk -v limit="$LIMIT" -v base="$BASE" '
        BEGIN { while ((getline l < base) > 0) { split(l, a, " "); if (a[1] == "-") ex[a[2]] = 1 } }
        ex[$2] { print "-", $2; next }
        $1 > limit { print $1, $2 }' >"$BASE.tmp"
    mv "$BASE.tmp" "$BASE"
    echo "lint-lines: baseline rewritten, $(wc -l <"$BASE") entries"
    exit 0
fi

counts | awk -v limit="$LIMIT" -v base="$BASE" '
    BEGIN { while ((getline l < base) > 0) { split(l, a, " "); allow[a[2]] = a[1] } }
    {
        seen[$2] = 1
        if (!($2 in allow)) {
            if ($1 > limit) {
                printf "%s: %d lines, limit %d: split it\n", $2, $1, limit
                bad = 1
            }
        } else if (allow[$2] != "-") {
            if ($1 > allow[$2]) {
                printf "%s: %d lines, baseline %d: move code out, do not grow it\n", $2, $1, allow[$2]
                bad = 1
            } else if ($1 <= limit) {
                printf "%s: now %d lines, drop it from %s (--update)\n", $2, $1, base
                bad = 1
            }
        }
    }
    END {
        for (f in allow) if (!(f in seen)) { printf "%s: in %s but gone (--update)\n", f, base; bad = 1 }
        exit bad
    }'
