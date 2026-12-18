#!/usr/bin/env bash
# Root loop: keeps every amdgpu driver dump. The kernel drops /sys/class/devcoredump/devcd*/data five
# minutes after a GPU reset and only root can read it; three dumps were lost that way on 2026-12-05.
#   devcoredump-saver.sh <output directory> <user:group>
# Installed by tools/devcoredump-saver.service (see there).
set -u
out=${1:?output directory}
owner=${2:?user:group}
mkdir -p "$out" && chown "$owner" "$out"
while :; do
    for f in /sys/class/devcoredump/devcd*/data; do
        [ -e "$f" ] || continue
        o="$out/devcoredump-$(date +%Y%m%d-%H%M%S).txt"
        cat "$f" > "$o" && echo 1 > "$f" # writing to it frees the dump for the next one
        chown "$owner" "$o"
        sync
        logger -t devcoredump-saver "saved $o"
    done
    sleep 1
done
