#!/usr/bin/env bash
# Runs `spec_equals_plain` from a text console with the desktop logged out, to separate "our workload
# hangs the card" from "the desktop's gfx job starves under our load" (GPU resets of 2026-12-05, TODO-history.md).
#
#   log out of the compositor, Ctrl+Alt+F3, log in, then:   ~/AMD-Engine/tools/console-repro.sh [runs=2]
#
#   --desktop [runs=1]: the counter-test, run from inside the desktop session on purpose. A reset kills
#   the compositor and every program in it; the dump loop is detached so it outlives the terminal.
#
#   --gfx [runs=5]: text console as above, plus `vkcube --wsi display` on the 7900 XTX as a stand-in for
#   desktop rendering (3 of 4 desktop runs reset the card, 0 of 2 console runs). A reset then costs only
#   the cube. Stops at the first failing run.
#
# SPEC_PROMPTS, SPEC_DEPTHS, SPEC_NO_REF, SPEC_MODES, SPEC_N, SPEC_SUFFIX (default 3,auto; "" = MTP only) reach the test (crates/engine/tests/spec.rs).
# So do KV_HOT, KV_Q8, KV_SLOTS (a tiered cache, TODO T2 / T3; with SPEC_PROMPTS=long@20000 for a prompt past
# the ring). SPEC_TIMEOUT = seconds per run (900).
#
# Driver dump (/sys/class/devcoredump/*/data, gone after 5 minutes, root only): taken from
# devcoredump-saver.service when that runs; otherwise the script asks for the sudo password once and
# starts its own root loop. Everything lands in bench/results/console-repro-<stamp>/: test.log
# (time-stamped), kernel.log, devcoredump-*.txt, vkcube.log, verdict.txt.
set -u
compositors='Hyprland|sway|kwin_wayland|gnome-shell|niri|river|labwc|weston'
cd "$(dirname "$0")/.."
desktop=0
gfx=0
case "${1:-}" in
    --desktop) desktop=1; export SPEC_ON_DESKTOP=1; shift ;;
    --gfx) gfx=1; shift ;;
esac
runs=${1:-$((gfx ? 5 : 2 - desktop))}
limit=$((desktop ? 2560 : 1024))
dev=/sys/class/drm/card1/device

if [ $desktop = 1 ]; then
    pgrep -x "$compositors" >/dev/null || { echo "--desktop, but no compositor is running." >&2; exit 1; }
    echo "Desktop run: a GPU reset will close the compositor and every program in it. Save your work first."
    read -r -p "Start? [y/N] " a
    [ "$a" = y ] || [ "$a" = Y ] || exit 1
elif pgrep -x "$compositors" >/dev/null; then
    if [ -n "${WAYLAND_DISPLAY:-}${DISPLAY:-}" ] || [ "${XDG_SESSION_TYPE:-}" != tty ]; then
        echo "This terminal is inside the desktop. Press Ctrl+Alt+F3, log in there and run the script again." >&2
        exit 1
    fi
    # Switching to a text console does not end the desktop: the compositor keeps running on tty1.
    echo "The compositor is still running in the background (switching consoles does not log it out)."
    read -r -p "End the desktop session now? All open desktop programs close, unsaved work is lost. [y/N] " a
    [ "$a" = y ] || [ "$a" = Y ] || exit 1
    for s in $(loginctl list-sessions --no-legend | awk -v u="$(id -un)" '$3 == u {print $1}'); do
        [ "$s" = "${XDG_SESSION_ID:-}" ] && continue
        case "$(loginctl show-session "$s" -p Type --value)" in
            wayland | x11) loginctl terminate-session "$s" ;;
        esac
    done
    for _ in $(seq 10); do pgrep -x "$compositors" >/dev/null || break; sleep 1; done
    if pgrep -x "$compositors" >/dev/null; then
        pkill -x "$compositors"; sleep 3
    fi
    if pgrep -x "$compositors" >/dev/null; then
        echo "The compositor did not stop, not starting." >&2
        exit 1
    fi
    sleep 3 # let the driver release the desktop's buffers before the VRAM check
fi
used=$(($(cat $dev/mem_info_vram_used) >> 20))
if [ "$used" -gt $limit ]; then
    echo "VRAM in use: $used MiB. A model seems to be loaded (llm down), not starting." >&2
    exit 1
fi

out=bench/results/console-repro-$(date +%Y%m%d-%H%M%S)
mkdir -p "$out"
abs=$(realpath "$out")
stamp() { while IFS= read -r l; do printf '%s %s\n' "$(date +%T.%3N)" "$l"; done; }
note() { echo "$*" | stamp | tee -a "$out/test.log"; }

echo "Building (no GPU work) ..."
cargo test -p engine --release --test spec --no-run 2>&1 | tail -2 || exit 1

touch "$out/.running"
saver=bench/results/devcoredump
if systemctl is-active -q devcoredump-saver; then
    echo "devcoredump-saver.service is running: it keeps the driver dump."
else
echo "sudo is needed only to save the driver dump if the card resets."
sudo -v || exit 1
# Detached (setsid, no terminal) and with one last sweep 15 s after the script is gone: in a desktop run
# the reset takes the terminal and this script with it.
sudo setsid bash -c '
    sweep() {
        for f in /sys/class/devcoredump/devcd*/data; do
            [ -e "$f" ] || continue
            o="$0/devcoredump-$(date +%H%M%S).txt"
            cat "$f" > "$o" && echo 1 > "$f"
            chown "$1" "$o"; sync
        done
    }
    while [ -e "$0/.running" ]; do sweep; sleep 1; done
    sleep 15; sweep' "$abs" "$(id -un):$(id -gn)" < /dev/null > /dev/null 2>&1 &
fi
journalctl -k -f -n 0 -o short-precise > "$out/kernel.log" 2>&1 &
jpid=$!
cube=
trap 'rm -f "$out/.running"; kill $jpid $cube 2>/dev/null' EXIT
if [ $gfx = 1 ]; then
    # GPU 0 = the 7900 XTX in RADV's order on this machine (vulkaninfo --summary)
    vkcube --wsi display --gpu_number 0 > "$out/vkcube.log" 2>&1 &
    cube=$!
    sleep 4
    if ! kill -0 $cube 2>/dev/null; then
        echo "vkcube did not start (no gfx load, not running the test):" >&2
        tail -5 "$out/vkcube.log" >&2
        exit 1
    fi
fi

note "commit $(git rev-parse --short HEAD)$(git diff --quiet || echo +), kernel $(uname -r), firmware $(pacman -Q linux-firmware-amdgpu | cut -d" " -f2), mesa $(pacman -Q vulkan-radeon | cut -d" " -f2)"
note "mode $([ $desktop = 1 ] && echo desktop || echo console)$([ $gfx = 1 ] && echo " + vkcube"), switches: $(env | grep -E '^(SPEC|KV)_' | tr '\n' ' '), GTT $(($(cat $dev/mem_info_gtt_used) >> 20)) MiB"
note "level $(cat $dev/power_dpm_force_performance_level), VRAM $used MiB, gfx clients: $(pgrep -x "$compositors|Xorg|Xwayland|vkcube" -l | tr '\n' ' ')"
pass=0
for i in $(seq "$runs"); do
    note "=== run $i of $runs"
    timeout "${SPEC_TIMEOUT:-900}" cargo test -p engine --release --test spec spec_equals_plain -- \
        --exact --ignored --nocapture --test-threads=1 2>&1 | stamp | tee -a "$out/test.log"
    rc=${PIPESTATUS[0]}
    sync
    note "=== run $i exit $rc, VRAM $(($(cat $dev/mem_info_vram_used) >> 20)) MiB"
    [ "$rc" -eq 0 ] || break
    if [ $gfx = 1 ] && ! kill -0 $cube 2>/dev/null; then
        note "vkcube died during run $i"
        break
    fi
    pass=$((pass + 1))
    sleep 3
done
sleep 8 # let a reset finish and the dump loop catch it
find "$saver" -name 'devcoredump-*.txt' -newer "$out/.running" -exec cp -t "$out" {} + 2>/dev/null
events=$(grep -cE "ring .* timeout|GPU reset begin|page fault" "$out/kernel.log")
{
    echo "runs passed: $pass of $runs"
    echo "kernel events (ring timeout / reset / page fault lines): $events"
    grep -E "ring .* timeout|Process .* pid|GPU reset begin|page fault|MES failed" "$out/kernel.log" | cut -c1-200 | head -20
    ls "$out" | grep devcoredump || echo "no driver dump"
} | tee "$out/verdict.txt"
echo
echo "Results in $abs — tell Claude (after logging back into the desktop, if you left it)."
