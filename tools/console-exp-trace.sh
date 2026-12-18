#!/usr/bin/env bash
# TODO F24: what the prefill's expert GEMM kernels wait for. From a text console (the capture is a
# driver path never run here):
#
#   log out of the compositor, Ctrl+Alt+F3, log in, `llm down`, then:   ~/AMD-Engine/tools/console-exp-trace.sh
#   --desktop    run next to the desktop on purpose (a reset closes the compositor and everything in it)
#   --no-trace   step 1 only
#
# Step 1, no tracing: `--test exp_chain` (the two expert products alone, one layer's weights, no model
#   load; every expert with a run of 32 / 64 / 128 pairs = chunks of 1,024 / 2,048 / 4,096 tokens),
#   checked against the CPU and timed, for the served single-f16 kernels and for the two-product ones.
# Step 2, `MESA_VK_TRACE=rgp` with a capture per submission and instruction timing: one process per
#   (kernels, product, run); its last capture is the timed chain (one dispatch) and is kept as
#   <kernel>-run<n>.rgp, the others (uploads, the checked run) are deleted. Read with
#   `tools/sqtt_read.py walk <file>.rgp` (per instruction: times issued, time until the wave's next one)
#   or in RadeonGPUProfiler: the waits for global loads, for shared memory, the barriers and the decode
#   arithmetic, per run size.
# Stops at the first kernel amdgpu message. Results: bench/results/F24-<stamp>/.
set -uo pipefail
compositors='Hyprland|sway|kwin_wayland|gnome-shell|niri|river|labwc|weston'
if [[ -z ${AMD_ENGINE_INHIBIT:-} ]] && command -v systemd-inhibit >/dev/null; then
    AMD_ENGINE_INHIBIT=1 exec systemd-inhibit --what=idle:sleep --who="${0##*/}" --why="GPU capture" "$0" "$@"
fi
cd "$(dirname "$0")/.."
desktop=0 trace=1
for a in "$@"; do
    case $a in
        --desktop) desktop=1 ;;
        --no-trace) trace=0 ;;
        *) echo "unknown argument $a" >&2; exit 1 ;;
    esac
done
gpu=/sys/class/drm/card1/device
if pgrep -x "$compositors" >/dev/null && ((!desktop)); then
    echo "The compositor is running. Log out of the desktop and run this from a text console (Ctrl+Alt+F3)," >&2
    echo "or pass --desktop to run next to it on purpose." >&2
    exit 1
fi
if systemctl --user is-active --quiet llama-swap.service; then
    echo "llama-swap is running: \`llm down\` first." >&2
    exit 1
fi
vram=$(($(<"$gpu/mem_info_vram_used") / 1048576))
if ((vram > 3072)); then
    echo "VRAM holds $vram MiB: free the card first." >&2
    exit 1
fi
if ((trace)) && ! systemctl is-active --quiet devcoredump-saver.service; then
    echo "The dump saver is not running: sudo systemctl enable --now ~/AMD-Engine/tools/devcoredump-saver.service" >&2
    exit 1
fi
unset EXP_RUN EXP_ONLY EXP_SPLIT EXP_EXPERTS EXP_LAYER EXP_REPS EXP_CHAIN PF_F16 PF_EXPERT_CORRECTION
unset MESA_VK_TRACE MESA_VK_TRACE_PER_SUBMIT MESA_VK_TRACE_TRIGGER MESA_VK_TRACE_FRAME
out=bench/results/F24-$(date +%Y%m%d-%H%M%S)
mkdir -p "$out"
sum=$out/summary.txt
start=$(date +%s)
echo "Building (no GPU work) ..."
cargo test --offline --release -p engine --test exp_chain --no-run || exit 1
git rev-parse HEAD >"$out/commit"
git status --short >"$out/dirty.txt"
level_before=$(<"$gpu/power_dpm_force_performance_level")
[[ $level_before != high ]] && systemctl start amdgpu-perf-high.service
cleanup() {
    [[ $level_before != high ]] && systemctl stop amdgpu-perf-high.service
}
trap cleanup EXIT
check() {
    if journalctl -k --since "@$start" --no-pager 2>/dev/null | grep -i amdgpu >"$out/kernel.log"; then
        echo "kernel amdgpu messages: stop (see kernel.log). Reboot before the next GPU run." | tee -a "$sum"
        exit 1
    fi
    sleep 2
}
run_test() {
    cargo test --offline --release -p engine --test exp_chain -- --ignored --nocapture exp_chain
}

echo "== step 1: checked and timed, no tracing" | tee -a "$sum"
for split in 0 1; do
    if EXP_SPLIT=$split run_test >"$out/timing-split$split.log" 2>&1; then
        grep -E '^(layer|kernel|gemm_exp)' "$out/timing-split$split.log" | tee -a "$sum"
    else
        echo "exp_chain failed with EXP_SPLIT=$split: see timing-split$split.log" | tee -a "$sum"
        tail -5 "$out/timing-split$split.log"
        exit 1
    fi
    check
done
((trace)) || exit 0

echo "== step 2: captures" | tee -a "$sum"
for split in 0 1; do
    for role in gate down; do
        for run in 32 64 128; do
            case $split$role in
                0gate) kernel=gemm_exp_iq4_xs ;;
                0down) kernel=gemm_exp_q4_k ;;
                1gate) kernel=gemm_exps_iq4_xs ;;
                1down) kernel=gemm_expi_q4_k ;;
            esac
            mark=$out/.mark
            touch "$mark"
            log=$out/trace-$kernel-run$run.log
            if ! MESA_VK_TRACE=rgp MESA_VK_TRACE_PER_SUBMIT=1 RADV_THREAD_TRACE_INSTRUCTION_TIMING=true \
                EXP_SPLIT=$split EXP_ONLY=$role EXP_RUN=$run EXP_REPS=1 run_test >"$log" 2>&1; then
                echo "$kernel run $run: the traced run failed (see ${log##*/})" | tee -a "$sum"
                check
                exit 1
            fi
            mapfile -t caps < <(find /tmp -maxdepth 1 -name '*.rgp' -newer "$mark" -printf '%T@ %p\n' 2>/dev/null | sort -n | cut -d' ' -f2-)
            if ((${#caps[@]} == 0)); then
                echo "$kernel run $run: no capture was written (this RADV build does not trace compute-only submissions this way)" | tee -a "$sum"
                check
                exit 1
            fi
            last=${caps[-1]}
            mv "$last" "$out/$kernel-run$run.rgp"
            ((${#caps[@]} > 1)) && rm -f "${caps[@]:0:${#caps[@]}-1}"
            echo "$kernel run $run: ${#caps[@]} captures, kept the last ($(du -h "$out/$kernel-run$run.rgp" | cut -f1))" | tee -a "$sum"
            check
        done
    done
done
rm -f "$out/.mark"
echo "done: $out" | tee -a "$sum"
