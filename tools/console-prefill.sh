#!/usr/bin/env bash
# TODO X1: prefill chunks of 1,536 and 2,048 tokens against 1,024, from a text console.
# (The 2,048-token experiment of 2026-12-07 ended in a compute-ring timeout next to the desktop; that run
# used a split-heap allocation that is gone, but the cause is not proven, so this stays off the desktop.)
#
#   log out of the compositor, Ctrl+Alt+F3, log in, `llm down`, then:   ~/AMD-Engine/tools/console-prefill.sh
#   sizes other than "1536 2048":                                  console-prefill.sh 1536 1792
#   --desktop: run next to the desktop on purpose (a reset closes the compositor and everything in it).
#
# Per size (1,024 first as the control): a fresh server (131072 ctx, Q8_0 K/V, depth 2 + margins), five
# cold `long` requests through bench-endpoint (TTFT, prompt and decode tok/s, acceptance, VRAM / GTT in
# the JSONL). A size whose scratch does not fit is skipped. For every fitting size above 1,024: the F16
# logits gate with chunks of that size, the MTP draft gate, the padding gate, and the engine dump for
# q91b (label epf-pf<size>; compare with `target/release/examples/q91b --pairs lvk:lcpu,lvk:epf-pf<size>`).
# Stops at the first kernel amdgpu message. Results: bench/results/console-prefill-<stamp>/.
set -uo pipefail
compositors='Hyprland|sway|kwin_wayland|gnome-shell|niri|river|labwc|weston'
# The idle daemon may suspend the machine after 30 idle minutes: hold an idle and sleep inhibitor for the run.
if [[ -z ${AMD_ENGINE_INHIBIT:-} ]] && command -v systemd-inhibit >/dev/null; then
    AMD_ENGINE_INHIBIT=1 exec systemd-inhibit --what=idle:sleep --who="${0##*/}" --why="GPU benchmark" "$0" "$@"
fi
cd "$(dirname "$0")/.."
desktop=0
if [[ ${1:-} == --desktop ]]; then
    desktop=1
    shift
fi
sizes=${*:-1536 2048}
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
unset PF_F16 PF_EXACT PF_ATTN_WMMA PF_MOE_MV PF_DENSE_CORRECTION PF_EXPERT_CORRECTION PF_MTP_BATCH
unset PF_INT2 PF_INT2_OFF KV_Q8 PF_MAX_TOK
out=bench/results/console-prefill-$(date +%Y%m%d-%H%M%S)
mkdir -p "$out"
sum=$out/summary.txt
start=$(date +%s)
echo "Building (no GPU work) ..."
cargo build --offline --release -p server --bin amd-engine-server || exit 1
cargo build --offline --release -p benchrun --bin bench-endpoint || exit 1
cargo test --offline --release -p engine --test prefill --no-run || exit 1
git rev-parse HEAD >"$out/commit"
git status --short >"$out/dirty.txt"

level_before=$(<"$gpu/power_dpm_force_performance_level")
[[ $level_before != high ]] && systemctl start amdgpu-perf-high.service
port=18090
url=http://127.0.0.1:$port
pid=
stop_server() {
    if [[ -n $pid ]]; then
        kill "$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
        pid=
    fi
}
cleanup() {
    stop_server
    [[ $level_before != high ]] && systemctl stop amdgpu-perf-high.service
}
trap cleanup EXIT
check() {
    if journalctl -k --since "@$start" --no-pager 2>/dev/null | grep -i amdgpu >"$out/kernel.log"; then
        echo "kernel amdgpu messages: stop (see kernel.log). Reboot before the next GPU run." | tee -a "$sum"
        exit 1
    fi
    sleep 4
}
cat "$HOME/ai-models/qwen4/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf" >/dev/null

fits=()
for size in 1024 $sizes; do
    PF_MAX_TOK=$size target/release/amd-engine-server --port "$port" --ctx 131072 --kv q8 --spec 2 \
        --margins 0.5,1 >"$out/pf$size.server.log" 2>&1 &
    pid=$!
    for ((i = 0; i < 30; i++)); do
        curl --fail --silent --max-time 1 "$url/v1/models" >/dev/null && break
        sleep 1
    done
    if target/release/bench-endpoint --url "$url" --prompts long --expect-prompt-tokens 19505 \
        --label "X1 pf$size" --out "$out/pf$size.jsonl" >"$out/pf$size.runner.log" 2>&1; then
        fits+=("$size")
        echo "$(date +%T) pf$size: $(grep -E 'long' "$out/pf$size.runner.log" | tail -1 | cut -c1-200)" | tee -a "$sum"
    else
        echo "$(date +%T) pf$size: no result (does not fit, or failed): $(grep -iE 'cannot load|OutOfBudget|error' \
            "$out/pf$size.server.log" "$out/pf$size.runner.log" | head -1 | cut -c1-200)" | tee -a "$sum"
    fi
    stop_server
    check
done

gate() {
    local name=$1 test=$2
    shift 2
    env "$@" cargo test --offline --release -p engine --test prefill "$test" -- --ignored --exact --nocapture \
        >"$out/$name.log" 2>&1
    echo "$(date +%T) $name rc=$? | $(grep -E 'scored positions|drafts after|compared|written as' "$out/$name.log" |
        tr '\n' ' ' | cut -c1-300)" | tee -a "$sum"
    check
}
for size in "${fits[@]}"; do
    ((size > 1024)) || continue
    gate "pf$size-prefill_vs_steps" prefill_vs_steps PF_MAX_TOK="$size" PF_CHUNK="$size" PF_PROMPT=$((2 * size + 64))
    gate "pf$size-prefill_mtp" prefill_mtp PF_MAX_TOK="$size"
    gate "pf$size-prefill_pad" prefill_pad PF_MAX_TOK="$size"
    gate "pf$size-q91b" vs_llama_dump PF_MAX_TOK="$size" KV_Q8=1 Q91B_ENGINE_LABEL="epf-pf$size" \
        Q91B_SETS=text-deep,code-deep,agent-deep,long-20k
done
echo "done in $(($(date +%s) - start)) s, kernel amdgpu messages: none; sizes that ran: ${fits[*]}" | tee -a "$sum"
