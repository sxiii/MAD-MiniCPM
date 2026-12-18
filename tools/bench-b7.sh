#!/usr/bin/env bash
# TODO B7: the frozen endpoint baseline of the current build (bench/PROTOCOL.md).
#
# One fresh server per configuration (131072 ctx, Q8_0 K/V), seeds 1-5, 512 tokens, temp 1.0:
#   serve    depth 2 + margins 0.5 / 1 (the serving config, with --round-log): every B3 workload,
#            then the two-turn mode on reason and qwen-toolcall (turn 1 ends by itself, turn 2 warm)
#   spec0    no speculation: copy, long, reason, long80k (old 5.8: plain decode against the roof)
#   spec1    depth 1; spec2  depth 2 without margins; spec3  depth 3: copy, long, reason.
#            Every config logs its rounds (--round-log): the B7 spec runs of 2026-12-10 left none,
#            which is why S5's gate could not be tuned from disk afterwards.
# B7_SERVER_ARGS="--mmproj FILE" adds flags to every server (TODO V8: the protocol with the tower loaded).
# Needs: llama-swap down (`llm down`), VRAM holding only the desktop. Pins the clock level to high
# for the run and puts it back to auto afterwards if it was auto before.
set -euo pipefail
# The idle daemon may suspend the machine after 30 idle minutes: hold an idle and sleep inhibitor for the run.
if [[ -z ${AMD_ENGINE_INHIBIT:-} ]] && command -v systemd-inhibit >/dev/null; then
    AMD_ENGINE_INHIBIT=1 exec systemd-inhibit --what=idle:sleep --who="${0##*/}" --why="GPU benchmark" "$0" "$@"
fi
cd "$(dirname "$0")/.."

gpu=/sys/class/drm/card1/device
vram_mib=$(($(<"$gpu/mem_info_vram_used") / 1048576))
if systemctl --user is-active --quiet llama-swap.service; then
    echo "llama-swap is running: \`llm down\` first." >&2
    exit 1
fi
if ((vram_mib > 3072)); then
    echo "VRAM holds $vram_mib MiB: more than the desktop. Free the card first." >&2
    exit 1
fi
level_before=$(<"$gpu/power_dpm_force_performance_level")
if [[ $level_before != high ]]; then
    systemctl start amdgpu-perf-high.service
fi
restore_level() {
    if [[ $level_before != high ]]; then
        systemctl stop amdgpu-perf-high.service || true
    fi
}

export AMD_ENGINE_MODEL=${AMD_ENGINE_MODEL:-$HOME/ai-models/qwen4/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}
unset PF_MAX_TOK PF_F16 PF_EXACT PF_ATTN_WMMA PF_MOE_MV
unset PF_DENSE_CORRECTION PF_EXPERT_CORRECTION PF_MTP_BATCH PF_INT2 PF_INT2_OFF
out=bench/results/B7-$(date +%Y%m%d-%H%M%S)
mkdir "$out"
echo "Writing results to $out (desktop VRAM $vram_mib MiB, level $level_before before)"
echo "extra server flags: ${B7_SERVER_ARGS:-none}" | tee "$out/server-args.txt"
start=$(date +%s)

cargo build --offline --release -p server -p benchrun --bin amd-engine-server --bin bench-endpoint
target=${CARGO_TARGET_DIR:-target}
server=$target/release/amd-engine-server
runner=$target/release/bench-endpoint
sha256sum "$server" "$runner" > "$out/binaries.sha256"
echo "Warming the PLE shard in the host file cache"
cat "${AMD_ENGINE_MODEL%-00001-of-00002.gguf}-00002-of-00002.gguf" >/dev/null

declare -A tokens=([reason]=407 [copy]=1307 [long]=19505 [long80k]=65291 [long128k]=127998
    [copy-manifesto]=1328 [reason-tanks]=410 [long-rfc9110]=20043 [long80k-kv]=65288
    [qwen-toolcall]=10534 [qwen-patch]=12549 [qwen-memory]=8405)
counts() {
    local p list=()
    IFS=, read -ra ps <<<"$1"
    for p in "${ps[@]}"; do list+=("${tokens[$p]}"); done
    (IFS=,; echo "${list[*]}")
}

port=${B7_PORT:-18090}
url=http://127.0.0.1:$port
pid=
stop_server() {
    if [[ -n $pid ]]; then
        kill "$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
        pid=
    fi
}
trap 'stop_server; restore_level' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

start_server() {
    local name=$1
    shift
    if curl --silent --max-time 1 "$url/v1/models" >/dev/null; then
        echo "$url is already in use" >&2
        return 1
    fi
    # shellcheck disable=SC2086  # B7_SERVER_ARGS: extra flags for every server, split on spaces
    "$server" --port "$port" --ctx 131072 --kv q8 ${B7_SERVER_ARGS:-} "$@" > "$out/$name.server.log" 2>&1 &
    pid=$!
    for ((attempt = 0; attempt < 30; attempt++)); do
        kill -0 "$pid"
        if curl --fail --silent --max-time 1 "$url/v1/models" >/dev/null; then
            return
        fi
        sleep 1
    done
    echo "Server did not start. See $out/$name.server.log" >&2
    return 1
}

bench() {
    local name=$1 prompts=$2
    shift 2
    "$runner" --url "$url" --prompts "$prompts" --expect-prompt-tokens "$(counts "$prompts")" \
        --label "B7 $name" --out "$out/$name.jsonl" "$@" 2>&1 | tee "$out/$name.runner.log"
}

config() {
    local name=$1 prompts=$2
    shift 2
    start_server "$name" "$@"
    bench "$name" "$prompts"
    stop_server
    sleep 4
}

start_server serve --spec 2 --margins 0.5,1 --round-log "$out/serve.rounds.jsonl"
bench serve copy,long,reason,long80k,long128k,qwen-toolcall,qwen-patch,qwen-memory
bench serve-twoturn reason,qwen-toolcall --two-turn --n1 8192 \
    --tool-result bench/workloads/qwen-toolcall.result.txt
stop_server
sleep 4

config spec0 copy,long,reason,long80k --spec 0 --round-log "$out/spec0.rounds.jsonl"
config spec1 copy,long,reason --spec 1 --round-log "$out/spec1.rounds.jsonl"
config spec2 copy,long,reason --spec 2 --no-margins --round-log "$out/spec2.rounds.jsonl"
config spec3 copy,long,reason --spec 3 --round-log "$out/spec3.rounds.jsonl"

echo "Kernel amdgpu messages during the run:"
journalctl -k --since "@$start" --no-pager 2>/dev/null | grep -i amdgpu | tee "$out/kernel.log" || echo "none"
echo "Done in $(($(date +%s) - start)) s: $out"
