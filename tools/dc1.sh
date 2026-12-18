#!/usr/bin/env bash
# TODO DC1: deep context 128K–256K — prefill and decode for agent sessions.
#
# Host (in-process) runs export PF_F16=f16 (the served format), KV_Q8=1 (the Q8_0 cache, matching
# --kv q8) and PF_TRACE=1 (one line per prefill submission). The served server runs the 262144 route:
# ctx 262144 tiered, Q8_0 K/V, spec depth 2 with margins 0.5 / 1, prefill f16, MTP tail 0, draft
# shortlist 40,960 + ring 8,192. Served prefill chunks are 2,048 tokens where they fit in VRAM, else
# 1,024 (labelled in server-args.txt). Phases:
#   serve      drift probe `long` cold at the start, then `long250k` cold x2 (the marginal prefill
#              curve 0 -> 250K lives in the server's PF_TRACE lines)
#   prefill    prefill_profile at PF_CTX=262144 on long250k: per-kernel times at 102K / 110K / 164K /
#              205K / 246K, 3 adjacent chunks per depth, the sampled chunks' selections dumped, and a
#              recall chunk of the early text after each pass's walk
#   round      round_profile --ctx 262144 climbing 64K -> 246K without a reset, widths 2,3,4; then
#              ATTN_SCORE_WIN=1 at ~200K / ~246K; then KV_SLOTS=0 against KV_SLOTS=4096 at a fixed
#              KV_HOT=106496 (the slots otherwise change the ring)
#   driftend   drift probe `long` cold at the end (brackets the run against thermal / clock drift)
# Needs: llama-swap down (`llm down`), VRAM holding only the desktop. Pins the clock level to high for
# the run and puts it back to auto afterwards if it was auto before. PCIe link speed / width and the GTT
# counters are recorded beside the trace; `journalctl -k -o short-monotonic` closes the run.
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
# Every experimental prefill switch off by default; the served format and the Q8_0 cache on.
unset PF_EXACT PF_ATTN_WMMA PF_MOE_MV PF_DENSE_CORRECTION PF_EXPERT_CORRECTION PF_MTP_BATCH PF_INT2 PF_INT2_OFF
export PF_F16=f16 PF_TRACE=1 KV_Q8=1 PF_MAX_TOK=${DC1_PF_MAX:-2048}
start=$(date +%s)
out=bench/results/DC-$(date +%Y%m%d-%H%M%S)
mkdir "$out"
echo "Writing results to $out (desktop VRAM $vram_mib MiB, level $level_before before)"

cargo build --offline --release -p server -p benchrun --bin amd-engine-server --bin bench-endpoint
cargo build --offline --release -p engine --example round_profile
target=${CARGO_TARGET_DIR:-target}
server=$target/release/amd-engine-server
runner=$target/release/bench-endpoint
rp=$target/release/examples/round_profile
sha256sum "$server" "$runner" "$rp" > "$out/binaries.sha256"
echo "Warming the PLE shard in the host file cache"
cat "${AMD_ENGINE_MODEL%-00001-of-00002.gguf}-00002-of-00002.gguf" >/dev/null

declare -A tokens=([reason]=407 [copy]=1307 [long]=19505 [long80k]=65291 [long128k]=127998 [long250k]=249978
    [copy-manifesto]=1328 [reason-tanks]=410 [long-rfc9110]=20043 [long80k-kv]=65288
    [qwen-toolcall]=10534 [qwen-patch]=12549 [qwen-memory]=8405)
counts() {
    local p list=()
    IFS=, read -ra ps <<<"$1"
    for p in "${ps[@]}"; do list+=("${tokens[$p]}"); done
    (IFS=,; echo "${list[*]}")
}

port=${DC1_PORT:-18090}
url=http://127.0.0.1:$port
pid=
served_chunk=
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

# The served server of the 262144 route, with PF_TRACE on. Tries PF_MAX_TOK=2048 and falls back to
# 1,024 when the larger prefill scratch does not fit beside the desktop; the value that came up is
# labelled in server-args.txt.
start_served() {
    local name=$1 pmt ok attempt
    shift
    if curl --silent --max-time 1 "$url/v1/models" >/dev/null; then
        echo "$url is already in use" >&2
        return 1
    fi
    for pmt in ${DC1_PF_MAX:-2048} 1024; do
        PF_MAX_TOK=$pmt PF_TRACE=1 "$server" \
            --port "$port" --ctx 262144 --kv q8 --spec 2 --margins 0.5,1 \
            --prefill f16 --round-log "$out/$name.rounds.jsonl" \
            ${DC1_SERVER_ARGS:-} "$@" > "$out/$name.server.log" 2>&1 &
        pid=$!
        ok=0
        for ((attempt = 0; attempt < 60; attempt++)); do
            if ! kill -0 "$pid" 2>/dev/null; then ok=-1; break; fi
            if curl --fail --silent --max-time 1 "$url/v1/models" >/dev/null; then ok=1; break; fi
            sleep 1
        done
        if ((ok == 1)); then
            served_chunk=$pmt
            echo "served prefill chunk PF_MAX_TOK=$pmt" | tee -a "$out/server-args.txt"
            return 0
        fi
        stop_server
        sleep 4
    done
    echo "Server did not start. See $out/$name.server.log" >&2
    return 1
}

bench() {
    local name=$1 prompts=$2
    shift 2
    "$runner" --url "$url" --prompts "$prompts" --expect-prompt-tokens "$(counts "$prompts")" \
        --label "DC1 $name" --out "$out/$name.jsonl" "$@" 2>&1 | tee "$out/$name.runner.log"
}

{
    echo "DC1 hardware | $(date -u +%FT%TZ) | card $gpu"
    echo "PCIe link speed: $(<"$gpu/current_link_speed")"
    echo "PCIe link width: $(<"$gpu/current_link_width")"
    echo "GTT total: $(<"$gpu/mem_info_gtt_total") bytes"
    echo "GTT used before: $(<"$gpu/mem_info_gtt_used") bytes"
    echo "VRAM used before: $(<"$gpu/mem_info_vram_used") bytes ($vram_mib MiB)"
    echo "perf level before: $level_before"
} | tee "$out/hardware.txt"

# --- serve: drift probe + the marginal prefill curve through the endpoint -------------------------
start_served serve
bench drift-start long --seeds 3
bench serve-long250k long250k --seeds 2
stop_server
sleep 4

# --- prefill: per-kernel times across the depth, on the served format and the Q8_0 cache ----------
PF_CTX=262144 PF_N=1024 PF_ADJ=3 PF_SAMPLE_AT=102000,110000,164000,205000,246000 \
PF_PROMPT=bench/workloads/long250k.txt PF_OUT="$out/prefill-profile.jsonl" \
    cargo test -p engine --release --test prefill prefill_profile -- --ignored --nocapture \
    2>&1 | tee "$out/prefill-profile.runner.log"

# --- round: the decode round climbing the depth, no reset and no re-prefill between depths --------
"$rp" --ctx 262144 --depths 65536,98304,131072,163840,200000,246000 \
    --widths 2,3,4 --rounds 48 --reps 24 --prompt long250k \
    --out "$out/round.jsonl" 2>&1 | tee "$out/round.runner.log"

ATTN_SCORE_WIN=1 "$rp" --ctx 262144 --depths 200000,246000 \
    --widths 2,3,4 --rounds 48 --reps 24 --prompt long250k \
    --out "$out/round-scorewin.jsonl" 2>&1 | tee "$out/round-scorewin.runner.log"

KV_SLOTS=0 KV_HOT=106496 "$rp" --ctx 262144 --depths 131072,200000,246000 \
    --widths 2,3,4 --rounds 48 --reps 24 --prompt long250k \
    --out "$out/round-slots0.jsonl" 2>&1 | tee "$out/round-slots0.runner.log"

KV_SLOTS=4096 KV_HOT=106496 "$rp" --ctx 262144 --depths 131072,200000,246000 \
    --widths 2,3,4 --rounds 48 --reps 24 --prompt long250k \
    --out "$out/round-slots4096.jsonl" 2>&1 | tee "$out/round-slots4096.runner.log"

# --- driftend: the same `long` probe once the heavy work is behind us -----------------------------
start_served drift-end
bench drift-end long --seeds 3
stop_server

{
    echo "--- after the run ---"
    echo "GTT used after: $(<"$gpu/mem_info_gtt_used") bytes"
    echo "VRAM used after: $(<"$gpu/mem_info_vram_used") bytes"
    echo "served prefill chunk: PF_MAX_TOK=${served_chunk:-unknown}"
} | tee -a "$out/hardware.txt"

echo "Kernel amdgpu messages during the run:"
journalctl -k --since "@$start" -o short-monotonic --no-pager 2>/dev/null | grep -i amdgpu | tee "$out/kernel.log" || echo "none"
echo "Done in $(($(date +%s) - start)) s: $out"