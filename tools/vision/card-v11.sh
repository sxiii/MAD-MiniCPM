#!/usr/bin/env bash
# TODO V11, card run: the tower's weights on the card as far as the free device heap allows.
#   1. `--test vit card_part`: a streamed tower with 0 / 212 / 512 MiB / all of its weights on the card —
#      the same bits, encode ms by the share kept
#   2. the server with `--mmproj` (default `--vision-reserve`) at 131072: what went on the card, the three
#      image requests of V8 (encode ms), then text (copy, long, reason, 5 seeds) for decode and prefill
#      with the heap that full, and the GTT use the runner records
#   3. the same images at 262144
# Needs: llama-swap down (`llm down`), VRAM holding only the desktop, the oracle images
# (`tools/vision/refs.sh`). Clock level high for 2 and 3.
set -euo pipefail
if [[ -z ${AMD_ENGINE_INHIBIT:-} ]] && command -v systemd-inhibit >/dev/null; then
    AMD_ENGINE_INHIBIT=1 exec systemd-inhibit --what=idle:sleep --who="${0##*/}" --why="GPU test" "$0" "$@"
fi
cd "$(dirname "$0")/../.."
gpu=/sys/class/drm/card1/device
used=$(($(<"$gpu/mem_info_vram_used") >> 20))
if systemctl --user is-active --quiet llama-swap.service; then
    echo "llama-swap is running: \`llm down\` first." >&2
    exit 1
fi
if ((used > 3072)); then
    echo "$used MiB of VRAM in use: a model is loaded. Run 'llm down' first." >&2
    exit 1
fi
D=$HOME/ai-models/qwen4/UD-IQ4_XS
export AMD_ENGINE_MODEL=${AMD_ENGINE_MODEL:-$D/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}
MMPROJ=$HOME/ai-models/UD-IQ4_XS/mmproj-BF16.gguf
unset PF_MAX_TOK PF_F16 PF_EXACT PF_ATTN_WMMA PF_MOE_MV
unset PF_DENSE_CORRECTION PF_EXPERT_CORRECTION PF_MTP_BATCH PF_INT2 PF_INT2_OFF
unset VIT_ATTN_KT VIT_ATTN_HEADS VIT_CASE
out=$PWD/bench/results/V11-$(date +%Y%m%d-%H%M%S)
mkdir "$out"
level_before=$(<"$gpu/power_dpm_force_performance_level")
{
    echo "vram used before: $used MiB"
    echo "power level: $level_before"
    git rev-parse HEAD
    git status --short
} > "$out/env.txt"
start=$(date +%s)
cargo test --offline --release -p engine --test vit --no-run
cargo build --offline --release -p server -p benchrun --bin amd-engine-server --bin bench-endpoint
server=target/release/amd-engine-server
runner=target/release/bench-endpoint
sha256sum "$server" "$runner" > "$out/binaries.sha256"

echo "== 1. part of the weights on the card"
cargo test --offline --release -p engine --test vit card_part -- --ignored --nocapture --test-threads=1 2>&1 | tee "$out/card_part.log"

if [[ $level_before != high ]]; then
    systemctl start amdgpu-perf-high.service
fi
restore_level() {
    if [[ $level_before != high ]]; then
        systemctl stop amdgpu-perf-high.service || true
    fi
}
cat "${AMD_ENGINE_MODEL%-00001-of-00002.gguf}-00002-of-00002.gguf" >/dev/null
port=${V11_PORT:-18090}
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
start_server() { # name, ctx
    "$server" --port "$port" --ctx "$2" --kv q8 --spec 2 --margins 0.5,1 --mmproj "$MMPROJ" > "$out/$1.server.log" 2>&1 &
    pid=$!
    for ((attempt = 0; attempt < 30; attempt++)); do
        kill -0 "$pid" || return 1
        if curl --fail --silent --max-time 1 "$url/v1/models" >/dev/null; then
            return
        fi
        sleep 1
    done
    echo "Server did not start. See $out/$1.server.log" >&2
    return 1
}
images() { # name
    local img
    for img in hd1920 wide1000 sq768; do
        python3 -I tools/vision/ask.py --url "$url" --model amd-engine --image "refs/vision/img/$img.png" --label "$1" \
            --follow-up "Which colour is the rectangle, and what does the text say?" | tee -a "$out/$1.images.jsonl"
    done
}
memory() { # name
    echo "$1: vram $(($(<"$gpu/mem_info_vram_used") >> 20)) MiB, gtt $(($(<"$gpu/mem_info_gtt_used") >> 20)) MiB" | tee -a "$out/memory.txt"
}

echo "== 2. the server at 131072"
memory "before"
start_server vision-131072 131072
images vision-131072
grep "vision tower" "$out/vision-131072.server.log"
memory "131072 loaded, after the images"
"$runner" --url "$url" --prompts copy,long,reason --expect-prompt-tokens 1328,20043,410 \
    --label "V11 text" --out "$out/text.jsonl" 2>&1 | tee "$out/text.runner.log"
memory "131072 after the text"
stop_server
sleep 4

echo "== 3. the server at 262144"
start_server vision-262144 262144
images vision-262144
grep "vision tower" "$out/vision-262144.server.log"
memory "262144 loaded, after the images"
stop_server

echo "Kernel amdgpu messages during the run:"
journalctl -k --since "@$start" --no-pager 2>/dev/null | grep -i amdgpu | tee "$out/kernel.log" || echo "none"
echo "Done in $(($(date +%s) - start)) s: $out"
