#!/usr/bin/env bash
# TODO V8, card run: image input through the endpoint, and text speed with the vision tower loaded.
#   1. text A/B at 131072 Q8_0, serving config, bench/PROTOCOL.md workloads copy, long, reason (5 seeds):
#      server without --mmproj, with --mmproj, without again (the drift between the two plain runs is the
#      yardstick for the difference)
#   2. image requests on the --mmproj server: three test images, each asked twice and followed up
#      (encode time, prefill of the image cells, what the second request reuses), answers kept
#   3. the same at 262144 (the served route: the tower's scratch must fit the prefill scratch)
#   4. the llama.cpp reference build with the route's flags (CPU projector) on the same requests
# Needs: llama-swap down (`llm down`), VRAM holding only the desktop, the oracle images
# (`tools/vision/refs.sh`). Pins the clock level to high like tools/bench-b7.sh.
set -euo pipefail
if [[ -z ${AMD_ENGINE_INHIBIT:-} ]] && command -v systemd-inhibit >/dev/null; then
    AMD_ENGINE_INHIBIT=1 exec systemd-inhibit --what=idle:sleep --who="${0##*/}" --why="GPU benchmark" "$0" "$@"
fi
cd "$(dirname "$0")/../.."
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
D=$HOME/ai-models/qwen4/UD-IQ4_XS
export AMD_ENGINE_MODEL=${AMD_ENGINE_MODEL:-$D/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}
MMPROJ=$HOME/ai-models/UD-IQ4_XS/mmproj-BF16.gguf
unset PF_MAX_TOK PF_F16 PF_EXACT PF_ATTN_WMMA PF_MOE_MV
unset PF_DENSE_CORRECTION PF_EXPERT_CORRECTION PF_MTP_BATCH PF_INT2 PF_INT2_OFF
out=bench/results/V8-$(date +%Y%m%d-%H%M%S)
mkdir "$out"
echo "Writing results to $out (desktop VRAM $vram_mib MiB, level $level_before before)"
start=$(date +%s)
cargo build --offline --release -p server -p benchrun --bin amd-engine-server --bin bench-endpoint
server=target/release/amd-engine-server
runner=target/release/bench-endpoint
sha256sum "$server" "$runner" > "$out/binaries.sha256"
cat "${AMD_ENGINE_MODEL%-00001-of-00002.gguf}-00002-of-00002.gguf" >/dev/null

port=${V8_PORT:-18090}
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
wait_up() { # log file, seconds
    for ((attempt = 0; attempt < $2; attempt++)); do
        kill -0 "$pid"
        if curl --fail --silent --max-time 1 "$url/v1/models" >/dev/null; then
            return
        fi
        sleep 1
    done
    echo "Server did not start. See $1" >&2
    return 1
}
start_server() { # name, ctx, args
    local name=$1 ctx=$2
    shift 2
    "$server" --port "$port" --ctx "$ctx" --kv q8 --spec 2 --margins 0.5,1 "$@" > "$out/$name.server.log" 2>&1 &
    pid=$!
    wait_up "$out/$name.server.log" 30
}
text() { # name
    "$runner" --url "$url" --prompts copy,long,reason --expect-prompt-tokens 1328,20043,410 \
        --label "V8 $1" --out "$out/$1.jsonl" 2>&1 | tee "$out/$1.runner.log"
}
images() { # name, model
    local img
    for img in hd1920 wide1000 sq768; do
        python3 -I tools/vision/ask.py --url "$url" --model "$2" --image "refs/vision/img/$img.png" --label "$1" \
            --follow-up "Which colour is the rectangle, and what does the text say?" | tee -a "$out/$1.images.jsonl" || true
    done
}

echo "== 1. text, without / with / without --mmproj"
start_server text-plain-1 131072
text text-plain-1
stop_server; sleep 4
start_server vision 131072 --mmproj "$MMPROJ"
text text-vision
echo "== 2. images at 131072"
images vision amd-engine
stop_server; sleep 4
start_server text-plain-2 131072
text text-plain-2
stop_server; sleep 4

echo "== 3. images at 262144"
if start_server vision-262144 262144 --mmproj "$MMPROJ"; then
    images vision-262144 amd-engine || true
else
    echo "the 262144 server did not load: see $out/vision-262144.server.log"
fi
stop_server; sleep 4

echo "== 4. llama.cpp reference build, the route's flags"
GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1 "$HOME/llama.cpp-qwen4/build/bin/llama-server" \
    -m "$AMD_ENGINE_MODEL" --alias qwen4-35b \
    --mmproj "$MMPROJ" --no-mmproj-offload --image-min-tokens 1024 --image-max-tokens 1024 \
    --device Vulkan0 -fa on --load-mode mmap --lazy-mode on --moe-cache-mib 1024 -fitt 256 \
    -c 131072 -np 1 -ctk q8_0 -ctv q8_0 -b 2048 -ub 512 --ctx-checkpoints 32 -cms 4096 \
    --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-p-min 0 -ctkd q8_0 -ctvd q8_0 --spec-draft-n-ubatch 128 \
    --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 --presence-penalty 0 --repeat-penalty 1.0 -n 32768 \
    --jinja --host 127.0.0.1 --port "$port" > "$out/llama.server.log" 2>&1 &
pid=$!
if wait_up "$out/llama.server.log" 180; then
    images llama qwen4-35b || true
fi
stop_server

echo "Kernel amdgpu messages during the run:"
journalctl -k --since "@$start" --no-pager 2>/dev/null | grep -i amdgpu | tee "$out/kernel.log" || echo "none"
echo "Done in $(($(date +%s) - start)) s: $out"
