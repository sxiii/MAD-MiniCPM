#!/usr/bin/env bash
# TODO V11, card run: where the GTT use with weights on the card comes from. Two servers at 131072 with
# `--mmproj`, one streaming everything (`--vision-reserve 1048576`), one with the default reserve; for each
# the kernel's VRAM and GTT counters after start, after a text request (the model loads), after an image
# request, and after the same text request again with its decode rate.
# Needs: llama-swap down (`llm down`), VRAM holding only the desktop, the oracle images.
set -euo pipefail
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
out=$PWD/bench/results/V11-gtt-$(date +%Y%m%d-%H%M%S)
mkdir "$out"
start=$(date +%s)
server=target/release/amd-engine-server
sha256sum "$server" > "$out/binaries.sha256"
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
trap 'stop_server' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
memory() {
    echo "$1: vram $(($(<"$gpu/mem_info_vram_used") >> 20)) MiB (visible $(($(<"$gpu/mem_info_vis_vram_used") >> 20))), gtt $(($(<"$gpu/mem_info_gtt_used") >> 20)) MiB" | tee -a "$out/memory.txt"
}
text() {
    curl --fail --silent --max-time 120 "$url/v1/chat/completions" -H 'content-type: application/json' \
        -d '{"model":"amd-engine","messages":[{"role":"user","content":"Count from 1 to 60, numbers only."}],"max_tokens":200,"temperature":0,"seed":1,"chat_template_kwargs":{"enable_thinking":false}}' \
        | python3 -I -c 'import json,sys; t=json.load(sys.stdin)["timings"]; print("  text: %d tokens at %.1f tok/s" % (t["predicted_n"], t["predicted_per_second"]))' | tee -a "$out/memory.txt"
}
for reserve in 1048576 256; do
    memory "reserve $reserve, before"
    "$server" --port "$port" --ctx 131072 --kv q8 --spec 2 --margins 0.5,1 --mmproj "$MMPROJ" \
        --vision-reserve "$reserve" > "$out/reserve-$reserve.server.log" 2>&1 &
    pid=$!
    for ((attempt = 0; attempt < 30; attempt++)); do
        kill -0 "$pid"
        if curl --fail --silent --max-time 1 "$url/v1/models" >/dev/null; then
            break
        fi
        sleep 1
    done
    memory "reserve $reserve, started"
    text
    memory "reserve $reserve, after text (model loaded)"
    python3 -I tools/vision/ask.py --url "$url" --image refs/vision/img/hd1920.png --repeat 1 --label "reserve $reserve" >> "$out/images.jsonl"
    memory "reserve $reserve, after an image"
    text
    memory "reserve $reserve, after text again"
    grep "vision tower" "$out/reserve-$reserve.server.log" | tee -a "$out/memory.txt"
    stop_server
    sleep 4
done
echo "Kernel amdgpu messages during the run:"
journalctl -k --since "@$start" --no-pager 2>/dev/null | grep -i amdgpu | tee "$out/kernel.log" || echo "none"
echo "Done in $(($(date +%s) - start)) s: $out"
