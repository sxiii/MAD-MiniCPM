#!/usr/bin/env bash
# Phase 7 smoke: the MiniCPM server on the card — text chat first, then a canvas image through
# /v1/chat/completions. Run when the GPU is FREE (stop the qwen4 amd-engine-server first — the
# MiniCPM weights are 17.4 GiB and the qwen4 server holds ~96% of the VRAM).
#
#   ./scripts/serve-minicpm.sh             — build, start, smoke, stop
#   SERVE_KEEP=1 ./scripts/serve-minicpm.sh — leave the server up for manual curl
#   PORT=8091 ./scripts/serve-minicpm.sh  — another port
#
# The server log lives in ~/dumps/logs/minicpm-serve-<ts>.log (the model load line and the
# per-request stats are there). Everything is tee'd; Ctrl-C stops the server.
set -u
cd "$(dirname "$0")/.."

REPO=$PWD
MODEL=$REPO/MiniCPM-V-4_7-35B-A3B-IQ4_XS.gguf
DRAFTER=$REPO/dspark-MiniCPM-V-4_7-35B-A3B-Q8_0.gguf
MMPROJ=$REPO/mmproj-model-f16.gguf
PORT=${PORT:-8090}
DUMPS=$HOME/dumps
mkdir -p "$DUMPS/logs" "$DUMPS/vision"
LOG=$DUMPS/logs/minicpm-serve-$(date +%Y%m%d-%H%M%S).log
echo "log: $LOG"

cargo build --release -p server || exit 1
BIN=$REPO/target/release/amd-engine-server

# a 224² gradient test image (no PIL needed): the canvas upscales it to the 448² overview
IMG=$DUMPS/vision/minicpm-smoke.png
python3 - "$IMG" <<'EOF'
import struct, sys, zlib
w = h = 224
rows = []
for y in range(h):
    row = b"\x00"
    for x in range(w):
        r = x * 255 // (w - 1)
        g = y * 255 // (h - 1)
        b = (x + y) * 255 // (w + h - 2)
        if w // 3 < x < w // 2 and h // 3 < y < h // 2:
            r, g, b = 220, 30, 30  # a red square to look at
        row += bytes((r, g, b))
    rows.append(row)
def chunk(t, d):
    return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
png = b"\x89PNG\r\n\x1a\n"
png += chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
png += chunk(b"IDAT", zlib.compress(b"".join(rows)))
png += chunk(b"IEND", b"")
open(sys.argv[1], "wb").write(png)
print(f"wrote {sys.argv[1]} ({len(png)} bytes)")
EOF

# --preload: the 17.4 GiB load happens before the first request, so the smoke's first curl
# measures generation, not the load
"$BIN" --model "$MODEL" --mmproj "$MMPROJ" --drafter "$DRAFTER" \
    --ctx 4096 --port "$PORT" --no-hud --preload \
    >"$LOG" 2>&1 &
SRV=$!
if [ "${SERVE_KEEP:-0}" != "1" ]; then
    trap 'kill $SRV 2>/dev/null; wait $SRV 2>/dev/null' EXIT
fi

# wait for the listener and the model load (the load is minutes: 17.4 GiB over PCIe)
for i in $(seq 1 900); do
    grep -q "MiniCPM model loaded" "$LOG" && break
    grep -q "amd-engine-server:" "$LOG" && ! grep -q "listening on" "$LOG" && { echo "server died:"; tail -5 "$LOG"; exit 1; }
    sleep 1
done
grep -q "MiniCPM model loaded" "$LOG" || { echo "the model did not load in 900 s"; tail -5 "$LOG"; exit 1; }
grep "MiniCPM model loaded" "$LOG"

echo; echo "== /v1/models =="
curl -s "http://127.0.0.1:$PORT/v1/models" | python3 -m json.tool | head -8

echo; echo "== text chat (greedy, expect ' Paris') =="
curl -s --max-time 300 "http://127.0.0.1:$PORT/v1/chat/completions" \
    -H 'content-type: application/json' \
    -d '{"messages": [{"role": "user", "content": "The capital of France is"}], "max_tokens": 24, "temperature": 0}' \
    | python3 -m json.tool

echo; echo "== canvas image (greedy; a gradient will not get a sane answer — the pipeline must not fall over) =="
B64=$(base64 -w0 "$IMG")
curl -s --max-time 600 "http://127.0.0.1:$PORT/v1/chat/completions" \
    -H 'content-type: application/json' \
    -d "{\"messages\": [{\"role\": \"user\", \"content\": [{\"type\": \"text\", \"text\": \"What do you see in this image?\"}, {\"type\": \"image_url\", \"image_url\": {\"url\": \"data:image/png;base64,$B64\"}}]}], \"max_tokens\": 48, \"temperature\": 0}" \
    | python3 -m json.tool

echo; echo "== server log tail =="
tail -25 "$LOG"

if [ "${SERVE_KEEP:-0}" = "1" ]; then
    echo; echo "SERVE_KEEP: the server stays up on port $PORT (pid $SRV); stop it with: kill $SRV"
    wait $SRV
fi