#!/usr/bin/env bash
# Phase 7 smoke: the MiniCPM server on the card — text chat first, then a canvas image through
# /v1/chat/completions. Run when the GPU is FREE (stop the qwen4 amd-engine-server first — the
# MiniCPM weights are 17.4 GiB and the qwen4 server holds ~96% of the VRAM).
#
#   ./scripts/serve-minicpm.sh             — build, start, smoke, stop
#   SERVE_KEEP=1 ./scripts/serve-minicpm.sh — leave the server up for manual curl
#   PORT=8091 ./scripts/serve-minicpm.sh  — another port
#   CTX=65536 ./scripts/serve-minicpm.sh  — a longer context (the load budget says what fits;
#                                           SRV_ARGS="--ctx N" works too and wins over CTX)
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

# extra server args, as in the bench script (e.g. SRV_ARGS="--round-log /tmp/rounds.jsonl")
SRV_ARGS=${SRV_ARGS:-}
CTX=${CTX:-4096}
# the control center: off by default (the script reads the server's output); SRV_ARGS="--hud" wins
HUD_FLAG=--no-hud
case " $SRV_ARGS " in *" --hud "*) HUD_FLAG=--hud ;; esac
# the context: the CTX env or 4096; a --ctx inside SRV_ARGS wins — the parser refuses duplicates,
# so the script's own --ctx steps aside when SRV_ARGS carries one
CTX_FLAG="--ctx $CTX"
case " $SRV_ARGS " in *" --ctx "*) CTX_FLAG="" ;; esac

# --preload: the 17.4 GiB load happens before the first request, so the smoke's first curl
# measures generation, not the load
"$BIN" --model "$MODEL" --mmproj "$MMPROJ" --drafter "$DRAFTER" \
    $CTX_FLAG --port "$PORT" $HUD_FLAG --preload $SRV_ARGS \
    >"$LOG" 2>&1 &
SRV=$!
if [ "${SERVE_KEEP:-0}" != "1" ]; then
    trap 'kill $SRV 2>/dev/null; wait $SRV 2>/dev/null' EXIT
fi

# wait for the listener and the model load. Fail fast on a bad boot: a load failure (a context
# the card does not hold, a missing file) leaves the server ALIVE but model-less — the listener
# stays up and retries per request — so the log is the only signal, and a dead process is caught
# by kill -0. Any "engine: ..." line that is not a "loaded in" line is a boot error.
for i in $(seq 1 900); do
    grep -q "MiniCPM model loaded" "$LOG" && break
    grep "^engine: " "$LOG" | grep -qv "loaded in" && { echo "the engine errored at boot:"; tail -8 "$LOG"; exit 1; }
    kill -0 $SRV 2>/dev/null || { echo "server died:"; tail -5 "$LOG"; exit 1; }
    sleep 1
done
grep -q "MiniCPM model loaded" "$LOG" || { echo "the model did not load in 900 s"; tail -5 "$LOG"; exit 1; }
grep "MiniCPM model loaded" "$LOG"

echo; echo "== /v1/models =="
curl -s "http://127.0.0.1:$PORT/v1/models" | python3 -m json.tool | head -8

# 'The capital of France is' is a completion trap for this model under its own chat template:
# the fp32 reference (oracle-verified) predicts 'The' by a 16-logit margin and continues
# 'The capital of France is **Paris**.' instead of answering — a raw-prompt quirk, NOT an engine
# bug (the template is fine: 'How are you?' and 'What is 2+2?' get clean answers; see
# crates/reference/tests/minicpm_template_probe.rs). The smoke asks 'What is 2+2?'; the model
# answers (no echo) — IQ4_XS may cut the final token ('2 + 2 =' vs the fp32 '2 + 2 = 4'), which
# is the near-tie flip §8 documents, not a stop-set bug (the canvas below runs to its budget).
echo; echo "== text chat (greedy; expect the model to answer, e.g. '2 + 2 = 4') =="
curl -s --max-time 300 "http://127.0.0.1:$PORT/v1/chat/completions" \
    -H 'content-type: application/json' \
    -d '{"messages": [{"role": "user", "content": "What is 2+2?"}], "max_tokens": 24, "temperature": 0}' \
    | python3 -m json.tool

echo; echo "== canvas image (greedy; a gradient will not get a sane answer — the pipeline must not fall over) =="
# the base64 of a 134 KB PNG is ~180 KB — over the shell's arg limit, so the JSON body is built
# in a file and handed to curl with --data @file
BODY=$DUMPS/vision/minicpm-smoke-body.json
python3 - "$IMG" "$BODY" <<'EOF'
import base64, json, sys
img, out = sys.argv[1], sys.argv[2]
b64 = base64.b64encode(open(img, "rb").read()).decode()
body = {
    "messages": [{"role": "user", "content": [
        {"type": "text", "text": "What do you see in this image?"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}},
    ]}],
    "max_tokens": 48,
    "temperature": 0,
}
open(out, "w").write(json.dumps(body))
print(f"wrote {out} ({len(json.dumps(body))} bytes)")
EOF
curl -s --max-time 600 "http://127.0.0.1:$PORT/v1/chat/completions" \
    -H 'content-type: application/json' \
    --data @"$BODY" \
    | python3 -m json.tool

echo; echo "== server log tail =="
tail -25 "$LOG"

if [ "${SERVE_KEEP:-0}" = "1" ]; then
    echo; echo "SERVE_KEEP: the server stays up on port $PORT (pid $SRV); stop it with: kill $SRV"
    wait $SRV
fi
