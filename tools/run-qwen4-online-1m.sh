#!/bin/sh
# works from anywhere: the repo root is one level up from tools/
set -Eeuo pipefail

# ── Paths ────────────────────────────────────────────────
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
MODEL_DIR="${HOME}/ai-models/qwen4/UD-IQ4_XS/"
MODEL_NAME="Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"

cd "$(dirname "$0")/.." || exit 1

export AMD_ENGINE_MODEL=$HOME/ai-models/qwen4/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf

# ── Configuration ────────────────────────────────────────
PORT="${PORT:-18090}"
# the accepted --ctx values are 16384 / 32768 / 65536 / 131072 / 262144 / 307200 / 524288 / 1048576
CTX="${CTX:-1048576}"
KV="${KV:-q8}"
SPEC="${SPEC:-2}"
MARGINS="${MARGINS:-0.5,1}"
ENGINE="${REPO_ROOT}/target/release/amd-engine-server"

echo "================================================"
echo " MAD Engine / Heretic v2"
echo "================================================"
echo "Model:       $MODEL_NAME"
echo "Backend:     Vulkan"
echo "GPU:         Radeon RX 7900 XTX"
echo "Context:     $CTX"
echo "KV cache:    $KV"
echo "Speculative: $SPEC"
echo "Margins:     $MARGINS"
echo "Port:        $PORT"
echo "================================================"
echo

exec "$ENGINE" \
    --host "0.0.0.0" \
    --port "$PORT" \
    --ctx "$CTX" \
    --kv "$KV" \
    --spec "$SPEC" \
    --margins "$MARGINS"
