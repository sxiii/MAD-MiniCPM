#!/usr/bin/env bash
set -Eeuo pipefail

# ── Paths ────────────────────────────────────────────────
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"

MODEL_DIR="${HOME}/ai-models/Qwen4-35B-A3B-OBLITERATED/UD-IQ4_XS"
MODEL_NAME="Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS"

MODEL="${MODEL_DIR}/${MODEL_NAME}-00001-of-00002.gguf"
SHARD2="${HOME}/ai-models/qwen4/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"
ln -sfn "$SHARD2" "$MODEL_DIR/Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS-00002-of-00002.gguf"

ENGINE="${REPO_ROOT}/target/release/amd-engine-server"

# ── Configuration ────────────────────────────────────────
PORT="${PORT:-18090}"
CTX="${CTX:-65536}"
KV="${KV:-q8}"
SPEC="${SPEC:-2}"
MARGINS="${MARGINS:-0.5,1}"

# ── Validation ───────────────────────────────────────────
if [[ ! -x "$ENGINE" ]]; then
    echo "ERROR: Engine binary not found:"
    echo "  $ENGINE"
    echo "Build it first with cargo."
    exit 1
fi

if [[ ! -f "$MODEL" ]]; then
    echo "ERROR: Model shard 1 not found:"
    echo "  $MODEL"
    exit 1
fi

if [[ ! -f "$SHARD2" ]]; then
    echo "ERROR: Model shard 2 not found:"
    echo "  $SHARD2"
    exit 1
fi

# ── Environment ──────────────────────────────────────────
export AMD_ENGINE_MODEL="$MODEL"

echo "================================================"
echo " MAD Engine / $MODEL"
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

# ── Launch ───────────────────────────────────────────────
exec "$ENGINE" \
    --host "0.0.0.0" \
    --port "$PORT" \
    --ctx "$CTX" \
    --kv "$KV" \
    --spec "$SPEC" \
    --margins "$MARGINS"
