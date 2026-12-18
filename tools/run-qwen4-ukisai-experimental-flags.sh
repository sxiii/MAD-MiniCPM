#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname -- "$SCRIPT_DIR")"

MODEL_DIR="${HOME}/ai-models/qwen4"
MODEL_NAME="Swift-Qwen4-35B-A3B-IQ4_XS-00001-of-00002.gguf"
MODEL_PATH="${MODEL_DIR}/${MODEL_NAME}"

if [[ ! -f "$MODEL_PATH" ]]; then
    printf 'Model not found: %s\n' "$MODEL_PATH" >&2
    exit 1
fi

export AMD_ENGINE_MODEL="$MODEL_PATH"

cd "$REPO_ROOT"

PORT="${PORT:-18090}"
CTX="${CTX:-1048576}"
KV="${KV:-q8}"
SPEC="${SPEC:-2}"
MARGINS="${MARGINS:-0.5,1}"
ENGINE="${REPO_ROOT}/target/release/amd-engine-server"

echo "================================================"
echo " MAD Engine / Swift Qwen4"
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
    --margins "$MARGINS" \
    --mtp-q4k --spec-adaptive --prefill-chunk 2048 \
    --expert-heat heat.json
