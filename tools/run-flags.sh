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
# new (2026-12-14): set to 0 / empty to A/B against the old behaviour
MTP_Q4K="${MTP_Q4K:-1}"
SPEC_ADAPTIVE="${SPEC_ADAPTIVE:-1}"
PREFILL_CHUNK="${PREFILL_CHUNK:-2048}"
EXPERT_HEAT="${EXPERT_HEAT-${HOME}/ai-models/qwen4/expert-heat.json}"
ENGINE="${REPO_ROOT}/target/release/amd-engine-server"

EXTRA=()
[[ "$MTP_Q4K" == "1" ]] && EXTRA+=(--mtp-q4k)
[[ "$SPEC_ADAPTIVE" == "1" ]] && EXTRA+=(--spec-adaptive)
[[ -n "$PREFILL_CHUNK" ]] && EXTRA+=(--prefill-chunk "$PREFILL_CHUNK")
[[ -n "$EXPERT_HEAT" ]] && EXTRA+=(--expert-heat "$EXPERT_HEAT")
[[ -n "${ROUND_LOG:-}" ]] && EXTRA+=(--round-log "$ROUND_LOG")

echo "================================================"
echo " MAD Engine / Swift Qwen4"
echo "================================================"
echo "Model:        $MODEL_NAME"
echo "Backend:      Vulkan"
echo "GPU:          Radeon RX 7900 XTX"
echo "Context:      $CTX"
echo "KV cache:     $KV"
echo "Speculative:  $SPEC (margins $MARGINS)"
echo "MTP Q4K:      $MTP_Q4K"
echo "Spec adaptive: $SPEC_ADAPTIVE"
echo "Prefill chunk: ${PREFILL_CHUNK:-default}"
echo "Expert heat:  ${EXPERT_HEAT:-off}"
echo "Port:         $PORT"
echo "================================================"
echo

exec "$ENGINE" \
    --host "0.0.0.0" \
    --port "$PORT" \
    --ctx "$CTX" \
    --kv "$KV" \
    --spec "$SPEC" \
    --margins "$MARGINS" \
    "${EXTRA[@]}"
