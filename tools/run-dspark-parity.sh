#!/bin/sh
# DSpark acceptance test on CPU (plan: research/02-dspark-spec.md section 0).
# llama.cpp --spec-type draft-dspark, IQ4_XS target + dspark Q8_0 draft,
# CPU only (-ngl 0), greedy, --spec-draft-n-max 14 --spec-draft-n-min 4.
# Records tok/s and accepted/drafted per prompt so the GPU drafter has a
# CPU-parity baseline to compare proposals against.
set -e

REPO=$(cd "$(dirname "$0")/.." && pwd)
LLAMA="$HOME/ai-models/llama.cpp/build/bin/llama-cli"
TARGET="$REPO/MiniCPM-V-4_7-35B-A3B-IQ4_XS.gguf"
DRAFT="$REPO/dspark-MiniCPM-V-4_7-35B-A3B-Q8_0.gguf"
OUT="$REPO/tools/dspark-parity-$(date +%Y%m%d-%H%M%S).log"

THREADS=$(nproc)
COMMON="--model $TARGET --model-draft $DRAFT \
  --spec-type draft-dspark --spec-draft-n-max 14 --spec-draft-n-min 4 \
  -ngl 0 -ngld 0 -t $THREADS --temp 0 --seed 42 --no-display-prompt -n 128"

{
  echo "# dspark parity run $(date -Is)"
  echo "# llama.cpp: $LLAMA ($($LLAMA --version 2>&1 | head -1))"
  echo "# target: $TARGET"
  echo "# draft:  $DRAFT"
  echo
} > "$OUT"

run() {
  name=$1; prompt=$2
  echo "=== $name ===" | tee -a "$OUT"
  $LLAMA $COMMON --prompt "$prompt" 2>&1 | tee -a "$OUT"
  echo | tee -a "$OUT"
}

run "capital-france" "The capital of France is"
run "sky-is-blue" "Explain why the sky is blue in one paragraph."

echo "log: $OUT"