#!/usr/bin/env bash
# TODO V6, card run: the language model with an image in the sequence (`--test vit_llm`: logits against the
# fp32 reference and llama.cpp, speculation, session reuse, text bits with and without vision), once with
# the default prefill chunk and once with chunks of 256 cells (the 589-cell image then spans three), then
# the text exactness tests that cover the changed `attn_prep` (`window_vs_steps`, `prefill_vs_steps`).
# Needs a card without a model in VRAM (`llm down`) and the oracle dumps (`tools/vision/refs.sh`).
set -euo pipefail
if [[ -z ${AMD_ENGINE_INHIBIT:-} ]] && command -v systemd-inhibit >/dev/null; then
    AMD_ENGINE_INHIBIT=1 exec systemd-inhibit --what=idle:sleep --who="${0##*/}" --why="GPU test" "$0" "$@"
fi
cd "$(dirname "$0")/../.."
gpu=/sys/class/drm/card1/device
used=$(($(<"$gpu/mem_info_vram_used") >> 20))
if ((used > 3072)); then
    echo "$used MiB of VRAM in use: a model is loaded. Run 'llm down' first." >&2
    exit 1
fi
out=bench/results/V6-$(date +%Y%m%d-%H%M%S)
mkdir "$out"
{
    echo "vram used before: $used MiB"
    echo "power level: $(<"$gpu/power_dpm_force_performance_level")"
    git rev-parse HEAD
    git status --short
} > "$out/env.txt"
cargo test --offline --release -p engine --test vit_llm --test window --test prefill --no-run
t() { cargo test --offline --release -p engine --test "$1" "$2" -- --ignored --nocapture --test-threads=1; }
echo "step 1: image prompt"
t vit_llm "" 2>&1 | tee "$out/image.log"
echo "step 2: image prompt, prefill chunks of 256 cells"
PF_MAX_TOK=256 t vit_llm "" 2>&1 | tee "$out/image-pf256.log"
echo "step 3: text exactness"
t window window_vs_steps 2>&1 | tee "$out/window_vs_steps.log"
t prefill prefill_vs_steps 2>&1 | tee "$out/prefill_vs_steps.log"
echo "vram used after: $(($(<"$gpu/mem_info_vram_used") >> 20)) MiB" >> "$out/env.txt"
echo "results in $out"
