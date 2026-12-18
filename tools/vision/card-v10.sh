#!/usr/bin/env bash
# TODO V10, card run: where `vit_attn` spends its time (`--test vit attn_forms`): one 1008-token image,
# weights on the card, the kernel with 4 and 8 key tiles per chunk and with four timing ablations (no
# softmax arithmetic, no output products, keys always in the cache, score products only).
# Needs a card without a model in VRAM (`llm down`) and the oracle images (`tools/vision/refs.sh`).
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
out=bench/results/V10-$(date +%Y%m%d-%H%M%S)
mkdir "$out"
{
    echo "vram used before: $used MiB"
    echo "power level: $(<"$gpu/power_dpm_force_performance_level")"
    git rev-parse HEAD
    git status --short
} > "$out/env.txt"
cargo test --offline --release -p engine --test vit --no-run
cargo test --offline --release -p engine --test vit attn_forms -- --ignored --nocapture --test-threads=1 2>&1 | tee "$out/attn_forms.log"
echo "results in $out"
