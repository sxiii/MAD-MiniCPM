#!/usr/bin/env bash
# TODO V5, first card run of the vision tower: the GPU tower against the fp32 reference on the oracle's
# images, weights on the card and streamed from host memory, with timings and one profile per image.
# Needs a card without a model in VRAM (`llm down`) and the oracle dumps (`tools/vision/refs.sh`).
# Step 1 runs the 12-token image alone (48 patches, a few milliseconds of GPU work): new kernels meet the
# card on the smallest input first. Step 2 runs all five images only if step 1 passed.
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
out=bench/results/V5-$(date +%Y%m%d-%H%M%S)
mkdir "$out"
{
    echo "vram used before: $used MiB"
    echo "power level: $(<"$gpu/power_dpm_force_performance_level")"
    git rev-parse HEAD
    git status --short
} > "$out/env.txt"
cargo test --offline --release -p engine --test vit --no-run
run() { cargo test --offline --release -p engine --test vit -- --ignored --nocapture --test-threads=1; }
echo "step 1: 12-token image"
VIT_CASE=small100 VIT_PROFILE=1 run 2>&1 | tee "$out/small.log"
echo "step 2: all images"
VIT_PROFILE=1 run 2>&1 | tee "$out/all.log"
echo "vram used after: $(($(<"$gpu/mem_info_vram_used") >> 20)) MiB" >> "$out/env.txt"
echo "results in $out"
