#!/usr/bin/env bash
# Phase 4 + 5 test battery for MAD-MiniCPM. Run me when the GPU is FREE (stop the qwen4
# amd-engine-server first — GPU tests OOM at 96% VRAM) . Everything CPU-only runs regardless.
#
#   ./scripts/test-phase45.sh
#
# Dumps live in ~/dumps (persistent; /tmp gets wiped on reboot).
set -u
cd "$(dirname "$0")/.."

REPO=$PWD
TARGET=$REPO/MiniCPM-V-4_7-35B-A3B-IQ4_XS.gguf
DRAFTER=$REPO/dspark-MiniCPM-V-4_7-35B-A3B-Q8_0.gguf
MMPROJ=$REPO/mmproj-model-f16.gguf
DUMPS=$HOME/dumps
THREADS=${THREADS:-12}

mkdir -p "$DUMPS/dspark-dump" "$DUMPS/vision"
export MINICPM_GGUF=$TARGET DSPARK_GGUF=$DRAFTER DSPARK_DUMP=$DUMPS/dspark-dump

step() { printf '\n=== %s ===\n' "$*"; }

# ---------------------------------------------------------------- CPU parity (no GPU)
step "CPU: DSpark drafter parity vs llama.cpp dump"
if [ ! -f "$DUMPS/dspark-dump/r0/path.txt" ]; then
    echo "regenerating oracle dump (CPU, ~minutes)..."
    "$REPO/tools/tensor-dump/dspark-dump" -m "$TARGET" -d "$DRAFTER" \
        -o "$DUMPS/dspark-dump/r0" -t 760,6511,314,9338,369 --threads "$THREADS" || exit 1
fi
cargo test -p reference --release --test dspark_parity -- --ignored --nocapture

step "CPU: vision geometry (slicing) unit tests"
cargo test -p vision --release
export MINICPMV_DUMP=$DUMPS/vision

step "CPU: vision oracle dumps (mmproj only, no GPU)"
for img in "small 400 300" "large 1000 800"; do
    set -- $img
    name=$1; w=$2; h=$3
    rgb=$DUMPS/vision/$name.rgb
    if [ ! -s "$rgb" ]; then
        python3 - "$rgb" "$w" "$h" <<'EOF'
import sys, math
path, w, h = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
cx, cy, r = w*0.55, h*0.45, min(w, h)*0.3
with open(path, 'wb') as f:
    for y in range(h):
        row = bytearray()
        for x in range(w):
            d = math.hypot(x-cx, y-cy)
            row += bytes((255, 255-int(255*d/r), 80) if d < r
                         else (int(255*x/w), int(255*y/h), int(128+127*math.sin(x/40+y/60))))
        f.write(row)
EOF
    fi
    if [ ! -f "$DUMPS/vision/$name/seq.txt" ]; then
        "$REPO/tools/tensor-dump/vision-dump" -m "$TARGET" --mmproj "$MMPROJ" \
            -o "$DUMPS/vision/$name" --threads "$THREADS" --no-llm \
            --image "$rgb" "$w" "$h" || exit 1
    fi
    echo "$name: $(cat "$DUMPS/vision/$name/seq.txt" | tr '\n' ' ')"
done
if [ ! -f "$DUMPS/vision/small-f/embd.bin" ]; then
    "$REPO/tools/tensor-dump/vision-dump" -m "$TARGET" --mmproj "$MMPROJ" \
        -o "$DUMPS/vision/small-f" --threads "$THREADS" --no-llm \
        --image "$DUMPS/vision/small.rgb" 400 300 \
        -f pos_embed -f layer_out -f vit_merger -f post_ln -f merger_normed -f merger_out -f ffn_inp -f attn_out || exit 1
fi

step "CPU: MiniCPM-V 4.7 tower parity vs mtmd oracle (400×300, 127 tensors)"
cargo test -p reference --release --test minicpmv_vit -- --ignored --nocapture

# ---------------------------------------------------------------- GPU (needs free VRAM)
step "GPU: preflight — VRAM must be nearly free"
rocm-smi --showmemuse 2>/dev/null | grep -i 'VRAM%' || true
read -r -p "GPU tests need ~20 GB free VRAM (stop the qwen4 server first). Continue? [y/N] " ans
case "$ans" in [yY]*) ;; *) echo "skipping GPU tests"; exit 0 ;; esac

# One test per process, serially: two decoders in parallel OOM each other (and a GPU page
# fault in one takes the whole card down with it).
step "GPU: DSpark drafter parity (dumped feats → GPU drafter vs llama.cpp path)"
cargo test -p engine --release --test minicpm_dspark -- --ignored --nocapture --test-threads=1

step "GPU: verify-window bit parity"
# First attempt with the conservative matvec forms (skeleton wave32, no narrow VLPR rules, no
# rows-walking): if the 2026-12-18 page fault came from a 4-column wave64/narrow variant for a
# MiniCPM-only shape, this pass. If it passes and the default run below faults, the bug is in
# exactly the knob you removed. If it faults too, capture: sudo dmesg | grep -iE 'amdgpu|fault' | tail -30
MV_WAVE4=32 MV_NARROW= MVD=0 cargo test -p engine --release --test minicpm_spec minicpm_win_parity -- --ignored --nocapture --test-threads=1
cargo test -p engine --release --test minicpm_spec minicpm_win_parity -- --ignored --nocapture --test-threads=1

step "GPU: spec bench (target 350+ tok/s vs 249 baseline)"
cargo test -p engine --release --test minicpm_spec minicpm_spec_bench -- --ignored --nocapture --test-threads=1

step "done"