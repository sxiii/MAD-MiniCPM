#!/usr/bin/env bash
# Phase 4 + 5 test battery for MAD-MiniCPM. Run me when the GPU is FREE (stop the qwen4
# amd-engine-server first — GPU tests OOM at 96% VRAM) . Everything CPU-only runs regardless.
#
#   ./scripts/test-phase45.sh
#
# Dumps live in ~/dumps (persistent; /tmp gets wiped on reboot).
#
#   GPU_ONLY=1 ./scripts/test-phase45.sh   — skip the CPU part (already green), go straight to GPU.
#
# Everything is tee'd to ~/dumps/logs/phase45-<timestamp>.log AND a marker file is fsync'd
# after every step, so after a hard reboot you can see exactly which GPU test killed the box.
# After a crash run: ./scripts/collect-fault.sh
set -u
cd "$(dirname "$0")/.."

REPO=$PWD
TARGET=$REPO/MiniCPM-V-4_7-35B-A3B-IQ4_XS.gguf
DRAFTER=$REPO/dspark-MiniCPM-V-4_7-35B-A3B-Q8_0.gguf
MMPROJ=$REPO/mmproj-model-f16.gguf
DUMPS=$HOME/dumps
THREADS=${THREADS:-12}

mkdir -p "$DUMPS/dspark-dump" "$DUMPS/vision" "$DUMPS/logs"
LOG=$DUMPS/logs/phase45-$(date +%Y%m%d-%H%M%S).log
MARK=$DUMPS/logs/phase45.current
exec > >(tee -a "$LOG") 2>&1
echo "log: $LOG"
echo "started: $(date -Is)"

export MINICPM_GGUF=$TARGET DSPARK_GGUF=$DRAFTER DSPARK_DUMP=$DUMPS/dspark-dump
export RUST_BACKTRACE=1
trap 'sync' EXIT

step() {
    printf '\n=== %s ===\n' "$*"
    printf '%s  (started %s)\n' "$*" "$(date -Is)" > "$MARK"
    sync
}

# ---------------------------------------------------------------- CPU parity (no GPU)
if [ "${GPU_ONLY:-0}" != 1 ]; then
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
sync
fi  # end GPU_ONLY guard

# ---------------------------------------------------------------- GPU (needs free VRAM)
step "GPU: preflight — VRAM must be nearly free"
rocm-smi --showmemuse 2>/dev/null | grep -i 'VRAM%' || true
if [ "${GPU_ONLY:-0}" != 1 ]; then
    read -r -p "GPU tests need ~20 GB free VRAM (stop the qwen4 server first). Continue? [y/N] " ans
    case "$ans" in [yY]*) ;; *) echo "skipping GPU tests"; exit 0 ;; esac
fi

# Snapshot kernel log now, so anything the card prints before we die is on disk even if
# the box reboots and dmesg's ring buffer rotates.
{ dmesg 2>/dev/null || sudo -n dmesg 2>/dev/null || echo "(dmesg needs sudo — run collect-fault.sh after a crash)"; } \
    | tail -n 300 > "$LOG.dmesg-before"

# One test per process, serially: two decoders in parallel OOM each other (and a GPU page
# fault in one takes the whole card down with it). Each step fsyncs its marker so a reboot
# leaves a breadcrumb of exactly which test ran last.
step "GPU: verify-window bisection (per-layer x per-column trace vs plain steps)"
# Prints the first layer / slot / column where the window diverges from the plain steps —
# run this when win_parity's samples differ. Does not fault (same path as win_parity).
cargo test -p engine --release --test minicpm_spec minicpm_win_bisect -- --ignored --nocapture
sync

step "GPU: verify-window bit parity (CONSERVATIVE matvec: MV_WAVE4=32 MV_NARROW= MVD=0)"
# First attempt with the conservative matvec forms (skeleton wave32, no narrow VLPR rules, no
# rows-walking): if the page fault came from a 4-column wave64/narrow variant for a MiniCPM-only
# shape, this pass. If it passes and the default run below faults, the bug is in exactly the knob
# you removed. If this faults too, the box reboots — run ./scripts/collect-fault.sh.
MV_WAVE4=32 MV_NARROW= MVD=0 cargo test -p engine --release --test minicpm_spec minicpm_win_parity -- --ignored --nocapture --test-threads=1
sync

step "GPU: verify-window bit parity (DEFAULT matvec)"
cargo test -p engine --release --test minicpm_spec minicpm_win_parity -- --ignored --nocapture --test-threads=1
sync

# The draft_run page fault (READ at 0x30c000) is FIXED (e924759: the markov kernels read w1 rows
# without a base address) and parity is green. Kept LAST so it never blocks the rest;
# skip entirely with SKIP_DSPARK=1 if it misbehaves.
if [ "${SKIP_DSPARK:-0}" != 1 ]; then
    step "GPU: DSpark drafter parity"
    # DSPARK_BISECT=1 runs the draft as four separate command buffers (layers / head / markov /
    # conf) — identical results, but the last "bisect:" line before the fault names the stage.
    # AMD_ENGINE_TRACE=1 additionally logs every dispatch and buffer VA to the same log.
    # The bisect markers append to their file, so start from an empty one.
    : > "$DUMPS/logs/dspark-bisect.log"; sync
    AMD_ENGINE_TRACE=1 DSPARK_BISECT=1 DSPARK_BISECT_LOG="$DUMPS/logs/dspark-bisect.log" \
        cargo test -p engine --release --test minicpm_dspark -- --ignored --nocapture --test-threads=1 \
        2>&1 | tee "$DUMPS/logs/dspark-trace.log" | tail -25
    sync
fi

step "GPU: SoViT vision tower parity (phase 5: engine::vit47 vs fp32 reference)"
# MMproj only, no LLM weights: a synthetic 112×112 tile through the GPU tower and the
# reference, rel_l2 < 1e-2. New kernels (vit47_*) compile into the engine on first build.
# On failure the test reruns with VIT47_BISECT=1: the tower stage by stage, x/emb checked
# for non-finite values after every stage — the first bad stage names the culprit kernels.
MMPROJ="$MMPROJ" cargo test -p engine --release --test minicpmv_vit_gpu -- --ignored --nocapture --test-threads=1 \
    || { echo "parity failed — rerunning with VIT47_BISECT=1 (stage bisection)"; \
         MMPROJ="$MMPROJ" VIT47_BISECT=1 cargo test -p engine --release --test minicpmv_vit_gpu -- --ignored --nocapture --test-threads=1 || true; }
sync

step "GPU: spec bench (target 350+ tok/s vs 249 baseline)"
cargo test -p engine --release --test minicpm_spec minicpm_spec_bench -- --ignored --nocapture --test-threads=1
sync

step "done"