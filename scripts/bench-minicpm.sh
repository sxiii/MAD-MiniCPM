#!/usr/bin/env bash
# MiniCPM serving benchmark — the A/B harness for the phase-7+ performance work (research §13).
# Boots the server (or points at one already up), pins the card clocks, runs tools/bench-minicpm.py
# over the chosen modes, and writes a JSONL under bench/results/ for diffing two runs.
#
#   ./scripts/bench-minicpm.sh                      — text+canvas, 5 seeds, own server
#   MODES=text ./scripts/bench-minicpm.sh          — one mode
#   BENCH_SERVER=http://127.0.0.1:8090 ./scripts/bench-minicpm.sh --no-warmup
#   SEEDS=9 N=512 ./scripts/bench-minicpm.sh       — deeper reps
#   CTX=65536 ./scripts/bench-minicpm.sh           — a longer context (SRV_ARGS="--ctx N" wins)
#
# The four modes map to the four performance levers:
#   text/canvas   -> speculation window width, adaptive draft depth (decode tok/s + acceptance)
#   multiturn     -> prefix caching / parking (cache_n must rise past 0)
#   concurrent    -> batching (--batch N); aggregate tok/s
set -u
cd "$(dirname "$0")/.."

REPO=$PWD
MODEL=$REPO/MiniCPM-V-4_7-35B-A3B-IQ4_XS.gguf
DRAFTER=$REPO/dspark-MiniCPM-V-4_7-35B-A3B-Q8_0.gguf
MMPROJ=$REPO/mmproj-model-f16.gguf
PORT=${PORT:-8092}
MODES=${MODES:-text,canvas}
SEEDS=${SEEDS:-5}
N=${N:-256}
TEMP=${TEMP:-0.0}
# concurrent mode's parallel request count (the bench's own default is 4)
CONCUR=${CONCUR:-4}
# extra server args, e.g. SRV_ARGS="--batch 4" for the batching benchmark (item 9)
SRV_ARGS=${SRV_ARGS:-}
CTX=${CTX:-4096}
HUD_FLAG=--no-hud
case " $SRV_ARGS " in *" --hud "*) HUD_FLAG=--hud ;; esac
# a --ctx inside SRV_ARGS wins over CTX — the parser refuses duplicates
CTX_FLAG="--ctx $CTX"
case " $SRV_ARGS " in *" --ctx "*) CTX_FLAG="" ;; esac
URL=${BENCH_SERVER:-http://127.0.0.1:$PORT}
OUT=$REPO/bench/results/minicpm-$(date +%Y%m%d-%H%M%S).jsonl
mkdir -p "$REPO/bench/results"

# Pin the clocks: at `auto` the small decode kernels run up to 40% slower (bench/PROTOCOL.md rule 2).
gpu=/sys/class/drm/card1/device/power_dpm_force_performance_level
if [[ -r $gpu ]]; then
    lvl=$(<$gpu)
    if [[ $lvl != high ]]; then
        echo "warning: GPU power level is '$lvl', not 'high' — decode numbers will be noisy." >&2
        echo "         set it with bench/PROTOCOL.md (amdgpu-perf-high.service) for clean A/B." >&2
    fi
fi

# Boot our own server unless one is already up at $URL.
SRV=
if [[ -z ${BENCH_SERVER:-} ]]; then
    echo "starting the MiniCPM server on port $PORT (modes: $MODES) …"
    cargo build --release -p server || exit 1
    "$REPO/target/release/amd-engine-server" --model "$MODEL" --mmproj "$MMPROJ" --drafter "$DRAFTER" \
        $CTX_FLAG --port "$PORT" $HUD_FLAG --preload $SRV_ARGS >"$OUT.log" 2>&1 &
    SRV=$!
    trap 'kill $SRV 2>/dev/null; wait $SRV 2>/dev/null' EXIT
    for i in $(seq 1 900); do
        grep -q "MiniCPM model loaded" "$OUT.log" && break
        # a load failure leaves the server alive but model-less; the log is the only signal
        grep "^engine: " "$OUT.log" | grep -qv "loaded in" && { echo "the engine errored at boot:"; tail -8 "$OUT.log"; exit 1; }
        grep -q "listening on" "$OUT.log" && ! grep -q "MiniCPM model loaded" "$OUT.log" && sleep 1
        kill -0 $SRV 2>/dev/null || { echo "the server died at boot:"; tail -5 "$OUT.log"; exit 1; }
        sleep 1
    done
    grep -q "MiniCPM model loaded" "$OUT.log" || { echo "the model did not load in 900 s"; tail -5 "$OUT.log"; exit 1; }
    grep "MiniCPM model loaded" "$OUT.log"
else
    echo "using the server already at $URL"
fi

echo "bench -> $OUT (log: $OUT.log)"
python3 tools/bench-minicpm.py --url "$URL" --mode "$MODES" --seeds "$SEEDS" --n "$N" --temp "$TEMP" \
    --concurrency "$CONCUR" --label "modes=$MODES seeds=$SEEDS n=$N temp=$TEMP conc=$CONCUR" --out "$OUT"

echo; echo "results: $OUT"
echo "A/B diff two runs:  python3 - <<'PY'  # or jq -s, compare summary lines"
echo "  import json,sys; [print(json.loads(l)) for l in open('$OUT') if l.startswith('{') and '\"env\"' not in l]"
echo "PY"