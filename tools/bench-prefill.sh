#!/usr/bin/env bash
# Run the cold-prefix matrix and matched GPU profiles from bench/PROTOCOL.md.
set -euo pipefail
# The idle daemon may suspend the machine after 30 idle minutes: hold an idle and sleep inhibitor for the run.
if [[ -z ${AMD_ENGINE_INHIBIT:-} ]] && command -v systemd-inhibit >/dev/null; then
    AMD_ENGINE_INHIBIT=1 exec systemd-inhibit --what=idle:sleep --who="${0##*/}" --why="GPU benchmark" "$0" "$@"
fi
cd "$(dirname "$0")/.."

gpu=/sys/class/drm/card1/device
if [[ $(<"$gpu/power_dpm_force_performance_level") != high ]]; then
    echo "Set the RX 7900 XTX power level to high using bench/PROTOCOL.md before running." >&2
    exit 1
fi

export AMD_ENGINE_MODEL=${AMD_ENGINE_MODEL:-$HOME/ai-models/qwen4/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}
unset PF_F16 PF_EXACT PF_ATTN_WMMA PF_MOE_MV
unset PF_DENSE_CORRECTION PF_EXPERT_CORRECTION PF_MTP_BATCH PF_INT2 PF_INT2_OFF
out=bench/results/prefill-$(date +%Y%m%d-%H%M%S)
mkdir "$out"
echo "Writing results to $out"

cargo build --offline --release -p server -p benchrun --bin amd-engine-server --bin bench-endpoint
cargo test --offline --release -p engine --test prefill --no-run
target=${CARGO_TARGET_DIR:-target}
server=$target/release/amd-engine-server
runner=$target/release/bench-endpoint
sha256sum "$server" "$runner" > "$out/binaries.sha256"

# The server may lack the memlock allowance for the PLE mmap. Warm its shard once
# so the first measured cold prefix uses the same file-cache conditions as later seeds.
echo "Warming the PLE shard in the host file cache"
cat "${AMD_ENGINE_MODEL%-00001-of-00002.gguf}-00002-of-00002.gguf" >/dev/null

port=${PREFILL_BENCH_PORT:-18090}
url=http://127.0.0.1:$port
pid=
stop_server() {
    if [[ -n $pid ]]; then
        kill "$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
        pid=
    fi
}
trap stop_server EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

endpoint() {
    local chunk=$1 spec=$2 prompts=$3 counts=$4
    local name=endpoint-pf${chunk}-spec${spec}
    if curl --silent --max-time 1 "$url/v1/models" >/dev/null; then
        echo "$url is already in use" >&2
        return 1
    fi
    PF_MAX_TOK=$chunk "$server" --port "$port" --ctx 131072 --kv q8 --spec "$spec" \
        --margins 0.5,1 > "$out/$name.log" 2>&1 &
    pid=$!
    for ((attempt = 0; attempt < 30; attempt++)); do
        kill -0 "$pid" || break
        if curl --fail --silent --max-time 1 "$url/v1/models" >/dev/null; then
            "$runner" --url "$url" --prompts "$prompts" --expect-prompt-tokens "$counts" \
                --label "$name" --out "$out/$name.jsonl" 2>&1 | tee "$out/$name.runner.log"
            stop_server
            sleep 4
            return
        fi
        sleep 1
    done
    echo "Server did not start. See $out/$name.log" >&2
    return 1
}

endpoint 512 0 long 19505
endpoint 512 2 long 19505
endpoint 1024 0 long 19505
endpoint 1024 2 copy,long,long80k,long128k 1307,19505,65291,127998

for mtp in 0 1; do
    name=profile-pf1024-mtp$mtp
    PF_CTX=131072 KV_Q8=1 PF_MAX_TOK=1024 PF_N=1024 PF_MTP=$mtp \
        PF_PROMPT=bench/workloads/long128k.txt PF_SAMPLE_AT=0,8192,19505,32768,65536,126000 \
        PF_OUT="$out/$name.jsonl" \
        cargo test --offline --release -p engine --test prefill -- \
        --ignored --exact prefill_profile --nocapture 2>&1 | tee "$out/$name.log"
    if [[ $mtp == 0 ]]; then
        sleep 4
    fi
done
