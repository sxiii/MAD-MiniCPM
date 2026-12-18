#!/usr/bin/env bash
# Run only on a free card with room for the full model. Stop at the first mismatch.
set -euo pipefail
cd "$(dirname "$0")/.."
cargo run --locked --release -p server --bin amd-engine-server -- --version
# Compare real router products, expert routing and complete decoding, in sequence.
# A one-column diagnostic or an empty token range would miss the failure.
unset WIN_ONES
export WIN_N=2400
check_parity() {
    cargo test --locked --release -p engine --test "$1" -- "$2" --exact --ignored --nocapture
}
check_parity matvec mv_unrolled_slots
check_parity matvec mv_cols
# The driver can report the previous process's VRAM usage briefly after exit.
sleep 2
check_parity moe moe_cols
sleep 2
check_parity window window_vs_steps
