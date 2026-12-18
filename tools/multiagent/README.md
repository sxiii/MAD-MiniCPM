# Multi-agent release checks

Use a fresh dedicated server on loopback for each test. The tests fill contexts,
drop streams and saturate the request queue. They send synthetic text and the
repository's `long250k` workload. Keep them away from a server handling real
conversations. Each test checks the configuration and refuses a server that has
already accepted chat requests.

The clients use Python 3.10+ and the standard library. Run them from the repository
root. Each prints JSON Lines on stdout and exits nonzero on failure. Save the output
and server log with the binary hash. Check the kernel log for GPU errors after each
test. Stop on a reset or timeout.

## Separate release build

In a fresh checkout of the candidate revision with the toolchain and dependencies
available, run the following commands. For a working copy with new source files,
copy all build inputs, including untracked sources, into a separate directory first.
A build of HEAD alone will omit uncommitted changes.

```sh
export CARGO_TARGET_DIR="$(mktemp -d)"
cargo build --offline --locked --workspace --release
server="$CARGO_TARGET_DIR/release/amd-engine-server"
sha256sum "$server"
python3 -m unittest discover -s tools/multiagent
```

Start one server in that shell with the indicated options. Run the corresponding
client in a second shell, then stop the server. All examples use the default
loopback address and port 8090. The clients accept `--port` if needed.

| Test | Server command | Client command |
|---|---|---|
| One resident | `"$server" --ctx 262144 --kv q8 --host-cache-budget 12` | `python3 tools/multiagent/pressure.py` |
| Two residents | `"$server" --ctx 262144 --kv q8 --seqs 2 --host-cache-budget 16` | `python3 tools/multiagent/pressure.py` |
| Exact boundaries | `KV_HOT=4096 "$server" --ctx 65536 --kv q8 --host-cache-budget 4` | `python3 tools/multiagent/edges.py` |
| Disconnects and saturation | `KV_HOT=4096 "$server" --ctx 65536 --kv q8 --seqs 2 --host-cache-budget 4` | `python3 tools/multiagent/chaos.py --rounds 3` |
| Sustained churn | Same as disconnects, fresh process | `python3 tools/multiagent/soak.py --pid SERVER_PID --minutes 120` |

`KV_HOT=4096` is a test override. It forces tiering and frequent ring crossings on
small prompts. The default 65,536 configuration splits the untiered context into
two 32,768-token seats. Check the actual per-seat size at
`/v1/models → data[0].meta.engine.seq_ctx`.

## What to look for

- **Pressure.** Each large prompt is its own cold greedy control. Responses
  must match on every return. With one resident, A → B → A → B should restore
  both conversations. A third, unrelated C takes B's place and parking B evicts
  A. With two residents C displaces A to the shelf. Both A and B should still
  resume with one prompt token to decode. A higher host cache cap is needed in
  the two-slot example to accommodate the extra resident planes and checkpoints.
  Add `--overlap` on the two-slot run to send a 12K child while the
  parent generates, then retry with both conversations resident. The test
  checks that both requests are in flight, that they use different seats,
  and that the replies match single-client controls.
  See the [measured cases](../../research/2026-12-12-multi-agent-cache-audit.md).
- **Boundaries.** Parking becomes worthwhile at 1,024 positions. A retry can
  restore from a checkpoint when it saves at least 1,024 positions. The last
  generated token has yet to enter KV and the final prompt token is decoded
  again. The test accounts for both offsets. A sequence exactly as long as
  the hot ring is copied. One position longer requires a handover.
- **Disconnects.** The 55K prompt must still be in prefill at the server's
  three-second SSE header deadline. Its retry must reuse exactly the number
  of tokens reported as decoded. Two active streams hold both seats while
  twelve more clients arrive. Six more fit and six receive HTTP 503. The test
  closes the six queued streams and then both active streams, checks the queue
  drains, and compares retries and a surviving request with greedy controls.
- **Soak.** Use the PID of the dedicated server. Linux `/proc` supplies RSS,
  anonymous memory, threads and file descriptors. Pass `--device` with the
  DRM device sysfs directory to include VRAM and GTT for the whole card.
  `--idle-file PATH` checks for a `1` before each request or pair. While
  waiting, the process keeps the model loaded and sends no new requests.
  `--idle-timeout SECONDS` sets the maximum wait (default 120). A timeout
  exits with an incomplete result. The duration excludes those pauses
  and five warmup cycles. Each cycle includes both parking
  and eviction, restores, and two concurrent budgeted requests. The server
  must stay loaded. Comparisons use the first and last fifth of measured
  cycles. The test flags more than 128 MiB of median anonymous or host cache
  growth, eight extra file descriptors, four extra threads, a drop in median
  paired throughput over 20%, or an increase in median cycle time over 25%.
  These are regression thresholds. Inspect the series for slower leaks and
  check for other system activity. Fewer than 20 measured cycles only checks
  the workload and counters.
