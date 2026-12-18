# Benchmark protocol (engine vs. llama.cpp baseline)

Use the settings from the 2026-12-04 baseline sweep below to compare the two servers.

## What the baseline measured

| Item | Value |
|---|---|
| Route | `qwen4-35b` served through llama-swap |
| Server | llama.cpp a4e5552db, Vulkan0, `-fa on -c 131072 -np 1 -ctk q8_0 -ctv q8_0 -b 2048 -ub 512`, MTP `--spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-p-min 0 -ctkd q8_0 -ctvd q8_0 --spec-draft-n-ubatch 128`, `--load-mode mmap --lazy-mode on --moe-cache-mib 1024 -fitt 256` |
| GPU clocks | `power_dpm_force_performance_level = high` (set by `amdgpu-perf-high.service`, which `llm up` starts and `llm down` stops) |
| CPU | `energy_performance_preference = balance_performance` |
| Request | `POST /v1/chat/completions`, one user message = the prompt file, `max_tokens 512`, `temperature 1.0`, `top_p 0.95`, `top_k 20`, `seed = rep number (1, 2, …)`, `cache_prompt false`. No `reasoning_effort` sent → template default `high` (thinking on) |
| Warm-up | one request with `novel.txt`, 64 tokens, discarded |
| Prompts | in `bench/workloads/` (the baseline read the same files from its own directory): `copy.txt` (1,307 tokens), `long.txt` (19,505 tokens, "20K"), `reason.txt` (407 tokens), `long80k.txt` (65,291 tokens; the "80K depth" check). Reconstructed 2026-12-10 after the originals were lost; the counts are the rendered counts of the files, so comparisons across the prompt change are invalid. The first reconstruction is kept as variants and the reference baseline B7-20261210-051932 ran on those: `copy-manifesto.txt` (1,328), `long-rfc9110.txt` (20,043), `reason-tanks.txt` (410), `long80k-kv.txt` (65,288). `AMD_ENGINE_WORKLOADS` names another directory of workloads, searched first |
| Metrics | server `timings.predicted_per_second` (decode tok/s), `timings.prompt_per_second` (prefill tok/s), `draft_n`, `draft_n_accepted` |
| Result | decode 136 / 143 / 147 tok/s (copy / long / reason), 131 at 80K depth; prefill ~2,200 tok/s |

## Rules for engine numbers

1. Card: VRAM holds only the desktop (check `/sys/class/drm/card1/device/mem_info_vram_used`); `llm down` first.
2. Clocks pinned: `systemctl start amdgpu-perf-high.service` and record `power_dpm_force_performance_level` with every result. Spike finding: at `auto`, Vulkan
   small-kernel decode is up to 40 % slower.
3. Same context (131072), same KV precision class (q8_0 or a format that passes the KL gate), MTP depth as tuned.
4. Same request shape as above, sent through the engine's OpenAI endpoint with `bench-endpoint` (since 2026-12-07,
   TODO B1: `cargo run -p benchrun --release --bin bench-endpoint -- --url URL --model amd-engine`; warm-up, prompts copy / long /
   reason, seeds 1–5, JSONL with the environment block; `--model qwen4-35b` for the baseline route; more workloads
   with `--prompts`: populated depth up to `long128k` and replayed Qwen Code requests, see `bench/workloads/README.md`,
   TODO B3). The engine must report
   `timings.predicted_per_second`, `prompt_per_second`, `prompt_n`, `predicted_n`, `draft_n`, `draft_n_accepted`
   in the same JSON shape as llama-server.
5. Warm-up request as above, then at least **5 reps per prompt** (seeds 1–5), report min / median / max and the
   acceptance rate. Decode tok/s depends on acceptance, so always compare at equal sampling (temp 1.0).
6. Also record: VRAM used by the engine, GTT delta (spill detector), engine git commit, kernel/driver versions.
   Both runners (`bench-endpoint`, `examples/bench.rs`) write these into the first JSONL line themselves
   (`crates/benchrun`; `bench-env` prints the block alone).
7. Micro-benchmarks (kernels): GPU timestamps, 1 s warm-up minimum, ≥ 7 samples, fresh process per group,
   clocks pinned (see `spike/RESULTS.md` for the harness).

## Frozen baseline (TODO B7)

`bash tools/bench-b7.sh` after `llm down` (it refuses a running llama-swap or more than 3 GiB of VRAM; it
pins the clock level to `high` and returns it to `auto` afterwards). One fresh server per configuration on
port 18090 (`B7_PORT`), results under `bench/results/B7-<stamp>/`: the serving config (depth 2, margins 0.5 /
1, round log) on every B3 workload plus the two-turn mode (`bench/workloads/README.md`) on `reason` and
`qwen-toolcall`; then speculation off (with `long80k`), depth 1, depth 2 without margins and depth 3 on copy /
long / reason. Every cold request (all but turn 2) must report zero cached tokens and the rendered count of its workload. Later
speed work compares against this run.

Since 2026-12-07 (TODO M1) the run to compare against is `bench/results/B7-20261207-181856/`: build c119e61
with Qwen's updated MTP block (shard 1 SHA-256 `9ac1d6d2…`). `B7-20261207-184119/` is the same build on the
old block (set `AMD_ENGINE_MODEL` to the 2026-12-04 first shard), and
`B7-20261207-150000/` the original baseline on the old block. A run records its shard hashes in the
environment line; check them before comparing. Since the 2026-12-10 prompt reconstruction that baseline is
no longer comparable on the same tokens; re-run `tools/bench-b7.sh` to re-baseline before any speed comparison.

`bench-endpoint --warm` (TODO M2) sends `cache_prompt: true`: after a workload's first seed the prompt is
reused and a request is nearly all decode. For comparisons between rounds or configurations on the same
tokens (rows carry `text_hash`), protocol numbers stay cold. With `--warm --expect-prompt-tokens`
the client checks the total and stops if a repeat has anything other than one new token and a
nonempty cached prefix. Inspect seed 1 separately if it must start cold.

## Prefill baseline and MTP comparison

Run `bash tools/bench-prefill.sh` when the card is idle, after the VRAM and clock checks above. It starts
its own loopback endpoint on port 18090 (`PREFILL_BENCH_PORT` overrides it) and runs one configuration
at a time. It warms the PLE shard in the host file cache before the first run. Results and binary
hashes go under `bench/results/prefill-<stamp>/`. The endpoint runner
requires zero cached tokens and the expected rendered count for each request in this matrix.

- `long` compares 512 and 1,024 token chunks with speculation off and at serving depth 2 with margins
  0.5 and 1. The 1,024-token serving run also measures `copy`, `long80k`, and `long128k`. Each case
  runs seeds 1–5 after the server's warm-up request. The server keeps 131,072 context and Q8_0 KV.
- The direct profile uses the same long corpus for both MTP modes and samples the same chunk positions.
  `PF_SAMPLE_AT` lists target depths, rounded down to chunk boundaries. `PF_OUT` saves untimed wall
  samples, PLE gather time, per-kernel GPU samples from a separate pass, MTP cache-construction time,
  and sampled VRAM/GTT. The environment line records the scratch plan. The test warms up one chunk
  and resets between passes.
- Use endpoint medians to compare prefill, TTFT, and committed decode. `first_decode_ms` measures the
  engine interval between the end of prompt handling and the first committed token. Compare MTP on/off
  at matched depths for the batch setup cost. Rank the routed GEMMs, dense GEMMs and weight decode,
  GDN recurrence, and sparse attention phases around 19.5K and 126K using the profile's kernel labels.
  Keep per-dispatch GPU timings separate from untimed wall time because timestamps affect scheduling.

## Deep context (262144, TODO DC1)

- `PF_TRACE=1` (server, tests, examples): one `pf_trace` line on stderr per prefill chunk, per state
  checkpoint and per change of the tiered cache's kernel form. Its `CLOCK_MONOTONIC` stamps line up with
  `journalctl -k -o short-monotonic`; a chunk line splits the wall into the window commit, ring ↔ host
  copies, re-recording, recording, submit and the GPU wait (fields: `crates/engine/src/decode/trace.rs`).
- `prefill_profile` at `PF_CTX=262144`: `PF_RECALL=src` adds one chunk after the last sampled one whose
  tokens are the prompt's from `src` on (an early file read again: the most a chunk finds in host memory);
  `PF_SEL_OUT=dir` adds an untimed pass that writes the sampled chunks' selections in
  `examples/sel_trace.rs`'s format. Set `PF_F16=1`: in-process runs are otherwise split, not the served
  format.
- `round_profile --widths 2,3,4 --warmup 150 --first 64 --upward --reps 0`: one prefill that climbs
  through the depths (no reset), 150 warm-up rounds per width so the slot cache is full, and the first 64
  rounds after each prefill with their GPU span (what a short agent reply sees). `bench/results/DC1-20261210/`
  has the script and its summary.
- `tools/agent-replay.py --block A|B|C|D` (TODO DC2): one agent session with scripted turns on a fresh
  server — appends to the live sequence at 64K / 128K / 200K / 245K (A), decode probes (B), edit → original
  pairs at 200K (C), a compaction at 222K (D). The same tokens on every build (`max_tokens` 1 except the
  decode probes); every append-only request must report `cache_n` = the previous prompt. Run `--dry` first
  (no chat request, the model stays unloaded). `bench/results/DC2-20261210/` has the card script.

For larger-chunk candidates, run the server with `PF_MAX_TOK=2048` and use the same `long` protocol
and five seeds. The allocator checks the device budget at load. Compare against 1,024 on the same
build to isolate chunk size from other changes. The standalone library defaults to 1,024. The server
selects 2,048 on an RX 7900 XTX with F16 prefill when the memory budget permits it, otherwise 1,024.
Record the actual chunk from the server log and use the same setting for the
[seven-set quality check](../tools/q91b/README.md). To test the MTP transition, run
`prefill_mtp` with `PF_MTP_CHUNK=2048`, `PF_MTP_PROMPT=2176`, and `PF_MAX_TOK=2048`.
`PF_MTP_BATCH=1` packs MTP inputs directly into GEMM tiles. This is the default above 1,024 tokens.
Set it to `0` to use the original MTP input path for comparison.

`PF_DENSE_CORRECTION` and `PF_EXPERT_CORRECTION` select `both`, `weight`, or `activation` independently.
`both` is the serving arithmetic. `weight` and `activation` retain one low-part product each for
quality and throughput experiments. For a quality comparison, an `e`-prefixed `Q91B_ENGINE_LABEL` writes each candidate
to its own logits directories without replacing the existing reference dumps.

### Separating full chunks, the tail and first decode

Set `PF_TRACE=1` on an isolated server and capture its stderr. Dedicate one log to a single
cold, text-only `bench-endpoint` run. Count the leading `pf_trace chunk` lines from any
load request and warm-up. With one chunk for each, run the following command.

```sh
python3 tools/prefill-trace.py server.log cold.jsonl --skip-chunks 2
```

The report sums times within each request and takes medians by prompt, in milliseconds.
`full_wait` and `partial_wait` measure host waits for GPU work, grouped by the real token
count before padding. `outside_wait` includes the displayed tier, recording and submission
components. Checkpoint time comes separately from the endpoint. `first_decode` is the
reported first-token time minus prompt time. Independently computed medians need not sum.
The reader checks chunk order, lengths and timing consistency. It rejects missing or extra
chunks and prompts with quiet window tails. Logs cannot prove the identity of same-length
requests, so keep each run and its server log together.

When comparing grids consecutively within one process, `cache_prompt: false` still leaves
the draft shortlist ring warm. Reset it before each request in a dedicated benchmark or
report warm history separately. Check hashes, draft statistics and rounds before comparing.
Keep release checks on separate uninstrumented server processes.

### Checking a sparse decode trial at the serving limit

Build the release server with `--features engine/kernel-tuning`. On an idle card, compare fresh
loopback servers in the order `ATTN_GRID=base`, `s256x4`, `s256x4`, `base` on the same binary.
Use `--ctx 262144 --kv q8 --preload` and `TUNE_TRACE=1`. First run the standard cold prompts.
Then repeat the launch order separately with the following endpoint arguments.

```sh
--prompts long250k --expect-prompt-tokens 249978 --warm --seeds 5 --n 512
```

Check the candidate server log for both `ring=false` and `ring=true` with the expected tier
dimensions. The default single-sequence Q8 layout is 106,496 cells and 4,096 slots. Check
nonzero slot promotions. A 262,144 context limit alone does not exercise cold K/V reads.
Report the first deep prefill separately from the four cached requests. Match text hashes,
token counts, cache hits, finish reasons, round counts and draft statistics by seed.

## CPU placement and submission timing

On Linux, build `cargo build --release -p gpu --example submit_probe` and
`cargo build --release -p engine --example bench` before timing. Use the normal polling build
and the same idle-card and fixed-clock precautions as the endpoint tests. Run
`target/release/examples/submit_probe` with `AMD_ENGINE_CPU=off` and with one allowed logical
CPU at a time, then in reverse order. Compare untimed stream p50 and p95. The separate span
case includes query work and estimates GPU execution time.

Compare the best pin with `off` in both orders using `PF_F16=1` and
`target/release/examples/bench --no-span --prompts copy,reason --seeds 5 --n 512 --spec 2 --kv q8 --ctx 131072`.
Use a separate `--out` path per process and check `submit_cpu`, `tok_hash`, `round_ms` and
`host_us`. The placement option applies only to these examples. No IRQ changes are required.

## Needle retrieval (TODO NR, an occasional check)

Not part of the checks after a change (decision of 2026-12-11): run now and then, after a batch of prefill,
indexer or K/V cache changes or before a release. On the engine's server as the route starts it:

    python3 -I tools/needle.py --url http://127.0.0.1:18090 --out DIR/gate.jsonl --suite gate
    python3 -I tools/needle-report.py DIR/gate.jsonl
    PF_MAX_TOK=2048 cargo test -p engine --release --test needle -- --ignored --nocapture

`gate` is 24 cases (16K / 64K / 125K tokens; a constant or a function at the tail and at 90 / 50 / 10 %
depth; no, similar and contradicting distractors), greedy. `--seeds 3` adds sampled runs.
`--suite full` has 77 cases including 200K. Reproduce the 67 NR2 cases with
`--suite full --sizes 4000,16000,32000,64000,125000,250000 --seeds 3`.
A reply is sorted into a class. Only `wrong`
and `none` are retrieval losses and end the tool with exit 1 — `declined` (the model read the line and
will not repeat it) and `cut` are not. The test teacher-forces the answer of three prompts in-process.
Against llama.cpp: the same command on a `llama-server` with `--model qwen4-35b`, then both files to
`needle-report.py` (NR2 took 87 minutes for both engines, including 47 minutes of llama.cpp
prompt processing on greedy requests).
Where a needle is lost: `examples/needle_trace.rs` and `tools/needle-diff.py` (TODO NR3).

For a focused engine diagnostic, keep the full size list and filter by ID to preserve case generation.
For example, on a fresh server with 2,048-token prefill chunks and 131,072 context, run

    python3 -I tools/needle.py --url http://127.0.0.1:18090 --out DIR/repeat.jsonl \
        --suite full --only full-125000-const-across-none --seeds 3 --warm-repeats

`--warm-repeats` enables caching even on greedy boundary requests. Each sampled repeat must
reuse all but one token. A greedy request can reuse an earlier prefix on a shared server.
Omit this flag for the standard cold boundary check. Use `--no-cache` to make every request
cold. `--only border` selects all nine boundaries, requiring 262,144 context for the largest.
Empty selections, failed placement with a tokenizer and incomplete requests fail the run.
Run `python3 -IB tools/test_needle.py` to check the client offline.

## Before the server exists (Phases 4–7)

Rule 4 needs the HTTP endpoint of old 8.1 (`TODO-history.md`). Until then, engine numbers come from an in-process runner with the same
prompt files, chat template (thinking on, `high`), sampling, seeds, 512 generated tokens, warm-up and pinned clocks.
It reports wall-clock decode tok/s, prefill tok/s, prompt/predicted counts, draft counts, and GPU time per kernel
family. Those numbers are comparable with the baseline for planning; the official comparison (G4 in `TODO.md`, old 9.3) goes through
the endpoint.

## Targets (from `TODO.md`)

Decode ≥ 140 (M1) → ≥ 200 (M2) → ≥ 250 (M3) → **≥ 300 (M4)** tok/s; prefill ≥ 2,200 → 3,500 → 6,000 tok/s on `long.txt`.

A milestone passes when the **median over seeds 1–5 reaches the target on each prompt** (copy, long, reason),
not on the average. For G4 (old 9.3) the baseline is rerun with the same 5 seeds (the 2026-12-04 file has 2 reps per prompt).

## XTX regression check

Protect the existing RX 7900 XTX configuration when adding RDNA3 cards or Qwen4 quants.
Compare the previous and candidate server binaries on the **same free XTX**, with the
updated UD-IQ4_XS shards, identical clocks, Mesa, context, chunk size and sampling.
Keep host experts off. Use one server at a time. Follow the [safety notes](../README.md)
before loading a model. Stop after a reset.

Run the following client command against each server. Save both JSONL paths. Use the same
client build for both and confirm the server actually uses the model the runner hashes.

```sh
cargo run --release --locked -p benchrun --bin bench-endpoint -- --prompts copy,long,reason --seeds 5
python3 tools/compare-xtx.py BASELINE.jsonl CANDIDATE.jsonl
```

The comparison runs offline. It checks recorded system and serving settings, shard and workload
hashes, uncached prompt counts, seed coverage, completion lengths and output hashes. It compares
medians for each prompt separately. A gain on one prompt cannot cancel a loss elsewhere.

- Exit 0 means no observed regression on these measurements.
- Exit 1 flags **any** lower median decode or prefill rate or higher median time to first token.
  Alternate baseline and candidate runs to distinguish noise from a repeatable loss. Block a
  repeatable loss and keep the previous default if the result is inconclusive.
- Exit 2 indicates incomparable runs, including output changes. Resolve those before timing.

Repeat with the serving context and chunk size in use. Separately replay a warm conversation
and check time to first token, cache reuse, peak VRAM and GTT. The script covers cold prompts
and relies on recorded metadata. It cannot certify GPU identity, warm-cache performance or
the correctness of a new quant. Validate that quant against its own reference and logit gate.

### Release check with a vision projector

Use separate Cargo target directories so neither build overwrites the service binary. The
opt-in `engine/xtx-sparse` release feature selects the 256-thread, four-cell lookahead pipeline
for RX 7900 XTX Q8 decode. F16 and large-chunk prefill retain their existing pipelines.
Build without `engine/kernel-tuning`, which takes precedence for grid sweeps. Leave
`ATTN_SPARSE_AHEAD` unset and `ATTN_SPARSE_XP` off. Confirm the candidate reports
`Q8 sparse decode s256x4 enabled` at model load.

```sh
cargo build --release --locked -p server --target-dir target/check-base
cargo build --release --locked -p server --features engine/xtx-sparse --target-dir target/check-xtx
```

For text on a vision-enabled route, use the same projector file and verify identical GPU
weight placement in the startup logs. Match the service's memory lock limit, confirm the
n-gram table is locked before timing, and match the prefill chunk size. Compare both orders
of the cold runs with `python3 tools/compare-xtx.py --with-mmproj BASELINE.jsonl CANDIDATE.jsonl`.
This mode requires the projector flag in both runs and zero images in each request.
The JSONL does not verify projector file identity, placement or memory locking. Check
image reuse separately with `tools/check-image-cache.py --port PORT` on each loopback server.

## Testing on a second XTX

Run `bash tools/pack-xtx.sh` on the build machine. It prints the path to a compressed
archive containing stripped Linux binaries with compiled shaders, four benchmark prompts,
the image cache check and a checksum manifest. It uses its own build directory under
`target/` so later builds can reuse the compiler cache. It never connects to a host.
Transfer only the archive via SSH. Use a fresh directory per build, with a compatible
CPU, glibc, Vulkan loader and Mesa RADV on the test machine.

Keep the [verified model files](../docs/setup.md#get-the-model) in one directory across
runs. Extract the bundle and run the following from the extraction directory on an
idle XTX. Replace the model path. Confirm the selected GPU and check its VRAM use
before the GPU tests. Stop on failure or a GPU reset.

```sh
set -e
sha256sum -c SHA256SUMS
export AMD_ENGINE_MODEL=/path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
export AMD_ENGINE_WORKLOADS="$PWD"
./server --list-devices
./amd-engine quant-check
./bench-env >environment.json
./device-test --ignored --nocapture --test-threads=1 device_and_budgets upload_download_all_heaps arena_alignment axpy_and_subgroups
./load-test --ignored --nocapture --test-threads=1
./server --host 127.0.0.1 --port 18090 --ctx 131072 --kv q8
```

In another shell in the same directory, export the same model and workload variables.
Run `./bench-endpoint --url http://127.0.0.1:18090 --expect-prompt-tokens 1307,19505,407 --out cold.jsonl`.
Keep the manifest with the results. Only compare builds with the same client. Record CPU
and RAM quotas, GPU clocks and any PLE locking warning. Automatic clocks make these
diagnostic runs unsuitable for the release check above.

Stop the server before switching builds. For vision, start a fresh server with
`--mmproj /path/to/projector.gguf` and default image limits, then run
`python3 check-image-cache.py --port 18090`. The client checks repeated and changed
images, cold reads and writes, prefix lengths and deterministic answers. Copy results
off a rented machine before terminating it. Exiting SSH only closes the connection.

### Relative changes on an automatic-clock rental

Keep a reference per rental. Save the exact server and client binaries, source
revision or snapshot, driver and CPU/RAM limits. Keep at least two fresh-server
runs of that build, each with the five seeds above. A cloud snapshot is a JSON
object with `"format": "xtx-cloud-v1"` and a `runs` object mapping each sibling
JSONL filename to its full SHA-256 digest. The private rental results retain both
the polling reference (v1) and the current blocking-wait reference (v2).

```sh
python3 tools/compare-xtx.py --cloud bench/results/cloud-xtx-20261211/xtx-cloud-v2.json NEW.jsonl
```

The client checks the recorded system, settings, workloads, seed order, output
hashes and reference file digests. Check the physical card, driver and quotas
separately. A replacement container or changed system needs a new measurement of
the frozen binary. Preserve the old snapshot to keep the history reproducible.

The percentage is relative to the median of all reference requests for that prompt.
Brackets show the smallest and largest **run medians** seen with the same binary.
The interval describes observed variation and has no statistical confidence level.
Lower first-token latency is better. Repeat changes outside the range in reverse
order with the frozen binary. A cloud comparison returns 0 for comparable data
and 2 for invalid inputs. Only the pinned local check above makes a release decision.

### Fractional CPU quotas

The normal build polls a Vulkan fence between submissions. On a host with less than
one CPU core of quota, that can spend the quota waiting and delay the next submission.
Build a separate bundle with `bash tools/pack-xtx.sh --blocking-wait`, or build only the
server with `cargo build --release --locked -p server --features gpu/blocking-wait`.
This selects `vkWaitForFences` at compile time. The bundle records the choice in
`wait-policy.txt`. Leave the option off on the development XTX.

Keep the wait policy constant when testing other changes. Record the change in
`nr_throttled` and `nr_periods` from `/sys/fs/cgroup/cpu.stat` across the measured
requests. These counters cover the whole cgroup. The engine's reported fence waits
are wall time on the host, including scheduler delays. They cannot establish GPU
execution time in isolation.
