# Radeon kernel sweeps

The tuner measures the Qwen4-35B-A3B UD-IQ4_XS two-shard model on RADV. The default target is the RX 7900 XTX.
It never edits clocks, writes runtime settings or changes a server. Nothing in the engine reads a results file.

## Run

Use Python 3.11+, Vulkan tools, RADV and the normal release build dependencies with GNU strip.
Use the normal model and workload locations or set `AMD_ENGINE_MODEL` to shard one and
`AMD_ENGINE_WORKLOADS` to the directory containing `long.txt`. Run only on an idle card.
The local mode checks for power level `high`. Use `--card cardN` if your XTX is not card1.

```sh
tools/tune.sh --dry
tools/tune.sh --out bench/results/KT-local
tools/tune.sh --only windows --out bench/results/KT-local
python3 -m unittest discover -s tools/tune
```

The same command resumes completed jobs. Use a fresh directory for independent measurements.
See [manifest.tsv](manifest.tsv) for family names. `windows` interleaves distinct K5, K5b, K6,
K10 and Z1 settings. Use `--only ma` for the separate split-sequence control. The default plan
lists 39 jobs. It skips GEMM follow-ups if no form wins twice and adds two tests for each
qualifying window or prefill finalist. A dry run only reads the plan.

The combined `windows` run compares every logit and residual word at widths 1–4 with
the original on a common prefix before timing. The `lanes` and `all` controls change
the reduction order and stay outside the exact comparison and promotion rule.

## Decode window GDN sweep

Use `--only delta` for the decode kernel and `--only gdn` for the separate prefill kernel.
Build the archive on the host. Unpack it and run the measurements on the idle rented XTX.

```sh
tools/tune.sh --cloud --bundle target/delta.tar.gz
# On the rental, inside the extracted archive
tools/tune.sh --cloud --bin bin --only delta --out delta-results
```

The tuner builds the benchmark binaries with `engine/kernel-tuning`. Normal builds omit
the pipeline cache, shape switch and `GDN_WIN` override for this experiment. Decode uses
one wave32 reduction per row. The sweep changes threads per group (32, 64, 128, 256)
and rows per wave (2, 4, 8, 16). `128x8` duplicates the default geometry as a control.
Both regular windows and a standalone flush use the selected delta grid.
Three more candidates (`norm256`, `norm512`, `norm1024`) vary only the gated RMS
normalization of the verify window. They group two, four or eight complete heads
per workgroup and preserve the four wave32 sums per head. These trials use the
original delta kernel. Flush has no normalization dispatch.

Each process compares logits and residuals with the original shader across seven windows
(19 columns, including rejected tokens). After warmup, eight rounds alternate the order
of the candidates. Each round measures five windows per width after a discarded window.
`delta.tsv` lists the four widths by process. A negative paired delta means less GPU time.
The 3-column saving must reach 0.5% and the 1-column delta must be nonpositive in each
process. The fastest qualifying shape gets the full `mv_cols` and `window_vs_steps` checks.
Other eligible shapes stay marked `needs-bits`. No switch is applied to a serving process.

## Q8 accuracy diagnostic

Build the engine library test executable locally without running it.

```sh
cargo test --release --locked -p engine --lib --features gpu/blocking-wait,engine/kernel-tuning --no-run
```

Copy a stripped copy of the printed test binary to the R9700 rental as
`engine-tests`. With the model and workload paths set, run on the rental only.

```sh
for offset in 0 4096; do
    PF_F16=1 PF_MAX_TOK=2048 KT_TEXT=long KT_OFFSET=$offset ./engine-tests \
        --ignored --test-threads=1 --nocapture --exact decode::prefill::tune::quality::q8_paths
done
```

Each offset starts a fresh sequence. The test compares next-token distributions
over 128 positions after 2,624 prompt tokens and requires identical Q8 logits
for two chunk sizes. The printed accuracy metrics are diagnostic. Run the
separate `kv_q8_vs_f16` and prefill tests for their release thresholds.

## Decode attention sweeps

Use `--only sparse,score` with the same archive workflow. Either family can run alone.
Both preserve wave32 reductions, the 64-cell partials and the original accumulation order.
The benchmark uses a 131,072-token context with an untiered Q8 cache. Normal builds omit
the trial pipelines and ignore `ATTN_GRID`.

| Family | Layout | Control | Initial prefill |
|---|---|---|---:|
| `sparse` | `s<threads>x<ahead>` with 64, 128 or 256 threads and 0, 2 or 4 value cells loaded ahead | `s64x0` | 4,096 |
| `score` | `i<threads>x<blocks>` with 64, 128 or 256 threads and 4, 8 or 16 blocks per wave | `i256x8` | 65,536 |

The tuner first compares raw Q8 partials on 36 synthetic cases per sparse shape and raw
indexer scores on 40 cases per scoring shape. Use `--only sparse-bits,score-bits` for just
these checks. Each timing process then fills the cache from the long workload, cycling
the tokens for deeper contexts. After four more tokens it compares every logit and
residual at widths 1–4 against the original on the same prefix. A mismatch stops the run.
This tests the regular scoring grid. The separate deep tiered `attn_score_win` path and
the ring and slot sparse kernels are outside these sweeps.

`sparse.tsv` and `score.tsv` give paired changes by width and process. The rule and
finalist checks match the GDN sweep above. Use `ATTN_GRID=base` or a single qualifying
layout in the same `engine/kernel-tuning` benchmark build for end-to-end comparisons.

## Index selection and expert routing

Use `--only topk,route` to run the synthetic checks and two alternating window sweeps
per family, or `--only topk-bits,route-bits` for the synthetic checks alone.

* `topk` tests wave32 and wave64 with score loads grouped in batches of 4, 8, 16 or 32.
  The ordinary indexer handles at most 32,768 blocks. Each layout must match every
  selected index, count and untouched output word in 180 CPU-reference cases before
  the 65,536-token prefill. The control is `ATTN_GRID=t32x8`. The wide and sliced
  indexers retain their original kernels.
* `route` preserves the wave32 softmax and weight sums. `MOE_GRID=r1` reduces the
  eight wave winners once per expert. `MOE_GRID=r2` collects eight experts per wave
  and merges the resulting 64 candidates in one wave. Both check 256 rows against
  the original ids and weight bits. A CPU check verifies the ordering, ties and
  normalized weights. The window sweep starts with a 4,096-token prefill.
  The prefill router always keeps its original kernel.

Each timing process compares the full logit and residual buffers before timing.
The same paired rule selects at most one finalist per family. The runner records
`topk.tsv` and `route.tsv` alongside the ordinary window results. Serving comparisons
use a fresh test server per setting. The two overrides exist in tuning builds only.

## Testing the Q8 chunk-boundary fix

All three modes use each query's own ordered selection from the first round
where top-k can omit blocks. Older `paired` runs used unions for sparse queries too.

| Tuner option | Measurement key | Dense Q8 queries |
|---|---|---|
| Default | `dense-pairs` | Share every partial, including the boundary. This preserves released outputs but can fail the irregular split. |
| `--causal` | `causal` | Share complete 128-cell partials. Compute each boundary separately so the first query never reads a value visible only to the second. |
| `--independent` | `independent` | Disable pairing even in dense rounds. |

Use the same option when building and running an archive. The runner checks
the mode and records it in the measurement key. Use separate output directories
and archives. The corresponding engine features are `causal-prefill` and
`independent-prefill`. Both can change seeded output relative to the default.

```sh
tools/tune.sh --cloud --independent --bundle target/xtx-independent.tar.gz
# In the unpacked independent archive on the rental
tools/tune.sh --cloud --independent --bin bin --only pad,deep,prefill-profile --out results-independent

# Local fixed-clock test of the opt-in boundary correction
tools/tune.sh --causal --only gu,gdn,sort --out bench/results/KT-causal
```

`pad` compares a 2,048 + 256 split with irregular subchunks. `deep` holds the first 2,048
tokens fixed and splits the last 256 at position 2,149. Both compare all 2,304 residuals and
the logits and two draft tokens at each of 16 following positions. The earlier all-paired build
failed these checks on both the XTX and R9700. A failure remains visible in the report.

## Prefill workgroups

Each sweep compares all 2,048 residual rows byte for byte before timing eight
alternating rounds in two processes. A paired saving of at least 1% in both
processes qualifies a layout for automatic `pad` and `deep` checks. Both checks
must pass on the reference and on that layout in isolation. The tuner records
the layout as `verify` at fixed clocks only after all four checks pass.
Use the overrides below in a standalone test or server built with
`engine/kernel-tuning`. Leave them unset for the control. Normal serving builds
use the original workgroups.

* `--only gu` tests 64 and 128 threads against 256 in the fused IQ4_XS expert
  gate and up projections (`PF_GU_WG`). Each pair of waves still computes 16 rows
  in the original WMMA order. `--only gu-bits` runs just the comparison of the
  packed f16 tiles on 256 experts for runs of 16 through 128 tokens in steps of 16.
* `--only gdn` tests 32, 64, 256 and 512 threads against 128 in the GDN recurrence
  (`PF_GDN_WG`). Each workgroup size keeps wave32 and eight rows per wave.
* `--only sort` tests 256, 512 and 1,024 threads per workgroup against the original
  single-group sort (`PF_SORT_WG`). Each expert gets one, two or four threads.
  They count contiguous ranges of complete 16-slot blocks, then prefix those
  counts in input order. The test checks both slot maps, padding and the expert
  work list against a CPU sort for 32 inputs per layout.

## Automatic clocks on a rented Radeon

Build the archive on a trusted machine. The archive contains stripped release test binaries,
shaders, the tuner and the public long workload. Supply the two model shards separately.
The remote OS must be binary compatible. These commands create and use a blocking-wait
build, intended for CPU-limited hosts. The normal local build uses polling.

```sh
tools/tune.sh --cloud --bundle target/xtx-tune.tar.gz
# In an empty directory on the test host, after copying your own archive
tar -xzf xtx-tune.tar.gz
tools/tune.sh --cloud --bin bin --out results
```

For the Radeon AI PRO R9700 on card0, use the same cloud bundle and run
`tools/tune.sh --cloud --gpu r9700 --card card0 --bin bin --out results-r9700`.
The tuner checks both the Vulkan device name and PCI address. The shader screen
uses the matching RADV family (GFX1201 for R9700, Navi31 for XTX).

`--cloud` requires automatic clocks. Treat results as diagnostic. Confirm on a local card
at fixed clocks before proposing any change. Never mix results from different machines.
Use only your own trusted binaries and results directories. The checksums detect changes
on resume and do not authenticate a remote host.

## Checkpoints

The tuner validates the GPU, available VRAM, driver, pipeline cache UUID, model hashes,
prompt, kernel tree, test artifacts, scripts and sweep manifest. The model check reuses the
local digest cache for an unchanged size and modification time. The resource screen uses
the same shaderstats example as `tools/shaderstats.sh` on the selected RADV null device.
It filters spills, scratch and shared memory over 32 KiB before timing. A reference or pack
rejection stops the run. The card lock coordinates tuners under the same user account.

Create `STOP` in the output directory to stop before the next job. Remove that file to resume.
An interrupted test leaves `IN_PROGRESS` and a partial log. Inspect both before clearing
the marker for a safe retry. Stop on any device loss or reset. A completed numerical mismatch
in `prefill_pad` leaves a checksummed `.failed` result, blocks prefill recommendations and
returns a nonzero exit after the remaining diagnostics. Retest a failure in a fresh directory.

## Interpret results

```sh
tools/tune-report.py bench/results/KT-local
tools/tune-report.py bench/results/KT-old/winners.tsv bench/results/KT-local/winners.tsv
tools/tune-report.py bench/results/K6-20261208/shapes.txt
```

* `winners.tsv` shows timings in microseconds and the measurement key. A chain or packing win
  is only a lead. The three-column window must improve by at least 0.5% in both processes
  with no one-column loss. The tuner excludes changes to reduction order. It runs `mv_cols`
  and `window_vs_steps` with each finalist. These compare column counts and steps
  within the setting. Review against the reference before changing a default.
* A GEMM finalist goes through two processes of eight alternating pairs on the same
  2,048-token prompt with the Q8 cache. Each process compares all residual bytes during
  warmup. The median paired saving must reach 1% in both processes and both boundary cases
  must pass on both the reference and the candidate. `blocked-bits` includes failures on the unchanged baseline.
* `verify` means ready for review. `repeat-pinned` requires another measurement at high clocks.
  `keep` means the replacement rule failed even if one median improved.
* `kernels.tsv` ranks the measured costs within each phase by potential saving at 10%.
  A dash means no knob in this sweep. `ablation.tsv` gives three-column differences with one
  family omitted at a time. These differences overlap and should not be summed.
* Historical K6 replay needs the original high and automatic-clock logs beside `shapes.txt`.
