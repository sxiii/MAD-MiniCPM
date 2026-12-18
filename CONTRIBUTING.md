# Contributing

The RX 7900 XTX is the performance target for Qwen4-35B-A3B. Reports from other RDNA3
cards are useful, especially when testing experimental host expert placement.

## Reporting a problem

Please include:

- the output of `amd-engine-server --list-devices` and `amd-engine info`,
- the commit from `amd-engine-server --version`, kernel and distribution,
- the GPU load line with the Vulkan driver, Mesa and build-time glslang versions,
- the command and the complete message; for a failed load, the VRAM in use before it
  (`cat /sys/class/drm/card*/device/mem_info_vram_used`),
- after a GPU reset or hang: the amdgpu lines of `journalctl -k`. Do not repeat the run to see whether
  it happens again; a reset closes the desktop session.

For a benchmark result, attach the `bench/results/endpoint-*.jsonl` the runner wrote: its first line
records the commit, the model files' hashes, the driver and the card's state.
Review the file before sharing. Check labels, workload names and metadata from other servers.
Older files can also include the hostname, full command line and local paths.

## Checking speculative decoding

For [issue #13](https://github.com/Maggus407/AMD-Engine/issues/13), the published fix
uses the same single-column pipeline for unrolled products at all window widths.
The cause on the reporting machine remains unconfirmed.

With both model shards installed and the full 24 GB card free of other models, run
`bash tools/check-spec.sh` from the checkout. Use `AMD_ENGINE_MODEL` and
`AMD_ENGINE_DEVICE` to select the first shard and card. The command checks matrix
products and expert routing, then compares 2,400 tokens of verification windows
against individual steps, including rejected drafts. Expect zero differences.
Report the first failing check and the environment above. Stop after a GPU reset.

## Changes

- `./check.sh` must pass: file length (`tools/lint-lines.sh`), module reachability
  (`tools/lint-mods.sh`), the server's options in the shell scripts (`tools/lint-server-flags.py`),
  `cargo fmt`, clippy without warnings, and the tests that need no GPU.
  During edits, `./check.sh --quick` keeps the style and Clippy checks and filters out 11 slow
  CPU comparisons involving the model, projector or reference tokenizer. Run the default check
  with the relevant fixtures for parity coverage.
- A kernel change is not an improvement until its output matches the CPU reference
  (`crates/reference`) and, if it changes a number format, passes the logit gate
  (`cargo run -p engine --release --example q91b`). Both need the model and a free card; say in the
  pull request which tests you ran and on which card.
- Every risky change gets a switch and keeps the plain path.
- Future quants of this same model must select their kernels at load or command-recording time.
  Keep the existing XTX path and run the [regression check](bench/PROTOCOL.md#xtx-regression-check).
  Hold any change with a repeatable XTX slowdown. Include the CPU parity and logit results for
  each added format. Other models, GPU generations and vendors remain out of scope.
- Reuse of code: llama.cpp (MIT) with attribution in `THIRD-PARTY-NOTICES.md`; nothing from projects
  under a copyleft licence.

## Releases and versioning

The version lives in one place, `workspace.package.version` in `Cargo.toml`, and it is what
`--version`, `/v1/models` and `amd-engine info` report. A release is a tag `vX.Y.Z` on the commit whose
`Cargo.toml` says `X.Y.Z`; pushing the tag is what publishes — the `release` job of
`.github/workflows/ci.yml` checks the tag against `Cargo.toml`, builds the binaries and creates the
GitHub release from that version's changelog section. Cut one with `tools/release.sh X.Y.Z`, which
moves `CHANGELOG.md`'s "Unreleased" section under the version, commits and tags it, and never pushes by
itself (`--check` only checks; `--push` publishes).

### What moves each part

Semver is written for a library's API. This is one model on one card behind an HTTP endpoint, so the
parts that matter are the ones a user can see, script, or **get different tokens from**:

- **MAJOR** — reserved. `1.0.0` means the caveats at the top of the README are gone: it has run on more
  than one card, distribution and Mesa version, the endpoint has been load-tested (today one request at
  a time; parallelism is a phase plan, `TODO.md`'s 2026-12-12 row), and someone else reproduces the
  benchmark numbers. Until then no number is a promise of stability.
- **MINOR (`0.x.0`)** — anything additive, and anything that changes what the engine computes by
  default:
  - a new endpoint, request field, flag or default (`/v1/messages`, `--preload`, `--alias`, `--hud`, …);
  - a new `--ctx` tier, or a K/V or prefill number format that becomes the default. The tokens change:
    the KL gate covers the quality, and the changelog has to say so;
  - **a removed or renamed environment knob** (`PF_*`, `ATTN_*`, `KV_*`, `MVR_*`, `MVD*`, `HC_*`,
    `GDN_*`, `SAMPLE_SEL`, `TOPK_ONE`, `DECODE_SKIP`, …) or a removed CLI flag. People script these;
    they are as much an interface as the endpoint is.
- **PATCH (`0.0.x`)** — the same tokens on the same inputs, faster or fixed: a kernel rewrite behind a
  switch that defaults to the previous form, performance work, tools, tests, documentation. The bar for
  "the same tokens" is this engine's own — `tok_hash` equal over a run, plus the parity tests. A change
  that moves the logits at all is not a patch, however small the diff.

### What is *not* a breaking change, whatever it looks like

- **Speculation depth and margins.** The trunk verifies every draft and the produced tokens are proved
  equal to plain decoding (`spec/accept.rs`, `sampled_speculation_equals_plain_sampling`: 200 seeds ×
  64 tokens, every depth, wrong drafts included). A round that accepts fewer drafts is slower, never
  different.
- **A kernel rewrite the parity tests show bit-identical**, and anything behind an environment switch
  whose default is the previous behaviour.
- **Speed.** Faster is a patch. The number belongs in the changelog either way, with the workload and
  the acceptance rate it was measured at.

### Cadence

Cut a release when the "Unreleased" section is worth reading, not on a calendar. Two days after
`0.1.0` the tree was 123 commits and 20 user-visible changes ahead of it — 14 new server flags, 11 new
knobs, the Anthropic endpoint, the 307,200 / 524,288 / 1,048,576 context tiers, sessions and parking,
the vision tower — and not one flag or knob removed. That is a minor, and `0.2.0` is it.
