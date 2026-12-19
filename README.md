# MAD-Engine · MiniCPM-V 4.7

The MiniCPM branch of MAD-Engine: MiniCPM-V 4.7 35B A3B (`qwen35moe`) served on AMD RDNA3 over
Vulkan, with the DSpark drafter for speculation and the canvas vision tower for images. An
OpenAI-compatible HTTP server (`/v1/chat/completions`, `/v1/models`), greedy-exact under
speculation, CPU reference parity-checked against llama.cpp.

Target card: RX 7900 XTX (24 GB). The IQ4_XS model is 18.7 GB, the DSpark drafter (Q8_0) 424 MB,
the canvas tower ~1 GB of device weights.

## Files

Put the three GGUFs at the repo root (the scripts expect these names):

- `MiniCPM-V-4_7-35B-A3B-IQ4_XS.gguf` — the model
- `dspark-MiniCPM-V-4_7-35B-A3B-Q8_0.gguf` — the drafter (speculation; omit for no speculation)
- `mmproj-model-f16.gguf` — the vision tower (omit for text only)

## Starting the server

The smoke script builds, starts the server, checks `/v1/models`, sends one text and one image
request, then stops it:

```
./scripts/serve-minicpm.sh              # build → start → two requests → stop (~8 min first time)
SERVE_KEEP=1 ./scripts/serve-minicpm.sh   # leave it running on PORT (default 8090), prints the pid
PORT=8092 ./scripts/serve-minicpm.sh      # another port
SRV_ARGS="--round-log /tmp/rounds.jsonl" ./scripts/serve-minicpm.sh   # extra server args
```

Manually, the same thing the script runs:

```
cargo build --release
./target/release/amd-engine-server \
  --model MiniCPM-V-4_7-35B-A3B-IQ4_XS.gguf \
  --mmproj mmproj-model-f16.gguf \
  --drafter dspark-MiniCPM-V-4_7-35B-A3B-Q8_0.gguf \
  --ctx 4096 --port 8090 --preload
```

`--preload` loads the weights at start (~3 s warm); without it the first request pays the load.
`--print-config` prints the effective configuration (engine, batch, coalesce, ctx, …) and exits —
host-only, no card needed. `--help` lists everything; the Qwen4-only knobs (`--spec`, `--suffix`,
`--park`, …) are refused on this route rather than ignored.

## Context

`--ctx` runs 1 to 262,144 — the model's native context (the scripts keep the 4096 default;
override with `CTX=65536` or `SRV_ARGS="--ctx 65536"`). How much actually fits is the card's
budget check at load, which fails the boot fast with `need`/`free`: the trunk arena costs ~22
KB/token, the drafter's KV ~10 KB/token, and on the measured card (6.0 GiB free after the
weights) the practical ceiling is ~160K with `--drafter` and ~225K without it. Beyond ~16K the
decode slows with the context — the attention is dense O(ctx) and the drafter scans the whole
history each round. A full 256K needs tiered (host-offloaded) KV or q8 KV, which this route does
not have yet (research/01 §25).

## The control center (TUI)

The server has the same terminal control center as the main MAD-Engine: a redrawn screen with the
live decode rate, cumulative tokens, the request in flight, the context window's fill, the model
and tower state, and a 3×2 history grid (GPU load, VRAM, card power, window fill, decode rate,
junction temperature).

It runs by default when both stdin and stdout are a terminal; `--hud` forces it, `--no-hud`
disables it (the scripts pass `--no-hud` — they pipe the server's output). Hotkeys: `d` debug
panel, `g` history grid, `h` help, `q` hide/show (the server keeps running), `x` graceful
shutdown, `+`/`-`/`0` frame scale, `<`/`>` chart zoom.

To watch it work, start the server by hand (above) in a terminal — or keep the smoke server up
with `SERVE_KEEP=1` and drop `--no-hud` via `SRV_ARGS`:

```
SRV_ARGS="--hud" SERVE_KEEP=1 PORT=8090 ./scripts/serve-minicpm.sh
```

## Benchmarking

```
./scripts/bench-minicpm.sh                                   # text + canvas, 5 seeds, n=256
MODES=text SEEDS=5 N=512 ./scripts/bench-minicpm.sh         # one mode, deeper
SRV_ARGS="--batch 4" MODES=concurrent CONCUR=8 ./scripts/bench-minicpm.sh   # batching
```

Modes: `text`, `canvas`, `multiturn` (prefix-cache hits), `concurrent` (parallel aggregate — the
batching mode). Results land in `bench/results/minicpm-*.jsonl` with the commit, model hashes and
driver state on the first line.

Key knobs for speed: `--batch N` (1–4; requests that arrive together decode in one interleaved
forward per round) and `--coalesce MS` (after the first arrival the drain waits up to MS per slot
so a burst packs the first batch; default 8 with `--batch > 1`, `0` = start at once — measured
326 → 391 tok/s aggregate at CONCUR=8, research/01 §23).

## Development

- `./check.sh` — build + tests + lint.
- `tools/lint-lines.sh` — the 400-line cap with a ratchet baseline (`--update` rewrites it).
- `research/01-minicpmv47-spec.md` — the design and the measurement log: every phase, every
  on-card run, every reverted experiment (§16's 6-column window, §17's adaptive ladder, §20's
  batched drafter arithmetic, §23's coalescing window). §24 is the open one: the drafter-path
  measurement plan, the GPU round profile.