# Benchmark workloads (TODO B3)

`bench-endpoint --prompts NAME,…` looks a name up here (`NAME.json`, then `NAME.txt`); a name with a `/` is
the path of a file, and `AMD_ENGINE_WORKLOADS` names a directory that is searched first. All files of the
protocol are in this directory, so a clone can run the benchmark as it is:

    cargo run --release -p benchrun --bin bench-endpoint -- --prompts copy,long,reason

against a server on port 8090 (`--url` for another one). `novel.txt` is the warm-up request sent before the
measured ones (`--no-warmup` skips it and does not need the file); `doc.txt` is the tool result of
`examples/bench.rs --two-turn`. Every run records path, size and SHA-256 of each
workload in its JSONL block (`run.workloads`). Sampling is always the protocol's (`bench/PROTOCOL.md`):
512 tokens, temp 1.0, top_p 0.95, top_k 20, seed 1 … 5, `cache_prompt: false`.

## Populated depth (one user message, thinking at the template default `high`)

Rendered prompt tokens, from `amd-engine render` and the server's own count (`--test http bench_workloads`):

| Name | Tokens | Source |
| --- | ---: | --- |
| `reason` | 407 | a logic puzzle written for the benchmark |
| `copy` | 1,307 | a Python module written for the benchmark, to be returned with type hints (the "1K" point) |
| `multilingual` | 269 | hand-written for TODO N5: eight identifiers in eight languages (模型, 양자화, квантование, Genauigkeit, نموذج, βελτιστοποίηση, 🦈, θ₁) that the answer must quote exactly — draft acceptance and tok/s on rare tokens, beside copy / long / reason |
| `long` | 19,505 | one source file of llama.cpp's HTTP server (the "16K" point; kept instead of a new 16K file because the llama.cpp baseline has it) |
| `long80k` | 65,291 | several source files of llama.cpp's server (the "64K" point) |
| `long128k` | 127,998 | `tools/build-long128k.py` (llama.cpp memory / KV cache / batch / context source at 7466702, cut at a line to 128,000 tokens): 3,074 tokens of room at 131072 |
| `long250k` | 249,978 | `tools/build-long128k.py 250000` (the same files, then graph, model, sampler and loader source at the same commit): for a context of 262144 (TODO T4), 12,166 tokens of room |
| `copy-manifesto` | 1,328 | the first reconstruction, kept as a variant: the Communist Manifesto as the copy task — what B7-20261210-051932 ran |
| `reason-tanks` | 410 | the first reconstruction, kept as a variant: the water-tank / pipes puzzle |
| `long-rfc9110` | 20,043 | the first reconstruction, kept as a variant: RFC 9110 cut out to a line |
| `long80k-kv` | 65,288 | the first reconstruction, kept as a variant: llama.cpp memory / KV cache / batch / context source |

The four canonical files were reconstructed on 2026-12-10 after the originals were lost; the first
reconstruction is kept as the suffixed variants (above), and the reference baseline B7-20261210-051932 ran
on those. In the variants: `long-rfc9110.txt` is RFC 9110 cut out to a line, `long80k-kv.txt` is the
llama.cpp working tree (HEAD `0c602eb62`; the pinned commit `7466702` is absent from the clone) cut at a
line, `copy-manifesto.txt` and `reason-tanks.txt` are hand-written. The counts above are the rendered
counts of the files, so numbers from before 2026-12-10 are not comparable on the same tokens.

## Qwen Code requests (replayed as captured)

Captured by `tools/capture-qwen-workloads.sh` from Qwen Code 0.29.5 with the user's `~/.qwen` setup (system
prompt, skills list, 10 tools in `--approval-mode yolo`). The model's side was scripted
(`qwen-session/script.json`): the task in `qwen-session/project` (one planted bug, two failing tests) is
solved in 5 turns — run the tests, read the file, edit, run again, summary. Qwen Code ran the tools for real,
so the tool results in the history are real output. The runner keeps `messages`, `tools`,
`chat_template_kwargs` (`enable_thinking: true`) and `reasoning_effort` (`high`), drops `stream` and replaces
`model`, `max_tokens` (the client sent 32,768) and the sampling.

| Name | Tokens | What the model has to do |
| --- | ---: | --- |
| `qwen-toolcall` | 10,534 | turn 1: system prompt + tools + task → think, then a tool call |
| `qwen-patch` | 12,549 | turn 3: test output and the 140-line file are in the history → think, then the `edit` call with the patch |
| `qwen-memory` | 8,405 | the managed-memory subagent Qwen Code starts after every answer (own system prompt, 5 tools, thinking on): a real cost of each turn |

The scripted replies are not the model's own words, so the history is plausible, not sampled. Generation
is still 512 tokens of the real model on that context; with thinking on, most of them are reasoning. Rerun
the script after a Qwen Code update and compare (`_workload.source` names the version).

## Two-turn mode (TODO B7)

`bench-endpoint --two-turn` runs per seed a cold turn 1 (`cache_prompt: true`, `--n1` tokens of room, default
8,192, so the answer can end by itself), then turn 2 = turn 1's request + the answer as the server returned it
(`content`, `reasoning_content`, `tool_calls`) + one `tool` message per tool call (content `--tool-result
FILE`) or, without tool calls, a user follow-up (`--followup TEXT`), on the server's warm prefix. A
`cache_prompt: false` request before each turn 1 drops the live sequence so turn 1 starts cold.
`qwen-toolcall.result.txt` is the real tool result of turn 1 in the captured session (the `unittest` output,
first `tool` message of `qwen-patch.json`). The chat template keeps the whole turn-1 prompt as the prefix of
turn 2 (`amd-engine render`: 10,534 of 10,534 tokens for `qwen-toolcall`) and keeps the last answer's
reasoning, so `cache_n` of turn 2 shows how much of the generated text the server reused as well.
