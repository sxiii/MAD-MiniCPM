#!/usr/bin/env python3
"""Build bench/workloads/long128k.txt: a prompt near the 131072 context with room to generate (TODO B3b).

    tools/build-long128k.py [TARGET_TOKENS]      (default 128000 rendered prompt tokens)

A target above 128000 (TODO T4: 250000 for a context of 262144) appends more source files after the same
ones and writes bench/workloads/long<TARGET / 1000>k.txt; the first 127,9xx tokens are long128k's text without its closing fence.

Same shape as bench/workloads/long80k.txt (an instruction, then llama.cpp C++ source in one code block),
but the KV cache / memory / batch / context files of ~/llama.cpp at a pinned commit, read with
`git show` (the working tree is never touched). The text is cut at a line boundary so that the prompt,
rendered as one user message by the engine's template (`amd-engine render`, CPU only), has
TARGET_TOKENS tokens: 131072 - 128000 leaves 3,072 for the 512 generated tokens and the template.
"""
import json
import pathlib
import subprocess
import sys

LLAMA = pathlib.Path.home() / "llama.cpp"
COMMIT = "746670222e6df3253a8e48b1cfbfb4d3287a8941"  # ~/llama.cpp HEAD on 2026-12-07
FILES = [
    "src/llama-memory.h", "src/llama-kv-cells.h", "src/llama-kv-cache.h", "src/llama-kv-cache.cpp",
    "src/llama-kv-cache-iswa.h", "src/llama-kv-cache-iswa.cpp", "src/llama-memory-recurrent.h",
    "src/llama-memory-recurrent.cpp", "src/llama-memory-hybrid.h", "src/llama-memory-hybrid.cpp",
    "src/llama-batch.h", "src/llama-batch.cpp", "src/llama-context.h", "src/llama-context.cpp",
]
# appended for targets above 128000 (graph, model, sampler, loader: ≈ 620 KB more)
FILES_MORE = [
    "src/llama-graph.h", "src/llama-graph.cpp", "src/llama-model.h", "src/llama-model.cpp",
    "src/llama-sampler.cpp", "src/llama-model-loader.cpp",
]
INTRO = (
    "Below are C++ source files from llama.cpp (memory, KV cache, batch splitting and the context). "
    "Write a concise developer guide in markdown: (1) a table of the 25 most important functions/methods "
    "with a one-line description each, (2) a walkthrough of how one decode call flows through this code "
    "from llama_decode to the KV cache update, (3) the five most likely places a bug could hide and why. "
    "Quote short code snippets where useful.\n\n```cpp\n"
)
REPO = pathlib.Path(__file__).resolve().parent.parent
CLI = REPO / "target/release/amd-engine"
OUT = REPO / "bench/workloads/long128k.txt"


def tokens(text: str) -> int:
    req = json.dumps({"messages": [{"role": "user", "content": text}]})
    r = subprocess.run([str(CLI), "render"], input=req, capture_output=True, text=True, check=True)
    return int(r.stdout.rsplit("\n---\n", 1)[1].split(" tokens", 1)[0])


def main() -> None:
    target = int(sys.argv[1]) if len(sys.argv) > 1 else 128000
    files = FILES + (FILES_MORE if target > 128000 else [])
    out = OUT if target <= 128000 else OUT.with_name(f"long{target // 1000}k.txt")
    lines = []
    for f in files:
        src = subprocess.run(["git", "-C", str(LLAMA), "show", f"{COMMIT}:{f}"],
                             capture_output=True, text=True, check=True).stdout
        lines.append(f"// ---- {f} ----\n")
        lines.extend(src.splitlines(keepends=True))
    text = lambda n: INTRO + "".join(lines[:n]) + "```\n"
    if tokens(text(len(lines))) < target:
        sys.exit(f"all {len(files)} files give fewer than {target} tokens: add files")
    lo, hi = 0, len(lines)  # tokens(text(lo)) <= target < tokens(text(hi))
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if tokens(text(mid)) <= target:
            lo = mid
        else:
            hi = mid
    out.write_text(text(lo))
    print(f"{out}: {lo} of {len(lines)} lines, {len(text(lo))} bytes, {tokens(text(lo))} rendered tokens")


if __name__ == "__main__":
    main()
