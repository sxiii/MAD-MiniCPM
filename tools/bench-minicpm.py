#!/usr/bin/env python3
"""MiniCPM serving benchmark — the A/B tool for the phase-7+ performance work.

Four modes (PROTOCOL.md conventions: warm-up, >=N seeds, min/median/max + acceptance, JSONL out):

  text        single-stream decode, text prompts   -> speculation window width, adaptive depth
  canvas      single-stream decode, image prompt   -> the vision path's decode + tower cost
  multiturn   k-turn conversation, cache_n per turn-> prefix caching / parking (cache_n must rise)
  concurrent  C parallel requests, aggregate tput  -> batching (--seqs); wall time + tok/s

Every request reports the server's `timings`: predicted_per_second (decode), prompt_per_second
(prefill), ttft_ms, draft_n / draft_n_accepted (acceptance), round_ms median, cache_n. Greedy by
default (--temp 0) for a controlled A/B; --temp 1.0 for the baseline protocol's sampling.

  tools/bench-minicpm.py --url http://127.0.0.1:8090 --mode text,canvas --seeds 5 --n 256
"""
import argparse
import concurrent.futures as cf
import json
import statistics
import struct
import subprocess
import sys
import time
import urllib.request
import zlib

# Prompts that generate long, clean answers (no completion traps — see research §13.1).
TEXT_PROMPTS = [
    "Explain how photosynthesis works in detail.",
    "Write a short story about a curious robot.",
    "Describe the history of the internet.",
    "What is 2+2?",
]


def post(url, body, timeout=600):
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"content-type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def metrics(resp):
    t = resp.get("timings", {})
    return {
        "prompt_n": t.get("prompt_n"),
        "predicted_n": t.get("predicted_n"),
        "decode_tps": t.get("predicted_per_second"),
        "prefill_tps": t.get("prompt_per_second"),
        "ttft_ms": t.get("ttft_ms"),
        "draft_n": t.get("draft_n"),
        "accepted": t.get("draft_n_accepted"),
        "round_ms": (t.get("round_ms") or {}).get("median"),
        "cache_n": t.get("cache_n"),
        "image_ms": t.get("image_ms"),
        "finish": (resp.get("choices") or [{}])[0].get("finish_reason"),
    }


def chat(url, messages, n, temp, seed=0):
    return post(
        url.rstrip("/") + "/v1/chat/completions",
        {"messages": messages, "max_tokens": n, "temperature": temp, "seed": seed},
    )


def make_png(w=224, h=224):
    """A 224² gradient with a red square (no PIL), returned as a data: URI."""
    rows = []
    for y in range(h):
        row = b"\x00"
        for x in range(w):
            r, g, b = x * 255 // (w - 1), y * 255 // (h - 1), (x + y) * 255 // (w + h - 2)
            if w // 3 < x < w // 2 and h // 3 < y < h // 2:
                r, g, b = 220, 30, 30
            row += bytes((r, g, b))
        rows.append(row)

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(
            ">I", zlib.crc32(tag + data) & 0xFFFFFFFF
        )

    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(b"".join(rows)))
    png += chunk(b"IEND", b"")
    import base64

    return "data:image/png;base64," + base64.b64encode(png).decode()


def run_text(url, a):
    rows = []
    for prompt in TEXT_PROMPTS:
        for s in range(a.seeds):
            m = metrics(chat(url, [{"role": "user", "content": prompt}], a.n, a.temp, s))
            m.update(mode="text", prompt=prompt[:24], seed=s)
            rows.append(m)
            print(f"  text  {prompt[:24]!r:26} seed {s}: {m['decode_tps']:.0f} tok/s")
    return rows


def run_canvas(url, a):
    uri = make_png()
    rows = []
    for s in range(a.seeds):
        msg = {
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe this image in detail."},
                {"type": "image_url", "image_url": {"url": uri}},
            ],
        }
        m = metrics(chat(url, [msg], a.n, a.temp, s))
        m.update(mode="canvas", prompt="canvas", seed=s)
        rows.append(m)
        print(f"  canvas seed {s}: {m['decode_tps']:.0f} tok/s, image {m['image_ms']:.0f} ms")
    return rows


def run_multiturn(url, a):
    rows = []
    history = []
    for turn in range(a.turns):
        history.append({"role": "user", "content": f"Turn {turn + 1}: tell me a fun fact."})
        resp = chat(url, history, a.n, a.temp, turn)
        m = metrics(resp)
        m.update(mode="multiturn", prompt=f"turn {turn + 1}", seed=turn)
        rows.append(m)
        # Feed the assistant reply back — the standard chat loop. The template renders an
        # assistant message as the generation tail + its content, so the cached conversation
        # (the previous prompt + the generated tokens) becomes a token prefix of this request:
        # the prefix cache (phase 8, item 8) hits on the whole previous conversation. (Without
        # the feedback the template inserts the next user turn where the tail was, and the
        # common prefix stops at the tail — measured, research/01 §15.)
        reply = (resp.get("choices") or [{}])[0].get("message", {}).get("content") or ""
        history.append({"role": "assistant", "content": reply})
        print(f"  turn {turn + 1}: {m['decode_tps']:.0f} tok/s, cache_n={m['cache_n']}")
    return rows


def run_concurrent(url, a):
    def one(i):
        return metrics(
            chat(url, [{"role": "user", "content": TEXT_PROMPTS[i % len(TEXT_PROMPTS)]}], a.n, a.temp, i)
        )

    t0 = time.time()
    with cf.ThreadPoolExecutor(max_workers=a.concurrency) as ex:
        results = list(ex.map(one, range(a.concurrency)))
    wall = time.time() - t0
    total_tok = sum(r["predicted_n"] or 0 for r in results)
    for i, m in enumerate(results):
        m.update(mode="concurrent", prompt=f"par {i}", seed=i)
        m["wall_s"] = wall
        m["aggregate_tps"] = total_tok / wall
    print(f"  {a.concurrency} parallel: {total_tok} tokens in {wall:.1f} s = {total_tok / wall:.0f} tok/s aggregate")
    return results


def summarize(rows):
    by_mode = {}
    for r in rows:
        by_mode.setdefault(r["mode"], []).append(r)
    print("\n=== summary (min / median / max) ===")
    for mode, rs in by_mode.items():
        tps = [r["decode_tps"] for r in rs if r["decode_tps"]]
        dn = sum(r["draft_n"] or 0 for r in rs)
        ac = sum(r["accepted"] or 0 for r in rs)
        ttft = [r["ttft_ms"] for r in rs if r["ttft_ms"]]
        line = f"{mode:11} decode {min(tps):6.1f} / {statistics.median(tps):6.1f} / {max(tps):6.1f} tok/s"
        if dn:
            line += f"  acceptance {100 * ac / dn:4.1f}%"
        if ttft:
            line += f"  ttft {statistics.median(ttft):6.1f} ms"
        cached = [r["cache_n"] for r in rs if r["cache_n"] is not None]
        if mode == "multiturn" and cached:
            line += f"  cache_n {cached}"
        if mode == "concurrent":
            agg = [r["aggregate_tps"] for r in rs if r.get("aggregate_tps")]
            line += f"  aggregate {max(agg):.0f} tok/s"
        print(line)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://127.0.0.1:8090")
    p.add_argument("--mode", default="text", help="comma list of text,canvas,multiturn,concurrent")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--n", type=int, default=256, help="max_tokens per request")
    p.add_argument("--temp", type=float, default=0.0)
    p.add_argument("--turns", type=int, default=4, help="multiturn: conversation length")
    p.add_argument("--concurrency", type=int, default=4, help="concurrent: parallel requests")
    p.add_argument("--no-warmup", action="store_true")
    p.add_argument("--out", help="JSONL output path")
    p.add_argument("--label", default="")
    a = p.parse_args()

    modes = a.mode.split(",")
    env = {"env": True, "url": a.url, "label": a.label, "temp": a.temp, "n": a.n,
           "seeds": a.seeds, "git": subprocess.run(["git", "rev-parse", "--short", "HEAD"],
           capture_output=True, text=True).stdout.strip()}
    all_rows = []
    if not a.no_warmup:
        print("warm-up …")
        chat(a.url, [{"role": "user", "content": "Say ok."}], 32, a.temp)
    for mode in modes:
        print(f"\n== {mode} ==")
        all_rows += {"text": run_text, "canvas": run_canvas, "multiturn": run_multiturn,
                     "concurrent": run_concurrent}[mode](a.url, a)
    summarize(all_rows)
    if a.out:
        with open(a.out, "w") as f:
            f.write(json.dumps(env) + "\n")
            for r in all_rows:
                f.write(json.dumps(r) + "\n")
        print(f"\nwrote {a.out} ({len(all_rows)} rows)")


if __name__ == "__main__":
    main()