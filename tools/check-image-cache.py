#!/usr/bin/env python3
"""Exercise a fresh single-sequence loopback server started with --mmproj.

Uses two little solid-colour BMP fixtures. The model sees the same text and image
geometry on every request. Only the pixels and cache_prompt change.
"""

import argparse
import base64
import hashlib
import http.client
import json
import struct


def fixture(rgb):
    # 32x32, 24-bit BMP with rows already padded to a multiple of four bytes.
    pixels = bytes(reversed(rgb)) * (32 * 32)
    header = struct.pack("<2sIII", b"BM", 54 + len(pixels), 0, 54)
    info = struct.pack("<IiiHHIIiiII", 40, 32, 32, 1, 24, 0, len(pixels), 0, 0, 0, 0)
    return "data:image/bmp;base64," + base64.b64encode(header + info + pixels).decode()


def request(port, image, reuse):
    content = [
        {"type": "image_url", "image_url": {"url": image}},
        {
            "type": "text",
            "text": "Which colour fills this image? Answer with one word.",
        },
    ]
    body = {
        "model": "amd-engine",
        "messages": [{"role": "user", "content": content}],
        "max_tokens": 16,
        "temperature": 0,
        "seed": 1,
        "thinking_budget_tokens": 0,
        "cache_prompt": reuse,
    }
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    try:
        conn.request(
            "POST",
            "/v1/chat/completions",
            json.dumps(body),
            {"Content-Type": "application/json"},
        )
        response = conn.getresponse()
        data = json.loads(response.read())
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status} {data}")
        return data
    finally:
        conn.close()


def check(port):
    red = fixture((255, 0, 0))
    blue = fixture((0, 0, 255))
    answers = {}
    rows = {}
    # Start cold to catch writes, then go cold again to catch reads.
    for label, colour, image, reuse, encoded in [
        ("cold", "red", red, False, 1),
        ("prime", "red", red, True, 1),
        ("repeat", "red", red, True, 0),
        ("change", "blue", blue, True, 1),
        ("bypass", "blue", blue, False, 1),
        ("return", "red", red, True, 0),
    ]:
        result = request(port, image, reuse)
        t = result["timings"]
        msg = result["choices"][0]["message"]
        answer = msg.get("content") or ""
        cached = t["cache_n"]
        total = cached + t["prompt_n"]
        row = {
            "step": label,
            "colour": colour,
            "reuse": reuse,
            "prompt": total,
            "cached": cached,
            "encoded": t["image_encoded_n"],
            "prefix": t["prefix_n"],
            "ttft_ms": t["ttft_ms"],
            "sha256": hashlib.sha256(answer.encode()).hexdigest(),
        }
        print(json.dumps(row), flush=True)
        if t["image_n"] != 1 or row["encoded"] != encoded or (not reuse and cached):
            raise ValueError(f"{label} unexpected cache use")
        if not answer.strip() or answers.setdefault(colour, answer) != answer:
            raise ValueError(f"{label} empty or changed answer")
        if (
            total != result["usage"]["prompt_tokens"]
            or total != rows.get("prime", row)["prompt"]
        ):
            raise ValueError(f"{label} inconsistent prompt length")
        rows[label] = row
    if rows["repeat"]["cached"] != rows["prime"]["prompt"] - 1:
        raise ValueError("the identical image prompt did not resume at the last token")
    if rows["change"]["prefix"] >= rows["repeat"]["cached"]:
        raise ValueError("the prefix matched across a changed image")
    if answers["red"] == answers["blue"]:
        raise ValueError(
            "identical answers for different colours, inspect vision output"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8090)
    check(parser.parse_args().port)
