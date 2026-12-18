#!/usr/bin/env python3
"""Deterministic test clips for the video oracle (TODO AV3): raw RGB frames into the directory given as argv[1].

Every size is a multiple of 32 inside the video pixel budget, so mtmd asks for the frames as they are
(the oracle's decoder does not scale). <name>.rgb holds n frames of w x h x 3 bytes; <name>.txt "w h n fps".
"""
import math
import sys
from pathlib import Path

from PIL import Image, ImageDraw


def frame(w, h, i, n, seed):
    """Gradient that drifts with time, a square that crosses the frame, a bar whose height is the frame index."""
    img = Image.new("RGB", (w, h))
    px = img.load()
    for y in range(h):
        for x in range(w):
            r = int(255 * x / max(1, w - 1))
            g = int(255 * y / max(1, h - 1))
            b = int(127.5 + 127.5 * math.sin((x + 2 * y + seed + 5 * i) / 9.0))
            px[x, y] = (r, g, b)
    d = ImageDraw.Draw(img)
    s = max(4, min(w, h) // 3)
    x0 = (w - s) * i // max(1, n - 1)
    d.rectangle([x0, h // 4, x0 + s, h // 4 + s], fill=(220, 30, 30), outline=(255, 255, 255))
    d.rectangle([w - 4, h - 1 - (h - 1) * i // max(1, n - 1), w - 1, h - 1], fill=(20, 240, 60))
    return img


CLIPS = {  # name: (width, height, frames, fps, seed)
    "pairs3": (160, 96, 24, 8.0, 1),    # 3 s: 6 sampled frames, 3 pairs of 5 x 3 embeddings
    "odd5": (96, 128, 20, 8.0, 2),      # 2.5 s: 5 sampled frames, the last one alone; ny > nx
    "limit768": (64, 32, 800, 2.0, 3),  # 400 s: 800 frames wanted, the limit keeps 768 (384 pairs of 2 x 1)
    "big4": (384, 256, 16, 8.0, 4),     # 2 s: the lower limit of 4 frames, 2 pairs of 12 x 8
}

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
for name, (w, h, n, fps, seed) in CLIPS.items():
    with open(out / f"{name}.rgb", "wb") as f:
        for i in range(n):
            f.write(frame(w, h, i, n, seed).tobytes())
    (out / f"{name}.txt").write_text(f"{w} {h} {n} {fps:g}\n")
    print(name, w, h, n, fps)
