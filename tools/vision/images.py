#!/usr/bin/env python3
"""Deterministic test images for the vision oracle (TODO V2): PNG + raw RGB into the directory given as argv[1]."""
import math
import sys
from pathlib import Path

from PIL import Image, ImageDraw


def scene(w, h, seed):
    """Gradient background, shapes, text and a noisy band: edges, flat areas and high frequencies in one image."""
    img = Image.new("RGB", (w, h))
    px = img.load()
    s = seed * 2654435761 % 2**32
    for y in range(h):
        for x in range(w):
            r = int(255 * x / max(1, w - 1))
            g = int(255 * y / max(1, h - 1))
            b = int(127.5 + 127.5 * math.sin((x + 2 * y + seed) / 9.0))
            if y > h * 3 // 4:  # noisy band (xorshift)
                s ^= (s << 13) & 0xFFFFFFFF
                s ^= s >> 17
                s ^= (s << 5) & 0xFFFFFFFF
                r, g, b = s & 255, (s >> 8) & 255, (s >> 16) & 255
            px[x, y] = (r, g, b)
    d = ImageDraw.Draw(img)
    d.rectangle([w // 8, h // 8, w // 2, h // 2], fill=(220, 30, 30), outline=(255, 255, 255))
    d.ellipse([w // 2, h // 5, w * 7 // 8, h * 3 // 5], fill=(30, 60, 220), outline=(0, 0, 0))
    d.line([0, h - 1, w - 1, 0], fill=(250, 240, 20), width=max(1, w // 100))
    d.text((w // 6, h // 6), "AMD 7900", fill=(255, 255, 255))
    return img


CASES = {  # name: (width, height, seed)
    "sq768": (768, 768, 1),      # 48 x 48 patches: no resize, position table used as is
    "wide1000": (1000, 620, 2),  # bicubic downscale to 992 x 608
    "small100": (100, 60, 3),    # below min pixels: upscaled
    "hd1920": (1920, 1080, 4),   # the route's case with min = max = 1024 tokens
    "tall300": (300, 900, 5),    # ny > nx
}

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
for name, (w, h, seed) in CASES.items():
    img = scene(w, h, seed)
    img.save(out / f"{name}.png")
    (out / f"{name}.rgb").write_bytes(img.tobytes())
    print(name, w, h)
