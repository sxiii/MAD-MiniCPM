"""Checks that the cold prefill summary cannot silently mix requests."""

import runpy
import unittest
from pathlib import Path

summarize = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "prefill-trace.py")
)["summarize"]


class PrefillTrace(unittest.TestCase):
    def setUp(self):
        engine = {"prefill_chunk_tokens": 2048}
        self.data = [
            {
                "type": "env",
                "run": {
                    "runner": "bench-endpoint",
                    "two_turn": False,
                    "prompts": ["example"],
                    "seeds": [1],
                    "sampling": {"cache_prompt": False},
                    "server": {"entry": {"meta": {"engine": engine}}},
                },
            },
            {
                "type": "row",
                "prompt": "example",
                "seed": 1,
                "prompt_n": 2114,
                "cache_n": 0,
                "prompt_ms": 480,
                "first_decode_ms": 8,
                "timings": {"image_n": 0, "ckpt_ms": 2},
            },
            {"type": "end", "rows": 1},
        ]
        self.full = "pf_trace chunk pos=0 n=2048 pad=2048 wait=400 wall=403 tier=1.5 rec=0.4 submit=0.01"
        self.tail = "pf_trace chunk pos=2048 n=65 pad=128 wait=70 wall=72 tier=1 rec=0.2 submit=0.01"

    def test_components(self):
        row = summarize([self.full, self.full, self.tail], self.data, 1)["example"]
        self.assertEqual(
            (row["full_wait"], row["partial_wait"], row["outside_wait"]), (400, 70, 5)
        )
        self.assertEqual((row["checkpoint"], row["first_decode"]), (2, 8))
        self.data[1]["prompt_n"] = 2049
        self.assertEqual(
            summarize([self.full], self.data, 0)["example"]["partial_wait"], 0
        )

    def test_wrong_request(self):
        for key, value in [("prompt_ms", 300), ("seed", 3), ("prompt", "wrong")]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                row = {**self.data[1], key: value}
                summarize([self.full, self.tail], [self.data[0], row, self.data[-1]], 0)

    def test_bad_trace(self):
        for log in [
            [self.full],
            [self.tail, self.full],
            [self.full, self.tail, self.full],
            [self.full, self.tail.replace("wait=70", "wait=nan")],
            [self.full, self.tail.replace("pad=128", "pad=64")],
            [self.full, self.tail.replace("wait=70", "wait=73")],
        ]:
            with self.assertRaises(ValueError):
                summarize(log, self.data, 0)
        self.data[1]["cache_n"] = 1
        with self.assertRaises(ValueError):
            summarize([self.full, self.tail], self.data, 0)
