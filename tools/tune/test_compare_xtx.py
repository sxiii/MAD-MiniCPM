"""Offline release comparison checks for text on a server with a vision tower."""

import json
import runpy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

gate = runpy.run_path(str(Path(__file__).resolve().parents[1] / "compare-xtx.py"))


class ProjectorMode(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)

    def fixture(self, name, projector=True, images=0, rate=300, **engine):
        prompts = ["copy", "long", "reason"]
        seeds = list(range(1, 6))
        meta = {"n_ctx": 262144, "engine": {"mmproj": projector, **engine}}
        run = {
            "runner": "bench-endpoint",
            "warmup": True,
            "two_turn": False,
            "sampling": {"cache_prompt": False},
            "prompts": prompts,
            "workloads": [{"name": p, "sha256": p} for p in prompts],
            "seeds": seeds,
            "server": {"entry": {"meta": meta}},
            "n": 512,
        }
        env = {
            "type": "env",
            "model": {"shards": [{"sha256": s} for s in gate["SHARDS"]]},
            "system": {},
            "run": run,
        }
        rows = [
            {
                "type": "row",
                "prompt": p,
                "seed": i,
                "cache_n": 0,
                "gpu": {"power_level": "high"},
                "text_hash": "same",
                "prompt_n": 50,
                "predicted_n": 512,
                "finish_reason": "length",
                "tok_s": rate,
                "prompt_tps": 4000,
                "ttft_ms": 20,
                "timings": {"image_n": images},
            }
            for p in prompts
            for i in seeds
        ]
        end = {"type": "end", "rows": len(rows), "summary": True}
        path = self.root / name
        path.write_text("\n".join(map(json.dumps, [env, *rows, end])))
        return path

    def test_context_metadata_across_server_versions(self):
        old = self.fixture("old", False, seq_ctx=262144)
        new = self.fixture("new", False, ctx=262144, seq_ctx=262144)
        gate["matched"](*gate["read"](old), *gate["read"](new))
        for field in ("ctx", "seq_ctx"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                gate["read"](self.fixture("wrong", False, **{field: 131072}))

    def test_legacy_host_cache_metadata(self):
        for hot, size in [(262144, 0), (131072, 2992 << 20)]:
            config = dict(kv="q8_0", kv_hot=hot)
            old = self.fixture("old", False, **config)
            new = self.fixture("new", False, **config, host_cache_budget_bytes=None,
                               resident_host_kv_bytes=size)
            gate["matched"](*gate["read"](old), *gate["read"](new))
            wrong = self.fixture("wrong", False, **config, resident_host_kv_bytes=size + 1)
            with self.assertRaises(ValueError):
                gate["matched"](*gate["read"](old), *gate["read"](wrong))

    def test_require_matched_projectors_and_text(self):
        text = self.fixture("text", False)
        tower = self.fixture("tower")
        gate["read"](text)
        gate["read"](self.fixture("null", None))
        gate["read"](tower, with_mmproj=True)
        with self.assertRaises(ValueError):
            gate["read"](tower)
        with self.assertRaises(ValueError):
            gate["compare"](tower, text, with_mmproj=True)
        with self.assertRaises(ValueError):
            gate["read"](self.fixture("image", images=1), with_mmproj=True)
        with self.assertRaises(ValueError):
            gate["compare"](tower, tower, cloud=True, with_mmproj=True)

    @patch("builtins.print")
    def test_still_flags_losses(self, _):
        base = self.fixture("base")
        self.assertEqual(gate["compare"](base, base, with_mmproj=True), 0)
        slower = self.fixture("slower", rate=299)
        self.assertEqual(gate["compare"](base, slower, with_mmproj=True), 1)
