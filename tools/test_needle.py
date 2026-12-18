"""Offline regression checks for the needle client. Run with python3 -IB tools/test_needle.py."""
import contextlib
import io
import json
import pathlib
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import needle


class NeedleRunner(unittest.TestCase):
    def invoke(self, *args, cached=(0, 99, 99), fail=False, placed=True):
        calls = []
        secrets = []
        counts = iter(cached)

        def place(tokens, lines, cpt, job):
            if placed:
                job.update(needle.nc.case(lines, cpt, job["size"], "const", 0.5, "none", job["n"]))
                job["cold"] = True
                secrets.extend(job["secrets"])
            return placed

        def ask(url, options, prompt, seed, cache):
            calls.append(cache)
            if fail:
                raise OSError("offline")
            return {"choices": [{"message": {"content": secrets[0]}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 100}, "timings": {"cache_n": next(counts)}}, 0

        with tempfile.TemporaryDirectory() as tmp:
            out = pathlib.Path(tmp) / "rows"
            argv = ["needle", "--url", "mock", "--out", str(out), "--no-span", "--suite", "full",
                    "--only", "full-32000-const-before-none", "--seeds", "2", *args]
            with (patch.object(sys, "argv", argv), patch.object(needle, "place_border", place),
                  patch.object(needle, "ask", ask), contextlib.redirect_stdout(io.StringIO()),
                  contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as result):
                needle.main()
            rows = list(map(json.loads, out.read_text().splitlines())) if out.exists() else []
            return result.exception.code, calls, rows

    def test_policies(self):
        for args, flags in [((), [False, True, True]), (("--warm-repeats",), [True] * 3),
                            (("--no-cache",), [False] * 3)]:
            code, calls, rows = self.invoke(*args)
            self.assertEqual(code, 0)
            self.assertEqual(calls, flags)
            self.assertEqual([r["cache_prompt"] for r in rows], flags)

    def test_miss_stops_before_next_seed(self):
        for miss in (0, 80, None):
            code, calls, _ = self.invoke("--warm-repeats", cached=(0, miss))
            self.assertNotEqual(code, 0)
            self.assertEqual(len(calls), 2)

    def test_incomplete(self):
        self.assertNotEqual(self.invoke("--only", "missing")[0], 0)
        self.assertNotEqual(self.invoke(placed=False)[0], 0)
        self.assertNotEqual(self.invoke("--seeds", "0", fail=True)[0], 0)
        self.assertNotEqual(self.invoke("--warm-repeats", "--no-cache")[0], 0)


if __name__ == "__main__":
    unittest.main()
