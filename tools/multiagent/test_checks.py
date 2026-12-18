"""Model-free checks for the release probes."""

import unittest
from unittest.mock import patch

from client import validate
from soak import summarize


class Checks(unittest.TestCase):
    def test_accounting(self):
        meta = {
            "host_cache_budget_bytes": 100,
            "park_budget_bytes": 20,
            "resident_host_kv_bytes": 25,
        }
        memory = {
            "resident_kv_bytes": 25,
            "spare_kv_bytes": 0,
            "parked_plane_bytes": 25,
            "parked_payload_bytes": 16,
            "parked_token_bytes": 4,
            "shelf_bytes": 20,
            "active_checkpoint_bytes": 18,
            "free_checkpoint_bytes": 8,
            "budget_bytes": 100,
            "total_bytes": 92,
            "peak_bytes": 100,
        }
        t = {
            "evicted_n": 1,
            "thinned_n": 2,
            "park_refused": False,
            "cache_events": [
                {"kind": "park", "result": "parked", "thinned_n": 2},
                {"kind": "evict", "reason": "handover"},
            ],
            "cache_memory": memory,
        }
        validate(t, meta)
        for key in (
            "peak_bytes",
            "total_bytes",
            "resident_kv_bytes",
            "parked_token_bytes",
            "free_checkpoint_bytes",
            "parked_plane_bytes",
            "shelf_bytes",
        ):
            with self.subTest(key=key), self.assertRaises(AssertionError):
                validate({**t, "cache_memory": {**memory, key: memory[key] + 1}}, meta)
        for key in ("evicted_n", "thinned_n", "park_refused"):
            with self.subTest(key=key), self.assertRaises(AssertionError):
                validate({**t, key: not t[key]}, meta)

    @patch("soak.report")
    def test_drift(self, report):
        row = {
            "cycle_s": 1,
            "pair_tps": 50,
            "anon_mib": 100,
            "rss_mib": 1000,
            "fds": 20,
            "threads": 10,
            "cache_mib": 400,
        }
        summarize([row] * 19)
        report.assert_called_with(smoke_only=True)
        for key, value in (
            ("cycle_s", 1.26),
            ("pair_tps", 39),
            ("anon_mib", 229),
            ("fds", 29),
            ("threads", 15),
            ("cache_mib", 529),
        ):
            changed = {**row, key: value}
            with self.subTest(key=key):
                summarize([row] * 19 + [changed])
                with self.assertRaises(AssertionError):
                    summarize([row] * 16 + [changed] * 4)


if __name__ == "__main__":
    unittest.main()
