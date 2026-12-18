"""Offline checks for bit coverage and promotion of prefill workgroups."""

import hashlib
import json
import runpy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import build
import flight
import metrics

REPORT = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tune-report.py"))


def expert_rows(wg):
    return "".join(f"GU_BITS {wg} {n} {n * 256 * 512}\n" for n in range(16, 129, 16))


class PrefillChecks(unittest.TestCase):
    def test_attention_modes(self):
        self.assertEqual(build.attention_mode(False, False), "dense-pairs")
        self.assertEqual(build.attention_mode(True, False), "independent")
        self.assertEqual(build.attention_mode(False, True), "causal")
        with self.assertRaises(ValueError):
            build.attention_mode(True, True)
        shaders = flight.variants()
        self.assertEqual(shaders["xp_pf_attn_causal", 32, 0, 0], {"causal"})
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(flight, "variants", return_value=[1]),
        ):
            path = Path(tmp) / "stats"
            for name in ("independent", "causal"):
                path.write_text(f"status\towners\nreject\t{name}\n")
                with self.assertRaises(ValueError):
                    flight.filters(path, causal=True)
            flight.filters(path)
            path.write_text("status\towners\nreject\tdense-pairs\n")
            flight.filters(path, causal=True)

    def test_exact_fused_coverage(self):
        rows = expert_rows(64) + expert_rows(128)
        self.assertTrue(metrics.gu_coverage(rows, [64, 128]))
        for data in [
            rows.replace(" 64 ", " 256 "),
            rows + rows,
            rows[:-14],
            rows.replace("2097152", "0"),
        ]:
            self.assertFalse(metrics.gu_coverage(data, [64, 128]))

    def test_fused_tile_geometry(self):
        for wg in (*flight.PREFILL_GRIDS["gu"][1], 256):
            rows = wg // 4
            tiles = rows // 16
            self.assertEqual(512 % rows, 0)
            self.assertEqual(wg // 32, 2 * tiles)
            for count in range(1, 9):
                written = []
                for wave in range(wg // 32):
                    tile, parity = wave % tiles, wave // tiles
                    written.extend((tile, q) for q in range(parity, count, 2))
                self.assertEqual(
                    sorted(written),
                    [(m, q) for m in range(tiles) for q in range(count)],
                )

    def test_verify_requires_both_splits_on_the_same_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            meta = dict.fromkeys(
                ("driver", "uuid", "kernels", "model", "power", "wait"), "high"
            )
            (folder / "key.json").write_text(json.dumps(meta))

            def record(name, data=""):
                p = folder / (name + ".log")
                p.write_text(data + "test result: ok. 1 passed;\n")
                p.with_suffix(".ok").write_text(
                    hashlib.sha256(p.read_bytes()).hexdigest()
                )

            data = "".join(f"GU 64 {n} 1000 985\n" for n in range(1, 9))
            for tag in ("gu-1", "gu-2"):
                record(tag, data)
            for tag in ("pad-1", "deep-1", "pad-gu-wg64", "deep-gu-wg128"):
                record(tag)
            with self.assertRaises(ValueError):
                REPORT["report"](folder)
            record("gu-bits-1", expert_rows(64))
            for tag, status in [(None, "needs-bits"), ("deep-gu-wg64", "verify")]:
                if tag:
                    record(tag)
                with patch("builtins.print"):
                    REPORT["report"](folder)
                self.assertIn(f"\t{status}\t", (folder / "winners.tsv").read_text())
