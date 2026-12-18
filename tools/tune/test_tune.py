"""Offline tuner checks. No Vulkan access, build or model required."""

import hashlib
import json
import runpy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import flight
import gates
import metrics
import runner

REPORT = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tune-report.py"))


def ab(one, three):
    base = "AB base 5000 (+0) 6000 (+0) 7000 (+0) 8000 (+0)\n"
    row = f"5000 ({one:+}) 6000 (+0) 7000 ({three:+}) 8000 (+0)\n"
    return base + "AB w64 " + row + "AB all " + row


def chunk(delta):
    return "".join(f"CHUNK {i} 1000 {1000 + delta}\n" for i in range(1, 9))


class Devices(unittest.TestCase):
    def test_device_and_screen_match_target(self):
        for target, model, family in [
            ("xtx", "AMD Radeon RX 7900 XTX (RADV NAVI31)", "navi31"),
            ("r9700", "AMD Radeon AI PRO R9700 (RADV GFX1201)", "gfx1201"),
        ]:
            info = f"""GPU1:
deviceName = {model}
pciDomain = 0
pciBus = 10
pciDevice = 0
pciFunction = 0
driverVersion = 26
driverInfo = Mesa
pipelineCacheUUID = abc
"""
            card = Path("0000:0a:00.0")
            with patch("runner.subprocess.check_output", return_value=info):
                selected = runner.identify(card, target)
                self.assertEqual(selected["index"], "1")
                self.assertEqual(selected["family"], family)
                with self.assertRaises(ValueError):
                    runner.identify(Path("0000:0b:00.0"), target)
                with self.assertRaises(ValueError):
                    runner.identify(card, "xtx" if target == "r9700" else "r9700")


class Decisions(unittest.TestCase):
    def test_plan(self):
        full = list(runner.plan(None))
        self.assertEqual(len(full), 39)
        self.assertEqual(len({j[0] for j in full}), len(full))
        self.assertEqual(full[-1][3]["PAD_A"], "2048,256")
        self.assertEqual(full[-1][3]["PAD_B"], "2048,101,155")
        self.assertEqual(
            [j[0] for j in runner.plan({"chunk"})],
            ["gemm-1", "gemm-2", "pad-1", "deep-1", "chunk-1", "chunk-2"],
        )
        with self.assertRaises(ValueError):
            list(runner.plan({"unknown"}))

    def test_multi_agent_control_is_opt_in(self):
        self.assertNotIn("ma-1", [j[0] for j in runner.plan(None)])
        self.assertEqual(
            list(runner.plan({"ma"})),
            [
                (
                    "ma-1",
                    "window_ab",
                    "window_ab",
                    {"AB_SET": "ma", "KV_Q8": "1"},
                    "split-control",
                )
            ],
        )

    def test_one_setting_must_win_both(self):
        runs = [
            {"default": (1,), "a": (0.7,), "b": (1.05,)},
            {"default": (1,), "a": (1.01,), "b": (0.6,)},
        ]
        name, _, ok = metrics.choose(runs, "default", lambda a, b: a > b)
        self.assertFalse(ok)
        self.assertEqual(name, "default")

    def test_window(self):
        for one, three, verdict in [
            (1, -100, "keep"),
            (0, -34, "keep"),
            (0, -35, "needs-bits"),
        ]:
            a, b = metrics.windows([ab(-2, -50), ab(one, three)])
            self.assertEqual(a["verdict"], verdict)
            self.assertEqual(b["verdict"], "reduction-changed")

    def test_finalist_runs_its_own_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i in [1, 2]:
                (root / f"windows-{i}.log").write_text(ab(-1, -55))
            jobs = list(gates.with_checks(runner.plan({"windows"}), root))
            self.assertEqual(
                [j[0] for j in jobs],
                ["windows-1", "windows-2", "cols-w64", "steps-w64"],
            )
            self.assertEqual(
                jobs[-1][3], {"KV_Q8": "1", "MVD_WAVE": "64", "MVD8_WAVE": "64"}
            )

    def test_delta_gates_and_bit_coverage(self):
        def sample(one):
            return "DELTA_BITS 32x4 4873728\nDELTA_BITS 128x8 4873728\n" + ab(
                one, -75
            ).replace("w64", "32x4").replace("all", "128x8")

        passed = sample(-3)
        lost = sample(1)
        with self.assertRaises(ValueError):
            list(metrics.windows([passed, passed.replace("4873728", "0")], "delta"))
        self.assertEqual(
            next(metrics.windows([passed, lost], "delta"))["verdict"], "keep"
        )
        self.assertEqual(list(metrics.delta_detail([passed, lost]))[4]["delta_1_us"], 1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i in [1, 2]:
                (root / f"delta-{i}.log").write_text(passed)
            planned = list(gates.with_checks(runner.plan({"delta"}), root))
            self.assertEqual(
                [j[0] for j in planned],
                ["delta-1", "delta-2", "cols-32x4", "steps-32x4"],
            )
            self.assertEqual(planned[-1][3], {"KV_Q8": "1", "GDN_WIN": "32x4"})

    def test_attention(self):
        for family, shape, control, depth in [
            ("sparse", "s128x2", "s64x0", 4100),
            ("score", "i128x8", "i256x8", 65540),
            ("topk", "t64x4", "t32x8", 65540),
        ]:
            text = "".join(f"ATTN_BITS {k} {depth} 2565120\n" for k in [shape, control])
            text += ab(-5, -70).replace("w64", shape).replace("all", control)
            rows = list(metrics.windows([text, text], family))
            self.assertEqual([r["verdict"] for r in rows], ["needs-bits", "control"])
            for bad in (
                text.replace("2565120", "0"),
                text.replace(str(depth), "0"),
                text.replace(shape, "s32x0"),
            ):
                with self.assertRaises(ValueError):
                    list(metrics.windows([bad, bad], family))
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                for i in [1, 2]:
                    (root / f"{family}-{i}.log").write_text(text)
                jobs = list(gates.with_checks(runner.plan({family}), root))
                self.assertEqual(jobs[0][0], family + "-bits-1")
                self.assertEqual(jobs[-1][3], {"KV_Q8": "1", "ATTN_GRID": shape})

    def test_raw_coverage(self):
        for family, count in [
            ("route", 256),
            ("topk", 180),
            ("sparse", 36),
            ("score", 40),
        ]:
            marker = f"{family.upper()}_BITS {count} " + ",".join(flight.GRIDS[family])
            self.assertEqual(
                metrics.grid_coverage(family, marker), set(flight.GRIDS[family])
            )
            self.assertFalse(
                metrics.grid_coverage(family, marker.replace(f" {count} ", " 0 "))
            )
            self.assertFalse(metrics.grid_coverage(family, marker + "\n" + marker))

    def test_route_grid(self):
        text = "GRID_BITS r1 4100 2565120\nGRID_BITS r2 4100 2565120\n" + ab(
            -2, -50
        ).replace("w64", "r1").replace("all", "r2")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i in [1, 2]:
                (root / f"route-{i}.log").write_text(text)
            jobs = list(gates.with_checks(runner.plan({"route"}), root))
            self.assertEqual(jobs[0][0], "route-bits-1")
            self.assertEqual(jobs[-1][3], {"KV_Q8": "1", "MOE_GRID": "r1"})
            self.assertEqual(len(jobs), 5)
        with self.assertRaises(ValueError):
            list(metrics.windows([text, text.replace("4100", "4096")], "route"))

    def test_attention_screen(self):
        cases = flight.variants()
        for name, (wg, ahead) in flight.GRIDS["sparse"].items():
            for hot, slots in ((0, 0), (106496, 4096)):
                spec = ("xp_sparse_grid", 32, 1, hot, slots, ahead, wg)
                self.assertIn("sparse:" + name, cases[spec])
            self.assertEqual((256 // wg) * (wg // 32), 8)
        for name, (wg, blocks) in flight.GRIDS["score"].items():
            self.assertIn("score:" + name, cases["xp_score_grid", 32, wg, blocks])
            self.assertEqual(512 % wg, 0)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(flight, "variants", return_value=[1]),
        ):
            path = Path(tmp) / "stats"
            path.write_text("status\towners\nreject\tsparse:s128x4,score:i128x16\n")
            knobs = flight.filters(path)
            self.assertNotIn("s128x4", knobs["sparse"].split(","))
            self.assertNotIn("i128x16", knobs["score"].split(","))
            for family in ("sparse", "score"):
                self.assertEqual(len(knobs[family].split(",")), 8)
                path.write_text(f"status\towners\nreject\t{family}:base\n")
                with self.assertRaises(ValueError):
                    flight.filters(path)

    def test_prefill_screen(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(flight, "variants", return_value=[1]),
        ):
            path = Path(tmp) / "stats"
            path.write_text("status\towners\nreject\tindependent\n")
            for force in (False, True):
                with self.assertRaises(ValueError):
                    flight.filters(path, force)
            path.write_text("status\towners\nreject\tdense-pairs\n")
            flight.filters(path, True)
            with self.assertRaises(ValueError):
                flight.filters(path)

    def test_norm_grids(self):
        for name, wg in flight.NORM.items():
            self.assertIn("delta:" + name, flight.variants()["xp_gdn_gnorm", 32, wg])
            self.assertEqual(4096 % wg, 0)
            self.assertEqual(wg % 128, 0)
        text = "DELTA_BITS norm256 4873728\nDELTA_BITS 128x8 4873728\n" + ab(
            -3, -75
        ).replace("w64", "norm256").replace("all", "128x8")
        self.assertEqual(
            next(metrics.windows([text, text], "delta"))["verdict"], "needs-bits"
        )
        with self.assertRaises(ValueError):
            list(metrics.windows([text.replace("norm256", "norm384")] * 2, "delta"))

    def test_gdn_profile_dates_only_measured_kernels(self):
        profile = "GPU us per window (timestamps on)\n"
        profile += "gdn_gnorm 1 2 3\ngdn_delta_win 1 2 4\ntotal 3 6 8\n"
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "delta-2.ok").touch()
            for shape, kernel in [("norm256", "gdn_gnorm"), ("32x4", "gdn_delta_win")]:
                runs = {
                    "window-profile-1": profile,
                    "delta-2": f"DELTA_BITS {shape} 4873728\n",
                }
                rows = REPORT["costs"](runs, folder)
                self.assertEqual(
                    [r["kernel"] for r in rows if r["last_sweep_utc"] != "-"], [kernel]
                )

    def test_delta_grid(self):
        self.assertEqual(len(flight.DELTA), 16)
        for wg, rows in flight.DELTA.values():
            per_group = (wg // 32) * rows
            self.assertEqual(128 % per_group, 0)
            self.assertEqual(wg % 32, 0)

    def test_chunk(self):
        for delta, pad, expected in [
            (-9, True, "keep"),
            (-10, False, "needs-bits"),
            (-10, True, "verify"),
        ]:
            result = metrics.chunk([chunk(-30), chunk(delta)], "1.0.2", pad)
            self.assertEqual(result["verdict"], expected)
        with self.assertRaises(ValueError):
            metrics.chunk([chunk(-20), ""], "1.0.2", True)

    def test_window_baseline_coverage(self):
        old = ab(-1, -60)
        current = "GRID_BITS w64 1600 2565120\n" + old
        self.assertEqual(
            next(metrics.windows([current, current]))["verdict"], "needs-bits"
        )
        for bad in [old, current.replace("1600", "0"), current.replace("2565120", "0")]:
            with self.assertRaises(ValueError):
                list(metrics.windows([current, bad]))

    def test_prefill_workgroups(self):
        for family, (kernel, sizes) in flight.PREFILL_GRIDS.items():
            for wg in sizes:
                self.assertIn(
                    f"{family}:{wg}", flight.variants()["xp_" + kernel, 32, wg]
                )
            label = f"{family.upper()} {sizes[0]}"
            a = chunk(-12).replace("CHUNK", label)
            b = chunk(-8).replace("CHUNK", label)
            self.assertEqual(
                next(metrics.workgroups([a, b], family))["verdict"], "keep"
            )
            self.assertEqual(
                next(metrics.workgroups([a, a], family))["verdict"], "needs-bits"
            )
            with self.assertRaises(ValueError):
                list(metrics.workgroups([a, b.replace(label, label + "0")], family))

    def test_prefill_finalists_use_own_splits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for family, (_, sizes) in flight.PREFILL_GRIDS.items():
                for i in [1, 2]:
                    data = chunk(-11).replace("CHUNK", f"{family.upper()} {sizes[0]}")
                    data += chunk(-8).replace("CHUNK", f"{family.upper()} {sizes[1]}")
                    (root / f"{family}-{i}.log").write_text(data)
                jobs = list(gates.with_checks(runner.plan({family}), root))
                if family == "gu":
                    self.assertEqual(jobs.pop(0)[0], "gu-bits-1")
                suffix = f"{family}-wg{sizes[0]}"
                self.assertEqual(
                    [j[0] for j in jobs],
                    [
                        f"{family}-1",
                        f"{family}-2",
                        "pad-1",
                        f"pad-{suffix}",
                        "deep-1",
                        f"deep-{suffix}",
                    ],
                )
                for base, candidate in [(jobs[2], jobs[3]), (jobs[4], jobs[5])]:
                    self.assertEqual(
                        candidate[3],
                        base[3] | {f"PF_{family.upper()}_WG": str(sizes[0])},
                    )
                    self.assertEqual(candidate[4], "bits")

    def test_filter(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(flight, "variants", return_value=[1]),
        ):
            path = Path(tmp) / "stats"
            path.write_text(
                "status\towners\nreject\tgemm:1.0.2,ab:w64,mv:router:64:8:64\n"
            )
            knobs = flight.filters(path)
            self.assertNotIn("1.0.2", knobs["GF_FORMS"])
            self.assertEqual(knobs["MV_SHAPES_SKIP"], "router:64:8:64")
            self.assertEqual(knobs["TUNE_AB_SKIP"], "w64")
            path.write_text("status\towners\nreject\tab:base\n")
            with self.assertRaises(ValueError):
                flight.filters(path)

    def test_verified_logs_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log = root / "pack-1.log"
            log.write_text("test result: ok. 1 passed;")
            self.assertFalse(REPORT["logs"](root))
            log.with_suffix(".ok").write_text(
                hashlib.sha256(log.read_bytes()).hexdigest()
            )
            self.assertIn("pack-1", REPORT["logs"](root))
            log.write_text("tampered")
            with self.assertRaises(ValueError):
                REPORT["logs"](root)

    def test_failed_comparison_blocks_prefill(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            meta = dict.fromkeys(
                ("driver", "uuid", "kernels", "model", "power", "wait"), "high"
            )
            (root / "key.json").write_text(json.dumps(meta))
            data = (
                "test result: ok. 1 passed;\n"
                + "all forms equal bits\n" * 8
                + "chunk: form before 50 ms\nchunk: form 1.0.2 45 ms\nspread of its three timings 1 ms\n"
            )
            for name in ("gemm-1", "gemm-2", "pad-1"):
                log = root / (name + ".log")
                log.write_text("failed" if name == "pad-1" else data)
                log.with_suffix(".failed" if name == "pad-1" else ".ok").write_text(
                    hashlib.sha256(log.read_bytes()).hexdigest()
                )
            with patch("builtins.print"):
                REPORT["report"](root)
            self.assertIn("blocked-bits", (root / "winners.tsv").read_text())
