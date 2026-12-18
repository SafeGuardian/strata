"""CPU checks for the benchmark gates. These are synthetic logs, not timings."""
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from profile_p40_gdn import summarize
from bench_p40_gdn import FLAGS, HC_FLAG, main, parse, recommendation, telemetry

LOG = """prompt 0 (3 tokens): prefill 0.01 s; plain decode 8 tokens 1.00 s (7.00 tok/s)
  spec K=1: 8 tokens, 4 rounds (1.75 tok/round), decode 0.50 s (14.00 tok/s; verify 125.0 ms/round, mtp 0.0 ms/round, launch 0.0 ms/round), prefill+mtp 0.01 s -> IDENTICAL
  acceptance per step: step1 0.750 (3/4)
ids: 0 1 2 3 4 5 6 7
"""


class BenchTests(unittest.TestCase):
    def test_profile(self):
        row = "p40-gdn profile n=2 layers=30 ms qkv_z=1.00 ab=0.25 core=1.00 fwht=0.25 out=0.50 commit=0.25\n"
        log = row.replace("out=0.50", "out=8.50") + row*3 + LOG
        stats = summarize(log, 1)
        self.assertEqual(stats["verify_gdn"], 3.0)
        self.assertEqual(stats["verify_gdn+commit"], 3.25)
        for bad in (LOG, row*3 + LOG, log.replace("n=2", "n=3"), log.replace("IDENTICAL", "DIFFERENT"),
                    log.replace("layers=30", "layers=29", 1), log+"error during capture"):
            with self.assertRaises(ValueError):
                summarize(bad, 1)

    def test_stats(self):
        data = parse(LOG, "base", 8)
        self.assertEqual((data["spec_tps"], data["rounds"], data["accept1"]), (14, 4, .75))

    def test_incomplete(self):
        for log in (LOG + LOG, LOG.replace("IDENTICAL", "DIFFERENT"), LOG[:-3],
                    LOG.replace("(3/4)", "(0/0)"), LOG.replace("8 tokens", "7 tokens")):
            with self.assertRaises(ValueError):
                parse(log, "base", 8)

    def test_inactive(self):
        for case in ("direct", "delta", "in1", "in2", "both", "combo1", "combo2", "out1", "out2"):
            with self.assertRaises(ValueError):
                parse(LOG, case, 8)
        with self.assertRaises(ValueError):
            parse("p40-gdn dispatch n=3 direct=1 delta=0 in=0 out=0 qkv=6 z=6\n" + LOG, "direct", 8)

    def test_combo(self):
        for k in (1, 2, 3):
            log = f"p40-gdn dispatch n={k+1} direct=1 delta=1 in=2 out=0 qkv=6 z=6\n" + LOG.replace("K=1", f"K={k}")
            self.assertEqual(parse(log, "combo2", 8)["k"], k)
            with self.assertRaises(ValueError):
                parse(log, "base", 8)

    def test_out_dispatch(self):
        for k in (1, 2, 3):
            for mode in (1, 2):
                log = f"p40-gdn dispatch n={k+1} direct=0 delta=0 in=0 out={mode} qkv=6 z=6\n" + LOG.replace("K=1", f"K={k}")
                case = f"out{mode}"
                self.assertEqual(parse(log, case, 8)["k"], k)
                with self.assertRaises(ValueError):
                    parse(log.replace(f"out={mode}", "out=0"), case, 8)
                with self.assertRaises(ValueError):
                    parse(log, f"out{3-mode}", 8)

    def test_byte_dispatch(self):
        for k in (1, 2, 3):
            for mode in (3, 4):
                marker = f"p40-gdn dispatch n={k+1} direct=0 delta=0 in={mode} out=0 qkv=6 z=6\n"
                log = marker + LOG.replace("K=1", f"K={k}")
                case = f"in{mode}"
                self.assertEqual(parse(log, case, 8)["k"], k)
                for bad in (log.replace(marker, ""), log.replace(f"in={mode}", "in=1"),
                            log.replace(f"n={k+1} ", "n=1 ")):
                    with self.assertRaises(ValueError):
                        parse(bad, case, 8)

    def test_hc_dispatch(self):
        for k in (1, 2, 3):
            for mode in (1, 2, 3):
                marker = f"p40-hc dispatch n={k+1} mode={mode} device=0\n"
                log = marker + LOG.replace("K=1", f"K={k}")
                case = f"hc{mode}"
                self.assertEqual(parse(log, case, 8)["k"], k)
                for bad in (log.replace(marker, ""), log.replace(f"mode={mode}", "mode=0"),
                            log.replace(f"n={k+1} ", "n=1 "), log + "p40-gdn dispatch n=2"):
                    with self.assertRaises(ValueError):
                        parse(bad, case, 8)
                with self.assertRaises(ValueError):
                    parse(log, "base", 8)

    def test_hc_matrix(self):
        seen = []

        def engine(cmd, env, stdout, stderr):
            self.assertTrue(all(env[key] == "0" for key in FLAGS))
            mode = env[HC_FLAG]
            seen.append(mode)
            marker = f"p40-hc dispatch n=2 mode={mode} device=0\n" if mode != "0" else ""
            stdout.write((marker + LOG).encode())
            return subprocess.CompletedProcess(cmd, 0)

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "hc"
            argv = ["bench", "--case", "hc1", "--case", "hc2", "--case", "hc3", "--out-dir", str(path),
                    "--", "engine", "--gen", "8", "--mtp", "draft", "--spec", "1", "--ids", "1,2,3"]
            with patch.object(sys, "argv", argv), patch.dict(os.environ, dict.fromkeys(FLAGS + (HC_FLAG,), "2")), \
                    patch.object(subprocess, "run", engine), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(), 0)
            self.assertEqual(seen, ["0", "1", "2", "3"])

    def test_pair_dispatch(self):
        log = ("p40-draft dispatch trunk=3 head=2 reuse=1 rows=65536\n"
               "p40-gdn dispatch n=2 direct=0 delta=1 in=3 out=2 qkv=6 z=6\n" + LOG)
        self.assertEqual(parse(log, "prod-o2d", 8)["rounds"], 4)
        for bad in ("prod", "prod-o2d-hc1", "prod-out2", "prod-delta"):
            with self.assertRaises(ValueError):
                parse(log, bad, 8)
        with self.assertRaises(ValueError):
            parse(log.replace("reuse=1", "reuse=0"), "prod-o2d", 8)

    def test_pair_order_and_drift(self):
        for drift in (False, True):
            seen = []

            def engine(cmd, env, stdout, stderr):
                self.assertEqual(tuple(env[k] for k in FLAGS), ("0", "0", "3", "0"))
                self.assertEqual(env["STRATA_Q4_PASCAL_DRAFT"], "3")
                self.assertEqual(env["STRATA_Q4_PASCAL_DRAFT_HEAD"], "2")
                mode = env[HC_FLAG]
                seen.append(mode)
                log = ("p40-draft dispatch trunk=3 head=2 reuse=1 rows=65536\n"
                       "p40-gdn dispatch n=2 direct=0 delta=0 in=3 out=0 qkv=6 z=6\n" + LOG)
                if mode == "1":
                    log = "p40-hc dispatch n=2 mode=1 device=0\n" + log.replace("14.00", "15.00")
                    if drift and len(seen) == 2:
                        log = log.replace("7.00 tok/s", "6.00 tok/s")
                stdout.write(log.encode())
                return subprocess.CompletedProcess(cmd, 0)

            with tempfile.TemporaryDirectory() as temp:
                path = Path(temp) / "ab"
                argv = ["bench", "--pair", "prod-hc1", "--repeat", "4", "--out-dir", str(path),
                        "--", "engine", "--gen", "8", "--mtp", "draft", "--spec", "1", "--ids-file", "ids"]
                with patch.object(sys, "argv", argv), patch.object(subprocess, "run", engine), \
                        contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(main(), 0)
                summary = json.loads((path / "summary.json").read_text())
                self.assertEqual(seen, list("01100110"))
                self.assertEqual(summary["drift"], drift)
                self.assertEqual(len(summary["pairs"]), 4)
                self.assertEqual(summary["recommended"], None if drift else "prod-hc1")
                self.assertAlmostEqual(summary["median_paired_gain"], 15/14-1)

    def test_telemetry_cleanup(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(subprocess, "Popen") as start:
            monitor = start.return_value
            monitor.poll.return_value = None
            with self.assertRaises(ValueError), telemetry(Path(temp) / "gpu.csv", True):
                raise ValueError("aborted")
            monitor.terminate.assert_called_once()
            monitor.wait.assert_called_once()

    def test_recommendation(self):
        def choose(*values):
            return recommendation({"base": [{"spec_tps": 60}] * len(values),
                                   "delta": [{"spec_tps": v} for v in values]})
        self.assertIsNone(choose(62, 62))
        self.assertEqual(choose(62, 59, 62), "base")
        self.assertEqual(choose(60.2, 60.2, 60.2), "base")
        self.assertEqual(choose(62, 63, 62), "delta")

    def run_mock(self, corrupt):
        seen = []

        def engine(cmd, env, stdout, stderr):
            self.assertEqual(env[HC_FLAG], "0")
            flags = tuple(env[k] for k in FLAGS)
            seen.append(flags)
            self.assertNotIn("STRATA_Q4_PASCAL_GDN_SPLIT", env)
            self.assertNotIn("--no-mtp-screen", cmd)
            content = LOG
            if flags[0] == "1":
                content = "p40-gdn dispatch n=2 direct=1 delta=0 in=0 out=0 qkv=6 z=6\n" + content
                if corrupt:
                    content = content.replace("5 6 7", "5 6 9")
            stdout.write(content.encode())
            return subprocess.CompletedProcess(cmd, 0)

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "ab"
            argv = ["bench", "--repeat", "2", "--case", "direct", "--out-dir", str(path),
                    "--", "engine", "--gen", "8", "--mtp", "draft", "--spec", "1", "--ids", "1,2,3"]
            with patch.object(sys, "argv", argv), patch.dict(os.environ, dict.fromkeys(FLAGS + ("STRATA_Q4_PASCAL_GDN_SPLIT",), "2")), \
                    patch.object(subprocess, "run", engine), contextlib.redirect_stdout(io.StringIO()), \
                    contextlib.redirect_stderr(io.StringIO()):
                code = main()
            self.assertEqual(code, int(corrupt))
            self.assertEqual((path / "summary.json").exists(), not corrupt)
            self.assertEqual(seen[:2], [("0", "0", "0", "0"), ("1", "0", "0", "0")])
            if not corrupt:
                self.assertEqual(seen[2:], seen[:2][::-1])

    def test_mismatch_across_processes(self):
        self.run_mock(True)

    def test_isolation_and_order(self):
        self.run_mock(False)


if __name__ == "__main__":
    unittest.main()
