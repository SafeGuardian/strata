"""CPU checks for the benchmark gates. These are synthetic logs, not timings."""
import contextlib
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from bench_p40_head_draft import FLAGS, main, parse

LOG = """prompt 0 (3 tokens): prefill 0.01 s; plain decode 8 tokens 1.00 s (7.00 tok/s)
  spec K=1: 8 tokens, 4 rounds (1.75 tok/round), decode 0.50 s (14.00 tok/s; verify 125.0 ms/round, mtp 0.0 ms/round, launch 0.0 ms/round), prefill+mtp 0.01 s -> IDENTICAL
  acceptance per step: step1 0.750 (3/4)
ids: 0 1 2 3 4 5 6 7
"""


class BenchTests(unittest.TestCase):
    def test_stats(self):
        data = parse(LOG, "base", 8)
        self.assertEqual((data["spec_tps"], data["rounds"], data["accept1"]), (14, 4, .75))

    def test_incomplete(self):
        for log in (LOG + LOG, LOG.replace("IDENTICAL", "DIFFERENT"), LOG[:-3],
                    LOG.replace("(3/4)", "(0/0)"), LOG.replace("8 tokens", "7 tokens")):
            with self.assertRaises(ValueError):
                parse(log, "base", 8)

    def test_inactive(self):
        for case in ("head1", "head2", "w8", "dp4a", "reuse", "q4", "q4dp"):
            with self.assertRaises(ValueError):
                parse(LOG, case, 8)
        with self.assertRaises(ValueError):
            parse("p40-head dispatch rb=1 n=1 rows=128\n" + LOG, "head1", 8)
        with self.assertRaises(ValueError):
            parse("p40-draft dispatch trunk=3 head=0 reuse=0 rows=0\n" + LOG, "reuse", 8)

    def test_combo(self):
        log = "p40-head dispatch rb=2 n=2 rows=128\np40-draft dispatch trunk=3 head=2 reuse=1 rows=64\n" + LOG
        self.assertEqual(parse(log, "combo2", 8)["k"], 1)

    def run_mock(self, corrupt):
        seen = []

        def engine(cmd, env, stdout, stderr):
            flags = tuple(env[k] for k in FLAGS)
            seen.append(flags)
            self.assertEqual(env["STRATA_Q4_D_DP4A"], "0")
            self.assertIn("--no-mtp-screen", cmd)
            content = LOG
            if flags[0] == "1":
                content = "p40-head dispatch rb=1 n=2 rows=128\n" + content
                if corrupt:
                    content = content.replace("5 6 7", "5 6 9")
            stdout.write(content.encode())
            return subprocess.CompletedProcess(cmd, 0)

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "ab"
            argv = ["bench", "--repeat", "2", "--case", "head1", "--out-dir", str(path),
                    "--", "engine", "--gen", "8", "--mtp", "draft", "--spec", "1", "--ids", "1,2,3"]
            with patch.object(sys, "argv", argv), patch.dict(os.environ, dict.fromkeys(FLAGS, "2")), \
                    patch.object(subprocess, "run", engine), contextlib.redirect_stdout(io.StringIO()), \
                    contextlib.redirect_stderr(io.StringIO()):
                code = main()
            self.assertEqual(code, int(corrupt))
            self.assertEqual((path / "summary.json").exists(), not corrupt)
            self.assertEqual(seen[:2], [("0", "0", "0"), ("1", "0", "0")])
            if not corrupt:
                self.assertEqual(seen[2:], seen[:2][::-1])

    def test_mismatch_across_processes(self):
        self.run_mock(True)

    def test_isolation_and_order(self):
        self.run_mock(False)


if __name__ == "__main__":
    unittest.main()
