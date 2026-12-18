"""Offline fixtures for the P40 pair report. All timings here are synthetic."""
import json
from pathlib import Path
import tempfile
import unittest

from bench_p40_gdn import parse
from report_p40_pairs import audit, gpu_stats
from test_p40_gdn import LOG

CSV = """timestamp, index, pstate, clocks.current.sm [MHz], clocks.current.memory [MHz], temperature.gpu, power.draw [W], utilization.gpu [%]
2026/01/01 00:00:00.001, 0, P8, 150 MHz, 405 MHz, 40, 20.00 W, 0 %
2026/01/01 00:00:00.001, 1, P0, 1700 MHz, 3100 MHz, 65, 110.00 W, 98 %
2026/01/01 00:00:00.501, 0, P0, 1400 MHz, 3600 MHz, 77, 165.00 W, 90 %
2026/01/01 00:00:01.001, 0, P0, 1300 MHz, 3600 MHz, 82, [N/A], 100 %
truncated, 0, P0
"""


class ReportTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

    def fixture(self, drift=False):
        samples = {"prod": [], "prod-hc1": []}
        for i in range(4):
            for case, runs in samples.items():
                name = f"{i:02}-{case}.log"
                log = ("p40-draft dispatch trunk=3 head=2 reuse=1 rows=65536\n"
                       "p40-gdn dispatch n=2 direct=0 delta=0 in=3 out=0 qkv=6 z=6\n" + LOG)
                if case != "prod":
                    log = "p40-hc dispatch n=2 mode=1 device=0\n" + log
                    log = log.replace("14.00 tok/s", "15.00 tok/s" if i % 2 else "16.00 tok/s")
                    if drift and i == 2:
                        log = log.replace("7.00 tok/s", "6.00 tok/s")
                (self.folder / name).write_text(log)
                runs.append(dict(parse(log, case, 8), log=name))
        (self.folder / "summary.json").write_text(json.dumps(dict(samples=samples)))

    def test_device_units_and_busy_filter(self):
        path = self.folder / "sample.csv"
        path.write_text(CSV)
        gpu = gpu_stats(path, 0)
        self.assertEqual((gpu["busy"], gpu["total"], gpu["skipped"]), (2, 3, 1))
        self.assertEqual(gpu["sm_mhz"]["median"], 1350)
        self.assertEqual(gpu["temp_c"]["max"], 82)
        self.assertEqual(gpu["power_w"]["median"], 165)
        self.assertEqual(gpu_stats(path, 1)["sm_mhz"]["min"], 1700)
        self.assertEqual(gpu_stats(path, 2)["busy"], 0)

    def test_order_and_missing_csv(self):
        self.fixture()
        data = audit(self.folder)
        self.assertEqual(data["recommended"], "prod-hc1")
        self.assertEqual(data["runs"][0]["gpu"]["status"], "missing")
        self.assertEqual(data["runs"][2]["log"], "01-prod-hc1.log")
        self.assertAlmostEqual(data["by_order"]["AB"], 16/14-1)
        self.assertAlmostEqual(data["by_order"]["BA"], 15/14-1)

    def test_drift_keeps_every_pair(self):
        self.fixture(drift=True)
        data = audit(self.folder)
        self.assertIsNone(data["recommended"])
        self.assertEqual(len(data["pairs"]), 4)
        self.assertEqual(data["pairs"][2]["drift"], ["plain_tps"])

    def test_reject_stale_summary(self):
        self.fixture()
        path = self.folder / "01-prod.log"
        path.write_text(path.read_text().replace("14.00", "12.00"))
        with self.assertRaisesRegex(ValueError, "summary mismatch"):
            audit(self.folder)


if __name__ == "__main__":
    unittest.main()
