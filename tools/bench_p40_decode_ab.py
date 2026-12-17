#!/usr/bin/env python3
"""Compare optional Pascal decode kernels on one fixed, greedy prompt."""
import argparse
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys

CASES = {
    "base": (0, 0), "hc2": (2, 0), "hc4": (4, 0),
    "router2": (0, 2), "router4": (0, 4),
    "hc2-router2": (2, 2), "hc2-router4": (2, 4),
    "hc4-router2": (4, 2), "hc4-router4": (4, 4),
}
PERF = re.compile(
    r"prompt \d+ \((\d+) tokens\): prefill ([\d.]+) s; "
    r"plain decode (\d+) tokens ([\d.]+) s \(([\d.]+) tok/s\)"
)
IDS = re.compile(r"^ids:\s*((?:\d+[ \t]*)+)$", re.MULTILINE)


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", choices=CASES, action="append",
                   help="candidate(s); baseline is always included")
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--out-dir", type=Path, required=True,
                   help="new directory for raw logs and summary")
    p.add_argument("command", nargs=argparse.REMAINDER)
    a = p.parse_args()
    cmd = a.command[1:] if a.command[:1] == ["--"] else a.command
    if not cmd or a.repeat < 1:
        p.error("positive repeat count and an engine command after -- are required")
    if "--profile" in cmd:
        print("Warning: profiling changes scheduling; use a separate unprofiled A/B for throughput.",
              file=sys.stderr)
    a.out_dir.mkdir(parents=True, exist_ok=False)
    cases = list(dict.fromkeys(["base"] + (a.case or ["hc2", "hc4", "router2", "router4"])))
    rows = []
    reference = None
    failed = False
    for repeat in range(a.repeat):
        # Alternate candidate order; first execution must be baseline.
        order = cases if repeat % 2 == 0 else list(reversed(cases))
        for case in order:
            hc, router = CASES[case]
            env = dict(os.environ, STRATA_Q4_SMEM_ACT="8", STRATA_Q4_D_HC="0",
                       STRATA_Q4_PASCAL_HC_UP=str(hc),
                       STRATA_Q4_PASCAL_ROUTER_WARPS=str(router))
            log_path = a.out_dir / f"{repeat + 1:02d}-{case}.txt"
            print(f"Running {case}, repeat {repeat + 1}", flush=True)
            with log_path.open("w", encoding="utf-8") as log:
                proc = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                      check=False)
            raw = log_path.read_text(encoding="utf-8", errors="replace")
            timing, ids = PERF.findall(raw), IDS.findall(raw)
            row = {"case": case, "repeat": repeat + 1, "returncode": proc.returncode,
                   "log": log_path.name, "valid": False}
            if proc.returncode == 0 and len(timing) == len(ids) == 1:
                tokens, pf, count, seconds, tps = timing[0]
                generated = tuple(map(int, ids[0].split()))
                if len(generated) == int(count) and int(count) > 0 and float(seconds) > 0:
                    signature = (int(tokens), int(count), generated)
                    if case == "base" and reference is None:
                        reference = signature
                    row.update(prefill_tokens=int(tokens), prefill_s=float(pf),
                               decode_tokens=int(count), decode_s=float(seconds),
                               decode_tps=float(tps), ids_match=signature == reference,
                               valid=signature == reference)
            failed |= not row["valid"]
            rows.append(row)
            print(json.dumps(row), flush=True)
    medians = {}
    for case in cases:
        valid = [r for r in rows if r["case"] == case and r["valid"]]
        if len(valid) == a.repeat:
            medians[case] = {
                "prefill_s": statistics.median(r["prefill_s"] for r in valid),
                "decode_tps": statistics.median(r["decode_tps"] for r in valid),
            }
    if "base" in medians and medians["base"]["decode_tps"] > 0:
        for value in medians.values():
            value["decode_speedup"] = value["decode_tps"] / medians["base"]["decode_tps"]
    summary = {"command": cmd, "prefill_smem_act": 8, "d_hc": 0,
               "results": rows, "medians": medians, "passed_ids_gate": not failed}
    (a.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(medians, indent=2))
    return int(failed)


if __name__ == "__main__":
    sys.exit(run())
