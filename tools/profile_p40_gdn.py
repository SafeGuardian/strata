#!/usr/bin/env python3
"""Read one greedy --profile log with STRATA_Q4_PASCAL_GDN_PROF=1."""
import argparse
from pathlib import Path
import re
import statistics

from bench_p40_gdn import SPEC

STAGES = ("qkv_z", "ab", "core", "fwht", "out", "commit")
LINE = re.compile(r"p40-gdn profile n=(\d+) layers=(\d+) ms" +
                  "".join(rf" {name}=(\d+\.\d+)" for name in STAGES))


def summarize(log, skip):
    specs = SPEC.findall(log)
    if len(specs) != 1 or "DIFFERENT" in log or "error during capture" in log:
        raise ValueError("expected one complete, identical greedy run")
    k, _, rounds, _, _ = specs[0]
    rows = LINE.findall(log)
    if len(rows) != int(rounds) or not 0 <= skip < len(rows):
        raise ValueError(f"{len(rows)} profile rows for {rounds} rounds with skip={skip}")
    if any(int(r[0]) != int(k)+1 or r[1] != rows[0][1] or int(r[1]) <= 0 for r in rows):
        raise ValueError("mixed widths or inconsistent layer counts")
    samples = [list(map(float, r[2:])) for r in rows[skip:]]
    keys = (*STAGES, "verify_gdn", "verify_gdn+commit")
    columns = zip(*(r + [sum(r[:-1]), sum(r)] for r in samples))
    return {key: statistics.median(col) for key, col in zip(keys, columns)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--skip", type=int, default=2)
    args = parser.parse_args()
    try:
        medians = summarize(args.log.read_text(errors="replace"), args.skip)
    except ValueError as exc:
        parser.error(str(exc))
    for stage, ms in medians.items():
        print(f"{stage:20} {ms:9.4f} median ms/window")
