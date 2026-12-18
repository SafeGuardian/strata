#!/usr/bin/env python3
"""Compare sm_61 target head and MTP experiments using a single greedy prompt."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys

FLAGS = ("STRATA_Q4_PASCAL_HEAD", "STRATA_Q4_PASCAL_DRAFT", "STRATA_Q4_PASCAL_DRAFT_HEAD")
CASES = {
    "base": (0, 0, 0), "head1": (1, 0, 0), "head2": (2, 0, 0),
    "w8": (0, 1, 0), "dp4a": (0, 2, 0), "reuse": (0, 3, 0),
    "q4": (0, 0, 1), "q4dp": (0, 0, 2),
    "combo1": (1, 3, 2), "combo2": (2, 3, 2),
}
PLAIN = re.compile(r"prompt \d+ \((\d+) tokens\): prefill ([\d.]+) s; plain decode (\d+) tokens [\d.]+ s \(([\d.]+) tok/s\)")
SPEC = re.compile(r"spec K=(\d+): (\d+) tokens, (\d+) rounds \(([\d.]+) tok/round\), decode [\d.]+ s \(([\d.]+) tok/s;[^\n]+ -> IDENTICAL[ \t]*$", re.M)
ACCEPT = re.compile(r"acceptance per step: step1 ([\d.]+) \((\d+)/(\d+)\)")
IDS = re.compile(r"^ids:((?:[ \t]+\d+)+)[ \t]*$", re.M)


def parse(log, case, count):
    plain, spec, ids = PLAIN.findall(log), SPEC.findall(log), IDS.findall(log)
    acc = ACCEPT.search(log)
    if len(plain) != 1 or len(spec) != 1 or len(ids) != 1 or "DIFFERENT" in log or not acc:
        raise ValueError("need a single complete greedy prompt with IDENTICAL spec and IDs")
    prompt, prefill, gen, plain_rate = plain[0]
    k, emitted, rounds, tpr, rate = spec[0]
    tokens = ids[0].split()
    if int(gen) != count or int(emitted) != count or len(tokens) != count:
        raise ValueError("incomplete token sequence")
    if min(int(rounds), int(acc[3]), float(rate), float(plain_rate)) <= 0:
        raise ValueError("no valid MTP rounds or throughput")
    head, trunk, draft_head = CASES[case]
    if head and not re.search(rf"p40-head dispatch rb={head} n=[234] rows=", log):
        raise ValueError("missing packed target-head dispatch for a verify window")
    if trunk or draft_head:
        if f"p40-draft dispatch trunk={trunk} head={draft_head} reuse={int(trunk == 3)} " not in log:
            raise ValueError("missing MTP dispatch (check exact mode, S8, screen and flags)")
    return dict(prompt=int(prompt), prefill_s=float(prefill), plain_tps=float(plain_rate),
                k=int(k), rounds=int(rounds), tokens_per_round=float(tpr), spec_tps=float(rate),
                accept1=int(acc[2]) / int(acc[3]), ids_sha256=hashlib.sha256(" ".join(tokens).encode()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--case", action="append", choices=list(CASES)[1:])
    parser.add_argument("cmd", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    cmd = args.cmd[1:] if args.cmd[:1] == ["--"] else args.cmd
    if args.repeat < 1 or any(cmd.count(arg) != 1 for arg in ("--mtp", "--gen", "--spec")):
        parser.error("use -- <engine> ... --mtp FILE --spec K --gen N, repeat >= 1")
    if cmd.count("--ids") + cmd.count("--prompts") != 1 or set(cmd) & {
            "--profile", "--serve", "--spec-host", "--spec-eager", "--bench-window", "--mtp-screen"}:
        parser.error("use one prompt, non-profiled greedy graphs, no screen")
    try:
        count = int(cmd[cmd.index("--gen") + 1])
        depth = int(cmd[cmd.index("--spec") + 1])
        if count < 8 or depth not in (1, 2, 3) or ("--temp" in cmd and float(cmd[cmd.index("--temp") + 1]) != 0):
            raise ValueError
    except (ValueError, IndexError):
        parser.error("need --gen >= 8, --spec 1..3 and temperature zero")
    if "--no-mtp-screen" not in cmd:
        cmd.append("--no-mtp-screen")
    cases = ["base"] + list(dict.fromkeys(args.case or list(CASES)[1:8]))
    args.out_dir.mkdir(parents=True, exist_ok=False)
    reference = None
    samples = {case: [] for case in cases}
    for i in range(args.repeat):
        for case in (cases if i % 2 == 0 else cases[::-1]):
            settings = dict(zip(FLAGS, map(str, CASES[case])))
            settings["STRATA_Q4_D_DP4A"] = "0"
            path = args.out_dir / f"{i:02}-{case}.log"
            with path.open("wb") as stream:
                proc = subprocess.run(cmd, env={**os.environ, **settings}, stdout=stream, stderr=subprocess.STDOUT)
            try:
                if proc.returncode:
                    raise ValueError(f"engine exited {proc.returncode}")
                data = parse(path.read_text(errors="replace"), case, count)
                if data["k"] != depth:
                    raise ValueError("unexpected effective speculation depth")
                if reference is None:
                    reference = (data["prompt"], data["ids_sha256"])
                if reference != (data["prompt"], data["ids_sha256"]):
                    raise ValueError("prompt length or generated IDs differ from stock")
            except ValueError as exc:
                print(f"FAILED {path}: {exc}", file=sys.stderr)
                return 1
            samples[case].append(dict(data, flags=settings, log=path.name))
            print(f"{case:8} {data['spec_tps']:7.2f} tok/s  step1 {data['accept1']:.2%}", flush=True)
    medians = {c: statistics.median(x["spec_tps"] for x in runs) for c, runs in samples.items()}
    for c, rate in medians.items():
        print(f"median {c:8} {rate:7.2f} tok/s  {rate / medians['base'] - 1:+.2%}")
    summary = {"median_spec_tps": medians, "samples": samples}
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
