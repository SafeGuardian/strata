#!/usr/bin/env python3
"""Compare sm_61 GDN and HC window experiments using a single greedy prompt."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys

FLAGS = tuple("STRATA_Q4_PASCAL_GDN_" + name for name in ("DIRECT", "DELTA", "IN", "OUT"))
CASES = {
    "base": (0, 0, 0, 0), "direct": (1, 0, 0, 0), "delta": (0, 1, 0, 0),
    "in1": (0, 0, 1, 0), "in2": (0, 0, 2, 0), "both": (1, 1, 0, 0),
    "combo1": (1, 1, 1, 0), "combo2": (1, 1, 2, 0),
    "out1": (0, 0, 0, 1), "out2": (0, 0, 0, 2),
    "in3": (0, 0, 3, 0), "in4": (0, 0, 4, 0),
}
HC_FLAG = "STRATA_Q4_PASCAL_HC_WIN"
HC_CASES = {"hc1": 1, "hc2": 2, "hc3": 3}
# Keep the deployed draft fixed. Each pair changes only window paths.
DRAFT = {"STRATA_Q4_PASCAL_DRAFT": "3", "STRATA_Q4_PASCAL_DRAFT_HEAD": "2"}
PAIRS = {
    "prod": (CASES["in3"], 0),
    "prod-hc1": (CASES["in3"], 1),
    "prod-in4": (CASES["in4"], 0),
    "prod-delta": ((0, 1, 3, 0), 0),
    "prod-out2": ((0, 0, 3, 2), 0),
    "prod-o2d": ((0, 1, 3, 2), 0),
    "prod-o2d-hc1": ((0, 1, 3, 2), 1),
}
PLAIN = re.compile(r"prompt \d+ \((\d+) tokens\): prefill ([\d.]+) s; plain decode (\d+) tokens [\d.]+ s \(([\d.]+) tok/s\)")
SPEC = re.compile(r"spec K=(\d+): (\d+) tokens, (\d+) rounds \(([\d.]+) tok/round\), decode [\d.]+ s \(([\d.]+) tok/s;[^\n]+ -> IDENTICAL[ \t]*$", re.M)
ACCEPT = re.compile(r"acceptance per step: step1 ([\d.]+) \((\d+)/(\d+)\)")
IDS = re.compile(r"^ids:((?:[ \t]+\d+)+)[ \t]*$", re.M)


def selection(case):
    if case in PAIRS:
        return PAIRS[case]
    if case in HC_CASES:
        return CASES["base"], HC_CASES[case]
    return CASES[case], 0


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
    gdn, hc = selection(case)
    if case in PAIRS and "p40-draft dispatch trunk=3 head=2 reuse=1 " not in log:
        raise ValueError("missing production draft dispatch")
    if hc:
        marker = f"p40-hc dispatch n={int(k)+1} mode={hc} device="
        if marker not in log:
            raise ValueError(f"missing active path: {marker}")
    elif "p40-hc dispatch" in log:
        raise ValueError("unexpected HC experiment")
    direct, delta, projection, output = gdn
    expected = f"p40-gdn dispatch n={int(k)+1} direct={direct} delta={delta} in={projection} out={output} "
    if any(gdn) and expected not in log:
        raise ValueError(f"missing active path: {expected}")
    if not any(gdn) and "p40-gdn dispatch" in log:
        raise ValueError("unexpected GDN experiment in baseline")
    return dict(prompt=int(prompt), prefill_s=float(prefill), plain_tps=float(plain_rate),
                k=int(k), rounds=int(rounds), tokens_per_round=float(tpr), spec_tps=float(rate),
                accept1=int(acc[2]) / int(acc[3]), ids_sha256=hashlib.sha256(" ".join(tokens).encode()).hexdigest())


def recommendation(samples, control="base"):
    # First pass screens candidates. Require repeated paired gains before recommending a configuration.
    base = samples[control]
    if len(base) < 3:
        return None
    def gain(case):
        ratios = [run["spec_tps"] / ref["spec_tps"] for run, ref in zip(samples[case], base)]
        return statistics.median(ratios) if min(ratios) > 1 else 1.0
    best = max(samples, key=gain)
    return best if gain(best) >= 1.01 else control


def check_pairs(samples, candidate):
    rows = []
    for a, b in zip(samples["prod"], samples[candidate]):
        # A plain pass and initial prefill should not depend on verify flags.
        drift = []
        for field, limit in (("plain_tps", 0.02), ("prefill_s", 0.03)):
            lo, hi = sorted((a[field], b[field]))
            if lo <= 0 or hi / lo > 1 + limit:
                drift.append(field)
        rows.append(dict(control=a["log"], candidate=b["log"], drift=drift,
                         gain=b["spec_tps"] / a["spec_tps"] - 1))
    return rows


@contextmanager
def telemetry(path, enabled):
    if not enabled:
        yield
        return
    query = "timestamp,index,pstate,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu"
    with path.open("wb") as stream:
        monitor = subprocess.Popen(["nvidia-smi", "--query-gpu=" + query, "--format=csv", "-lms", "500"],
                                   stdout=stream, stderr=subprocess.STDOUT)
        try:
            yield
        finally:
            if monitor.poll() is None:
                monitor.terminate()
                try:
                    monitor.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    monitor.kill()
                    monitor.wait()
            else:
                print(f"WARNING: GPU monitor exited early, check {path}", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--case", action="append", choices=list(CASES)[1:] + list(HC_CASES))
    parser.add_argument("--pair", choices=list(PAIRS)[1:], help="alternate a candidate with v18 production")
    parser.add_argument("--telemetry", action="store_true", help="save per-run nvidia-smi CSV files")
    parser.add_argument("cmd", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    cmd = args.cmd[1:] if args.cmd[:1] == ["--"] else args.cmd
    if args.repeat < 1 or any(cmd.count(arg) != 1 for arg in ("--mtp", "--gen", "--spec")):
        parser.error("use -- <engine> ... --mtp FILE --spec K --gen N, repeat >= 1")
    if sum(cmd.count(flag) for flag in ("--ids", "--ids-file", "--prompts")) != 1 or set(cmd) & {
            "--profile", "--serve", "--spec-host", "--spec-eager", "--bench-window"}:
        parser.error("use one prompt, non-profiled greedy graphs")
    try:
        count = int(cmd[cmd.index("--gen") + 1])
        depth = int(cmd[cmd.index("--spec") + 1])
        if count < 8 or depth not in (1, 2, 3) or ("--temp" in cmd and float(cmd[cmd.index("--temp") + 1]) != 0):
            raise ValueError
    except (ValueError, IndexError):
        parser.error("need --gen >= 8, --spec 1..3 and temperature zero")
    if args.pair and (args.case or depth != 1):
        parser.error("--pair requires --spec 1 and cannot be combined with --case")
    cases = ["prod", args.pair] if args.pair else ["base"] + list(dict.fromkeys(args.case or list(CASES)[1:]))
    control = cases[0]
    args.out_dir.mkdir(parents=True, exist_ok=False)
    reference = None
    samples = {case: [] for case in cases}
    for i in range(args.repeat):
        for case in (cases if i % 2 == 0 else cases[::-1]):
            gdn, hc = selection(case)
            settings = dict(zip(FLAGS, map(str, gdn)))
            settings[HC_FLAG] = str(hc)
            if args.pair:
                settings.update(DRAFT)
            env = {**os.environ, **settings}
            env.pop("STRATA_Q4_PASCAL_GDN_SPLIT", None)  # legacy toggle checks presence, including "0"
            for key in ("STRATA_Q4_PASCAL_GDN_PROF", "STRATA_Q4_PROFILE", "STRATA_Q4_WINOVL"):
                env.pop(key, None)
            path = args.out_dir / f"{i:02}-{case}.log"
            with path.open("wb") as stream, telemetry(path.with_suffix(".csv"), args.telemetry):
                proc = subprocess.run(cmd, env=env, stdout=stream, stderr=subprocess.STDOUT)
            try:
                if proc.returncode:
                    raise ValueError(f"engine exited {proc.returncode}")
                data = parse(path.read_text(errors="replace"), case, count)
                if data["k"] != depth:
                    raise ValueError("unexpected effective speculation depth")
                if reference is None:
                    reference = (data["prompt"], data["ids_sha256"])
                if reference != (data["prompt"], data["ids_sha256"]):
                    raise ValueError("prompt length or generated IDs differ from control")
            except ValueError as exc:
                print(f"FAILED {path}: {exc}", file=sys.stderr)
                return 1
            samples[case].append(dict(data, flags=settings, log=path.name))
            print(f"{case:8} {data['spec_tps']:7.2f} tok/s  step1 {data['accept1']:.2%}", flush=True)
    medians = {c: statistics.median(x["spec_tps"] for x in runs) for c, runs in samples.items()}
    for c, rate in medians.items():
        print(f"median {c:8} {rate:7.2f} tok/s  {rate / medians[control] - 1:+.2%}")
    pairs = check_pairs(samples, args.pair) if args.pair else []
    drift = any(p["drift"] for p in pairs)
    if drift:
        print("INCONCLUSIVE: prefill or plain decode drift, see summary.json", file=sys.stderr)
    best = None if drift else recommendation(samples, control)
    if best is not None:
        print(f"recommended for K={depth}: {best}")
    summary = {"median_spec_tps": medians, "samples": samples, "recommended": best,
               "flags": samples[best][0]["flags"] if best is not None else None}
    if pairs:
        summary.update(control=control, pairs=pairs, drift=drift,
                       median_paired_gain=statistics.median(p["gain"] for p in pairs))
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
