"""Audit a finished bench_p40_gdn.py --pair directory without running the engine."""
import argparse
import csv
import json
from pathlib import Path
import re
from statistics import median

from bench_p40_gdn import PAIRS, SPEC, check_pairs, parse, recommendation


def number(value):
    match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)\s*(?:MHz|W|%|C)?", value.strip())
    return float(match[1]) if match else None


def gpu_stats(path, gpu):
    # The runner queries a fixed field order. Drivers vary in header aliases and units.
    if not path.is_file():
        return {"status": "missing"}
    rows = []
    skipped = 0
    with path.open(encoding="utf-8-sig", errors="replace", newline="") as stream:
        for fields in csv.reader(stream, skipinitialspace=True):
            if not fields or fields[0].strip().lower() == "timestamp":
                continue
            if len(fields) != 8 or not fields[1].strip().isdigit():
                skipped += 1
                continue
            if int(fields[1]) == gpu:
                rows.append([number(v) for v in fields[3:]])
    busy = [r for r in rows if r[4] is not None and r[4] >= 90]
    result = dict(status="ok" if busy else "no busy samples", total=len(rows),
                  busy=len(busy), skipped=skipped)
    for i, key in enumerate(("sm_mhz", "mem_mhz", "temp_c", "power_w")):
        values = [r[i] for r in busy if r[i] is not None]
        if values:
            result[key] = dict(min=min(values), median=median(values), max=max(values))
    return result


def audit(folder, gpu=0):
    recorded = json.loads((folder / "summary.json").read_text())["samples"]
    if len(recorded) != 2 or "prod" not in recorded or not set(recorded) <= PAIRS.keys():
        raise ValueError("expected a production pair")
    candidate, = set(recorded) - {"prod"}
    n = len(recorded["prod"])
    if not n or len(recorded[candidate]) != n:
        raise ValueError("incomplete pairs")
    samples = {"prod": [], candidate: []}
    sequence = []
    reference = None
    for i in range(n):
        for case in (("prod", candidate) if i % 2 == 0 else (candidate, "prod")):
            name = f"{i:02}-{case}.log"
            saved = recorded[case][i]
            if saved["log"] != name:
                raise ValueError(f"unexpected file order for {name}")
            log = (folder / name).read_text(errors="replace")
            spec = SPEC.search(log)
            if not spec or "p40-gdn profile" in log or "spec profile (" in log:
                raise ValueError(f"missing unprofiled IDENTICAL result in {name}")
            data = parse(log, case, int(spec[2]))
            if data["k"] != 1 or any(saved[key] != value for key, value in data.items()):
                raise ValueError(f"summary mismatch or wrong K in {name}")
            identity = data["prompt"], data["ids_sha256"]
            if reference is None:
                reference = identity
            elif identity != reference:
                raise ValueError(f"different prompt length or generated IDs in {name}")
            data.update(log=name, gpu=gpu_stats((folder / name).with_suffix(".csv"), gpu))
            samples[case].append(data)
            sequence.append(data)
    pairs = check_pairs(samples, candidate)
    for i, pair in enumerate(pairs):
        pair["order"] = "BA" if i % 2 else "AB"
        a, b = samples["prod"][i], samples[candidate][i]
        pair["rounds_changed"] = a["rounds"] != b["rounds"]
        pair["acceptance_changed"] = a["accept1"] != b["accept1"]
    by_order = {order: median(p["gain"] for p in pairs if p["order"] == order)
                for order in ("AB", "BA") if any(p["order"] == order for p in pairs)}
    drift = any(p["drift"] for p in pairs)
    return dict(candidate=candidate, gpu=gpu, runs=sequence, pairs=pairs,
                median_gain=median(p["gain"] for p in pairs), by_order=by_order,
                recommended=None if drift else recommendation(samples, "prod"))


def show(result):
    print(f"A=prod B={result['candidate']} GPU={result['gpu']}  busy >=90% across whole runs")
    print("log                      spec   plain   pf_s  rounds  accept  busy/all  SM_min/med  mem_med  C_max  W_med")
    for run in result["runs"]:
        g = run["gpu"]
        def field(name, stat="median"):
            value = g.get(name, {}).get(stat)
            return "-" if value is None else f"{value:.0f}"
        count = f"{g['busy']}/{g['total']}" if "busy" in g else "missing"
        sm = field("sm_mhz", "min") + "/" + field("sm_mhz")
        print(f"{run['log']:23} {run['spec_tps']:6.2f} {run['plain_tps']:6.2f} {run['prefill_s']:6.2f}"
              f" {run['rounds']:7} {run['accept1']:7.1%} {count:>9} {sm:>11} {field('mem_mhz'):>8}"
              f" {field('temp_c','max'):>6} {field('power_w'):>6}")
    for i, p in enumerate(result["pairs"]):
        flags = list(p["drift"])
        flags += [k for k in ("rounds_changed", "acceptance_changed") if p[k]]
        print(f"{i:02} {p['order']} {p['gain']:+.2%} {' '.join(flags)}")
    print("Median paired gain", f"{result['median_gain']:+.2%}",
          *(f"{k} {v:+.2%}" for k, v in result["by_order"].items()))
    print("Runner screening result", result["recommended"] or "inconclusive")
    print("GPU samples include load, prefill and both decode phases. No phase timestamps.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        report = audit(args.folder, args.gpu)
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            show(report)
    except (OSError, KeyError, TypeError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
