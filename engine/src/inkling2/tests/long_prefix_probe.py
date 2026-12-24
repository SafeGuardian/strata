"""Paired native --serve probe. Pass a text token-ID file and a single-slot command.
Example: python3 long_prefix_probe.py ids.txt 16384 -- ./strata-inkling --serve --parallel 1 --native ...
Use no persistent conversation cache. Run with an external timeout and thermal guard.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def request(proc, label, tokens, gen):
    line = "GEN %d temperature=0 " % gen + ",".join(map(str, tokens))
    start = time.monotonic()
    proc.stdin.write(line + "\n")
    proc.stdin.flush()
    ids = []
    first = None
    for line in proc.stdout:
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "ERR":
            raise RuntimeError(line.strip())
        if parts[0] == "T":
            if first is None:
                first = time.monotonic()
            ids.append(int(parts[1]))
        if parts[0] == "DONE":
            if (len(parts) != 9 or int(parts[2]) != len(tokens) or
                    int(parts[1]) != len(ids) or not ids):
                raise RuntimeError("Unexpected response: " + line)
            return dict(case=label, input=len(tokens), reused=int(parts[8]),
                        ttft_ms=round(1000 * (first - start), 2),
                        wall_ms=round(1000 * (time.monotonic() - start), 2),
                        accepted=int(parts[6]), offered=int(parts[7]), tokens=ids)
    raise RuntimeError("Engine stopped during " + label)


def arm(cmd, enabled, cases, gen):
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            text=True, env=dict(os.environ, STRATA_INK_AUTO_PIN=str(enabled)))
    results = {}
    try:
        for line in proc.stdout:
            if line.startswith("READY "):
                break
        else:
            raise RuntimeError("No READY")
        for label, tokens in cases:
            row = request(proc, label, tokens, gen)
            results[label] = row
            print(json.dumps(dict(row, auto_pin=enabled)), flush=True)
        proc.stdin.write("QUIT\n")
        proc.stdin.close()
        if proc.wait(timeout=60):
            raise RuntimeError("Nonzero exit")
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    return results


def main():
    if len(sys.argv) < 5 or sys.argv[3] != "--":
        raise SystemExit(__doc__)
    n = int(sys.argv[2])
    ids = list(map(int, Path(sys.argv[1]).read_text().replace(",", " ").split()))
    gen = int(os.getenv("PROBE_GEN", "32"))
    if n < 8192 or len(ids) < n + 96 or gen < 1:
        raise SystemExit("Require N >= 8192, N + 96 real text IDs, PROBE_GEN >= 1")
    a = ids[:n]
    change = n * 95 // 100
    alt = next(t for t in a if t != a[change])
    b = a[:change] + [alt] + a[change+1:]
    c = b + ids[n:n+96]
    d = [next(t for t in a if t != a[0])] + c[1:]
    cases = [('cold', a), ('edit95', b), ('append96', c), ('head_changed', d)]
    off, on = [arm(sys.argv[4:], i, cases, gen) for i in (0, 1)]
    for label, _ in cases:
        if off[label]['tokens'] != on[label]['tokens']:
            raise SystemExit('Greedy mismatch: ' + label)
    if (on['cold']['reused'] or on['head_changed']['reused'] or
            not (off['edit95']['reused'] < on['edit95']['reused'] <= change)):
        raise SystemExit('Unexpected reuse. Inspect the requested pins and cache settings.')


if __name__ == "__main__":
    main()
