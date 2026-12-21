"""Run a private native Inkling server twice. Never attach to a live instance."""
import argparse
import os
from pathlib import Path
import queue
import subprocess
import threading
import time


def run(cmd, prompts, lengths, multi, timeout):
    env = os.environ.copy()
    env["STRATA_INK_PASCAL_DF2_MULTI"] = str(int(multi))
    args = cmd + ["--serve", "--parallel", str(len(prompts)), "--draft",
                  "dflash2" if multi else "off"]
    proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, env=env)
    lines = queue.Queue()
    seen = threading.Event()

    def read():
        for line in proc.stdout:
            lines.put(line.split())
        lines.put(["ERR", "engine exited"])

    def logs():
        for line in proc.stderr:
            if "[DF2-MULTI] batch=" in line:
                seen.set()
            if "DF2-MULTI" in line or "error" in line.lower():
                print(line.rstrip(), flush=True)

    threads = [threading.Thread(target=f, daemon=True) for f in (read, logs)]
    for thread in threads:
        thread.start()
    deadline = time.monotonic() + timeout

    def recv():
        while True:
            try:
                line = lines.get(timeout=max(0, deadline - time.monotonic()))
            except queue.Empty:
                raise TimeoutError("native server timed out") from None
            if line and line[0] == "ERR":
                raise RuntimeError(" ".join(line))
            if line:
                return line

    outputs = {k: [] for k in prompts}
    try:
        while recv()[0] != "READY":
            pass
        groups = [list(prompts)] if multi else [[k] for k in prompts]
        for group in groups:
            pending = set(group)
            first, last = {}, {}
            start = time.monotonic()
            proc.stdin.write("".join(
                f"GENERATE {k} {lengths[k]} temperature=0 {prompts[k]}\n" for k in group))
            proc.stdin.flush()
            while pending:
                line = recv()
                if line[0] not in ("T", "DONE"):
                    continue
                k = line[1]
                if k not in pending:
                    raise RuntimeError(f"unexpected stream {k}")
                elapsed = time.monotonic() - start
                if line[0] == "T":
                    first.setdefault(k, elapsed)
                    last[k] = elapsed
                    outputs[k].append(int(line[2]))
                else:
                    if (len(outputs[k]) < 2 or len(outputs[k]) != int(line[2])
                            or line[6] not in ("stop", "length")):
                        raise RuntimeError(f"invalid or short stream {line}")
                    pending.remove(k)
                    print(f"{k} tokens={len(outputs[k])} ttft={first[k]:.3f}s "
                          f"last={last[k]:.3f}s reason={line[6]}")
            if multi and max(first.values()) >= min(last.values()):
                raise RuntimeError("streams did not all overlap; try longer outputs")
        proc.stdin.write("QUIT\n")
        proc.stdin.close()
        if proc.wait(timeout=60):
            raise RuntimeError("engine failed during shutdown")
        for thread in threads:
            thread.join(timeout=3)
        if multi and not seen.is_set():
            raise RuntimeError("no P40 multi-chain verification occurred")
        return outputs
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids", action="append", required=True, type=Path)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("engine", nargs=argparse.REMAINDER)
    opts = parser.parse_args()
    cmd = opts.engine[1:] if opts.engine[:1] == ["--"] else opts.engine
    if not cmd or not 2 <= len(opts.ids) <= 4 or opts.tokens < 16:
        parser.error("supply 2-4 --ids files, >=16 tokens and -- ENGINE --native MODEL")
    prompts = {}
    for i, path in enumerate(opts.ids):
        ids = path.read_text().replace(",", " ").split()
        if not ids or not all(x.isascii() and x.isdigit() and int(x) < 2**31 for x in ids):
            parser.error("expected a nonempty list of token IDs")
        prompts[f"r{i}"] = ",".join(str(int(x)) for x in ids)
    if len(set(prompts.values())) != len(prompts):
        parser.error("use distinct prompts to test isolation")
    lengths = {k: opts.tokens - 2*i for i, k in enumerate(prompts)}
    reference = run(cmd, prompts, lengths, False, opts.timeout)
    result = run(cmd, prompts, lengths, True, opts.timeout)
    for k in prompts:
        if reference[k] != result[k]:
            ix = next((i for i, pair in enumerate(zip(reference[k], result[k]))
                       if pair[0] != pair[1]), min(len(reference[k]), len(result[k])))
            raise RuntimeError(f"{k} greedy divergence at token {ix}")
    print("Overlapping streams match serial greedy tokens")


if __name__ == "__main__":
    main()
