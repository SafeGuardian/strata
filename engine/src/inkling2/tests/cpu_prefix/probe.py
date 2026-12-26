"""Measure the critical path of two concurrent Inkling M1 prefix workers."""
import argparse
import asyncio
import math
import random
import statistics
import struct
import time
from pathlib import Path

QUERY = struct.Struct("<3072f")
REPLY = struct.Struct("<d3120f")


async def start(args, remote):
    n = args.remote if remote else args.local
    cmd = [str(Path(__file__).with_name("prefix").resolve())]
    if remote and args.host:
        cmd = ["ssh", "-T", "-oBatchMode=yes", "-oConnectTimeout=10",
               "-oStrictHostKeyChecking=yes", "--", args.host, "./ink-prefix/prefix"]
    cmd.extend(map(str, (args.local if remote else 0, n, args.visits,
                         args.remote_threads if remote else args.local_threads)))
    p = await asyncio.create_subprocess_exec(*cmd, stdin=asyncio.subprocess.PIPE,
                                             stdout=asyncio.subprocess.PIPE)
    try:
        if await asyncio.wait_for(p.stdout.readline(), 120) != b"ready\n":
            raise RuntimeError("worker failed startup or parity")
    except BaseException:
        await stop(p)
        raise
    return p


async def stop(p):
    p.stdin.close()
    try:
        await asyncio.wait_for(p.wait(), 5)
    except asyncio.TimeoutError:
        p.kill()
        await p.wait()


async def exchange(p, query):
    p.stdin.write(query)
    await p.stdin.drain()
    return await p.stdout.readexactly(REPLY.size)


def merge(parts):
    # Synthetic zero-logit sink counted exactly once. Kept outside timers.
    values = []
    for h in range(24):
        i = 1 + h * 130
        m = max(0., *(part[i] for part in parts))
        weights = [math.exp(part[i]-m) for part in parts]
        den = math.exp(-m) + sum(w*p[i+1] for w, p in zip(weights, parts))
        for d in range(128):
            values.append(sum(w*p[i+2+d] for w, p in zip(weights, parts))/den)
    return values


def report(label, data):
    p95 = sorted(data)[math.ceil(.95*len(data))-1]
    print(f"{label}: median={statistics.median(data):.3f} ms p95={p95:.3f} ms")


async def main(a):
    workers = {}
    rng = random.Random(2026)
    queries = [QUERY.pack(*(rng.uniform(-1, 1) for _ in range(3072)))
               for _ in range(a.visits)]
    try:
        for name in ("local", "remote"):
            if getattr(a, name):
                workers[name] = await start(a, name == "remote")
        costs = {name: [] for name in workers}
        totals = []
        first = None
        for rep in range(a.repeat+2):
            elapsed = 0.
            cpu = dict.fromkeys(workers, 0.)
            for visit, query in enumerate(queries):
                t = time.perf_counter()
                raw = await asyncio.wait_for(asyncio.gather(
                    *(exchange(p, query) for p in workers.values())), 30)
                elapsed += (time.perf_counter()-t)*1000
                for name, response in zip(workers, raw):
                    cpu[name] += struct.unpack_from("<d", response)[0]/1000
                if visit == 0:
                    out = merge([REPLY.unpack(x) for x in raw])
                    if not all(map(math.isfinite, out)) or (first and out != first):
                        raise RuntimeError("unstable merged output")
                    first = out
            if rep >= 2:
                totals.append(elapsed)
                for name in workers:
                    costs[name].append(cpu[name])
        print(f"visits={a.visits} local={a.local} remote={a.remote} "
              f"transport={'ssh' if a.host else 'local pipes'}")
        for name in workers:
            report(name + " compute/token", costs[name])
        report("concurrent round trips/token", totals)
        print(f"first visit merged checksum={sum(first):.8f}")
    finally:
        await asyncio.gather(*(stop(p) for p in workers.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", help="known SSH alias, omit for loopback smoke")
    for key, default in (("local", 4096), ("remote", 8192), ("local-threads", 6),
                         ("remote-threads", 12), ("visits", 8), ("repeat", 20)):
        parser.add_argument("--"+key, type=int, default=default)
    a = parser.parse_args()
    if not (0 <= a.local <= 32768 and 0 <= a.remote <= 32768 and a.local+a.remote
            and 1 <= a.visits <= 48 and 1 <= a.repeat <= 10000
            and 1 <= a.local_threads <= 128 and 1 <= a.remote_threads <= 128):
        parser.error("invalid shard, visit, repeat or thread count")
    asyncio.run(main(a))
