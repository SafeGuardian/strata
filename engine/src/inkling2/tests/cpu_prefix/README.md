# Inkling M1 prefix placement experiment

This is a stand-alone measurement tool. It does not change model inference, create a network listener or read a model. Use it to decide whether to wire prefix computation into global attention. Default-off by construction.

## Run

Build on **each** host with AVX2 and FMA. Check CPU flags first. Use a developer account with an already trusted SSH alias for the second host. The remote binary path is relative to that account's home directory.

```sh
cd engine/src/inkling2/tests/cpu_prefix
g++ -std=c++17 -O3 -mavx2 -mfma -fopenmp prefix.cpp -o prefix
./prefix
# On the remote host only
install -Dm755 prefix "$HOME/ink-prefix/prefix"
```

On the P40 host, in this directory (Python 3.9+):

```sh
# Two local workers for protocol smoke only
python3 probe.py --local 129 --remote 127 --local-threads 2 --remote-threads 2 --repeat 3
# Separate placement cases; replace cpu-box with your trusted SSH alias
python3 probe.py --local 4096 --remote 0 --local-threads 6
python3 probe.py --local 0 --remote 8192 --host cpu-box --remote-threads 12
python3 probe.py --local 4096 --remote 8192 --host cpu-box --local-threads 6 --remote-threads 12
```

The two concurrent workers own [0,local) and [local,local+remote). Set either count to 0 to omit the worker. Check the actual number of **global** visits in the manifest and override --visits as needed (default 8). Sweep 1024, 2048, 4096, 8192 and 16384 positions per worker, then tune threads per socket. Measure remote NUMA placement separately. Keep CPU capacity free for CUDA submission. Do not compare loopback figures to two-host figures.

## What is timed

Persistent processes synthesize separate deterministic FP8 E4M3FN key/value cells with independent FP32 scales per head and position. At 8 visits this costs 16.5 KiB per prefix token (132 MiB for 8192 tokens). The CPU uses a synthetic interleaved layout. Initial placement, real KV export, rolling updates and snapshot invalidation are excluded. Both workers receive the same 12,288-byte FP32 query per visit. Each returns a 12,480-byte FP32 partial (max, denominator, weighted vector) plus 8 timing bytes. The workers run in parallel, visits are serial. Two warm-ups are excluded. Times include Python scheduling and SSH when enabled, and exclude the final merge and CUDA transfers. Check the difference between concurrent latency and individual worker compute time. This measures a prototype transport, not a lower bound for all implementations.

The CPU prefix must lie entirely outside the relative bias window. Inkling clamps the distant table entry to zero. In a future integrated backend retain the recent suffix, the single sink and the output gate on GPU. Merge all partials once using the common maximum before normalizing. No truncation. Different FP summation orders can change greedy ties. The worker checks split + sink against scalar FP64 on 131 synthetic positions at startup. The driver checks repeatability on the first visit and reports a synthetic merged checksum.

## Decision rule

Measure GPU global-attention time at 126976 with PIPE_M1, and its time with the proposed prefix excluded, in a controlled harness. For each sequential visit the relevant latency is approximately max(GPU suffix, local CPU, remote CPU including transport) plus staging and merge. Measure end to end before claiming gains. At 20.3 tok/s the existing whole-token budget is 49.26 ms; a 25 tok/s target requires saving 9.26 ms. A CPU path alone taking 49 ms per token leaves practically no headroom. Collect p50/p95, CPU load and GPU clocks. Reject samples with guard pauses.

Before any serving integration require real KV parity tests, prefix versioning across edits/rollback, bounded timeouts and GPU recovery on worker loss. This probe fails the run on a missing worker. It never silently drops a shard.
