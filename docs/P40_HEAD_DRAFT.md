# P40 target head and MTP experiments

Base commit [38ba6994](https://github.com/SafeGuardian/strata/commit/38ba69949f75e88a0092e68b2fb37775891e244e).
Each experiment is disabled by default. Set variables before starting the process.
Only CUDA devices with compute capability 6.1 opt in. No changes to routed MoE,
model files, saved weights, or the default server configuration.

## Switches

| Environment variable | Values | Effect |
| --- | --- | --- |
| STRATA_Q4_PASCAL_HEAD | 1, 2 | Target S8 LM head, one or two output rows per warp |
| STRATA_Q4_PASCAL_DRAFT | 1 | MTP dense weights in Q8 groups of 64, FP32 inputs |
| STRATA_Q4_PASCAL_DRAFT | 2 | Same weights with Q8 inputs and DP4A for batches of 1–16 |
| STRATA_Q4_PASCAL_DRAFT | 3 | Mode 2 with input reuse across Q/K/V/indexer and across shared gate/up |
| STRATA_Q4_PASCAL_DRAFT_HEAD | 1, 2 | Separate Q4 draft vocabulary projection with FP32 or Q8/DP4A inputs |

Unset, zero and unrecognized values disable each switch. The two draft switches
are independent. STRATA_EXACT=1, STRATA_Q4_ARCH_EXACT=1 or STRATA_Q4_MTP_F32=1
blocks both. Hold the existing dense DP4A switch at zero for the comparisons.
The global STRATA_Q4_ARCH switch alone never enables these experiments.

The target kernel requires packed S8, width 2048, 1–4 logit rows, and an output
vocabulary divisible by the selected rows per warp. Segmented requests and
unsupported shapes keep the existing dispatch. Both variants compute the full
vocabulary. They retain the two partial sums of the reference split GEMV, with
even and odd superblocks reduced separately inside one warp. Test rounding
against the stock build using the same compiler flags. A target head dispatch
at n=1 alone does not establish that the verify window used the new kernel.

The draft projections use lossy quantization. The original target still checks
proposals. Recheck acceptance on code, Russian text and tool calls. The router
weights and small HC injection matrices stay FP32 in draft trunk modes. Each
mode 3 body quantizes each shared input once on its stream, saving up to four
quantization launches. The Q4 draft head is built at startup from raw or packed
S8 and uses the existing --mtp-vocab row limit. For 65536 rows at width 2048,
the separate allocation is 72 MiB including scales. Screen heads take priority.
If memory or S8 data is unavailable, the Q4 draft head falls back to stock.

## Checks on the P40

From the repository root with a CUDA 12 toolkit, build the normal q4-lite binary
as on the baseline. For the standalone logits test use the engine's floating
point compiler options as well.

```sh
python3 tools/test_p40_head_draft.py
nvcc -O3 -std=c++17 -arch=sm_61 -Iengine/include -Iengine/src/q4lite \
  tools/test_p40_head.cu engine/src/q4lite/q4_gemv.cu -o /tmp/test_p40_head
STRATA_Q4_D_DP4A=0 /tmp/test_p40_head
```

The standalone test compares every FP32 output bit with gemv_s8_split on a
synthetic 1026-row matrix for both row counts and N=1,2,3,4. It also checks
fallback shapes. Stop using the target kernel if it fails.

## End-to-end comparison

Set ENGINE, MODEL, PLE, MTP and IDS to local paths. IDS must contain one
comma-separated list of prompt token IDs. Keep the existing context, prefill,
power limit, clocks, MTP vocab and any MoE flags fixed across all cases.

```sh
python3 tools/bench_p40_head_draft.py --out-dir /tmp/p40-screen --repeat 1 -- \
  "$ENGINE" --model "$MODEL" --ple-gguf "$PLE" --mtp "$MTP" \
  --prompts "$IDS" --gen 128 --spec 1
```

The default run compares base, head1, head2, w8, dp4a, reuse, q4 and q4dp.
Use a fresh output directory for each run. To retest selected cases, put
`--case head1 --case reuse --case combo1` before the command separator.
Combo1 and combo2 combine the respective target head with draft mode 3 and
draft head mode 2. Repeat finalists at least three times with --gen 512 and
2048. Compare --spec 1, 2 and 3 in separate runs. Use both short prompts
and a real long Mevin prompt. Keep --profile off.

The runner uses a fresh process for each case, alternates run order, forces
STRATA_Q4_D_DP4A=0 and disables the optional screen for every case including
base. It checks the engine's IDENTICAL result, expected depth, complete ID
sequence against the first baseline and dispatch markers. A missing marker
stops the run. Markers describe selection during graph construction or eager
execution, not counts of GPU replays. Logs include generated IDs, so keep them
local. summary.json contains medians, per-run acceptance, rounds, rates and
ID digests. Rank by end-to-end spec tokens/s. The graph path's verify_ms
includes the rest of the round.

## Validation at submission

Both edited CUDA translation units compiled separately with CUDA 12.8.93,
-O3 and sm_61. The local toolkit needed matching noexcept declarations for
sinpi/cospi and their float forms with the host libc. No toolkit changes are
part of this branch. The eight target kernels used 32–69 registers per thread
with zero reported spills in this build. The standalone GPU test linked.
CPU runner tests passed. No GPU was available for logits, acceptance, throughput
or memory measurements. Full application linking, HIP and the repository-wide
pre-merge suite remain unverified. No speedup is claimed.
