# Inkling on sm_61, small-batch and prompt experiments

All new switches default off. Use a clean CUDA build with
STRATA_INK_PASCAL_FP32 defined. Set environment variables before startup
and restart between variants. The experiments apply to eligible shapes,
including short prompt tails and concurrent batches with the same shape.

| Set to 1 | Change |
| --- | --- |
| STRATA_INK_PASCAL_VERIFY_SF4 | Select the two half magnitudes from register bytes, then restore both signs. M=2..8. |
| STRATA_INK_PASCAL_VERIFY_PAIRS | Process two token rows per SF4/MX8 expert tile instead of four. M=2..8. |
| STRATA_INK_PASCAL_PREFILL_SF4 | Same SF4 unpacking on the ordinary large-batch path at M>=24. Leave STRATA_INK_PASCAL_PF_MOE unset to test it. |
| STRATA_INK_PASCAL_VERIFY_B16 | Exact M=4..8 BF16 projection with a 256-column activation tile. |
| STRATA_INK_PASCAL_VERIFY_Q8 | Exact M=4..8 Q8 projection with 12 groups per tile. |
| STRATA_INK_PASCAL_DF2_LONG | Cap the mapped-codebook cost at 0.1 below 32768 positions on sm_61 without layer split or host experts. |

The expert switches also cover sm_62. Dense switches use the existing
sm_61 dispatch, K=2304 or 3072 and the existing Q8 scratch guards. The
new tiles can increase barrier overhead or reread expert weights. Profile
each independently. No throughput improvement is assumed.

## Test order

On a CUDA host, from the repository root, build the standalone test with
the same toolchain as the engine. Supply the usual CUDA include and library
paths if they are outside the toolkit. Use a clean shell without earlier
Pascal switches.

```sh
nvcc -std=c++17 -arch=sm_61 -O3 -DSTRATA_INK_PASCAL_FP32=1 \
  -Iengine/include -Iengine/src/inkling2 -Iengine/src/inkling2/cuda \
  tools/ink_pascal_verify.cu -lcublas -o /tmp/ink-p40-verify
STRATA_INK_PASCAL_VERIFY_B16=1 STRATA_INK_PASCAL_VERIFY_Q8=1 /tmp/ink-p40-verify
```

The test compares dense dispatch and output bytes and checks expert
gate/up and down outputs for 1, 2, 3, 5, 8 and 25 routed rows. Run the
engine's own spec check too. Report greedy token equality and repeat-run
plain logit hashes separately. Keep the original result, including failures.

1. Fix the real corpus, prompts, output limit, QKV and draft settings.
   Start on one stream with FORCE as control. Compare VERIFY_SF4, PAIRS,
   both together, B16 and Q8 separately. Repeat winners in ADAPT without
   FORCE. Compare PREFILL_SF4 separately on uncached prompts.
2. On 16K, 22K and 30720 compare FORCE alone, FORCE + DF2_LONG, then
   FORCE + STRATA_INK_DFLASH2_CODEBOOK=device without DF2_LONG if VRAM
   allows. The last variant changes placement AND removes the cost.
   The original host penalty reaches 0.5 at position 24776, forcing M=1.
   LONG changes only the estimate. It does not allocate larger buffers,
   change maximum context or bypass admission checks. It also changes
   the cost at shorter positions above 6593. Verify with STRATA_INK_DF2_HIST=1.
3. For global attention compare the existing STRATA_INK_VERIFY_SHARED_KV=all
   with STRATA_INK_VERIFY_SHARED_ROWS=2 or 4. A numeric KV flag alone only
   covers a host tail. Check startup self-test output.
4. STRATA_INK_SPEC_LOG=1 reports aggregate draft, verify, argmax and commit
   times (commit includes ingest). It synchronizes the stream. Unset it and
   all profiling switches during interleaved timing runs. Record TTFT, wall
   decode rate, width histogram, clock, temperature, VRAM and throttling.
   Recheck concurrency separately. Roll back by unsetting the new switches
   and restarting.
