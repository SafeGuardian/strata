# Inkling on P40: choose the verify path by width

These experiments extend the [long-context tests](inkling-p40-long-context.md).
All three switches default to off. Restart between runs. Keep the same
verified SF4 settings, draft enablement and long-context override in each arm.

## Attention

- STRATA_INK_PASCAL_ATTN_AUTO=1 leaves M1–M3 on the existing path.
  M4–M5 use two-row shared Q. M6–M8 use two-row register Q.
  STRATA_INK_PASCAL_LONG_ATTN=1 adds clamped bias caching for M6–M8.
- STRATA_INK_PASCAL_ONE_EXP=1 computes one exponential per finite
  online-softmax update. The winning term is exp(0) = 1. This keeps the
  accumulator order. Alone it uses two-row shared Q for M2–M8.
  With AUTO it modifies both selected kernels for M4–M8.

These switches replace the manual tile selector for single-GPU sm_61
global tree verification. SWA stays unchanged. Each selected M must pass
a synthetic FP16 partials check during initialization or that width falls
back. Inspect the Pascal schedule log. Leave KV_ROWS, VERIFY_KV_TILE and
VERIFY_SHARED_KV unset except for explicit controls. Width is a graph
cache key. The schedule never assumes a fixed live position at capture.

## Draft width

STRATA_INK_DF2_COST_ADAPT_V2=1 takes precedence over COST_ADAPT and
WINDOW. It uses the same greedy eligibility requirements as v1. Keep
FORCE enabled for the comparison. It does not override the long-context
cutoff. The final fewer than eight available outputs are excluded.

The policy uses the existing draft prefix probabilities, with no second
draft. It preserves native M1/M2, compares M3 through M8 using expected
progress per millisecond and updates moving averages of measured time,
emitted tokens and predicted progress. Unmeasured widths use a linear
prior scaled by recent times. First observations are excluded for graph
warmup. A 3% margin favors native. A near-best under-sampled alternative
can be tried every 16 cycles. Position gaps and 8192-token bucket changes
reset the model. The constants are experimental. Enable spec logging for
DF2-COST-V2 lines, then disable profiling for wall-clock tests.

## Validation on hardware

1. Run the existing host check including v2:

       c++ -std=c++17 -Iengine/include tools/ink_df2_cost_test.cpp -o /tmp/ink-cost && /tmp/ink-cost

2. Compare control, VERIFY_SHARED_KV=all with VERIFY_SHARED_ROWS=2,
   ONE_EXP alone, AUTO alone, AUTO + ONE_EXP, v2 alone, then the best
   attention arm with v2. Compare v2 with native and v1 separately.
3. Check greedy IDs against repeated plain runs at 4K, 16K, 22K and 30K.
   Include rejected drafts, partial groups and consecutive requests.
4. Use matched ABBA code prompts with at least 1024 generated tokens if
   space permits. Log clocks, temperature, M counts, emitted tokens/cycle,
   decode tokens/s and TTFT. Profile attention and verify by M separately.
   Compare AUTO against AUTO + ONE_EXP to isolate softmax cost.
