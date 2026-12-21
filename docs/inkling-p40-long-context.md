# Inkling long-context experiments on Tesla P40

Start from the same binary and restart it between arms. All new switches are
off by default. Keep the verified SF4, draft policy and context limits
identical across arms. Keep DF2_LONG enabled for both arms at 30K if needed.
Measure a real code prompt with the same continuation budget at 16K, 22K
and 30K. Use 4K as a regression check.

## Single-GPU global verify attention, sm_61, M=2..8

- STRATA_INK_PASCAL_VERIFY_KV_TILE=2 or 4 groups that many query rows
  per block. Each warp holds its queries in registers and reads a committed
  KV cell once for the group. Tree rows still use their own ancestors.
  The value 1 aliases 2. Try 2 first to limit register pressure.
- STRATA_INK_PASCAL_LONG_ATTN=1 caches the last relative bias for splits
  where every valid row is beyond the relative table range. Alone this
  uses the register kernel with one row. Combine with TILE=2 or 4 to
  isolate the effect of caching bias at a fixed group size.

Look for "Pascal verify" and "self-check=passed". The startup check
compares partials with the original kernel for eight and five rows on
FP16 synthetic KV. A mismatch disables the experiment. Keep KV_ROWS and
the old shared switch unset for the control. As a separate comparison,
use STRATA_INK_VERIFY_SHARED_KV=all with STRATA_INK_VERIFY_SHARED_ROWS=2
and no new attention flags. The older value 1 only covers a host tail.
The new kernels take precedence on eligible visits. SWA is unchanged.

## DFlash2

- STRATA_INK_DF2_COST_ADAPT=1 tests the native window, M4 and M8 in
  sequence on eligible single-stream greedy P40 cycles. It still needs
  drafting enabled. Use FORCE for the first comparison and leave WINDOW
  off. Existing plain backoff takes priority when ADAPT is on.
  The first cycle in each arm warms up. Six timed cycles per arm select
  the lowest host milliseconds per emitted token. A fixed window needs
  a 3% win. Hold for 64 cycles, then resample. Discontinuities and
  crossings of 8192-token buckets reset sampling. The last fewer than
  eight available outputs are excluded. This changes verify width only.
  Use spec logging to see DF2-COST, then time without profiling.
- Separately compare the existing STRATA_INK_DFLASH2_CODEBOOK=host and
  STRATA_INK_DFLASH2_CODEBOOK=vram. Check free VRAM before trying device
  placement and record any change in expert or KV residency.

## Validation

Run the host policy test from the repository root:

```sh
c++ -std=c++17 -Iengine/include tools/ink_df2_cost_test.cpp -o /tmp/ink-cost && /tmp/ink-cost
```

Check token IDs against plain greedy and repeat plain vs plain. Include
rejected drafts, partial groups and the 30K case. Use at least 1024 output
tokens for cost tuning when there is room. Alternate ABBA with matching
clocks, temperature, initial cache and prompts. Record decode tokens/s,
emitted tokens/cycle, M histogram, attention time per M, TTFT and peak
VRAM. Compare the winning combination against the control again.
