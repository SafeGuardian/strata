# P40 verify experiments, second round

Build with the Pascal FP32 option as in [the first round](inkling-p40-verify.md).
Each switch is opt-in. Set it to 1 before starting the process. Restart with
the switches unset to revert. No changes to draft policy or context limits.

| Switch | Work affected |
| --- | --- |
| STRATA_INK_PASCAL_VERIFY_SF4_F32 | M=2..8. Expand four SF4 nibbles per PRMT directly to float bit patterns, including signed zero. |
| STRATA_INK_PASCAL_PREFILL_SF4_F32 | M>=24. Same decoder in the ordinary expert path. Leave STRATA_INK_PASCAL_PF_MOE unset. |
| STRATA_INK_PASCAL_VERIFY_MX8_F32 | M=2..8. Keep E4M3 conversion results in float. Only applies in layers with resident MX8 experts. Check loader output for transcoding before testing. |
| STRATA_INK_PASCAL_M1_SF4 | M=1. Try the first round's packed SF4 decoder. Leave STRATA_INK_PASCAL_DEC_MOE unset. |
| STRATA_INK_PASCAL_KV_ROWS | Single GPU sm_61, split-K verify M=2..8. Group blocks by KV head and split across query rows for possible L2 reuse. Leave STRATA_INK_VERIFY_SHARED_KV unset. |
| STRATA_INK_PASCAL_DIRECT_TAPS | sm_61 DFlash2. Read the accepted prefix directly when every accepted row index equals its position. Other paths retain compaction. |

The expert switches require sm_61/62. Direct SF4 overrides packed SF4 in
its size range. MX8 can coexist with packed SF4. Direct kernels take priority
over VERIFY_PAIRS. Leave that switch off throughout the comparison.

## P40 validation

1. Build and run the extended parity tool as in the first round, including
   VERIFY_B16 and VERIFY_Q8 for that tool only. Check both SF4 and MX8.
2. Keep the same QKV and draft policy in both arms. Use VERIFY_SF4 and
   PREFILL_SF4 from the first round in both arms. Toggle one new switch
   at a time. Compare M1 separately with draft disabled.
3. Check greedy token IDs against control at 4K, 16K and 22K on real code,
   including rejected drafts and non-contiguous paths. Record plain vs plain
   repeatability and investigate any token divergence before enabling.
4. Alternate ABBA with identical token budgets and initial cache state.
   Record prefill throughput, TTFT, decode throughput, emitted tokens per
   cycle, clocks and temperature. Compare matched thermal conditions.
   Measure KV_ROWS on long contexts and DIRECT_TAPS with draft active.
   Repeat the winning combination against the same control.
