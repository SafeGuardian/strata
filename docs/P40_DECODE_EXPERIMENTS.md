# Pascal decode experiments

Base: e8aa49f (Devin's 107.85 s / 16k-token prefill with `STRATA_Q4_SMEM_ACT=8`).
These are opt-in CUDA experiments, not measured speedups. No new defaults.
Keep the prefill settings and model identical, use the same GPU clocks and context,
and disable speculative decode for the A/B.

| Environment setting | Default | Candidates |
| --- | --- | --- |
| STRATA_Q4_SMEM_ACT (inherited) | unchanged | 8 (known prefill winner) |
| STRATA_Q4_PASCAL_HC_UP | 0 | 2, 4 (1 aliases 2) |
| STRATA_Q4_PASCAL_ROUTER_WARPS | 0 | 2, 4 |
| STRATA_Q4_D_HC (inherited) | unchanged | 0 for this HC experiment |

## HC

For hc=4, hidden=2048, rank=256, the original one-token up/mix
recomputes the same SiLU + FWHT128 of the down output in each of 1024
CTAs. The experimental path runs that transform once in FP32 using the
existing down-act-rot helper, reuses the already allocated rot scratch,
and sends each lane's eight transformed values to the up/mix as float4
loads. DPB=4 also amortizes those values over a second output per warp.
Packed and file S8_K weights use their original decode math and reduction
order. No additional device allocation, no host synchronization. The
existing explicit STRATA_Q4_D_HC=1 path takes precedence. Other shapes
and multi-token paths fall back to their original kernels. This adds one
graph node per HC read, so measure whether saved work beats launch and
L2 traffic.

## Router

At E=160 the original 8-warps/CTA dispatch has 21 CTAs (at most 21 of
30 P40 SMs can have work at launch). The alternative uses 41 or 81 CTAs,
two or four rows per CTA, retaining the original FP32/BF16 per-row dot,
softmax, and stable top-k. Each writer publishes its logits before the
block ticket; the last block performs selection. Additional fences and
ticket contention can outweigh the additional parallelism. This applies
only for the supported one-token fused router shapes. The routed and
shared expert GEMVs are not changed. STRATA_Q4_D_ROUTER controls the
existing per-warp prefetch and may be tested separately with the same
case set.

## Measurements

Use the exact single-prompt, non-speculative engine command used for the
known prefill run. Supply a new directory each time:

```sh
python3 tools/bench_p40_decode_ab.py --repeat 1 --out-dir /tmp/p40-ab -- \
    <existing plain-decode command>
```

The runner pins SMEM_ACT=8 and D_HC=0 in every process, isolates each flag,
records raw logs and medians, and fails if full generated token IDs or
counts differ from baseline, or if the expected single-prompt log is
missing. An ID match is a necessary smoke gate, not evidence of bitwise
equality of logits or recurrent state. After 128-token screening, repeat
the winning case at 512, then 2048 tokens with real prompts and a long
context. For combinations, explicitly add `--case hc4-router4` (or the
relevant pair); use at least two repeats for confirmation.

Run unprofiled throughput first: the engine disables dual-stream overlap
when profiling, so section times and production throughput are not
interchangeable. router_shared is not just the router: it includes the
shared expert GEMVs, SwiGLU, and rotation. Measure subkernels before
attributing all its time to routing.

No SM61 compilation, kernel resource report, GPU A/B, or numerical
equivalence test has been performed for these new paths.
