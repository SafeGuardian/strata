# P40 / sm_61 grouped prefill experiment

Use the same binary and restart between settings. STRATA_PASCAL_MMQ=1
opts in on sm_61 only. Unset the variable to disable. No changes to
checkpoint layout, attention, the router or the speculative algorithm.
The two engines use different codecs and have separate eligibility gates.

## Standalone q4lite tile test

From the checkout root, with GCC 12+ on Linux (C++20 and _Float16):

    python3 engine/tests/q4lite/test_pascal_mmq.py

On a P40 with CUDA 12.x, run both:

    python3 engine/tests/q4lite/test_pascal_mmq.py --cuda
    python3 engine/tests/q4lite/test_pascal_mmq.py --sanitize

The test extracts the production q4lite codecs and kernel, compares GU and
DN against an independent scalar reference for codes 1..8, and checks
permuted writes, both slab layouts, tail rows, and partial/full tiles.
CPU execution emulates barriers, not CUDA timing or memory semantics.
Run the full engine build and GPU checks before considering promotion.

## q4lite / native S_K packs

Start with the model's normal flags, draft off, a fixed prompt and fixed
chunk size. Sample in this order, then reverse.

| Case | STRATA_Q4_D_GRP | STRATA_Q4_PF_Q8 | STRATA_PASCAL_MMQ |
| --- | --- | --- | --- |
| float control | 32 | unset | unset |
| stock Q8 control | 32 | 4096 | unset |
| new Q8 tile | 32 | 4096 | 1 |

Use a chunk between 32 and 4096 tokens here. PF_Q8 is the existing
activation buffer row cap, not a boolean. It can affect small windows
including decode independently of this patch. Keep other Q8 overrides off.
The new tile needs grouped Q8 calls with at least 32 tokens, dimensions
divisible by 256, and logs both [pascal-mmq] q4lite GU and DN.
No dispatch means no measurement. A null slab is still skipped.

**Quality**: Q8 activations are lossy relative to float. The new tile also
changes FP accumulation order vs stock Q8. Neither greedy identity nor
speedup is guaranteed. Compare logits, held-out perplexity, greedy token
hashes, tool-call correctness and long-context retrieval before rollout.
Keep the float path for exact inference.

## Common native GGUF K-quant prefill, separate from q4lite

Compare STRATA_EXPERT_I8=1 with and without STRATA_PASCAL_MMQ=1.
Leave STRATA_I8_TM unset. The new 16-entry specialization only applies
when native_expert_i8 is already selected, both GU and DN use supported
types 12..14, and integer average entries per expert in the launch is <=16.
All stock eligibility checks (including Q4_K down build/quality guards)
remain in force. Try a 512-token chunk for 256 experts and top-8, and
inspect [pascal-mmq] native_i8 TM=1. Use STRATA_I8_COUNT=1 and
STRATA_PREFILL_TIMING=1 for diagnostics only. Check native expert parity
against the stock I8 path on device. No claim for Inkling or dense layers.

## Measurement

Verify sm_61 SASS and the deployed commit. Warm weights, reset KV, use the
same token IDs, placement, context, clocks and chunk size in each matched
pair. Exclude thermal pauses and other inference. Compare at least three
ABBA pairs at 4K and 16K. Report median prompt tokens/s, TTFT, decode,
GPU memory and active kernel time. Confirm actual execution in a separate
node-level Nsight trace. The once-only launcher messages show submission,
not successful completion. Do not mix across models or quants.
