# Inkling DFlash 2 on sm_61

Experimental, off by default. Clean-rebuild the engine and all backends together
after the InkBackend interface change. Use a loaded DFlash 2 with one active
greedy stream in slot zero, tree mode, no penalties. Loading and residency
checks are unchanged. The adaptive path replaces the pre-Ampere position veto
for eligible requests and owns the serve governor for those steps. Hybrid
classification, long host-codebook plain guard, KV headroom and other
architectures retain their existing handling. Explicit FORCE still affects
loading and ineligible requests. Leave it unset for adaptive runs.

| Variable set to 1 | Effect |
| --- | --- |
| STRATA_INK_PASCAL_DF2_ADAPT | Time M=1 and speculative windows in bench and serve |
| STRATA_INK_PASCAL_DF2_WINDOW | With ADAPT, compare short native windows against full chain verification |
| STRATA_INK_DF2_HIST | Independent P=1 bench histogram, including FORCE controls |

Four initial M=1 steps feed the drafter and seed a baseline (first timing
discarded). Ignore one cold speculative step. For eight cycles sum elapsed
host time and emitted tokens. A paid draft ending in M=1 costs a full cycle.
Below 0.95x speedup back off immediately, below 1.05x twice back off as well.
After 32, 64, 128 or 256 plain steps probe again. Refresh a winning baseline
after 16 windows when on native width. Slot reset, rollback or discontinuity
restart calibration. Timings include host work through submission of tap
ingest, with asynchronous work potentially charged to the next cycle.
Use end-to-end wall time for decisions about deployment.

With WINDOW, native mean M below six triggers an eight-cycle trial at up
to eight rows including the anchor. Keep the wide setting for up to four
more windows if cost per token falls by over 5%, then revisit native.
Timing thresholds and periods are initial hypotheses.

Run the standalone test from the repo root:

```sh
g++ -std=c++17 -Iengine/include tools/ink_df2_adaptive_test.cpp -o /tmp/df2-test
/tmp/df2-test
```

On P40 compare stock, FORCE alone, ADAPT alone and ADAPT + WINDOW.
Keep QKV, prompts, lengths, generation limit and clocks comparable.
Include 512, 4096, 16384 and 22230 prompt tokens, code and synthetic,
at least 512 generated tokens, interleaved repetitions and a serve replay.
Check greedy IDs against plain via --spec-check, including rollback and
cache reuse in serve tests. Require identical IDs before rollout.
The bench histogram counts successful tree API calls by drafted + 1.
M1 includes calibration, cooldown and native zero-draft calls. Ordinary
external fallback is excluded. emit_per_multi excludes M1. Legacy counters
keep their original definitions. STRATA_INK_SPEC_LOG logs decisions and
adds synchronization, so unset it for throughput runs.
