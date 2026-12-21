# Inkling on Pascal with concurrent requests

The native server already interleaves requests with --parallel 2. This
experiment adds speculative verification for two to four simultaneous
greedy streams on sm_61, using a single model instance. Clean rebuild
required after the backend interface change. All new behavior is opt-in.

* STRATA_INK_PASCAL_DF2_MULTI=1 enables the experiment when all DFlash 2
  rings are available. It independently opts eligible batches out of the
  long-context architecture veto. No FORCE required.
* STRATA_INK_PASCAL_DF2_KD=3 requests three draft rows per slot plus the
  anchor. Values 1 through 7 are supported. Start with 3, then compare 5
  and 7. The drafter still predicts seven candidates.
* The existing STRATA_INK_PREFILL_CAP limits how much prompt work can run
  alongside decoding. Compare the default with 64 and 128 using a second
  client arriving during generation. Smaller chunks may delay first token.
* ADAPT and WINDOW from the single-stream experiment apply only to slot
  zero when it runs alone. A lone remaining nonzero slot uses plain decode.
  Mixed prefill, sampling and ineligible requests use existing scheduling.
  This change does not add an HTTP queue or change admission limits.

## Validation

Run this away from production with two distinct local comma- or whitespace-
separated files of valid BPE token IDs for this model. Supply only the
engine executable and common model arguments after the separator.
The test owns --parallel, --serve and --draft. Use clean environment
settings without forced drafting or speculative profiling.

```sh
python3 tools/ink_df2_multi_check.py --ids a.ids --ids b.ids --tokens 256 -- ./inkling --native model.strata --max-context 32768
```

The check launches two processes sequentially. First it records serial
plain greedy output. Then it requires overlap of all token streams, a
completed GPU multi-chain marker, and identical IDs for each request.
Try 3 and 4 files once two pass. Include different prompt lengths, EOS,
slot reuse and cancellation in follow-up serve tests. Test HTTP streaming
through the deployed proxy separately because native admission cannot
detect an upstream queue. Measure aggregate decode, per-client rate, TTFT,
p95 gap between streamed tokens, peak VRAM and clocks against the same
parallelism with MULTI unset. Compare one active client too. Disable MULTI
and restart to roll back the experiment.
