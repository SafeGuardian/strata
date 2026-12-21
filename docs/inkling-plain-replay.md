# Inkling plain replay

Use the existing spec-check command and prompt, initially with 512 prompt
tokens and 64 generated tokens. Prefix the command with these settings in
separate processes. No change to serving flags is required.

| Settings | Question |
| --- | --- |
| STRATA_SPEC_CHECK_REPLAY=1 | Does plain B=1 reproduce logits for identical input tokens? |
| STRATA_SPEC_CHECK_REPLAY=1 STRATA_INK_NO_GRAPH=1 | Does the mismatch survive eager execution? |
| STRATA_SPEC_CHECK_REPLAY=1 STRATA_SPEC_CHECK_TRACE=1 | Which recorded tensor first changes? |
| STRATA_SPEC_CHECK_REPLAY=1 STRATA_SPEC_CHECK_TRACE=1 STRATA_INK_NO_GRAPH=1 | Does the same boundary change without graphs? |

Replay exits before any speculative tests. Pass one supplies all subsequent
input IDs. Every pass resets slot zero and replays the prompt. Row zero
is the final prompt logit vector. Row i consumes generated ID i-1 from
pass one. The reported top IDs on later runs are predictions only. Host
storage for the reference is n_gen times unpadded vocabulary times four
bytes. Nonzero exit on a logit mismatch, including a near tie. Compare
run 2 and 3 via hashes as an additional warm-state check.

TRACE is for single-slot sm_61, single GPU. Start with replay alone.
Trace instrumentation adds launches and synchronization and can mask
timing-sensitive failures. Leave STRATA_INK_HASH unset. Check for the
trace startup message and reset lines. The latter report KV capacity
before and after reset, VMM, host expert count and graph cache size.
Trace reports the first different sampled tensor per replay versus
pass one, in logical stage order, across whole chunks (pos is the
first position of the chunk, visit is zero-based). Stages include
embedding, incoming and outgoing ShortConv history, raw and processed
Q/K/V, attention, output projection, residual, MoE input, router scores,
selected expert IDs and weights, expert outputs, visit output and final
norm. A changed scratch buffer alone is not evidence that it affected
logits. A matching hash does not prove memory safety or cover unobserved
state. Use ordinary text inputs, identical chunking, and the same model
and flags for both runs. Do not compare throughput with tracing on.

If the short case passes, repeat at the shortest failing length. Use
one generated token for a prefill-only check. Once stable, unset REPLAY
and TRACE and rerun the original greedy check, including 30K.

## Isolate expert row order

With REPLAY=1, TRACE=1 and NO_GRAPH=1 as above, run a 512-token
prefill and one generated token in three separate processes. Set
STRATA_INK_REPLAY_ORDER to 0 (original atomic scatter), 1 (ascending
pair ID within each expert), then 2 (descending). Only the exact
STRATA_SPEC_CHECK_REPLAY=1 enables this override. It sorts pairs and
their corresponding source indices together after scatter for M > 1.
Use short inputs only. Insertion sort is quadratic per expert.

Compare repeats within each process, then compare the first prefill
expert_outputs hashes across orders at matching visits with identical
inputs. Stable but distinct results implicate row placement or math
paths such as singleton tails. If both orders still drift internally,
ordering alone cannot explain it. If both become identical, the extra
launch may also have changed timing. Check synchronization separately.
Compare intermediate activations by original pair ID, never by bin offset.
