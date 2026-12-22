# Inkling on Pascal: 128 Ki-token experiment

Both changes are opt-in. No production config changes. Start from the
existing mode-2 environment with the same model, drafter and expert budget.
Use a dedicated bench process and the existing external thermal guard.
Keep Ollama loaded for the coexistence run. Do not start a second Inkling
instance on the same GPU. Keep logs free of private prompts.

## Capacity first

With eight global visits and eight 128-wide KV heads, FP8 uses
8 * (2 * 1024 + 2 * 8 * 4) = 16896 bytes per token per slot.
The global share at 131072 is 2112 MiB per slot, plus sliding-window
rings, draft state, workspaces, model weights, graph and runtime allocations.
These are capacity estimates, not measured peaks.

Use a token ID corpus from the model's own tokenizer with >= 126976 valid
IDs. The existing 89K corpus is too short. Strict mode rejects clamping,
auto-expansion, missing corpus and cycling after parsing. It does not check
semantic diversity or detect malformed IDs remapped by the standard reader.

Example in bash, with BIN, MODEL and CORPUS set to local paths. Pass the
same optional --dspark PATH and resource arguments used by the control.
Check startup logs for actual host KV, expert placement and draft activation.

```bash
export STRATA_INK_SK_DN_EXACT=2 STRATA_INK_PASCAL_ATTN_AUTO=1
export STRATA_INK_BENCH_STRICT=1 STRATA_INK_BENCH_CORPUS="$CORPUS"
bench_ink_window() {
    local cap=$1 count=$2 fast=$3
    shift 3
    STRATA_INK_PASCAL_FAST_FP8="$fast" "$BIN" --bench --native "$MODEL" \
      --parallel 1 --max-context "$cap" --kv fp8 --kv-offload off --kv-prealloc \
      --draft dspark --draft-beam 1 --draft-adapt --prompt-len "$count" --gen 256 "$@"
}
# Probe allocation before expensive prefill. Inspect results before continuing.
bench_ink_window 131072 512 0
# Compare modes at 32K before spending time at 128K.
bench_ink_window 32768 28672 0
bench_ink_window 32768 28672 1
```

Stop on failure. If 128K does not fit, try 65536 then 98304. For the
actual ladder use cap/input 65536/61440, 98304/94208, 131072/126976.
Leave 4096 tokens of capacity, generate 256 for each measurement.
Check [bench-stats] drafted, emitted and fallback, wall time, prefill,
decode, GPU clocks and peak memory. A successful allocation alone proves
neither retrieval nor speed. Test unique facts at the start, middle and end
through the API, verify input token counts and a cached follow-up. Repeat
with a concurrent controller call. Test two slots separately.
If required, compare --kv k8v4 as a separate quality experiment with
FAST_FP8 off. Record any host offloading separately.

## Fast verify experiment

STRATA_INK_PASCAL_FAST_FP8=1 specializes two-row global verify attention
on sm_61 with ATTN_AUTO on, ONE_EXP off, M=4..8, GPU-only FP8.
It widens E4M3 bytes via binary16 and restores the exponent bias in FP32.
The original schedule remains the fallback for other KV formats or a host
tail. Look for Pascal fast FP8 self-check passes for each M. Check that the
actual run uses eligible M values and GPU-only KV. Do not treat a self-check
as evidence the fast path ran. Compare off/on/on/off at equal clocks and
identical prompt IDs. Repeat greedy plain/spec checks separately. Keep the
flag off if throughput fails to improve or correctness changes.
