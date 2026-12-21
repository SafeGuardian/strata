# Inkling dense experiments on a Tesla P40

Base: PR #3, commit 20c6e42051c24ad2d45121bb753c1ca5321ff540. Keep the existing engine binary for the reference run. Build a separate CUDA engine with CMake options `-DCMAKE_CUDA_ARCHITECTURES=61 -DSTRATA_INK_PASCAL_FP32=ON`. Leave the model, DFlash2, slot count, context, KV policy, power limit and other flags unchanged.

Each option below defaults to off. Set it in the engine process before startup. Restart between runs, including when switching back to baseline (dispatch options are cached and launches may be captured by graphs).

| Environment variable | Effect when set to 1 |
| --- | --- |
| STRATA_INK_PASCAL_DIRECT_B16 | Read X directly in BF16 and FP16-storage M=1 projections. Compare cache traffic against the original shared-memory staging. |
| STRATA_INK_PASCAL_PREQ_M1 | Quantize the Q8_ROW input once per projection group into the existing scratch buffer. The extra launch may cost more than it saves on small projections. |
| STRATA_INK_PASCAL_TIGHT_M | Use smaller template bounds for Q8_ROW M=2,3,5,6, BF16 M=2,3,5 and FP16-storage M=3. Other shapes use the old dispatch. |
| STRATA_INK_PROF_BY_CALL | With STRATA_INK_PROF=2 in single-GPU eager mode, report BODY-DECODE, BODY-BATCH, BODY-VERIFY, BODY-MULTICHAIN and BODY-PREFILL separately by M. |

The three dense switches apply only to sm_61 in a Pascal FP32 build. Single and grouped projections use the same helpers. There is no new GPU scratch allocation. Unsupported shapes and insufficient Q8 workspace fall through to the existing code.

## CUDA parity check

From the repository root with a CUDA toolkit supporting sm_61 and cuBLAS headers installed:

```sh
nvcc -std=c++17 -O3 -arch=sm_61 -DSTRATA_INK_PASCAL_FP32=1 \
  -Iengine/src/inkling2/cuda -Iengine/include -Iengine/src -Iengine \
  tools/ink_pascal_parity.cu -o /tmp/ink_pascal_parity -lcublas -lcublasLt -lcuda
STRATA_INK_PASCAL_DIRECT_B16=1 STRATA_INK_PASCAL_PREQ_M1=1 \
  STRATA_INK_PASCAL_TIGHT_M=1 /tmp/ink_pascal_parity
```

The test compares supported outputs byte for byte with the original kernels, checks fallback shapes and rejects an undersized scratch buffer. Inputs use K=2304 and 3072, single and split projections and a zero group. Repeat with the engine's floating point compiler options if they differ. Stop on any mismatch.

## Measurement

1. Compare the reference build with the new build, all options off. Check token IDs on fixed inputs with deterministic decoding. Use separate processes to avoid sharing prefix state. Include a real tool-call example.
2. Use the profiler only to attribute work. Group the new BODY lines by mode and M. Each observation covers the marked phases of one visit body. The previous head, draft, sampling and server time are outside it. The line's unembed field is therefore zero. Do not mix the legacy 100-step averages with these samples.
3. Disable both profiler options for timing. Test one dense option at a time in ABBA order, then combine only winners. Use short and 22k prompts, warm up, record output tokens, wall time, TTFT, decode rate, accepted tokens per verify, clock, temperature, throttling and VRAM. Separate cold prefill and cache hits.
4. Recheck the winning combination with the Mevin controller resident. Keep switches off if there is output drift, a slowdown or no repeatable gain.
