# Inkling-2-Mini SQ-15 diagnostic profile — Tesla P40 (sm_61)

Captured 2026-12-21 on the production GPU server (Tesla P40, 22.4 GB, improved cooling).
Binary: build of `chatgpt/inkling-p40-dense-ab` (PR #4) plus the bench-stats patch
(`devin/inkling-bench-stats`), run with `STRATA_INK_PASCAL_QKV=1`.

## Method

- `--bench --native Inkling-2-Mini-SQ-15.strata --prompt-len C --gen 512` for C in 512 / 4096 / 16384 / 22230.
- `prof-*` runs: `STRATA_INK_PROF=2 STRATA_INK_PROF_BY_CALL=1 STRATA_INK_DFLASH2_PROF=1` (profiler overhead ~4% decode).
- `wc-on-*` runs: clean wall-clock, dflash2 on (`--draft dflash2 --draft-beam 1 --draft-adapt`).
- `wc-off-*` runs: clean wall-clock, `--draft off`.
- Telemetry: nvidia-smi every 1 s per run (`raw/telem-<run>.csv`: timestamp, temp, SM clock, mem clock, power, util, VRAM).
- Synthetic bench tokens; no user data, no prompts, no weights.

## Headline findings

1. **Speculative decoding never engages past short context.** At prompt 512: 95-98 spec cycles,
   ~91% acceptance per drafted token, 5.2-5.4 tokens emitted per cycle, decode 62-64 tok/s.
   At 4096/16384/22230: zero spec cycles in every run, all 512 tokens fall back one at a time —
   wc-on and wc-off are identical (24-29 tok/s). If the spec path engaged at long context the way
   it does at short context, long-context decode could plausibly double.
2. **DFlash2 on/off at 512: 64.3 vs 30.2 tok/s** — drafting more than doubles short-context decode.
3. Prefill is flat ~218-232 tok/s at every context length (22230 tokens: ~97-102 s TTFT).
4. Prefill MoE cost: `gu(sf4/mx8/sk)` 1091 ms + `dn` 600 ms of a 2355 ms M512 body — experts dominate prefill.
5. Thermal: sustained benching drives the card to 90C with SM clocks dropping from 1531 to ~1245-1450 MHz;
   adjacent on/off pairs remain comparable, cross-context comparisons are thermally confounded.

## Files

- `raw/prof-*.log`, `raw/wc-*.log` — full engine stdout/stderr per run.
- `raw/telem-*.csv` — per-second GPU telemetry per run.
- `summary/summary.json` — parsed runs: bench lines, bench-stats, dflash2 prof, BODY-* medians, verify-M distribution.
- `summary/runs.csv` — one row per run.
- `summary/bodies.csv` — per-body-type medians (DECODE/VERIFY/PREFILL) per run.

Hardware counters (DRAM throughput, occupancy) were not captured — no ncu on the server.
