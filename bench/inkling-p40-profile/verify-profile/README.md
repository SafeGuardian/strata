# Verify profile on real code corpus — Inkling SQ-15, Tesla P40

Captured 2026-12-21, binary = `chatgpt/inkling-p40-adaptive-df2` (PR #5) build,
`STRATA_INK_DFLASH2_FORCE=1 STRATA_INK_PASCAL_QKV=1 STRATA_INK_PROF=2 STRATA_INK_PROF_BY_CALL=1
STRATA_INK_DFLASH2_PROF=1`, prompt = real code corpus (89k tokens tokenized from Strata
sources with the model's own BPE, `raw` bench corpus mode), generation 512 tokens.

## What is where

- `raw/vprof-<ctx>.log` — full PROF=2 output per context (4096/16384/22230/30720).
  Every `BODY-VERIFY-Mx` line is one verify call, followed by its `moe parts` line.
- `raw/telem-vprof-<ctx>.csv` — per-second nvidia-smi telemetry.
- `summary/bodies.csv` — median ms per body kind per context (res_ctrl/dense_qkv/sconv_kv/attn/dense_wo/moe).
- `summary/moeparts.csv` — median MoE split per body kind (router+topk, bin, gu(sf4/mx8/sk), dn).
- `summary/summary.json` — everything above plus verify-M distribution, bench-stats, dflash2 ingest/draft timings.

## Drafter placement (from engine log)

`[InkDFlash2] ... weights 443 MiB + scratch 21 MiB (GPU memory taken 540 MiB), codebooks on the host (mapped), mix Q8 + SF4 block weights`

Codebooks are host-mapped, not in VRAM — relevant to the PR #7 item.

## Coverage gaps

- Argmax and commit are not separately instrumented in this build; draft and ingest come
  from `[InkDFlash2 prof]` lines; verify cost is the BODY-VERIFY lines; everything else
  is inside the body breakdown.
- Decode-rate numbers inside these runs carry the profiler overhead (~4%).

## Verify-M medians at a glance (total ms, from bodies.csv)

4096: M8 ~91-92. 16384: M8 ~95-100. Cost split at M8/16K (ms):
dense_qkv ~14, attn ~13-16, moe-remainder ~15, MoE parts gu ~23 + dn ~13 (moeparts.csv),
res_ctrl ~5.5, dense_wo ~4.

## Greedy identity (spec-check, 256 tokens, real-code prompts)

- 4200 tokens: speculative ids identical to plain.
- 16400 tokens: speculative ids identical to plain (raw/speccheck-16k.log).
- 22300 tokens: speculative ids identical to plain (raw/speccheck-22k.log).
- The harness RESULT line reads DIFFERS in every run because its bitwise-logits bar is
  unreachable on this build at all: plain-B=1 run twice against itself already differs in
  logits hashes at 255 of 255 steps (GPU reduction-order non-determinism). Argmax tokens
  are identical everywhere, which is the meaningful gate.
