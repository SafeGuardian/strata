# Inkling P40 PR9/PR10 matrix results

Tesla P40, real code corpus (89k tokens from Strata sources), 512 generated tokens,
baseline: QKV + DFLASH2_FORCE + VERIFY_SF4 + PREFILL_SF4 (+DF2_LONG at 30K).
Decode tok/s. Telemetry per run in raw/, summary in runs.csv.

## PR9 single flags at 22K (control bracket 41.2/40.1)

| arm | decode | verdict |
|---|---|---|
| tile2 | 36.2 | negative alone at 22K |
| longattn | 40.7 | neutral |
| tile4 | 39.7 | slightly negative |
| costadapt v1 | 37.3 | negative |
| combo t2+la+ca | 39.0 | negative (v1 hurts) |
| sharedkv=all rows=2 | 42.4 | positive |

## PR9 contexts

| ctx | control | best | arm |
|---|---|---|---|
| 16K | 57.4 | 60.2 | combo t2+la+ca |
| 22K | ~40.6 | 42.4 | sharedkv rows=2 |
| 30K | ~44.2 | 46.2 | combo / vram |
| 4K | 70.4 | 70.8 | no regression |

## PR9 user combos round (ink9b)

| arm | 22K | 30K |
|---|---|---|
| t2+la | 42.0 | - |
| t2+la+ca | 39.0 | 44.4 (ctl 44.6) |
| vram+dtaps+ca | 38.0 | 42.6 |
| b16+f32 | 40.3 | - |

## PR10 matrix at 22K (control bracket 39.6/41.3, drift +-4%)

| arm | decode |
|---|---|
| attn_auto+la | 43.0 |
| oneexp | 41.9 |
| auto+la+oneexp | 40.3 |
| v2 | 38.8 |
| combo auto+la+oe+v2 | 41.0 |
| sharedkv rows=2 | 42.4 |

## PR10 other contexts

| ctx | control | combo | delta |
|---|---|---|---|
| 16K | 56.8 | 58.6 | +3.2% |
| 30K | 43.7 | 49.3 | +12.8% |
| 4K | 69.5 | 70.9 | +2.0% |

Key facts: all runs at 89-90C with SM clocks within 1% (no thermal skew between arms,
but absolute drift across long sequences). COST_ADAPT v1 reliably harmful.
Self-checks of new kernels passed. COST_ADAPT v1 at 22K chose M4 in 85/162 cycles.

## ABBA verdicts (ink10b, strict interleaved pairs, 22K)

| arm | control | arm | delta |
|---|---|---|---|
| ATTN_AUTO+LA | 40.8/40.6/40.2/41.1 | 42.5/41.7/42.6/42.3 | +4.1% all 4 pairs |
| AUTO+LA+ONE_EXP | 41.2/41.1 | 41.0/41.0 | zero; ONE_EXP slightly harmful vs AUTO+LA alone |

## v2 isolation (ink10c)

| ctx | without v2 | with v2 | verdict |
|---|---|---|---|
| 30K | 48.1/48.2 | 47.1/46.9 | v2 harmful everywhere |
| 22K | 41.0/40.7 | 40.6/41.6 | noise |

## Final recommended config (P40)

QKV + DFLASH2_FORCE + VERIFY_SF4 + PREFILL_SF4 + ATTN_AUTO + LONG_ATTN (+DF2_LONG for 30K).
Excluded: PAIRS, KV_ROWS, COST_ADAPT v1/v2, WINDOW, ONE_EXP, DIRECT_TAPS (neutral),
MX8_F32 (neutral), B16 (weak), codebook=vram (neutral-negative).
Best measured: 4K 70-71, 16K ~58-60, 22K ~42, 30K 48.1.

## 30K greedy investigation (iso30k)

spec-check at 30K never passes strict token identity with ANY config, stock included.
Root cause: FP reduction nondeterminism (plain B=1 twice differs bitwise at every step on
all contexts) meets knife-edge top-2 margins at long context (0.03 logits at the diverging
step). One flipped token diverges the rest of the trajectory. Not an algorithmic speculation
bug: verify-vs-plain margins at divergence are small, and plain-vs-plain tokens themselves
differ at 30K. At 16K/22K margins are large enough that tokens never flip (256/256 pass).
Open question: why plain-vs-plain is bitwise unstable in-process at all (elastic KV growth
changing reduction order between passes is a candidate).
