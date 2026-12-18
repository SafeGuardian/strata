# Packed S8 hyper-connections in Q4 Lite verify windows

This experiment builds on 0402a08a (GDN OUT), with all experiments off by default. It leaves the draft policy, MoE, HC down projection and injection unchanged. Set STRATA_Q4_PASCAL_HC_WIN before launching the process. It applies only to the packed CUDA path on sm_61 in verify windows with N=2..4, D=2048, four branches and rank 256. Other shapes and the single-token path keep their existing dispatch.

The stock up kernel repeats SiLU and two 128-point Walsh-Hadamard transforms per token in each of 1024 blocks. Modes 1 and 2 prepare the activations once per token on the same stream. They reuse the first N × 256 floats of the rotation buffer after the down/injection kernel has consumed it. Mode 3 keeps one launch and assigns the halves of all tokens to separate warps. All modes preserve the lane assignment and FP32 reduction order. Weights stay packed as before.

| Value | Runner case | Up blocks | Positions per block | Activation preparation |
|---|---|---:|---:|---|
| unset or 0 | base | 1024 | 2 | Each block loops over tokens |
| 1 | hc1 | 1024 | 2 | One extra launch, shared across blocks |
| 2 | hc2 | 512 | 4 | Same extra launch, two rows per warp |
| 3 | hc3 | 512 | 4 | Inside each block, parallel across tokens |

Mode 1 retains the grid size. Comparing 2 and 3 tests whether eliminating repeated transforms pays for a separate kernel and scratch reads. More registers or less parallelism may offset the gain. No card timings are assumed.

## Check the full HC call first

From the repository root on Linux with CUDA 12.x and a P40, run without the model. The test captures the production packed path twice, checks that the graph kernel sets differ, and compares finite outputs bit for bit over three input batches for each width with and without injection. It then reports median microseconds for the whole call over ten alternating passes of 50 graph replays per path after warm-up. Positive saved values favor the candidate.

```bash
inc=$(mktemp -d)
mkdir -p "$inc/strata/core"
echo '#include "strata/core/geometries/q4_lite.hpp"' >"$inc/strata/core/geometry_selected.hpp"
nvcc -std=c++17 -arch=sm_61 -O3 -DSTRATA_GDN_PAIR_GROUPED=1 \
    -I"$inc" -Iengine/include -Iengine/src/ling32 -Iengine/src/q4lite -Iengine/src \
    --expt-extended-lambda --expt-relaxed-constexpr -Xcompiler=-ffunction-sections -Xlinker=--gc-sections \
    tools/test_p40_hc.cu engine/src/q4lite/q4_hc.cu -o "$inc/hc" || exit 1
for mode in 1 2 3; do "$inc/hc" "$mode" || exit 1; done
```

Check for 18 IDENTICAL lines. Start with N=2 for K=1. Replaying a single layer has different cache behavior from the full model.

## Verify throughput on a real prompt

Rebuild the regular engine from this branch with the baseline options. Use one prompt file containing a single line of comma-separated token IDs. Keep clocks, model files and other runtime options fixed.

```bash
unset STRATA_Q4_MGROUP STRATA_Q4_PASCAL_HC_UP STRATA_Q4_NOFUSE STRATA_Q4_NO_PACKED
python3 tools/bench_p40_gdn.py --case hc1 --case hc2 --case hc3 --repeat 3 --out-dir hc-k1 -- \
    "$ENGINE" --model "$MODEL" --ple-gguf "$PLE" --mtp "$MTP" \
    --prompts "$PROMPT" --spec 1 --gen 512
```

The runner includes base, disables GDN experiments and alternates case order. With no explicit cases it still runs the original GDN matrix. Each HC case must log the expected dispatch, for example `p40-hc dispatch n=2 mode=1 device=0`. The marker indicates path selection during graph construction. Missing dispatch, missing IDENTICAL or differing output IDs fail the run.

Compare median spec throughput, rounds and acceptance in summary.json. Confirm the fastest passing mode on another prompt with --gen 2048. Use a fresh output directory for each run. To test deeper speculation, use --spec 2 or --spec 3. Unset STRATA_Q4_PASCAL_HC_WIN to revert on the next launch.
