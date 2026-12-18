# Q4 Lite GDN window experiments on Pascal

Based on Devin's v13 micro-grouping commit fbc9af75. The earlier head and draft experiments are on a separate branch. This change leaves MoE and the MTP policy alone. No P40 speedup or GPU parity is assumed.

All switches default to off. Set before starting the process. The mixer checks CUDA sm_61, D=2048, 16 key heads, 32 value heads, width 128, conv length 4 and FP32 state. Use linear windows N=2,3,4.

| Switch | Value | Effect |
|---|---|---|
| STRATA_Q4_PASCAL_GDN_DIRECT | 1 | Project directly into the layer's retained QKV and Z buffers. With DELTA, only QKV goes directly to its retained buffer. |
| STRATA_Q4_PASCAL_GDN_DELTA | 1 | Save per-column delta and per-head decay during split verify, then update the state for exactly the device-selected prefix. |
| STRATA_Q4_PASCAL_GDN_IN | 1 to 4 | Launch QKV and Z together. Modes 1 and 2 use one and two rows per warp. Modes 3 and 4 use byte permutation with one row per warp. Requires both matrices in native S6_K and aligned FP32 activations. Falls back for packed and Halo Q8 paths. |
| STRATA_Q4_PASCAL_GDN_OUT | 1 or 2 | Change the layout written by FWHT and project one or two output rows per block. Requires packed S8_K with 2048 rows and 4096 columns. Disabled when STRATA_Q4_D_DP4A selects all dense matrices. |

DELTA uses the old Z copy space. Normalization still reads the original Z. Verify leaves history and state untouched. Commit reads the accepted count directly on GPU, using a straight-line recurrence for the full window and a shorter path for partial acceptance. Zero keeps both history and state unchanged. Greedy MTP always keeps at least the seed token. The update still reads and writes the full state. The saved work is the second key-state dot product, reduction and exponential. No extra persistent device allocation or host synchronization.

## Check correctness first

Build the regular v13 engine with the same CUDA 12.x settings used for the baseline. For a standalone Linux CUDA check from the repository root, use the same GPU in a separate process.

```bash
inc=$(mktemp -d)
mkdir -p "$inc/strata/core"
echo '#include "strata/core/geometries/q4_lite.hpp"' >"$inc/strata/core/geometry_selected.hpp"
nvcc -std=c++17 -arch=sm_61 -O3 -DSTRATA_GDN_PAIR_GROUPED=1 \
    -I"$inc" -Iengine/include -Iengine/src/ling32 -Iengine/src/q4lite -Iengine/src \
    --expt-extended-lambda --expt-relaxed-constexpr -Xcompiler=-ffunction-sections -Xlinker=--gc-sections \
    tools/test_p40_gdn.cu engine/src/q4lite/q4_gdn.cu engine/src/kernels/cuda/verify_kernels.cu \
    -o "$inc/parity"
"$inc/parity"
python3 tools/test_p40_gdn.py
```

The CUDA check compares both projections against Ling row_dot and checks verify output, pre-commit immutability, history and state byte-for-byte against the stock path. It exercises every keep from 0 to N via graph replay and eager commit. The Python tests use synthetic benchmark logs only.

## Screen the S6 input projections

Modes 3 and 4 keep the file format, the scale calculation and the sequence of FP32 dot products from IN=1. Each lane constructs two words with even and odd codes doubled in separate bytes. A byte permutation inserts each doubled code into the low byte of FP32 2^22. The spacing there is 0.5. Subtracting 4194335.5 yields the exact centered value q − 31.5. No weight conversion pass or extra VRAM is required.

Mode 3 retains the loop over eight superblocks. Mode 4 unrolls it by two to expose independent loads. These are separate from compiler settings in MoE. The CUDA check above includes both modes for N=2,3,4 against the original Ling row_dot.

For N=2, this CUDA 12.8 sm_61 build produced the following static loop counts from cuobjdump. Counts include the loop branch, exclude control words and are normalized per superblock. IN=1 is the earlier experimental kernel. The baseline for a speed claim is the stock engine with IN disabled.

| IN | Instructions per superblock | I2F per superblock | Registers per thread | Spill bytes |
|---|---:|---:|---:|---:|
| 1 | 100 | 9 | 40 | 0 |
| 3 | 90 | 1 | 40 | 0 |
| 4 | 82 | 1 | 56 | 0 |

Start with the unprofiled matrix below on the same engine build throughout. If using a modified MoE unroll setting, keep that setting fixed across the matrix. Include IN=1 with `--case in1` to isolate the unpack change.

```bash
unset STRATA_Q4_MGROUP STRATA_Q4_WINOVL STRATA_Q4_PASCAL_GDN_SPLIT
python3 tools/bench_p40_gdn.py --case in3 --case in4 --repeat 3 --out-dir s6-k1 -- \
    "$ENGINE" --model "$MODEL" --ple-gguf "$PLE" --mtp "$MTP" \
    --prompts "$PROMPT" --spec 1 --gen 512
```

For diagnosis, use the profile command at the end of this file with IN unset, then IN=3 and IN=4. Compare qkv_z medians within that profiled set. A smaller loop can still lose on memory latency, register pressure or instruction scheduling. Use unprofiled throughput to pick a winner.

## Screen the output kernel without a model

OUT keeps the original eight products per lane, four partial sums per row and final addition order. The FWHT stores the two halves of each eight-float group in separate runs. Each warp then reads consecutive float4 vectors. OUT=2 also shares activations between two output rows. No weight repacking or extra buffer is needed.

Build from the repository root on Linux with CUDA 12.x. The test uses the same FWHT and S8 functions as the baseline. Its synthetic inputs exercise every head and both signed weight extremes. It compares all output bits on graph replay before timing each window size. Timings include both kernels. Each result is the median of nine rotating passes after one warm-up pass, with 60 graph launches per measurement.

```bash
inc=$(mktemp -d)
mkdir -p "$inc/strata/core"
echo '#include "strata/core/geometries/q4_lite.hpp"' >"$inc/strata/core/geometry_selected.hpp"
nvcc -std=c++17 -arch=sm_61 -O3 -DSTRATA_GDN_PAIR_GROUPED=1 \
    -I"$inc" -Iengine/include -Iengine/src/ling32 -Iengine/src/q4lite -Iengine/src \
    --expt-extended-lambda --expt-relaxed-constexpr -Xcompiler=-ffunction-sections -Xlinker=--gc-sections \
    tools/test_p40_gdn_out.cu engine/src/q4lite/q4_gemv.cu engine/src/ling32/ling32_kernels.cu \
    -o "$inc/gdn-out"
"$inc/gdn-out"
```

For the full model, add `--case out1 --case out2` before the command separator below to run only the baseline and these candidates. Compare the sum of fwht and out in the diagnostic profile. Decide using unprofiled throughput with identical generated IDs.

## Time the full round

Use the same model, MTP, PLE, one real prompt (one line of comma-separated IDs) and clock settings for all candidates. Disable micro-grouping and other experiments for the isolated v13 baseline. Keep the same extra engine arguments as the baseline.

```bash
unset STRATA_Q4_MGROUP STRATA_Q4_WINOVL STRATA_Q4_PASCAL_GDN_SPLIT
python3 tools/bench_p40_gdn.py --out-dir gdn-k1 --repeat 1 -- \
    "$ENGINE" --model "$MODEL" --ple-gguf "$PLE" --mtp "$MTP" \
    --prompts "$PROMPT" --spec 1 --gen 512
```

This screens base, direct, delta, in1, in2, both (direct + delta), combo1 and combo2 (both + IN), out1, out2, in3 and in4. Repeat with fresh directories and depths 2 and 3. To confirm finalists, use e.g. `--case delta --case combo1 --repeat 3` before `--` and 2048 generated tokens. Base is included automatically. Other environment options are inherited. The runner removes the legacy Pascal split flag, profile toggles and WINOVL diagnostics.

Each log must show identical plain and speculative IDs, full generation length, the requested depth, and the same output ID digest as base. The first GDN window dispatch message for each N records the selected path, not a count of graph replays. A missing requested dispatch fails the run. The runner alternates order and writes summary.json. It suggests a candidate only after at least three repeats with every paired comparison positive and median gain at least 1%. This is a screening heuristic. Confirm on another prompt. No settings are applied automatically.

Profile separately. The engine's GDN section includes projections and verify. Commit comes later. Check total round time, acceptance and token throughput together.

## Isolate GDN from prefill and the draft

The built-in spec profile combines prefill and verify. On the greedy SpecDecoder path the printed verify timer covers the round, including draft work. Use the extra event markers in a separate diagnostic process. They require both --profile and STRATA_Q4_PASCAL_GDN_PROF=1 on sm_61, a single slot and no Loop. Keep the engine's graph capability enabled so it selects the window path. With --profile the engine runs that path outside verify graph capture.

    unset STRATA_Q4_WINOVL STRATA_Q4_MGROUP STRATA_Q4_PASCAL_GDN_SPLIT
    STRATA_Q4_PASCAL_GDN_PROF=1 "$ENGINE" --model "$MODEL" --ple-gguf "$PLE" \
        --mtp "$MTP" --prompts "$PROMPT" --spec 1 --gen 128 --profile >gdn-k1.log 2>&1
    python3 tools/profile_p40_gdn.py gdn-k1.log

Start with DIRECT, DELTA, IN and OUT unset. Then repeat with individual switches and fresh output files. Capture one prompt and one depth per file. The reader requires IDENTICAL and one complete, consistent GDN record per round. It skips the first two windows by default. Per-stage medians need not sum to the median total.

Each record sums CUDA event intervals across only the GDN layers in one linear window. qkv_z and ab are the input projections. core includes gates, copies, convolution, recurrence and normalization. fwht and out cover the output transform and projection. commit covers GDN history and state updates only. Timing adds events and synchronization, so measure tokens/s in a separate unprofiled process.

## Paired check against the deployed v18 flags

Use an isolated P40 and the same v18 executable for both arms. No engine rebuild is needed if v18 already includes GDN, HC and draft dispatch markers. The runner sets the flags in child processes only. It never touches the serving container. Run inside the benchmark environment where Python can launch the engine directly. Set ENGINE, MODEL, PLE, MTP and IDS to paths visible there. Use one prompt in the same format as the engine's --ids-file. Keep the same environment for both arms.

```bash
export STRATA_Q4_SMEM_ACT=8
for variant in prod-hc1 prod-o2d; do
    python3 tools/bench_p40_gdn.py --pair "$variant" --repeat 4 --telemetry \
        --out-dir "paired-$variant" -- "$ENGINE" --model "$MODEL" --ple-gguf "$PLE" \
        --mtp "$MTP" --spec 1 --max-context 32768 --kv int8 --ids-file "$IDS" --gen 256 || exit 1
done
```

Each pair compares control A (GDN_IN=3, DRAFT=3, DRAFT_HEAD=2) with B. Four pairs run AB BA AB BA. The runner requires active draft and GDN dispatch, HC dispatch when requested, IDENTICAL, and the same complete output ID digest. It rejects --profile. Use a fresh output directory for each run.

| Pair | Change from A |
|---|---|
| prod-hc1 | HC_WIN=1 |
| prod-o2d | OUT=2 and DELTA=1 |
| prod-out2 | OUT=2 alone |
| prod-delta | DELTA=1 alone |
| prod-in4 | Replace IN=3 with IN=4 |
| prod-o2d-hc1 | OUT=2, DELTA=1 and HC_WIN=1 |

Use prod-out2 and prod-delta to isolate any repeatable regression in prod-o2d. Confirm a winner separately with --gen 2048 and a representative nonrepeating prompt.

The optional --telemetry flag requires nvidia-smi on PATH. It writes one CSV per run at 500 ms intervals with device index, clocks, temperature, power, P-state and GPU utilization. Inspect the CSV for the selected GPU. It spans load, prefill and both decode phases. The program does not infer a throttle reason from these samples.

summary.json retains every pair, including slow runs. The runner withholds a recommendation if the ratio of larger to smaller plain throughput exceeds 1.02 or initial prefill duration exceeds 1.03 in any pair. These are screening thresholds because the window flags should leave these phases alone. With stable controls the existing rule requires three or more positive pairs and at least 1% median paired gain. A short, repetitive sequence is useful for regression checks. Always check actual workloads separately.

### Review an existing production pair

Run the following on a finished directory from the paired runner. No GPU or new measurements are required. The report reads summary.json, the original .log files and any matching .csv files. Use the index printed in the CSV for the measured GPU.

```bash
python3 tools/report_p40_pairs.py paired-prod-hc1 --gpu 0
python3 tools/report_p40_pairs.py paired-prod-o2d --gpu 0 --json
```

A denotes the deployed control. B denotes the candidate. A positive gain favors B in both orders. Compare the AB and BA medians to check for order effects. The report reconstructs order from the original runner schedule and validates output IDs, dispatch and rates against the logs. It retains all pairs. The screening recommendation follows the runner rules. Inspect any change in acceptance or round count before attributing a speedup to a kernel.

GPU columns summarize samples with utilization at least 90% across the entire process. SM clocks show minimum and median MHz, memory clock shows median MHz, temperature shows maximum Celsius and power shows median watts. Missing fields are shown as dashes. The CSV has no phase boundaries. It cannot identify throttling or isolate speculative verify. A missing CSV leaves the throughput comparison available.
