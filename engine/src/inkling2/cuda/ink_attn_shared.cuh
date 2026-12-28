// engine/src/inkling2/cuda/ink_attn_shared.cuh - split-K verify attention that reads every cached K/V cell ONCE for a group of verify rows.
//
// Opt-in via STRATA_INK_VERIFY_SHARED_KV=1 (host tail) or all, default off.  The old k_ink_flash_gqa_splitk launches one CTA per (kv head, split, ROW), so a
// verify step of M rows streams the whole global KV M times.  This kernel launches one CTA per (kv head, split, group of RG rows): each K/V cell is loaded once and
// used by all RG rows of the group (M = 12 -> 2..3 CTAs read it instead of 12).
//
// It is bit-identical to the old kernel by construction.  Per row m the old kernel
//   - cuts the keys [0, qp_m] into n_splits ranges of per_sp_m = ceil((qp_m + 1) / n_splits) keys,
//   - gives virtual warp w (0..3) of split sp the keys s_beg_m + w, + 4, + 8, ... (increasing), starting from the sink (split 0, warp 0) or empty,
//   - takes each key through the same attend3 arithmetic and merges the four warps in the order 0, 1, 2, 3.
// Here a physical warp pw walks the keys u_beg + pw, + 4, ... of the UNION of the group's ranges, and a row only takes the keys inside its own range.  For one row the keys
// of physical warp pw are exactly the keys of its virtual warp vw = (u_beg + pw - s_beg_m) & 3, in the same increasing order, so every accumulator sees the same values
// in the same order with the same rounding; the four accumulators are put back in virtual-warp order for the merge.  The attend arithmetic is the old lambda, expression for
// expression.  Global (non-SWA) visits only; tree rows read their own tree ancestors for kp >= tree_p0 exactly like the old kernel.
#pragma once

#include "ink_attn.cuh"
#include "ink_cuda.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace strata::ink {

// E4M3FN and binary16 differ by eight bias bits. Widening the fraction
// by seven places preserves subnormals too. Match Pascal's zero for 0x7f/ff.
__device__ __forceinline__ float ink_pascal_fp8_byte(unsigned b) {
    const unsigned mag = b & 127u;
    const unsigned short h = (unsigned short)(((b & 128u) << 8) | (mag << 7));
    return mag == 127u ? 0.f : __half2float(__ushort_as_half(h)) * 256.f;
}

__device__ __forceinline__ float4 ink_pascal_fp8_vec(unsigned w, float scale) {
    return make_float4(ink_pascal_fp8_byte(w) * scale, ink_pascal_fp8_byte(w >> 8) * scale,
                       ink_pascal_fp8_byte(w >> 16) * scale, ink_pascal_fp8_byte(w >> 24) * scale);
}

template <int RG, bool RegisterQ = false, bool FarBias = false, bool OneExp = false, bool FastFP8 = false, bool Pipeline = false, int Depth = 0>
__device__ __forceinline__ void ink_shared_partition(
    const float* __restrict__ q,          // [M, 24, 128]
    const float* __restrict__ rel_table,  // [M, 24, 1025]
    const float* __restrict__ sinks,      // [M, 24]
    InkKvVisitDesc kv,
    int slot0,
    const int32_t* __restrict__ q_pos,    // [M]
    const float* __restrict__ tree_k,     // [M, 8, 128] optional
    const float* __restrict__ tree_v,     // [M, 8, 128] optional
    const uint8_t* __restrict__ tree_anc, // [M, 16]
    float* __restrict__ part_m,           // [M, 24, n_splits]
    float* __restrict__ part_l,           // [M, 24, n_splits]
    float* __restrict__ part_o,           // [M, 24, n_splits, 128]
    int M,
    int n_splits, int lab, int linear) {
    // 1-D grid with the row group FASTEST: the CTAs that read the same keys (one per row group) are launched next to each other, so they run in step and the L2 serves
    // the later ones (the old kernel's row index is the slowest, so its rows run one after the other and every row re-reads the KV from VRAM or over PCIe)
    const int n_groups = (M + RG - 1) / RG;
    const int g = linear % n_groups;
    const int tile = linear / n_groups;
    const bool heads_outer = Depth && (lab & 4);
    const int kh = heads_outer ? tile / n_splits : tile % kInkKVHeads;
    const int sp = heads_outer ? tile % n_splits : tile / kInkKVHeads;
    if (sp >= n_splits) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float scale = 0.08838834764831845f;
    const int h0 = 3 * kh;
    const int tp0 = tree_k ? q_pos[0] : 0;

    // ---- per-row ranges (the old kernel's, global visit: k_start = 0) ----
    int sb[RG], se[RG], qpr[RG];
    int u_beg = 0x7fffffff, u_end = 0;
#pragma unroll
    for (int i = 0; i < RG; ++i) {
        const int m = g * RG + i;
        if (m < M) {
            const int qp = q_pos[m];
            const int k_end = qp + 1;
            const int k_len = max(0, k_end);
            const int per_sp = (k_len + n_splits - 1) / n_splits;
            sb[i] = sp * per_sp;
            se[i] = min(k_end, sb[i] + per_sp);
            qpr[i] = qp;
            u_beg = min(u_beg, sb[i]);
            u_end = max(u_end, se[i]);
        } else {
            sb[i] = 0x3fffffff;
            se[i] = 0;
            qpr[i] = 0;
        }
    }
    if (u_beg == 0x7fffffff) return;   // no row of this group (cannot happen: grid.z = ceil(M / RG))

    // q of the group's rows lives in shared memory (RG * 3 float4 per lane would not fit the registers of the larger groups)
    __shared__ float4 sq[RG][3][32];
    int rto[RG];
    float4 rq[RG][3];
    if constexpr (RegisterQ) {
#pragma unroll
        for (int i = 0; i < RG; ++i) {
            const int m = min(g * RG + i, M - 1);
#pragma unroll
            for (int r = 0; r < 3; ++r)
                rq[i][r] = *(const float4*)(q + ((size_t)m * kInkHeads + h0 + r) * kInkHeadDim + lane * 4);
        }
    } else if (warp == 0) {
#pragma unroll
        for (int i = 0; i < RG; ++i) {
            const int m = min(g * RG + i, M - 1);
            sq[i][0][lane] = *(const float4*)(q + ((size_t)m * kInkHeads + h0 + 0) * kInkHeadDim + lane * 4);
            sq[i][1][lane] = *(const float4*)(q + ((size_t)m * kInkHeads + h0 + 1) * kInkHeadDim + lane * 4);
            sq[i][2][lane] = *(const float4*)(q + ((size_t)m * kInkHeads + h0 + 2) * kInkHeadDim + lane * 4);
        }
    }
#pragma unroll
    for (int i = 0; i < RG; ++i) rto[i] = (min(g * RG + i, M - 1) * kInkHeads + h0) * (kInkRelExtent + 1);
    if constexpr (!RegisterQ) __syncthreads();

    // All keys in a distant split use the same clamped table entry.
    float bias[RG][3];
    bool far_split = FarBias;
    if constexpr (FarBias) {
#pragma unroll
        for (int i = 0; i < RG; ++i)
            if (g * RG + i < M && se[i] > qpr[i] - kInkRelExtent + 1) far_split = false;
        if (far_split) {
#pragma unroll
            for (int i = 0; i < RG; ++i) {
#pragma unroll
                for (int r = 0; r < 3; ++r)
                    bias[i][r] = rel_table[rto[i] + r * (kInkRelExtent + 1) + kInkRelExtent];
            }
        }
    }

    float mw[RG][3], lw[RG][3], a[RG][3][4];
#pragma unroll
    for (int i = 0; i < RG; ++i) {
        const int m = min(g * RG + i, M - 1);
        const int vw = (warp + u_beg - sb[i]) & 3;   // the virtual warp of the old kernel this physical warp stands for
        const bool first = (sp == 0 && vw == 0);
#pragma unroll
        for (int r = 0; r < 3; ++r) {
            mw[i][r] = first ? sinks[(size_t)m * kInkHeads + h0 + r] : -1e30f;
            lw[i][r] = first ? 1.0f : 0.0f;
            a[i][r][0] = 0.0f; a[i][r][1] = 0.0f; a[i][r][2] = 0.0f; a[i][r][3] = 0.0f;
        }
    }

    int kp = u_beg + warp;
    if constexpr (Pipeline) {
        static_assert(RegisterQ && FastFP8 && FarBias && !OneExp, "resident FP8 pipeline only");
        // Every row must follow the same virtual warp walk. No tree, host,
        // truncated groups or unequal split ranges in the pipelined loop.
        bool aligned = far_split && (g + 1) * RG <= M && u_beg >= 0 &&
                       u_end <= kv.cap_pos && (!tree_k || u_end <= tp0);
#pragma unroll
        for (int i = 0; i < RG; ++i)
            aligned = aligned && sb[i] == u_beg && se[i] == u_end;
        if (aligned && kp < u_end) {
            const size_t stride = 4 * kInkKVHeads;
            size_t h = ((size_t)slot0 * kv.cap_pos + kp) * kInkKVHeads + kh;
            const unsigned* pk = reinterpret_cast<const unsigned*>(kv.k_f8) + lane;
            const unsigned* pv = reinterpret_cast<const unsigned*>(kv.v_f8) + lane;
            constexpr int words = kInkHeadDim / 4;
            // Depth zero keeps the PR15 fast path. Lab bits 0/1 select
            // warp-local K,V interleave and aligned 64-bit loads.
            struct Cell { unsigned k, v; float ks, vs; };
            __shared__ uint2 pairs[Depth ? 128 : 1];
            auto fetch = [&](size_t idx) {
                unsigned k, v;
                if (Depth && (lab & 2) &&
                    !((reinterpret_cast<uintptr_t>(kv.k_f8) | reinterpret_cast<uintptr_t>(kv.v_f8)) & 7)) {
                    const auto* key = reinterpret_cast<const uint2*>(kv.k_f8) + idx * (words/2);
                    const auto* val = reinterpret_cast<const uint2*>(kv.v_f8) + idx * (words/2);
                    const uint2 p = lane < 16 ? key[lane] : val[lane-16];
                    const unsigned k0 = __shfl_sync(0xffffffffu, p.x, lane/2);
                    const unsigned k1 = __shfl_sync(0xffffffffu, p.y, lane/2);
                    const unsigned v0 = __shfl_sync(0xffffffffu, p.x, 16+lane/2);
                    const unsigned v1 = __shfl_sync(0xffffffffu, p.y, 16+lane/2);
                    k = lane & 1 ? k1 : k0;
                    v = lane & 1 ? v1 : v0;
                } else {
                    k = pk[idx * words];
                    v = pv[idx * words];
                }
                if (Depth && (lab & 1)) {
                    // Transpose two 128-byte planes into adjacent K/V pairs.
                    // Producer lanes own even/odd pairs, consumers own a word.
                    const int src = ((lane & 15) << 1) | (lane >> 4);
                    pairs[warp*32 + src] = make_uint2(__shfl_sync(0xffffffffu,k,src),
                                                      __shfl_sync(0xffffffffu,v,src));
                    __syncwarp();
                    const uint2 cell = pairs[tid];
                    __syncwarp();
                    k = cell.x;
                    v = cell.y;
                }
                return Cell{k, v, kv.k_sc[idx], kv.v_sc[idx]};
            };
            constexpr int D = Depth ? Depth : 1;
            Cell pending[D]{};
#pragma unroll
            for (int j = 0; j < D; ++j)
                if (kp + j*4 < u_end) pending[j] = fetch(h + j*stride);
            // Keep the final cell on the existing tail path. No speculative
            // loads over a split boundary or into the uncommitted tree.
            for (; kp + 4 < u_end; kp += 4) {
                const unsigned k = pending[0].k, v = pending[0].v;
                const float sk = pending[0].ks, sv = pending[0].vs;
#pragma unroll
                for (int j = 1; j < D; ++j) pending[j-1] = pending[j];
                if (kp + D*4 < u_end) pending[D-1] = fetch(h + D*stride);
                h += stride;
                const float4 key = ink_pascal_fp8_vec(k, sk);
                const float4 val = ink_pascal_fp8_vec(v, sv);
#pragma unroll
                for (int i = 0; i < RG; ++i) {
                    float scores[3];
#pragma unroll
                    for (int r = 0; r < 3; ++r) {
                        const float4 qr = rq[i][r];
                        float t = __fmul_rn(qr.x, key.x);
                        t = __fmaf_rn(qr.y, key.y, t);
                        t = __fmaf_rn(qr.z, key.z, t);
                        t = __fmaf_rn(qr.w, key.w, t);
                        scores[r] = __fmaf_rn(warp_sum(t), scale, bias[i][r]);
                    }
#pragma unroll
                    for (int r = 0; r < 3; ++r) {
                        const float mn = fmaxf(mw[i][r], scores[r]);
                        const float al = __expf(mw[i][r] - mn);
                        const float p = __expf(scores[r] - mn);
                        lw[i][r] = __fmaf_rn(lw[i][r], al, p);
                        a[i][r][0] = __fmaf_rn(p, val.x, __fmul_rn(a[i][r][0], al));
                        a[i][r][1] = __fmaf_rn(p, val.y, __fmul_rn(a[i][r][1], al));
                        a[i][r][2] = __fmaf_rn(p, val.z, __fmul_rn(a[i][r][2], al));
                        a[i][r][3] = __fmaf_rn(p, val.w, __fmul_rn(a[i][r][3], al));
                        mw[i][r] = mn;
                    }
                }
            }
        }
    }
    for (; kp < u_end; kp += 4) {
        const bool from_tree = (tree_k != nullptr) && (kp >= tp0);
        float4 ck4 = make_float4(0.f, 0.f, 0.f, 0.f), cv4 = ck4;
        if (!from_tree) {
            if (kp < 0 || kp >= kv.cap_pos) continue;   // the old kernel skips the key for every row
            if constexpr (FastFP8) {
                // Dispatch restricts this path to global, GPU-only FP8.
                const size_t h = ((size_t)slot0 * kv.cap_pos + kp) * kInkKVHeads + kh;
                const size_t b = h * kInkHeadDim + lane * 4;
                ck4 = ink_pascal_fp8_vec(*reinterpret_cast<const unsigned*>(kv.k_f8 + b), kv.k_sc[h]);
                cv4 = ink_pascal_fp8_vec(*reinterpret_cast<const unsigned*>(kv.v_f8 + b), kv.v_sc[h]);
            } else {
                ink_kv_load4(kv, slot0, kp, kh, lane, ck4, cv4);
            }
        }
#pragma unroll
        for (int i = 0; i < RG; ++i) {
            if (kp < sb[i] || kp >= se[i]) continue;
            float4 kv4 = ck4, vv4 = cv4;
            if (from_tree) {
                const int m = g * RG + i;
                const int anc_node = (int)tree_anc[ink_chain_index(m, kp - tp0)];
                const size_t tbase = ((size_t)anc_node * kInkKVHeads + kh) * kInkHeadDim + lane * 4;
                kv4 = *(const float4*)(tree_k + tbase);
                vv4 = *(const float4*)(tree_v + tbase);
            }
            const int dist = min(max(qpr[i] - kp, 0), kInkRelExtent);
            // The arithmetic of the old kernel's attend3, with the fused / unfused choices written out (what its compiled code does: x*x, then three FMAs, a * al is a
            // separate multiply and p * v the FMA) so that the contraction the compiler picks for this kernel cannot differ from the old one.
            float sc[3];
#pragma unroll
            for (int r = 0; r < 3; ++r) {
                const float4 q4 = RegisterQ ? rq[i][r] : sq[i][r][lane];
                float t = __fmul_rn(q4.x, kv4.x);
                t = __fmaf_rn(q4.y, kv4.y, t);
                t = __fmaf_rn(q4.z, kv4.z, t);
                t = __fmaf_rn(q4.w, kv4.w, t);
                sc[r] = __fmaf_rn(warp_sum(t), scale, far_split ? bias[i][r] : rel_table[rto[i] + r * (kInkRelExtent + 1) + dist]);
            }
#pragma unroll
            for (int r = 0; r < 3; ++r) {
                const float mn = fmaxf(mw[i][r], sc[r]);
                float al, p;
                if constexpr (OneExp) {
                    // For finite scores one argument is zero. Keep the same
                    // subtraction order and the original FMA sequence below.
                    const bool rises = sc[r] > mw[i][r];
                    const float w = __expf((rises ? mw[i][r] : sc[r]) - mn);
                    al = rises ? w : 1.0f;
                    p = rises ? 1.0f : w;
                } else {
                    al = __expf(mw[i][r] - mn);
                    p = __expf(sc[r] - mn);
                }
                lw[i][r] = __fmaf_rn(lw[i][r], al, p);
                a[i][r][0] = __fmaf_rn(p, vv4.x, __fmul_rn(a[i][r][0], al));
                a[i][r][1] = __fmaf_rn(p, vv4.y, __fmul_rn(a[i][r][1], al));
                a[i][r][2] = __fmaf_rn(p, vv4.z, __fmul_rn(a[i][r][2], al));
                a[i][r][3] = __fmaf_rn(p, vv4.w, __fmul_rn(a[i][r][3], al));
                mw[i][r] = mn;
            }
        }
    }

    // ---- merge the four (virtual) warps of each row in the old order and write the partials ----
    __shared__ float sm_m[4], sm_l[4], sm_a[4][kInkHeadDim];
#pragma unroll
    for (int i = 0; i < RG; ++i) {
        const int m = g * RG + i;
        const int vw = (warp + u_beg - sb[i]) & 3;
#pragma unroll
        for (int r = 0; r < 3; ++r) {
            if (lane == 0) { sm_m[vw] = mw[i][r]; sm_l[vw] = lw[i][r]; }
            sm_a[vw][lane * 4 + 0] = a[i][r][0];
            sm_a[vw][lane * 4 + 1] = a[i][r][1];
            sm_a[vw][lane * 4 + 2] = a[i][r][2];
            sm_a[vw][lane * 4 + 3] = a[i][r][3];
            __syncthreads();
            if (warp == 0 && m < M) {
                float mg = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
                float w0 = sm_l[0] > 0.0f ? __expf(sm_m[0] - mg) : 0.0f;
                float w1 = sm_l[1] > 0.0f ? __expf(sm_m[1] - mg) : 0.0f;
                float w2 = sm_l[2] > 0.0f ? __expf(sm_m[2] - mg) : 0.0f;
                float w3 = sm_l[3] > 0.0f ? __expf(sm_m[3] - mg) : 0.0f;
                // the old merge: X0 * w0 + X1 * w1 + X2 * w2 + X3 * w3 is compiled as fma(X3, w3, fma(X2, w2, fma(X0, w0, X1 * w1)))
                const float lt = __fmaf_rn(sm_l[3], w3, __fmaf_rn(sm_l[2], w2, __fmaf_rn(sm_l[0], w0, __fmul_rn(sm_l[1], w1))));
                const size_t idx_sp = ((size_t)m * kInkHeads + h0 + r) * n_splits + sp;
                if (lane == 0) { part_m[idx_sp] = mg; part_l[idx_sp] = lt; }
                float o4[4];
#pragma unroll
                for (int c = 0; c < 4; ++c)
                    o4[c] = __fmaf_rn(sm_a[3][lane * 4 + c], w3, __fmaf_rn(sm_a[2][lane * 4 + c], w2, __fmaf_rn(sm_a[0][lane * 4 + c], w0, __fmul_rn(sm_a[1][lane * 4 + c], w1))));
                *(float4*)(part_o + idx_sp * kInkHeadDim + lane * 4) = make_float4(o4[0], o4[1], o4[2], o4[3]);
            }
            __syncthreads();
        }
    }
}

template <int RG, bool RegisterQ = false, bool FarBias = false, bool OneExp = false, bool FastFP8 = false, bool Pipeline = false, int Depth = 0>
__global__ void __launch_bounds__(128) k_ink_flash_gqa_splitk_shared(
    const float* __restrict__ q,          // [M, 24, 128]
    const float* __restrict__ rel_table,  // [M, 24, 1025]
    const float* __restrict__ sinks,      // [M, 24]
    InkKvVisitDesc kv,
    int slot0,
    const int32_t* __restrict__ q_pos,    // [M]
    const float* __restrict__ tree_k,     // [M, 8, 128] optional
    const float* __restrict__ tree_v,     // [M, 8, 128] optional
    const uint8_t* __restrict__ tree_anc, // [M, 16]
    float* __restrict__ part_m,           // [M, 24, n_splits]
    float* __restrict__ part_l,           // [M, 24, n_splits]
    float* __restrict__ part_o,           // [M, 24, n_splits, 128]
    int M,
    int n_splits, int lab = 0) {
    // Folding changes physical concurrency only. Partition boundaries,
    // output indices and the subsequent floating point merge stay fixed.
    const int count = ((M + RG - 1) / RG) * kInkKVHeads * n_splits;
    for (int t = blockIdx.x; ; t += gridDim.x) {
        ink_shared_partition<RG,RegisterQ,FarBias,OneExp,FastFP8,Pipeline,Depth>(
            q, rel_table, sinks, kv, slot0, q_pos, tree_k, tree_v, tree_anc,
            part_m, part_l, part_o, M, n_splits, lab, t);
        if (!Depth || t + gridDim.x >= count) break;
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------------------------------------
// Switch, dispatch and start-up self check.
//
// STRATA_INK_VERIFY_SHARED_KV   unset / 0 = off (default; the old kernel runs, nothing else changes)
//                               1         = on for the global visits whose K/V has a host tail (host_cap > 0): there every verify row re-reads the tail over PCIe
//                               all       = on for every global visit (A/B only: with the whole K/V in VRAM the old kernel is as fast or faster)
// STRATA_INK_VERIFY_SHARED_ROWS rows per CTA, 1 / 2 / 4 / 6 / 8 (default 8): a step of M rows reads each cell ceil(M / rows) times instead of M times
//
// On first use (the runner's init calls ink_verify_shared_cfg()) the kernel is checked against the old one on synthetic data; a single differing bit switches the
// feature off again with a message, so "on" can never mean "different answers" on a compiler / card where the two would not round the same way.
// ---------------------------------------------------------------------------------------------------------------------------------------------------------------
inline bool ink_launch_splitk_shared_raw(
    cudaStream_t st, int rg, const float* q, const float* rel_table, const float* sinks, const InkKvVisitDesc& kv, int slot0, const int32_t* q_pos,
    const float* tree_k, const float* tree_v, const uint8_t* tree_anc, float* part_m, float* part_l, float* part_o, int M, int n_splits, int variant = 0);

__global__ void k_shared_selfcheck_fill(float* p, size_t n, uint32_t seed, float amp) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        uint64_t x = (uint64_t)i * 0x9E3779B97F4A7C15ull + seed * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
        p[i] = (((uint32_t)((x ^ (x >> 31)) >> 40) & 0xFFFFFF) * (1.0f / 16777216.0f) - 0.5f) * amp;
    }
}
__global__ void k_shared_selfcheck_f16(__half* p, const float* src, size_t n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) p[i] = __float2half_rn(src[i]);
}

__global__ void k_shared_selfcheck_bytes(uint8_t* k, uint8_t* v, size_t n) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        k[i] = uint8_t(i * 73 + (i >> 7));
        v[i] = uint8_t(i * 13 + (i >> 7) + 71);
    }
}

inline bool ink_shared_selfcheck(int rg, int variant = 0, int rows = 8, bool plain = false) {
    if (rows < 1 || rows > 16 || (rows == 1 && (rg != 1 || (variant != 9 && (variant & 255) != 27)))) return false;
    constexpr int kCap = 6000, kSp = kInkAttnMaxSplits, kTp0 = 5000;
    const int kM = rows;
    const size_t kv_n = (size_t)kCap * kInkKVHeads * kInkHeadDim, np = (size_t)kM * kInkHeads * kSp;
    float *fk = nullptr, *fv = nullptr, *q = nullptr, *rel = nullptr, *sinks = nullptr, *tk = nullptr, *tv = nullptr, *pm[2] = {}, *pl[2] = {}, *po[2] = {};
    __half *hk = nullptr, *hv = nullptr;
    int32_t* pos = nullptr;
    uint8_t *anc = nullptr, *dep = nullptr;
    bool ok = true;
    ok = ok && cudaMalloc(&fk, kv_n * 4) == cudaSuccess && cudaMalloc(&fv, kv_n * 4) == cudaSuccess && cudaMalloc(&hk, kv_n * 2) == cudaSuccess && cudaMalloc(&hv, kv_n * 2) == cudaSuccess;
    ok = ok && cudaMalloc(&q, (size_t)kM * kInkHeads * kInkHeadDim * 4) == cudaSuccess && cudaMalloc(&rel, (size_t)kM * kInkHeads * (kInkRelExtent + 1) * 4) == cudaSuccess;
    ok = ok && cudaMalloc(&sinks, (size_t)kM * kInkHeads * 4) == cudaSuccess && cudaMalloc(&tk, (size_t)kM * kInkKVHeads * kInkHeadDim * 4) == cudaSuccess;
    ok = ok && cudaMalloc(&tv, (size_t)kM * kInkKVHeads * kInkHeadDim * 4) == cudaSuccess && cudaMalloc(&pos, kM * 4) == cudaSuccess;
    ok = ok && cudaMalloc(&anc, 32 * kInkMaxTreeDepth) == cudaSuccess && cudaMalloc(&dep, 32) == cudaSuccess;
    for (int i = 0; i < 2 && ok; ++i)
        ok = ok && cudaMalloc(&pm[i], np * 4) == cudaSuccess && cudaMalloc(&pl[i], np * 4) == cudaSuccess && cudaMalloc(&po[i], np * kInkHeadDim * 4) == cudaSuccess;
    bool same = false;
    if (ok) {
        k_shared_selfcheck_fill<<<256, 256>>>(fk, kv_n, 1, 6.0f);
        k_shared_selfcheck_fill<<<256, 256>>>(fv, kv_n, 2, 4.0f);
        k_shared_selfcheck_f16<<<256, 256>>>(hk, fk, kv_n);
        k_shared_selfcheck_f16<<<256, 256>>>(hv, fv, kv_n);
        k_shared_selfcheck_fill<<<256, 256>>>(q, (size_t)kM * kInkHeads * kInkHeadDim, 3, 6.0f);
        k_shared_selfcheck_fill<<<256, 256>>>(rel, (size_t)kM * kInkHeads * (kInkRelExtent + 1), 4, 4.0f);
        k_shared_selfcheck_fill<<<8, 256>>>(sinks, (size_t)kM * kInkHeads, 5, 8.0f);
        k_shared_selfcheck_fill<<<64, 256>>>(tk, (size_t)kM * kInkKVHeads * kInkHeadDim, 6, 4.0f);
        k_shared_selfcheck_fill<<<64, 256>>>(tv, (size_t)kM * kInkKVHeads * kInkHeadDim, 7, 4.0f);
        int32_t hp[16];
        uint8_t ha[32 * kInkMaxTreeDepth] = {}, hd[32] = {};
        for (int i = 0; i < kM; ++i) {   // a linear chain: node i sees ancestors 0..i
            hp[i] = kTp0 + i;
            hd[i] = (uint8_t)i;
            for (int d = 0; d <= i; ++d) ha[ink_chain_index(i, d)] = (uint8_t)d;
        }
        cudaMemcpy(pos, hp, kM * sizeof(*hp), cudaMemcpyHostToDevice);
        cudaMemcpy(anc, ha, sizeof(ha), cudaMemcpyHostToDevice);
        cudaMemcpy(dep, hd, sizeof(hd), cudaMemcpyHostToDevice);
        InkKvVisitDesc kv{};
        kv.k_f16 = hk; kv.v_f16 = hv; kv.cap_pos = kCap; kv.dev_cap = kCap; kv.host_cap = 0; kv.is_swa = false; kv.kv_fmt = 0;
        if (variant & 8) {
            // Reuse the scratch allocations. Exercise all 256 codes and
            // independent scales with the ordinary split-K kernel as oracle.
            kv.kv_fmt = 1;
            kv.k_f8 = reinterpret_cast<uint8_t*>(hk);
            kv.v_f8 = reinterpret_cast<uint8_t*>(hv);
            kv.k_sc = fk; kv.v_sc = fv;
            k_shared_selfcheck_bytes<<<256, 256>>>(kv.k_f8, kv.v_f8, kv_n);
            k_shared_selfcheck_fill<<<256, 256>>>(fk, kv_n / kInkHeadDim, 19, 0.02f);
            k_shared_selfcheck_fill<<<256, 256>>>(fv, kv_n / kInkHeadDim, 23, 0.02f);
        }
        cudaMemset(pm[0], 0xFF, np * 4); cudaMemset(pl[0], 0xFF, np * 4); cudaMemset(po[0], 0xFF, np * kInkHeadDim * 4);
        cudaMemset(pm[1], 0x00, np * 4); cudaMemset(pl[1], 0x00, np * 4); cudaMemset(po[1], 0x00, np * kInkHeadDim * 4);
        k_ink_flash_gqa_splitk<<<dim3(kInkKVHeads, kSp, kM), 128>>>(q, rel, sinks, kv, nullptr, 0, pos,
            plain ? nullptr : tk, plain ? nullptr : tv, plain ? nullptr : anc, plain ? nullptr : dep, 0, pm[0], pl[0], po[0], kM, kSp);
        const bool launched = ink_launch_splitk_shared_raw(0, rg, q, rel, sinks, kv, 0, pos,
            plain ? nullptr : tk, plain ? nullptr : tv, plain ? nullptr : anc, pm[1], pl[1], po[1], kM, kSp, variant);
        if (launched && cudaDeviceSynchronize() == cudaSuccess) {
            std::vector<float> a(np), b(np), c(np), d(np), e(np * kInkHeadDim), f(np * kInkHeadDim);
            auto read = [](std::vector<float>& dst, const float* src) {
                return cudaMemcpy(dst.data(), src, dst.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
            };
            same = read(a, pm[0]) && read(b, pm[1]) && read(c, pl[0]) && read(d, pl[1]) &&
                   read(e, po[0]) && read(f, po[1]) &&
                   std::memcmp(a.data(), b.data(), np * 4) == 0 && std::memcmp(c.data(), d.data(), np * 4) == 0 && std::memcmp(e.data(), f.data(), np * kInkHeadDim * 4) == 0;
        }
    }
    cudaGetLastError();
    for (void* p : {(void*)fk, (void*)fv, (void*)hk, (void*)hv, (void*)q, (void*)rel, (void*)sinks, (void*)tk, (void*)tv, (void*)pos, (void*)anc, (void*)dep,
                    (void*)pm[0], (void*)pm[1], (void*)pl[0], (void*)pl[1], (void*)po[0], (void*)po[1]})
        if (p) cudaFree(p);
    return ok && same;
}

struct InkSharedCfg {
    int rg = 0;         // 0 = off
    bool all = false;   // also the visits whose K/V is entirely in VRAM
};

inline const InkSharedCfg& ink_verify_shared_cfg() {
    static const InkSharedCfg cfg = [] {
        InkSharedCfg c;
        const char* e = std::getenv("STRATA_INK_VERIFY_SHARED_KV");
        if (!e || !e[0] || e[0] == '0') return c;
        c.all = (e[0] == 'a' || e[0] == 'A');
        int rg = 8;
        if (const char* r = std::getenv("STRATA_INK_VERIFY_SHARED_ROWS")) rg = std::atoi(r);
        if (!(rg == 1 || rg == 2 || rg == 4 || rg == 6 || rg == 8)) rg = 8;
        if (!ink_shared_selfcheck(rg)) {
            std::fprintf(stderr, "[InkCUDA] STRATA_INK_VERIFY_SHARED_KV: the one-read verify kernel does not reproduce the old kernel's bits on this build / card: left OFF\n");
            return c;
        }
        c.rg = rg;
        std::fprintf(stderr, "[InkCUDA] STRATA_INK_VERIFY_SHARED_KV: verify steps read each KV cell once per group of %d rows (%s); bit-identical to the old kernel (start-up check passed)\n",
                     rg, c.all ? "every global visit" : "global visits with a host tail");
        return c;
    }();
    return cfg;
}

// Launch the shared kernel for the given row-group size.  Returns false when it does not apply (the caller launches the old kernel).
inline bool ink_launch_splitk_shared_raw(
    cudaStream_t st, int rg, const float* q, const float* rel_table, const float* sinks, const InkKvVisitDesc& kv, int slot0, const int32_t* q_pos,
    const float* tree_k, const float* tree_v, const uint8_t* tree_anc, float* part_m, float* part_l, float* part_o, int M, int n_splits, int variant) {
    if (rg <= 0 || kv.is_swa || M < 1) return false;
    if (M == 1 && (rg != 1 || (variant != 9 && (variant & 255) != 27) || kv.kv_fmt != 1 || kv.host_cap)) return false;
    const int lab = variant >> 8;
    variant &= 255;
    if (variant == 27 && (kv.kv_fmt != 1 || kv.host_cap != 0)) return false;
    if (lab) {
        if (variant != 27 || rg < 1 || rg > 3 || n_splits < 1) return false;
        const int fold = 1 << ((lab >> 3) & 3);
        const int count = ((M + rg - 1) / rg) * kInkKVHeads * n_splits;
        const int grid = (count + fold - 1) / fold;
#define INK_PIPE_LAB(R,D) case 10*(R)+(D): \
        k_ink_flash_gqa_splitk_shared<R,true,true,false,true,true,D><<<grid,128,0,st>>>( \
            q, rel_table, sinks, kv, slot0, q_pos, tree_k, tree_v, tree_anc, \
            part_m, part_l, part_o, M, n_splits, lab); return true
        switch (10*rg + (lab >> 5)) {
            INK_PIPE_LAB(1,1); INK_PIPE_LAB(1,2); INK_PIPE_LAB(1,4);
            INK_PIPE_LAB(2,1); INK_PIPE_LAB(2,2); INK_PIPE_LAB(2,4);
            INK_PIPE_LAB(3,1); INK_PIPE_LAB(3,2); INK_PIPE_LAB(3,4);
            default: return false;
        }
#undef INK_PIPE_LAB
    }
    if (kv.kv_fmt != 1 || kv.host_cap != 0) variant &= ~8;
#define INK_SHARED_CASE(ID, R, REG, FAR)                                                                                                       \
    case ID: {                                                                                                                    \
        const unsigned grid = (unsigned)(kInkKVHeads * n_splits * ((M + R - 1) / R));                                            \
        k_ink_flash_gqa_splitk_shared<R, REG, FAR, ((ID / 10) & 4) != 0, (ID >= 80), (ID >= 270)><<<grid, 128, 0, st>>>(q, rel_table, sinks, kv, slot0, q_pos, tree_k, tree_v, tree_anc, \
                                                               part_m, part_l, part_o, M, n_splits);                             \
        return true;                                                                                                             \
    }
    // Dispatch by (variant, rows). Variant bits select register Q, far bias and one-exp softmax.
    switch (variant * 10 + rg) {
        INK_SHARED_CASE(1, 1, false, false)
        INK_SHARED_CASE(2, 2, false, false)
        INK_SHARED_CASE(4, 4, false, false)
        INK_SHARED_CASE(6, 6, false, false)
        INK_SHARED_CASE(8, 8, false, false)
        INK_SHARED_CASE(12, 2, true, false)
        INK_SHARED_CASE(14, 4, true, false)
        INK_SHARED_CASE(21, 1, true, true)
        INK_SHARED_CASE(32, 2, true, true)
        INK_SHARED_CASE(34, 4, true, true)
        INK_SHARED_CASE(42, 2, false, false)
        INK_SHARED_CASE(52, 2, true, false)
        INK_SHARED_CASE(72, 2, true, true)
        INK_SHARED_CASE(82, 2, false, false)
        INK_SHARED_CASE(83, 3, false, false)
        INK_SHARED_CASE(84, 4, false, false)
        INK_SHARED_CASE(91, 1, true, false)
        INK_SHARED_CASE(92, 2, true, false)
        INK_SHARED_CASE(112, 2, true, true)
        INK_SHARED_CASE(113, 3, true, true)
        INK_SHARED_CASE(114, 4, true, true)
        INK_SHARED_CASE(271, 1, true, true)
        INK_SHARED_CASE(272, 2, true, true)
        INK_SHARED_CASE(273, 3, true, true)
        default: return false;
    }
#undef INK_SHARED_CASE
}

// Store per runner. A different device must pass its own check.
struct InkPascalTile {
    int rows = 0;
    int variant = 0;
};

inline InkPascalTile ink_pascal_tile_init() {
    const char* tile = std::getenv("STRATA_INK_PASCAL_VERIFY_KV_TILE");
    const char* far = std::getenv("STRATA_INK_PASCAL_LONG_ATTN");
    const bool cache_bias = far && !std::strcmp(far, "1");
    int rows = 1;
    if (tile && (!std::strcmp(tile, "1") || !std::strcmp(tile, "2"))) rows = 2;
    if (tile && !std::strcmp(tile, "4")) rows = 4;
    const int variant = (rows > 1 ? 1 : 0) + (cache_bias ? 2 : 0);
    if (!variant) return {};
    const bool ok = ink_shared_selfcheck(rows, variant, 8) && ink_shared_selfcheck(rows, variant, 5);
    std::fprintf(stderr, "[InkCUDA] Pascal verify rows=%d far_bias=%d self-check=%s\n",
                 rows, int(cache_bias), ok ? "passed" : "failed, disabled");
    return ok ? InkPascalTile{rows, variant} : InkPascalTile{};
}

// The graph cache keys on M, not live position. Never bake a request's
// current context length into a graph that may serve another request.
struct InkPascalSchedule {
    InkPascalTile by_m[17]{};
    InkPascalTile wide_fp8[17]{};

    InkPascalTile pick(int m, const InkKvVisitDesc& kv) const {
        if (wide_fp8[m].rows && !kv.is_swa && kv.kv_fmt == 1 && !kv.host_cap)
            return wide_fp8[m];
        return by_m[m];
    }

    // M is part of the graph key. Never specialize a graph on live position.
    // 3+3 for M6 avoids the idle fourth row in the second 4-row group.
    void init_wide() {
        const char* e = std::getenv("STRATA_INK_PASCAL_VERIFY_GROUP");
        if (!e || (e[0] != '3' && e[0] != '4') || e[1]) return;
        const int limit = e[0] - '0';
        const char* bias = std::getenv("STRATA_INK_PASCAL_LONG_ATTN");
        const int variant = bias && !std::strcmp(bias, "1") ? 11 : 8;
        for (int m = 3; m <= 8; ++m) {
            const int rows = (limit == 4 && (m == 4 || m >= 7)) ? 4 : 3;
            // Keep the existing two-row path when grouping saves no reads.
            if ((m + rows - 1) / rows >= (m + 1) / 2) continue;
            const bool pass = ink_shared_selfcheck(rows, variant, m);
            std::fprintf(stderr, "[InkCUDA] verify FP8 M=%d group=%d variant=%d parity=%s\n",
                         m, rows, variant, pass ? "passed" : "fallback");
            if (pass) wide_fp8[m] = InkPascalTile{rows, variant};
        }
    }

    void init() {
        const auto enabled = [](const char* key) {
            const char* v = std::getenv(key);
            return v && !std::strcmp(v, "1");
        };
        if (enabled("STRATA_INK_PASCAL_M1_FP8")) {
            // M1 ordinary decode reads the committed KV, tree M1 reads a staged root.
            const bool pass = ink_shared_selfcheck(1, 9, 1, true) && ink_shared_selfcheck(1, 9, 1);
            std::fprintf(stderr, "[InkCUDA] Pascal M1 FP8 self-check=%s\n",
                         pass ? "passed" : "failed, falling back");
            if (pass) wide_fp8[1] = InkPascalTile{1, 9};
        }
        init_wide();
        // Keep the existing checked choices on failure. Graph keys do not
        // include live positions, so split eligibility is evaluated on device.
        if (enabled("STRATA_INK_PASCAL_PIPE_M1")) {
            const bool pass = ink_shared_selfcheck(1, 27, 1, true) && ink_shared_selfcheck(1, 27, 1);
            std::fprintf(stderr, "[InkCUDA] pipeline M1 parity=%s\n", pass ? "passed" : "fallback");
            if (pass) wide_fp8[1] = InkPascalTile{1, 27};
        }
        const char* pipe = std::getenv("STRATA_INK_PASCAL_PIPE_VERIFY");
        if (pipe && (pipe[0] == '2' || pipe[0] == '3') && !pipe[1]) {
            const int limit = std::max(8, InkDf2Chain::config().width);
            for (int m = 2; m <= limit; ++m) {
                const int rows = pipe[0] == '3' && (m == 3 || m >= 5) ? 3 : 2;
                const bool pass = ink_shared_selfcheck(rows, 27, m);
                std::fprintf(stderr, "[InkCUDA] pipeline M=%d rows=%d parity=%s\n",
                             m, rows, pass ? "passed" : "fallback");
                if (pass) wide_fp8[m] = InkPascalTile{rows, 27};
            }
        }
        // A lab request implies PIPE_M1. Verify widths remain opt-in.
        auto width = [](const char* key) {
            const char* v = std::getenv(key);
            return v && !std::strcmp(v,"4") ? 4 : v && !std::strcmp(v,"2") ? 2 : 1;
        };
        const int depth = width("STRATA_INK_PASCAL_PIPE_DEPTH");
        const int fold = width("STRATA_INK_PASCAL_SPLIT_FOLD");
        const int flags = int(enabled("STRATA_INK_PASCAL_KV_LAYOUT")) |
            (int(enabled("STRATA_INK_PASCAL_VEC_LOAD")) << 1) |
            (int(enabled("STRATA_INK_PASCAL_L2_REUSE")) << 2) |
            ((fold == 4 ? 2 : fold == 2 ? 1 : 0) << 3);
        if (flags || depth > 1) {
            const int v = 27 | ((flags | (depth << 5)) << 8);
            for (int m = 1; m <= 8; ++m) {
                if (m > 1 && wide_fp8[m].variant != 27) continue;
                const int rows = m == 1 ? 1 : wide_fp8[m].rows;
                const bool pass = (m != 1 || ink_shared_selfcheck(rows,v,m,true)) &&
                    ink_shared_selfcheck(rows,v,m);
                std::fprintf(stderr, "[InkCUDA] lab M=%d RG=%d depth=%d fold=%d flags=%d parity=%s\n",
                             m, rows, depth, fold, flags, pass ? "passed" : "fallback");
                if (pass) wide_fp8[m] = InkPascalTile{rows,v};
            }
        }
        const bool automatic = enabled("STRATA_INK_PASCAL_ATTN_AUTO");
        const bool single = enabled("STRATA_INK_PASCAL_ONE_EXP");
        if (!automatic && !single) {
            const auto tile = ink_pascal_tile_init();
            for (int m = 2; m <= 8; ++m) by_m[m] = tile;
            return;
        }
        // ONE_EXP alone uses the two-row shared-Q control. AUTO keeps
        // small M on the plain path and switches to register Q at M6.
        const bool far = enabled("STRATA_INK_PASCAL_LONG_ATTN");
        const bool fast_fp8 = automatic && !single && enabled("STRATA_INK_PASCAL_FAST_FP8");
        for (int m = automatic ? 4 : 2; m <= 8; ++m) {
            const bool reg = automatic && m >= 6;
            const int v = (reg ? 1 : 0) | (reg && far ? 2 : 0) | (single ? 4 : 0);
            const bool ok = ink_shared_selfcheck(2, v, m);
            std::fprintf(stderr, "[InkCUDA] Pascal schedule M=%d variant=%d self-check=%s\n",
                         m, v, ok ? "passed" : "failed, disabled");
            if (ok) {
                by_m[m] = {2, v};
                if (fast_fp8) {
                    const bool pass = ink_shared_selfcheck(2, v | 8, m);
                    std::fprintf(stderr, "[InkCUDA] Pascal fast FP8 M=%d self-check=%s\n",
                                 m, pass ? "passed" : "failed, falling back");
                    if (pass) by_m[m] = {2, v | 8};
                }
            }
        }
    }
};

// The runner's call (verify step, global visit): applies the switch and the host-tail rule.
inline bool ink_launch_splitk_shared(
    cudaStream_t st, const float* q, const float* rel_table, const float* sinks, const InkKvVisitDesc& kv, int slot0, const int32_t* q_pos,
    const float* tree_k, const float* tree_v, const uint8_t* tree_anc, float* part_m, float* part_l, float* part_o, int M, int n_splits) {
    const InkSharedCfg& c = ink_verify_shared_cfg();
    if (c.rg <= 0 || (!c.all && kv.host_cap <= 0)) return false;
    return ink_launch_splitk_shared_raw(st, c.rg, q, rel_table, sinks, kv, slot0, q_pos, tree_k, tree_v, tree_anc, part_m, part_l, part_o, M, n_splits);
}

}  // namespace strata::ink
