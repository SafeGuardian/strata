#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include "strata/kernels/gdn_pairing.hpp"

namespace strata::q4lite::p40_gdn {

template<int NT, int MAX>
__device__ __forceinline__ float4 advance(float4 v, const float* h, const float* saved,
                                          int head, int lane, int key, int count) {
    constexpr int S = 128, H = 32, V = H * S, C = 8192;
#pragma unroll
    for (int t = 0; t < MAX; ++t) {
        if (t >= count) break;
        const float k = h[t * C + key];
        const float g = saved[NT * V + t * H + head];
        const float4 d = reinterpret_cast<const float4*>(saved + t * V + head * S)[lane];
        v.x = fmaf(g, v.x, k * d.x);
        v.y = fmaf(g, v.y, k * d.y);
        v.z = fmaf(g, v.z, k * d.z);
        v.w = fmaf(g, v.w, k * d.w);
    }
    return v;
}

// The first NT*4096 entries hold deltas. The following NT*32 hold exp(gate).
// Four warps per CTA, each updating a complete row of one value head.
// The state layout is [row][value head][column]. No inter-block reduction.
// Each state element follows exactly the accepted prefix of the verify recurrence.
template<int NT>
__global__ void __launch_bounds__(128) apply_delta(float* __restrict__ state, const float* __restrict__ h,
                                                   const float* __restrict__ saved, const int32_t* __restrict__ keep) {
    constexpr int S = 128, H = 32, HK = 16, Q = HK * S;
    const int count = *keep;
    if (count <= 0) return;
    const int head = blockIdx.x;
    const int row = blockIdx.y * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int key = Q + STRATA_GDN_QH(head, HK, H) * S + row;
    float4* dst = reinterpret_cast<float4*>(state + (row * H + head) * S) + lane;
    float4 v = *dst;
    // One device-side decision. For N=2 even the partial path is a single step.
    if (count == NT) v = advance<NT, NT>(v, h, saved, head, lane, key, NT);
    else v = advance<NT, NT - 1>(v, h, saved, head, lane, key, count);
    *dst = v;
}

inline void commit(float* state, const float* h, const float* saved, int n, const int32_t* keep, cudaStream_t s) {
    const dim3 grid(32, 32);
    switch (n) {
        case 2: apply_delta<2><<<grid, 128, 0, s>>>(state, h, saved, keep); break;
        case 3: apply_delta<3><<<grid, 128, 0, s>>>(state, h, saved, keep); break;
        case 4: apply_delta<4><<<grid, 128, 0, s>>>(state, h, saved, keep); break;
    }
}

}  // namespace strata::q4lite::p40_gdn
