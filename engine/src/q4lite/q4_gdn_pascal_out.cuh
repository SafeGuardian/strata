#pragma once

#include "ling32_dev.cuh"
#include <cuda_runtime.h>
#include <cstdint>

namespace strata::q4lite::p40_gdn {

// In one 256-element superblock, store all first float4s, then all second
// float4s. The consumer reads 32 consecutive vectors per warp instruction.
// Only the destination changes. The two FWHTs still operate on separate heads.
__host__ __device__ inline int out_vec_index(int head, int lane) {
    return (head / 2) * 64 + (lane & 1) * 32 + (head & 1) * 16 + lane / 2;
}

static __global__ void fwht_out(const float4* __restrict__ src, float4* __restrict__ dst) {
    const int head = blockIdx.x * 4 + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    const float4 x = src[head * 32 + lane];
    float v[4] = {x.x, x.y, x.z, x.w};
    ling32::gpu::dev::fwht128_warp(v, lane);
    dst[out_vec_index(head, lane)] = make_float4(v[0], v[1], v[2], v[3]);
}

// Exactly the four partial sums of gemv_s8_split(K=4096). Keep the order
// within each dot, the XOR reductions and the final warp order unchanged.
// ROWS=2 lets both output rows consume the same activation registers.
template<int NT, int ROWS>
__global__ void __launch_bounds__(128) out_s8(const int8_t* __restrict__ q, const float* __restrict__ ep,
                                              const float4* __restrict__ x, float* __restrict__ y) {
    const int row = blockIdx.x * ROWS;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float acc[ROWS][NT] = {};
#pragma unroll 1
    for (int sb = warp; sb < 16; sb += 4) {
        uint2 weights[ROWS];
        float scales[ROWS];
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            weights[r] = reinterpret_cast<const uint2*>(q + (row+r)*4096 + sb*256)[lane];
            scales[r] = ep[(row+r)*64 + sb*4 + (lane >> 3)];
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float4* xp = x + t*1024 + sb*64 + lane;
            const float4 a = xp[0], b = xp[32];
            const float values[8] = {a.x,a.y,a.z,a.w,b.x,b.y,b.z,b.w};
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                float dot = 0;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const unsigned word = j < 4 ? weights[r].x : weights[r].y;
                    const float w = static_cast<float>(static_cast<int8_t>(word >> (8 * (j & 3))));
                    dot = fmaf(w, values[j], dot);
                }
                acc[r][t] = fmaf(scales[r], dot, acc[r][t]);
            }
        }
    }
    __shared__ float sums[4][ROWS][NT];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            float v = acc[r][t];
#pragma unroll
            for (int d = 16; d; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
            if (lane == 0) sums[warp][r][t] = v;
        }
    }
    __syncthreads();
    if (threadIdx.x < ROWS * NT) {
        const int r = threadIdx.x % ROWS, t = threadIdx.x / ROWS;
        y[t*2048 + row+r] = ((sums[0][r][t] + sums[1][r][t]) + sums[2][r][t]) + sums[3][r][t];
    }
}

inline void transform_out(const float* x, float* scratch, int n, cudaStream_t s) {
    fwht_out<<<n*8, 128, 0, s>>>(reinterpret_cast<const float4*>(x), reinterpret_cast<float4*>(scratch));
}

template<int ROWS>
inline void project_out(const int8_t* q, const float* ep, const float* scratch, float* y, int n, cudaStream_t s) {
    const auto* x = reinterpret_cast<const float4*>(scratch);
    switch (n) {
        case 2: out_s8<2, ROWS><<<2048/ROWS, 128, 0, s>>>(q, ep, x, y); break;
        case 3: out_s8<3, ROWS><<<2048/ROWS, 128, 0, s>>>(q, ep, x, y); break;
        case 4: out_s8<4, ROWS><<<2048/ROWS, 128, 0, s>>>(q, ep, x, y); break;
    }
}

}  // namespace strata::q4lite::p40_gdn
