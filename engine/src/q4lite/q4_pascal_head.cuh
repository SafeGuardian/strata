#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace strata::q4lite::pascal {

// Packed S8_K, D=2048. One warp owns RB complete vocabulary rows.
// Keep separate even/odd superblock sums to match k_s8_split<2,8,NT>,
// then reduce both inside the same warp. No cross-warp scratch or barrier.
// RB=2 also reuses each activation load across two output rows.
template<int NT, int RB>
__global__ void __launch_bounds__(128) k_pascal_head(const int8_t* __restrict__ q, const float* __restrict__ ep,
                                                      int rows, const float* __restrict__ x, float* __restrict__ y) {
    constexpr int D = 2048;
    const int row = (blockIdx.x * 4 + (threadIdx.x >> 5)) * RB;
    if (row >= rows) return;
    const int lane = threadIdx.x & 31;
    float acc[RB][NT][2] = {};
#pragma unroll 2
    for (int sb = 0; sb < 8; ++sb) {
        const int col = sb * 256 + lane * 8;
        uint2 w[RB];
        float scale[RB];
#pragma unroll
        for (int r = 0; r < RB; ++r) {
            // The dispatcher requires rows % RB == 0.
            w[r] = *reinterpret_cast<const uint2*>(q + (row + r) * D + col);
            scale[r] = ep[(row + r) * 32 + col / 64];
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float4* xp = reinterpret_cast<const float4*>(x + t * D + col);
            const float4 a = xp[0], b = xp[1];
            const float xs[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
            for (int r = 0; r < RB; ++r) {
                const uint32_t ww[2] = {w[r].x, w[r].y};
                float dot = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    dot += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 255u)) * xs[j];
                acc[r][t][sb & 1] += scale[r] * dot;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RB; ++r) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            float even = acc[r][t][0], odd = acc[r][t][1];
#pragma unroll
            for (int off = 16; off; off >>= 1) {
                even += __shfl_xor_sync(0xffffffffu, even, off);
                odd += __shfl_xor_sync(0xffffffffu, odd, off);
            }
            if (!lane) y[t * rows + row + r] = even + odd;
        }
    }
}

template<int RB>
inline void launch_head(const int8_t* q, const float* ep, int rows, const float* x, int n, float* y, cudaStream_t s) {
    const int blocks = (rows + 4 * RB - 1) / (4 * RB);
    switch (n) {
        case 1: k_pascal_head<1,RB><<<blocks, 128, 0, s>>>(q, ep, rows, x, y); break;
        case 2: k_pascal_head<2,RB><<<blocks, 128, 0, s>>>(q, ep, rows, x, y); break;
        case 3: k_pascal_head<3,RB><<<blocks, 128, 0, s>>>(q, ep, rows, x, y); break;
        case 4: k_pascal_head<4,RB><<<blocks, 128, 0, s>>>(q, ep, rows, x, y); break;
    }
}

inline bool head(int rb, const int8_t* q, const float* ep, int rows, int cols, const float* x, int n, float* y, cudaStream_t s) {
    if ((rb != 1 && rb != 2) || !q || !ep || cols != 2048 || rows < 1 || rows > 1048575 || rows % rb || n < 1 || n > 4)
        return false;
    if (rb == 1) launch_head<1>(q, ep, rows, x, n, y, s);
    else launch_head<2>(q, ep, rows, x, n, y, s);
    return true;
}

}  // namespace strata::q4lite::pascal
