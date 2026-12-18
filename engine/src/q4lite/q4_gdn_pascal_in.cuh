#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace strata::q4lite::p40_gdn {

// S6_K holds eight low nibbles in lo and eight two-bit prefixes in hi.
// Spread the four prefix pairs to bytes. Form 2*q in each byte of two
// words (even/odd indices). At 2^22 an FP32 mantissa step is 0.5, so
// replacing the low byte gives exactly 2^22 + q, including q=0 and q=63.
struct S6Bytes {
    uint32_t even, odd;
    __device__ __forceinline__ S6Bytes(uint32_t lo, uint32_t hi) {
        const uint32_t pairs = __byte_perm(hi, hi >> 4, 0x5140);
        even = ((lo & 0x0f0f0f0fu) | ((pairs & 0x03030303u) << 4)) << 1;
        odd = ((lo >> 3) & 0x1e1e1e1eu) | ((pairs << 3) & 0x60606060u);
    }
    __device__ __forceinline__ float get(int j) const {
        const uint32_t bits = __byte_perm((j & 1) ? odd : even, 0x4a800000u, 0x7650 + (j >> 1));
        return __uint_as_float(bits) - 4194335.5f;
    }
};

// Fixed S6_K, D=2048. One launch covers both projections. Each warp
// shares NT activation fragments across ROWS adjacent output rows.
template<int NT, int ROWS, int BYTE_UNROLL>
__global__ void __launch_bounds__(128) input_s6(const uint8_t* qkv, const uint8_t* z,
                                                const float* __restrict__ x, float* out_qkv, float* out_z) {
    const int lane = threadIdx.x & 31;
    const int global_row = (blockIdx.x * 4 + (threadIdx.x >> 5)) * ROWS;
    const bool is_z = global_row >= 8192;
    const int row = global_row - (is_z ? 8192 : 0);
    const uint8_t* w = (is_z ? z : qkv) + row * 8 * 198;
    float acc[ROWS][NT] = {};
    constexpr int unroll = BYTE_UNROLL ? BYTE_UNROLL : 1;
#pragma unroll unroll
    for (int sb = 0; sb < 8; ++sb) {
        float4 a[NT], b[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float4* xp = reinterpret_cast<const float4*>(x + t * 2048 + sb * 256 + lane * 8);
            a[t] = xp[0];
            b[t] = xp[1];
        }
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const uint8_t* blk = w + (r * 8 + sb) * 198;
            // A 198-byte block and 6-byte header only guarantee 2-byte alignment.
            const uint16_t* p = reinterpret_cast<const uint16_t*>(blk + 6);
            const unsigned lo = unsigned(p[2 * lane]) | (unsigned(p[2 * lane + 1]) << 16);
            const unsigned hi = p[64 + lane];
            const float d = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(blk)));
            const float eff = d * (float(blk[2 + (lane >> 3)]) / 255.0f);
            const S6Bytes bytes(lo, hi);
            float dot[NT] = {};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float q = BYTE_UNROLL ? bytes.get(j) : float(((lo >> (4*j)) & 15u) | (((hi >> (2*j)) & 3u) << 4)) - 31.5f;
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const float xs[] = {a[t].x, a[t].y, a[t].z, a[t].w, b[t].x, b[t].y, b[t].z, b[t].w};
                    dot[t] += q * xs[j];
                }
            }
#pragma unroll
            for (int t = 0; t < NT; ++t) acc[r][t] += eff * dot[t];
        }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            float v = acc[r][t];
#pragma unroll
            for (int off = 16; off; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
            if (!lane) (is_z ? out_z : out_qkv)[t * (is_z ? 4096 : 8192) + row + r] = v;
        }
    }
}

template<int ROWS, int BYTE_UNROLL = 0>
inline void project(const void* qkv, const void* z, const float* x, float* q, float* v, int n, cudaStream_t s) {
    constexpr int grid = (8192 + 4096) / (4 * ROWS);
    auto a = static_cast<const uint8_t*>(qkv);
    auto b = static_cast<const uint8_t*>(z);
    switch (n) {
        case 2: input_s6<2, ROWS, BYTE_UNROLL><<<grid, 128, 0, s>>>(a, b, x, q, v); break;
        case 3: input_s6<3, ROWS, BYTE_UNROLL><<<grid, 128, 0, s>>>(a, b, x, q, v); break;
        case 4: input_s6<4, ROWS, BYTE_UNROLL><<<grid, 128, 0, s>>>(a, b, x, q, v); break;
    }
}

}  // namespace strata::q4lite::p40_gdn
