// Opt-in dense projection experiments for Inkling on Pascal.
// MIT License
#pragma once
#include "ink_kernels.cuh"
#include <cstdlib>
#include <cstring>

namespace strata::ink::pascal_dense {

inline bool enabled(const char* name) {
    const char* value = std::getenv(name);
    return value && std::strcmp(value, "1") == 0;
}

// A half warp owns one row as in k_ink_gemv_multi_bf16<1>. 2304 is
// divisible by 128, so dropping tile boundaries preserves lane order.
// Re-read X through the read-only cache instead of staging it per CTA.
template<bool FP16>
__global__ void __launch_bounds__(128) direct_m1(InkMultiProj mp, const float* __restrict__ X, int K) {
    const int lane = threadIdx.x & 15;
    const int row = blockIdx.x * 8 + (threadIdx.x >> 4);
    const uint8_t* w;
    float* y;
    int n, local;
    if (!ink_resolve_multi_proj(mp, row, w, y, n, local)) return;
    const auto* weights = reinterpret_cast<const uint4*>(w) + (size_t)local * (K / 8);
    const auto* x = reinterpret_cast<const float4*>(X);
    float v = 0.f;
    #pragma unroll 2
    for (int i = lane; i < K / 8; i += 16) {
        const uint4 a = weights[i];
        const float4 b = __ldg(x + 2 * i);
        const float4 c = __ldg(x + 2 * i + 1);
        float2 p, q, r, s;
        if constexpr (FP16) {
            p = __half22float2(*reinterpret_cast<const __half2*>(&a.x));
            q = __half22float2(*reinterpret_cast<const __half2*>(&a.y));
            r = __half22float2(*reinterpret_cast<const __half2*>(&a.z));
            s = __half22float2(*reinterpret_cast<const __half2*>(&a.w));
        } else {
            p = bf16x2_to_f32x2(a.x);
            q = bf16x2_to_f32x2(a.y);
            r = bf16x2_to_f32x2(a.z);
            s = bf16x2_to_f32x2(a.w);
        }
        v = fmaf(p.x, b.x, v); v = fmaf(p.y, b.y, v);
        v = fmaf(q.x, b.z, v); v = fmaf(q.y, b.w, v);
        v = fmaf(r.x, c.x, v); v = fmaf(r.y, c.y, v);
        v = fmaf(s.x, c.z, v); v = fmaf(s.y, c.w, v);
    }
    #pragma unroll
    for (int offset = 8; offset; offset >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    if (!lane) y[local] = v;
}

inline bool tight_tiles() {
    static const bool on = enabled("STRATA_INK_PASCAL_TIGHT_M");
    return on;
}

inline bool try_b16(const InkMultiProj& mp, const float* x, int M, int K, bool fp16, int grid, cudaStream_t st) {
    static const bool direct = enabled("STRATA_INK_PASCAL_DIRECT_B16");
    if (M == 1 && direct && K % 8 == 0) {
        if (fp16) direct_m1<true><<<grid, 128, 0, st>>>(mp, x, K);
        else direct_m1<false><<<grid, 128, 0, st>>>(mp, x, K);
        return true;
    }
    if (!tight_tiles()) return false;
    // Keep the original KT=512 for 2..8 rows.
    if (!fp16 && M == 2) {
        k_ink_gemv_multi_bf16<2, false><<<grid, 128, 0, st>>>(mp, x, M, K);
    } else if (M == 3) {
        if (fp16) k_ink_gemv_multi_bf16<3, true><<<grid, 128, 0, st>>>(mp, x, M, K);
        else k_ink_gemv_multi_bf16<3, false><<<grid, 128, 0, st>>>(mp, x, M, K);
    } else if (!fp16 && M == 5) k_ink_gemv_multi_bf16<5, false><<<grid, 128, 0, st>>>(mp, x, M, K);
    else return false;
    return true;
}

inline bool try_q8(const InkMultiProj& mp, const float* x, int M, int K, int grid,
                   InkQ8_1_G64* buf, size_t capacity, cudaStream_t st) {
    static const bool preq = enabled("STRATA_INK_PASCAL_PREQ_M1");
    if (M == 1 ? !preq : !(tight_tiles() && (M == 2 || M == 3 || M == 5 || M == 6))) return false;
    const int blocks = M * (K / 64);
    if (!buf || K <= 0 || K % 64 || (size_t)blocks > capacity) return false;
    // Same 64-value groups and rounding as inline M1. Trade one extra
    // stream-ordered launch for quantizing each group only once.
    k_ink_quant_q8_1<<<(blocks + 7) / 8, 256, 0, st>>>(x, buf, M, K);
    switch (M) {
        case 1: k_ink_gemv_multi_q8row_preq<1><<<grid, 128, 0, st>>>(mp, buf, M, K); break;
        case 2: k_ink_gemv_multi_q8row_preq<2><<<grid, 128, 0, st>>>(mp, buf, M, K); break;
        case 3: k_ink_gemv_multi_q8row_preq<3><<<grid, 128, 0, st>>>(mp, buf, M, K); break;
        case 5: k_ink_gemv_multi_q8row_preq<5><<<grid, 128, 0, st>>>(mp, buf, M, K); break;
        case 6: k_ink_gemv_multi_q8row_preq<6><<<grid, 128, 0, st>>>(mp, buf, M, K); break;
    }
    return true;
}

} // namespace strata::ink::pascal_dense
