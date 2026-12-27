// Opt-in dense projection experiments for Inkling on Pascal.
// MIT License
#pragma once
#include "ink_kernels.cuh"
#include <cstdlib>
#include <cstdio>
#include <cstring>

namespace strata::ink::pascal_dense {

inline bool enabled(const char* name) {
    const char* value = std::getenv(name);
    return value && std::strcmp(value, "1") == 0;
}

__global__ void __launch_bounds__(1024) head_reduce(const float* __restrict__ logits, int V, int32_t* __restrict__ out) {
    __shared__ float sv[32];
    __shared__ int32_t si[32];
    const float* lg = logits + (size_t)blockIdx.x * V;
    float bv = -3.0e38f;
    int32_t bi = 0;
    for (int i = threadIdx.x; i < V; i += 1024) {
        float v = lg[i];
        if (v > bv) { bv = v; bi = i; }
    }
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if ((threadIdx.x & 31) == 0) { sv[threadIdx.x >> 5] = bv; si[threadIdx.x >> 5] = bi; }
    __syncthreads();
    if (threadIdx.x < 32) {
        bv = sv[threadIdx.x];
        bi = si[threadIdx.x];
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float v = __shfl_xor_sync(0xffffffffu, bv, o);
            const int i = __shfl_xor_sync(0xffffffffu, bi, o);
            if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
        }
        if (!threadIdx.x) out[blockIdx.x] = bi;
    }
}

// Preserve the 256-thread RMS reduction and Q8_1 group ordering.
// Sink and ShortConv still consume the unquantized normalized tensor.
__global__ void __launch_bounds__(256) norm_q8(const float* x, const float* w,
        float* out_f32, InkQ8_1_G64* packed) {
    constexpr int D = kInkHidden;
    const int m = blockIdx.x;
    __shared__ float4 row[D/4];
    const int tid = threadIdx.x;
    const int D4 = D >> 2;
    __shared__ float sh[32];
    const float4* xp4 = reinterpret_cast<const float4*>(x + (size_t)m * D);
    float ss = 0.0f;
    for (int i = tid; i < D4; i += 256) {
        const float4 v = xp4[i];
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    ss = block_sum(ss, sh);
    const float inv = rsqrtf(ss / (float)D + kInkRmsEps);
    float4* df4 = out_f32 ? reinterpret_cast<float4*>(out_f32 + (size_t)m * D) : nullptr;
    const float4* w4 = w ? reinterpret_cast<const float4*>(w) : nullptr;
    for (int i = tid; i < D4; i += 256) {
        const float4 v = xp4[i];
        const float4 wv = w4 ? w4[i] : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        row[i] = df4[i] = make_float4(v.x*inv*wv.x, v.y*inv*wv.y, v.z*inv*wv.z, v.w*inv*wv.w);
    }
    __syncthreads();
    const int lane = tid & 31;
    for (int g = tid >> 5; g < D/64; g += 8) {
        const int w = m * (D/64) + g;
        const float* xb = reinterpret_cast<const float*>(row) + g * 64;
        const float v0 = xb[2 * lane];
        const float v1 = xb[2 * lane + 1];
        float am = warp_max(fmaxf(fabsf(v0), fabsf(v1)));
        const float d = am * (1.0f / 127.0f);
        const float qinv = d > 0.0f ? (127.0f / am) : 0.0f;
        int q0 = max(-127, min(127, __float2int_rn(v0 * qinv)));
        int q1 = max(-127, min(127, __float2int_rn(v1 * qinv)));
        int s = q0 + q1;
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, o);
        InkQ8_1_G64& dst = packed[w];
        dst.qs[2 * lane]     = (int8_t)q0;
        dst.qs[2 * lane + 1] = (int8_t)q1;
        if (lane == 0) {
            dst.d = d;
            dst.s = d * (float)s;
        }
    }
}

// A half warp owns one row as in k_ink_gemv_multi_bf16<1>. 2304 is
// divisible by 128, so dropping tile boundaries preserves lane order.
// Re-read X through the read-only cache instead of staging it per CTA.
template<bool FP16, bool Pipe = false, bool Loader = false>
__global__ void __launch_bounds__(Loader ? 160 : 128) direct_m1(InkMultiProj mp, const float* __restrict__ X, int K) {
    // A fifth warp owns activation loads. All threads reach the barrier
    // before out-of-range projection rows can exit.
    __shared__ float4 tile[Loader ? 3072 / 4 : 1];
    if constexpr (Loader) {
        if (threadIdx.x >= 128)
            for (int j = threadIdx.x - 128; j < K / 4; j += 32)
                tile[j] = reinterpret_cast<const float4*>(X)[j];
        __syncthreads();
        if (threadIdx.x >= 128) return;
    }
    const int lane = threadIdx.x & 15;
    const int row = blockIdx.x * 8 + (threadIdx.x >> 4);
    const uint8_t* w;
    float* y;
    int n, local;
    if (!ink_resolve_multi_proj(mp, row, w, y, n, local)) return;
    const auto* weights = reinterpret_cast<const uint4*>(w) + (size_t)local * (K / 8);
    const auto* x = reinterpret_cast<const float4*>(X);
    float v = 0.f;
    uint4 ahead{};
    if constexpr (Pipe) if (lane < K / 8) ahead = weights[lane];
    #pragma unroll 2
    for (int i = lane; i < K / 8; i += 16) {
        const uint4 a = Pipe ? ahead : weights[i];
        if constexpr (Pipe) if (i + 16 < K / 8) ahead = weights[i + 16];
        const float4 b = Loader ? tile[2*i] : __ldg(x + 2 * i);
        const float4 c = Loader ? tile[2*i+1] : __ldg(x + 2 * i + 1);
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

// Exact-width small batches on sm_61. One half warp per output row.
// Both tile widths divide K=2304 and K=3072. Each lane keeps its original
// sequence of products, including across tile boundaries.
template<int Rows>
__device__ __forceinline__ void store_rows(float (&acc)[Rows], float* y,
                                          int n, int row, float scale) {
    // All lanes participate even if the last half warp has no output.
    #pragma unroll
    for (int m = 0; m < Rows; ++m) {
        float v = acc[m];
        #pragma unroll
        for (int d = 8; d; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
        if (y && !(threadIdx.x & 15)) y[m * n + row] = v * scale;
    }
}

template<int Rows>
__global__ void __launch_bounds__(128) verify_b16(InkMultiProj mp, const float* __restrict__ x, int K) {
    INK_PDL_WAIT();
    const int tid = threadIdx.x, lane = tid & 15;
    const uint8_t* w;
    float* y;
    int n, row;
    const bool valid = ink_resolve_multi_proj(mp, blockIdx.x * 8 + tid / 16, w, y, n, row);
    const auto* weights = valid ? reinterpret_cast<const uint4*>(w) + (size_t)row * (K / 8) : nullptr;
    float acc[Rows] = {};
    // 64 threads load a full 256-column slice. Store the two float4
    // halves separately so successive lanes read adjacent vectors.
    __shared__ float4 tile[Rows][2][2][16];
    for (int k = 0; k < K; k += 256) {
        const int i = tid & 63;
        #pragma unroll
        for (int m = tid >> 6; m < Rows; m += 2) {
            const auto* src = reinterpret_cast<const float4*>(x + m * K + k);
            tile[m][i >> 5][i & 1][(i >> 1) & 15] = src[i];
        }
        __syncthreads();
        if (valid) {
            #pragma unroll 1
            for (int j = 0; j < 2; ++j) {
                const uint4 a = weights[k / 8 + 16 * j + lane];
                const float2 p = bf16x2_to_f32x2(a.x), q = bf16x2_to_f32x2(a.y);
                const float2 r = bf16x2_to_f32x2(a.z), s = bf16x2_to_f32x2(a.w);
                #pragma unroll
                for (int m = 0; m < Rows; ++m) {
                    const float4 b = tile[m][j][0][lane], c = tile[m][j][1][lane];
                    acc[m] = fmaf(p.x, b.x, acc[m]); acc[m] = fmaf(p.y, b.y, acc[m]);
                    acc[m] = fmaf(q.x, b.z, acc[m]); acc[m] = fmaf(q.y, b.w, acc[m]);
                    acc[m] = fmaf(r.x, c.x, acc[m]); acc[m] = fmaf(r.y, c.y, acc[m]);
                    acc[m] = fmaf(s.x, c.z, acc[m]); acc[m] = fmaf(s.y, c.w, acc[m]);
                }
            }
        }
        if (k + 256 < K) __syncthreads();
    }
    store_rows(acc, y, n, row, 1.f);
}

template<int Rows>
__global__ void __launch_bounds__(128) verify_q8(InkMultiProj mp,
                                                 const InkQ8_1_G64* __restrict__ x, int K) {
    const int tid = threadIdx.x, lane = tid & 15;
    const uint8_t* w;
    float* y;
    int n, row;
    const bool valid = ink_resolve_multi_proj(mp, blockIdx.x * 8 + tid / 16, w, y, n, row);
    const float scale = valid ? reinterpret_cast<const float*>(w)[row] : 0.f;
    const auto* weights = valid ? reinterpret_cast<const uint4*>(w + n * 4) + (size_t)row * (K / 16) : nullptr;
    const int groups = K / 64;
    float acc[Rows] = {};
    // 12 groups = 3 dot products per lane. Two activation rows per CTA load.
    __shared__ InkQ8_1_G64 tile[Rows][12];
    for (int g = 0; g < groups; g += 12) {
        const int i = tid & 63;
        #pragma unroll
        for (int m = tid >> 6; m < Rows; m += 2) {
            if (i < 60) reinterpret_cast<uint4*>(tile[m])[i] =
                reinterpret_cast<const uint4*>(x + m * groups + g)[i];
        }
        __syncthreads();
        if (valid) {
            #pragma unroll 1
            for (int j = 0; j < 3; ++j) {
                const uint4 a = weights[4 * g + 16 * j + lane];
                #pragma unroll
                for (int m = 0; m < Rows; ++m) {
                    const auto& group = tile[m][4 * j + lane / 4];
                    const uint4 b = reinterpret_cast<const uint4*>(group.qs)[lane & 3];
                    int dot = dp4a_i8(a.x, b.x, 0);
                    dot = dp4a_i8(a.y, b.y, dot);
                    dot = dp4a_i8(a.z, b.z, dot);
                    dot = dp4a_i8(a.w, b.w, dot);
                    acc[m] = fmaf((float)dot, group.d, acc[m]);
                }
            }
        }
        if (g + 12 < groups) __syncthreads();
    }
    store_rows(acc, y, n, row, scale);
}

inline bool verify_shape(int M, int K) {
    return M >= 4 && M <= 8 && (K == 2304 || K == 3072);
}

inline bool tight_tiles() {
    static const bool on = enabled("STRATA_INK_PASCAL_TIGHT_M");
    return on;
}

inline bool try_b16(const InkMultiProj& mp, const float* x, int M, int K, bool fp16, int grid, cudaStream_t st) {
    static const bool direct = enabled("STRATA_INK_PASCAL_DIRECT_B16");
    static const bool pipe = enabled("STRATA_INK_PASCAL_QKV_PIPE");
    static const bool loader = enabled("STRATA_INK_PASCAL_WARP_SPECIALIZE");
    if (M == 1 && (pipe || loader) && (K == 2304 || K == 3072)) {
        static const int seen = std::fprintf(stderr,
            "[InkCUDA] lab dispatch QKV_PIPE=%d WARP_SPECIALIZE=%d\n", int(pipe), int(loader));
        (void)seen;
        if (loader && pipe) {
            if (fp16) direct_m1<true,true,true><<<grid,160,0,st>>>(mp,x,K);
            else direct_m1<false,true,true><<<grid,160,0,st>>>(mp,x,K);
        } else if (loader) {
            if (fp16) direct_m1<true,false,true><<<grid,160,0,st>>>(mp,x,K);
            else direct_m1<false,false,true><<<grid,160,0,st>>>(mp,x,K);
        } else {
            if (fp16) direct_m1<true,true><<<grid,128,0,st>>>(mp,x,K);
            else direct_m1<false,true><<<grid,128,0,st>>>(mp,x,K);
        }
        return true;
    }
    if (M == 1 && direct && K % 8 == 0) {
        if (fp16) direct_m1<true><<<grid, 128, 0, st>>>(mp, x, K);
        else direct_m1<false><<<grid, 128, 0, st>>>(mp, x, K);
        return true;
    }
    static const bool tiled = enabled("STRATA_INK_PASCAL_VERIFY_B16");
    if (tiled && !fp16 && verify_shape(M, K)) {
        switch (M) {
            case 4: verify_b16<4><<<grid, 128, 0, st>>>(mp, x, K); break;
            case 5: verify_b16<5><<<grid, 128, 0, st>>>(mp, x, K); break;
            case 6: verify_b16<6><<<grid, 128, 0, st>>>(mp, x, K); break;
            case 7: verify_b16<7><<<grid, 128, 0, st>>>(mp, x, K); break;
            case 8: verify_b16<8><<<grid, 128, 0, st>>>(mp, x, K); break;
        }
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
                   InkQ8_1_G64* buf, size_t capacity, cudaStream_t st, bool ready = false) {
    static const bool preq = enabled("STRATA_INK_PASCAL_PREQ_M1");
    static const bool tiled = enabled("STRATA_INK_PASCAL_VERIFY_Q8");
    const bool verify = tiled && verify_shape(M, K);
    if (!ready && !verify && (M == 1 ? !preq : !(tight_tiles() && (M == 2 || M == 3 || M == 5 || M == 6)))) return false;
    const int blocks = M * (K / 64);
    if (!buf || K <= 0 || K % 64 || (size_t)blocks > capacity) return false;
    // Same 64-value groups and rounding as inline M1. Trade one extra
    // stream-ordered launch for quantizing each group only once.
    if (!ready) k_ink_quant_q8_1<<<(blocks + 7) / 8, 256, 0, st>>>(x, buf, M, K);
    if (verify) {
        switch (M) {
            case 4: verify_q8<4><<<grid, 128, 0, st>>>(mp, buf, K); break;
            case 5: verify_q8<5><<<grid, 128, 0, st>>>(mp, buf, K); break;
            case 6: verify_q8<6><<<grid, 128, 0, st>>>(mp, buf, K); break;
            case 7: verify_q8<7><<<grid, 128, 0, st>>>(mp, buf, K); break;
            case 8: verify_q8<8><<<grid, 128, 0, st>>>(mp, buf, K); break;
        }
        return true;
    }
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
