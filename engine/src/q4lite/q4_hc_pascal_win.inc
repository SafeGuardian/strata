// Included in q4_hc.cu's anonymous namespace, CUDA only. Packed HC up on sm_61.
// One warp prepares one 128-element half for one token. Store first and second
// float4 vectors in separate runs so each consumer warp reads contiguous data.
__device__ __forceinline__ void hc_win_prepare(const float* t, float4* dst, int half_idx, int lane) {
    const float4 a = reinterpret_cast<const float4*>(t)[half_idx * 32 + lane];
    float v[4] = {siluf_(a.x * 0.25f), siluf_(a.y * 0.25f), siluf_(a.z * 0.25f), siluf_(a.w * 0.25f)};
    dk::fwht128_warp(v, lane);
    const int vec = (half_idx >> 1) * 64 + (lane & 1) * 32 + (half_idx & 1) * 16 + (lane >> 1);
    dst[vec] = make_float4(v[0], v[1], v[2], v[3]);
}

__global__ void __launch_bounds__(64) k_hc_win_prepare(const float* t, float4* dst) {
    hc_win_prepare(t, dst, blockIdx.x * 2 + threadIdx.x / 32, threadIdx.x & 31);
}

// Every warp computes one branch for one or two positions across all NT tokens.
// Keep the baseline lane assignment, FP32 accumulation and branch addition order.
template<int NT, int DPB, bool FUSED>
__global__ void __launch_bounds__(256) k_hc_win_up(const float* __restrict__ t, const float4* __restrict__ cached,
                                                  const int8_t* __restrict__ q, const float* __restrict__ ep,
                                                  const float* __restrict__ hn, float* __restrict__ x) {
    static_assert(NT >= 2 && NT <= 4 && (DPB == 2 || DPB == 4));
    __shared__ float part[NT][DPB][4];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int branch = warp & 3, pos = warp >> 2;
    const int d0 = blockIdx.x * DPB;
    const float4* act = cached;
    if constexpr (FUSED) {
        __shared__ float4 local[NT * 64];
        if (warp < NT * 2) hc_win_prepare(t, local, warp, lane);
        __syncthreads();
        act = local;
    }
    uint2 weights[DPB / 2];
    float scale[DPB / 2];
#pragma unroll
    for (int i = 0; i < DPB / 2; ++i) {
        const int row = branch * 2048 + d0 + pos + 2 * i;
        weights[i] = reinterpret_cast<const uint2*>(q + row * 256)[lane];
        scale[i] = ep[row * 4 + (lane >> 3)];
    }
#pragma unroll
    for (int tk = 0; tk < NT; ++tk) {
        const float4 a = act[tk * 64 + lane], b = act[tk * 64 + lane + 32];
        const float xs[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
        for (int i = 0; i < DPB / 2; ++i) {
            float dot = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t word = j < 4 ? weights[i].x : weights[i].y;
                dot += float(static_cast<int8_t>((word >> (8 * (j & 3))) & 255u)) * xs[j];
            }
            float acc = scale[i] * dot;
#pragma unroll
            for (int off = 16; off; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
            const int d = pos + 2 * i;
            if (lane == 0) part[tk][d][branch] = sigmoidf_(acc) * hn[tk * 8192 + branch * 2048 + d0 + d];
        }
    }
    __syncthreads();
    if (threadIdx.x < NT * DPB) {
        const int tk = threadIdx.x / DPB, d = threadIdx.x % DPB;
        float sum = 0.f;
#pragma unroll
        for (int c = 0; c < 4; ++c) sum += part[tk][d][c];
        x[tk * 2048 + d0 + d] = sum / 4.f;
    }
}

template<int NT>
void hc_win_launch(int mode, const float* t, const int8_t* q, const float* ep, const float* hn,
                   float* rot, float* x, cudaStream_t s) {
    if (mode == 3) {
        k_hc_win_up<NT, 4, true><<<512, 256, 0, s>>>(t, nullptr, q, ep, hn, x);
        return;
    }
    // Down and inject have consumed rot on this stream. Reuse its first NT*256 floats.
    auto* cached = reinterpret_cast<float4*>(rot);
    k_hc_win_prepare<<<NT, 64, 0, s>>>(t, cached);
    if (mode == 1) k_hc_win_up<NT, 2, false><<<1024, 256, 0, s>>>(nullptr, cached, q, ep, hn, x);
    else k_hc_win_up<NT, 4, false><<<512, 256, 0, s>>>(nullptr, cached, q, ep, hn, x);
}

inline bool hc_win_pascal(const float* t, const int8_t* q, const float* ep, const float* hn,
                          int hc, int D, int rank, int n, float* rot, float* x, cudaStream_t s) {
    static const int mode = [] {
        const char* e = std::getenv("STRATA_Q4_PASCAL_HC_WIN");
        return e && e[0] >= '1' && e[0] <= '3' && !e[1] ? e[0] - '0' : 0;
    }();
    if (!mode || !g_win_gemv || g_win_dev < 0 || n < 2 || n > 4 || hc != 4 || D != 2048 || rank != 256 ||
        !q || !ep || (reinterpret_cast<uintptr_t>(q) & 7) ||
        ((reinterpret_cast<uintptr_t>(t) | reinterpret_cast<uintptr_t>(rot)) & 15)) return false;
    static thread_local int device = -1;
    static thread_local bool supported = false;
    static thread_local unsigned logged = 0;
    if (device != g_win_dev) {
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, g_win_dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, g_win_dev) != cudaSuccess) return false;
        supported = major == 6 && minor == 1;
        device = g_win_dev;
        logged = 0;
    }
    if (!supported) return false;
    switch (n) {
        case 2: hc_win_launch<2>(mode, t, q, ep, hn, rot, x, s); break;
        case 3: hc_win_launch<3>(mode, t, q, ep, hn, rot, x, s); break;
        case 4: hc_win_launch<4>(mode, t, q, ep, hn, rot, x, s); break;
    }
    if (!(logged & (1u << n))) {
        logged |= 1u << n;
        std::fprintf(stderr, "p40-hc dispatch n=%d mode=%d device=%d\n", n, mode, device);
    }
    return true;
}
