#pragma once
// Included from ink_moe_cuda.cuh in the Pascal FP32 build.
// Only the two SF4/MX8 projections are replaced. Keep the existing binning,
// router, pair reduction and S_K dispatch. Rows is local to one expert.
enum InkVerifyMode : unsigned {
    IV_PREFETCH = 1, IV_SF_PIPE = 2, IV_MX_PIPE = 4,
    IV_SF_FAST = 8, IV_MX_FAST = 16
};

// The E2M1 magnitude LUT holds twice the value. One ULP at 2^22
// is 0.5. Insert the sign last to preserve negative zero.
__device__ __forceinline__ void iv_sf_four(unsigned n, float2& a, float2& b) {
    const unsigned lut = __byte_perm(0x03020100u, 0x0c080604u, n & 0x7777u);
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float mag = __uint_as_float(__byte_perm(lut, 0x4a800000u, 0x7650u + j)) - 4194304.f;
        v[j] = __uint_as_float(__float_as_uint(mag) | (((n >> (4*j)) & 8u) << 28));
    }
    a = make_float2(v[0], v[1]);
    b = make_float2(v[2], v[3]);
}

// E4M3FN normals use a single bias add. Construct subnormals at
// 2^14 (ULP = 1/512) to avoid an integer-to-float conversion.
__device__ __forceinline__ float iv_mx(unsigned c) {
    const unsigned mag = c & 127u;
    const unsigned sign = (c & 128u) << 24;
    const float sub = __uint_as_float(0x46800000u | mag) - 16384.f;
    const unsigned bits = mag < 8 ? __float_as_uint(sub) : ((mag + 960u) << 20);
    return __uint_as_float(mag == 127 ? 0u : (sign | bits));
}

template<bool SF>
__device__ __forceinline__ void iv_unpack(uint4 v, int part, bool fast, float2 (&w)[8]) {
    if constexpr (SF) {
        const unsigned a = part ? v.z : v.x, b = part ? v.w : v.y;
        if (!fast) { sf4_decode16_h2<false>(a, b, w); return; }
        iv_sf_four(a, w[0], w[1]);
        iv_sf_four(a >> 16, w[2], w[3]);
        iv_sf_four(b, w[4], w[5]);
        iv_sf_four(b >> 16, w[6], w[7]);
    } else {
        if (!fast) { mx8_decode16_h2(v, w); return; }
        const unsigned words[] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned p = words[j/2] >> (16*(j&1));
            w[j] = make_float2(iv_mx(p), iv_mx(p >> 8));
        }
    }
}

// The CTA reads one expert's count on every replay. The binning tile size
// and global draft width do not determine the projection loop bound.
constexpr int IV_AUTO = -1;
__device__ __forceinline__ int iv_bucket(int live) {
    return live <= 1 ? 1 : live <= 2 ? 2 : live <= 4 ? 4 : 8;
}

template<bool SF, int K, int Limit, int Rows>
__device__ __forceinline__ void iv_project(
    const uint8_t* data, const uint8_t* scales, int feat, int lane, int live,
    const __half2 (&tile)[Rows][K/2], unsigned mode, float (&a)[Rows], float (&b)[Rows]) {
    static_assert(Limit <= Rows);
    constexpr int vec = SF ? K/32 : K/16;
    constexpr int stride = SF ? K/16 : K/32;
    const auto* p = reinterpret_cast<const uint4*>(data) + 2*feat*vec;
    const auto* s = scales + 2*feat*stride;
    const bool pipe = mode & (SF ? IV_SF_PIPE : IV_MX_PIPE);
    const bool fast = mode & (SF ? IV_SF_FAST : IV_MX_FAST);
    uint4 next0{}, next1{};
    if (pipe) { next0 = p[lane]; next1 = p[vec + lane]; }
#pragma unroll 1
    for (int i = lane; i < vec; i += 8) {
        const uint4 v0 = pipe ? next0 : p[i];
        const uint4 v1 = pipe ? next1 : p[vec+i];
        if (pipe && i + 8 < vec) {
            next0 = p[i+8];
            next1 = p[vec+i+8];
        }
        float2 s0{}, s1{};
        if constexpr (SF) {
            s0 = e4m3x2_to_f32x2(reinterpret_cast<const uint16_t*>(s)[i]);
            s1 = e4m3x2_to_f32x2(reinterpret_cast<const uint16_t*>(s+stride)[i]);
        } else {
            s0.x = ue8m0_to_f32(s[i/2]);
            s1.x = ue8m0_to_f32(s[stride+i/2]);
        }
#pragma unroll
        for (int part = 0; part < (SF ? 2 : 1); ++part) {
            float2 w0[8], w1[8];
            iv_unpack<SF>(v0, part, fast, w0);
            iv_unpack<SF>(v1, part, fast, w1);
#pragma unroll
            for (int r = 0; r < Limit; ++r) {
                if (r >= live) continue;
                // Share activation conversions across both outputs. Retain
                // the two-accumulator dot16 reduction order for each.
                const auto* x = tile[r] + 8*(SF ? 2*i+part : i);
                float ax=0, ay=0, bx=0, by=0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 lo = __half22float2(x[j]), hi = __half22float2(x[j+4]);
                    ax = fmaf(w0[j].x,lo.x,fmaf(w0[j+4].x,hi.x,ax));
                    ay = fmaf(w0[j].y,lo.y,fmaf(w0[j+4].y,hi.y,ay));
                    bx = fmaf(w1[j].x,lo.x,fmaf(w1[j+4].x,hi.x,bx));
                    by = fmaf(w1[j].y,lo.y,fmaf(w1[j+4].y,hi.y,by));
                }
                a[r] = fmaf(ax+ay, part ? s0.y : s0.x, a[r]);
                b[r] = fmaf(bx+by, part ? s1.y : s1.x, b[r]);
            }
        }
    }
}

// Specialize outside the weight loop. Keep the two most common cases
// constant-sized, including the live count, so they have no tail predicates.
template<bool SF, int K, int Config, int Rows>
__device__ __forceinline__ void iv_dispatch(
    const uint8_t* data, const uint8_t* scales, int feat, int lane, int live,
    const __half2 (&tile)[Rows][K/2], unsigned mode, float (&a)[Rows], float (&b)[Rows]) {
    if constexpr (Config == IV_AUTO) {
        static_assert(Rows == 8);
        switch (iv_bucket(live)) {
            case 1: iv_project<SF,K,1>(data, scales, feat, lane, 1, tile, mode, a, b); break;
            case 2: iv_project<SF,K,2>(data, scales, feat, lane, 2, tile, mode, a, b); break;
            case 4: iv_project<SF,K,4>(data, scales, feat, lane, live, tile, mode, a, b); break;
            default: iv_project<SF,K,8>(data, scales, feat, lane, live, tile, mode, a, b); break;
        }
    } else {
        static_assert(Config == Rows);
        iv_project<SF,K,Rows>(data, scales, feat, lane, live, tile, mode, a, b);
    }
}

template<int Config, bool Down>
__global__ void __launch_bounds__(128) k_ink_pascal_verify_moe(
    const uint8_t* base, const InkExpertDev* experts, InkMoeTables tb,
    const float* x, const float* weights, float* dst, unsigned mode) {
    INK_PDL_WAIT();
    // A single launch retains the worst-case shared allocation even for r1.
    constexpr int Rows = Config == IV_AUTO ? 8 : Config;
    constexpr int K = Down ? kInkInter : kInkHidden;
    static_assert(kInkHidden == 2*kInkInter && kInkInter % 16 == 0);
    const int ai = blockIdx.y;
    if (ai >= *tb.nact) return;
    const int e = tb.active[ai], start = tb.off[e], total = tb.cnt[e];
    const InkExpertDev ed = experts[e];
    const auto fmt = Down ? ed.dn_code : ed.gu_code;
    if (ed.tier > 1 || (fmt != FMT_SF4 && fmt != FMT_MX8)) return;
    const bool sf = fmt == FMT_SF4;
    const int tid = threadIdx.x, lane = tid & 7, feat = blockIdx.x*16 + (tid >> 3);
    const auto* body = base + ed.body_off;
    const auto* data = body + (Down ? ed.dn_off : (sf ? 16 : 0));
    const int bytes = sf ? K/2 : K;
    const auto* scales = data + size_t(kInkHidden)*bytes;
    if ((mode & IV_PREFETCH) && lane < 2) {
        const auto* row = data + (2*feat + lane)*bytes;
        asm volatile("prefetch.global.L2 [%0];" :: "l"(row));
    }
    float outer = 1.f;
    if (sf) {
        const float2 h = *reinterpret_cast<const float2*>(body + (Down ? 8 : 0));
        outer = h.x / h.y;
    }
    __shared__ __align__(16) __half2 tile[Rows][K/2];
    for (int off = 0; off < total; off += Rows) {
        const int live = min(Rows, total-off);
        for (int r = 0; r < live; ++r) {
            const int idx = start + off + r;
            const auto* src = reinterpret_cast<const float2*>(x + size_t(Down ? idx : tb.tok_idx[idx])*K);
            for (int i = tid; i < K/2; i += 128) {
                const float2 f = src[i];
                tile[r][i] = __floats2half2_rn(fminf(fmaxf(f.x,-65504.f),65504.f),
                                               fminf(fmaxf(f.y,-65504.f),65504.f));
            }
        }
        __syncthreads();
        float a[Rows]{}, b[Rows]{};
        if (sf) iv_dispatch<true,K,Config>(data, scales, feat, lane, live, tile, mode, a, b);
        else iv_dispatch<false,K,Config>(data, scales, feat, lane, live, tile, mode, a, b);
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            if (r >= live) continue;
            float u = a[r]*outer, v = b[r]*outer;
#pragma unroll
            for (int d = 4; d; d >>= 1) {
                u += __shfl_xor_sync(0xffffffffu, u, d);
                v += __shfl_xor_sync(0xffffffffu, v, d);
            }
            if (!lane) {
                const int idx = start + off + r;
                if constexpr (Down) {
                    const int pid = tb.pairs[idx];
                    const size_t j = size_t(pid)*kInkHidden + 2*feat;
                    dst[j] = u*weights[pid];
                    dst[j+1] = v*weights[pid];
                } else {
                    dst[size_t(idx)*kInkInter + feat] = situ_f32(u,v);
                }
            }
        }
        if (off + Rows < total) __syncthreads();
    }
}

template<int Rows>
inline void launch_iv_pair(dim3 grid, cudaStream_t st, const uint8_t* base,
                           const InkExpertDev* experts, InkMoeWorkspace& ws, const float* x,
                           unsigned mode) {
    k_ink_pascal_verify_moe<Rows,false><<<grid,128,0,st>>>(
        base, experts, ws.tb, x, nullptr, ws.h_f32, mode);
    ink_moe_mark(2);
    k_ink_pascal_verify_moe<Rows,true><<<grid,128,0,st>>>(
        base, experts, ws.tb, ws.h_f32, ws.topk_w, ws.y_pair, mode);
    ink_moe_mark(3);
}

inline int iv_rows() {
    const char* p = std::getenv("STRATA_INK_PASCAL_VERIFY_TILE_ROWS");
    if (!p || !*p || (p[0] == '0' && !p[1])) return 0;
    if (p[0]=='a' && p[1]=='u' && p[2]=='t' && p[3]=='o' && !p[4]) return IV_AUTO;
    if (!p[1] && (*p == '1' || *p == '2' || *p == '4' || *p == '8')) return *p - '0';
    std::fprintf(stderr, "[InkCUDA] invalid VERIFY_TILE_ROWS, keeping stock dispatch\n");
    return 0;
}
