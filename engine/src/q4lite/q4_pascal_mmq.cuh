// Included by q4_moe.cu after the native q4lite codecs. Same grouped-route
// contract as k_grouped<Q8>. S_K superblocks are NOT GGUF Q*_K blocks.
// 128 threads own 32 output features x 16 routed entries. One warp
// accumulates four entries, with a different output feature in each lane.
// Reuse each unpacked weight across all 16 entries, and stage each activation
// once per 32 features. No global dequantized matrix or new workspace.
static_assert(kGNT == 16 && sizeof(Q8Blk) == 72, "Pascal tile ABI");

template<bool DN>
__global__ void __launch_bounds__(128) k_pascal_mmq(
    const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slabs,
    const int* perm, const int* tile_e, const int* tile_j, const int* exp_start,
    const int* exp_cnt, const int* ntiles, int top_k, int rows, int K, int I,
    const Q8Blk* act, float* out, const uint32_t* e8p) {
    const int tile = blockIdx.y;
    if (tile >= *ntiles) return;
    const int e = tile_e[tile], skip = tile_j[tile] * kGNT;
    const int count = min(kGNT, exp_cnt[e] - skip);
    if (count <= 0) return;
    const int id = layer_base + e;
    const ExpertDesc d = desc[id];
    const uint8_t* slab = slabs ? slabs[id] : sec4 + d.off;
    if (!slab) return;
    const uint8_t* weights = slab + (DN ? d.dn_off : 2 * I);
    const int code = DN ? d.dn_code : d.gu_code;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int row = blockIdx.x * 32 + lane;
    const int nsb = K / 256;
    __shared__ uint32_t lut[512];
    __shared__ int pair[kGNT];
    __shared__ int w[32][65]; // odd pitch for conflict-free column reads
    __shared__ float scale[4][32];
    __shared__ Q8Blk x[kGNT][4];
    if (tid < count) pair[tid] = perm[exp_start[e] + skip + tid];
    __syncthreads();

    float acc[4] = {};
    if (!code_supported(code)) return;
    if (code == 1) fill_tab<1, 0>(lut, e8p, tid, 128);
    if (code == 7) fill_tab<7, 0>(lut, e8p, tid, 128);
    const float offset = sk_half(code);
    for (int sb = 0; sb < nsb; ++sb) {
        dispatch_code(code, [&](auto tag) {
            constexpr int C = decltype(tag)::value;
            // Eight weight rows per warp. Pad the last row tile
            // by duplicating its last valid feature, never by overreading.
#pragma unroll
            for (int r = warp; r < 32; r += 4) {
                const int src = min(int(blockIdx.x) * 32 + r, rows - 1);
                const uint8_t* b = weights + (size_t(src) * nsb + sb) * sb_bytes(C);
                uint32_t lo, hi;
                unpack8<C, 0>(b, lane, lut, lo, hi);
                w[r][2 * lane] = int(lo);
                w[r][2 * lane + 1] = int(hi);
                if (lane < 4) scale[lane][r] = __half2float(__ushort_as_half((unsigned short)ld16(b))) * div255(b[2 + lane]);
            }
        });
        // One Q8Blk per 16 lanes. Signed activations, d and d*sum(q).
        for (int a = tid >> 4; a < count * 4; a += 8) {
            const int p = pair[a / 4], j = lane & 15;
            const Q8Blk& src = act[size_t(DN ? p : p / top_k) * (K / 64) + sb * 4 + a % 4];
            Q8Blk& dst = x[a / 4][a % 4];
            reinterpret_cast<int*>(dst.qs)[j] = reinterpret_cast<const int*>(src.qs)[j];
            if (!j) { dst.d = src.d; dst.s = src.s; }
        }
        __syncthreads();
#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            int sums[4] = {};
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                const int weight = w[lane][16 * g + k];
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const int a = 4 * warp + t;
                    if (a < count)
                        sums[t] = q4_dp4a(weight, reinterpret_cast<const int*>(x[a][g].qs)[k], sums[t]);
                }
            }
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int a = 4 * warp + t;
                if (a < count) {
                    const Q8Blk& xb = x[a][g];
                    // One offset correction per 64 codes (row_dot uses
                    // eight partial corrections). FP addition order differs.
                    const float dot = fmaf(xb.d, float(sums[t]), -offset * xb.s);
                    acc[t] = fmaf(scale[g][lane], dot, acc[t]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int a = 4 * warp + t;
        if (row < rows && a < count) out[size_t(pair[a]) * rows + row] = acc[t];
    }
}
