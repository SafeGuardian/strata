// Standalone S_K down row-placement regression test. See docs/inkling-plain-replay.md.
#include "ink_moe_cuda.cuh"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::ink;
static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(2);
    }
}
template<class T> static T* managed(size_t n) {
    T* p = nullptr;
    check(cudaMallocManaged(&p, sizeof(T)*n));
    return p;
}

int main() {
    // One full 16-row tile plus a singleton. Reversing the bin changes
    // which token sees the singleton, while preserving the original pair ID.
    constexpr int N = 17, H = kInkInter/64, D = kInkHidden;
    auto* meta = managed<int>(4 + N);
    meta[0] = N; meta[1] = meta[2] = 0; meta[3] = 1;
    InkMoeTables tb{meta, meta+1, meta+2, meta+3, meta+4, nullptr, nullptr, nullptr};
    auto* ed = managed<InkExpertDev>(1);
    auto* body = managed<uint8_t>((D/2)*9*ink_sb_bytes(FMT_S8_K));
    auto* h = managed<InkQ8_1_G64>(N*H);
    auto* weight = managed<float>(N);
    auto* y = managed<float>(N*D);
    std::vector<InkQ8_1_G64> inputs(N*H);
    std::mt19937 rng(6960);
    for (auto& x : inputs) {
        int sum = 0;
        for (auto& q : x.qs) { q = int(rng()%255)-127; sum += q; }
        x.d = (1 + rng()%127) / 12345.0f;
        x.s = sum*x.d;
    }
    for (int i=0; i<N; ++i) weight[i] = (i+1)/37.0f;
    const dim3 grid(D/64, 1);
    int failures = 0;
    for (int fmt : {FMT_S1_5, FMT_S2_K, FMT_S3_K, FMT_S4_K, FMT_S5_K, FMT_S6_K, FMT_S8_K}) {
        *ed = {};
        ed->dn_code = fmt;
        const int stride = ink_sb_bytes(fmt);
        for (int i=0; i<(D/2)*9; ++i) {
            uint8_t* b = body + i*stride;
            b[0] = rng()%256; b[1] = 0x24; // finite, nonzero half scale
            for (int j=2; j<stride; ++j) b[j] = rng()%243;
        }
        std::vector<float> ref;
        for (unsigned mask : {0u, 1u << fmt}) for (int rev : {0, 1}) {
            for (int m=0; m<N; ++m) {
                const int pid = rev ? N-1-m : m;
                tb.pairs[m] = pid;
                std::memcpy(h+m*H, inputs.data()+pid*H, H*sizeof(*h));
            }
            // Use an independent mode-1 reference for mode 2, including
            // the first tile. A consistent but changed rounding must fail.
            if (ref.empty() && ink_sk_dn_exact_rows() == 2) {
                check(cudaMemset(y, 0xff, N*D*sizeof(float)));
                launch_ink_moe_dn_sk_mask_impl<1, 1>(grid, nullptr, 0, body, ed, tb, h, weight, y);
                check(cudaGetLastError());
                check(cudaDeviceSynchronize());
                ref.assign(y, y+N*D);
            }
            for (int tile : {1, 4, 16}) {
                check(cudaMemset(y, 0xff, N*D*sizeof(float)));
                if (tile == 1) launch_ink_moe_dn_sk_mask<1>(grid, nullptr, mask, body, ed, tb, h, weight, y);
                if (tile == 4) launch_ink_moe_dn_sk_mask<4>(grid, nullptr, mask, body, ed, tb, h, weight, y);
                if (tile == 16) launch_ink_moe_dn_sk_mask<16>(grid, nullptr, mask, body, ed, tb, h, weight, y);
                check(cudaGetLastError());
                check(cudaDeviceSynchronize());
                if (ref.empty()) ref.assign(y, y+N*D);
                int diff = 0, nonzero = 0;
                for (int j=0; j<N*D; ++j) {
                    if (!std::isfinite(y[j])) return 2;
                    nonzero += y[j] != 0;
                    diff += std::memcmp(&ref[j], &y[j], sizeof(float)) != 0;
                }
                if (!nonzero) return 2;
                if (diff) {
                    ++failures;
                    std::printf("fmt=%d mask=%u reverse=%d tile=%d different=%d\n",fmt,mask,rev,tile,diff);
                }
            }
        }
    }
    std::printf("exact=%d differing cases=%d/84\n",int(ink_sk_dn_exact_rows()),failures);
    for (void* p : std::vector<void*>{meta,ed,body,h,weight,y}) check(cudaFree(p));
    return failures ? 1 : 0;
}
