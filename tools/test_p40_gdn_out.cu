// Standalone parity and timing for the combined FWHT + GDN output projection.
// Build with the production Ling and packed S8 kernels. No checkpoint needed.
#include "q4_gdn_pascal_out.cuh"
#include "q4_gemv.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::q4lite;
#define CHECK(expr) do { cudaError_t e = (expr); if (e != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #expr, cudaGetErrorString(e)); std::exit(1); } } while (0)

template<class T> T* device(size_t count) {
    T* p = nullptr;
    CHECK(cudaMalloc(&p, count * sizeof(T)));
    return p;
}

int main() {
    constexpr int D = 2048, V = 4096, repeats = 60, passes = 9;
    // gemv_s8_split caches this switch on its first call.
    setenv("STRATA_Q4_D_DP4A", "0", 1);
    cudaStream_t stream;
    CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    std::mt19937 rng(61);
    std::vector<int8_t> weights(D * V);
    std::vector<float> scales(D * (V/64)), inputs(4 * V);
    for (auto& w : weights) w = int(rng() % 256) - 128;
    for (auto& e : scales) e = float(rng() % 1024) / 65535.f;
    auto q = device<int8_t>(weights.size());
    auto ep = device<float>(scales.size());
    auto x = device<float>(inputs.size());
    auto tmp = device<float>(4 * V);
    auto y = device<float>(4 * D);
    CHECK(cudaMemcpy(q, weights.data(), weights.size(), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(ep, scales.data(), scales.size()*4, cudaMemcpyHostToDevice));
    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));

    for (int n : {2,3,4}) {
        cudaGraphExec_t exec[3] = {};
        auto run = [&](int mode) {
            if (!mode) {
                strata::ling32::gpu::fwht128(x, tmp, n, V, stream);
                gpu::gemv_s8_split(q, ep, D, V, tmp, n, y, D, stream);
            } else {
                p40_gdn::transform_out(x, tmp, n, stream);
                if (mode == 1) p40_gdn::project_out<1>(q, ep, tmp, y, n, stream);
                else p40_gdn::project_out<2>(q, ep, tmp, y, n, stream);
            }
        };
        for (int mode = 0; mode < 3; ++mode) {
            cudaGraph_t graph;
            CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            run(mode);
            CHECK(cudaStreamEndCapture(stream, &graph));
            CHECK(cudaGraphInstantiate(&exec[mode], graph, nullptr, nullptr, 0));
            CHECK(cudaGraphDestroy(graph));
        }
        // Reuse captured addresses with two distinct inputs, including the last head.
        std::vector<float> ref(n*D), result(n*D);
        for (int trial = 0; trial < 2; ++trial) {
            for (auto& v : inputs) v = trial ? (int(rng()%2049)-1024)/1031.f : 0.f;
            if (!trial) for (int i = 0; i < n*V; i += 128) inputs[i+(i/128*17)%128] = 1.f;
            CHECK(cudaMemcpy(x, inputs.data(), n*V*4, cudaMemcpyHostToDevice));
            for (int mode = 0; mode < 3; ++mode) {
                CHECK(cudaMemsetAsync(y, 0xff, n*D*4, stream));
                CHECK(cudaGraphLaunch(exec[mode], stream));
                CHECK(cudaStreamSynchronize(stream));
                CHECK(cudaMemcpy(result.data(), y, n*D*4, cudaMemcpyDeviceToHost));
                if (!mode) ref = result;
                for (int i = 0; i < n*D; ++i) {
                    if (!std::isfinite(result[i]) || std::memcmp(&result[i], &ref[i], 4)) {
                        std::fprintf(stderr, "mismatch N=%d trial=%d OUT=%d i=%d %a vs %a\n",
                                     n, trial, mode, i, result[i], ref[i]);
                        return 1;
                    }
                }
            }
        }
        std::array<float, passes> us[3];
        for (int p = -1; p < passes; ++p) {
            for (int j = 0; j < 3; ++j) {
                const int mode = (j+p+3)%3;
                CHECK(cudaEventRecord(start, stream));
                for (int i = 0; i < repeats; ++i) CHECK(cudaGraphLaunch(exec[mode], stream));
                CHECK(cudaEventRecord(stop, stream));
                CHECK(cudaEventSynchronize(stop));
                float ms = 0;
                CHECK(cudaEventElapsedTime(&ms, start, stop));
                if (p >= 0) us[mode][p] = ms * 1000 / repeats;
            }
        }
        for (int mode = 0; mode < 3; ++mode) {
            std::sort(us[mode].begin(), us[mode].end());
            CHECK(cudaGraphExecDestroy(exec[mode]));
        }
        std::printf("N=%d IDENTICAL median FWHT+out us: base=%.3f out1=%.3f out2=%.3f\n",
                    n, us[0][passes/2], us[1][passes/2], us[2][passes/2]);
    }
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    CHECK(cudaFree(q));
    CHECK(cudaFree(ep));
    CHECK(cudaFree(x));
    CHECK(cudaFree(tmp));
    CHECK(cudaFree(y));
    CHECK(cudaStreamDestroy(stream));
}
