// Standalone comparison to the engine's reference GEMV. Build with q4_gemv.cu.
#include "q4_gemv.hpp"
#include "q4_pascal_head.cuh"
#include "strata/core/q4_arch_switch.hpp"
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#define CHECK(expr) do { const cudaError_t rc = (expr); if (rc != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #expr, cudaGetErrorString(rc)); return 2; } } while (0)

int main() {
    using namespace strata::q4lite;
    if (strata::core::q4_arch_int("STRATA_Q4_D_DP4A", 0, 1, true) != 0) {
        std::fprintf(stderr, "Set STRATA_Q4_D_DP4A=0 to test the FP32 reference.\n");
        return 2;
    }
    constexpr int D = 2048, R = 1026;  // deliberate partial last block
    std::vector<int8_t> weights(R * D);
    std::vector<float> scales(R * D / 64), input(4 * D), ref(4 * R), result(4 * R);
    std::mt19937 rng(314159);
    for (auto& v : weights) v = int(rng() % 256) - 128;
    for (auto& v : scales) v = (rng() % 251) / 8003.0f;
    for (auto& v : input) v = (int(rng() % 65537) - 32768) / 10007.0f;
    int8_t* q = nullptr;
    float *ep = nullptr, *x = nullptr, *y = nullptr;
    CHECK(cudaMalloc(&q, weights.size()));
    CHECK(cudaMalloc(&ep, scales.size() * sizeof(float)));
    CHECK(cudaMalloc(&x, input.size() * sizeof(float)));
    CHECK(cudaMalloc(&y, result.size() * sizeof(float)));
    CHECK(cudaMemcpy(q, weights.data(), weights.size(), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(ep, scales.data(), scales.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(x, input.data(), input.size() * sizeof(float), cudaMemcpyHostToDevice));
    if (pascal::head(2, q, ep, R - 1, D, x, 1, y, nullptr) ||
        pascal::head(1, q, ep, R, D, x, 5, y, nullptr) ||
        pascal::head(1, nullptr, ep, R, D, x, 1, y, nullptr) ||
        pascal::head(1, q, ep, R, 1024, x, 1, y, nullptr)) return 3;
    for (int n = 1; n <= 4; ++n) {
        const size_t bytes = n * R * sizeof(float);
        gpu::gemv_s8_split(q, ep, R, D, x, n, y, R, nullptr);
        CHECK(cudaGetLastError());
        CHECK(cudaMemcpy(ref.data(), y, bytes, cudaMemcpyDeviceToHost));
        for (int rb : {1, 2}) {
            CHECK(cudaMemset(y, 0xff, bytes));
            if (!pascal::head(rb, q, ep, R, D, x, n, y, nullptr)) return 3;
            CHECK(cudaGetLastError());
            CHECK(cudaMemcpy(result.data(), y, bytes, cudaMemcpyDeviceToHost));
            for (int i = 0; i < n * R; ++i) {
                if (std::memcmp(&ref[i], &result[i], sizeof(float))) {
                    std::fprintf(stderr, "Mismatch rb=%d n=%d i=%d ref=%.9g actual=%.9g\n", rb, n, i, ref[i], result[i]);
                    return 1;
                }
            }
            std::printf("rb=%d n=%d bitwise match (%d logits)\n", rb, n, n * R);
        }
    }
    CHECK(cudaFree(q));
    CHECK(cudaFree(ep));
    CHECK(cudaFree(x));
    CHECK(cudaFree(y));
    return 0;
}
