// Linux CUDA 12.x. Compare the production packed HC path and one experimental
// path per process. See docs/p40-hc-window.md. No model or prompt is required.
#include "q4_model.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>
#include <vector>

using namespace strata::q4lite;
#define CHECK(expr) do { cudaError_t e = (expr); if (e != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #expr, cudaGetErrorString(e)); std::exit(1); } } while (0)

static std::mt19937 rng(61);
static std::vector<void*> allocated;
template<class T> T* device(size_t count) {
    T* p = nullptr;
    CHECK(cudaMalloc(&p, count * sizeof(T)));
    allocated.push_back(p);
    return p;
}

struct Matrix {
    int8_t* q;
    float* ep;
    explicit Matrix(int size) : q(device<int8_t>(size)), ep(device<float>(size/64)) {
        std::vector<int8_t> w(size);
        std::vector<float> scales(size/64);
        for (auto& v : w) v = int(rng() % 256) - 128;
        for (auto& v : scales) v = float(1 + rng() % 1024) / 4194304.f;
        CHECK(cudaMemcpy(q, w.data(), w.size(), cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(ep, scales.data(), scales.size()*sizeof(float), cudaMemcpyHostToDevice));
    }
};

static std::set<void*> functions(cudaGraph_t graph) {
    size_t count = 0;
    CHECK(cudaGraphGetNodes(graph, nullptr, &count));
    std::vector<cudaGraphNode_t> nodes(count);
    CHECK(cudaGraphGetNodes(graph, nodes.data(), &count));
    std::set<void*> result;
    for (auto node : nodes) {
        cudaGraphNodeType type;
        CHECK(cudaGraphNodeGetType(node, &type));
        if (type != cudaGraphNodeTypeKernel) continue;
        cudaKernelNodeParams p{};
        CHECK(cudaGraphKernelNodeGetParams(node, &p));
        result.insert(p.func);
    }
    return result;
}

int main(int argc, char** argv) {
    if (argc != 2 || argv[1][0] < '1' || argv[1][0] > '3' || argv[1][1]) {
        std::fprintf(stderr, "usage: test_p40_hc 1|2|3\n");
        return 2;
    }
    setenv("STRATA_Q4_PASCAL_HC_WIN", argv[1], 1);
    unsetenv("STRATA_Q4_PASCAL_HC_UP");
    constexpr int D = 2048, HD = 4*D, R = 256, passes = 10, repeats = 50;
    int dev = -1;
    CHECK(cudaGetDevice(&dev));
    cudaStream_t s;
    CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    Matrix down(R*HD), up(HD*R), inject(4*HD);
    auto h = device<float>(4*HD), w = device<float>(HD);
    auto hn = device<float>(4*HD), rot = device<float>(4*HD), t = device<float>(4*R);
    auto raw = device<float>(4*4), x = device<float>(4*D);
    std::vector<float> hw(HD), input(4*HD);
    for (auto& v : hw) v = (int(rng()%2049)-1024)/4096.f;
    CHECK(cudaMemcpy(w, hw.data(), HD*4, cudaMemcpyHostToDevice));
    CHECK(cudaDeviceSynchronize());  // Complete default-stream uploads before nonblocking replay.
    for (int n : {2,3,4}) for (bool inj : {false,true}) {
        cudaGraphExec_t exec[2] = {};
        std::set<void*> baseline;
        for (int candidate = 0; candidate <= 1; ++candidate) {
            g_win_gemv = candidate != 0;
            g_win_dev = candidate ? dev : -1;
            cudaGraph_t graph;
            CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
            gpu::hc_read_fused(h, w, down.q, down.ep, up.q, up.ep, inj ? inject.q : nullptr,
                               inj ? inject.ep : nullptr, 4, D, R, 1.e-6f, n, hn, rot, t, raw, x, s);
            CHECK(cudaStreamEndCapture(s, &graph));
            if (!candidate) baseline = functions(graph);
            else if (functions(graph) == baseline) {
                std::fprintf(stderr, "No HC kernel change for N=%d. Check sm_61 dispatch.\n", n);
                return 1;
            }
            CHECK(cudaGraphInstantiate(&exec[candidate], graph, nullptr, nullptr, 0));
            CHECK(cudaGraphDestroy(graph));
        }
        // Reuse each graph on fresh inputs. Poison outputs and scratch before each replay.
        std::vector<float> ref(n*D + (inj ? n*4 : 0)), got(ref.size());
        for (int trial = 0; trial < 3; ++trial) {
            for (auto& v : input) v = (int(rng()%2049)-1024) / (trial == 0 ? 1024.f : 16384.f);
            if (trial == 2) std::fill_n(input.begin(), HD, 0.f);
            CHECK(cudaMemcpyAsync(h, input.data(), n*HD*4, cudaMemcpyHostToDevice, s));
            for (int i = 0; i < 2; ++i) {
                CHECK(cudaMemsetAsync(rot, 0xff, n*HD*4, s));
                CHECK(cudaMemsetAsync(x, 0xff, n*D*4, s));
                CHECK(cudaMemsetAsync(raw, 0xff, n*4*4, s));
                CHECK(cudaGraphLaunch(exec[i], s));
                CHECK(cudaStreamSynchronize(s));
                CHECK(cudaMemcpy(got.data(), x, n*D*4, cudaMemcpyDeviceToHost));
                if (inj) CHECK(cudaMemcpy(got.data()+n*D, raw, n*4*4, cudaMemcpyDeviceToHost));
                if (!i) ref = got;
                for (size_t j = 0; j < got.size(); ++j) {
                    if (!std::isfinite(got[j]) || std::memcmp(&got[j], &ref[j], 4)) {
                        std::fprintf(stderr, "mismatch N=%d inj=%d trial=%d i=%zu: %a vs %a\n",
                                     n, int(inj), trial, j, got[j], ref[j]);
                        return 1;
                    }
                }
            }
        }
        std::array<float, passes> us[2];
        for (int p = -1; p < passes; ++p) for (int j = 0; j < 2; ++j) {
            const int i = (p+j+2)%2;
            CHECK(cudaEventRecord(start, s));
            for (int r = 0; r < repeats; ++r) CHECK(cudaGraphLaunch(exec[i], s));
            CHECK(cudaEventRecord(stop, s));
            CHECK(cudaEventSynchronize(stop));
            float ms = 0;
            CHECK(cudaEventElapsedTime(&ms, start, stop));
            if (p >= 0) us[i][p] = ms * 1000 / repeats;
        }
        float median[2];
        for (int i = 0; i < 2; ++i) {
            std::sort(us[i].begin(), us[i].end());
            median[i] = (us[i][passes/2-1] + us[i][passes/2]) * 0.5f;
            CHECK(cudaGraphExecDestroy(exec[i]));
        }
        std::printf("HC mode=%s N=%d inject=%d IDENTICAL median us base=%.3f test=%.3f saved=%.3f\n",
                    argv[1], n, int(inj), median[0], median[1], median[0]-median[1]);
    }
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    CHECK(cudaStreamDestroy(s));
    for (auto ptr : allocated) CHECK(cudaFree(ptr));
}
