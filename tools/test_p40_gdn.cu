// Standalone CUDA parity check. See docs/p40-gdn-window.md for the build command.
#include "q4_gdn.hpp"
#include "q4_gdn_pascal_in.cuh"
#include "ling32_dev.cuh"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::q4lite;
#define CHECK(expr) do { cudaError_t e = (expr); if (e != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #expr, cudaGetErrorString(e)); std::exit(1); } } while (0)
#define REQUIRE(expr) do { if (!(expr)) { std::fprintf(stderr, "%s: %s\n", #expr, err.c_str()); std::exit(1); } } while (0)

static std::mt19937 rng(61);
static std::vector<void*> allocations;
template<class T> T* alloc(size_t count) {
    T* p = nullptr;
    CHECK(cudaMallocManaged(&p, sizeof(T)*count));
    allocations.push_back(p);
    return p;
}
static float* random_f(size_t count, float bias = 0.f) {
    float* p = alloc<float>(count);
    for (size_t i = 0; i < count; ++i) p[i] = bias + (int(rng() % 1024) - 512) / 1024.f;
    return p;
}
static void same(const char* label, const float* a, const float* b, size_t count, int n, int keep) {
    for (size_t i = 0; i < count; ++i) if (std::memcmp(a+i, b+i, sizeof(float))) {
        std::fprintf(stderr, "%s N=%d keep=%d i=%zu: %a != %a\n", label, n, keep, i, a[i], b[i]);
        std::exit(1);
    }
}

__global__ void reference_s6(const uint8_t* w, const float* x, float* dst, int rows, int n) {
    const int row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    float acc[4] = {};
    strata::ling32::gpu::dev::row_dot<6,4,false>(w + row * 8 * 198, 8, x, 2048, n, 0, lane, acc);
    for (int t = 0; t < n; ++t) {
        for (int off = 16; off; off >>= 1) acc[t] += __shfl_xor_sync(0xffffffffu, acc[t], off);
        if (!lane) dst[t * rows + row] = acc[t];
    }
}

int main() {
    unsetenv("STRATA_Q4_PASCAL_GDN_SPLIT");
    std::string err;
    cudaStream_t s;
    CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    const GdnShape shape;
    const int C = shape.conv_dim(), V = shape.val_dim(), H = shape.hv;
    const size_t ns = gdn_state_bytes(shape)/4, nh = gdn_hist_bytes(shape)/4;
    GdnWeights w{random_f(C*4), random_f(H, -1), random_f(H), random_f(128, 1)};
    GdnState initial{random_f(ns), nullptr, random_f(nh)}, st[2];
    GdnScratch sc;
    GdnVerifyBuf vb[2];
    REQUIRE(gdn_scratch_assign(shape, 4, alloc<char>(gdn_scratch_bytes(shape, 4)), sc));
    for (int i = 0; i < 2; ++i) {
        st[i] = {alloc<float>(ns), nullptr, alloc<float>(nh)};
        REQUIRE(gdn_verify_assign(shape, alloc<char>(gdn_verify_bytes(shape)), vb[i]));
    }
    vb[1].pascal_delta = true;
    float *x = random_f(4*2048), *a = random_f(4*H), *b = random_f(4*H);
    float *q = alloc<float>(4*C), *z = alloc<float>(4*V), *other_z = alloc<float>(4*V);
    float *y[] = {alloc<float>(4*V), alloc<float>(4*V)};
    int32_t* keep = alloc<int32_t>(1);
    auto packed = [](int rows) {
        auto p = alloc<uint8_t>(rows*8*198);
        for (int j = 0; j < rows*8*198; ++j) p[j] = rng() & 255;
        for (int j = 0; j < rows*8; ++j) p[j*198+1] = 0x18 + (j % 6);
        return p;
    };
    auto qmat = packed(C), zmat = packed(V);
    for (int n : {2, 3, 4}) {
        reference_s6<<<C/4,128,0,s>>>(qmat, x, q, C, n);
        reference_s6<<<V/4,128,0,s>>>(zmat, x, z, V, n);
        for (int mode : {1, 2, 3, 4}) {
            if (mode == 1) p40_gdn::project<1>(qmat, zmat, x, vb[1].qkv, other_z, n, s);
            else if (mode == 2) p40_gdn::project<2>(qmat, zmat, x, vb[1].qkv, other_z, n, s);
            else if (mode == 3) p40_gdn::project<1, 1>(qmat, zmat, x, vb[1].qkv, other_z, n, s);
            else p40_gdn::project<1, 2>(qmat, zmat, x, vb[1].qkv, other_z, n, s);
            CHECK(cudaStreamSynchronize(s));
            same("QKV", q, vb[1].qkv, n*C, n, mode);
            same("Z", z, other_z, n*V, n, mode);
        }
        auto reset = [&] {
            for (auto v : st) {
                std::memcpy(v.S, initial.S, ns*4);
                std::memcpy(v.hist, initial.hist, nh*4);
            }
        };
        reset();
        auto verify = [&] {
            REQUIRE(gdn_verify(shape,w,st[0],sc,vb[0],q,z,a,b,n,y[0],s,err));
            REQUIRE(gdn_verify(shape,w,st[1],sc,vb[1],vb[1].qkv,other_z,a,b,n,y[1],s,err));
            CHECK(cudaStreamSynchronize(s));
            same("output", y[0], y[1], n*V, n, -1);
            for (auto v : st) {
                same("verify S", initial.S, v.S, ns, n, -1);
                same("verify hist", initial.hist, v.hist, nh, n, -1);
            }
        };
        verify();
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        for (int i = 0; i < 2; ++i)
            REQUIRE(gdn_commit_dev(shape,w,st[i],sc,vb[i],n,keep,s,err));
        CHECK(cudaStreamEndCapture(s, &graph));
        CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        for (int eager : {0, 1}) for (int k = 0; k <= n; ++k) {
            reset();
            *keep = k;
            if (eager) {
                verify();
                for (int i = 0; i < 2; ++i)
                    REQUIRE(gdn_commit(shape,w,st[i],sc,vb[i],k,s,err));
            } else CHECK(cudaGraphLaunch(exec,s));
            CHECK(cudaStreamSynchronize(s));
            same("commit S", st[0].S, st[1].S, ns, n, k);
            same("commit hist", st[0].hist, st[1].hist, nh, n, k);
            if (!k) {
                same("zero S", initial.S, st[1].S, ns, n, k);
                same("zero hist", initial.hist, st[1].hist, nh, n, k);
            }
        }
        CHECK(cudaGraphExecDestroy(exec));
        CHECK(cudaGraphDestroy(graph));
        std::printf("N=%d parity OK\n", n);
    }
    for (auto p : allocations) CHECK(cudaFree(p));
    CHECK(cudaStreamDestroy(s));
}
