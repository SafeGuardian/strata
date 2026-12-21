// Standalone Pascal dense parity check. Run once with each flag set to 1.
// See the accompanying notes for build and run commands.
#include "ink_pascal_dense.cuh"
#include <cstdio>
#include <vector>

using namespace strata::ink;
#define CHECK_CUDA(expr) do { cudaError_t e_ = (expr); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #expr, cudaGetErrorString(e_)); std::exit(2); } } while (0)

template<class T> T* device(size_t count) {
    T* p = nullptr;
    CHECK_CUDA(cudaMalloc(&p, sizeof(T) * count));
    return p;
}

static void check_case(int K, int M, int fmt, int count) {
    // All rows are valid. Split across a CTA boundary for the fused case.
    const int N = 64;
    const int grid = N / 8;
    const int blocks = M * (K / 64);
    auto* buf = device<InkQ8_1_G64>(blocks);
    auto* x = device<float>(M * K);
    auto* ref = device<float>(M * N);
    auto* out = device<float>(M * N);
    CHECK_CUDA(cudaMemset(out, 0xff, M * N * sizeof(float)));
    std::vector<float> input(M * K);
    for (int i = 0; i < M * K; ++i)
        input[i] = i < 64 ? 0.f : float((i * 73 + i / 31) % 523 - 261) / 113.f;
    CHECK_CUDA(cudaMemcpy(x, input.data(), input.size() * sizeof(float), cudaMemcpyHostToDevice));
    InkMultiProj mp{};
    mp.count = count;
    const bool q8 = fmt == 2, fp16 = fmt == 1;
    for (int p = 0; p < count; ++p) {
        const int n = count == 1 ? N : (p ? 36 : 28);
        mp.N[p] = n;
        mp.cumN[p+1] = mp.cumN[p] + n;
        mp.Y[p] = ref + M * mp.cumN[p];
        const size_t bytes = q8 ? n * (K + 4) : n * K * 2;
        auto* w = device<uint8_t>(bytes);
        mp.W[p] = w;
        std::vector<uint8_t> data(bytes);
        if (q8) {
            for (int i = 0; i < n; ++i) {
                const float scale = (i + 1) / 128.f;
                std::memcpy(data.data() + i * 4, &scale, 4);
            }
            for (size_t i = n * 4; i < bytes; ++i) data[i] = uint8_t(i * 19 + i / 7 + p);
        } else {
            for (size_t i = 0; i < bytes / 2; ++i) {
                uint16_t bits = (fp16 ? 0x3800 : 0x3f00) + ((i * 37 + i / 11 + p) % 127);
                if (i % 3) bits |= 0x8000;
                std::memcpy(data.data() + 2 * i, &bits, 2);
            }
        }
        CHECK_CUDA(cudaMemcpy(w, data.data(), bytes, cudaMemcpyHostToDevice));
    }
    if (q8) {
        if (M == 1) k_ink_gemv_multi_q8row_m1<<<grid,128>>>(mp,x,K);
        else {
            k_ink_quant_q8_1<<<(blocks + 7)/8,256>>>(x,buf,M,K);
            if (M <= 4) k_ink_gemv_multi_q8row_preq<4><<<grid,128>>>(mp,buf,M,K);
            else k_ink_gemv_multi_q8row_preq<8><<<grid,128>>>(mp,buf,M,K);
        }
    } else if (fp16) {
        if (M == 1) k_ink_gemv_multi_bf16<1,true><<<grid,128>>>(mp,x,M,K);
        else k_ink_gemv_multi_bf16<4,true><<<grid,128>>>(mp,x,M,K);
    } else {
        if (M == 1) k_ink_gemv_multi_bf16<1,false><<<grid,128>>>(mp,x,M,K);
        else if (M <= 4) k_ink_gemv_multi_bf16<4,false><<<grid,128>>>(mp,x,M,K);
        else k_ink_gemv_multi_bf16<8,false><<<grid,128>>>(mp,x,M,K);
    }
    CHECK_CUDA(cudaGetLastError());
    for (int p = 0; p < count; ++p) mp.Y[p] = out + M * mp.cumN[p];
    if (q8 && pascal_dense::try_q8(mp,x,M,K,grid,buf,blocks-1,nullptr)) std::exit(3);
    const bool ran = q8 ? pascal_dense::try_q8(mp,x,M,K,grid,buf,blocks,nullptr)
                        : pascal_dense::try_b16(mp,x,M,K,fp16,grid,nullptr);
    const bool supported = M == 1 || M == 3 || (!fp16 && (M == 2 || M == 5)) || (q8 && M == 6);
    if (ran != supported) {
        std::fprintf(stderr,"Unexpected dispatch M=%d fmt=%d. Enable all three flags.\n", M, fmt);
        std::exit(4);
    }
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());
    if (ran) {
        std::vector<float> a(M*N), b(M*N);
        CHECK_CUDA(cudaMemcpy(a.data(), ref, M*N*4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(b.data(), out, M*N*4, cudaMemcpyDeviceToHost));
        if (std::memcmp(a.data(), b.data(), M*N*4)) {
            std::fprintf(stderr,"Mismatch K=%d M=%d fmt=%d count=%d\n",K,M,fmt,count);
            std::exit(1);
        }
    }
    for (int p = 0; p < count; ++p) CHECK_CUDA(cudaFree(const_cast<uint8_t*>(mp.W[p])));
    CHECK_CUDA(cudaFree(buf));
    CHECK_CUDA(cudaFree(x));
    CHECK_CUDA(cudaFree(ref));
    CHECK_CUDA(cudaFree(out));
}

int main() {
    for (int K : {2304, 3072})
        for (int M : {1, 2, 3, 4, 5, 6, 8})
            for (int fmt : {0, 1, 2})
                for (int count : {1, 2})
                    if (fmt != 1 || M <= 3) check_case(K,M,fmt,count);
    std::puts("Pascal dense dispatch and parity passed");
}
