// Build and run with both VERIFY_B16 and VERIFY_Q8 enabled. See docs/inkling-p40-verify.md.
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
    // Exercise a partial final CTA and two projections within one warp.
    const int N = 68;
    const int grid = (N + 7) / 8;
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
        const int n = count == 1 ? N : (p ? 40 : 28);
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
    const bool supported = !fp16 && M >= 4 && M <= 8 && (K == 2304 || K == 3072);
    if (ran != supported) {
        std::fprintf(stderr,"Unexpected dispatch M=%d fmt=%d. Enable both verify flags only.\n", M, fmt);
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

// Compare both expert outputs, including singleton and partial tiles.
template<int Rows, bool Packed, bool SF = false, bool MX = false>
void project(const uint8_t* w, InkExpertDev* ed, InkMoeTables tb,
             float* x, float* h, float* rw, float* y) {
    const dim3 grid(kInkInter / 16, 1);
    k_ink_moe_gu_sf4_mx8<Rows, false, Packed, SF, MX><<<grid,128>>>(w, ed, tb, x, h);
    CHECK_CUDA(cudaGetLastError());
    k_ink_moe_dn_sf4_mx8<Rows, false, Packed, SF, MX><<<grid,128>>>(w, ed, tb, h, rw, y);
    CHECK_CUDA(cudaGetLastError());
}

static void check_expert(bool sf4) {
    const int gu = 2 * kInkInter * kInkHidden, dn = gu / 2;
    const int header = sf4 ? 16 : 0;
    const int offset = header + (sf4 ? gu/2 + gu/16 : gu + gu/32);
    std::vector<uint8_t> data(offset + (sf4 ? dn/2 + dn/16 : dn + dn/32), sf4 ? 0x28 : 119);
    if (sf4) {
        const float scales[] = {1, 4, 1, 4};
        std::memcpy(data.data(), scales, sizeof(scales));
    }
    for (int i = 0; i < (sf4 ? gu/2 : gu); ++i) data[header + i] = uint8_t(i*37 + i/29);
    for (int i = 0; i < (sf4 ? dn/2 : dn); ++i) data[offset + i] = uint8_t(i*53 + i/37);
    InkExpertDev desc{};
    desc.gu_code = desc.dn_code = sf4 ? FMT_SF4 : FMT_MX8;
    desc.dn_off = offset;
    auto* w = device<uint8_t>(data.size());
    auto* ed = device<InkExpertDev>(1);
    CHECK_CUDA(cudaMemcpy(w, data.data(), data.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(ed, &desc, sizeof(desc), cudaMemcpyHostToDevice));
    constexpr int max_n = 25;
    std::vector<float> input(max_n * kInkHidden), weights(max_n);
    for (size_t i = 0; i < input.size(); ++i) input[i] = float(int((i*37 + i/13)%127)-63)/128;
    for (int i = 0; i < max_n; ++i) weights[i] = (i+1)/32.f;
    float *x = device<float>(input.size()), *rw = device<float>(max_n);
    CHECK_CUDA(cudaMemcpy(x, input.data(), input.size()*4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(rw, weights.data(), max_n*4, cudaMemcpyHostToDevice));
    auto* meta = device<int>(4 + max_n);
    InkMoeTables tb{};
    tb.cnt = meta; tb.off = meta + 1; tb.active = meta + 2; tb.nact = meta + 3;
    tb.pairs = tb.tok_idx = meta + 4;
    auto* out = device<float>(max_n * (kInkHidden + kInkInter));
    for (int n : {1, 2, 3, 5, 8, 25}) {
        int ids[4 + max_n] = {n,0,0,1};
        for (int i = 0; i < n; ++i) ids[4+i] = n-1-i;
        CHECK_CUDA(cudaMemcpy(meta, ids, sizeof(ids), cudaMemcpyHostToDevice));
        std::vector<float> ref(n * (kInkHidden + kInkInter)), got(ref.size());
        for (int v = 0; v < 9; ++v) {
            CHECK_CUDA(cudaMemset(out, v ? 0xff : 0, ref.size()*4));
            float* y = out + n * kInkInter;
            if (v == 0) project<4,false>(w, ed, tb, x, out, rw, y);
            if (v == 1) project<2,false>(w, ed, tb, x, out, rw, y);
            if (v == 2) project<4,true>(w, ed, tb, x, out, rw, y);
            if (v == 3) project<2,true>(w, ed, tb, x, out, rw, y);
            if (v == 4) project<4,false,true,false>(w, ed, tb, x, out, rw, y);
            if (v == 5) project<4,false,false,true>(w, ed, tb, x, out, rw, y);
            if (v == 6) project<4,false,true,true>(w, ed, tb, x, out, rw, y);
            if (v == 7) project<4,true,false,true>(w, ed, tb, x, out, rw, y);
            if (v == 8) project<1,true>(w, ed, tb, x, out, rw, y);
            CHECK_CUDA(cudaMemcpy(got.data(), out, got.size()*4, cudaMemcpyDeviceToHost));
            if (!v) ref = got;
            else if (std::memcmp(ref.data(), got.data(), got.size()*4)) {
                std::fprintf(stderr, "Expert mismatch sf4=%d n=%d variant=%d\n", int(sf4), n, v);
                std::exit(5);
            }
        }
    }
    CHECK_CUDA(cudaFree(w)); CHECK_CUDA(cudaFree(ed)); CHECK_CUDA(cudaFree(x));
    CHECK_CUDA(cudaFree(rw)); CHECK_CUDA(cudaFree(meta)); CHECK_CUDA(cudaFree(out));
}

int main() {
    check_expert(true);
    check_expert(false);
    for (int K : {2304, 3072, 2048})
        for (int M : {1, 3, 4, 5, 6, 7, 8})
            for (int fmt : {0, 1, 2})
                for (int count : {1, 2})
                    if (fmt != 1 || M <= 4) check_case(K,M,fmt,count);
    std::puts("Pascal verify dispatch and parity passed");
}
