// Exercise the actual kernel body on 128 CPU threads with CUDA barriers emulated.
// The Python driver injects the production codecs and the CUDA kernel.
#include <algorithm>
#include <array>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <thread>
#include <vector>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#define GPU(call) do { cudaError_t err=(call); if(err!=cudaSuccess){ \
  std::fprintf(stderr,"%s: %s\n", #call, cudaGetErrorString(err)); std::exit(2); } } while(0)
template<class T> T* device_copy(const T* src, size_t count) {
    T* p=nullptr;
    GPU(cudaMalloc(&p, sizeof(T)*count));
    GPU(cudaMemcpy(p,src,sizeof(T)*count,cudaMemcpyHostToDevice));
    return p;
}
#else
#include <barrier>
#include <bit>
using std::min;
#define __device__
#define __global__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __shared__ static
#define __constant__
#define __align__(...)
static std::barrier sync_point(128);
#define __syncthreads() sync_point.arrive_and_wait()
struct Id { int x,y; };
static thread_local Id threadIdx, blockIdx;
static float __uint_as_float(unsigned x) { return std::bit_cast<float>(x); }
static float __ushort_as_half(uint16_t x) { return std::bit_cast<_Float16>(x); }
static float __half2float(float x) { return x; }
#endif
#include "kernel.inc"

// Independent scalar unpack from the on-disk S_K layout.
float scalar(const uint8_t* b, int c, int k, const uint8_t* table) {
    auto p = b + 6;
    if (c == 8) return int8_t(p[k]);
    if (c == 7) {
        const int j = k / 8;
        return table[p[2*j]*8+k%8] * ((p[2*j+1] >> (k%8)) & 1 ? -1 : 1);
    }
    if (c == 1) {
        int v = p[k/5];
        for (int j=0; j<k%5; ++j) v /= 3;
        return v%3 - 1;
    }
    int bits = c <= 3 ? 2 : 4;
    int q = (p[k*bits/8] >> (k*bits%8)) & ((1<<bits)-1);
    if (bits < c) {
        int h = c-bits;
        q += ((p[32*bits+k*h/8] >> (k*h%8)) & ((1<<h)-1)) << bits;
    }
    return q - ((1<<c)-1)*0.5f;
}
template<bool DN>
int test(int code, int count) {
    constexpr int K=512, rows=35, top=3, I=256, P=48, base=1;
    const int stride = std::array<int,9>{0,58,70,102,134,166,198,70,262}[code];
    const int offset = DN ? 1024 : 2*I;
    std::mt19937 rng(code+count);
    uint32_t tab[512];
    for (auto& t:tab) t=rng() & 0x07070707;
    std::vector<uint8_t> mem(16+offset+rows*2*stride);
    auto slab=mem.data()+16;
    for (int i=0; i<rows*2; ++i) {
        auto b=slab+offset+i*stride;
        b[0]=0; b[1]=0x3c; // 1.0 in binary16
        for (int j=2;j<stride;++j) b[j]=rng()%(code==1 && j>=6 ? 243:256);
    }
    ExpertDesc desc[2]={{},{16,code,code,1024,0}};
    const uint8_t* ptr[2]={nullptr,slab};
    std::vector<Q8Blk> act((DN?P:P/top)*8);
    for(auto& x:act) {
        int sum=0;
        for(auto& q:x.qs) { q=int(rng()%255)-127; sum+=q; }
        x.d=float(rng()%8)/256; x.s=sum*x.d;
    }
    int perm[P];
    for(int i=0;i<P;++i) perm[i]=(i*7+1)%P;
    int e=0, j=1, start=3, cnt=16+count, tiles=1;
    std::vector<float> out(P*rows, -1e9f);
#ifdef __CUDACC__
    auto dm=device_copy(mem.data(),mem.size());
    const uint8_t* device_ptr[2]={nullptr,dm+16};
    auto dp=device_copy(device_ptr,2);
    auto dd=device_copy(desc,2);
    auto da=device_copy(act.data(),act.size());
    auto dout=device_copy(out.data(),out.size());
    auto dt=device_copy(tab,512);
    auto dst=device_copy(perm,P);
    int meta[]={e,j,start,cnt,tiles};
    auto md=device_copy(meta,5);
    // Include an inactive y tile as in the production upper-bound grid.
    k_pascal_mmq<DN><<<dim3(2,2),128>>>(dm,dd,base,code%2 ? dp:nullptr,dst,
        md,md+1,md+2,md+3,md+4,top,rows,K,I,da,dout,dt);
    GPU(cudaGetLastError());
    GPU(cudaMemcpy(out.data(),dout,out.size()*sizeof(float),cudaMemcpyDeviceToHost));
    GPU(cudaFree(dm)); GPU(cudaFree(dp)); GPU(cudaFree(dd)); GPU(cudaFree(da));
    GPU(cudaFree(dout)); GPU(cudaFree(dt)); GPU(cudaFree(dst)); GPU(cudaFree(md));
#else
    std::vector<std::thread> team;
    for(int tid=0;tid<128;++tid) team.emplace_back([&,tid]{
        threadIdx={tid,0};
        for(int x=0;x<2;++x) {
            blockIdx={x,0};
            k_pascal_mmq<DN>(mem.data(),desc,base,code%2 ? ptr:nullptr,perm,&e,&j,&start,&cnt,&tiles,
                             top,rows,K,I,act.data(),out.data(),tab);
            __syncthreads();
        }
    });
    for(auto& t:team)t.join();
#endif
    for(int i=0;i<P;++i) for(int r=0;r<rows;++r) {
        int p=perm[i];
        float got=out[p*rows+r];
        if(i<19 || i>=19+count) { if(got!=-1e9f) return 1; continue; }
        double ref=0, norm=0;
        for(int k=0;k<K;++k) {
            auto b=slab+offset+(r*2+k/256)*stride;
            auto& x=act[(DN?p:p/top)*8+k/64];
            double v=scalar(b,code,k%256,(uint8_t*)tab)*x.qs[k%64]*x.d*b[2+(k/64)%4]/255.;
            ref+=v; norm+=std::abs(v);
        }
        if(!std::isfinite(got) || std::abs(got-ref)>1e-5+2e-6*norm) {
            std::fprintf(stderr,"DN=%d code=%d n=%d p=%d r=%d got=%g expected=%g\n",DN,code,count,p,r,got,ref);
            return 1;
        }
    }
    return 0;
}
int main() {
    for(int c=1;c<=8;++c) for(int n:{1,7,16})
        if(test<true>(c,n)||test<false>(c,n)) return 1;
    puts("PASS: 48 q4lite Pascal MMQ tile checks");
}
