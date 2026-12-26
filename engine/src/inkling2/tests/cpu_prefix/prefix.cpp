// Standalone Inkling M1 global-attention prefix probe. No model or CUDA needed.
// The suffix retains the single attention sink and applies the final gate.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <omp.h>
#include <immintrin.h>

namespace {
constexpr int D=128, H=8, G=3, Q=H*G;
using Vec=std::array<float,D>;
using Queries=std::array<Vec,Q>;
struct Partial { float m=-INFINITY, l=0; Vec o{}; };
using Reply=std::array<Partial,Q>;
struct Cell { uint8_t k[D],v[D]; float sk,sv; };
static_assert(sizeof(Reply)==12480 && sizeof(Queries)==12288 && sizeof(Cell)==264);
float lut[256];

void init() {
    for (int i=0;i<256;i++) {
        const int e=(i>>3)&15, f=i&7;
        float x=e?std::ldexp(float(8+f),e-10):std::ldexp(float(f),-9);
        lut[i]=(i&127)==127?0.f:(i&128?-x:x);
    }
}
uint32_t mix(uint32_t x) {
    x^=x>>16; x*=0x7feb352du; x^=x>>15; x*=0x846ca68bu; return x^(x>>16);
}
std::vector<Cell> fixture(int start,int n,int visits) {
    std::vector<Cell> a(size_t(n)*visits*H);
    #pragma omp parallel for schedule(static)
    for (int i=0;i<int(a.size());i++) {
        Cell& c=a[i];
        uint32_t s=mix((i/(n*H)*131072+start+(i/H)%n)*H+i%H);
        c.sk=0.003f+float(s&31)*0.0001f;
        c.sv=0.005f+float((s>>5)&31)*0.0001f;
        for(int d=0;d<D;d++){
            s=mix(s+d+1); c.k[d]=s&255; c.v[d]=(s>>8)&255;
        }
    }
    return a;
}
inline __m256 decode(const uint8_t* src,float scale) {
    auto idx=_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(src)));
    return _mm256_mul_ps(_mm256_i32gather_ps(lut,idx,4),_mm256_set1_ps(scale));
}
inline float sum(__m256 x) {
    __m128 a=_mm_add_ps(_mm256_castps256_ps128(x),_mm256_extractf128_ps(x,1));
    a=_mm_hadd_ps(a,a);
    return _mm_cvtss_f32(_mm_hadd_ps(a,a));
}
void merge(Partial& dst,const Partial& x) {
    if (!x.l) return;
    float m=std::max(dst.m,x.m), a=std::exp(dst.m-m), b=std::exp(x.m-m);
    dst.l=dst.l*a+x.l*b; dst.m=m;
    for(int d=0;d<D;d++) dst.o[d]=dst.o[d]*a+x.o[d]*b;
}
Reply run(const Cell* kv,int n,const Queries& q,int chunks,std::vector<Partial>& tmp) {
    // All prefix distances must be >= kInkRelExtent (zero table entry).
    // First pass over a small tile computes the three head scores, then
    // accumulate V once for all three heads with a shared tile maximum per head.
    constexpr int tile=32;
    #pragma omp parallel for schedule(static)
    for(int j=0;j<chunks*H;j++) {
        int h=j%H, part=j/H, end=n*(part+1)/chunks;
        Partial p[G];
        for(int first=n*part/chunks;first<end;first+=tile) {
            int count=std::min(tile,end-first);
            float scores[G][tile],mx[G]={p[0].m,p[1].m,p[2].m};
            for(int t=0;t<count;t++){
                const Cell& c=kv[(first+t)*H+h];
                __m256 acc[G]={};
                for(int d=0;d<D;d+=8) {
                    __m256 k=decode(c.k+d,c.sk);
                    for(int r=0;r<G;r++)
                        acc[r]=_mm256_fmadd_ps(k,_mm256_loadu_ps(q[h*G+r].data()+d),acc[r]);
                }
                for(int r=0;r<G;r++) {
                    scores[r][t]=sum(acc[r])*0.08838834764831845f;
                    mx[r]=std::max(mx[r],scores[r][t]);
                }
            }
            for(int r=0;r<G;r++){
                float a=std::exp(p[r].m-mx[r]);
                p[r].m=mx[r]; p[r].l*=a;
                for(auto& v:p[r].o) v*=a;
            }
            for(int t=0;t<count;t++){
                const Cell& c=kv[(first+t)*H+h];
                float w[G];
                for(int r=0;r<G;r++){
                    w[r]=std::exp(scores[r][t]-mx[r]); p[r].l+=w[r];
                }
                for(int d=0;d<D;d+=8){
                    __m256 v=decode(c.v+d,c.sv);
                    for(int r=0;r<G;r++) {
                        float* o=p[r].o.data()+d;
                        _mm256_storeu_ps(o,_mm256_fmadd_ps(_mm256_set1_ps(w[r]),v,_mm256_loadu_ps(o)));
                    }
                }
            }
        }
        for(int r=0;r<G;r++) tmp[j*G+r]=p[r];
    }
    Reply out{};
    for(int i=0;i<chunks*Q;i++) merge(out[i%Q],tmp[i]);
    return out;
}
bool check() {
    Queries q{};
    for(int r=0;r<Q;r++)for(int d=0;d<D;d++)q[r][d]=std::sin(float(d+r))*3;
    auto a=fixture(0,131,1);
    std::vector<Partial> tmp(Q*5);
    auto left=run(a.data(),63,q,5,tmp);
    auto right=run(a.data()+63*H,68,q,3,tmp);
    double worst=0;
    for(int r=0;r<Q;r++){
        Partial s{}; s.m=0; s.l=1; // one zero-logit sink
        merge(s,left[r]); merge(s,right[r]);
        double den=1, ref[D]={};
        for(int t=0;t<131;t++){
            auto& c=a[t*H+r/G]; double score=0;
            for(int d=0;d<D;d++)score+=double(q[r][d])*lut[c.k[d]]*c.sk;
            double w=std::exp(score/std::sqrt(double(D))); den+=w;
            for(int d=0;d<D;d++)ref[d]+=w*lut[c.v[d]]*c.sv;
        }
        for(int d=0;d<D;d++){
            double err=std::abs(s.o[d]/s.l-ref[d]/den);
            if(!std::isfinite(err))return false;
            worst=std::max(worst,err);
        }
    }
    std::fprintf(stderr,"split + sink max_abs=%.9g\n",worst);
    return worst<1e-5;
}
}
int main(int argc,char** argv){
    init();
    omp_set_dynamic(0);
    omp_set_num_threads(2);
    if(!check())return 1;
    if(argc==1)return 0;
    if(argc!=5)return 2;
    int start=std::atoi(argv[1]), n=std::atoi(argv[2]), visits=std::atoi(argv[3]), threads=std::atoi(argv[4]);
    if(start<0||start>131072||n<1||n>32768||start+n>131072||
       visits<1||visits>48||threads<1||threads>128)return 2;
    omp_set_num_threads(threads);
    const int chunks=(threads+H-1)/H*2;
    auto kv=fixture(start,n,visits);
    std::vector<Partial> tmp(chunks*Q);
    Queries q;
    unsigned visit=0;
    std::puts("ready"); std::fflush(stdout);
    while(std::fread(&q,sizeof q,1,stdin)==1) {
        auto t=std::chrono::steady_clock::now();
        auto reply=run(kv.data()+size_t(visit%visits)*n*H,n,q,chunks,tmp);
        double us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t).count();
        if(std::fwrite(&us,sizeof us,1,stdout)!=1||std::fwrite(&reply,sizeof reply,1,stdout)!=1||std::fflush(stdout))return 3;
        ++visit;
    }
}
