"""CPU oracle for the production unpack and per-lane projection helpers.

Run with python3 test_pascal_verify.py. Requires g++ and no GPU.
This does not test CUDA codegen, shared staging, shuffles or dispatch.
"""
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent
SHIM = r"""
#include <cmath>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <random>
#include <cstdio>
#define __device__
#define __forceinline__ inline
struct float2 { float x,y; };
struct uint4 { unsigned x,y,z,w; };
using __half2 = float2;
float2 make_float2(float x,float y){return {x,y};}
float2 __half22float2(float2 x){return x;}
unsigned __float_as_uint(float a){unsigned b; memcpy(&b,&a,4); return b;}
float __uint_as_float(unsigned b){float a; memcpy(&a,&b,4); return a;}
unsigned __byte_perm(unsigned a,unsigned b,unsigned s){
    uint64_t in = a | (uint64_t(b)<<32);
    unsigned out=0;
    for(int i=0;i<4;i++) out |= unsigned((in>>(8*((s>>(4*i))&7)))&255)<<(8*i);
    return out;
}
float sf(unsigned c){
    const float lut[]={0,.5f,1,1.5f,2,3,4,6};
    return c&8 ? -lut[c&7] : lut[c&7];
}
float mx(unsigned c){
    unsigned m=c&127;
    if(m==127) return 0.f;
    float f=m<8 ? m/512.f : std::ldexp(float(8+(m&7)),int(m/8)-10);
    return c&128 ? -f : f;
}
float2 e4m3x2_to_f32x2(uint16_t c){return {mx(c),mx(c>>8)};}
float ue8m0_to_f32(unsigned c){return std::ldexp(1.f,int(c)-127);}
template<bool> void sf4_decode16_h2(unsigned a,unsigned b,float2 (&w)[8]){
    for(int i=0;i<8;i++){
        unsigned c=(i<4?a:b)>>(8*(i%4));
        w[i]={sf(c),sf(c>>4)};
    }
}
void mx8_decode16_h2(uint4 v,float2 (&w)[8]){
    unsigned words[]={v.x,v.y,v.z,v.w};
    for(int i=0;i<8;i++) w[i]=e4m3x2_to_f32x2(words[i/2]>>(16*(i%2)));
}
"""
CHECK = r"""
void same(float a,float b){assert(__float_as_uint(a)==__float_as_uint(b));}
template<bool SF,int K,int R> void check(){
    std::mt19937 gen(1234);
    constexpr int vec=K/(SF?32:16), stride=K/(SF?16:32);
    uint4 data[4*vec];
    alignas(16) uint8_t scales[4*stride];
    float2 tile[R][K/2];
    for(auto& d:data) d={unsigned(gen()),unsigned(gen()),unsigned(gen()),unsigned(gen())};
    for(auto& s:scales) s=120+gen()%14;
    for(auto& row:tile) for(auto& p:row) p={int(gen()%61-30)/16.f,int(gen()%67-33)/16.f};
    for(int live=1;live<=R;++live) for(int l=0;l<8;++l){
        float ref[2][R]{};
        for(int ch=0;ch<2;ch++) for(int r=0;r<live;r++){
            const auto* raw=reinterpret_cast<const uint8_t*>(data+(2+ch)*vec);
            const auto* sc=scales+(2+ch)*stride;
            for(int i=l;i<vec;i+=8) for(int h=0;h<(SF?2:1);h++){
                int group=SF?2*i+h:i;
                float sum[2]{};
                for(int j=0;j<4;j++) for(int t : {4,0}) for(int q=0;q<2;q++){
                    int k=group*16+2*(j+t)+q;
                    float w=SF?sf(raw[k/2]>>(4*(k%2))):mx(raw[k]);
                    float2 x=tile[r][k/2];
                    sum[q]=fmaf(w,q?x.y:x.x,sum[q]);
                }
                float scale=SF?mx(sc[group]):ue8m0_to_f32(sc[group/2]);
                ref[ch][r]=fmaf(sum[0]+sum[1],scale,ref[ch][r]);
            }
        }
        for(unsigned mode : {0u,6u,24u,30u}){
            float a[R]{},b[R]{};
            iv_dispatch<SF,K,R>(reinterpret_cast<const uint8_t*>(data),scales,1,l,live,tile,mode,a,b);
            if constexpr (R==8) {
                float u[R]{},v[R]{};
                iv_dispatch<SF,K,IV_AUTO>(reinterpret_cast<const uint8_t*>(data),scales,1,l,live,tile,mode,u,v);
                for(int r=0;r<R;r++){same(u[r],ref[0][r]);same(v[r],ref[1][r]);}
            }
            for(int r=0;r<R;r++){same(a[r],ref[0][r]);same(b[r],ref[1][r]);}
        }
    }
}
template<int R> void shapes(){
    check<true,2304,R>(); check<false,2304,R>();
    check<true,1152,R>(); check<false,1152,R>();
}
int main(){
    constexpr int expected[]={1,2,4,4,8,8,8,8};
    for(int live=1;live<=8;++live) assert(iv_bucket(live)==expected[live-1]);
    for(unsigned n=0;n<65536;n++){
        float2 a,b;
        iv_sf_four(n,a,b);
        same(a.x,sf(n)); same(a.y,sf(n>>4)); same(b.x,sf(n>>8)); same(b.y,sf(n>>12));
        same(iv_mx(n),mx(n));
    }
    shapes<1>(); shapes<2>(); shapes<4>(); shapes<8>();
    puts("PASS: packed codes, both K sizes, tiles auto/1/2/4/8 and all tails");
}
"""


def test_verify():
    source = (ROOT / "ink_pascal_verify.cuh").read_text()
    helpers = source[source.index("enum InkVerifyMode"):source.index("template<int Config, bool Down>")]
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp) / "check"
        subprocess.run(["g++", "-std=c++17", "-O1", "-fno-strict-aliasing", "-x", "c++",
                        "-", "-o", str(binary)], input=SHIM + helpers + CHECK, text=True, check=True)
        subprocess.run([str(binary)], check=True)


if __name__ == "__main__":
    test_verify()
