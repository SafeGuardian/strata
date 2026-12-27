"""CPU checks for P40 scheduling and cost policy. Run with Python 3 and g++.

Extract actual header bodies. Simulate one lane through the pre-merge
attention walk with a stand-in FP8 decoder and identity warp_sum.
The GPU self-check remains mandatory for shuffle, shared memory and parity.
"""
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent
attn = (ROOT / "ink_attn_shared.cuh").read_text()
spark = (ROOT / "ink_dspark.cuh").read_text()
walk = attn[attn.index("template <int RG"):attn.index("    // ---- merge the four")]
walk = (walk.replace("__device__ __forceinline__ void", "void")
        .replace("__shared__", "").replace("__expf", "expf")
        .replace("kv.k_f8 + b", "kv.k_f8 + b/4")
        .replace("kv.v_f8 + b", "kv.v_f8 + b/4"))
policy = spark[spark.index("    double df2_ctx_cost("):spark.index("    bool df2_plain_ctx(")]
cpp = r"""
#include <algorithm>
#include <cmath>
#include <cassert>
#include <cstring>
#include <vector>
#include <cstdint>
#include <cstdio>
using namespace std;
struct uint2 {unsigned x,y;};
uint2 make_uint2(unsigned x,unsigned y){return {x,y};}
void __syncwarp(){abort();}
unsigned __shfl_sync(unsigned,unsigned,int){abort();}
struct float4 {float x,y,z,w;};
float4 make_float4(float x,float y,float z,float w){return {x,y,z,w};}
struct InkKvVisitDesc {int cap_pos; unsigned* k_f8; unsigned* v_f8;float *k_sc,*v_sc;};
struct Id {int x;} blockIdx,threadIdx;
constexpr int kInkHeadDim=128,kInkHeads=24,kInkKVHeads=8,kInkRelExtent=1024,kInkMaxTreeDepth=16;
float __fmul_rn(float a,float b){return a*b;}
float __fmaf_rn(float a,float b,float c){return fmaf(a,b,c);}
float warp_sum(float x){return x;}
void ink_kv_load4(...){abort();}
void __syncthreads(){}
float4 ink_pascal_fp8_vec(unsigned w,float s){return {float(w%17)*s,float(w%23)*s,float(w%3)*s,float(w%7)*s};}
""" + walk + r"""
memcpy(part_m,mw,sizeof mw);memcpy(part_l,lw,sizeof lw);memcpy(part_o,a,sizeof a);
}
template<int R,int D> void test(int len,int M,int sp){
 int cap=len+8;
 vector<unsigned> w(size_t(cap)*8*32);for(size_t i=0;i<w.size();i++)w[i]=i*991;
 vector<float>s(cap*8,0.07f),q(8*24*128,.3f),b(8*24*1025,.5f);
 InkKvVisitDesc kv{cap,w.data(),w.data(),s.data(),s.data()};
 int pos[8];for(int i=0;i<8;i++)pos[i]=len+i;
 uint8_t anc[128]={};
 for(int g=0;g<(M+R-1)/R;g++)for(int j:{0,1,sp/2,sp-1})for(int warp=0;warp<4;warp++){
 blockIdx.x=(j*8+5)*((M+R-1)/R)+g;threadIdx.x=32*warp+13;
 float out[2][128]={};
 for(int p=0;p<2;p++){
 auto fn=p?ink_shared_partition<R,true,true,false,true,true,D>:ink_shared_partition<R,true,true,false,true,false>;
 fn(q.data(),b.data(),b.data(),kv,0,pos,M==1?nullptr:q.data(),q.data(),anc,out[p],out[p]+16,out[p]+32,M,sp,p?4:0,p?(5*sp+j)*((M+R-1)/R)+g:blockIdx.x);
 }
 assert(!memcmp(out[0],out[1],sizeof out[0]));
 }}
void check_walk(){for(int n:{5000,126975,126976}){
 test<1,1>(n,1,32);test<1,2>(n,1,32);test<1,4>(n,1,32);test<2,1>(n,4,32);test<2,2>(n,4,32);test<2,4>(n,4,32);test<3,1>(n,8,32);test<3,2>(n,8,32);test<3,4>(n,8,32);}
}
#include <cstdlib>
#define STRATA_INK_PASCAL_FP32 1
struct Mock {
    struct DF { bool host_codebooks=true; } d, *df2=&d;
    struct Model { int sm_cc=61, ls_active=0, n_host_experts=0; } m;
    struct Runner { int max_slots=1, kv_host_ctx=0, swa_in_host=0; } r;
    struct XL { double cost() const { return 0.1; } } df2_xlong;
    bool xlong=false;
    bool df2_xlong_active(int) const { return xlong; }
""" + policy + r"""
};
int main(int argc, char**) {
    const bool enabled = argc > 1;
    Mock f;
    auto cost = [&] { return f.df2_ctx_cost(126976); };
    assert((cost()==0) == enabled);
    f.xlong=true;
    assert(cost()==(enabled ? 0.0 : 0.1));
    f.xlong=false;
    for (int* flag : {&f.r.kv_host_ctx, &f.r.swa_in_host, &f.m.ls_active, &f.m.n_host_experts}) {
        *flag=1; assert(cost()>=0.5); *flag=0;
    }
    f.r.max_slots=2; assert(cost()>=0.5);
    f.r.max_slots=1; f.m.sm_cc=75; assert(cost()>=0.5);
    f.d.host_codebooks=false; assert(cost()==0);
    f.df2=nullptr; assert(cost()==0);
    if (enabled) check_walk();
}
"""

# Check split coverage, including non-power-of-two and partial row groups.
for splits in (1, 7, 32, 63, 128):
    for fold in (1, 2, 4):
        for groups in range(1, 9):
            count = groups * 8 * splits
            blocks = (count + fold - 1) // fold
            tiles = [(t % groups, (t // groups) // splits, (t // groups) % splits)
                     for b in range(blocks) for t in range(b, count, blocks)]
            assert len(tiles) == len(set(tiles)) == count

with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "probe.cpp"
    path.write_text(cpp)
    exe = str(path.with_suffix(""))
    subprocess.run(["g++", "-std=c++17", "-O1", "-ffp-contract=off",
                    "-fsanitize=undefined,bounds", "-fno-sanitize-recover=all",
                    str(path), "-o", exe], check=True)
    for value in ("0", "1", "invalid"):
        env = dict(os.environ, STRATA_INK_PASCAL_DF2_RESIDENT_COST=value,
                   STRATA_INK_PASCAL_DF2_LONG="0")
        subprocess.run([exe] + (["on"] if value == "1" else []), env=env, check=True)
print("PASS: scalar walk, split coverage, resident cost")
