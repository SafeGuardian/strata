"""Run python3 test_df2_chain.py for a CPU test of the actual tree and greedy walk."""
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent

PRE = r'''
#include "ink_df2_chain.hpp"
#include <cassert>
#include <cstdio>
#include <limits>
namespace strata::ink {
constexpr int kInkMaxTree=32, kInkMaxTreeDepth=8;
'''
WALK = r'''
}
using namespace strata::ink;

int walk(const InkTreeSpec& tr, int max_emit, int reject, int chain_calls) {
    const bool dspark_opt=false, deep_tree=false;
    const int real_M=tr.M, max_nodes=12;
    int32_t target_next[32]{}, out_emitted[32]{};
    for (int i=0; i<tr.M; ++i) target_next[i]=i==reject ? 500 : 101+i;
'''
TEST = r'''
    for (int i=0; i<n_emit; ++i) {
        assert(path[i]==i);
        assert(out_emitted[i]==(i==reject ? 500 : 101+i));
    }
    return n_emit;
}

InkTreeSpec first(){
    InkTreeSpec t{};
    t.M=8;
    for(int i=0;i<8;i++){t.tok[i]=100+i; t.depth[i]=i; t.parent[i]=i-1;}
    t.build();
    return t;
}

int main(){
    using C=InkDf2Chain;
    for(auto w: {"", "0", "16x", "17", "-1"}) assert(!C::parse(w,nullptr,nullptr).width);
    assert(!C::parse(nullptr,nullptr,nullptr).width);
    for(auto pct: {"-1","101","NaN","1.5",""}) assert(!C::parse("16",pct,nullptr).width);
    for(auto w: {"12","15","16"}){
        auto c=C::parse(w,"55","1");
        assert(c.trace && c.width==std::atoi(w));
        for(int remaining=0; remaining<=24; ++remaining)
        for(int budget=1;budget<=20;budget++)
        for(int capacity: {8,12,16,32}){
            auto t=first();
            const int limit=c.cap(remaining,budget,capacity);
            const int expect=remaining<15 ? 8 : std::max(8,std::min({capacity,budget,c.width,remaining<22?15:16}));
            int n=0;
            auto draft=[&](int anchor,int committed,int pos,int32_t* ids,float* conf){
                assert(committed==126976 && pos==committed+7*(++n));
                assert(pos+7<committed+remaining && anchor==100+7*n);
                for(int i=0;i<7;i++){ids[i]=anchor+i+1;conf[i]=1.f;}
                return true;
            };
            const int calls=c.extend(t,limit,126976,1000,0.,1.,draft);
            assert(calls==n && n==(expect>15?2:expect>8?1:0));
            assert(t.M==expect && t.max_depth==expect-1);
            for(int i=0;i<t.M;i++){
                assert(t.tok[i]==100+i && t.depth[i]==i && t.parent[i]==i-1);
                for(int d=0;d<=i;d++){
                    int j=ink_chain_index(i,d);
                    assert(j>=0 && j<256 && t.anc[j/8][j%8]==d && t.anc32[i][d]==d);
                }
                for(int l=0;l<3;l++) assert(t.sconv_lag[3*i+l]==i-l-1);
            }
            for(int r=0;r<=expect;r++)
                assert(walk(t,budget,r,calls)==std::min({r+1,budget,expect}));
        }
    }
    auto c=C::parse("16",nullptr,nullptr);
    for(int fault=0;fault<10;fault++){
        auto t=first();
        if(fault==0) t.parent[7]=3;
        if(fault==1) t.M=7;
        int n=0;
        auto draft=[&](int a,int,int,int32_t* ids,float* conf){
            ++n;
            for(int j=0;j<7;j++){ids[j]=a+j+1;conf[j]=1.f;}
            if(fault==3) return false;
            if(fault==4) conf[1]=std::numeric_limits<float>::quiet_NaN();
            if(fault==5) ids[1]=1000;
            if(fault==6) conf[1]=0.f;
            if(fault==7) conf[1]=1.01f;
            if(fault==8) conf[0]=conf[1]=0.7f;
            if(fault==9 && n==2) return false;
            return true;
        };
        c.extend(t,16,33,1000,fault==2?-2.:0.,1.,draft);
        assert(n==(fault<3?0:fault==9?2:1));
        assert(t.M==(fault==1?7:fault<=3?8:fault==9?15:9));
    }
    puts("PASS DFlash2 chain caps, gaps, ancestry, rejection, tails and fallback");
}
'''


def test_chain():
    runner = (ROOT / "ink_runner.cuh").read_text()
    backend = (ROOT / "ink_cuda_backend.cu").read_text()
    tree = runner[runner.index("struct InkTreeSpec {"):].split("\n};", 1)[0] + "\n};\n"
    walk = backend[backend.index("        const int shallow_limit ="):].split("if (dspark_->adapt.on)", 1)[0]
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "check"
        subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", "-O2", "-I", str(ROOT),
                        "-x", "c++", "-", "-o", str(exe)], input=PRE+tree+WALK+walk+TEST,
                       text=True, check=True)
        subprocess.run([str(exe)], check=True)


if __name__ == "__main__":
    test_chain()
