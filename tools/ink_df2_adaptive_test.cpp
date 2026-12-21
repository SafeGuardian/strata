// g++ -std=c++17 -Iengine/include tools/ink_df2_adaptive_test.cpp -o /tmp/df2-test
#include "strata/core/ink_df2_adaptive.hpp"
#include <cassert>
#include <cstdio>
#include <initializer_list>

struct Stream {
    strata::core::InkDf2Adaptive p;
    int pos = 16384;
    bool tune = false;

    double step(bool plain, int m, int n, double ms) {
        const bool actual = p.begin(pos);
        assert(actual == plain);
        double gain = p.observe(pos, m, n, ms, tune);
        pos += n;
        return gain;
    }
    void start() {
        step(true, 1, 1, 500);
        for (int i = 0; i < 3; ++i) step(true, 1, 1, 30);
        assert(p.plain_ms == 30);
        step(false, 8, 1, 900); // cold draft
    }
    double window(int m, int n, double ms) {
        double g = 0;
        for (int i = 0; i < 8; ++i) g = step(false, m, n, ms);
        return g;
    }
};

int main() {
    Stream a;
    a.start();
    assert(a.window(8, 6, 90) == 2);
    a.window(3, 3, 60);
    assert(!a.p.wide);
    for (int i = 0; i < 14; ++i) a.window(8, 6, 90);
    assert(a.p.plain_left == 3);
    for (int i = 0; i < 3; ++i) a.step(true, 1, 1, 30);
    a.window(3, 2, 60);
    assert(!a.p.plain_left);
    a.window(3, 2, 60);
    assert(a.p.plain_left == 32);
    for (int count : {32, 64, 128, 256, 256}) {
        assert(a.p.plain_left == count);
        for (int i = 0; i < count; ++i) a.step(true, 1, 1, 30);
        a.window(1, 1, 45); // paid M=1 must not inflate the baseline
        assert(a.p.plain_ms == 30);
    }
    for (int i = 0; i < 256; ++i) a.step(true, 1, 1, 30);
    a.window(8, 7, 100);
    assert(!a.p.failures && !a.p.plain_left);
    a.pos -= 4;
    a.start();
    a.window(8, 1, 90);
    a.pos += 8192;
    a.start();

    Stream b;
    b.tune = true;
    b.start();
    b.window(2, 2, 58);
    assert(b.p.wide);
    b.window(8, 7, 91);
    assert(b.p.wide);
    for (int i = 0; i < 4; ++i) b.window(8, 6, 90);
    assert(!b.p.wide);
    b.window(3, 3, 51);
    assert(b.p.wide);
    b.window(8, 2, 90);
    assert(!b.p.wide && !b.p.plain_left);
    b.window(3, 1, 75);
    assert(b.p.plain_left == 32);
    puts("DFlash2 adaptive host tests passed");
}
