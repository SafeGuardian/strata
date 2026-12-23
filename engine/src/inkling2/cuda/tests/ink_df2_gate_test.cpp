#include "../ink_df2_gate.hpp"
#include <cassert>
#include <limits>

using namespace strata::ink;
int main() {
    InkDf2Gate g;
    int pos = 61440;
    auto step = [&](bool plain, int n, double ms) {
        assert(g.begin(pos) == plain);
        bool decision = g.observe(pos, n, ms);
        pos += n;
        return decision;
    };
    assert(!ink_df2_floor(nullptr) && !ink_df2_floor("") && !ink_df2_floor("33"));
    assert(!ink_df2_floor("2") && !ink_df2_floor("5"));
    assert(ink_df2_floor("3") == 3 && ink_df2_floor("4") == 4);
    step(true, 1, 900);
    step(true, 1, 49);
    step(true, 1, 51);
    assert(g.plain_ms == 50);
    step(false, 3, 900);
    // Mean of ratios would lose. Ratio of totals wins, even with M1 fallbacks.
    for (int i = 0; i < 4; ++i) assert(!step(false, 1, 55));
    assert(step(false, 6, 200) && g.winning && g.spec_ms == 42);
    for (int i = 0; i < 24; ++i) step(false, 2, 102);
    assert(g.winning && g.plain_left == 2);
    step(true, 1, 50);
    step(true, 1, 50);
    for (int i = 0; i < 8; ++i) step(false, 2, 140);
    assert(!g.winning);
    for (int i = 0; i < 24; ++i) step(true, 1, 60);
    assert(g.plain_ms == 60);
    for (int i = 0; i < 5; ++i) step(false, 2, 116);
    assert(!g.winning);
    for (int i = 0; i < 24; ++i) step(true, 1, 60);
    for (int i = 0; i < 5; ++i) step(false, 4, 120);
    assert(g.winning);
    pos -= 40;
    assert(g.begin(pos) && !g.winning && !g.warm_plain);
    step(true, 1, std::numeric_limits<double>::quiet_NaN());
    assert(g.next_pos == -1);
    step(true, 1, 0);
    assert(g.next_pos == -1);
}
