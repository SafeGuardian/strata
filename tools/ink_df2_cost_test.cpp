#include "strata/core/ink_df2_cost.hpp"
#include <cassert>
#include <limits>

using strata::core::InkDf2Cost;

static void trial(double m4, double m8, int winner) {
    InkDf2Cost p;
    int pos = 16400;
    for (int i = 0; i < 21; ++i) {
        const int rows = p.begin(pos);
        assert(rows == (i < 7 ? 0 : i < 14 ? 4 : 8));
        const int n = rows ? rows : 3;
        const double ms = rows == 4 ? m4 : rows == 8 ? m8 : 60;
        const bool chose = p.observe(pos, n, i % 7 ? ms : 10000);
        assert(chose == (i == 20));
        pos += n;
    }
    assert(p.winner == winner);
    for (int i = 0; i < 64; ++i) {
        assert(p.begin(pos) == (winner == 1 ? 4 : winner == 2 ? 8 : 0));
        p.observe(pos++, 1, 25);
    }
    assert(p.begin(pos) == 0);
}

static void check_v2() {
    strata::core::InkDf2CostV2 p;
    const double high[] = {1,2,3,4,5,6,7,8};
    const double low[] = {1,2,3,3,3,3,3,3};
    int pos = 22000;
    for (int i = 0; i < 3; ++i) {
        assert(p.choose(pos, 4, 8, high) == 4);
        p.observe(pos, 4, 4, i ? 80 : 999);
        pos += 4;
    }
    assert(p.stats[4].ms == 80);
    assert(p.choose(pos, 4, 8, high) == 8);
    assert(p.choose(pos, 4, 8, low) == 3);
    assert(p.choose(pos, 2, 8, high) == 2);
    for (int cap = 3; cap <= 8; ++cap)
        assert(p.choose(pos, 3, cap, high) == cap);
    // Expensive wide verification must eventually lose to a narrower prefix.
    p.observe(pos, 8, 2, 300);
    pos += 2;
    assert(p.choose(pos, 4, 8, high) == 8);
    p.observe(pos, 8, 2, 300);
    pos += 2;
    assert(p.choose(pos, 4, 8, high) < 8);
    assert(p.choose(pos + 100, 4, 8, high) == 4 && p.steps == 0);
    p.observe(pos + 100, 4, 3, std::numeric_limits<double>::quiet_NaN());
    assert(p.next == -1);
    p.choose(24575, 4, 8, high);
    p.observe(24575, 4, 3, 60);
    assert(p.choose(24578, 4, 8, high) == 4 && p.steps == 0);
}

int main() {
    check_v2();
    trial(60, 130, 1);
    trial(70, 120, 2);
    trial(79, 159, 0);
    InkDf2Cost p;
    for (int i = 0; i < 7; ++i) {
        p.begin(8182 + i);
        p.observe(8182 + i, 1, 20);
    }
    assert(p.begin(8189) == 4);
    p.observe(8189, 4, 60);
    assert(p.begin(8193) == 0);
    p.observe(8193, 1, 20);
    assert(p.begin(8200) == 0 && p.cycles == 0);
    p.observe(8200, 1, std::numeric_limits<double>::quiet_NaN());
    assert(p.next == -1);
}
