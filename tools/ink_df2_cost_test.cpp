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

int main() {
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
