#include "../ink_df2_xlong.hpp"
#include <initializer_list>
#include <cassert>
#include <cstdio>

int main() {
    using Policy = strata::ink::InkDf2XLong;
    for (auto off : {"", "0", "11", "true"}) {
        assert(!Policy::parse(off, "4", "20").enabled);
    }
    const auto def = Policy::parse("1", nullptr, nullptr);
    assert(def.max_m == 8 && def.cost() == 0.1);
    assert(!Policy::parse(nullptr, nullptr, nullptr).enabled);
    for (auto bad : {"", "2", "9", "04", "6x", "-4", "8 "})
        assert(Policy::parse("1", bad, nullptr).max_m == 8);
    for (auto bad : {"", "9", "09", "50", "100", "20x", "-1"})
        assert(Policy::parse("1", nullptr, bad).row_pct == 10);
    auto p = Policy::parse("1", "4", "20");
    assert(p.max_m == 4 && p.cost() == 0.2);
    for (int pos : {-1, 0, 24776, 28672, 32767, 32768, 61440, 65535, 65536, 94208, 126976, 131071, 131072}) {
        for (int mask=0; mask<32; ++mask) {
            assert(p.eligible(pos, (mask & 1) ? 80 : 61, (mask & 2) ? 2 : 1,
                              mask & 4, mask & 8, mask & 16) ==
                   (pos >= 32768 && pos < 131072 && !mask));
        }
    }
    std::puts("XLONG policy passed");
}
