#pragma once

#include <cstdlib>
#include <cstring>

namespace strata::ink {

// Host-side policy for the single-slot DFlash2 chain. Only the target's
// global attention grows with position. DFlash2 itself uses a 2048 ring.
struct InkDf2XLong {
    bool enabled = false;
    int max_m = 8;         // anchor included, confidence can still choose fewer
    int row_pct = 10;      // cost in percent of one plain step, not a measured time

    static InkDf2XLong parse(const char* on, const char* rows, const char* pct) {
        InkDf2XLong p;
        p.enabled = on && !std::strcmp(on, "1");
        if (rows && rows[0] >= '3' && rows[0] <= '8' && !rows[1])
            p.max_m = rows[0] - '0';
        if (pct && pct[0] >= '1' && pct[0] <= '4' && pct[1] >= '0' && pct[1] <= '9' && !pct[2])
            p.row_pct = 10 * (pct[0] - '0') + (pct[1] - '0');
        return p;
    }

    static InkDf2XLong from_env() {
        return parse(std::getenv("STRATA_INK_PASCAL_DF2_XLONG"),
                     std::getenv("STRATA_INK_PASCAL_DF2_XLONG_MAX_M"),
                     std::getenv("STRATA_INK_PASCAL_DF2_XLONG_ROW_PCT"));
    }

    bool eligible(int pos, int cc, int slots, bool split, bool host_experts,
                  bool host_kv) const {
        return enabled && pos >= 32768 && pos < 131072 && cc == 61 &&
               slots == 1 && !split && !host_experts && !host_kv;
    }

    double cost() const { return double(row_pct) / 100.0; }
};

} // namespace strata::ink
