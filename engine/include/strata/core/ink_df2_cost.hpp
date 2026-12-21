#pragma once

#include <cmath>

namespace strata::core {

// One contiguous greedy stream. Arm 0 keeps the confidence gate. Arms 1
// and 2 verify a fixed prefix, including the anchor. Compare equal batches
// of cycles by total elapsed / total emitted, not by acceptance.
struct InkDf2Cost {
    int next = -1, bucket = -1;
    int arm = 0, winner = 0;
    int cycles = 0, tokens = 0, hold = 0;
    double elapsed = 0, cost[3] = {};

    int begin(int pos) {
        if (pos != next || pos / 8192 != bucket) *this = {};
        bucket = pos / 8192;
        return arm == 0 ? 0 : arm == 1 ? 4 : 8;
    }

    bool observe(int pos, int emitted, double ms) {
        if (emitted < 1 || emitted > 8 || !(ms > 0) || !std::isfinite(ms)) {
            *this = {};
            return false;
        }
        next = pos + emitted;
        if (hold) {
            if (--hold == 0) arm = 0;
            return false;
        }
        // Exclude the first cycle after switching (possible graph capture).
        if (++cycles == 1) return false;
        tokens += emitted;
        elapsed += ms;
        if (cycles < 7) return false;
        cost[arm] = elapsed / tokens;
        elapsed = 0;
        cycles = tokens = 0;
        if (++arm < 3) return false;
        const int fixed = cost[1] < cost[2] ? 1 : 2;
        winner = cost[fixed] < 0.97 * cost[0] ? fixed : 0;
        arm = winner;
        hold = 64;
        return true;
    }
};

}  // namespace strata::core
