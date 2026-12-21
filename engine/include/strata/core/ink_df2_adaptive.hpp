#pragma once

#include <cmath>

namespace strata::core {

// One contiguous greedy stream. A paid draft that produces M=1 is still
// charged to speculation. Never use acceptance alone as a speed estimate.
struct InkDf2Adaptive {
    int next = -1;
    int plain_left = 4;
    int failures = 0;
    int slow = 0;
    double plain_ms = 0;
    bool wide = false;
    double reference = 0;
    int hold = 0;
    int cycles = 0, emitted = 0, rows = 0;
    double elapsed = 0;
    int refresh = 0;
    bool cold = true;

    bool begin(int pos) {
        if (pos != next) *this = InkDf2Adaptive{};
        return plain_left > 0;
    }

    // Returns the completed window's speedup, or zero between decisions.
    double observe(int pos, int m, int n, double ms, bool tune) {
        next = pos + n;
        if (!(ms > 0) || !std::isfinite(ms)) return 0;
        if (plain_left) {
            // Skip the first graph capture. During backoff keep following
            // changes in clock speed and attention cost.
            if (plain_left != 4 || plain_ms > 0)
                plain_ms = plain_ms > 0 ? 0.75 * plain_ms + 0.25 * ms : ms;
            --plain_left;
            return 0;
        }
        if (cold) { cold = false; return 0; }
        elapsed += ms;
        emitted += n;
        rows += m;
        if (++cycles < 8) return 0;
        const double cost = elapsed / emitted;
        const double gain = plain_ms / cost;
        const bool narrow = rows < 6 * cycles;
        cycles = emitted = rows = 0;
        elapsed = 0;
        ++refresh;

        // Compare an uncapped-confidence M=8 trial with the preceding
        // native window. Even a high acceptance rate can hide tiny M.
        if (tune && reference > 0) {
            wide = cost < reference * 0.95;
            reference = 0;
            hold = 4;
            if (!wide) return gain;  // charge no strike for the experiment
        } else if (tune && wide) {
            if (--hold <= 0 || gain < 1.03) {
                wide = false;
                hold = 0;
                return gain;  // remeasure native before backing off
            }
        } else if (tune && hold > 0) {
            --hold;
        } else if (tune && narrow) {
            reference = cost;
            wide = true;
            return gain;
        }

        if (gain >= 1.05) { slow = failures = 0; }
        else if (gain < 0.95 || ++slow >= 2) {
            plain_left = 32 << failures;
            if (failures < 3) ++failures;
            slow = refresh = hold = 0;
            wide = false;
        }
        if (refresh >= 16 && !wide) {
            plain_left = 3;
            refresh = 0;
        }
        return gain;
    }
};

}  // namespace strata::core
