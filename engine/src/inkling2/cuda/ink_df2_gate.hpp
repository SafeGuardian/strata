#pragma once
#include <cmath>

namespace strata::ink {

// One sequential request. Count actual emitted tokens, including confidence
// fallbacks, and charge those fallbacks to the speculative arm.
struct InkDf2Gate {
    int next_pos = -1;
    int plain_left = 3;  // skip first cold graph, measure two warm steps
    int spec_left = 0;
    bool warm_plain = false, warm_spec = false, winning = false;
    double plain_ms = 0, spec_ms = 0, elapsed = 0;
    int tokens = 0;

    void reset() { *this = InkDf2Gate(); }

    bool begin(int pos) {
        if (pos != next_pos) reset();
        return plain_left > 0;
    }

    // Return true at a decision boundary. Never sample truncated tails.
    bool observe(int pos, int emitted, double ms) {
        if (emitted < 1 || emitted > 8 || !std::isfinite(ms) || ms <= 0 ||
            (plain_left && emitted != 1)) {
            reset();
            return false;
        }
        next_pos = pos + emitted;
        if (plain_left) {
            if (warm_plain && plain_left <= 2) elapsed += ms;
            warm_plain = true;
            if (--plain_left == 0) {
                plain_ms = elapsed / 2;
                elapsed = 0;
                spec_left = winning ? 8 : 5;
            }
            return false;
        }
        if (!warm_spec) {
            warm_spec = true;
            return false;
        }
        elapsed += ms;
        tokens += emitted;
        if (--spec_left) return false;
        spec_ms = elapsed / tokens;
        elapsed = 0;
        tokens = 0;
        // Require a 5% saving to switch on and a 5% loss to switch off.
        winning = spec_ms < plain_ms * (winning ? 1.05 : 0.95);
        // Keep checking in 8-cycle blocks on the fast path. Refresh the
        // plain baseline periodically, or after 24 plain tokens on a loss.
        if (winning && ++blocks < 4) spec_left = 8;
        else {
            plain_left = winning ? 2 : 24;
            blocks = 0;
        }
        return true;
    }
    int blocks = 0;
};

inline int ink_df2_floor(const char* s) {
    return s && (s[0] == '3' || s[0] == '4') && !s[1] ? s[0] - '0' : 0;
}
} // namespace strata::ink
