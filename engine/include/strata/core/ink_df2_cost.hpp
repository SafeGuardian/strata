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

// Greedy DFlash2 only. The prefix array is computed once by the drafter.
// Cost is host cycle time. Calibrate confidence using recent actual progress.
struct InkDf2CostV2 {
    struct Stats {
        int seen = 0;
        double ms = 0, emitted = 0, predicted = 0;
    };
    Stats stats[9]{};
    int next = -1, bucket = -1, steps = 0;
    int selected = 0;
    double prediction = 0, unit_ms = 0;

    void reset() {
        for (int i = 0; i < 9; ++i) stats[i] = {};
        next = bucket = -1; steps = 0; selected = 0; prediction = 0; unit_ms = 0;
    }

    static double units(int m) { return 4.0 + m; }  // fixed overhead + marginal row prior

    double rate(int m, double expected) const {
        const auto& s = stats[m];
        const double prior = units(m) * unit_ms;
        const double time = s.seen >= 2 ? s.ms : prior;
        // Two pseudo-tokens shrink noisy ratios towards 1.
        const double gain = (s.emitted + 2.0) / (s.predicted + 2.0);
        const double adjusted = 1.0 + (expected - 1.0) * gain;
        return (adjusted > m ? m : adjusted) / time;
    }

    int choose(int pos, int native, int cap, const double* prefix) {
        if (next != pos || bucket != pos / 8192) reset();
        bucket = pos / 8192;
        selected = native;
        if (steps >= 3 && unit_ms > 0 && native >= 3) {
            double best = rate(native, prefix[native - 1]);
            int probe = 0;
            double probe_rate = 0;
            for (int m = 3; m <= cap; ++m) {
                const double r = rate(m, prefix[m - 1]);
                if (r > best) { selected = m; best = r; }
                if (stats[m].seen < 2 && r > probe_rate) { probe = m; probe_rate = r; }
            }
            // Only probe plausible alternatives, at most once per 16 cycles.
            if (steps % 16 == 0 && probe && probe_rate >= 0.94 * best) selected = probe;
            else if (best < 1.03 * rate(native, prefix[native - 1])) selected = native;
        }
        prediction = prefix[selected - 1];
        return selected;
    }

    void observe(int pos, int m, int n, double ms) {
        if (m < 1 || m > 8 || m != selected || n < 1 || n > m ||
            !(ms > 0) || !std::isfinite(ms)) {
            reset();
            return;
        }
        next = pos + n;
        ++steps;
        auto& s = stats[m];
        if (++s.seen == 1) return;  // possible new graph capture
        const double alpha = s.seen == 2 ? 1.0 : 0.25;
        s.ms += alpha * (ms - s.ms);
        s.emitted += alpha * (n - s.emitted);
        s.predicted += alpha * (prediction - s.predicted);
        const double unit = ms / units(m);
        unit_ms += (unit_ms > 0 ? 0.125 : 1.0) * (unit - unit_ms);
    }
};

}  // namespace strata::core
