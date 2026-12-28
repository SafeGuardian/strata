#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace strata::ink {

// Keep the 32x8 shallow-tree ABI. For a tree of <=16 nodes the unused
// rows 16..31 can hold depths 8..15. No extra graph input or H2D copy.
#ifdef __CUDACC__
__host__ __device__
#endif
constexpr int ink_chain_index(int node, int depth) {
    return node * 8 + depth + (depth >= 8 ? 128 - 8 : 0);
}

struct InkDf2Chain {
    int width = 0;
    bool trace = false;
    double threshold = 0.55;

    static InkDf2Chain parse(const char* w, const char* pct, const char* log) {
        InkDf2Chain c;
        if (!w) return c;
        if (!std::strcmp(w,"12")) c.width = 12;
        else if (!std::strcmp(w,"15")) c.width = 15;
        else if (!std::strcmp(w,"16")) c.width = 16;
        if (pct) {
            unsigned n = 0;
            if (!*pct) return {};
            for (; *pct; ++pct) {
                if (*pct < '0' || *pct > '9') return {};
                n = n*10 + unsigned(*pct-'0');
                if (n > 100) return {};
            }
            c.threshold = n / 100.;
        }
        c.trace = log && !std::strcmp(log,"1");
        return c;
    }

    static const InkDf2Chain& config() {
#if defined(STRATA_INK_PASCAL_FP32)
        static const auto c = parse(std::getenv("STRATA_INK_PASCAL_DF2_CHAIN_M"),
                                    std::getenv("STRATA_INK_PASCAL_DF2_CHAIN_PCT"),
                                    std::getenv("STRATA_INK_PASCAL_DF2_CHAIN_TRACE"));
#else
        static const InkDf2Chain c{};
#endif
        return c;
    }

    // Each call computes a full 8-position block even if we only use
    // part of it. The third block starts at +14 and ends at +21.
    int cap(int remaining, int max_emit, int tree_cap) const {
        if (remaining < 15) return 0;
        const int n = std::min(std::min(width, max_emit), std::min(tree_cap, remaining >= 22 ? 16 : 15));
        return n > 8 ? n : 0;
    }

    // Only a complete, linear, high-confidence first block is extended.
    // The drafter sees committed history and its local block. The gap is
    // masked. No speculative state is ingested here, even on failure.
    template<class Tree, class Draft>
    int extend(Tree& t, int limit, int pos, int vocab, double logp, double power, Draft draft) const {
        if (limit <= 8 || limit > width || limit > 16 || t.M != 8 ||
            !std::isfinite(logp) || logp > 0 || !std::isfinite(power) || power <= 0) return 0;
        for (int i=0; i<8; ++i)
            if (t.parent[i] != i-1 || t.depth[i] != i || t.tok[i] < 0 || t.tok[i] >= vocab) return 0;
        double prob = std::exp(logp);
        int calls = 0;
        while (t.M < limit && prob >= threshold) {
            const int leaf = t.M-1;
            int32_t ids[7]{};
            float conf[7]{};
            ++calls;
            if (!draft(t.tok[leaf], pos, pos+leaf, ids, conf)) break;
            int j = 0;
            for (; j < 7 && t.M < limit; ++j) {
                if (ids[j] < 0 || ids[j] >= vocab || !(conf[j] > 0 && conf[j] <= 1)) break;
                prob *= std::pow(double(conf[j]), power);
                if (prob < threshold) break;
                const int i = t.M++;
                t.tok[i] = ids[j];
                t.parent[i] = int8_t(i-1);
                t.depth[i] = uint8_t(i);
            }
            if (j != 7) break;
        }
        if (t.M > 8) t.build();
        return calls;
    }
};
} // namespace strata::ink
