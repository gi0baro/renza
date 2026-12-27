#include "strata/prefill/copy_events.hpp"

#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace strata::prefill;

static int g_fail = 0;
static void check(bool ok, const char* what) {
    if (!ok) { std::printf("FAIL: %s\n", what); ++g_fail; }
}

// STRATA_PREFILL_STAGED_SPARSE_EV: compute()'s batches over a staged layer written out the way the walk runs them, and the
// entry each batch waits on (its last staged entry).  staged_batch_events must mark exactly those.
static std::vector<char> staged_by_walk(const std::vector<bool>& st, size_t max_batch, int group) {
    std::vector<char> need(st.size(), 0);
    size_t b0 = 0;
    std::vector<size_t> slots;
    for (size_t j = 0; j < st.size(); ++j) {
        if (st[j]) slots.push_back(j);
        if (j + 1 - b0 < max_batch && (int) slots.size() < group && j + 1 < st.size()) continue;
        if (!slots.empty()) need[slots.back()] = 1;
        slots.clear();
        b0 = j + 1;
    }
    return need;
}
static std::vector<char> staged_events(const std::vector<bool>& st, size_t max_batch, int group) {
    std::vector<char> need;
    staged_batch_events(st.size(), max_batch, group, [&](size_t j) { return (bool) st[j]; }, need);
    return need;
}

int main() {
    // STRATA_PREFILL_STAGED_SPARSE_EV (staged_batch_events): the staged walk's batches close at max_batch entries, at
    // `group` staged entries or at the layer's end, and wait on their last staged entry
    {
        std::vector<bool> st(40, true);
        const auto need = staged_events(st, 128, 16);
        int n = 0;
        for (char c : need) n += c;
        check(n == 3 && need[15] && need[31] && need[39], "all staged: the 16th, the 32nd and the last");
    }
    {
        bool none = true;
        for (char c : staged_events(std::vector<bool>(50, false), 128, 16)) none = none && c == 0;
        check(none, "all resident: no event");
        check(staged_events({}, 128, 16).empty(), "empty layer");
    }
    {
        std::vector<bool> st(40);
        for (size_t j = 0; j < st.size(); ++j) st[j] = j % 2 == 0;
        const auto need = staged_events(st, 128, 16);
        check(need[30] && !need[15] && need[38], "resident entries do not count toward the group");
    }
    check(staged_events({true, true, false, false, true, false, false, false, false, true}, 4, 16) ==
              std::vector<char>({0, 1, 0, 0, 1, 0, 0, 0, 0, 1}),
          "a batch closed by max_batch waits on its last staged entry");
    check(staged_events({true, true, false, false, false}, 2, 16) == std::vector<char>({0, 1, 0, 0, 0}),
          "a last batch with nothing staged waits on nothing");
    {
        unsigned s = 12345;
        bool same = true;
        for (int it = 0; it < 2000 && same; ++it) {
            s = s * 1103515245u + 12345u;
            const size_t n = (s >> 8) % 300, mb = 1 + (s >> 4) % 140;
            const int group = 1 + (int) ((s >> 12) % 20);
            std::vector<bool> st(n);
            for (size_t j = 0; j < n; ++j) {
                s = s * 1103515245u + 12345u;
                st[j] = ((s >> 16) % 4) != 0;
            }
            same = staged_events(st, mb, group) == staged_by_walk(st, mb, group);
        }
        check(same, "staged_batch_events matches the walk on 2,000 random layers");
    }

    if (g_fail == 0) std::printf("copy_events_test: all checks passed\n");
    return g_fail == 0 ? 0 : 1;
}
