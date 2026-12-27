// include/strata/prefill/copy_events.hpp - which expert copies of a prompt walk get a "copied" event (#4005).
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::prefill {

/// STRATA_PREFILL_STAGED_SPARSE_EV: which entries of a staged layer on the fused group entry (fz_staged) record their
/// "copied" event.  compute() runs the layer's entries [0, n) in batches: a batch closes at `max_batch` entries, at `group`
/// staged entries, or at the layer's last entry, and the compute stream waits once per batch, on the event of its last
/// staged entry (the copy stream is in order, so that event covers the batch's earlier copies).  `staged(j)` says whether
/// entry j is copied into a staging slot (a resident expert is not).  `need` gets n flags: 1 for each batch's last staged
/// entry, 0 elsewhere (a batch with no staged entry waits on nothing).
template <class Staged>
inline void staged_batch_events(size_t n, size_t max_batch, int group, Staged staged, std::vector<char>& need) {
    need.assign(n, 0);
    size_t b0 = 0;           // the open batch's first entry
    int nst = 0;             // its staged entries
    int64_t last_st = -1;    // its last staged entry
    for (size_t j = 0; j < n; ++j) {
        if (staged(j)) {
            ++nst;
            last_st = (int64_t) j;
        }
        if (j + 1 - b0 < max_batch && nst < group && j + 1 < n) continue;
        if (last_st >= 0) need[(size_t) last_st] = 1;
        b0 = j + 1;
        nst = 0;
        last_st = -1;
    }
}

}  // namespace strata::prefill
