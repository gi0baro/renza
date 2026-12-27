// src/dsv41/ds4_marks.hpp - maya-ds4's restore points: which one a new prompt goes back to, which of the ones a request
// asks for its read keeps, and which one gives way to a new one.  A restore point is the state at a position (the
// window rings and the compressors' partial groups; the rest of the state is indexed by position).  Besides the three a
// conversation always has (the end of its last prompt, the position before it, the anchor), the server may ask for more
// on a GEN line (marks=<pos>,... and shared=<pos>): the start of the last user message, a point near the prompt's tail,
// the end of a start that other conversations share (a system prompt and its tools).  The read stops at each to keep
// it, so a prompt that differs from the conversation after one of them - its last message edited, a new question
// after the same document, a history rendered again - goes back there instead of further.  Pure logic, no GPU
// (tests/ds4_marks_test.cpp).
#pragma once

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace strata::ds4 {

// the restore points a conversation keeps besides its three, at most (MAYA_DS4_RESTORE_POINTS is clamped to it)
constexpr int kMarksMax = 16;

// the latest of the points `at` (positions; -1: none) at or before `limit` - where the state's tokens still agree with
// the new prompt - and at or before the state's own position `pos`; the first of equal ones; -1: none
inline int latest_point(const std::vector<int64_t>& at, int64_t limit, int64_t pos) {
    int b = -1;
    for (size_t i = 0; i < at.size(); ++i)
        if (at[i] >= 0 && at[i] <= limit && at[i] <= pos && (b < 0 || at[i] > at[(size_t) b])) b = (int) i;
    return b;
}

// a kept restore point as the choice of the one to give up sees it
struct MarkUse {
    int64_t pos = 0;
    bool shared = false;
    uint64_t used = 0;   // (its last use: kept or gone back to - a clock that only grows)
};

// the restore point that gives way to a new one when a conversation holds its cap: the least recently used of those
// that are not a shared start, else the least recently used; -1: none held
inline int mark_victim(const std::vector<MarkUse>& v) {
    for (int pass = 0; pass < 2; ++pass) {
        int b = -1;
        for (size_t i = 0; i < v.size(); ++i)
            if ((pass == 1 || !v[i].shared) && (b < 0 || v[i].used < v[(size_t) b].used)) b = (int) i;
        if (b >= 0) return b;
    }
    return -1;
}

}  // namespace strata::ds4
