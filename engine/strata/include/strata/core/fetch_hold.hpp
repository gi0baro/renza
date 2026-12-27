#pragma once

namespace strata::core {

/// renza: whether a verify window's pool call holds its fetch admissions. Only the last token group of a layer's last
/// visit admits: a later group or loop pass could route the victim while the device table, patched only at a window's
/// launch, still names its slot. An earlier group is safe from a later admission: the fetch copy follows that group's
/// slot reads on the window's stream.
inline bool verify_fetch_hold(bool loop_revisit, int groups, int grp) {
    return loop_revisit || grp + 1 < groups;
}

}  // namespace strata::core
