// include/strata/prefill/share_own_rule.hpp - whether a prompt layer on which the CPU share took experts (rows_cpu > 0) may still use the staged fused entry.
//
// The share carves the CPU experts' rows out as the LAST block of the layer's rows (m.off, `rows_local` already net of them, `order` without them).
// The entry's row counts, bounds, scratch and destinations all come from `order` / `off` / `cnt`, never from T * K (T * K only bounds the tile count).
// The CPU's rows are written into Dm after the walk and never by the GPU.
//
// renza: STRATA_PF_SHARE_OWN=0 sends the GPU experts of a shared layer to FP16. Unset or 1 keeps the staged fused entry in this build without MMQ.
#pragma once

#include <cstdint>

namespace strata::prefill {

/// STRATA_PF_SHARE_OWN asked for on: only "1".
inline bool share_own_switch(const char* env) { return env != nullptr && env[0] == '1' && env[1] == '\0'; }
/// STRATA_PF_SHARE_OWN asked for off: only "0".
inline bool share_own_off(const char* env) { return env != nullptr && env[0] == '0' && env[1] == '\0'; }

/// May a layer with `rows_cpu` rows on the CPU still use the staged fused entry?  Always when the CPU took none.
inline bool share_layer_keeps_own_kernels(bool own_only_build, const char* env, int64_t rows_cpu) {
    if (rows_cpu == 0) return true;
    if (share_own_off(env)) return false;
    if (share_own_switch(env)) return true;
    return own_only_build;
}

}  // namespace strata::prefill
