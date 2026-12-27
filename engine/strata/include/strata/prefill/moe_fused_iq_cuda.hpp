#pragma once

#include "strata/core/geometry.hpp"
#include "strata/prefill/moe_fused_iq.hpp"   // renza: shared Batch and NativeGeom

namespace strata::prefill::fused {

/// The compiled geometry's widths the expert kernels are written for: the hidden width (the K of gate/up, the rows of
/// down), the expert width (the K of down, half the rows of gate/up) and the gate/up rows.  Flash-Next: 2560, 640, 1280.
constexpr int kMoeEmbd = (int) strata::core::kCompiledGeometry.n_embd;
constexpr int kMoeFF = (int) strata::core::kCompiledGeometry.n_ff;
constexpr int kMoeGuRows = 2 * kMoeFF;
constexpr int kBatchRoom = 512;

/// Batch with room for kBatchRoom experts (e1 - e0 <= kBatchRoom): only the opt-in launches of STRATA_PF_BATCH above
/// kMaxBatch on the native NT = 256 or warp-specialized kernels (moe_fused_iq.hpp, native_wide()) take it; every other
/// launch takes Batch.
struct WideBatch {
    int e0 = 0, e1 = 0;
    const uint8_t* blob[kBatchRoom] = {};
};

/// The NT = 256 kernels (STRATA_PF_FUSED_NT=256 or _F16=1) or the warp-specialized kernel (STRATA_PF_FUSED_WS=1) are
/// set up on the current device: experts_native takes a WideBatch (STRATA_PF_BATCH up to kBatchRoom experts a launch).
bool native_wide();
/// Launches of experts_native that took the unstaged 64-row kernel because the weight-staging check failed (an expert blob not in device memory, or an odd address / row / offset):
/// 0 in every default configuration; 0 in a HIP build (no staging kernels).  The first such launch logs one line to stderr; the process does not exit.  For the GPU test.
int staged_blob_fallbacks();
/// experts_native() of a WideBatch, on the NT = 256 kernels or the warp-specialized kernel; only when native_wide().
void experts_native(const WideBatch& b, const NativeGeom& g, int n_expert, int64_t n, const void* scratch, const void* xa,
                    const int32_t* src, void* ha, float* dm, void* stream);

}  // namespace strata::prefill::fused
