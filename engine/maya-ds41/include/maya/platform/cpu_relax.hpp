// include/maya/platform/cpu_relax.hpp - the spin-wait hint and the store fence, per architecture.
//
// x86: `_mm_pause` and `_mm_sfence` (the fence orders the write-combining stores into pinned host memory before
// the doorbell the GPU polls).  aarch64: `yield` and `dmb oshst` - the outer-shareable store barrier is what
// makes host stores visible to a coherent device (GB10 / Grace NVLink-C2C) before a later store.
#pragma once

#include <immintrin.h>
#define MAYA_X86 1
inline void maya_cpu_pause() { _mm_pause(); }
inline void maya_store_fence() { _mm_sfence(); }
