// src/kernels/cpu/expert_layout.cpp - plan v0.3 P6: the per-layer expert table.  See the header.
#include "maya/kernels/cpu/expert_layout.hpp"

#include "maya/platform/cpu_relax.hpp"

#include <cpuid.h>

namespace maya::kernels::cpu {

#if !defined(MAYA_X86)
bool cpu_avx2_ok() { return false; }
#else
// AVX2 + FMA with the OS saving the YMM state (cpuid as cpu_avx512_ok does, so MSVC builds too): the AVX2 kernels'
// gate - a CPU without it (Sandy/Ivy Bridge) takes ggml-cpu's own kernels
bool cpu_avx2_ok() {
    static const bool ok = [] {
        unsigned r[4] = {0, 0, 0, 0};
        auto cpuid = [&](unsigned leaf, unsigned sub) {
            __cpuid_count(leaf, sub, r[0], r[1], r[2], r[3]);
        };
        cpuid(0, 0);
        if (r[0] < 7) return false;
        cpuid(1, 0);
        const unsigned ecx1 = r[2];
        if (!((ecx1 >> 27) & 1u) || !((ecx1 >> 28) & 1u) || !((ecx1 >> 12) & 1u)) return false;   // OSXSAVE, AVX, FMA
        unsigned lo = 0, hi = 0;
        __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
        const unsigned long long xcr0 = ((unsigned long long) hi << 32) | lo;
        if ((xcr0 & 0x6) != 0x6) return false;             // the OS saves the XMM and YMM state
        cpuid(7, 0);
        return ((r[1] >> 5) & 1u) != 0;                    // AVX2
    }();
    return ok;
}

#endif  // MAYA_X86

}  // namespace maya::kernels::cpu
