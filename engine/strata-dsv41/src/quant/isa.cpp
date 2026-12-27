// src/quant/isa.cpp - the CPU probe of the quant layer (own-stack phase 2).  No ggml.
#include "strata/quant/isa.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

#define STRATA_QUANT_X86 1
#include <cpuid.h>

namespace strata::quant {
namespace {

#ifdef STRATA_QUANT_X86
void cpuid(unsigned leaf, unsigned sub, unsigned r[4]) {
    __cpuid_count(leaf, sub, r[0], r[1], r[2], r[3]);
}
unsigned long long xgetbv0() {
    unsigned eax, edx;
    __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return ((unsigned long long) edx << 32) | eax;
}
#endif

// STRATA_FORCE_ISA caps the probes like the pool's own (expert_layout.cpp): avx2 = no AVX-512, avx = AVX only, sse = SSE4.2 only.
int isa_cap() {
    const char* f = std::getenv("STRATA_FORCE_ISA");
    if (f == nullptr || *f == 0) return 3;
    if (!std::strcmp(f, "avx2")) return 2;
    if (!std::strcmp(f, "avx")) return 1;
    if (!std::strcmp(f, "sse")) return 0;
    std::fprintf(stderr, "strata: STRATA_FORCE_ISA=%s is not avx2, avx or sse; ignored\n", f);
    return 3;
}

Caps probe() {
    Caps c;
#ifdef STRATA_QUANT_X86
    unsigned r[4] = {0, 0, 0, 0};
    cpuid(0, 0, r);
    const unsigned maxleaf = r[0];
    cpuid(1, 0, r);
    const unsigned ecx1 = r[2];
    c.sse42 = (ecx1 >> 20) & 1;
    const bool osxsave = (ecx1 >> 27) & 1;
    const unsigned long long xcr0 = osxsave ? xgetbv0() : 0;
    const bool ymm = (xcr0 & 6) == 6;
    c.avx = ymm && ((ecx1 >> 28) & 1);
    const bool fma = (ecx1 >> 12) & 1, f16c = (ecx1 >> 29) & 1;
    if (maxleaf >= 7) {
        cpuid(7, 0, r);
        const unsigned ebx = r[1];
        c.avx2 = c.avx && fma && f16c && ((ebx >> 5) & 1);
        c.bmi2 = (ebx >> 8) & 1;
        cpuid(7, 1, r);
        c.avx_vnni = c.avx2 && ((r[0] >> 4) & 1);
    }
    const int cap = isa_cap();
    if (cap < 2) c.avx2 = c.avx_vnni = c.bmi2 = false;
    if (cap < 1) c.avx = false;
#endif
    return c;
}

}  // namespace

const Caps& caps() noexcept {
    static const Caps c = probe();
    return c;
}

Isa best_isa() noexcept {
    const Caps& c = caps();
    if (c.avx2) return Isa::Avx2;
    if (c.avx) return Isa::Avx1;
    return Isa::Scalar;
}

Arith default_arith() noexcept {
    const Caps& c = caps();
    if (c.avx2) return Arith::Avx2;
    if (c.avx) return Arith::Avx;
    return Arith::Generic;
}

bool isa_ok(Isa i) noexcept {
    const Caps& c = caps();
    switch (i) {
        case Isa::Scalar: return true;
        case Isa::Avx1: return c.avx;
        case Isa::Avx2: return c.avx2;
    }
    return false;
}

const char* isa_name(Isa i) noexcept {
    switch (i) {
        case Isa::Scalar: return "scalar";
        case Isa::Avx1: return "avx";
        case Isa::Avx2: return "avx2";
    }
    return "?";
}

const char* arith_name(Arith a) noexcept {
    switch (a) {
        case Arith::Generic: return "generic";
        case Arith::Avx: return "avx";
        case Arith::Avx2: return "avx2";
    }
    return "?";
}

}  // namespace strata::quant
