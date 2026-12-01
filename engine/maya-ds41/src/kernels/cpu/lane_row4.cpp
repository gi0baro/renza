// src/kernels/cpu/glm_lane_row4.cpp - the glm-dsa port B14.9: the CPU expert lane's lockstep 4-row decode GEMV - its
// switch, its CPU check and the two hooks native_expert.cpp calls at nt = 1.  See
// include/maya/kernels/cpu/glm_lane_row4.hpp for the contract; the kernels are in glm_lane_row4_avx2.cpp.
//
// Two files, because native_expert.cpp calls the hooks on every one-token step of every model whose rows its own
// kernels do not take, with the lane on or off - on a CPU without AVX, every such step.  This file is compiled like
// native_expert.cpp (no AVX flags), so there the hooks' checks and their "no" are plain x86-64 code.  (While the hooks
// sat in the AVX2-compiled file, GCC saved lane_row4_gu's float argument with vmovss before its first check: an illegal
// instruction on a CPU without AVX, with the lane off.)  glm_lane_row4_avx2.cpp is entered only through
// row4x86::kernel(), and only after cpu_ok() below has said yes.
//
// Builds (cmake/glm_dsa.d/70-glm-lane-row4.cmake): every native-experts build compiles this file.  x86-64 builds also
// get the kernels, with MAYA_GLM_LANE_ROW4_KERNELS defined on both files (a CMake option, ON by default).  Every other
// build - aarch64 (DGX Spark / Grace), ppc64le (IBM AC922), or x86-64 with -DMAYA_GLM_LANE_ROW4_KERNELS=OFF - compiles
// the no-lane branch at the end: no type has a 4-row kernel, the lane is never on and both hooks return false, so
// native_expert.cpp's nt = 1 loops run ggml's vec_dot as they did before the port.
#include "maya/kernels/cpu/lane_row4.hpp"


#include "lane_row4_x86.hpp"
#include "maya/kernels/cpu/expert_layout.hpp"

#include "ggml.h"
#include "ggml-cpu.h"

#include <cpuid.h>

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <strings.h>
#include <limits>

namespace maya::kernels::cpu {
namespace {

using row4x86::Kernel;
using row4x86::kQK;

// F16C, from CPUID leaf 1 (the kernels convert their fp16 scales with VCVTPH2PS; cpu_avx2_ok() asks for AVX, AVX2, FMA
// and the OS's YMM state, not for F16C: every AVX2 CPU has it, a virtual machine can still hide it)
bool cpu_f16c_ok() {
    unsigned r[4] = {0, 0, 0, 0};
    __cpuid_count(1, 0, r[0], r[1], r[2], r[3]);
    return ((r[2] >> 29) & 1u) != 0;
}

// The kernels may run: this CPU has AVX2 + FMA + F16C and the OS saves the YMM state (CPUID, asked from this file,
// which any x86-64 runs), and ggml-cpu was built with the __AVX2__ path the kernels reproduce bit for bit (its fmadd
// and F16C).  Nothing in glm_lane_row4_avx2.cpp runs before this has said yes.
bool cpu_ok() {
    static const bool ok =
        cpu_avx2_ok() && cpu_f16c_ok() && ggml_cpu_has_avx2() && ggml_cpu_has_fma() && ggml_cpu_has_f16c();
    return ok;
}


}  // namespace

bool row4_supported(int type) {
    if (!cpu_ok() || row4x86::kernel(type) == nullptr) return false;
    const ggml_type_traits_cpu* t = ggml_get_type_traits_cpu((ggml_type) type);
    if (t == nullptr || t->vec_dot_type != GGML_TYPE_Q8_K) return false;
    return true;
}

void row4_rows(int type, int n, const uint8_t* w, size_t row_bytes, const void* q8, float* out, int r0, int r1) {
    const Kernel k = row4x86::kernel(type);
    int r = r0;
    for (; r + 4 <= r1; r += 4) {
        const uint8_t* rows[4] = {w + (size_t) r * row_bytes, w + (size_t) (r + 1) * row_bytes,
                                  w + (size_t) (r + 2) * row_bytes, w + (size_t) (r + 3) * row_bytes};
        k(n / kQK, rows, (const uint8_t*) q8, out + r);
    }
    if (r < r1) {
        const ggml_vec_dot_t dot = ggml_get_type_traits_cpu((ggml_type) type)->vec_dot;
        for (; r < r1; ++r) dot(n, out + r, 0, w + (size_t) r * row_bytes, 0, q8, 0, 1);
    }
}

bool lane_row4_on() {
    static const bool env = [] {
        const char* name = "MAYA_LANE_ROW4";
        const char* v = std::getenv(name);
        if (v == nullptr || *v == '\0') return true;
        if (strcasecmp(v, "on") == 0 || strcasecmp(v, "true") == 0 || strcasecmp(v, "yes") == 0) return true;
        if (strcasecmp(v, "off") == 0 || strcasecmp(v, "false") == 0 || strcasecmp(v, "no") == 0) return false;
        char* end = nullptr;
        errno = 0;
        const long long n = std::strtoll(v, &end, 10);
        if (end != v && *end == '\0' && errno != ERANGE) return n != 0;
        std::fprintf(stderr, "maya: %s=\"%s\" is not a switch value (1/0, on/off, true/false, yes/no): on (the default)\n",
                     name, v);
        return true;   // (default on: bit-identical, faster)
    }();
    return env;
}

bool lane_row4_gu(const NativeFmt& f, const uint8_t* gate_base, const uint8_t* up_base, const void* act, float* ff,
                  int r0, int r1, float swiglu_limit) {
    if (!lane_row4_on() || !row4_supported(f.gu_type)) return false;
    const Kernel k = row4x86::kernel(f.gu_type);
    const ggml_vec_dot_t dot = ggml_get_type_traits_cpu((ggml_type) f.gu_type)->vec_dot;
    const int n = (int) f.n_embd, nb = n / kQK;
    const bool clamp = swiglu_limit != std::numeric_limits<float>::infinity();
    // the same per-row finish as native_gu_rows_split
    auto finish = [&](float g, float u) {
        if (clamp) {
            g = std::fmin(g, swiglu_limit);
            u = std::fmin(std::fmax(u, -swiglu_limit), swiglu_limit);
        }
        return (g / (1.f + std::exp(-g))) * u;
    };
    int r = r0;
    for (; r + 4 <= r1; r += 4) {
        const uint8_t* gr[4] = {gate_base + (size_t) r * f.gu_row, gate_base + (size_t) (r + 1) * f.gu_row,
                                gate_base + (size_t) (r + 2) * f.gu_row, gate_base + (size_t) (r + 3) * f.gu_row};
        const uint8_t* ur[4] = {up_base + (size_t) r * f.gu_row, up_base + (size_t) (r + 1) * f.gu_row,
                                up_base + (size_t) (r + 2) * f.gu_row, up_base + (size_t) (r + 3) * f.gu_row};
        float g[4], u[4];
        k(nb, gr, (const uint8_t*) act, g);
        k(nb, ur, (const uint8_t*) act, u);
        for (int q = 0; q < 4; ++q) ff[r + q] = finish(g[q], u[q]);
    }
    for (; r < r1; ++r) {
        float g = 0.f, u = 0.f;
        dot(n, &g, 0, gate_base + (size_t) r * f.gu_row, 0, act, 0, 1);
        dot(n, &u, 0, up_base + (size_t) r * f.gu_row, 0, act, 0, 1);
        ff[r] = finish(g, u);
    }
    return true;
}

bool lane_row4_down(const NativeFmt& f, const uint8_t* down_base, const void* hq, float* out, int r0, int r1) {
    if (!lane_row4_on() || !row4_supported(f.d_type)) return false;
    row4_rows(f.d_type, (int) f.n_ff, down_base, f.d_row, hq, out, r0, r1);
    return true;
}

}  // namespace maya::kernels::cpu

