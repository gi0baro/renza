// include/maya/kernels/cpu/glm_lane_row4.hpp - the glm-dsa port B14.9: lockstep 4-row CPU decode GEMV for the
// CPU expert lane over UNCHANGED GGUF rows (ik_llama.cpp's R4 idea without the repack).
//
// One Q8_K activation chunk (32 values) is loaded once and multiplied into four weight rows; the four rows keep
// their own accumulators and are reduced together at the end (one 4x4 transpose).  AVX2 + FMA only: no VNNI, no
// VBMI, so the Xeon Gold 6138 runs it.
//
// Bit-exactness contract: for every supported type the per-row result equals ggml-cpu's AVX2 vec_dot (the one the
// lane's nt = 1 path calls) bit for bit.  Each row reproduces ggml's int32 lane sums exactly (same maddubs / madd
// operands per 16-bit lane, so the same saturation and the same lane assignment; int32 adds are exact modulo 2^32,
// so their order is free), the same per-block float fmadd chain per lane, the same horizontal reduction order and
// the same final scale.  Supported only when ggml-cpu itself was compiled with AVX2 (ggml_cpu_has_avx2()), since
// that is the path being matched; anything else reports unsupported and the caller keeps ggml's vec_dot.
//
// Types: Q2_K (10), Q3_K (11), IQ2_XXS (16), IQ2_XS (17), IQ3_XXS (18), IQ1_S (19), IQ2_S (22), IQ4_XS (23); all
// against Q8_K.  IQ1_S's scalar delta term is matched in whichever form ggml-cpu's compiler gave it (one fmaf or a
// multiply and an add), found once by a probe against ggml's vec_dot; neither form matching leaves IQ1_S unsupported.
//
// Builds: every native-experts build has these functions (src/kernels/cpu/glm_lane_row4.cpp, compiled for any CPU of
// its architecture: on x86-64 the kernels, glm_lane_row4_avx2.cpp, run only after its CPUID check for AVX2 + FMA +
// F16C).  The kernels are x86-64 only (the CMake option MAYA_GLM_LANE_ROW4_KERNELS, ON by default).  Without them -
// aarch64 (DGX Spark / Grace), ppc64le (IBM AC922), or the option OFF - row4_supported() is false for every type,
// row4_iq1s_form() is -1, lane_row4_on() is false whatever MAYA_GLM_LANE_ROW4 says, lane_row4_types() is 0 and both
// hooks return false (row4_dot / row4_rows, which require row4_supported(), abort).
#pragma once

#include "maya/kernels/cpu/native_expert.hpp"

#include <cstddef>
#include <cstdint>

namespace maya::kernels::cpu {

/// True when `ggml_type` has a row4 kernel AND this CPU / this ggml-cpu build can run it bit-exactly.
bool row4_supported(int ggml_type);

/// out[r] = row r . q8 for r in [r0, r1), row r at w + r * row_bytes: groups of four through the row4 kernel, the
/// (r1 - r0) % 4 rows left over through ggml-cpu's vec_dot.  Requires row4_supported(type).
void row4_rows(int ggml_type, int n, const uint8_t* w, size_t row_bytes, const void* q8, float* out, int r0, int r1);


/// Hooks for native_gu_rows_split / native_down_rows_split at nt = 1: when the switch is on, the type is in the
/// mask and both the type and the CPU are supported they compute rows [r0, r1) exactly as the ggml path would and
/// return true; otherwise they return false and the caller runs its own loop.
bool lane_row4_gu(const NativeFmt& f, const uint8_t* gate_base, const uint8_t* up_base, const void* act, float* ff,
                  int r0, int r1, float swiglu_limit);
bool lane_row4_down(const NativeFmt& f, const uint8_t* down_base, const void* hq, float* out, int r0, int r1);

}  // namespace maya::kernels::cpu
