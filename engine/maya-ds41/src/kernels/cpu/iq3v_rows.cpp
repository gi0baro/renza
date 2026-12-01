// src/kernels/cpu/iq3v_rows.cpp - the CPU lane's IQ3_XXS and IQ4_XS rows, second generation, and the rows of its 4-bit
// IQ2_XXS copies (Q4X): ggml-cpu's dot to the bit, faster.  ds4_iq_cpu.cpp checks each form against ggml-cpu's dot and
// takes the fastest this CPU runs (own(): g_iq3v / g_iq4v; iq_cpu_q4x_ok: g_q4xv).  Built for the baseline x86-64
// with each function's instruction set its own (GCC / Clang target attributes; MSVC: /arch:AVX2 on this file, and the
// AVX-512 forms in iq3v_rows_z.cpp under /arch:AVX512 - IQ3V_PART below), so a form runs only where the caller found
// the CPU takes it.
//
// The arithmetic is ggml's: per block the same exact int32 lanes (lane l: every 32-value chunk's values 4 l .. 4 l + 3
// times the chunk's scale), then fma(d_x d_y, lanes, acc) block by block and hsum_float_8 times the format's constant
// (IQ3_XXS 1/4, IQ4_XS 1, Q4X 1/8 as IQ2_XXS).  What differs is how a chunk's operands are made:
//  - IQ3_XXS: a block's 8 sign / scale words taken as one vector (their 7-bit fields spread to bytes, each byte's
//    parity in its bit 7 by a nibble vpshufb - ggml's ksigns_iq2xs in registers -, grouped so that one vpshufb a
//    chunk lays its four sign bytes over its 8-value groups, a bit test + 0x7F making the vpsignb operand), its scales
//    likewise; the grid by vpgatherdd (forms 1 / 2: a row at a time, a pair of chunks a step - Golden Cove's best,
//    whose gather is faster than 8 loads + blends) or by broadcasts + blends (forms 3 / 4: a call's rows one stream
//    of blocks, the signs / scales a block ahead - Zen 5's best AVX2 form); form 5 (AVX-512 VBMI BITALG VNNI): the
//    grid's level codes in 8 zmm (vpermi2w lookups, a block ahead), a pair of chunks a zmm, the signs by
//    vpmultishiftqb + vpermi2b of ksigns_iq2xs and one vpshufbitqmb mask a pair, q8 negated under it, vpdpwssd;
//  - IQ4_XS: a call's rows one stream of blocks, a chunk's values by one broadcast + vpsrlvd + and + vpshufb of
//    kvalues_iq4nl, |w| once for every token (vpabsb), the block's scales at its start; AVX-512: a pair of chunks a
//    zmm, the negatives a vpmovb2m mask;
//  - Q4X: |v| and the signed v by two vpshufb (the activation signed by v, one op a token where the earlier rows took
//    three); AVX-512: a pair of chunks a zmm (its 32 code bytes' low then high nibbles: q8's order).
// Every form gives the same bits (own_check / q4x_check against ggml-cpu's dot, and the lane's own test), so the
// choice is time only.  No Q8_K activation holds -128 (ggml's quantizer: -127 .. 127), so negating by vpsignb or a
// masked subtract never wraps differently from ggml's.

#include "maya/kernels/cpu/iq3v_rows.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include <atomic>
#include <cstdint>
#include <cstring>

#include <immintrin.h>

#if defined(__GNUC__) || defined(__clang__)
#define IQX_TARGET(s) __attribute__((target(s)))
#else
#define IQX_TARGET(s)
#endif
#define IQ_AVX2 IQX_TARGET("avx2,fma")
#define IQ3V_FI inline __attribute__((always_inline))

namespace maya::kernels::cpu::iq3v {
namespace {
inline float h2f(uint16_t h) {   // F16 -> F32, exactly
    const uint32_t s = (uint32_t) (h & 0x8000u) << 16, e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
    uint32_t b;
    if (e == 0) {
        const float f = (float) m * 5.9604644775390625e-8f;   // m 2^-24 (exact)
        std::memcpy(&b, &f, 4);
        b |= s;
    } else if (e == 31) {
        b = s | 0x7f800000u | (m << 13);
    } else {
        b = s | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}
IQ_AVX2 inline float hsum_ggml(__m256 x) {   // ggml's hsum_float_8, the same additions in the same order
    __m128 r = _mm256_extractf128_ps(x, 1);
    r = _mm_add_ps(r, _mm256_castps256_ps128(x));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    return _mm_cvtss_f32(r);
}
#define IQ3A_NS a2
#define IQ3A_ATTR IQX_TARGET("avx2,fma")
#include "iq3v_avx2.inc"
// rows [r0, r1) of format f (0 IQ3_XXS, 1 IQ4_XS, 2 Q4X), form v, NT tokens
template <int NT>
void pass(int, int, const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y, float* const* o, int r0, int r1) {
    return a2::rowsq<NT>(w, rb, nb, y, o, r0, r1);
}
void rows_f(int f, int v, const uint8_t* w, size_t rb, int n, const void* const* act, int nt, float* const* out, int r0,
            int r1) {
    const int nb = n / QK_K;
    for (int t0 = 0; t0 < nt; t0 += 4) {   // (4 tokens a pass: their accumulators stay in registers)
        const block_q8_K* y[4];
        float* o[4];
        const int c = nt - t0 < 4 ? nt - t0 : 4;
        for (int t = 0; t < c; ++t) {
            y[t] = (const block_q8_K*) act[t0 + t];
            o[t] = out[t0 + t];
        }
        switch (c) {
            case 1: pass<1>(f, v, w, rb, nb, y, o, r0, r1); break;
            case 2: pass<2>(f, v, w, rb, nb, y, o, r0, r1); break;
            case 3: pass<3>(f, v, w, rb, nb, y, o, r0, r1); break;
            default: pass<4>(f, v, w, rb, nb, y, o, r0, r1); break;
        }
    }
}
}  // namespace

void rows_q4x(int v, const uint8_t* w, size_t rb, int n, const void* const* act, int nt, float* const* out, int r0,
              int r1) {
    rows_f(2, v, w, rb, n, act, nt, out, r0, r1);
}
}  // namespace maya::kernels::cpu::iq3v

