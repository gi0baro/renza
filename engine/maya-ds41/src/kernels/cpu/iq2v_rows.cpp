// src/kernels/cpu/iq2v_rows.cpp - the CPU lane's IQ2_XXS and IQ2_S rows, second generation: ggml-cpu's dot to the
// bit, a third to a half faster than the lane's earlier rows.  ds4_iq_cpu.cpp checks each form against ggml-cpu's dot
// and takes the fastest this CPU runs (own(): g_iq2v / g_iq2sv).  Built for the baseline x86-64 with each function's
// instruction set its own (GCC / Clang target attributes; MSVC: /arch:AVX2 on this file, for its VEX encodings, and
// the AVX-512 form in iq2v_rows_z.cpp under /arch:AVX512 - IQ2V_PART below), so a form runs only where the caller
// found the CPU takes it.
//
// The arithmetic is ggml's: per block the same exact int32 lanes (lane l: every 32-value chunk's values 4 l .. 4 l + 3,
// |grid| x sign(q8), times the chunk's 2 s + 1), then fma(d_x d_y, lanes, acc) block by block and hsum_float_8 x 1/8.
// What differs is how a chunk's operands are made:
//  - a block's eight sign words are taken as one vector: their 7-bit fields spread to bytes, each byte's parity put in
//    its bit 7 by a nibble vpshufb (ggml's ksigns_iq2xs, in registers), the bytes grouped so that one vpshufb a chunk
//    lays its four sign bytes over its four 8-value groups, a bit test + 0x7F making the vpsignb operand;
//  - the scales likewise, a block at a time;
//  - all of that one block ahead (software-pipelined: the chunks never wait on its chain), and a call's rows run as
//    one stream of blocks (a row's blocks follow the one before's in the file);
//  - the grid by broadcast loads + blends (tab4), its indices by shifts or byte loads.
// Forms (g_iq2v): 1 AVX2, byte-load indices, scales stored a block ahead and broadcast by a load (Golden Cove's best:
// its three vector ports are the limit); 2 AVX2 + AVX-VNNI, shifted indices, scales by vpshufb, vpdpwssd (Zen 5's
// best AVX2 form); 3 AVX-512 (F BW VL DQ VBMI BITALG VNNI): a pair of chunks a zmm, the fields by vpmultishiftqb, the
// sign bytes by vpermi2b from ksigns_iq2xs, a pair's 64 sign bits one vpshufbitqmb, q8 negated under that mask, the
// scales one vpermb a pair (the zmm's two halves - one chunk each - added at the block's end: ggml's lanes).
// Every form gives the same bits (own_check against ggml-cpu's dot, and the lane's own test), so the choice is time only.

#include "maya/kernels/cpu/iq2v_rows.hpp"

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
// AVX-VNNI's intrinsics: GCC 11, Clang 12, MSVC 2022 (as ds4_gguf_cpu.cpp's MXFP4 tier)

namespace maya::kernels::cpu::iq2v {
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
inline uint32_t u32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}
IQ_AVX2 inline float hsum_ggml(__m256 x) {   // ggml's hsum_float_8, the same additions in the same order
    __m128 r = _mm256_extractf128_ps(x, 1);
    r = _mm_add_ps(r, _mm256_castps256_ps128(x));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    return _mm_cvtss_f32(r);
}
IQ_AVX2 inline __m256i bq(const void* p) { return _mm256_castpd_si256(_mm256_broadcast_sd((const double*) p)); }
IQ_AVX2 inline __m256i tab4(const uint64_t* t, unsigned a, unsigned b, unsigned c, unsigned d) {   // t[a] t[b] t[c] t[d]
    return _mm256_blend_epi32(_mm256_blend_epi32(bq(t + a), bq(t + b), 0x0C), _mm256_blend_epi32(bq(t + c), bq(t + d), 0xC0),
                              0xF0);
}
}  // namespace
}  // namespace maya::kernels::cpu::iq2v

namespace maya::kernels::cpu::iq2v {
namespace {

constexpr int kPos[8] = {0, 1, 4, 5, 2, 3, 6, 7};   // chunk c's place in the block's sign-word vector (shufps order)
struct Tabs {
    alignas(64) uint8_t ctrl[8][32];   // chunk c: its four sign bytes over its 8-value groups (vpshufb of T)
    alignas(64) uint8_t hctl[4][32];   // place k of a lane: the high half of its dword over the lane (scales, form 2)
    constexpr Tabs() : ctrl(), hctl() {
        for (int c = 0; c < 8; ++c)
            for (int b = 0; b < 32; ++b) ctrl[c][b] = (uint8_t) (2 * kPos[c] + ((b & 15) < 8 ? 0 : 1));
        for (int k = 0; k < 4; ++k)
            for (int b = 0; b < 32; ++b) hctl[k][b] = (uint8_t) (4 * k + 2 + (b & 1));
    }
};
constexpr Tabs kT{};

#define IQ2V_FI inline __attribute__((always_inline))
#define IQ2A_NS a2
#define IQ2A_ATTR IQX_TARGET("avx2,fma")
#include "iq2v_avx2.inc"
#undef IQ2V_FI

// rows [r0, r1) of form v for nt tokens, 4 a pass (act: Q8_K rows of n values): v 1-3 IQ2_XXS's forms, 11-13 IQ2_S's
template <int NT>
void pass(int, const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y, float* const* o, int r0, int r1) {
    return a2::rows2<NT, 1, 1>(w, rb, nb, y, o, r0, r1);
}
}  // namespace

void rows(int v, const uint8_t* w, size_t rb, int n, const void* const* act, int nt, float* const* out, int r0,
                 int r1) {
    const int nb = n / QK_K;
    for (int t0 = 0; t0 < nt; t0 += 4) {
        const block_q8_K* y[4];
        float* o[4];
        const int c = nt - t0 < 4 ? nt - t0 : 4;
        for (int t = 0; t < c; ++t) {
            y[t] = (const block_q8_K*) act[t0 + t];
            o[t] = out[t0 + t];
        }
        switch (c) {
            case 1: pass<1>(v, w, rb, nb, y, o, r0, r1); break;
            case 2: pass<2>(v, w, rb, nb, y, o, r0, r1); break;
            case 3: pass<3>(v, w, rb, nb, y, o, r0, r1); break;
            default: pass<4>(v, w, rb, nb, y, o, r0, r1); break;
        }
    }
}

}  // namespace maya::kernels::cpu::iq2v

