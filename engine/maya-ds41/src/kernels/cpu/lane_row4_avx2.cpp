// src/kernels/cpu/glm_lane_row4_avx2.cpp - the glm-dsa port B14.9: the lockstep 4-row decode GEMV kernels of the CPU
// expert lane (AVX2 + FMA + F16C).  See include/maya/kernels/cpu/glm_lane_row4.hpp for the contract.
//
// x86-64 only: cmake/glm_dsa.d/70-glm-lane-row4.cmake builds this file with the AVX2 flags and
// MAYA_GLM_LANE_ROW4_KERNELS where MAYA_CPU_X86 holds (and the option of that name is ON).  Every instruction here
// may be AVX2, so nothing in it runs before glm_lane_row4.cpp's CPU check has passed: that file (the switch, the check
// and the two hooks native_expert.cpp calls on every decode step) is compiled for any x86-64 and only then asks
// row4x86::kernel() for a kernel (glm_lane_row4_x86.hpp).
//
// Structure (after ik_llama.cpp's R4 kernels, iqk_gemm_iquants.cpp / iqk_gemm_kquants.cpp, MIT, without the row
// repack, so the GGUF rows are used as they are): per 32-value chunk the Q8_K activation is loaded once and the four
// rows each decode their own grid / signs / scales against it into their own int32 accumulator; per 256-value
// super-block each row does one fmadd; the four rows' 8-lane accumulators are reduced together.
//
// Exactness against ggml-cpu (ggml/src/ggml-cpu/arch/x86/quants.c, the __AVX2__ branches of ggml_vec_dot_*_q8_K):
//  - the int16 products come from the same maddubs operands per 16-bit lane (grid bytes x signed Q8 bytes, the sign
//    applied with vpsignb, which equals ggml's xor/sub form for every int8 including -128), the same madd scale
//    vectors, so every int32 lane receives the same terms (int32 adds are exact mod 2^32: order is free);
//  - per super-block and lane the same float op: acc = fma(d, (float) sumi, acc), d = fp16(x.d) * y.d (and for Q2_K
//    first acc = fma(-y.d * fp16(x.dmin), (float) madd(mins, bsums), acc));
//  - the same horizontal order ((x0+x4)+(x2+x6)) + ((x1+x5)+(x3+x7)) and the same final scale (0.125 / 0.25 / none);
//  - IQ1_S's scalar delta term (accum1 += d * sumi1 per super-block, then hsum + IQ1S_DELTA * accum1) in the form
//    this ggml-cpu was compiled to (one fmaf or a multiply and an add), picked once by a probe (iq1s_form).
// The file is compiled with -ffp-contract=off so the compiler cannot fuse anything ggml does not.
#include "lane_row4_x86.hpp"


#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include <immintrin.h>

#include <cmath>
#include <cstring>

namespace maya::kernels::cpu {
namespace {

using row4x86::kQ8K;   // block_q8_K: float d, int8 qs[256], int16 bsums[16]

inline float h2f(const uint8_t* p) {
    uint16_t h;
    std::memcpy(&h, p, 2);
    return _cvtsh_ss(h);
}
inline float f32(const uint8_t* p) {
    float v;
    std::memcpy(&v, p, 4);
    return v;
}
inline uint32_t u32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}
inline uint16_t u16(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}
inline __m256i ld(const void* p) { return _mm256_loadu_si256((const __m256i*) p); }

// keven_signs_q2xs: one u64 per 7-bit sign index, byte k = 0xFF (-1) when bit k of ksigns_iq2xs[i] is set (the 8th
// bit is the parity), 0x01 otherwise.  Built on first use (the file is compiled for AVX2; no static initializer).
struct EvenSigns {
    uint64_t v[128];
    EvenSigns() {
        for (int i = 0; i < 128; ++i) {
            uint64_t r = 0;
            for (int k = 0; k < 8; ++k) r |= (uint64_t) (((ksigns_iq2xs[i] >> k) & 1) ? 0xFF : 0x01) << (8 * k);
            v[i] = r;
        }
    }
};
inline const uint64_t* even_signs() {
    static const EvenSigns t;
    return t.v;
}


// four 8-lane accumulators -> four row sums, each in ggml's hsum_float_8 order
inline void reduce4(const __m256 acc[4], float scale, bool scaled, float out[4]) {
    __m128 s0 = _mm_add_ps(_mm256_extractf128_ps(acc[0], 1), _mm256_castps256_ps128(acc[0]));
    __m128 s1 = _mm_add_ps(_mm256_extractf128_ps(acc[1], 1), _mm256_castps256_ps128(acc[1]));
    __m128 s2 = _mm_add_ps(_mm256_extractf128_ps(acc[2], 1), _mm256_castps256_ps128(acc[2]));
    __m128 s3 = _mm_add_ps(_mm256_extractf128_ps(acc[3], 1), _mm256_castps256_ps128(acc[3]));
    _MM_TRANSPOSE4_PS(s0, s1, s2, s3);   // s_m = lane m (= x_m + x_{m+4}) of rows 0..3
    __m128 r = _mm_add_ps(_mm_add_ps(s0, s2), _mm_add_ps(s1, s3));
    if (scaled) r = _mm_mul_ps(_mm_set1_ps(scale), r);
    _mm_storeu_ps(out, r);
}

// ---- shared building blocks.  Port 5 (the one shuffle port on Skylake-SP) is what ggml's kernels saturate: its
// set_epi64x / set1_epi16 from scalars are vmovq + vpinsrq + vinserti128 and vmovd + vpbroadcastw.  Here table
// rows are fetched with load-only broadcasts and merged with vpblendd (ports 0/1/5), and per-chunk scales are
// broadcast from a small per-row array in memory, so the lockstep rows mostly leave port 5 to the scale shuffles.

// four u64 table entries -> set_epi64x(t[i3], t[i2], t[i1], t[i0])
inline __m256i tab4(const uint64_t* t, unsigned i0, unsigned i1, unsigned i2, unsigned i3) {
    const __m256i a = _mm256_set1_epi64x((long long) t[i0]), b = _mm256_set1_epi64x((long long) t[i1]);
    const __m256i c = _mm256_set1_epi64x((long long) t[i2]), d = _mm256_set1_epi64x((long long) t[i3]);
    return _mm256_blend_epi32(_mm256_blend_epi32(a, b, 0x0C), _mm256_blend_epi32(c, d, 0xC0), 0xF0);
}
// ggml's get_scale_shuffle_k4(c): within each 128-bit half, int16 lane c (half 0: the low-nibble scale of 32-value
// chunk c, half 1: its high-nibble scale) to every int16 lane
alignas(32) const uint8_t kShufK4[8][32] = {
#define K4(c) {2 * c, 2 * c + 1, 2 * c, 2 * c + 1, 2 * c, 2 * c + 1, 2 * c, 2 * c + 1, 2 * c, 2 * c + 1, 2 * c, 2 * c + 1, \
               2 * c, 2 * c + 1, 2 * c, 2 * c + 1, 2 * c, 2 * c + 1, 2 * c, 2 * c + 1, 2 * c, 2 * c + 1, 2 * c, 2 * c + 1, \
               2 * c, 2 * c + 1, 2 * c, 2 * c + 1, 2 * c, 2 * c + 1, 2 * c, 2 * c + 1}
    K4(0), K4(1), K4(2), K4(3), K4(4), K4(5), K4(6), K4(7)
#undef K4
};
inline __m256i ldc(const uint8_t (&m)[32]) { return _mm256_load_si256((const __m256i*) m); }

// 8 nibble-pair scale bytes -> int16 lanes 0-7 = 2*lo+1 of bytes 0-7, lanes 8-15 = 2*hi+1 (ggml's IQ2_S scales16;
// IQ2_XS's unpacklo form, shuffled with get_scale_shuffle, picks the same values per chunk)
inline __m256i scales16(const uint8_t* sc) {
    const __m128i v = _mm_loadl_epi64((const __m128i*) sc);
    const __m128i m4 = _mm_set1_epi8(0xF);
    const __m128i nib = _mm_unpacklo_epi64(_mm_and_si128(v, m4), _mm_and_si128(_mm_srli_epi16(v, 4), m4));
    return _mm256_cvtepi8_epi16(_mm_add_epi8(_mm_add_epi8(nib, nib), _mm_set1_epi8(1)));
}

// the int16 scale 2 * (w >> 28) + 1 of an IQ2_XXS / IQ3_XXS chunk word, in both halves of a u32 (for vpbroadcastd)
inline uint32_t xxs_scale(uint32_t w) { return (2u * (w >> 28) + 1u) * 0x10001u; }
inline __m256i bcast32(uint32_t v) { return _mm256_set1_epi32((int) v); }   // by value: callers read through u32()

// The four rows are four separate streams; the hardware prefetchers follow one sequential stream best, so each row
// asks for the lines kPfBlocks super-blocks ahead itself (past the row's end this touches the next row or the next
// tensor's bytes: a prefetch never faults).
constexpr int kPfBlocks = 4;
inline void prefetch_ahead(const uint8_t* xb, size_t B) {
    const char* p = (const char*) xb + kPfBlocks * B;
    _mm_prefetch(p, _MM_HINT_T0);
    _mm_prefetch(p + 64, _MM_HINT_T0);
}

#define ROW4_FOR(r) _Pragma("GCC unroll 4") for (int r = 0; r < 4; ++r)
#define ROW4_ACC_INIT __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()}

// ---- IQ2_XXS (66 B: d, qs[32] u16; per 32 values u32 of 4 grid bytes, u32 of 4x7 sign bits | scale << 28)
void k_iq2_xxs(int nb, const uint8_t* const w[4], const uint8_t* y, float out[4]) {
    constexpr size_t B = 66;
    const uint64_t* sg = even_signs();
    ROW4_ACC_INIT;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* yb = y + (size_t) i * kQ8K;
        const float yd = f32(yb);
        const int8_t* q8 = (const int8_t*) (yb + 4);
        const uint8_t* xb[4];
        __m256i sumi[4];
        alignas(32) uint32_t scl[4][8];
        ROW4_FOR(r) {
            xb[r] = w[r] + (size_t) i * B;
            prefetch_ahead(xb[r], B);
            sumi[r] = _mm256_setzero_si256();
            for (int ib = 0; ib < 8; ++ib) scl[r][ib] = xxs_scale(u32(xb[r] + 2 + 8 * ib + 4));
        }
        for (int ib = 0; ib < 8; ++ib) {
            const __m256i y8 = ld(q8 + 32 * ib);
            ROW4_FOR(r) {
                const uint8_t* q = xb[r] + 2 + 8 * ib;
                const uint32_t s = u32(q + 4);
                const __m256i g = tab4(iq2xxs_grid, q[0], q[1], q[2], q[3]);
                const __m256i sgv = tab4(sg, s & 127, (s >> 7) & 127, (s >> 14) & 127, (s >> 21) & 127);
                const __m256i dot = _mm256_maddubs_epi16(g, _mm256_sign_epi8(y8, sgv));
                sumi[r] = _mm256_add_epi32(sumi[r], _mm256_madd_epi16(dot, bcast32(scl[r][ib])));
            }
        }
        ROW4_FOR(r) {
            const float d = h2f(xb[r]) * yd;
            acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi[r]), acc[r]);
        }
    }
    reduce4(acc, 0.125f, true, out);
}

// ---- IQ2_XS (74 B: d, qs[32] u16 = 9-bit grid index | 7-bit sign index << 9, scales[8])
void k_iq2_xs(int nb, const uint8_t* const w[4], const uint8_t* y, float out[4]) {
    constexpr size_t B = 74;
    const uint64_t* sg = even_signs();
    ROW4_ACC_INIT;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* yb = y + (size_t) i * kQ8K;
        const float yd = f32(yb);
        const int8_t* q8 = (const int8_t*) (yb + 4);
        const uint8_t* xb[4];
        alignas(32) __m256i sv[4][8];
        __m256i sumi[4];
        ROW4_FOR(r) {
            xb[r] = w[r] + (size_t) i * B;
            prefetch_ahead(xb[r], B);
            sumi[r] = _mm256_setzero_si256();
            const __m256i s16 = scales16(xb[r] + 66);
            for (int ib = 0; ib < 8; ++ib) sv[r][ib] = _mm256_shuffle_epi8(s16, ldc(kShufK4[ib]));
        }
        for (int ib = 0; ib < 8; ++ib) {
            const __m256i y8 = ld(q8 + 32 * ib);
            ROW4_FOR(r) {
                const uint8_t* q = xb[r] + 2 + 8 * ib;
                const unsigned v0 = u16(q), v1 = u16(q + 2), v2 = u16(q + 4), v3 = u16(q + 6);
                const __m256i g = tab4(iq2xs_grid, v0 & 511, v1 & 511, v2 & 511, v3 & 511);
                const __m256i sgv = tab4(sg, v0 >> 9, v1 >> 9, v2 >> 9, v3 >> 9);
                const __m256i dot = _mm256_maddubs_epi16(g, _mm256_sign_epi8(y8, sgv));
                sumi[r] = _mm256_add_epi32(sumi[r], _mm256_madd_epi16(dot, sv[r][ib]));
            }
        }
        ROW4_FOR(r) {
            const float d = h2f(xb[r]) * yd;
            acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi[r]), acc[r]);
        }
    }
    reduce4(acc, 0.125f, true, out);
}

}  // namespace

namespace row4x86 {

Kernel kernel(int ggml_type) {
    switch (ggml_type) {
        case 16: return k_iq2_xxs;
        case 17: return k_iq2_xs;
        default: return nullptr;
    }
}

}  // namespace row4x86
}  // namespace maya::kernels::cpu

