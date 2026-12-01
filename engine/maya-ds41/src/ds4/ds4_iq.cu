// src/ds4/ds4_iq.cu - a GGUF's low-bit routed experts on the device (see ds4_iq.cuh).  The block layouts and grids are
// ggml's (ggml-common.h, MIT, third_party/ggml/LICENSE); the sign and grid tricks are llama.cpp's vecdotq.cuh.
#include "ds4_iq.cuh"
#include "ds4_iq1_codes.hpp"

#include "maya/kernels/lane_xor.hpp"   // warp sums in registers on RDNA

#include <cuda_fp16.h>
#include <mma.h>
// rocWMMA (the prompt sets on RDNA 3 / 4's matrix cores) as glm_batch.cu reads it: a device pass for gfx11 / gfx12
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <utility>

namespace maya::ds4::gguf::iq {
namespace {

constexpr int kWarps = 8, kThreads = kWarps * 32;

// ---------------------------------------------------------------- the types
template <int T>
struct Ty;
template <> struct Ty<kIQ2_XXS> { static constexpr int B = 66, TAB = 512, MIN = 0; };
template <> struct Ty<kIQ2_XS> { static constexpr int B = 74, TAB = 1024, MIN = 0; };   // (#357, @OscarSheng)
template <> struct Ty<kIQ4_XS> { static constexpr int B = 136, TAB = 4, MIN = 0; };
template <> struct Ty<kIQ4_NL> { static constexpr int B = 18, TAB = 4, MIN = 0; };   // (32 values a block: d, 16 bytes)
template <> struct Ty<kQ4_K> { static constexpr int B = 144, TAB = 0, MIN = 1; };
template <> struct Ty<kQ5_K> { static constexpr int B = 176, TAB = 0, MIN = 1; };   // (a GGUF's dense weights in Q5_K)
template <> struct Ty<kIQ1_M> { static constexpr int B = 56, TAB = 2048, MIN = 0; };
// the dense matrices' Q6_K (ql[128] the low nibbles, qh[64] the high 2 bits, scales[16] int8 a 16 values, d) and Q8_0
// (d, then 32 int8: a block of 32 values) - the GEMVs, the FP16 rows and decode_values (maya-mm3's MiniMax quants)
template <> struct Ty<kQ8_0> { static constexpr int B = 34, TAB = 0, MIN = 0; };
// MXFP4 (ds4_gguf.cu's own kernels everywhere else): a block of 32 values, an E8M0 scale then 16 code bytes; the light
// sets take it too
constexpr int kMXFP4 = 39;
template <> struct Ty<kMXFP4> { static constexpr int B = 17, TAB = 0, MIN = 0; };
template <int T> constexpr int kQK = T == kMXFP4 || T == kQ8_0 || T == kIQ4_NL ? 32 : 256;   // values a block
static_assert(sizeof(block_iq2_xxs) == 66 && sizeof(block_iq2_s) == 82 && sizeof(block_iq3_xxs) == 98 &&
                  sizeof(block_iq3_s) == 110 && sizeof(block_iq4_xs) == 136 && sizeof(block_q4_K) == 144 &&
                  sizeof(block_q2_K) == 84 && sizeof(block_q3_K) == 110 && sizeof(block_iq1_s) == 50 &&
                  sizeof(block_iq1_m) == 56 && sizeof(block_iq2_xs) == 74 && sizeof(block_q5_K) == 176 &&
                  sizeof(block_q6_K) == 210 && sizeof(block_q8_0) == 34 && sizeof(block_iq4_nl) == 18,
              "ggml's block sizes");
static_assert(IQ1S_DELTA == 0.125f && IQ1M_DELTA == 0.125f, "IQ1's delta: the codes 8 g +- 1 below");

template <int T>
__host__ __device__ __forceinline__ size_t row_bytes_t(int k) { return (size_t) (k / kQK<T>) * Ty<T>::B; }

// the type's codebook into shared memory (u32 words; IQ4_XS, IQ4_NL: their 16 values, from bytes - an int8 table's
// alignment)
template <int T>
__device__ __forceinline__ void load_tab(uint32_t* tab) {
    if constexpr (T == kIQ4_XS || T == kIQ4_NL) {
        if (threadIdx.x < 4) {
            const uint8_t* kv = (const uint8_t*) kvalues_iq4nl + 4 * threadIdx.x;
            tab[threadIdx.x] = (uint32_t) kv[0] | (uint32_t) kv[1] << 8 | (uint32_t) kv[2] << 16 | (uint32_t) kv[3] << 24;
        }
    } else if constexpr (Ty<T>::TAB > 0) {
        const uint32_t* src = T == kIQ2_XXS  ? (const uint32_t*) iq2xxs_grid
                              : T == kIQ2_XS ? (const uint32_t*) iq2xs_grid
                                             : (const uint32_t*) iq1s_grid_gpu;
        for (int i = threadIdx.x; i < Ty<T>::TAB; i += blockDim.x) tab[i] = src[i];
    }
}

// (#529) DS4_IQ_STRICT_FP: on RDNA 4 (gfx1200 / gfx1201) and Vega 20 (gfx906) ROCm's clang contracted the token kernels' (NE 1) and the
// window kernels' (NE 4) multiply-adds differently, so their sums differed in the last bits (ds4_gguf_test there):
// there every rounding is explicit (no contraction, barriers the compiler cannot fold through) and IQ4_XS's rows load
// in 16-bit halves.  Elsewhere - gfx11 and the other AMD GPUs, CUDA - the kernels compile as before (the same bits and
// speed as v1.1.30: the barriers cost a Strix Halo ~7% of its decode).
__device__ __forceinline__ uint32_t ld2(const uint8_t* p) {   // 4 bytes from a 2-byte aligned address
    const uint16_t* q = (const uint16_t*) p;
    return (uint32_t) q[0] | ((uint32_t) q[1] << 16);
}
__device__ __forceinline__ uint32_t ld4(const uint8_t* p) { return *(const uint32_t*) p; }
__device__ __forceinline__ float h2f(const uint8_t* p) { return __half2float(__ushort_as_half(*(const uint16_t*) p)); }
// 7 sign bits (bits 0..6 of v) -> the 8 signs, bit 7 their parity (ggml's ksigns_iq2xs)
__device__ __forceinline__ uint32_t ksigns8(uint32_t v) {
    v &= 127u;
    return v | ((__popc(v) & 1u) << 7);
}
// 4 grid bytes with the signs of bits 0..3 of b applied (bit i: byte i negative) - llama.cpp's HIP form, cheap where the
// SIMD byte instructions (__vcmpne4 / __vsub4) are emulated (Volta, RDNA): every grid byte is nonzero and <= 62, so
// (g ^ 0xff) + 1 = -g in each byte with no carry into the next
__device__ __forceinline__ int sgn4(uint32_t g, uint32_t b) {
    const uint32_t lo = (((b & 15u) * 0x10204080u) & 0x80808080u) >> 7;
    return (int) ((g ^ (lo * 255u)) + lo);
}
__device__ __forceinline__ int2 tab16(uint32_t q4, const uint32_t* t) {   // vecdotq's get_int_from_table_16
    uint32_t tmp[2];
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t sh = 16 * i;
        const uint32_t lo = __byte_perm(t[0], t[1], q4 >> sh), hi = __byte_perm(t[2], t[3], q4 >> sh);
        tmp[i] = __byte_perm(lo, hi, sel >> sh);
    }
    return make_int2((int) __byte_perm(tmp[0], tmp[1], 0x6420), (int) __byte_perm(tmp[0], tmp[1], 0x7531));
}
// IQ1_S / IQ1_M: 4 grid values as their int8 codes 8 g +- 1 (g in {-1, 0, 1}): iq1c, iq1_bias (ds4_iq1_codes.hpp)
// IQ1_M's F16 block scale: the top nibbles of its 4 scale words (s01: words 0, 1; s23: words 2, 3)
__device__ __forceinline__ float iq1m_d(uint32_t s01, uint32_t s23) {
    return __half2float(__ushort_as_half((unsigned short) iq1m_d16(s01, s23)));
}
__device__ __forceinline__ void q4k_scale(const uint8_t* q, int j, int& d, int& m) {   // ggml's get_scale_min_k4
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// a 32-value sub-block (kb: its index in the row) as 32 int8 codes and its scales: weight i = d s q_i - m, s and m of
// its half (i < 16: s0, m0; else s1, m1)
struct Sub {
    int q[8];
    float d, m0, m1;
    int s0, s1;
};
// IQ1_S / IQ1_M: a sub-block's bytes as 4 words, apart from their decode (the token kernels load the next sub-block's
// while they decode this one's: a step of these small blocks is mostly the loads' latency) - IQ1_S: its qs word, its
// qh, d's F16 bits; IQ1_M: its qs word, its two qh bytes, the 4 scale words (d's nibbles in their tops)
struct Raw1 {
    uint32_t q4, h, s01, s23;
};
template <int T>
__device__ __forceinline__ void iq1_load(const uint8_t* __restrict__ row, int kb, Raw1& r) {
    const int ib = kb & 7;
    const uint8_t* b = row + (size_t) (kb >> 3) * Ty<T>::B;
    r.q4 = ld4(b + 4 * ib);
    r.h = *(const uint16_t*) (b + 32 + 2 * ib);
    r.s01 = ld4(b + 48);
    r.s23 = ld4(b + 52);
}
// CT: IQ1_M's codes from its code table (tab: kIq1mCodes entries of two words, the persistent kernels') - the grid
// lookup and the delta's bias in one load, the same codes
template <int T, bool CT = false>
__device__ __forceinline__ void iq1_decode(const Raw1& r, int kb, const uint32_t* tab, Sub& s) {
    const int ib = kb & 7;
#pragma unroll
    for (int l = 0; l < 4; ++l) {   // group l: index bits 4 l .. 4 l + 2 of h, the delta's sign bit 4 l + 3
        if constexpr (CT) {
            const uint2 c = ((const uint2*) tab)[iq1m_entry(r.q4, r.h, l)];
            s.q[2 * l] = (int) c.x;
            s.q[2 * l + 1] = (int) c.y;
        } else {
            const uint32_t g = tab[((r.q4 >> (8 * l)) & 255u) | (((r.h >> (4 * l)) & 7u) << 8)];
            const uint32_t bias = iq1_bias((r.h >> (4 * l + 3)) & 1u);
            s.q[2 * l] = iq1c(g << 3, bias);
            s.q[2 * l + 1] = iq1c(g >> 1, bias);
        }
    }
    iq1m_scales(r.s01, r.s23, ib, s.s0, s.s1);   // (values 0..15, 16..31)
    s.d = iq1m_d(r.s01, r.s23) * 0.125f;
    (void) ib;
}
template <int T, bool CT = false>
__device__ __forceinline__ void decode(const uint8_t* __restrict__ row, int kb, const uint32_t* tab, Sub& s) {
    const int ib = kb & 7;
    const uint8_t* b = row + (size_t) (kQK<T> == 32 ? kb : kb >> 3) * Ty<T>::B;
    if constexpr (T == kMXFP4) {   // codes: value j in byte j's low nibble, j + 16 in its high one (any alignment)
        const uint32_t t[4] = {0x03020100u, 0x0C080604u, 0xFDFEFF00u, 0xF4F8FAFCu};   // ggml's kvalues_mxfp4
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint8_t* q = b + 1 + 4 * i;
            const int2 v = tab16((uint32_t) q[0] | (uint32_t) q[1] << 8 | (uint32_t) q[2] << 16 | (uint32_t) q[3] << 24, t);
            s.q[i] = v.x;
            s.q[4 + i] = v.y;
        }
        const uint32_t e = b[0];   // 2^(e - 128): ggml's GGML_E8M0_TO_FP32_HALF (the codes are the E2M1 values doubled)
        s.d = __uint_as_float(e < 2 ? 0x00200000u << e : (e - 1) << 23);
        s.s0 = s.s1 = 1;
        (void) ib;
        (void) tab;
    } else if constexpr (T == kIQ2_XXS) {
        const uint8_t* q = b + 2 + 8 * ib;
        const uint32_t a0 = ld2(q), a1 = ld2(q + 4);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2 g = ((const uint2*) tab)[(a0 >> (8 * l)) & 255u];
            const uint32_t sg = ksigns8(a1 >> (7 * l));
            s.q[2 * l] = sgn4(g.x, sg);
            s.q[2 * l + 1] = sgn4(g.y, sg >> 4);
        }
        s.s0 = s.s1 = 2 * (int) (a1 >> 28) + 1;
        s.d = h2f(b) * 0.125f;
    } else if constexpr (T == kIQ2_XS) {   // 4 x (9-bit grid index | 7 sign bits), a 4-bit scale a half (#357)
        const uint8_t* q = b + 2 + 8 * ib;
        const uint32_t sc = b[66 + ib];
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t v = *(const uint16_t*) (q + 2 * l);
            const uint2 g = ((const uint2*) tab)[v & 511u];
            const uint32_t sg = ksigns8(v >> 9);
            s.q[2 * l] = sgn4(g.x, sg);
            s.q[2 * l + 1] = sgn4(g.y, sg >> 4);
        }
        s.s0 = 2 * (int) (sc & 15) + 1;
        s.s1 = 2 * (int) (sc >> 4) + 1;
        s.d = h2f(b) * 0.125f;
    } else if constexpr (T == kIQ4_XS) {
        const uint32_t sh = *(const uint16_t*) (b + 2);
        const int ls = ((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
        const uint8_t* qs = b + 8 + 16 * ib;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int2 v = tab16(ld4(qs + 4 * t), tab);
            s.q[t] = v.x;
            s.q[4 + t] = v.y;
        }
        s.s0 = s.s1 = ls - 32;
        s.d = h2f(b);
    } else if constexpr (T == kIQ4_NL) {   // a block of 32 (b: block kb): d, then value j's code in byte j's low nibble
        const uint8_t* qs = b + 2;           // (j < 16) or byte j - 16's high one; 18-byte blocks: 2-byte aligned
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int2 v = tab16(ld2(qs + 4 * t), tab);
            s.q[t] = v.x;
            s.q[4 + t] = v.y;
        }
        s.s0 = s.s1 = 1;
        s.d = h2f(b);
        (void) ib;
    } else if constexpr (T == kQ4_K) {
        int sc, m;
        q4k_scale(b + 4, ib, sc, m);
        const uint8_t* qs = b + 16 + 32 * (ib >> 1);
        const int sh = 4 * (ib & 1);
#pragma unroll
        for (int t = 0; t < 8; ++t) s.q[t] = (int) ((ld4(qs + 4 * t) >> sh) & 0x0f0f0f0fu);
        s.s0 = s.s1 = sc;
        s.d = h2f(b);
        float m0 = h2f(b + 2) * (float) m;
        s.m0 = s.m1 = m0;
    } else if constexpr (T == kQ5_K) {   // Q4_K's nibbles and scales, the 5th bit from qh (bit ib of each value's byte)
        int sc, m;
        q4k_scale(b + 4, ib, sc, m);
        const uint8_t* qs = b + 48 + 32 * (ib >> 1);
        const int sh = 4 * (ib & 1);
#pragma unroll
        for (int t = 0; t < 8; ++t)
            s.q[t] = (int) (((ld4(qs + 4 * t) >> sh) & 0x0f0f0f0fu) | (((ld4(b + 16 + 4 * t) >> ib) & 0x01010101u) << 4));
        s.s0 = s.s1 = sc;
        s.d = h2f(b);
        float m0 = h2f(b + 2) * (float) m;
        s.m0 = s.m1 = m0;
    } else if constexpr (T == kIQ1_M) {
        Raw1 r;
        iq1_load<T>(row, kb, r);
        iq1_decode<T, CT>(r, kb, tab, s);
        (void) b;
    } else if constexpr (T == kQ8_0) {   // a block of 32 (b: block kb), 2-byte aligned
#pragma unroll
        for (int t = 0; t < 8; ++t) s.q[t] = (int) ld2(b + 2 + 4 * t);
        s.s0 = s.s1 = 1;
        s.d = h2f(b);
        (void) ib;
        (void) tab;
    }
}
__device__ __forceinline__ float fadd_no_fma(float a, float b) {
    return __fadd_rn(a, b);
}
__device__ __forceinline__ float fsub_no_fma(float a, float b) {
    return __fsub_rn(a, b);
}
__device__ __forceinline__ float fmul_no_fma(float a, float b) {
    return __fmul_rn(a, b);
}
__device__ __forceinline__ float fma_no_contract(float a, float b, float c) {
    return fmaf(a, b, c);
}

// The K-quants' minimum term (Q4_K, Q5_K, Q2_K, Q3_K): v = d X - (m0 sl + m1 sh).  CUDA's __fmul_rn / __fadd_rn /
// __fsub_rn round each operation; HIP's are the plain operators, which ROCm's clang contracts into FMAs - and not the
// same way in every instantiation: on gfx11 the token kernels (NE 1) and the window kernels (NE 4 ..) of one matrix
// rounded differently, so a verify window's rows were not the rows the tokens get one at a time and an answer with
// drafts could leave the answer without (seen with Q5_K experts on a Radeon 8065S).  MF names the rounding, the same
// in every instantiation of a role:
//   -1  the expression as written (CUDA: each operation rounded; the strict HIP targets: the same behind barriers)
//    0  each operation rounded            1  W = fma(m0, sl, m1 sh)            2  W = fma(m1, sh, m0 sl)
//    3  v = fma(d, X, -W), W as 0         4  ... W as 1                         5  ... W as 2
// kMinG / kMinU / kMinDN / kMinMV: the gate's, the up's, the down's and the GEMV kernels'.  A HIP build outside the
// strict targets that asks for it (DS4_IQ_MIN_FORMS: maya-hy4's, whose Maya-L has Q5_K experts) takes the forms its
// token kernels - the answers without drafts - had from ROCm 7's clang on gfx1151 (hy4_experts_test, HY4_EXPERTS_K:
// the bits before and after), so those keep their bits and the windows now match them.  DS4_IQ_MF_G / _U / _DN / _MV:
// a build's own choice.  The other builds of this file compile as before.
constexpr int kMinG = -1, kMinU = -1, kMinDN = -1, kMinMV = -1;
__device__ __forceinline__ float min_bar(float v) {   // (a value the compiler cannot fold a rounding through)
    return v;
}

// the sub-block against 32 int8 activations (xa: values 0..15, xb: 16..31), before their scale: an exact integer dot,
// its scales in F32 (explicit roundings: every instantiation the same bits)
template <int T, int MF = -1>
__device__ __forceinline__ float sub_dot(const Sub& s, const int4& xa, const int4& xb) {
    int lo = __dp4a(s.q[0], xa.x, 0);
    lo = __dp4a(s.q[1], xa.y, lo);
    lo = __dp4a(s.q[2], xa.z, lo);
    lo = __dp4a(s.q[3], xa.w, lo);
    int hi = __dp4a(s.q[4], xb.x, 0);
    hi = __dp4a(s.q[5], xb.y, hi);
    hi = __dp4a(s.q[6], xb.z, hi);
    hi = __dp4a(s.q[7], xb.w, hi);
    if constexpr (Ty<T>::MIN && MF >= 0) {
        int sl = __dp4a(0x01010101, xa.x, 0);
        sl = __dp4a(0x01010101, xa.y, sl);
        sl = __dp4a(0x01010101, xa.z, sl);
        sl = __dp4a(0x01010101, xa.w, sl);
        int sh = __dp4a(0x01010101, xb.x, 0);
        sh = __dp4a(0x01010101, xb.y, sh);
        sh = __dp4a(0x01010101, xb.z, sh);
        sh = __dp4a(0x01010101, xb.w, sh);
        const float d = min_bar(s.d), X = min_bar((float) (s.s0 * lo + s.s1 * hi));
        const float m0 = min_bar(s.m0), m1 = min_bar(s.m1), fl = min_bar((float) sl), fh = min_bar((float) sh);
        float W;
        if constexpr (MF % 3 == 0) W = min_bar(min_bar(m0 * fl) + min_bar(m1 * fh));
        else if constexpr (MF % 3 == 1) W = min_bar(fmaf(m0, fl, min_bar(m1 * fh)));
        else W = min_bar(fmaf(m1, fh, min_bar(m0 * fl)));
        if constexpr (MF < 3) return min_bar(min_bar(d * X) - W);
        else return min_bar(fmaf(d, X, min_bar(-W)));
    }
    float v = fmul_no_fma(s.d, (float) (s.s0 * lo + s.s1 * hi));
    if constexpr (Ty<T>::MIN) {
        int sl = __dp4a(0x01010101, xa.x, 0);
        sl = __dp4a(0x01010101, xa.y, sl);
        sl = __dp4a(0x01010101, xa.z, sl);
        sl = __dp4a(0x01010101, xa.w, sl);
        int sh = __dp4a(0x01010101, xb.x, 0);
        sh = __dp4a(0x01010101, xb.y, sh);
        sh = __dp4a(0x01010101, xb.z, sh);
        sh = __dp4a(0x01010101, xb.w, sh);
        v = fsub_no_fma(v, fadd_no_fma(fmul_no_fma(s.m0, (float) sl), fmul_no_fma(s.m1, (float) sh)));
    }
    return v;
}

// values [8 p, 8 p + 8) of sub-block kb, as F32 (the prompt sets' tiles): ggml's dequantize_row_* values
template <int T>
__device__ __forceinline__ void deq8(const uint8_t* __restrict__ row, int kb, int p, const uint32_t* tab, float* w) {
    const int ib = kb & 7;
    const uint8_t* b = row + (size_t) (kQK<T> == 32 ? kb : kb >> 3) * Ty<T>::B;
    if constexpr (T == kIQ2_XXS) {
        const uint8_t* q = b + 2 + 8 * ib;
        const uint32_t a1 = ld2(q + 4);
        const uint2 g = ((const uint2*) tab)[q[p]];
        const uint32_t v = (a1 >> (7 * p)) & 127u, sg = v | ((__popc(v) & 1u) << 7);
        const float dl = h2f(b) * (float) (2 * (int) (a1 >> 28) + 1) * 0.125f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float gv = (float) ((j < 4 ? g.x >> (8 * j) : g.y >> (8 * (j - 4))) & 255u);
            w[j] = (sg >> j) & 1u ? -(dl * gv) : dl * gv;
        }
    } else if constexpr (T == kIQ2_XS) {   // (#357)
        const uint32_t v = *(const uint16_t*) (b + 2 + 8 * ib + 2 * p), sc = b[66 + ib];
        const uint2 g = ((const uint2*) tab)[v & 511u];
        const uint32_t sg = ksigns8(v >> 9);
        const float dl = h2f(b) * (float) (2 * (int) (p < 2 ? sc & 15 : sc >> 4) + 1) * 0.125f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float gv = (float) ((j < 4 ? g.x >> (8 * j) : g.y >> (8 * (j - 4))) & 255u);
            w[j] = (sg >> j) & 1u ? -(dl * gv) : dl * gv;
        }
    } else if constexpr (T == kIQ4_XS) {
        const uint32_t sh = *(const uint16_t*) (b + 2);
        const int ls = ((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
        const float dl = h2f(b) * (float) (ls - 32);
        const uint8_t* qs = b + 8 + 16 * ib + 8 * (p & 1);
        const int8_t* kv = (const int8_t*) tab;
#pragma unroll
        for (int j = 0; j < 8; ++j) w[j] = dl * (float) kv[p < 2 ? qs[j] & 15 : qs[j] >> 4];
    } else if constexpr (T == kIQ4_NL) {   // (block kb: 32 values, as IQ4_XS's sub-block)
        const float dl = h2f(b);
        const uint8_t* qs = b + 2 + 8 * (p & 1);
        const int8_t* kv = (const int8_t*) tab;
#pragma unroll
        for (int j = 0; j < 8; ++j) w[j] = dl * (float) kv[p < 2 ? qs[j] & 15 : qs[j] >> 4];
        (void) ib;
    } else if constexpr (T == kQ4_K) {
        int sc, m;
        q4k_scale(b + 4, ib, sc, m);
        const float d1 = h2f(b) * (float) sc, m1 = h2f(b + 2) * (float) m;
        const uint8_t* qs = b + 16 + 32 * (ib >> 1) + 8 * p;
#pragma unroll
        for (int j = 0; j < 8; ++j) w[j] = d1 * (float) ((ib & 1) ? qs[j] >> 4 : qs[j] & 15) - m1;
    } else if constexpr (T == kQ5_K) {
        int sc, m;
        q4k_scale(b + 4, ib, sc, m);
        const float d1 = h2f(b) * (float) sc, m1 = h2f(b + 2) * (float) m;
        const uint8_t* qs = b + 48 + 32 * (ib >> 1) + 8 * p;
        const uint8_t* qh = b + 16 + 8 * p;
#pragma unroll
        for (int j = 0; j < 8; ++j)
            w[j] = d1 * (float) (((ib & 1) ? qs[j] >> 4 : qs[j] & 15) | (((qh[j] >> ib) & 1) << 4)) - m1;
    } else if constexpr (T == kIQ1_M) {   // ggml's dl (grid + delta), group p of the sub-block
        uint32_t g;
        float dl, dt;
        const uint32_t h = *(const uint16_t*) (b + 32 + 2 * ib);
        const uint32_t s01 = ld4(b + 48), s23 = ld4(b + 52);
        const uint32_t sw = ((ib >> 1) < 2 ? s01 : s23) >> (16 * ((ib >> 1) & 1) + 6 * (ib & 1) + 3 * (p >> 1));
        g = tab[b[4 * ib + p] | (((h >> (4 * p)) & 7u) << 8)];
        dl = iq1m_d(s01, s23) * (float) (2 * (int) (sw & 7u) + 1);
        dt = (h >> (4 * p + 3)) & 1u ? -IQ1S_DELTA : IQ1S_DELTA;   // (ggml's dequantize_row_iq1_m: IQ1S_DELTA)
#pragma unroll
        for (int j = 0; j < 8; ++j) w[j] = dl * ((float) ((int) ((g >> (8 * (j & 3) + 4 * (j >> 2))) & 15u) - 1) + dt);
    } else if constexpr (T == kQ8_0) {   // (blocks of 32: block kb, not kb >> 3)
        const uint8_t* q8 = row + (size_t) kb * Ty<T>::B;
        const float d = h2f(q8);
#pragma unroll
        for (int j = 0; j < 8; ++j) w[j] = d * (float) (int8_t) q8[2 + 8 * p + j];
        (void) b;
    }
}


__device__ __forceinline__ float warp_sum(float v) {
    v += maya_lane_xor<16>(v);
    v += maya_lane_xor<8>(v);
    v += maya_lane_xor<4>(v);
    v += maya_lane_xor<2>(v);
    v += maya_lane_xor<1>(v);
    return v;
}
__device__ __forceinline__ float swiglu(float gv, float uv, float limit) {   // (ds4_gguf.cu's)
    if (limit > 0.0f) {
        gv = fminf(gv, limit);
        uv = fminf(fmaxf(uv, -limit), limit);
    }
    return fmul_no_fma(__fdiv_rn(gv, fadd_no_fma(1.0f, expf(-gv))), uv);
}
__device__ __forceinline__ bool group(const Args& a, int grp, const uint8_t*& blob, int& m0, int& m1) {
    if (a.grp_ptr == nullptr) {
        const unsigned long long p = a.plan_ptr[grp];
        if (p == 0ull) return false;
        blob = (const uint8_t*) p;
        m0 = grp;
        m1 = grp + 1;
        return true;
    }
    if (grp >= *a.n_groups) return false;
    blob = (const uint8_t*) a.grp_ptr[grp];
    m0 = a.grp_start[grp];
    m1 = a.grp_start[grp + 1];
    return true;
}

// ---------------------------------------------------------------- token / window experts
// RW rows a warp, 32 / RW lanes a row (a lane a sub-block a step), their sums over those lanes
template <int RW>
__device__ __forceinline__ float lanes_sum(float v) {
    if constexpr (RW <= 1) v += maya_lane_xor<16>(v);
    if constexpr (RW <= 2) v += maya_lane_xor<8>(v);
    if constexpr (RW <= 4) v += maya_lane_xor<4>(v);
    if constexpr (RW <= 8) v += maya_lane_xor<2>(v);
    if constexpr (RW <= 16) v += maya_lane_xor<1>(v);
    return v;
}
constexpr int kGuRW = 1, kDnRW = 2;   // rows a warp: gate / up (n_embd 5120: 10 sub-blocks a lane), down (2304: 9)

// AH: a lane's next sub-block's raw words loaded a step ahead (IQ1 only); else each decoded from the row as before
// (CT: IQ1_M through its code table)
template <int T, bool AH, bool CT = false>
struct Ahead {
    static constexpr bool on = AH && (T == kIQ1_M);
    Raw1 r{};
    __device__ __forceinline__ void load(const uint8_t* __restrict__ row, int kb) {
        if constexpr (on) iq1_load<T>(row, kb, r);
    }
    __device__ __forceinline__ void get(const uint8_t* __restrict__ row, int kb, const uint32_t* tab, Sub& s) const {
        if constexpr (on) iq1_decode<T, CT>(r, kb, tab, s);
        else decode<T, CT>(row, kb, tab, s);
    }
};

// A block's rows in RP passes of kWarps RW rows (RP > 1: IQ1_S / IQ1_M, whose 8 KB grid table a block loads would
// otherwise rival the weights it reads - 50 or 56 bytes a block).  Every row's sums are the same whatever RP and AH (the
// same lanes, the same order), so the window's entries keep the token path's bits.

// ---- persistent grids (PS; ds4_iq.cuh's persist_on, DS4_IQ_PERSIST)
// The kernels below load their type's codebook into shared memory at a block's start; for a large one (8 KiB and more:
// IQ1_S, IQ1_M, IQ2_S) that load rivals the block's weights.  PS: a grid of the blocks the device holds at once, each
// block loading its codebook once (when its first live work item comes) and then taking work items round the grid - an
// item the full grid's block (x, group), group by group.  An item's rows are the same warps' and lanes' as that block's,
// summed in the same order: every output keeps its bits, whatever the grid.  The smaller codebooks keep the full grid (a
// block there loads little, and one of an empty group leaves at once).  CUDA's maya-ds4 only: HIP and maya-mm3's build
// of this file (MAYA_DS4_IQ_ONLY) keep the full grids, and so do MiniMax's epilogues (EPI 1..3).
template <int T>
constexpr bool kPersist = Ty<T>::TAB * 4 >= 8192;
// IQ1_M in a persistent kernel: its codes from a table of kIq1mCodes entries (ds4_iq1_codes.hpp), built once a block
template <int T, bool PS>
constexpr bool kCodes = PS && T == kIQ1_M;
template <int T, bool CT>   // (the words of shared memory the codebook takes)
constexpr int kTabW = CT ? 2 * kIq1mCodes : Ty<T>::TAB > 0 ? Ty<T>::TAB : 1;
template <int T, bool CT>
__device__ __forceinline__ void load_tab_k(uint32_t* tab) {
    if constexpr (CT) {   // (entry j: grid entry j mod 2048's codes, the delta's sign j >> 11)
        uint2* c = (uint2*) tab;
        for (int j = threadIdx.x; j < kIq1mCodes; j += blockDim.x) {
            uint32_t lo, hi;
            iq1m_codes(iq1s_grid_gpu[j & 2047], (uint32_t) j >> 11, lo, hi);
            c[j] = make_uint2(lo, hi);
        }
    } else {
        load_tab<T>(tab);
    }
}
// the groups a token / window kernel's items cover (a window's: those of its count)
__device__ __forceinline__ int live_groups(const Args& a, int groups) {
    return a.grp_ptr != nullptr ? min(groups, *a.n_groups) : groups;
}

// grid (n_ff / (8 RW RP), groups): RW rows of the gate and of the up a warp a pass, NE of the group's entries a pass
// (each sub-block decoded once for them) -> h = the clamped swiglu (EPI: act_out's).  PS (RP 1): the persistent grid
// above, an item the full grid's block (bx, group)
template <int T, int NE, int RP = 1, bool AH = false, int RW = kGuRW, bool PS = false>
__global__ void __launch_bounds__(kThreads) gate_up_kernel(const Args a, int groups) {
    constexpr int LPR = 32 / RW;
    constexpr bool CT = kCodes<T, PS>;
    static_assert(!PS || RP == 1, "a persistent item: one pass of rows");
    __shared__ __align__(16) uint32_t tab[kTabW<T, CT>];
    __shared__ int es[NE], xr[NE];
    const int lane32 = threadIdx.x & 31, lane = lane32 % LPR;
    const size_t rb = row_bytes_t<T>(a.n_embd);
    const int nsb = a.n_embd / 32;
    const int nbx = PS ? a.n_ff / (kWarps * RW) : 1;   // (the full grid's blocks a group)
    const int items = PS ? live_groups(a, groups) * nbx : 1;
    bool loaded = false;
    for (int it = PS ? (int) blockIdx.x : 0; it < items; it += PS ? (int) gridDim.x : 1) {
        const int grp = PS ? it / nbx : (int) blockIdx.y, bx = PS ? it % nbx : (int) blockIdx.x;
        const uint8_t* blob;
        int m0, m1;
        if (!group(a, grp, blob, m0, m1)) continue;   // (uniform; the full grid's block: its one item)
        if (!loaded) {   // (the codebook once a block; the barrier before the first use is the loop's below)
            load_tab_k<T, CT>(tab);
            loaded = true;
        }
        for (int mm = m0; mm < m1; mm += NE) {
            const int ne = min(NE, m1 - mm);
            __syncthreads();
            if ((int) threadIdx.x < ne) {
                const int e = a.grp_ptr != nullptr ? a.grp_ent[mm + threadIdx.x] : mm + threadIdx.x;
                es[threadIdx.x] = e;
                xr[threadIdx.x] = a.grp_ptr != nullptr ? e >> 3 : 0;
            }
            __syncthreads();
            for (int p = 0; p < RP; ++p) {
                const int row = ((bx * RP + p) * kWarps + (threadIdx.x >> 5)) * RW + lane32 / LPR;
                if (row >= a.n_ff) continue;   // (a whole warp: n_ff % (8 RW) == 0)
                const uint8_t* g = blob + a.tr[0] + (size_t) row * rb;
                const uint8_t* u = blob + a.tr[1] + (size_t) row * rb;
                float ag[NE], au[NE];
#pragma unroll
                for (int i = 0; i < NE; ++i) ag[i] = au[i] = 0.0f;
                Ahead<T, AH, CT> pg, pu;
                if (lane < nsb) {
                    pg.load(g, lane);
                    pu.load(u, lane);
                }
                for (int kb = lane; kb < nsb; kb += LPR) {
                    Ahead<T, AH, CT> ng = pg, nu = pu;
                    if (kb + LPR < nsb) {
                        ng.load(g, kb + LPR);
                        nu.load(u, kb + LPR);
                    }
                    Sub sg, su;
                    pg.get(g, kb, tab, sg);
                    pu.get(u, kb, tab, su);
#pragma unroll
                    for (int i = 0; i < NE; ++i)
                        if (i < ne) {
                            const int4* xp = (const int4*) (a.xq + (size_t) xr[i] * a.n_embd + (size_t) kb * 32);
                            const int4 xa = xp[0], xb = xp[1];
                            const float dx = a.xd[(size_t) xr[i] * nsb + kb];
                            ag[i] = fma_no_contract(dx, sub_dot<T, kMinG>(sg, xa, xb), ag[i]);
                            au[i] = fma_no_contract(dx, sub_dot<T, kMinU>(su, xa, xb), au[i]);
                        }
                    pg = ng;
                    pu = nu;
                }
#pragma unroll
                for (int i = 0; i < NE; ++i)
                    if (i < ne) {
                        float* hp = &a.h[(size_t) es[i] * a.n_ff + row];
                        const float gv = lanes_sum<RW>(ag[i]), uv = lanes_sum<RW>(au[i]);
                        if (lane == 0) *hp = swiglu(gv, uv, a.limit);
                    }
            }
        }
    }
}

// grid (n_embd / (8 RW RP), groups): RW rows of the down a warp a pass for NE entries a pass, against their int8 h ->
// part.  PS (RP 1): as gate_up_kernel's
template <int T, int NE, int RP = 1, bool AH = false, int RW = kDnRW, bool PS = false>
__global__ void __launch_bounds__(kThreads) down_kernel(const Args a, int groups) {
    constexpr int LPR = 32 / RW;
    constexpr bool CT = kCodes<T, PS>;
    static_assert(!PS || RP == 1, "a persistent item: one pass of rows");
    __shared__ __align__(16) uint32_t tab[kTabW<T, CT>];
    __shared__ int es[NE];
    const int lane32 = threadIdx.x & 31, lane = lane32 % LPR;
    const size_t rb = row_bytes_t<T>(a.n_ff);
    const int nsb = a.n_ff / 32;
    const int nbx = PS ? a.n_embd / (kWarps * RW) : 1;
    const int items = PS ? live_groups(a, groups) * nbx : 1;
    bool loaded = false;
    for (int it = PS ? (int) blockIdx.x : 0; it < items; it += PS ? (int) gridDim.x : 1) {
        const int grp = PS ? it / nbx : (int) blockIdx.y, bx = PS ? it % nbx : (int) blockIdx.x;
        const uint8_t* blob;
        int m0, m1;
        if (!group(a, grp, blob, m0, m1)) continue;
        if (!loaded) {
            load_tab_k<T, CT>(tab);
            loaded = true;
        }
        for (int mm = m0; mm < m1; mm += NE) {
            const int ne = min(NE, m1 - mm);
            __syncthreads();
            if ((int) threadIdx.x < ne) es[threadIdx.x] = a.grp_ptr != nullptr ? a.grp_ent[mm + threadIdx.x] : mm + threadIdx.x;
            __syncthreads();
            for (int p = 0; p < RP; ++p) {
                const int row = ((bx * RP + p) * kWarps + (threadIdx.x >> 5)) * RW + lane32 / LPR;
                if (row >= a.n_embd) continue;
                const uint8_t* d = blob + a.tr[2] + (size_t) row * rb;
                float ad[NE];
#pragma unroll
                for (int i = 0; i < NE; ++i) ad[i] = 0.0f;
                Ahead<T, AH, CT> pd;
                if (lane < nsb) pd.load(d, lane);
                for (int kb = lane; kb < nsb; kb += LPR) {
                    Ahead<T, AH, CT> nd = pd;
                    if (kb + LPR < nsb) nd.load(d, kb + LPR);
                    Sub sd;
                    pd.get(d, kb, tab, sd);
                    pd = nd;
#pragma unroll
                    for (int i = 0; i < NE; ++i)
                        if (i < ne) {
                            const int4* hp = (const int4*) (a.hq + (size_t) es[i] * a.n_ff + (size_t) kb * 32);
                            const int4 ha = hp[0], hb = hp[1];
                            ad[i] = fma_no_contract(a.hd[(size_t) es[i] * nsb + kb], sub_dot<T, kMinDN>(sd, ha, hb), ad[i]);
                        }
                }
#pragma unroll
                for (int i = 0; i < NE; ++i)
                    if (i < ne) {
                        const float v = lanes_sum<RW>(ad[i]);
                        if (lane == 0) a.part[(size_t) es[i] * a.n_embd + row] = v;
                    }
            }
        }
    }
}

// ---------------------------------------------------------------- the prompt path's sets
constexpr int BM = 64, BN = 64, TM = 4, TN = 4;
static_assert((BM / TM) * (BN / TN) == kThreads, "one output tile a thread");

// F32 FMAs (any device): a block RM rows (64, or 16 for experts of a few rows: a short prompt's) x BN outputs, a 32-value
// sub-block of K a step, the weights dequantised into shared memory (each thread 8 values of a row), each thread RT x TN
// outputs.  (deq8 is the tile loader a tensor-core form takes too.)
template <int T, bool GATE_UP, int RM = BM>
__global__ void __launch_bounds__(kThreads) set_kernel(const SetArgs a) {
    constexpr int RT = RM / (kThreads / (BN / TN));
    static_assert(RT >= 1 && RT * (kThreads / (BN / TN)) == RM, "the block's rows");
    constexpr bool TWO = GATE_UP;
    __shared__ uint32_t tab[Ty<T>::TAB > 0 ? Ty<T>::TAB : 1];
    __shared__ float wg[32][BN + 1];
    __shared__ float wu[TWO ? 32 : 1][BN + 1];
    __shared__ float xs[RM][33];
    __shared__ int src[RM];
    const int e = blockIdx.z;
    const int lo = a.bounds[e] - a.row0, hi = a.bounds[e + 1] - a.row0;
    const int r0 = lo + blockIdx.x * RM;
    if (r0 >= hi || hi - lo <= a.skip_le) return;   // (uniform; skip_le: the light kernels' experts)
    if (a.skip_ge > 0 && hi - lo >= a.skip_ge) return;   // (the caller's FP16 GEMMs')
    load_tab<T>(tab);
    const int nr = min(RM, hi - r0);
    const int c0 = blockIdx.y * BN;
    const uint8_t* blob = a.wbase + (size_t) e * a.stride;
    const int K = GATE_UP ? a.n_embd : a.n_ff;
    const size_t rb = row_bytes_t<T>(K);
    const int tid = (int) threadIdx.x;
    if (tid < RM) src[tid] = tid < nr ? (GATE_UP ? a.idx[r0 + tid] : r0 + tid) : -1;
    __syncthreads();
    const int ty = tid / (BN / TN), tx = tid % (BN / TN);
    const int tr = tid >> 2, tq = tid & 3;
    float ag[RT][TN], au[RT][TN];
#pragma unroll
    for (int i = 0; i < RT; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) ag[i][j] = au[i][j] = 0.0f;
    for (int kb = 0; kb < K / 32; ++kb) {
        float w8[8];
        deq8<T>(blob + a.tr[GATE_UP ? 0 : 2] + (size_t) (c0 + tr) * rb, kb, tq, tab, w8);
#pragma unroll
        for (int j = 0; j < 8; ++j) wg[tq * 8 + j][tr] = w8[j];
        if (TWO) {
            deq8<T>(blob + a.tr[1] + (size_t) (c0 + tr) * rb, kb, tq, tab, w8);
#pragma unroll
            for (int j = 0; j < 8; ++j) wu[tq * 8 + j][tr] = w8[j];
        }
        for (int i = tid; i < RM * 32; i += kThreads) {
            const int r = i / 32, c = i % 32, sr = src[r];
            float v = 0.0f;
            if (sr >= 0) {
                const size_t at = (size_t) sr * a.ldx + (size_t) kb * 32 + c;
                v = GATE_UP ? a.xf[at] : __half2float(__ushort_as_half(a.xh[at]));
            }
            xs[r][c] = v;
        }
        __syncthreads();
#pragma unroll 8
        for (int kk = 0; kk < 32; ++kk) {
            float xv[RT], gw[TN], uw[TN];
#pragma unroll
            for (int i = 0; i < RT; ++i) xv[i] = xs[ty * RT + i][kk];
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                gw[j] = wg[kk][tx * TN + j];
                if (TWO) uw[j] = wu[kk][tx * TN + j];
            }
#pragma unroll
            for (int i = 0; i < RT; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    ag[i][j] = fmaf(xv[i], gw[j], ag[i][j]);
                    if (TWO) au[i][j] = fmaf(xv[i], uw[j], au[i][j]);
                }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < RT; ++i) {
        const int r = ty * RT + i;
        if (r >= nr) continue;
        const size_t lr = (size_t) (r0 + r);
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int c = c0 + tx * TN + j;
            if constexpr (!GATE_UP) a.y[lr * a.ldo + c] = ag[i][j];
            else
                a.h[lr * a.ldo + c] = __half_as_ushort(__float2half_rn(swiglu(ag[i][j], au[i][j], a.limit)));
        }
    }
}

// the same on the tensor cores (sm_70+; AMD: RDNA 3 / 4's, rocWMMA): 8 warps each 16 rows x 32 outputs, the tiles
// F16 in shared memory.  RM > 1: a block takes RM x 64 rows (each warp RM x 16), every weight tile decoded once for
// all of them - an expert's weights decoded once per 64 * RM of its rows, not once per 64 (the decode is most of the
// tile's work); each output's sums in the same order (the same MMAs over the same K steps): the same bits
constexpr int kLdT = 40;
template <int T, bool GATE_UP, int RM = 1>
__global__ void __launch_bounds__(kThreads) set_tc_kernel(const SetArgs a) {
    namespace wm = nvcuda::wmma;
    using wh = __half;
    constexpr bool TWO = GATE_UP;
    constexpr int BR = BM * RM;   // (the block's rows)
    struct Tiles {
        __half x[BR][kLdT], wg[BN][kLdT], wu[TWO ? BN : 1][kLdT];
    };
    // the results leave through a 16 x 16 tile a warp in the tiles' room (the gate's and the up's accumulators hold the
    // same elements, so the SwiGLU runs on them in registers): a block's shared memory is its tiles' alone - 15 KB, not
    // a 64 x 64 staging of both (35 KB), so more blocks fit a CU to hide the loads (a Radeon 8065S, 32 experts x 128
    // rows: 7.7-11.4 -> 13.6-14.6 TFLOP/s; a 4K prompt +8%)
    static_assert(sizeof(Tiles) >= (size_t) (kThreads / 32) * 16 * 16 * sizeof(float), "the warps' output tiles");
    __shared__ __align__(32) unsigned char smem[sizeof(Tiles)];
    __shared__ uint32_t tab[Ty<T>::TAB > 0 ? Ty<T>::TAB : 1];
    __shared__ int src[BR];
    Tiles& Tl = *reinterpret_cast<Tiles*>(smem);
    const int e = blockIdx.z;
    const int lo = a.bounds[e] - a.row0, hi = a.bounds[e + 1] - a.row0;
    const int r0 = lo + blockIdx.x * BR;
    if (r0 >= hi || hi - lo <= a.skip_le) return;   // (uniform; skip_le: the light kernels' experts)
    if (a.skip_ge > 0 && hi - lo >= a.skip_ge) return;   // (the caller's FP16 GEMMs')
    load_tab<T>(tab);
    const int nr = min(BR, hi - r0);
    const int nrm = (nr + BM - 1) / BM;   // (the row groups that hold rows: uniform, the others skipped)
    const int c0 = blockIdx.y * BN;
    const uint8_t* blob = a.wbase + (size_t) e * a.stride;
    const int K = GATE_UP ? a.n_embd : a.n_ff;
    const size_t rb = row_bytes_t<T>(K);
    const int tid = (int) threadIdx.x, warp = tid >> 5;
    for (int t = tid; t < BR; t += kThreads) src[t] = t < nr ? (GATE_UP ? a.idx[r0 + t] : r0 + t) : -1;
    __syncthreads();
    const int wm_ = warp >> 1, wn = (warp & 1) * 2;
    wm::fragment<wm::accumulator, 16, 16, 16, float> fg[RM][2], fu[RM][2];
#pragma unroll
    for (int q = 0; q < RM; ++q)
        for (int j = 0; j < 2; ++j) {
            wm::fill_fragment(fg[q][j], 0.0f);
            wm::fill_fragment(fu[q][j], 0.0f);
        }
    const int tr = tid >> 2, tq = tid & 3;
    for (int kb = 0; kb < K / 32; ++kb) {
        for (int m = 0; m < (TWO ? 2 : 1); ++m) {
            float w8[8];
            deq8<T>(blob + a.tr[GATE_UP ? m : 2] + (size_t) (c0 + tr) * rb, kb, tq, tab, w8);
            __half* dst = m == 0 ? &Tl.wg[tr][tq * 8] : &Tl.wu[tr][tq * 8];
#pragma unroll
            for (int j = 0; j < 8; ++j) dst[j] = __float2half_rn(w8[j]);
        }
#pragma unroll
        for (int q = 0; q < RM; ++q) {
            if (q >= nrm) break;   // (uniform)
            const int xr = q * BM + tr;
            const int sr = src[xr];
            if (a.xh_vec) {   // FP16 rows, 16-byte aligned: 8 values in one load (gate / up: the caller's rows_f16 of the same
                // F32 rows - __float2half_rn as below, so the same bits - not 36 conversions of them, a block column each)
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (sr >= 0) v = *reinterpret_cast<const uint4*>(a.xh + (size_t) sr * a.ldx + (size_t) kb * 32 + tq * 8);
                *reinterpret_cast<uint4*>(&Tl.x[xr][tq * 8]) = v;
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    __half v = __float2half_rn(0.0f);
                    if (sr >= 0) {
                        const size_t at = (size_t) sr * a.ldx + (size_t) kb * 32 + tq * 8 + j;
                        v = GATE_UP ? __float2half_rn(a.xf[at]) : __ushort_as_half(a.xh[at]);
                    }
                    Tl.x[xr][tq * 8 + j] = v;
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            wm::fragment<wm::matrix_a, 16, 16, 16, wh, wm::row_major> fa[RM];
#pragma unroll
            for (int q = 0; q < RM; ++q)
                if (q < nrm) wm::load_matrix_sync(fa[q], (const wh*) &Tl.x[q * BM + wm_ * 16][kk], kLdT);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                wm::fragment<wm::matrix_b, 16, 16, 16, wh, wm::col_major> fb;
                wm::load_matrix_sync(fb, (const wh*) &Tl.wg[(wn + j) * 16][kk], kLdT);
#pragma unroll
                for (int q = 0; q < RM; ++q)
                    if (q < nrm) wm::mma_sync(fg[q][j], fa[q], fb, fg[q][j]);
                if (TWO) {
                    wm::load_matrix_sync(fb, (const wh*) &Tl.wu[(wn + j) * 16][kk], kLdT);
#pragma unroll
                    for (int q = 0; q < RM; ++q)
                        if (q < nrm) wm::mma_sync(fu[q][j], fa[q], fb, fu[q][j]);
                }
            }
        }
        __syncthreads();
    }
    float* ow = reinterpret_cast<float*>(smem) + (size_t) warp * 16 * 16;   // (the K loop's last barrier: tiles free)
    const int lane = tid & 31;
#pragma unroll
    for (int q = 0; q < RM; ++q)
    for (int j = 0; j < 2; ++j) {
        if (q >= nrm) break;   // (uniform)
        if (TWO)
            for (int i = 0; i < (int) fg[q][j].num_elements; ++i)
                fg[q][j].x[i] = swiglu(fg[q][j].x[i], fu[q][j].x[i], a.limit);
        wm::store_matrix_sync(ow, fg[q][j], 16, wm::mem_row_major);
        __syncthreads();   // (uniform: every warp stores, then reads its own tile)
        for (int i = lane; i < 16 * 16; i += 32) {
            const int r = q * BM + wm_ * 16 + i / 16, c = c0 + (wn + j) * 16 + i % 16;
            if (r >= nr) continue;
            const size_t lr = (size_t) (r0 + r);
            if constexpr (!GATE_UP) a.y[lr * a.ldo + c] = ow[i];
            else a.h[lr * a.ldo + c] = __half_as_ushort(__float2half_rn(ow[i]));
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------- GEMVs
constexpr int kMaxJobs = 8;
struct Jobs {
    MvJob j[kMaxJobs];
};
// A Q8_0 block (2-byte aligned: its scale, then 32 codes) in 9 aligned 4-byte loads where decode<kQ8_0> takes 17 of 2
// bytes - the same codes and scale.  The 36 bytes read are the block's and, a block that starts 2 bytes past a 4-byte
// boundary, the 2 before it; a block on a boundary, the 2 after it: inside the row where the matrix starts on a 4-byte
// boundary and a row is an even number of blocks (mv / mv_heads check).  A GEMV whose weights are in the GPU's cache
// is bound by its loads, not by the memory: there the kernel is a tenth to a third faster (hy4's dense matrices,
// prefetched behind its sums).  MAYA_IQ_Q8_WIDE=0: decode<kQ8_0>, as before.
__device__ __forceinline__ void decode_q8_wide(const uint8_t* __restrict__ row, int kb, Sub& s) {
    const uint8_t* b = row + (size_t) kb * 34;
    const uint32_t odd = (uint32_t) ((uintptr_t) b & 2u);
    const uint32_t* m = (const uint32_t*) (b - odd);
    uint32_t w[9];
#pragma unroll
    for (int t = 0; t < 9; ++t) w[t] = m[t];
#pragma unroll
    for (int t = 0; t < 8; ++t) s.q[t] = (int) (odd ? w[t + 1] : (w[t] >> 16) | (w[t + 1] << 16));
    s.s0 = s.s1 = 1;
    s.d = __half2float(__ushort_as_half((uint16_t) (odd ? w[0] >> 16 : w[0] & 0xffffu)));
}
static bool q8_wide() {
    static const bool on = !(std::getenv("MAYA_IQ_Q8_WIDE") && std::getenv("MAYA_IQ_Q8_WIDE")[0] == '0');
    return on;
}
template <int T, int NC, bool WIDE = false>
__global__ void __launch_bounds__(kThreads) mv_kernel(const Jobs J) {
    __shared__ uint32_t tab[Ty<T>::TAB > 0 ? Ty<T>::TAB : 1];
    load_tab<T>(tab);
    __syncthreads();
    const MvJob& b = J.j[blockIdx.y];
    const int row = blockIdx.x * kWarps + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= b.n) return;
    const uint8_t* w = b.w + (size_t) row * b.ld;
    const int nsb = b.k / 32;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    for (int kb = lane; kb < nsb; kb += 32) {
        Sub s;
        if constexpr (WIDE) decode_q8_wide(w, kb, s);
        else decode<T>(w, kb, tab, s);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (c < b.ncol) {
                const int4* xp = (const int4*) (b.xq + (size_t) c * b.k + (size_t) kb * 32);
                acc[c] = fmaf(b.xd[(size_t) c * nsb + kb], sub_dot<T, kMinMV>(s, xp[0], xp[1]), acc[c]);
            }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c)
        if (c < b.ncol) {
            const float v = warp_sum(acc[c]);
            if (lane == 0) b.y[c * b.ycs + row] = b.alpha * v + (b.bias != nullptr ? b.bias[row] : 0.0f);
        }
}

// Q8_0 GEMVs with the activations in registers (mv_reg; MAYA_IQ_MV_REG=0: mv_kernel / mv_heads_kernel, as before).
// mv_kernel gives a row a warp, and every row's lanes read the activations again - each column's 32 int8 values and
// their scale for each of the lane's sub-blocks: as many load instructions as the weights take for one column, three
// more for every further one.  With the weights in the GPU's cache (hy4's dense matrices, read ahead behind its sums)
// those loads are what the kernel waits for: a window of four columns took twice a single column's time.  Here a lane
// reads its sub-blocks' activations once - every column's, kept in registers - and its warp takes R rows in turn (the
// job's rows over the grid's blocks, which the launch sizes to what the device runs at once).  A warp then waits on a
// row's own chain, so a sub-block's eight integer products are made side by side and added as a tree (the same
// integer), and the columns' sums over the lanes go level by level together (each column's own additions, in
// warp_sum's order).  A row's arithmetic is mv_kernel's otherwise - the same scales, products and order: the same bits.
// NS: sub-blocks a lane at most (rows of up to 1024 NS values)
template <int NC>
__device__ __forceinline__ void warp_sum_cols(float (&v)[NC]) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        float t[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) t[c] = __shfl_xor_sync(0xffffffffu, v[c], o);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            v[c] += t[c];
        }
    }
}
// (bx of nbx: this block among the job's)
template <int NC, int NS>
__device__ __forceinline__ void mv_reg_body(const MvJob& b, int bx, int nbx) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = (int) blockDim.x >> 5;
    const int nsb = b.k / 32;
    const int R = (b.n + nw * nbx - 1) / (nw * nbx);
    int row = bx * nw * R + warp;
    if (row >= b.n) return;   // (a whole warp)
    int4 xa[NS][NC], xb[NS][NC];
    float xs[NS][NC];
#pragma unroll
    for (int q = 0; q < NS; ++q)
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int kb = lane + 32 * q;
            const bool in = kb < nsb && c < b.ncol;
            const int4* xp = (const int4*) (b.xq + (size_t) (in ? c : 0) * b.k + (size_t) (in ? kb : 0) * 32);
            xa[q][c] = in ? xp[0] : make_int4(0, 0, 0, 0);
            xb[q][c] = in ? xp[1] : make_int4(0, 0, 0, 0);
            xs[q][c] = in ? b.xd[(size_t) c * nsb + kb] : 0.0f;
        }
    for (int i = 0; i < R && row < b.n; ++i, row += nw) {
        const uint8_t* w = b.w + (size_t) row * b.ld;
        uint32_t wr[NS][9], od[NS];
#pragma unroll
        for (int q = 0; q < NS; ++q) {   // (decode_q8_wide's 9 words a sub-block, the row's asked for together)
            const int kb = lane + 32 * q;
            const uint8_t* bp = w + (size_t) (kb < nsb ? kb : 0) * 34;
            od[q] = (uint32_t) ((uintptr_t) bp & 2u);
            const uint32_t* m = (const uint32_t*) (bp - od[q]);
#pragma unroll
            for (int t = 0; t < 9; ++t) wr[q][t] = kb < nsb ? m[t] : 0u;
        }
        float acc[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
#pragma unroll
        for (int q = 0; q < NS; ++q) {
            if (lane + 32 * q < nsb) {
                const float d = __half2float(__ushort_as_half((uint16_t) (od[q] ? wr[q][0] >> 16 : wr[q][0] & 0xffffu)));
                int qv[8];
#pragma unroll
                for (int t = 0; t < 8; ++t) qv[t] = (int) (od[q] ? wr[q][t + 1] : (wr[q][t] >> 16) | (wr[q][t + 1] << 16));
                float dt[NC];
#pragma unroll
                for (int c = 0; c < NC; ++c) {   // (sub_dot<kQ8_0>'s integer - its two chains' sum - and its scale)
                    const int4 a4 = xa[q][c], b4 = xb[q][c];
                    const int p0 = __dp4a(qv[0], a4.x, 0), p1 = __dp4a(qv[1], a4.y, 0), p2 = __dp4a(qv[2], a4.z, 0),
                              p3 = __dp4a(qv[3], a4.w, 0), p4 = __dp4a(qv[4], b4.x, 0), p5 = __dp4a(qv[5], b4.y, 0),
                              p6 = __dp4a(qv[6], b4.z, 0), p7 = __dp4a(qv[7], b4.w, 0);
                    dt[c] = fmul_no_fma(d, (float) (((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7))));
                }
#pragma unroll
                for (int c = 0; c < NC; ++c)
                    if (c < b.ncol) acc[c] = fmaf(xs[q][c], dt[c], acc[c]);
            }
        }
        warp_sum_cols<NC>(acc);
        if (lane == 0) {
#pragma unroll
            for (int c = 0; c < NC; ++c)
                if (c < b.ncol) b.y[c * b.ycs + row] = b.alpha * acc[c] + (b.bias != nullptr ? b.bias[row] : 0.0f);
        }
    }
}
// (the jobs' blocks one after another along x - job j's are [S.b[j], S.b[j + 1]): a job's share by its rows, where a
//  grid row a job gave a matrix of 1536 rows and one of 192 the same blocks)
struct MvRegSplit {
    int b[kMaxJobs + 1];
};
template <int NC, int NS>
__global__ void __launch_bounds__(kThreads) mv_reg_kernel(const Jobs J, const MvRegSplit S) {
    int j = 0;
#pragma unroll
    for (int i = 1; i < kMaxJobs; ++i) j += (int) blockIdx.x >= S.b[i] ? 1 : 0;
    MvJob b = J.j[0];
    int b0 = S.b[0], b1 = S.b[1];
#pragma unroll
    for (int i = 1; i < kMaxJobs; ++i)
        if (j == i) {
            b = J.j[i];
            b0 = S.b[i];
            b1 = S.b[i + 1];
        }
    mv_reg_body<NC, NS>(b, (int) blockIdx.x - b0, b1 - b0);
}
// ---------------------------------------------------------------- the prompt sets' light experts
// A set's experts of a few rows (<= kLightRows: a prompt of a few hundred tokens spreads ~10 over most of 384 experts)
// in the token kernels' form: each weight sub-block decoded once and dotted with every row's int8 input (rounded per 32
// values as the token path rounds them) - the weights read once at the memory's speed, where a 64-row GEMM tile did 64
// rows' work for them.  Each expert by its own rows: the light kernels take the experts of <= kLightRows rows, the tiles
// the others (SetArgs::skip_le: they skip the light ones) - every expert's sums in one fixed order whatever the set.
// Expert e's row i is input row e kLightRows + i of the scratch, output (local) row bounds[e] - row0 + i.
constexpr int kLightRows = 16;
constexpr int kLightMaxExp = 512;   // a set's experts at most (the scratch: kLightMaxExp kLightRows rows)

// grid (k / 32 / 8, n_exp kLightRows): the light experts' rows of k values (gate / up: F32 x[idx[lr]]; down: F16 h[lr],
// ldx apart) -> int8 q[e kLightRows + i][k], scales d[..][k / 32]
__global__ void __launch_bounds__(kThreads) light_q8_kernel(const float* __restrict__ xf, const uint16_t* __restrict__ xh,
                                                           const int* __restrict__ idx, int ldx, int k,
                                                           const int* __restrict__ bounds, int row0,
                                                           int8_t* __restrict__ q, float* __restrict__ d) {
    const int e = blockIdx.y / kLightRows, i = blockIdx.y % kLightRows;
    const int rows = bounds[e + 1] - bounds[e];
    const int b = blockIdx.x * kWarps + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (i >= rows || rows > kLightRows || b * 32 >= k) return;
    const int lr = bounds[e] - row0 + i;
    const size_t at = (size_t) b * 32 + lane, qr = (size_t) blockIdx.y;
    const float v = xf != nullptr ? xf[(size_t) idx[lr] * ldx + at] : __half2float(__ushort_as_half(xh[(size_t) lr * ldx + at]));
    float am = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    const float sc = am / 127.0f;   // (ds4_gguf.cu's q8_quant: the same operations)
    q[qr * k + at] = (int8_t) (am > 0.0f ? __float2int_rn(v / sc) : 0);
    if (lane == 0) d[qr * (k / 32) + b] = sc;
}

// grid (n_ff / 8 or n_embd / 8, n_exp): a light expert's rows, a warp a row of the weights (gate and up, or down), every
// row of the expert a pass -> h16 (the F16 swiglu) or y.  PS: the persistent grid (as the token kernels'), an item the
// full grid's block (bx, expert)
template <int T, int NE, bool GATE_UP, bool PS = false>
__global__ void __launch_bounds__(kThreads) light_kernel(const SetArgs a, const int8_t* __restrict__ xq,
                                                          const float* __restrict__ xd) {
    constexpr bool TWO = GATE_UP;
    constexpr bool CT = kCodes<T, PS>;
    __shared__ __align__(16) uint32_t tab[kTabW<T, CT>];
    const int K = GATE_UP ? a.n_embd : a.n_ff, N = GATE_UP ? a.n_ff : a.n_embd, nsb = K / 32;
    const int lane = threadIdx.x & 31;
    const size_t rb = row_bytes_t<T>(K);
    const int nbx = PS ? (N + kWarps - 1) / kWarps : 1;
    const int items = PS ? a.n_exp * nbx : 1;
    bool loaded = false;
    for (int it = PS ? (int) blockIdx.x : 0; it < items; it += PS ? (int) gridDim.x : 1) {
        const int e = PS ? it / nbx : (int) blockIdx.y, bx = PS ? it % nbx : (int) blockIdx.x;
        const int lo = a.bounds[e] - a.row0, ne = a.bounds[e + 1] - a.bounds[e];
        if (ne <= 0 || ne > NE) continue;   // (uniform: the tiles take an expert of more rows)
        if (!loaded) {   // (the codebook once a block: the only barrier, at the first live item - every warp is there)
            load_tab_k<T, CT>(tab);
            __syncthreads();
            loaded = true;
        }
        const int row = bx * kWarps + (threadIdx.x >> 5);
        if (row >= N) continue;   // (a warp's)
        const uint8_t* blob = a.wbase + (size_t) e * a.stride;
        const uint8_t* w0 = blob + a.tr[GATE_UP ? 0 : 2] + (size_t) row * rb;
        const uint8_t* w1 = blob + a.tr[1] + (size_t) row * rb;
        const size_t q0 = (size_t) e * kLightRows;
        float a0[NE], a1[NE];
#pragma unroll
        for (int i = 0; i < NE; ++i) a0[i] = a1[i] = 0.0f;
        for (int kb = lane; kb < nsb; kb += 32) {
            Sub s0, s1;
            decode<T, CT>(w0, kb, tab, s0);
            if (TWO) decode<T, CT>(w1, kb, tab, s1);
#pragma unroll
            for (int i = 0; i < NE; ++i)
                if (i < ne) {
                    const int4* xp = (const int4*) (xq + (q0 + i) * K + (size_t) kb * 32);
                    const int4 xa = xp[0], xb = xp[1];
                    const float dx = xd[(q0 + i) * nsb + kb];
                    a0[i] = fmaf(dx, sub_dot<T>(s0, xa, xb), a0[i]);
                    if (TWO) a1[i] = fmaf(dx, sub_dot<T>(s1, xa, xb), a1[i]);
                }
        }
#pragma unroll
        for (int i = 0; i < NE; ++i)
            if (i < ne) {
                const float v0 = warp_sum(a0[i]);
                const float v1 = TWO ? warp_sum(a1[i]) : 0.0f;
                if (lane == 0) {
                    const size_t lr = (size_t) (lo + i);
                    if constexpr (!GATE_UP) a.y[lr * a.ldo + row] = v0;
                    else a.h[lr * a.ldo + row] = __half_as_ushort(__float2half_rn(swiglu(v0, v1, a.limit)));
                }
            }
    }
}

// as ds4_gguf.cu's: sm_70 and later (AMD: RDNA 3 / 4), MAYA_DS4_NO_TC=1 keeps the F32 kernel - per device (the GPUs
// of a run need not be of one generation: one before sm_70 beside newer ones keeps its F32 kernel)
bool tc_ok() {
    static const bool off = [] {
        const char* v = std::getenv("MAYA_DS4_NO_TC");
        return v != nullptr && v[0] == '1';
    }();
    static std::atomic<int> known[64];   // 0: not asked yet, 1: no, 2: yes
    int dev = 0;
    if (off || cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    int k = known[dev].load(std::memory_order_relaxed);
    if (k == 0) {
        int major = 0;
        const bool ok = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major >= 7;
        k = ok ? 2 : 1;
        known[dev].store(k, std::memory_order_relaxed);
    }
    return k == 2;
}

// ---------------------------------------------------------------- dispatch
// F(T) for the type t at run time; false when it is not one of these
#define DS4_IQ_SWITCH(t, F)          \
    switch (t) {                     \
        case kIQ2_XXS: F(kIQ2_XXS); break; \
        case kIQ2_XS: F(kIQ2_XS); break;   \
        case kQ5_K: F(kQ5_K); break;       \
        case kIQ4_XS: F(kIQ4_XS); break;   \
        case kQ4_K: F(kQ4_K); break;       \
        case kIQ1_M: F(kIQ1_M); break;     \
        case kIQ4_NL: F(kIQ4_NL); break;   \
        default: return false;       \
    }
// ... and the dense matrices' types beside them (the GEMVs, the FP16 rows, decode_values)
#define DS4_IQ_SWITCH_MV(t, F)             \
    switch (t) {                           \
        case kQ8_0: F(kQ8_0); break;       \
        default: DS4_IQ_SWITCH(t, F)       \
    }
// ... and the experts' roles with the clamped SwiGLU (kActSwiglu), which also take Q6_K and Q8_0: the Q4_K_M quants'
// recipe gives Q6_K to some layers' down, and maya-hy4 rounds Hy4-flash's BF16 MTP experts to Q8_0 (expert_supported)
#define DS4_IQ_SWITCH_EXP(t, F)            \
    switch (t) {                           \
        case kQ8_0: F(kQ8_0); break;       \
        default: DS4_IQ_SWITCH(t, F)       \
    }

// IQ1's token / window kernels: RP rows passes a block (1 or 4), AH the loads a step ahead - measured per platform
// (ds4_gguf_test --bench-q), the defaults below; DS4_IQ_RP=1|4 and DS4_IQ_AHEAD=0|1 choose (the same sums either way)
struct Iq1Var {
    int rp;
    int ah;   // -1: the type's default (kAhead)
};
// the early loads by default: IQ1_M on AMD (a Radeon 8065S, 6 experts' gate / up: 200 -> 150 us); IQ1_S there and both
// on the V100 gain nothing from them
template <int T>
constexpr bool kAhead = false;
const Iq1Var& iq1_var() {
    static const Iq1Var v = [] {
        Iq1Var r{1, -1};
        if (const char* e = std::getenv("DS4_IQ_RP")) r.rp = std::atoi(e) == 4 ? 4 : 1;
        if (const char* e = std::getenv("DS4_IQ_AHEAD")) r.ah = std::atoi(e) != 0 ? 1 : 0;
        return r;
    }();
    return v;
}

// the persistent grids (kPersist): DS4_IQ_PERSIST (MAYA_DS4_IQ_PERSIST): 0 off, 1 on,
// unset: on for a device of compute capability 8.0 and up (measured about 2% slower on a V100); set_persist over it (tests)
int persist_env() {   // -1: not set
    static const int v = [] {
        const char* e = std::getenv("MAYA_DS4_IQ_PERSIST");
        if (e == nullptr) e = std::getenv("DS4_IQ_PERSIST");
        return e == nullptr ? -1 : (std::atoi(e) != 0 ? 1 : 0);
    }();
    return v;
}
// the current device's default: compute capability 8.0 and up
bool persist_dev_default() {
    static std::atomic<signed char> known[64];   // 0: not asked yet, 1: off, 2: on
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    int v = known[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        int major = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        v = major >= 8 ? 2 : 1;
        known[dev].store((signed char) v, std::memory_order_relaxed);
    }
    return v == 2;
}
// the token kernels' persistent form: their plain variant (RP 1, no early loads - DS4_IQ_RP=4 / DS4_IQ_AHEAD=1 keep
// the full grid's variants they ask for)
template <int T>
bool persist_plain() {
    if (!persist_on()) return false;   // (kPersist's types only)
    if constexpr (T == kIQ1_M) {
        const Iq1Var& v = iq1_var();
        return v.rp != 4 && !(v.ah >= 0 ? v.ah != 0 : kAhead<T>);
    }
    return true;
}
// a persistent grid of kernel K for `items` work items: the blocks the current device holds at once (its SMs times
// K's occupancy, asked once a device), at most one an item
template <auto K>
unsigned persist_blocks(long long items) {
    static std::atomic<int> known[64];   // 0: not asked yet, -1: not known (a block an item), else the blocks
    int dev = 0, v = -1;
    if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
        v = known[dev].load(std::memory_order_relaxed);
        if (v == 0) {
            int sms = 0, per = 0;
            if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
                cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, K, kThreads, 0) != cudaSuccess) {
                (void) cudaGetLastError();
                sms = per = 0;
            }
            v = sms > 0 && per > 0 ? sms * per : -1;
            known[dev].store(v, std::memory_order_relaxed);
        }
    }
    return (unsigned) std::max<long long>(1, v > 0 ? std::min<long long>(items, v) : items);
}

// (the down's rows of at most 8 sub-blocks - a member's block of the width: 4 rows a warp, each on 8 lanes, where 2
//  rows a warp left half the lanes idle and twice the blocks.  A row's lanes and their sum's order are the same - the
//  idle lanes added +0.0 - so the bits are.  MAYA_IQ_DN_RW4=0: 2 rows a warp, as before)
static bool dn_rw4() {
    static const bool on = !(std::getenv("MAYA_IQ_DN_RW4") && std::getenv("MAYA_IQ_DN_RW4")[0] == '0');
    return on;
}
// grid.x: the blocks of one pass (n / (kWarps RW))
template <int T, int NE>
void launch_gu(const Args& a, dim3 grid, cudaStream_t s) {
    if constexpr (kPersist<T>)
        if (persist_plain<T>()) {   // (an item a block (x, group) of the grid below)
            constexpr auto K = gate_up_kernel<T, NE, 1, false, kGuRW, true>;
            K<<<persist_blocks<K>((long long) grid.x * grid.y), kThreads, 0, s>>>(a, (int) grid.y);
            return;
        }
    if constexpr (T == kIQ1_M) {
        const Iq1Var& v = iq1_var();
        const bool rp = v.rp == 4 && grid.x % 4 == 0, ah = v.ah >= 0 ? v.ah != 0 : kAhead<T>;
        const dim3 g4(grid.x / 4, grid.y, grid.z);
        const int ng = (int) grid.y;
        if (rp && ah) { gate_up_kernel<T, NE, 4, true, kGuRW><<<g4, kThreads, 0, s>>>(a, ng); return; }
        if (rp) { gate_up_kernel<T, NE, 4, false, kGuRW><<<g4, kThreads, 0, s>>>(a, ng); return; }
        if (ah) { gate_up_kernel<T, NE, 1, true, kGuRW><<<grid, kThreads, 0, s>>>(a, ng); return; }
    }
    gate_up_kernel<T, NE, 1, false, kGuRW><<<grid, kThreads, 0, s>>>(a, (int) grid.y);
}
template <int T, int NE>
void launch_dn(const Args& a, dim3 grid, cudaStream_t s) {
    if constexpr (T != kIQ1_M) {
        const bool rw4 = dn_rw4() && a.n_ff / 32 <= 32 / 4 && a.n_embd % (kWarps * 4) == 0 && kDnRW == 2;
        const dim3 g4((unsigned) (a.n_embd / (kWarps * 4)), grid.y);
        if constexpr (!kPersist<T>)
            if (rw4) {
                down_kernel<T, NE, 1, false, 4><<<g4, kThreads, 0, s>>>(a, (int) grid.y);
                return;
            }
    }
    if constexpr (kPersist<T>)
        if (persist_plain<T>()) {
            constexpr auto K = down_kernel<T, NE, 1, false, kDnRW, true>;
            K<<<persist_blocks<K>((long long) grid.x * grid.y), kThreads, 0, s>>>(a, (int) grid.y);
            return;
        }
    if constexpr (T == kIQ1_M) {
        const Iq1Var& v = iq1_var();
        const bool rp = v.rp == 4 && grid.x % 4 == 0, ah = v.ah >= 0 ? v.ah != 0 : kAhead<T>;
        const dim3 g4(grid.x / 4, grid.y, grid.z);
        const int ng = (int) grid.y;
        if (rp && ah) { down_kernel<T, NE, 4, true><<<g4, kThreads, 0, s>>>(a, ng); return; }
        if (rp) { down_kernel<T, NE, 4, false><<<g4, kThreads, 0, s>>>(a, ng); return; }
        if (ah) { down_kernel<T, NE, 1, true><<<grid, kThreads, 0, s>>>(a, ng); return; }
    }
    down_kernel<T, NE><<<grid, kThreads, 0, s>>>(a, (int) grid.y);
}
// (a window of 5 or 6 tokens: the token kernels' own instances for up to 5 / 6 entries an expert, where it took the
//  8-entry one's code - an entry's sums are the same lanes' in the same order whatever the instance.  MAYA_IQ_NE56=0:
//  as before)
static bool ne56() {
    static const bool on = !(std::getenv("MAYA_IQ_NE56") && std::getenv("MAYA_IQ_NE56")[0] == '0');
    return on;
}
template <int T>
void gu_ne(const Args& a, dim3 grid, int ne, cudaStream_t s) {
    if (ne <= 1) launch_gu<T, 1>(a, grid, s);
    else if (ne <= 4) launch_gu<T, 4>(a, grid, s);
    else if (ne <= 5 && ne56()) launch_gu<T, 5>(a, grid, s);
    else if (ne <= 6 && ne56()) launch_gu<T, 6>(a, grid, s);
    else if (ne <= 8) launch_gu<T, 8>(a, grid, s);
    else launch_gu<T, 16>(a, grid, s);
}
template <int T>
void dn_ne(const Args& a, dim3 grid, int ne, cudaStream_t s) {
    if (ne <= 1) launch_dn<T, 1>(a, grid, s);
    else if (ne <= 4) launch_dn<T, 4>(a, grid, s);
    else if (ne <= 5 && ne56()) launch_dn<T, 5>(a, grid, s);
    else if (ne <= 6 && ne56()) launch_dn<T, 6>(a, grid, s);
    else if (ne <= 8) launch_dn<T, 8>(a, grid, s);
    else launch_dn<T, 16>(a, grid, s);
}
static int tc_rows_mult() {   // (set_tc_kernel's RM for this device: DS4_IQ_TC_RM, else 4 on gfx11, else 1)
    static const int env = [] {
        const char* v = std::getenv("DS4_IQ_TC_RM");
        if (v == nullptr) return 0;
        const int n = std::atoi(v);
        return n >= 4 ? 4 : n >= 2 ? 2 : 1;
    }();
    if (env > 0) return env;
    return 1;
}
template <int T, bool GU>
void launch_set(const SetArgs& a, dim3 grid, cudaStream_t s) {
    if (tc_ok()) {
        SetArgs b = a;   // (gate / up: FP16 rows when the caller gave them - set_gate_up's x16)
        b.xh_vec = b.xh != nullptr && ((uintptr_t) b.xh & 15) == 0 && (b.ldx & 7) == 0 ? 1 : 0;
        // a block's rows, 64 x rm, for the sets whose busiest expert has more than 64 rows: 4 on AMD gfx11 (a Radeon
        // 8065S, Maya-XS's IQ1_S sets: prompts 2K / 8K / 32K +10 / +11 / +10 %, the same tokens), 1 elsewhere (not
        // measured); DS4_IQ_TC_RM=N (1, 2, 4) sets it
        const int rm = tc_rows_mult();
        if (rm > 1 && a.max_rows > BM) {
            dim3 g2 = grid;
            g2.x = (unsigned) ((a.max_rows + BM * rm - 1) / (BM * rm));
            if (rm == 4) set_tc_kernel<T, GU, 4><<<g2, kThreads, 0, s>>>(b);
            else set_tc_kernel<T, GU, 2><<<g2, kThreads, 0, s>>>(b);
            return;
        }
        set_tc_kernel<T, GU><<<grid, kThreads, 0, s>>>(b);
        return;
    }
    if (a.max_rows <= 16) {   // (a block of 64 rows would do 64 rows' FMAs for the few there are)
        grid.x = (unsigned) ((a.max_rows + 15) / 16);
        set_kernel<T, GU, 16><<<grid, kThreads, 0, s>>>(a);
        return;
    }
    set_kernel<T, GU, BM><<<grid, kThreads, 0, s>>>(a);
}
// the light sets' int8 rows, per device and stream (kLightMaxExp kLightRows rows of k): the default stream is one handle
// on every device (and a destroyed stream's handle may come back on another)
struct LightBuf {
    int8_t* q = nullptr;
    float* d = nullptr;
    size_t cap = 0;
};
std::mutex g_lmu;
std::map<std::pair<int, cudaStream_t>, LightBuf> g_light;
LightBuf* light_buf(cudaStream_t s, int k) {
    std::lock_guard<std::mutex> lk(g_lmu);
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return nullptr;
    LightBuf& b = g_light[{dev, s}];
    const size_t need = (size_t) kLightMaxExp * kLightRows * (size_t) std::max(k, 8192);
    if (b.cap < need) {
        if (b.q != nullptr) cudaFree(b.q);
        if (b.d != nullptr) cudaFree(b.d);
        b = LightBuf{};
        if (cudaMalloc(&b.q, need) != cudaSuccess || cudaMalloc(&b.d, need / 32 * sizeof(float)) != cudaSuccess) {
            std::fprintf(stderr, "ds4 iq: the light sets' scratch (%zu MB) failed\n", need >> 20);
            return nullptr;
        }
        b.cap = need;
    }
    return &b;
}
bool light_on() {   // MAYA_DS4_NO_LIGHT=1: every set through the GEMM tiles
    static const bool on = [] {
        const char* v = std::getenv("MAYA_DS4_NO_LIGHT");
        return !(v != nullptr && v[0] == '1');
    }();
    return on;
}
template <int T, bool GU>
void launch_light(const SetArgs& a, const LightBuf& b, cudaStream_t s) {
    const dim3 grid((unsigned) (((GU ? a.n_ff : a.n_embd) + kWarps - 1) / kWarps), (unsigned) a.n_exp);
    if constexpr (kPersist<T>)
        if (a.max_rows <= 4 && persist_on()) {   // (experts of a few rows: the codebook a block is then the cost)
            constexpr auto K = light_kernel<T, 4, GU, true>;
            K<<<persist_blocks<K>((long long) grid.x * grid.y), kThreads, 0, s>>>(a, b.q, b.d);
            return;
        }
    if (a.max_rows <= 4) light_kernel<T, 4, GU><<<grid, kThreads, 0, s>>>(a, b.q, b.d);
    else if (a.max_rows <= 8) light_kernel<T, 8, GU><<<grid, kThreads, 0, s>>>(a, b.q, b.d);
    else light_kernel<T, kLightRows, GU><<<grid, kThreads, 0, s>>>(a, b.q, b.d);
}
// the gate / up's inputs (the up's own type too) and the down's in whole blocks of their types (256 values; IQ4_NL's 32)
bool k_whole(int n_embd, int n_ff, int tg, int td) {
    return n_embd % block_values(tg) == 0 && n_ff % block_values(td) == 0;
}
bool light_set(const SetArgs& a, bool gu, cudaStream_t s) {
    const int K = gu ? a.n_embd : a.n_ff;
    LightBuf* b = light_buf(s, K);
    if (b == nullptr) return false;
    const dim3 gq((unsigned) ((K / 32 + kWarps - 1) / kWarps), (unsigned) (a.n_exp * kLightRows));
    light_q8_kernel<<<gq, kThreads, 0, s>>>(gu ? a.xf : nullptr, gu ? nullptr : a.xh, a.idx, a.ldx, K, a.bounds,
               a.row0, b->q, b->d);
    if (gu) {
        if (a.tg == kMXFP4) {
            launch_light<kMXFP4, true>(a, *b, s);
            return true;
        }
#define LG_(T) launch_light<T, true>(a, *b, s)
        DS4_IQ_SWITCH_EXP(a.tg, LG_)
#undef LG_
    } else {
        if (a.td == kMXFP4) {
            launch_light<kMXFP4, false>(a, *b, s);
            return true;
        }
#define LD_(T) launch_light<T, false>(a, *b, s)
        DS4_IQ_SWITCH_EXP(a.td, LD_)
#undef LD_
    }
    return true;
}

// (5 to 8 columns: their own instance - a window of that many tokens need not pay for sixteen; a column's sums are the
//  same lanes' in the same order whatever the instance.  MAYA_IQ_MV8=0: as before)
static bool mv8() {
    static const bool on = !(std::getenv("MAYA_IQ_MV8") && std::getenv("MAYA_IQ_MV8")[0] == '0');
    return on;
}
// (5 and 6 columns their own instances too, and the heads' GEMVs' 5, 6 and 8: a window of 5 tokens paid for 8 - or, the
//  heads', for 16 - columns' code.  The same lanes in the same order: the same bits.  MAYA_IQ_MV56=0: as before)
static bool mv56() {
    static const bool on = !(std::getenv("MAYA_IQ_MV56") && std::getenv("MAYA_IQ_MV56")[0] == '0');
    return on;
}
static bool mv_reg_on() {
    static const bool on = !(std::getenv("MAYA_IQ_MV_REG") && std::getenv("MAYA_IQ_MV_REG")[0] == '0');
    return on;
}
// (the columns from which mv_reg is taken: a single column's GEMV waits on its weights, not on its activations - a
//  row a warp reads them at the cache's pace: a window of one token was slower on mv_reg, of two and of three 3% and
//  7% faster.  MAYA_IQ_MV_REG_MIN: another count)
static int mv_reg_min() {
    static const int v = std::getenv("MAYA_IQ_MV_REG_MIN") ? std::max(1, std::atoi(std::getenv("MAYA_IQ_MV_REG_MIN"))) : 2;
    return v;
}
// the blocks the device runs at once of an mv_reg instance: its SMs times the blocks of the instance one holds (the
// kernel's registers the limit) - by instance (NC, NS; HEADS: the heads' kernel) and device
// (a block of 128 threads: the kernel's registers let an SM run few of its threads at once - 8 warps of an instance
//  of 3072-value rows and 4 columns in blocks of 256, 12 in blocks of 128 - and the smaller blocks fit beside another
//  kernel's.  MAYA_IQ_MV_REG_THREADS: another size, a multiple of 32 up to 256)
static int mv_reg_threads() {
    static const int v = [] {
        const char* e = std::getenv("MAYA_IQ_MV_REG_THREADS");
        const int t = e ? std::atoi(e) : 128;
        return t >= 32 && t <= kThreads && t % 32 == 0 ? t : 128;
    }();
    return v;
}
template <int NC, int NS>
static int mv_reg_fit() {
    constexpr int kDev = 64;
    static std::atomic<int> fit[kDev];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kDev) dev = 0;
    int f = fit[dev].load(std::memory_order_relaxed);
    if (f > 0) return f;
    cudaDeviceProp p{};
    const int sms = cudaGetDeviceProperties(&p, dev) == cudaSuccess && p.multiProcessorCount > 0 ? p.multiProcessorCount : 32;
    int nb = 1;
    const cudaError_t e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, mv_reg_kernel<NC, NS>, mv_reg_threads(), 0);
    if (e != cudaSuccess) (void) cudaGetLastError();
    f = sms * std::max(1, nb);
    fit[dev].store(f, std::memory_order_relaxed);
    return f;
}
template <int NC, int NS>
static void mv_reg_go(const Jobs& J, int nj, cudaStream_t s) {
    // a job's blocks: its share of what fits, by its rows - one at least, and no more than a block a row a warp
    const int fit = mv_reg_fit<NC, NS>(), nw = mv_reg_threads() / 32;
    long long rows = 0;
    for (int i = 0; i < nj; ++i) rows += J.j[i].n;
    MvRegSplit S{};
    int at = 0;
    for (int i = 0; i < kMaxJobs; ++i) {
        S.b[i] = at;
        if (i < nj) {
            const int r8 = (J.j[i].n + nw - 1) / nw;
            at += std::max(1, std::min(r8, (int) ((long long) fit * J.j[i].n / std::max(1LL, rows))));
        }
    }
    S.b[kMaxJobs] = at;
    for (int i = nj; i <= kMaxJobs; ++i) S.b[i] = at;   // (no block past the last job's)
    mv_reg_kernel<NC, NS><<<dim3((unsigned) at), mv_reg_threads(), 0, s>>>(J, S);
}
// (NS: 1..3; false: no instance for these counts)
template <int NS>
static bool mv_reg_launch(const Jobs& J, int nj, int max_c, cudaStream_t s) {
#define MR_(NC) { mv_reg_go<NC, NS>(J, nj, s); return true; }
    if (max_c <= 1) MR_(1)
    if (max_c <= 2) MR_(2)
    if (max_c <= 3) MR_(3)
    if (max_c <= 4) MR_(4)
    if (max_c <= 5) MR_(5)
    if (max_c <= 6) MR_(6)
    if (max_c <= 8) MR_(8)
#undef MR_
    return false;
}
template <int T>
void mv_nc(const Jobs& J, int nj, int max_n, int max_c, cudaStream_t s, bool wide = false) {
    const dim3 grid((unsigned) ((max_n + kWarps - 1) / kWarps), (unsigned) nj);
    if constexpr (T == kQ8_0)
        if (wide && mv_reg_on() && max_c <= 8 && max_c >= mv_reg_min()) {
            int max_k = 0;
            for (int i = 0; i < nj; ++i) max_k = std::max(max_k, J.j[i].k);
            if (max_k <= 1024 && mv_reg_launch<1>(J, nj, max_c, s)) return;
            if (max_k > 1024 && max_k <= 2048 && mv_reg_launch<2>(J, nj, max_c, s)) return;
            if (max_k > 2048 && max_k <= 3072 && mv_reg_launch<3>(J, nj, max_c, s)) return;
        }
    if constexpr (T == kQ8_0)
        if (wide && mv56() && mv8()) {   // (every job's blocks readable in aligned words: mv's check)
            if (max_c <= 1) mv_kernel<T, 1, true><<<grid, kThreads, 0, s>>>(J);
            else if (max_c <= 4) mv_kernel<T, 4, true><<<grid, kThreads, 0, s>>>(J);
            else if (max_c <= 5) mv_kernel<T, 5, true><<<grid, kThreads, 0, s>>>(J);
            else if (max_c <= 6) mv_kernel<T, 6, true><<<grid, kThreads, 0, s>>>(J);
            else if (max_c <= 8) mv_kernel<T, 8, true><<<grid, kThreads, 0, s>>>(J);
            else mv_kernel<T, 16, true><<<grid, kThreads, 0, s>>>(J);
            return;
        }
    if (max_c <= 1) mv_kernel<T, 1><<<grid, kThreads, 0, s>>>(J);
    else if (max_c <= 4) mv_kernel<T, 4><<<grid, kThreads, 0, s>>>(J);
    else if (max_c <= 5 && mv56()) mv_kernel<T, 5><<<grid, kThreads, 0, s>>>(J);
    else if (max_c <= 6 && mv56()) mv_kernel<T, 6><<<grid, kThreads, 0, s>>>(J);
    else if (max_c <= 8 && mv8()) mv_kernel<T, 8><<<grid, kThreads, 0, s>>>(J);
    else mv_kernel<T, 16><<<grid, kThreads, 0, s>>>(J);
}
}  // namespace

bool supported(int t) { return t != kQ8_0 && block_bytes(t) > 0; }
bool expert_supported(int t) { return t == kQ8_0 || supported(t); }
bool mv_supported(int t) { return block_bytes(t) > 0; }

int block_bytes(int t) {
    switch (t) {
        case kQ8_0: return Ty<kQ8_0>::B;
        case kIQ2_XXS: return Ty<kIQ2_XXS>::B;
        case kIQ2_XS: return Ty<kIQ2_XS>::B;
        case kQ5_K: return Ty<kQ5_K>::B;
        case kIQ4_XS: return Ty<kIQ4_XS>::B;
        case kQ4_K: return Ty<kQ4_K>::B;
        case kIQ1_M: return Ty<kIQ1_M>::B;
        case kIQ4_NL: return Ty<kIQ4_NL>::B;
        default: return 0;
    }
}

const char* name(int t) {
    switch (t) {
        case kQ8_0: return "Q8_0";
        case kIQ2_XXS: return "IQ2_XXS";
        case kIQ2_XS: return "IQ2_XS";
        case kQ5_K: return "Q5_K";
        case kIQ4_XS: return "IQ4_XS";
        case kQ4_K: return "Q4_K";
        case kIQ1_M: return "IQ1_M";
        case kIQ4_NL: return "IQ4_NL";
        default: return "?";
    }
}

bool gate_up(const Args& a, int groups, int ne_max, cudaStream_t s) {
    if (!k_whole(a.n_embd, 0, a.tg, 0) || a.n_ff % (kWarps * kGuRW) != 0) return false;
    const dim3 grid((unsigned) (a.n_ff / (kWarps * kGuRW)), (unsigned) groups);
#define GU_(T) gu_ne<T>(a, grid, ne_max, s)
    DS4_IQ_SWITCH_EXP(a.tg, GU_)
#undef GU_
    return true;
}

bool down(const Args& a, int groups, int ne_max, cudaStream_t s) {
    if (a.n_ff % block_values(a.td) != 0 || a.n_embd % (kWarps * kDnRW) != 0) return false;
    const dim3 grid((unsigned) (a.n_embd / (kWarps * kDnRW)), (unsigned) groups);
#define DN_(T) dn_ne<T>(a, grid, ne_max, s)
    DS4_IQ_SWITCH_EXP(a.td, DN_)
#undef DN_
    return true;
}

bool light_gate_up(const SetArgs& a, cudaStream_t s) {   // (both roles' blocks whole, as for the down)
    if (a.n_exp > kLightMaxExp || !light_on() || !k_whole(a.n_embd, a.n_ff, a.tg, a.td)) return false;
    return light_set(a, true, s);
}
bool light_down(const SetArgs& a, cudaStream_t s) {
    if (a.n_exp > kLightMaxExp || !light_on() || !k_whole(a.n_embd, a.n_ff, a.tg, a.td)) return false;
    return light_set(a, false, s);
}

bool persist_on() {
    const int e = persist_env();
    return e >= 0 ? e != 0 : persist_dev_default();
}



bool set_gate_up(const SetArgs& a, cudaStream_t s) {
    if (!k_whole(a.n_embd, 0, a.tg, 0) || a.n_ff % BN != 0) return false;
    SetArgs t = a;
    if (light_gate_up(a, s)) {   // the experts of a few rows; the tiles the others
        if (a.max_rows <= kLightRows) return true;
        t.skip_le = kLightRows;
    }
    const dim3 grid((unsigned) ((a.max_rows + BM - 1) / BM), (unsigned) (a.n_ff / BN), (unsigned) a.n_exp);
#define SG_(T) launch_set<T, true>(t, grid, s)
    DS4_IQ_SWITCH_EXP(a.tg, SG_)
#undef SG_
    return true;
}

bool set_down(const SetArgs& a, cudaStream_t s) {
    if (a.n_ff % block_values(a.td) != 0 || a.n_embd % BN != 0) return false;
    SetArgs t = a;
    if (light_down(a, s)) {
        if (a.max_rows <= kLightRows) return true;
        t.skip_le = kLightRows;
    }
    const dim3 grid((unsigned) ((a.max_rows + BM - 1) / BM), (unsigned) (a.n_embd / BN), (unsigned) a.n_exp);
#define SD_(T) launch_set<T, false>(t, grid, s)
    DS4_IQ_SWITCH_EXP(a.td, SD_)
#undef SD_
    return true;
}

bool mv(const MvJob* jobs, int n, cudaStream_t s) {
    // the jobs by type, up to kMaxJobs a launch
    bool done[64] = {};
    if (n > 64) return false;
    for (int i = 0; i < n; ++i)
        while (!done[i]) {
            const int t = jobs[i].type;
            Jobs J{};
            int nj = 0, max_n = 0, max_c = 1;
            bool wide = t == kQ8_0 && q8_wide();   // (decode_q8_wide: every job on a 4-byte boundary, rows of an even
            for (int k = i; k < n && nj < kMaxJobs; ++k) {   //  number of blocks)
                if (done[k] || jobs[k].type != t) continue;
                if (jobs[k].k % block_values(t) != 0 || jobs[k].ncol < 1 || jobs[k].ncol > 16) return false;
                wide = wide && ((uintptr_t) jobs[k].w & 3u) == 0 && jobs[k].k % 64 == 0 &&
                       jobs[k].ld == (size_t) jobs[k].k / 32 * 34;
                J.j[nj++] = jobs[k];
                max_n = std::max(max_n, jobs[k].n);
                max_c = std::max(max_c, jobs[k].ncol);
                done[k] = true;
            }
#define MV_(T) mv_nc<T>(J, nj, max_n, max_c, s, wide)
            DS4_IQ_SWITCH_MV(t, MV_)
#undef MV_
        }
    return true;
}
// ---------------------------------------------------------------- the busy experts' FP16 weights (f16_rows)
// 8 values a thread: row r's sub-block kb, piece p - deq8's values rounded as the tensor-core tiles round them
template <int T>
__global__ void __launch_bounds__(kThreads) f16_rows_kernel(const uint8_t* __restrict__ w, int k, int n,
                                                             uint16_t* __restrict__ dst, int ldd) {
    __shared__ uint32_t tab[Ty<T>::TAB > 0 ? Ty<T>::TAB : 1];
    load_tab<T>(tab);
    __syncthreads();
    const int nq = k / 8;
    const size_t rb = row_bytes_t<T>(k);
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < (long long) n * nq;
         i += (long long) gridDim.x * blockDim.x) {
        const int r = (int) (i / nq), q = (int) (i % nq);
        float w8[8];
        deq8<T>(w + (size_t) r * rb, q >> 2, q & 3, tab, w8);
        union {
            uint4 v;
            uint16_t h[8];
        } u;
#pragma unroll
        for (int j = 0; j < 8; ++j) u.h[j] = __half_as_ushort(__float2half_rn(w8[j]));
        *reinterpret_cast<uint4*>(dst + (size_t) r * ldd + (size_t) q * 8) = u.v;
    }
}
__global__ void __launch_bounds__(kThreads) gather_f16_kernel(const uint16_t* __restrict__ x, int ldx,
                                                               const int* __restrict__ idx, int n, int k,
                                                               uint16_t* __restrict__ dst) {
    const int nq = k / 8;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < (long long) n * nq;
         i += (long long) gridDim.x * blockDim.x) {
        const int r = (int) (i / nq), q = (int) (i % nq);
        *reinterpret_cast<uint4*>(dst + (size_t) r * k + (size_t) q * 8) =
            *reinterpret_cast<const uint4*>(x + (size_t) idx[r] * ldx + (size_t) q * 8);
    }
}
__global__ void __launch_bounds__(kThreads) swiglu_f16_kernel(const float* __restrict__ gu, int ld, int n, int ff,
                                                               float limit, uint16_t* __restrict__ h, int ldh) {
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < (long long) n * ff;
         i += (long long) gridDim.x * blockDim.x) {
        const int r = (int) (i / ff), c = (int) (i % ff);
        const float* g = gu + (size_t) r * ld;
        h[(size_t) r * ldh + c] = __half_as_ushort(__float2half_rn(swiglu(g[c], g[ff + c], limit)));
    }
}
static unsigned grid_for(long long items) {
    return (unsigned) std::max<long long>(1, std::min<long long>(4096, (items + kThreads - 1) / kThreads));
}
bool f16_rows(int type, const uint8_t* w, int k, int n, uint16_t* dst, int ldd, cudaStream_t s) {
    if (k % block_values(type) != 0 || k % 32 != 0 || n < 1 || ldd % 8 != 0 || ((uintptr_t) dst & 15) != 0)
        return false;
    const unsigned blocks = grid_for((long long) n * (k / 8));
#define FR_(T) f16_rows_kernel<T><<<blocks, kThreads, 0, s>>>(w, k, n, dst, ldd)
    DS4_IQ_SWITCH_MV(type, FR_)
#undef FR_
    return cudaGetLastError() == cudaSuccess;
}
void gather_f16(const uint16_t* x, int ldx, const int* idx, int n, int k, uint16_t* dst, cudaStream_t s) {
    gather_f16_kernel<<<grid_for((long long) n * (k / 8)), kThreads, 0, s>>>(x, ldx, idx, n, k, dst);
}
void swiglu_f16(const float* gu, int ld, int n, int ff, float limit, uint16_t* h, int ldh, cudaStream_t s) {
    swiglu_f16_kernel<<<grid_for((long long) n * ff), kThreads, 0, s>>>(gu, ld, n, ff, limit, h, ldh);
}

}  // namespace maya::ds4::gguf::iq
