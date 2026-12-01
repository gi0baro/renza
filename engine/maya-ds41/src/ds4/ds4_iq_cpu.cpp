// src/ds4/ds4_iq_cpu.cpp - a GGUF's low-bit experts on the CPU lane (see ds4_gguf_cpu.hpp): the GLM CPU lane's native
// experts (src/kernels/cpu/native_expert.cpp), whose arithmetic is ggml-cpu's - and for IQ3_XXS / IQ3_S (Maya-S's
// down, Maya-M's gate / up / down), the IQ2s and IQ4_XS rows of our own, the same numbers bit for bit, faster.  On a
// CPU with AVX but not AVX2 (Sandy / Ivy Bridge) the IQ2_XXS / IQ2_S / IQ3_XXS / IQ3_S rows in 128-bit integer form,
// from the call's token count where they time faster than ggml-cpu's dot (iq_rows_avx1).
#include "ds4_gguf_cpu.hpp"
#include "ds4_cpu_prepare_rows.hpp"

#include "maya/kernels/cpu/iq2v_rows.hpp"
#include "maya/kernels/cpu/iq3v_rows.hpp"
#include "maya/kernels/cpu/native_expert.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"
#include "ggml-cpu.h"
#include "ggml.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <vector>
#include <thread>

#define IQ_X86 1
#include <immintrin.h>
#include <cpuid.h>
#if defined(IQ_X86) && (defined(__GNUC__) || defined(__clang__))
#define IQ_AVX2 __attribute__((target("avx2,fma")))
#else
#define IQ_AVX2
#endif

namespace maya::ds4::gguf {

namespace kc = maya::kernels::cpu;
namespace {
kc::NativeFmt native(const IqCpu& f) {   // (the fields the rows read; no lookups)
    kc::NativeFmt n;
    n.gu_type = f.tg;
    n.d_type = f.td;
    n.gu_act = f.gu_act;
    n.d_act = f.d_act;
    n.n_embd = f.n_embd;
    n.n_ff = f.n_ff;
    n.gu_row = f.gu_row;
    n.d_row = f.d_row;
    n.up_off = f.gu_row * (size_t) f.n_ff;
    n.down_off = 2 * n.up_off;
    n.bytes = n.down_off + f.d_row * (size_t) f.n_embd;
    n.act_bytes = f.act_bytes;
    n.h_bytes = f.h_bytes;
    return n;
}

struct IqCpuIsa {
    bool avx2 = false;
};
IqCpuIsa iq_isa() {
    IqCpuIsa c;
#if defined(IQ_X86)
    unsigned r[4] = {0, 0, 0, 0};
    auto cpuid = [&](unsigned leaf, unsigned sub) {
        __cpuid_count(leaf, sub, r[0], r[1], r[2], r[3]);
    };
    cpuid(0, 0);
    if (r[0] < 7) return c;
    cpuid(1, 0);
    if (!((r[2] >> 27) & 1u) || !((r[2] >> 28) & 1u)) return c;   // OSXSAVE, AVX
    const bool fma = (r[2] >> 12) & 1u;
    unsigned lo = 0, hi = 0;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    const unsigned long long xcr0 = ((unsigned long long) hi << 32) | lo;
    if ((xcr0 & 0x6) != 0x6) return c;
    cpuid(7, 0);
    c.avx2 = fma && ((r[1] >> 5) & 1u);   // (with FMA, as before)
#endif
    return c;
}
const IqCpuIsa& isa() {
    static const IqCpuIsa c = iq_isa();
    return c;
}

// same table, the signs are built in registers (the GLM rows' sgn7_vec / sgn_vec), and every token of a call applies
// the decoded chunk.  The arithmetic is ggml's to the bit: the same exact int32 lanes per block (lane l: the chunks'
// grid entries l, each times its 2 s + 1), then for each block fma(d_x d_y, lanes, acc) and hsum_float_8 (IQ3_XXS:
// times 0.25) - checked against ggml-cpu's own dot once per type (iq3_check), else ggml's rows are used.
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

#if defined(IQ_X86)
IQ_AVX2 inline float hsum_ggml(__m256 x) {   // ggml's hsum_float_8, the same additions in the same order
    __m128 r = _mm256_extractf128_ps(x, 1);
    r = _mm_add_ps(r, _mm256_castps256_ps128(x));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    return _mm_cvtss_f32(r);
}
// table entries into a vector without the shuffle port (ggml's _mm256_set_epi64x / _epi32 of table loads ends up in
// inserts, one shuffle each; here each entry is a broadcast load and the lanes are put together by dword blends)
IQ_AVX2 inline __m256i bq(const void* p) { return _mm256_castpd_si256(_mm256_broadcast_sd((const double*) p)); }
IQ_AVX2 inline __m256i tab4(const uint64_t* t, unsigned a, unsigned b, unsigned c, unsigned d) {   // qwords t[a] t[b] t[c] t[d]
    return _mm256_blend_epi32(_mm256_blend_epi32(bq(t + a), bq(t + b), 0x0C), _mm256_blend_epi32(bq(t + c), bq(t + d), 0xC0),
                              0xF0);
}
// the 8 sign bytes (-1 / +1) of each 7-bit sign index with its parity bit: ggml's keven_signs_q2xs, as +-1 bytes
alignas(64) uint64_t g_ks64[128];
void build_ks64() {
    for (int i = 0; i < 128; ++i) {
        int par = 0;
        for (int b = 0; b < 7; ++b) par ^= (i >> b) & 1;
        const int s = i | (par << 7);
        uint64_t v = 0;
        for (int j = 0; j < 8; ++j) v |= (uint64_t) (((s >> j) & 1) ? 0xFFu : 0x01u) << (8 * j);
        g_ks64[i] = v;
    }
}
IQ_AVX2 inline __m256i sgn7t(uint32_t w) {   // a chunk's four 7-bit sign indices (bits 0..27 of w)
    return tab4(g_ks64, w & 127u, (w >> 7) & 127u, (w >> 14) & 127u, (w >> 21) & 127u);
}
// IQ2_XXS's grid entry with its signs applied, for every grid index g and sign index i, at g << 7 | i (256 KB, built on
// first use): one lookup instead of two; the products are then (q8 + 128) x signed grid less 128 x the grid's pair sums
// (vpmaddubsw takes u8 x s8), the same integers as ggml's |grid| x signed q8
alignas(64) uint64_t g_ct2x[256 * 128];
bool g_ct16 = false;   // (own(): if faster here)
void build_ct2x() {
    for (int g = 0; g < 256; ++g)
        for (int i = 0; i < 128; ++i) {
            const uint64_t sg = g_ks64[i];   // (+-1 bytes)
            uint64_t v = 0;
            for (int j = 0; j < 8; ++j) {
                const int gb = (int) ((iq2xxs_grid[g] >> (8 * j)) & 255u);
                const int sb = ((sg >> (8 * j)) & 255u) == 0xFFu ? -gb : gb;
                v |= (uint64_t) (uint8_t) (int8_t) sb << (8 * j);
            }
            g_ct2x[(size_t) g << 7 | (size_t) i] = v;
        }
}

// rows [r0, r1) (out[t][r - r0]) of NT tokens; TY 16 = IQ2_XXS, 22 = IQ2_S, 18 = IQ3_XXS, 21 = IQ3_S.  A pair of
// 32-value chunks a step: grid magnitudes g1 / g2, sign vectors s1 / s2 (-1 / +1), scales c1 / c2 - decoded once - then
// every token: q8 times the signs, vpmaddubsw against the grid, vpmaddwd by the scales, into ggml's 8 int32 lanes
template <int TY, int NT>
IQ_AVX2 void iq_rows_avx2(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y, float* const* out, int r0,
                          int r1) {
    const bool ct = g_ct16;
    const __m256i k80 = _mm256_set1_epi8((char) 0x80);
    constexpr float K = 0.125f;
    constexpr size_t BB = sizeof(block_iq2_xxs);
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w + (size_t) r * rb;
        __m256 accf[NT];
        for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* blk = row + (size_t) i * BB;
            __m256i sumi[NT];
            for (int t = 0; t < NT; ++t) sumi[t] = _mm256_setzero_si256();
            uint16_t dh;
            std::memcpy(&dh, blk, 2);
            for (int ib = 0; ib < QK_K / 32; ib += 2) {
                __m256i g1, g2, s1, s2, c1, c2;
                const uint8_t* q = blk + 2 + 8 * ib;
                const uint32_t a0 = u32(q), a1 = u32(q + 4), b0 = u32(q + 8), b1 = u32(q + 12);
                if (ct) {   // (g1 / g2 the signed grids; s1 / s2 their 128 x pair sums)
                    g1 = tab4(g_ct2x, (a0 & 255u) << 7 | (a1 & 127u), ((a0 >> 8) & 255u) << 7 | ((a1 >> 7) & 127u),
                              ((a0 >> 16) & 255u) << 7 | ((a1 >> 14) & 127u), (a0 >> 24) << 7 | ((a1 >> 21) & 127u));
                    g2 = tab4(g_ct2x, (b0 & 255u) << 7 | (b1 & 127u), ((b0 >> 8) & 255u) << 7 | ((b1 >> 7) & 127u),
                              ((b0 >> 16) & 255u) << 7 | ((b1 >> 14) & 127u), (b0 >> 24) << 7 | ((b1 >> 21) & 127u));
                    s1 = _mm256_maddubs_epi16(k80, g1);
                    s2 = _mm256_maddubs_epi16(k80, g2);
                } else {
                    g1 = tab4(iq2xxs_grid, a0 & 255u, (a0 >> 8) & 255u, (a0 >> 16) & 255u, a0 >> 24);
                    g2 = tab4(iq2xxs_grid, b0 & 255u, (b0 >> 8) & 255u, (b0 >> 16) & 255u, b0 >> 24);
                    s1 = sgn7t(a1);
                    s2 = sgn7t(b1);
                }
                c1 = _mm256_set1_epi16((short) (2 * (a1 >> 28) + 1));
                c2 = _mm256_set1_epi16((short) (2 * (b1 >> 28) + 1));
                if (ct) {
                    for (int t = 0; t < NT; ++t) {
                        const int8_t* q8 = y[t][i].qs + 32 * ib;
                        const __m256i u1 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i*) q8), k80);   // (q8 + 128)
                        const __m256i u2 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i*) (q8 + 32)), k80);
                        const __m256i d1 = _mm256_sub_epi16(_mm256_maddubs_epi16(u1, g1), s1);
                        const __m256i d2 = _mm256_sub_epi16(_mm256_maddubs_epi16(u2, g2), s2);
                        sumi[t] = _mm256_add_epi32(sumi[t], _mm256_add_epi32(_mm256_madd_epi16(d1, c1), _mm256_madd_epi16(d2, c2)));
                    }
                    continue;
                }
                for (int t = 0; t < NT; ++t) {
                    const int8_t* q8 = y[t][i].qs + 32 * ib;
                    const __m256i d1 = _mm256_maddubs_epi16(g1, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*) q8), s1));
                    const __m256i d2 = _mm256_maddubs_epi16(g2, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*) (q8 + 32)), s2));
                    sumi[t] = _mm256_add_epi32(sumi[t], _mm256_add_epi32(_mm256_madd_epi16(d1, c1), _mm256_madd_epi16(d2, c2)));
                }
            }
            const float dx = h2f(dh);
            for (int t = 0; t < NT; ++t)
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(sumi[t]), accf[t]);
        }
        for (int t = 0; t < NT; ++t) out[t][r - r0] = K * hsum_ggml(accf[t]);
    }
}

// ---- IQ2_XXS re-coded at 4 bits a weight (the CPU lane's hottest experts, iq_cpu_q4x_*).  Every IQ2_XXS weight is
// one of six values (a grid byte 8, 25 or 43 with its sign), so a nibble holds it: codes 0-2 = +8 / +25 / +43, 3-5 =
// their negatives.  A row of n values: its blocks' codes (128 bytes a block: 32-byte pairs of chunks, the low nibble
// of byte w weight w of the pair's first chunk, the high nibble of its second), then the chunks' scales 2 s + 1 (8
// bytes a block), then the blocks' F16 d, padded to 32 bytes.  The rows are a nibble mask and a byte shuffle a 32
// values where the grid form is ~60 instructions a 64 (index fields, table loads, sign lookups), then the same per-
// token step as the one-table form ((q8 + 128) x signed value less 128 x the value's pair sums): the same exact int32
// lanes, the same float steps - ggml-cpu's dot to the bit (q4x_check), at twice the bytes.
size_t q4x_row_bytes(int n) {
    const size_t nb = (size_t) n / QK_K;
    return (nb * (128 + 8 + 2) + 31) & ~(size_t) 31;
}
// a grid entry's 8 magnitude codes (0-2, a byte each), a sign index's 8 sign offsets (3 where the weight is negative)
alignas(64) uint64_t g_q4m[256], g_q4s[128];
void build_q4x() {
    for (int g = 0; g < 256; ++g) {
        uint64_t v = 0;
        for (int j = 0; j < 8; ++j) {
            const int gb = (int) ((iq2xxs_grid[g] >> (8 * j)) & 255u);
            v |= (uint64_t) (gb == 0x08 ? 0 : gb == 0x19 ? 1 : 2) << (8 * j);
        }
        g_q4m[g] = v;
    }
    for (int i = 0; i < 128; ++i) {
        uint64_t v = 0;
        for (int j = 0; j < 8; ++j)
            if ((ksigns_iq2xs[i] >> j) & 1) v |= (uint64_t) 3 << (8 * j);
        g_q4s[i] = v;
    }
}
void q4x_convert_row(const uint8_t* src, int n, uint8_t* dst) {
    static std::once_flag once;
    std::call_once(once, build_q4x);
    const int nb = n / QK_K;
    int8_t* sc = (int8_t*) (dst + (size_t) nb * 128);
    uint8_t* dd = dst + (size_t) nb * (128 + 8);
    const size_t end = (size_t) nb * (128 + 8 + 2);
    std::memset(dst + end, 0, q4x_row_bytes(n) - end);
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = src + (size_t) i * sizeof(block_iq2_xxs);
        std::memcpy(dd + 2 * i, blk, 2);
        for (int ib = 0; ib < QK_K / 32; ib += 2) {   // (a pair of chunks: 32 bytes, the second chunk's codes high)
            const uint8_t* q = blk + 2 + 8 * ib;
            const uint32_t a0 = u32(q), a1 = u32(q + 4), b0 = u32(q + 8), b1 = u32(q + 12);
            sc[i * 8 + ib] = (int8_t) (2 * (a1 >> 28) + 1);
            sc[i * 8 + ib + 1] = (int8_t) (2 * (b1 >> 28) + 1);
            for (int k = 0; k < 4; ++k) {   // (8 weights: codes 0-5 a byte, added without carries)
                const uint64_t lo = g_q4m[(a0 >> (8 * k)) & 255u] + g_q4s[(a1 >> (7 * k)) & 127u];
                const uint64_t hi = g_q4m[(b0 >> (8 * k)) & 255u] + g_q4s[(b1 >> (7 * k)) & 127u];
                const uint64_t v = lo | (hi << 4);
                std::memcpy(dst + (size_t) i * 128 + (size_t) (ib / 2) * 32 + 8 * (size_t) k, &v, 8);
            }
        }
    }
}
bool q4x_grid_ok() {   // (every IQ2_XXS grid byte one of 8, 25, 43: the codes' premise)
    for (int g = 0; g < 256; ++g)
        for (int j = 0; j < 8; ++j) {
            const int b = (int) ((iq2xxs_grid[g] >> (8 * j)) & 255u);
            if (b != 0x08 && b != 0x19 && b != 0x2b) return false;
        }
    return true;
}
template <int NT>
IQ_AVX2 void q4x_rows_avx2(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y, float* const* out, int r0,
                           int r1) {
    const __m256i k80 = _mm256_set1_epi8((char) 0x80), k0f = _mm256_set1_epi8(0x0F);
    const __m256i tbl = _mm256_setr_epi8(8, 25, 43, -8, -25, -43, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,   //
                                         8, 25, 43, -8, -25, -43, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w + (size_t) r * rb;
        const int8_t* sc = (const int8_t*) (row + (size_t) nb * 128);
        const uint8_t* dd = row + (size_t) nb * (128 + 8);
        __m256 accf[NT];
        for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            __m256i sumi[NT];
            for (int t = 0; t < NT; ++t) sumi[t] = _mm256_setzero_si256();
            for (int p = 0; p < 4; ++p) {
                const __m256i x = _mm256_loadu_si256((const __m256i*) (row + (size_t) i * 128 + 32 * p));
                const __m256i v1 = _mm256_shuffle_epi8(tbl, _mm256_and_si256(x, k0f));
                const __m256i v2 = _mm256_shuffle_epi8(tbl, _mm256_and_si256(_mm256_srli_epi16(x, 4), k0f));
                const __m256i s1 = _mm256_maddubs_epi16(k80, v1), s2 = _mm256_maddubs_epi16(k80, v2);
                const __m256i c1 = _mm256_set1_epi16((short) sc[i * 8 + 2 * p]);
                const __m256i c2 = _mm256_set1_epi16((short) sc[i * 8 + 2 * p + 1]);
                for (int t = 0; t < NT; ++t) {
                    const int8_t* q8 = y[t][i].qs + 64 * p;
                    const __m256i u1 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i*) q8), k80);   // (q8 + 128)
                    const __m256i u2 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i*) (q8 + 32)), k80);
                    const __m256i d1 = _mm256_sub_epi16(_mm256_maddubs_epi16(u1, v1), s1);
                    const __m256i d2 = _mm256_sub_epi16(_mm256_maddubs_epi16(u2, v2), s2);
                    sumi[t] = _mm256_add_epi32(sumi[t], _mm256_add_epi32(_mm256_madd_epi16(d1, c1), _mm256_madd_epi16(d2, c2)));
                }
            }
            uint16_t dh;
            std::memcpy(&dh, dd + 2 * i, 2);
            const float dx = h2f(dh);
            for (int t = 0; t < NT; ++t)
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(sumi[t]), accf[t]);
        }
        for (int t = 0; t < NT; ++t) out[t][r - r0] = 0.125f * hsum_ggml(accf[t]);
    }
}
// the form's second-generation rows (maya/kernels/cpu/iq3v_rows.hpp) iq_cpu_q4x_ok took: 0 the rows above
int g_q4xv = 0;
// out[t][r - r0] for rows [r0, r1) of the form (rb = q4x_row_bytes(n)), 4 tokens a pass
void q4x_rows_n(const uint8_t* w, size_t rb, int n, const void* const* act, int nt, float* const* out, int r0, int r1) {
    if (g_q4xv > 0) return kc::iq3v::rows_q4x(g_q4xv, w, rb, n, act, nt, out, r0, r1);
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
            case 1: q4x_rows_avx2<1>(w, rb, nb, y, o, r0, r1); break;
            case 2: q4x_rows_avx2<2>(w, rb, nb, y, o, r0, r1); break;
            case 3: q4x_rows_avx2<3>(w, rb, nb, y, o, r0, r1); break;
            default: q4x_rows_avx2<4>(w, rb, nb, y, o, r0, r1); break;
        }
    }
}

int g_iq2v = 0;
template <int TY>
void iq_rows_n(const uint8_t* w, size_t rb, int n, const void* const* act, int nt, float* const* out, int r0, int r1) {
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
            case 1: iq_rows_avx2<TY, 1>(w, rb, nb, y, o, r0, r1); break;
            case 2: iq_rows_avx2<TY, 2>(w, rb, nb, y, o, r0, r1); break;
            case 3: iq_rows_avx2<TY, 3>(w, rb, nb, y, o, r0, r1); break;
            default: iq_rows_avx2<TY, 4>(w, rb, nb, y, o, r0, r1); break;
        }
    }
}

#endif  // IQ_X86

// out[t][r - r0] for the rows of `type` (an own type only)
void own_rows(int type, const uint8_t* w, size_t rb, int n, const void* const* act, int nt, float* const* out, int r0,
              int r1) {
#if defined(IQ_X86)
    if (type == GGML_TYPE_IQ2_XXS) {
        if (g_iq2v > 0) return kc::iq2v::rows(g_iq2v, w, rb, n, act, nt, out, r0, r1);
        return iq_rows_n<16>(w, rb, n, act, nt, out, r0, r1);
    }
#endif
    (void) type, (void) w, (void) rb, (void) n, (void) act, (void) nt, (void) out, (void) r0, (void) r1;
}

// a block's F16 scale: the first field, or (IQ1_M) the top nibbles of its four scale words
void put_scale(ggml_type t, uint8_t* blk, ggml_fp16_t d) {
    if (t != GGML_TYPE_IQ1_M) {
        std::memcpy(blk, &d, sizeof d);
        return;
    }
    for (int j = 0; j < 4; ++j) {
        uint16_t sw;
        std::memcpy(&sw, blk + QK_K / 8 + QK_K / 16 + 2 * j, 2);
        sw = (uint16_t) ((sw & 0x0fffu) | (((unsigned) d >> (4 * j)) & 15u) << 12);
        std::memcpy(blk + QK_K / 8 + QK_K / 16 + 2 * j, &sw, 2);
    }
}

// our rows against ggml-cpu's dot, bit for bit: random blocks of the type (its F16 scale a small normal value), Q8_K
// activations from ggml's quantizer, 1, 2, 3, 5 and 9 tokens, 13 rows of 8 blocks
bool own_check(int type) {
    ggml_cpu_init();
    const ggml_type t = (ggml_type) type;
    const int n = 2048, rows = 13;
    const size_t rb = ggml_row_size(t, n), bb = ggml_type_size(t), ab = ggml_row_size(GGML_TYPE_Q8_K, n);
    uint64_t st = 0x9E3779B97F4A7C15ull;
    auto next = [&st] {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        return st;
    };
    std::vector<uint8_t> w(rb * rows);
    for (auto& b : w) b = (uint8_t) next();
    for (size_t o = 0; o < w.size(); o += bb) {
        const ggml_fp16_t d = ggml_fp32_to_fp16(0.002f + 0.001f * (float) (next() % 16));
        put_scale(t, &w[o], d);
    }
    const auto* q8 = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K);
    const auto dot = ggml_get_type_traits_cpu(t)->vec_dot;
    for (int nt : {1, 2, 3, 5, 9}) {
        std::vector<uint8_t> a(ab * (size_t) nt);
        std::vector<float> x((size_t) n), got((size_t) nt * rows), ref((size_t) nt * rows);
        std::vector<const void*> ap((size_t) nt);
        std::vector<float*> op((size_t) nt);
        for (int k = 0; k < nt; ++k) {
            for (auto& v : x) v = ((float) (next() % 2001) - 1000.0f) * 1e-3f;
            q8->from_float(x.data(), a.data() + ab * (size_t) k, n);
            ap[(size_t) k] = a.data() + ab * (size_t) k;
            op[(size_t) k] = got.data() + (size_t) k * rows;
        }
        own_rows(type, w.data(), rb, n, ap.data(), nt, op.data(), 0, rows);
        for (int k = 0; k < nt; ++k)
            for (int r = 0; r < rows; ++r) dot(n, &ref[(size_t) k * rows + r], 0, w.data() + (size_t) r * rb, 0, ap[(size_t) k], 0, 1);
        if (std::memcmp(got.data(), ref.data(), got.size() * sizeof(float)) != 0) return false;
    }
    return true;
}

#if defined(IQ_X86)
// the 4-bit rows against ggml-cpu's IQ2_XXS dot, bit for bit: random blocks (a small normal F16 scale), Q8_K
// activations from ggml's quantizer, 1, 2, 3, 5 and 9 tokens, 13 rows of 8 blocks - re-coded, then dotted
bool q4x_check() {
    ggml_cpu_init();
    const ggml_type t = GGML_TYPE_IQ2_XXS;
    const int n = 2048, rows = 13;
    const size_t rb = ggml_row_size(t, n), bb = ggml_type_size(t), ab = ggml_row_size(GGML_TYPE_Q8_K, n);
    const size_t qb = q4x_row_bytes(n);
    uint64_t st = 0x9E3779B97F4A7C15ull;
    auto next = [&st] {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        return st;
    };
    std::vector<uint8_t> w(rb * rows), q((size_t) qb * rows);
    for (auto& b : w) b = (uint8_t) next();
    for (size_t o = 0; o < w.size(); o += bb) put_scale(t, &w[o], ggml_fp32_to_fp16(0.002f + 0.001f * (float) (next() % 16)));
    for (int r = 0; r < rows; ++r) q4x_convert_row(w.data() + (size_t) r * rb, n, q.data() + (size_t) r * qb);
    const auto* q8 = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K);
    const auto dot = ggml_get_type_traits_cpu(t)->vec_dot;
    for (int nt : {1, 2, 3, 5, 9}) {
        std::vector<uint8_t> a(ab * (size_t) nt);
        std::vector<float> x((size_t) n), got((size_t) nt * rows), ref((size_t) nt * rows);
        std::vector<const void*> ap((size_t) nt);
        std::vector<float*> op((size_t) nt);
        for (int k = 0; k < nt; ++k) {
            for (auto& v : x) v = ((float) (next() % 2001) - 1000.0f) * 1e-3f;
            q8->from_float(x.data(), a.data() + ab * (size_t) k, n);
            ap[(size_t) k] = a.data() + ab * (size_t) k;
            op[(size_t) k] = got.data() + (size_t) k * rows;
        }
        q4x_rows_n(q.data(), qb, n, ap.data(), nt, op.data(), 0, rows);
        for (int k = 0; k < nt; ++k)
            for (int r = 0; r < rows; ++r) dot(n, &ref[(size_t) k * rows + r], 0, w.data() + (size_t) r * rb, 0, ap[(size_t) k], 0, 1);
        if (std::memcmp(got.data(), ref.data(), got.size() * sizeof(float)) != 0) return false;
    }
    return true;
}

// The weights the variants are timed on (own()): rows of the type in a buffer larger than a CPU's
// caches, walked in turn - in the lane each call's experts come from RAM, and a form with a large table (IQ2_XXS's
// one-table forms: 256 KB) loses its edge to the weights' traffic there, which rows that stay in the caches (a small
// set timed over and over) never show: on Sun's Zen 5 a one-table form timed 39 us there against the blend form's 43
// ran a lane call in 5.5-6.2 ms against its 5.15; on streamed rows it times 94-121 us against 76-92
// (the rows' length: the engine's, when it said - iq_cpu_row_hint - else 4096.  A row's own work beside its blocks'
//  weighs more in short rows: on Sun's Zen 5 the AVX2 blend rows and the AVX-512 rows timed alike on rows of 4096 and
//  the lane's calls on rows of 1536 ran 6-11 % apart)
std::atomic<int> g_row_hint{0};
int tv_n() {
    const int h = g_row_hint.load(std::memory_order_relaxed);
    return h > 0 ? h : 4096;
}
struct TvBuf {
    std::vector<uint8_t> w;
    size_t rb = 0, rows = 0, at = 0;
    TvBuf(int type, size_t bytes) {
        const ggml_type t = (ggml_type) type;
        rb = ggml_row_size(t, tv_n());
        rows = std::max<size_t>(64, bytes / rb);
        w.resize(rb * rows);
        uint64_t st = 0x2545F4914F6CDD1Dull;
        for (size_t o = 0; o + 8 <= w.size(); o += 8) {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            std::memcpy(&w[o], &st, 8);
        }
        const size_t bb = ggml_type_size(t);
        const ggml_fp16_t d = ggml_fp32_to_fp16(0.003f);
        for (size_t o = 0; o + bb <= w.size(); o += bb) put_scale(t, &w[o], d);
    }
    const uint8_t* next(size_t n_rows) {   // the next n_rows, the oldest the caches hold the least
        if (at + n_rows > rows) at = 0;
        const uint8_t* p = w.data() + at * rb;
        at += n_rows;
        return p;
    }
};
// the time (us, best of 5 rounds) of 32 rows of 16 blocks of the type against nt tokens: ours with the IQ3 grids as
// broadcasts + blends (variant 1) or by vpgatherdd (2) - IQ2_XXS: its one-table form (2) - or the native lane's rows
// (0: the GLM lane's / ggml-cpu's), on big's rows when given (every call fresh ones), else on one small set
double time_variant(int type, int variant, int nt = 1, TvBuf* big = nullptr) {
    const ggml_type t = (ggml_type) type;
    const int n = big ? tv_n() : 4096, rows = std::max(8, 32 * 4096 / n);   // (the same work a call whatever n)
    const size_t rb = ggml_row_size(t, n), bb = ggml_type_size(t), ab = ggml_row_size(GGML_TYPE_Q8_K, n);
    std::vector<uint8_t> w(big ? 0 : rb * rows), a(ab * (size_t) nt);
    uint32_t s = 12345u;
    for (auto& b : w) b = (uint8_t) ((s = s * 1664525u + 1013904223u) >> 24);
    for (size_t o = 0; o < w.size(); o += bb) {
        const ggml_fp16_t d = ggml_fp32_to_fp16(0.003f);
        put_scale(t, &w[o], d);
    }
    auto rows_w = [&]() -> const uint8_t* { return big ? big->next((size_t) rows) : w.data(); };
    std::vector<float> x((size_t) n), y((size_t) rows * nt);
    std::vector<const void*> ap((size_t) nt);
    std::vector<float*> yp((size_t) nt);
    for (int k = 0; k < nt; ++k) {
        for (auto& v : x) v = (float) ((int) ((s = s * 1664525u + 1013904223u) >> 16) - 32768) / 32768.0f;
        ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(x.data(), a.data() + ab * (size_t) k, n);
        ap[(size_t) k] = a.data() + ab * (size_t) k;
        yp[(size_t) k] = y.data() + (size_t) rows * k;
    }
    kc::NativeFmt nf;   // (the native rows timed as a gate / up pair of the same rows: 2 x rows dots, as ours below)
    std::string err;
    if (variant == 0 && !kc::native_fmt(type, type, n, QK_K, nf, err)) return 1e30;
    bool* gflag = &g_ct16;
    const bool keep = gflag != nullptr && *gflag;
    if (gflag != nullptr) *gflag = variant == 2;
    int* gv = &g_iq2v;
    const int keep_v = gv != nullptr ? *gv : 0;   // (IQ2_XXS / IQ2_S / IQ3_XXS / IQ4_XS: variant 2 + v = the second-
    if (gv != nullptr) *gv = variant >= 3 ? variant - 2 : 0;   //  generation form v, for every call while timed)
    double best = 1e30;
    for (int round = 0; round < 6; ++round) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int rep = 0; rep < 4; ++rep) {
            const uint8_t* w1 = rows_w();
            const uint8_t* w2 = rows_w();
            if (variant == 0) {
                kc::native_gu_rows_split(nf, w1, w2, ap.data(), nt, yp.data(), 0, rows,
                                         std::numeric_limits<float>::infinity());
            } else {
                own_rows(type, w1, rb, n, ap.data(), nt, yp.data(), 0, rows);
                own_rows(type, w2, rb, n, ap.data(), nt, yp.data(), 0, rows);
            }
        }
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        if (round > 0) best = std::min(best, us);
    }
    if (gflag != nullptr) *gflag = keep;
    if (gv != nullptr) *gv = keep_v;
    return best;
}
#endif  // IQ_X86

#if defined(IQ_X86)
// the 4-bit rows' forms (iq_cpu_q4x_ok, once its rows above passed q4x_check): each second-generation form this CPU
// runs checked the same way, then all timed on 64 MB of streamed rows (as the lane's come from RAM) at 1 and 4 tokens
// in turns, the fastest over both kept (they give the same bits: the choice is time only).  DS4_Q4XV=0: the rows above
void q4x_pick() {
    const char* e = std::getenv("DS4_Q4XV");
    if (e != nullptr && std::atoi(e) == 0) return;
    bool vok[2] = {true, isa().avx2};
    for (int v = 1; v <= 1; ++v)
        if (vok[v]) {
            g_q4xv = v;
            vok[v] = q4x_check();
            g_q4xv = 0;
        }
    const int n = tv_n() % QK_K == 0 ? tv_n() : 4096, rows = std::max(8, 32 * 4096 / n);
    const size_t qb = q4x_row_bytes(n), ib = ggml_row_size(GGML_TYPE_IQ2_XXS, n), ab = ggml_row_size(GGML_TYPE_Q8_K, n);
    const size_t nr = std::max<size_t>(64, ((size_t) 64 << 20) / qb);
    std::vector<uint8_t> src(ib), q(qb * nr), a(ab * 4);
    uint64_t st = 0x2545F4914F6CDD1Dull;
    auto next = [&st] {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        return st;
    };
    for (size_t r = 0; r < nr; ++r) {   // (random IQ2_XXS rows, re-coded)
        for (auto& b : src) b = (uint8_t) next();
        for (size_t o = 0; o < ib; o += sizeof(block_iq2_xxs)) put_scale(GGML_TYPE_IQ2_XXS, &src[o], ggml_fp32_to_fp16(0.003f));
        q4x_convert_row(src.data(), n, q.data() + r * qb);
    }
    std::vector<float> x((size_t) n), y((size_t) rows * 4);
    std::vector<const void*> ap(4);
    std::vector<float*> yp(4);
    for (int k = 0; k < 4; ++k) {
        for (auto& v : x) v = (float) ((int) (next() >> 48) - 32768) / 32768.0f;
        ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(x.data(), a.data() + ab * (size_t) k, n);
        ap[(size_t) k] = a.data() + ab * (size_t) k;
        yp[(size_t) k] = y.data() + (size_t) rows * k;
    }
    size_t at = 0;
    auto time_v = [&](int v, int nt) {   // (us, the best of 5 rounds of 8 calls, every call fresh rows)
        g_q4xv = v;
        double best = 1e30;
        for (int round = 0; round < 6; ++round) {
            const auto t0 = std::chrono::steady_clock::now();
            for (int rep = 0; rep < 8; ++rep) {
                if (at + (size_t) rows > nr) at = 0;
                q4x_rows_n(q.data() + at * qb, qb, n, ap.data(), nt, yp.data(), 0, rows);
                at += (size_t) rows;
            }
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
            if (round > 0) best = std::min(best, us);
        }
        g_q4xv = 0;
        return best;
    };
    double t1[2] = {1e30, 1e30}, t4[2] = {1e30, 1e30};
    for (int it = 0; it < 4; ++it)
        for (int v = 0; v <= 1; ++v)
            if (vok[v]) {
                t1[v] = std::min(t1[v], time_v(v, 1));
                t4[v] = std::min(t4[v], time_v(v, 4));
            }
    int best = 0;
    for (int v = 0; v <= 1; ++v) {
        if (vok[v] && t1[v] + t4[v] < t1[best] + t4[best]) best = v;
    }
    g_q4xv = best;
}

#endif


// our rows for this type, here: IQ3_XXS / IQ3_S on AVX2 or AVX-512 VBMI, IQ2_XXS / IQ2_S / IQ1_S on AVX2 - checked once
// against ggml-cpu's dot (each variant), then the fastest of ours and the native lane's measured on this CPU (they
// give the same bits, so the choice changes no answer).  DS4_IQ_OWN=0: the native lane's rows; =1: ours without
// measuring (DS4_IQ_GATHER=1: the IQ3 grids by vpgatherdd); DS4_IQ_AVX2=1: our AVX2 rows on an AVX-512 CPU too.
// IQ2_XS / IQ1_M (and IQ3_XXS with DS4_IQ512=1) on the AVX-512 rows without VBMI where x512_from says so, checked the
// same way and not timed.  IQ2_XXS / IQ2_S / IQ3_XXS: also the second-generation forms (iq2v_rows.hpp, iq3v_rows.hpp)
// in the same timing; IQ4_XS: those forms only (own_iq4), against the native lane's rows.  On AVX without AVX2:
// own_avx1.
bool own(int type) {
#if defined(IQ_X86)
    if (type != GGML_TYPE_IQ2_XXS) return false;
    static int mode = -1;   // DS4_IQ_OWN: -1 measured, 0 never, 1 always
    static bool force_gather = false;
    static const bool allowed = [] {
        const char* v = std::getenv("DS4_IQ_OWN");
        mode = v == nullptr ? -1 : std::atoi(v) != 0 ? 1 : 0;
        const char* gt = std::getenv("DS4_IQ_GATHER");
        force_gather = gt != nullptr && std::atoi(gt) != 0;
        build_ks64();
        build_ct2x();
        return mode != 0 && isa().avx2;
    }();
    if (!allowed) return false;
    static std::once_flag once;
    static bool ok;
    std::call_once(once, [&] {
        bool* gflag = &g_ct16;
        const bool good = own_check(type);
        bool good_g = false;
        if (gflag != nullptr) {
            *gflag = true;
            good_g = own_check(type);
            *gflag = false;
        }
        if (mode == 1) {
            if (gflag != nullptr) *gflag = force_gather && good_g;
            ok = good || (force_gather && good_g);
            return;
        }
        // the variants timed in turns, the best of each kept (other work on the machine - the load's read-ahead, the
        // prompt - then hits them alike), and ours taken only when clearly faster (10 %): the choice changes no answer,
        // a wrong one costs time (Uranus' Golden Cove: one-shot timings 30-80 % apart run to run, the choice flipping)
        const int nt = 1;
        double tn = 1e30, tb = 1e30, tg = 1e30;
        TvBuf big(type, (size_t) 64 << 20);   // (the weights streamed from RAM, as the lane's are)
        for (int it = 0; it < 5; ++it) {
            tn = std::min(tn, time_variant(type, 0, nt, &big));
            if (good) tb = std::min(tb, time_variant(type, 1, nt, &big));
            if (good_g) tg = std::min(tg, time_variant(type, 2, nt, &big));
        }
        if (gflag != nullptr) *gflag = tg < tb;
        double tv = 1e30;
        {
            int& gv = g_iq2v;
            static const bool v_on = [] {   // (DS4_IQ2V=0: never these forms - the lane's rows as before)
                const char* e = std::getenv("DS4_IQ2V");
                return e == nullptr || std::atoi(e) != 0;
            }();
            bool vok[2] = {false, v_on && isa().avx2};
            for (int v = 1; v <= 1; ++v)
                if (vok[v]) {
                    gv = v;
                    vok[v] = own_check(type);
                    gv = 0;
                }
            double tvs[2] = {1e30, 1e30};
            for (int it = 0; it < 5; ++it)
                for (int v = 1; v <= 1; ++v)
                    if (vok[v]) tvs[v] = std::min(tvs[v], time_variant(type, 2 + v, nt, &big));
            int best = 0;
            for (int v = 1; v <= 1; ++v) {
                if (vok[v] && tvs[v] < tv) tv = tvs[v], best = v;
            }
            if (best > 0 && tv < std::min(tb, tg)) {
                gv = best;
                if (gflag != nullptr) *gflag = false;
            }
        }
        ok = std::min(std::min(tb, tg), tv) < 0.9 * tn;
    });
    return ok;
#else
    (void) type;
    return false;
#endif
}
}  // namespace

bool iq_cpu_fmt(int tg, int td, int n_embd, int n_ff, IqCpu& f, std::string& err) {
    kc::NativeFmt n;
    if (!kc::native_fmt(tg, td, n_embd, n_ff, n, err)) return false;
    f.tg = tg;
    f.td = td;
    f.n_embd = n_embd;
    f.n_ff = n_ff;
    f.gu_act = n.gu_act;
    f.d_act = n.d_act;
    f.gu_row = n.gu_row;
    f.d_row = n.d_row;
    f.act_bytes = n.act_bytes;
    f.h_bytes = n.h_bytes;
    return true;
}

void iq_cpu_prepare_rows(int type) {
    // Keep all original checks and fallback decisions; only their first-use time moves to load.
    detail::prepare_cpu_rows(type, GGML_TYPE_IQ1_S, [](int t, int) { return own(t); }, kc::native_rows1_exact,
                             kc::native_multi_rows_exact);
}

void iq_cpu_quant(int act, const float* x, int k, void* dst) {
    kc::NativeFmt n;
    n.gu_act = act;
    n.n_embd = k;
    kc::native_quant_act(n, x, dst);
}


void iq_cpu_gate_up(const IqCpu& f, const uint8_t* gate, const uint8_t* up, const void* const* act, int nt,
                    float* const* ff, int r0, int r1, float limit) {
    if (r1 > r0 && own(f.tg)) {   // (native_gu_rows_split's epilogue, on the same values)
        const int nr = r1 - r0;
        thread_local std::vector<float> buf;
        thread_local std::vector<float*> go, uo;
        buf.resize((size_t) 2 * nt * nr);
        go.resize((size_t) nt);
        uo.resize((size_t) nt);
        for (int t = 0; t < nt; ++t) {
            go[(size_t) t] = buf.data() + (size_t) t * nr;
            uo[(size_t) t] = buf.data() + (size_t) (nt + t) * nr;
        }
        own_rows(f.tg, gate, f.gu_row, f.n_embd, act, nt, go.data(), r0, r1);
        own_rows(f.tg, up, f.gu_row, f.n_embd, act, nt, uo.data(), r0, r1);
        for (int t = 0; t < nt; ++t)
            for (int r = 0; r < nr; ++r) {
                float g = go[(size_t) t][r], u = uo[(size_t) t][r];
                if (limit > 0.0f) {
                    g = std::fmin(g, limit);
                    u = std::fmin(std::fmax(u, -limit), limit);
                }
                ff[t][r0 + r] = (g / (1.f + std::exp(-g))) * u;
            }
        return;
    }
    kc::native_gu_rows_split(native(f), gate, up, act, nt, ff, r0, r1,
                             limit > 0.0f ? limit : std::numeric_limits<float>::infinity());
}

void iq_cpu_down(const IqCpu& f, const uint8_t* down, const void* const* hq, int nt, float* const* out, int r0, int r1) {
    if (r1 > r0 && own(f.td)) {
        thread_local std::vector<float*> o;
        o.resize((size_t) nt);
        for (int t = 0; t < nt; ++t) o[(size_t) t] = out[t] + r0;
        own_rows(f.td, down, f.d_row, f.n_ff, hq, nt, o.data(), r0, r1);
        return;
    }
    kc::native_down_rows_split(native(f), down, hq, nt, out, r0, r1);
}

void iq_cpu_row_hint(int n) {
#if defined(IQ_X86)
    int z = 0;
    if (n > 0 && n % QK_K == 0) g_row_hint.compare_exchange_strong(z, n);
#else
    (void) n;
#endif
}

bool iq_cpu_q4x_ok(int type) {
#if defined(IQ_X86)
    if (type != GGML_TYPE_IQ2_XXS) return false;
    static const bool ok = [] {
        const char* v = std::getenv("DS4_IQ_Q4X");   // (=0: never)
        if ((v != nullptr && std::atoi(v) == 0) || !isa().avx2) return false;
        const bool good = q4x_grid_ok() && q4x_check();
        if (!good) std::fprintf(stderr, "ds4: CPU lane: the 4-bit IQ2_XXS rows differ from ggml-cpu's dot in this build - not used\n");
        if (good) q4x_pick();
        return good;
    }();
    return ok;
#else
    (void) type;
    return false;
#endif
}

size_t iq_cpu_q4x_row_bytes(int n) {
#if defined(IQ_X86)
    return q4x_row_bytes(n);
#else
    (void) n;
    return 0;
#endif
}

void iq_cpu_q4x_convert(const uint8_t* src, size_t src_row, int rows, int n, uint8_t* dst) {
#if defined(IQ_X86)
    const size_t rb = q4x_row_bytes(n);
    for (int r = 0; r < rows; ++r) q4x_convert_row(src + (size_t) r * src_row, n, dst + (size_t) r * rb);
#else
    (void) src, (void) src_row, (void) rows, (void) n, (void) dst;
#endif
}

void iq_cpu_q4x_gate_up(const IqCpu& f, const uint8_t* gate, const uint8_t* up, const void* const* act, int nt,
                        float* const* ff, int r0, int r1, float limit) {
#if defined(IQ_X86)
    if (r1 <= r0) return;
    const int nr = r1 - r0;
    const size_t rb = q4x_row_bytes(f.n_embd);
    thread_local std::vector<float> buf;
    thread_local std::vector<float*> go, uo;
    buf.resize((size_t) 2 * nt * nr);
    go.resize((size_t) nt);
    uo.resize((size_t) nt);
    for (int t = 0; t < nt; ++t) {
        go[(size_t) t] = buf.data() + (size_t) t * nr;
        uo[(size_t) t] = buf.data() + (size_t) (nt + t) * nr;
    }
    q4x_rows_n(gate, rb, f.n_embd, act, nt, go.data(), r0, r1);
    q4x_rows_n(up, rb, f.n_embd, act, nt, uo.data(), r0, r1);
    for (int t = 0; t < nt; ++t)   // (iq_cpu_gate_up's epilogue, on the same values)
        for (int r = 0; r < nr; ++r) {
            float g = go[(size_t) t][r], u = uo[(size_t) t][r];
            if (limit > 0.0f) {
                g = std::fmin(g, limit);
                u = std::fmin(std::fmax(u, -limit), limit);
            }
            ff[t][r0 + r] = (g / (1.f + std::exp(-g))) * u;
        }
#else
    (void) f, (void) gate, (void) up, (void) act, (void) nt, (void) ff, (void) r0, (void) r1, (void) limit;
#endif
}

void iq_cpu_q4x_down(const IqCpu& f, const uint8_t* down, const void* const* hq, int nt, float* const* out, int r0,
                     int r1) {
#if defined(IQ_X86)
    if (r1 <= r0) return;
    thread_local std::vector<float*> o;
    o.resize((size_t) nt);
    for (int t = 0; t < nt; ++t) o[(size_t) t] = out[t] + r0;
    q4x_rows_n(down, q4x_row_bytes(f.n_ff), f.n_ff, hq, nt, o.data(), r0, r1);
#else
    (void) f, (void) down, (void) hq, (void) nt, (void) out, (void) r0, (void) r1;
#endif
}

bool dense_requant(const uint8_t* q8, int n, int k, int type, std::vector<uint8_t>& out, std::string& err) {
    const ggml_type t = (ggml_type) type;
    if (type < 0 || type >= GGML_TYPE_COUNT || ggml_blck_size(t) <= 0 || k % ggml_blck_size(t) != 0) {
        err = "a row of " + std::to_string(k) + " values does not split in the type's blocks";
        return false;
    }
    const size_t rb = ggml_row_size(t, k), qb = (size_t) k / 32 * 34;
    ggml_quantize_init(t);
    out.assign((size_t) n * rb, 0);
    const int nth = (int) std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    std::atomic<int> next{0};
    constexpr int kChunk = 32;
    std::vector<std::thread> th;
    for (int w = 0; w < nth; ++w)
        th.emplace_back([&] {
            std::vector<float> f((size_t) kChunk * k);
            for (int r0; (r0 = next.fetch_add(kChunk)) < n;) {
                const int nr = std::min(kChunk, n - r0);
                for (int r = 0; r < nr; ++r) {
                    const uint8_t* row = q8 + (size_t) (r0 + r) * qb;
                    for (int b = 0; b < k / 32; ++b) {
                        const uint8_t* p = row + (size_t) b * 34;
                        const float d = ggml_fp16_to_fp32((ggml_fp16_t) (p[0] | p[1] << 8));
                        for (int j = 0; j < 32; ++j) f[(size_t) r * k + (size_t) b * 32 + j] = d * (float) (int8_t) p[2 + j];
                    }
                }
                ggml_quantize_chunk(t, f.data(), out.data() + (size_t) r0 * rb, 0, nr, k, nullptr);
            }
        });
    for (auto& x : th) x.join();
    return true;
}

}  // namespace maya::ds4::gguf
