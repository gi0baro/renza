// src/kernels/cpu/iq3v_avx2.inc - the AVX2 forms of iq3v_rows.cpp (see there), included by it once a tier with
//   IQ3A_NS    the tier's namespace (inside iq3v)
//   IQ3A_ATTR  the tier's instruction set (GCC / Clang: target(...); MSVC: nothing)
//   IQ3A_VNNI  1: the AVX-VNNI tier (vpdpwssd); 0: vpmaddwd + vpaddd
// The macros are undefined at the end.

namespace IQ3A_NS {

IQ3A_ATTR IQ3V_FI __m256i dacc(__m256i s, __m256i d, __m256i c) {   // s + (d . c by int16 pairs), exact
    return _mm256_add_epi32(s, _mm256_madd_epi16(d, c));
}
// ---- Q4X (a row: its blocks' 128 code bytes - a pair of chunks 32 bytes, chunk 2 p's weight w the low nibble of byte
// w, chunk 2 p + 1's the high - then the blocks' 8 scales 2 s + 1, then their F16 d): |v| and the signed v by two
// vpshufb, the activation signed by v; ggml's IQ2_XXS integers (no q8 of -128 in a Q8_K row), its float steps
template <int NT>
IQ3A_ATTR void rowsq(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y, float* const* out, int r0, int r1) {
    const __m256i k0f = _mm256_set1_epi8(0x0F);
    const __m256i tbl = _mm256_setr_epi8(8, 25, 43, -8, -25, -43, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,   //
                                         8, 25, 43, -8, -25, -43, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1);
    const __m256i tab = _mm256_setr_epi8(8, 25, 43, 8, 25, 43, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,   //
                                         8, 25, 43, 8, 25, 43, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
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
                const __m256i n1 = _mm256_and_si256(x, k0f), n2 = _mm256_and_si256(_mm256_srli_epi16(x, 4), k0f);
                const __m256i v1 = _mm256_shuffle_epi8(tbl, n1), v2 = _mm256_shuffle_epi8(tbl, n2);
                const __m256i a1 = _mm256_shuffle_epi8(tab, n1), a2 = _mm256_shuffle_epi8(tab, n2);
                const __m256i c1 = _mm256_set1_epi16((short) sc[i * 8 + 2 * p]);
                const __m256i c2 = _mm256_set1_epi16((short) sc[i * 8 + 2 * p + 1]);
                for (int t = 0; t < NT; ++t) {
                    const int8_t* q8 = y[t][i].qs + 64 * p;
                    const __m256i d1 = _mm256_maddubs_epi16(a1, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*) q8), v1));
                    const __m256i d2 = _mm256_maddubs_epi16(a2, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*) (q8 + 32)), v2));
                    sumi[t] = dacc(dacc(sumi[t], d1, c1), d2, c2);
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

}  // namespace IQ3A_NS

#undef IQ3A_NS
#undef IQ3A_ATTR
