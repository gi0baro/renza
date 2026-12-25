/* DwarfStar's CPU reference primitives for Mistral 5, ds4.c (MIT). */
#ifndef RENZA_MISTRAL5_REF_H
#define RENZA_MISTRAL5_REF_H

#include "mistral5.h"
#include "text/internal.h"
#include <math.h>

static const uint8_t *tensor_data(const renza_mistral5_vision *m, const renza_tensor *t) {
    if (m->pinned) return m->pinned + (t->offset - m->table.data_pos);
    return m->model.map + t->offset;
}

enum {
    DS4_TENSOR_F32      = 0,
    DS4_TENSOR_F16      = 1,
    DS4_TENSOR_Q4_0     = 2,
    DS4_TENSOR_Q4_1     = 3,
    DS4_TENSOR_Q8_0     = 8,
    DS4_TENSOR_Q2_K     = 10,
    DS4_TENSOR_Q4_K     = 12,
    DS4_TENSOR_IQ2_XXS  = 16,
    DS4_TENSOR_BF16     = 30,
    DS4_TENSOR_MXFP4    = 39,
};

static bool tensor_type_is_m5_matrix(uint32_t type) {
    return type == DS4_TENSOR_F32 || type == DS4_TENSOR_F16 || type == DS4_TENSOR_BF16 ||
           type == DS4_TENSOR_Q8_0 || type == DS4_TENSOR_Q4_0 || type == DS4_TENSOR_Q4_1 ||
           type == DS4_TENSOR_Q4_K || type == DS4_TENSOR_MXFP4 || type == DS4_TENSOR_Q2_K ||
           type == DS4_TENSOR_IQ2_XXS;
}

#define QK_K 256

typedef struct {
    uint8_t  scales[QK_K / 16];
    uint8_t  qs[QK_K / 4];
    uint16_t d;
    uint16_t dmin;
} block_q2_K;

static const uint8_t ksigns_iq2xs[128] = {
      0, 129, 130,   3, 132,   5,   6, 135, 136,   9,  10, 139,  12, 141, 142,  15,
    144,  17,  18, 147,  20, 149, 150,  23,  24, 153, 154,  27, 156,  29,  30, 159,
    160,  33,  34, 163,  36, 165, 166,  39,  40, 169, 170,  43, 172,  45,  46, 175,
     48, 177, 178,  51, 180,  53,  54, 183, 184,  57,  58, 187,  60, 189, 190,  63,
    192,  65,  66, 195,  68, 197, 198,  71,  72, 201, 202,  75, 204,  77,  78, 207,
     80, 209, 210,  83, 212,  85,  86, 215, 216,  89,  90, 219,  92, 221, 222,  95,
     96, 225, 226,  99, 228, 101, 102, 231, 232, 105, 106, 235, 108, 237, 238, 111,
    240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126, 255,
};

static const uint64_t iq2xxs_grid[256] = {
    0x0808080808080808, 0x080808080808082b, 0x0808080808081919, 0x0808080808082b08,
    0x0808080808082b2b, 0x0808080808190819, 0x0808080808191908, 0x08080808082b0808,
    0x08080808082b082b, 0x08080808082b2b08, 0x08080808082b2b2b, 0x0808080819080819,
    0x0808080819081908, 0x0808080819190808, 0x0808080819192b08, 0x08080808192b0819,
    0x08080808192b1908, 0x080808082b080808, 0x080808082b08082b, 0x080808082b082b2b,
    0x080808082b2b082b, 0x0808081908080819, 0x0808081908081908, 0x0808081908190808,
    0x0808081908191919, 0x0808081919080808, 0x080808192b081908, 0x080808192b192b08,
    0x0808082b08080808, 0x0808082b0808082b, 0x0808082b082b082b, 0x0808082b2b08082b,
    0x0808190808080819, 0x0808190808081908, 0x0808190808190808, 0x08081908082b0819,
    0x08081908082b1908, 0x0808190819080808, 0x080819081908082b, 0x0808190819082b08,
    0x08081908192b0808, 0x080819082b080819, 0x080819082b081908, 0x080819082b190808,
    0x080819082b2b1908, 0x0808191908080808, 0x080819190808082b, 0x0808191908082b08,
    0x08081919082b0808, 0x080819191908192b, 0x08081919192b2b19, 0x080819192b080808,
    0x080819192b190819, 0x0808192b08082b19, 0x0808192b08190808, 0x0808192b19080808,
    0x0808192b2b081908, 0x0808192b2b2b1908, 0x08082b0808080808, 0x08082b0808081919,
    0x08082b0808082b08, 0x08082b0808191908, 0x08082b08082b2b08, 0x08082b0819080819,
    0x08082b0819081908, 0x08082b0819190808, 0x08082b081919082b, 0x08082b082b082b08,
    0x08082b1908081908, 0x08082b1919080808, 0x08082b2b0808082b, 0x08082b2b08191908,
    0x0819080808080819, 0x0819080808081908, 0x0819080808190808, 0x08190808082b0819,
    0x0819080819080808, 0x08190808192b0808, 0x081908082b081908, 0x081908082b190808,
    0x081908082b191919, 0x0819081908080808, 0x0819081908082b08, 0x08190819082b0808,
    0x0819081919190808, 0x0819081919192b2b, 0x081908192b080808, 0x0819082b082b1908,
    0x0819082b19081919, 0x0819190808080808, 0x0819190808082b08, 0x08191908082b0808,
    0x08191908082b1919, 0x0819190819082b19, 0x081919082b080808, 0x0819191908192b08,
    0x08191919192b082b, 0x0819192b08080808, 0x0819192b0819192b, 0x08192b0808080819,
    0x08192b0808081908, 0x08192b0808190808, 0x08192b0819080808, 0x08192b082b080819,
    0x08192b1908080808, 0x08192b1908081919, 0x08192b192b2b0808, 0x08192b2b19190819,
    0x082b080808080808, 0x082b08080808082b, 0x082b080808082b2b, 0x082b080819081908,
    0x082b0808192b0819, 0x082b08082b080808, 0x082b08082b08082b, 0x082b0819082b2b19,
    0x082b081919082b08, 0x082b082b08080808, 0x082b082b0808082b, 0x082b190808080819,
    0x082b190808081908, 0x082b190808190808, 0x082b190819080808, 0x082b19081919192b,
    0x082b191908080808, 0x082b191919080819, 0x082b1919192b1908, 0x082b192b2b190808,
    0x082b2b0808082b08, 0x082b2b08082b0808, 0x082b2b082b191908, 0x082b2b2b19081908,
    0x1908080808080819, 0x1908080808081908, 0x1908080808190808, 0x1908080808192b08,
    0x19080808082b0819, 0x19080808082b1908, 0x1908080819080808, 0x1908080819082b08,
    0x190808081919192b, 0x19080808192b0808, 0x190808082b080819, 0x190808082b081908,
    0x190808082b190808, 0x1908081908080808, 0x19080819082b0808, 0x19080819192b0819,
    0x190808192b080808, 0x190808192b081919, 0x1908082b08080819, 0x1908082b08190808,
    0x1908082b19082b08, 0x1908082b1919192b, 0x1908082b192b2b08, 0x1908190808080808,
    0x1908190808082b08, 0x19081908082b0808, 0x190819082b080808, 0x190819082b192b19,
    0x190819190819082b, 0x19081919082b1908, 0x1908192b08080808, 0x19082b0808080819,
    0x19082b0808081908, 0x19082b0808190808, 0x19082b0819080808, 0x19082b0819081919,
    0x19082b1908080808, 0x19082b1919192b08, 0x19082b19192b0819, 0x19082b192b08082b,
    0x19082b2b19081919, 0x19082b2b2b190808, 0x1919080808080808, 0x1919080808082b08,
    0x1919080808190819, 0x1919080808192b19, 0x19190808082b0808, 0x191908082b080808,
    0x191908082b082b08, 0x1919081908081908, 0x191908191908082b, 0x191908192b2b1908,
    0x1919082b2b190819, 0x191919082b190808, 0x191919082b19082b, 0x1919191908082b2b,
    0x1919192b08080819, 0x1919192b19191908, 0x19192b0808080808, 0x19192b0808190819,
    0x19192b0808192b19, 0x19192b08192b1908, 0x19192b1919080808, 0x19192b2b08082b08,
    0x192b080808081908, 0x192b080808190808, 0x192b080819080808, 0x192b0808192b2b08,
    0x192b081908080808, 0x192b081919191919, 0x192b082b08192b08, 0x192b082b192b0808,
    0x192b190808080808, 0x192b190808081919, 0x192b191908190808, 0x192b19190819082b,
    0x192b19192b081908, 0x192b2b081908082b, 0x2b08080808080808, 0x2b0808080808082b,
    0x2b08080808082b2b, 0x2b08080819080819, 0x2b0808082b08082b, 0x2b08081908081908,
    0x2b08081908192b08, 0x2b08081919080808, 0x2b08082b08190819, 0x2b08190808080819,
    0x2b08190808081908, 0x2b08190808190808, 0x2b08190808191919, 0x2b08190819080808,
    0x2b081908192b0808, 0x2b08191908080808, 0x2b0819191908192b, 0x2b0819192b191908,
    0x2b08192b08082b19, 0x2b08192b19080808, 0x2b08192b192b0808, 0x2b082b080808082b,
    0x2b082b1908081908, 0x2b082b2b08190819, 0x2b19080808081908, 0x2b19080808190808,
    0x2b190808082b1908, 0x2b19080819080808, 0x2b1908082b2b0819, 0x2b1908190819192b,
    0x2b1908192b080808, 0x2b19082b19081919, 0x2b19190808080808, 0x2b191908082b082b,
    0x2b19190819081908, 0x2b19191919190819, 0x2b192b082b080819, 0x2b192b19082b0808,
    0x2b2b08080808082b, 0x2b2b080819190808, 0x2b2b08082b081919, 0x2b2b081908082b19,
    0x2b2b082b08080808, 0x2b2b190808192b08, 0x2b2b2b0819190808, 0x2b2b2b1908081908,
};

static inline float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    uint32_t exp  = (h >> 10) & 0x1f;
    uint32_t mant = h & 0x03ff;
    uint32_t bits;

    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03ff;
            bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }

    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static inline float q2_k_value_f32(const block_q2_K *blocks, uint32_t k) {
    const uint32_t block = k / QK_K;
    const uint32_t idx = k - block * QK_K;
    const block_q2_K *xb = blocks + block;
    const uint32_t group = idx / 16u;
    const uint32_t l = idx - group * 16u;
    const uint32_t q_base = 32u * (group / 8u) + 16u * (group & 1u);
    const uint32_t shift = ((group / 2u) & 3u) * 2u;
    const uint32_t q = ((uint32_t)xb->qs[q_base + l] >> shift) & 0x03u;
    const uint32_t sc = xb->scales[group];
    return f16_to_f32(xb->d) * (float)(sc & 0x0fu) * (float)q -
           f16_to_f32(xb->dmin) * (float)(sc >> 4u);
}

static inline float ds4_e8m0_to_f32(uint8_t e) {
    const uint32_t bits = e == 0 ? 0x00400000u : (uint32_t)e << 23;
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static const float ds4_mxfp4_values[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

static void qwen4_ref_row(const uint8_t *data, const renza_tensor *t, uint64_t row, float *out) {
    const uint64_t n = t->dim[0];
    switch (t->type) {
    case DS4_TENSOR_F32:
        memcpy(out, (const float *)data + row * n, n * sizeof(float));
        break;
    case DS4_TENSOR_F16: {
        const uint16_t *p = (const uint16_t *)data + row * n;
        for (uint64_t i = 0; i < n; i++) out[i] = f16_to_f32(p[i]);
        break;
    }
    case DS4_TENSOR_BF16: {
        const uint16_t *p = (const uint16_t *)data + row * n;
        for (uint64_t i = 0; i < n; i++) {
            const uint32_t u = (uint32_t)p[i] << 16;
            memcpy(&out[i], &u, sizeof(float));
        }
        break;
    }
    case DS4_TENSOR_Q8_0: {
        const uint64_t blocks = n / 32u;
        const uint8_t *p = data + row * blocks * 34u;
        for (uint64_t b = 0; b < blocks; b++, p += 34u) {
            uint16_t dh;
            memcpy(&dh, p, sizeof(dh));
            const float d = f16_to_f32(dh);
            const int8_t *qs = (const int8_t *)(p + 2);
            for (uint32_t j = 0; j < 32u; j++) out[b * 32u + j] = d * (float)qs[j];
        }
        break;
    }
    case DS4_TENSOR_Q4_0: {
        const uint64_t blocks = n / 32u;
        const uint8_t *p = data + row * blocks * 18u;
        for (uint64_t b = 0; b < blocks; b++, p += 18u) {
            uint16_t dh;
            memcpy(&dh, p, sizeof(dh));
            const float d = f16_to_f32(dh);
            for (uint32_t j = 0; j < 16u; j++) {
                out[b * 32u + j] = d * ((float)(p[2 + j] & 0x0fu) - 8.0f);
                out[b * 32u + 16u + j] = d * ((float)(p[2 + j] >> 4) - 8.0f);
            }
        }
        break;
    }
    case DS4_TENSOR_Q4_1: {
        const uint64_t blocks = n / 32u;
        const uint8_t *p = data + row * blocks * 20u;
        for (uint64_t b = 0; b < blocks; b++, p += 20u) {
            uint16_t dh, mh;
            memcpy(&dh, p, sizeof(dh));
            memcpy(&mh, p + 2, sizeof(mh));
            const float d = f16_to_f32(dh), mv = f16_to_f32(mh);
            for (uint32_t j = 0; j < 16u; j++) {
                out[b * 32u + j] = d * (float)(p[4 + j] & 0x0fu) + mv;
                out[b * 32u + 16u + j] = d * (float)(p[4 + j] >> 4) + mv;
            }
        }
        break;
    }
    case DS4_TENSOR_Q4_K: {
        const uint64_t blocks = n / 256u;
        const uint8_t *p = data + row * blocks * 144u;
        for (uint64_t b = 0; b < blocks; b++, p += 144u) {
            uint16_t dh, mh;
            memcpy(&dh, p, 2);
            memcpy(&mh, p + 2, 2);
            const float d = f16_to_f32(dh), dmin = f16_to_f32(mh);
            const uint8_t *sc = p + 4;
            for (uint32_t g = 0; g < 8u; g++) {
                uint32_t s, mn;
                if (g < 4u) { s = sc[g] & 63u; mn = sc[g + 4] & 63u; }
                else { s = (sc[g + 4] & 0xFu) | ((sc[g - 4] & 0xC0u) >> 2); mn = (sc[g + 4] >> 4) | ((sc[g] & 0xC0u) >> 2); }
                const float ds = d * (float)s, dm = dmin * (float)mn;
                const uint8_t *qs = p + 16 + (g >> 1) * 32u;
                const uint32_t shift = (g & 1u) * 4u;
                for (uint32_t j = 0; j < 32u; j++) out[b * 256u + g * 32u + j] = ds * (float)((qs[j] >> shift) & 0xFu) - dm;
            }
        }
        break;
    }
    case DS4_TENSOR_MXFP4: {
        const uint64_t blocks = n / 32u;
        const uint8_t *p = data + row * blocks * 17u;
        for (uint64_t b = 0; b < blocks; b++, p += 17u) {
            const float d = ds4_e8m0_to_f32(p[0]);
            for (uint32_t j = 0; j < 16u; j++) {
                out[b * 32u + j] = d * ds4_mxfp4_values[p[1 + j] & 0x0fu];
                out[b * 32u + 16u + j] = d * ds4_mxfp4_values[p[1 + j] >> 4];
            }
        }
        break;
    }
    case DS4_TENSOR_Q2_K: {
        const uint64_t blocks = n / 256u;
        const block_q2_K *p = (const block_q2_K *)(data + row * blocks * 84u);
        for (uint64_t k = 0; k < blocks * 256u; k++) out[k] = q2_k_value_f32(p, (uint32_t)k);
        break;
    }
    case DS4_TENSOR_IQ2_XXS: {
        const uint64_t blocks = n / 256u;
        const uint8_t *p = data + row * blocks * 66u;
        for (uint64_t b = 0; b < blocks; b++, p += 66u) {
            uint16_t dh;
            memcpy(&dh, p, 2);
            const float d = f16_to_f32(dh);
            for (uint32_t ib32 = 0; ib32 < 8u; ib32++) {
                uint16_t q2[4];
                memcpy(q2, p + 2 + ib32 * 8u, 8);
                const uint32_t aux_g = (uint32_t)q2[0] | ((uint32_t)q2[1] << 16);
                const uint32_t aux_s = (uint32_t)q2[2] | ((uint32_t)q2[3] << 16);
                const float dl = d * (0.5f + (float)(aux_s >> 28)) * 0.25f;
                for (uint32_t j = 0; j < 4u; j++) {
                    const uint8_t *grid = (const uint8_t *)(iq2xxs_grid + ((aux_g >> (8u * j)) & 0xFFu));
                    const uint32_t signs = ksigns_iq2xs[(aux_s >> (7u * j)) & 127u];
                    for (uint32_t i = 0; i < 8u; i++) {
                        out[b * 256u + ib32 * 32u + j * 8u + i] = dl * (float)grid[i] * (((signs >> i) & 1u) ? -1.0f : 1.0f);
                    }
                }
            }
        }
        break;
    }
    default:
        renza_die("qwen4 reference: unsupported tensor type");
    }
}

static void qwen4_ref_matvec_rows(
        const renza_mistral5_vision *m, const renza_tensor *w, uint64_t row0, uint64_t n_rows,
        const float *x, float *out) {
    const uint64_t n = w->dim[0];
    float *row = xmalloc(n * sizeof(float));
    for (uint64_t r = 0; r < n_rows; r++) {
        qwen4_ref_row(tensor_data(m, w), w, row0 + r, row);
        double acc = 0.0;
        for (uint64_t i = 0; i < n; i++) acc += (double)row[i] * x[i];
        out[r] = (float)acc;
    }
    free(row);
}

static void qwen4_ref_matvec(const renza_mistral5_vision *m, const renza_tensor *w, const float *x, float *out) {
    qwen4_ref_matvec_rows(m, w, 0, w->ndim >= 2 ? w->dim[1] : 1u, x, out);
}

static const float *qwen4_ref_f32(const renza_mistral5_vision *m, const renza_tensor *t) {
    if (t->type != DS4_TENSOR_F32) renza_die("qwen4 reference: expected an F32 tensor");
    return (const float *)tensor_data(m, t);
}

static void qwen4_ref_rms(float *out, const float *x, const float *g, uint32_t n, float eps) {
    double ss = 0.0;
    for (uint32_t i = 0; i < n; i++) ss += (double)x[i] * x[i];
    const float scale = 1.0f / sqrtf((float)(ss / n) + eps);
    for (uint32_t i = 0; i < n; i++) out[i] = x[i] * scale * (g ? g[i] : 1.0f);
}

#endif
