// Strata cleanroom Q1_0 (GGUF type 41) CPU kernels: portable scalar implementation + runtime CPUID dispatch.
#include "ds4_q10_cpu.hpp"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cpuid.h>

namespace strata::ds4::gguf {
namespace {

inline float fp16_to_f32(uint16_t h) noexcept {
    const uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x3FFu;
    uint32_t bits = 0;
    if (e == 0) {
        if (m == 0) {
            bits = s;
        } else {
            uint32_t mm = m;
            int ee = -14;
            while ((mm & 0x400u) == 0) { mm <<= 1; --ee; }
            mm &= 0x3FFu;
            bits = s | (static_cast<uint32_t>(ee + 127) << 23) | (mm << 13);
        }
    } else if (e == 31) {
        bits = s | 0x7F800000u | (m << 13);
    } else {
        bits = s | ((e + 112u) << 23) | (m << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline uint16_t f32_to_fp16(float x) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t abs_b = bits & 0x7FFFFFFFu;
    if (abs_b >= 0x7F800000u) {
        const uint32_t mant = (bits & 0x007FFFFFu) ? (0x0200u | ((bits & 0x007FFFFFu) >> 13)) : 0u;
        return static_cast<uint16_t>(sign | 0x7C00u | mant);
    }
    if (abs_b > 0x477FE000u) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (abs_b < 0x38800000u) {
        const float scaled = std::fabs(x) * 16777216.0f;  // 2^24
        const uint32_t m = static_cast<uint32_t>(std::nearbyintf(scaled));
        return static_cast<uint16_t>(sign | (m & 0x3FFu));
    }
    const uint32_t rounded = abs_b + 0x00000FFFu + ((abs_b >> 13) & 1u);
    const uint32_t exp = ((rounded >> 23) - 112u) << 10;
    const uint32_t mant = (rounded >> 13) & 0x3FFu;
    return static_cast<uint16_t>(sign | exp | mant);
}

inline uint16_t f32_to_bf16_rne(float x) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

inline uint16_t rd_u16(const uint8_t* p) noexcept {
    uint16_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint32_t rd_u32(const uint8_t* p) noexcept {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

struct CpuCaps {
    bool avx2 = false;
};

CpuCaps probe_cpu_caps() noexcept {
    CpuCaps c;
    unsigned r[4] = {0, 0, 0, 0};
    auto cpuid = [&](unsigned leaf, unsigned sub) {
        __cpuid_count(leaf, sub, r[0], r[1], r[2], r[3]);
    };
    cpuid(0, 0);
    if (r[0] < 7) return c;
    cpuid(1, 0);
    const bool fma = ((r[2] >> 12) & 1u) != 0;
    const bool osxsave = ((r[2] >> 27) & 1u) != 0;
    const bool avx = ((r[2] >> 28) & 1u) != 0;
    const bool f16c = ((r[2] >> 29) & 1u) != 0;
    if (!fma || !osxsave || !avx || !f16c) return c;
    unsigned lo = 0, hi = 0;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    const unsigned long long xcr0 = (static_cast<unsigned long long>(hi) << 32) | lo;
    if ((xcr0 & 0x6ull) != 0x6ull) return c;
    cpuid(7, 0);
    c.avx2 = ((r[1] >> 5) & 1u) != 0;
    return c;
}

const CpuCaps& cpu_caps() noexcept {
    static const CpuCaps c = probe_cpu_caps();
    return c;
}

}  // namespace

bool q10_cpu_tier_ok(Q10CpuTier tier) noexcept {
    switch (tier) {
        case Q10CpuTier::Scalar: return true;
        case Q10CpuTier::Avx2: return cpu_caps().avx2;
        default: return false;
    }
}

Q10CpuTier q10_cpu_tier() noexcept {
    static const Q10CpuTier chosen = []() {
        if (const char* env = std::getenv("DS4_Q10_TIER")) {
            if (std::strcmp(env, "scalar") == 0) return Q10CpuTier::Scalar;
            if (std::strcmp(env, "avx2") == 0 && q10_cpu_tier_ok(Q10CpuTier::Avx2)) return Q10CpuTier::Avx2;
        }
        if (q10_cpu_tier_ok(Q10CpuTier::Avx2)) return Q10CpuTier::Avx2;
        return Q10CpuTier::Scalar;
    }();
    return chosen;
}

bool q10_row_to_bf16(const uint8_t* src, int64_t n, uint16_t* dst) noexcept {
    if (n < 0 || (n % kQ10BlockElems) != 0) return false;
    if (n == 0) return true;
    if (!src || !dst) return false;
    const int64_t nb = n / kQ10BlockElems;
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = src + static_cast<size_t>(b) * kQ10BlockBytes;
        const float d = fp16_to_f32(rd_u16(blk));
        const uint16_t pos_bf = f32_to_bf16_rne(d);
        const uint16_t neg_bf = f32_to_bf16_rne(-d);
        const uint8_t* qs = blk + 2;
        uint16_t* out = dst + b * kQ10BlockElems;
        for (int byte_i = 0; byte_i < 16; ++byte_i) {
            const uint8_t bits = qs[byte_i];
            uint16_t* o = out + byte_i * 8;
            for (int bit = 0; bit < 8; ++bit) {
                o[bit] = ((bits >> bit) & 1u) ? pos_bf : neg_bf;
            }
        }
    }
    return true;
}

void q10_quant_act_q8_0(const float* x, int k, void* dst) noexcept {
    const int nb = k / kQ80BlockElems;
    auto* out = static_cast<uint8_t*>(dst);
    for (int b = 0; b < nb; ++b) {
        const float* xb = x + b * kQ80BlockElems;
        float amax = 0.0f;
        for (int j = 0; j < kQ80BlockElems; ++j) {
            const float a = std::fabs(xb[j]);
            if (a > amax) amax = a;
        }
        const float d = amax / 127.0f;
        const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        const uint16_t dh = f32_to_fp16(d);
        uint8_t* blk = out + static_cast<size_t>(b) * kQ80BlockBytes;
        std::memcpy(blk, &dh, sizeof(dh));
        auto* q = reinterpret_cast<int8_t*>(blk + 2);
        for (int j = 0; j < kQ80BlockElems; ++j) {
            const int v = static_cast<int>(std::nearbyintf(xb[j] * id));
            q[j] = static_cast<int8_t>(v < -127 ? -127 : (v > 127 ? 127 : v));
        }
    }
}

float q10_dot_q8_0_scalar(const uint8_t* w_row, const uint8_t* act_q8_0, int n) noexcept {
    const int nb = n / kQ10BlockElems;
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* wblk = w_row + static_cast<size_t>(b) * kQ10BlockBytes;
        const float dw = fp16_to_f32(rd_u16(wblk));
        const uint8_t* qs = wblk + 2;
        for (int g = 0; g < 4; ++g) {
            const uint8_t* ablk = act_q8_0 + static_cast<size_t>(b * 4 + g) * kQ80BlockBytes;
            const float dx = fp16_to_f32(rd_u16(ablk));
            const auto* qx = reinterpret_cast<const int8_t*>(ablk + 2);
            const uint32_t m32 = rd_u32(qs + g * 4);
            int32_t sum = 0;
            for (int j = 0; j < 32; ++j) {
                sum += ((m32 >> j) & 1u) ? static_cast<int32_t>(qx[j]) : -static_cast<int32_t>(qx[j]);
            }
            acc += (dw * dx) * static_cast<float>(sum);
        }
    }
    return acc;
}

size_t q10_act_lut_bytes(int n) noexcept {
    // Per 32-element sub-block: 64 bytes header (dx + padding/raw ptr) + 256 bytes LUT (4 pairs x 2 x 32 B) = 320 bytes
    // Wait: we store dx[nsb] (nsb * 4 bytes, padded to 64) + lut[nsb][256] + raw_q8_0[nsb * 34] (for tail rows).
    const size_t nsb = static_cast<size_t>(n / kQ80BlockElems);
    const size_t dx_bytes = ((nsb * sizeof(float)) + 63u) & ~size_t{63u};
    const size_t lut_bytes = nsb * 256u;
    const size_t raw_bytes = ((nsb * kQ80BlockBytes) + 63u) & ~size_t{63u};
    return 64u + dx_bytes + lut_bytes + raw_bytes;
}

void q10_prepare_act_lut(const void* act_q8_0, int n, void* lut_dst) noexcept {
    const Q10CpuTier tier = q10_cpu_tier();
    if (tier == Q10CpuTier::Avx2 && q10_cpu_tier_ok(Q10CpuTier::Avx2)) {
        q10_prepare_act_lut_avx2(act_q8_0, n, lut_dst);
        return;
    }
    // Scalar fallback: just copy raw Q8_0 activation
    std::memcpy(lut_dst, act_q8_0, static_cast<size_t>(n / kQ80BlockElems) * kQ80BlockBytes);
}

void q10_rows_lut(const uint8_t* w, size_t rb, int n,
                  const void* const* luts, int nt, float* const* out, int r0, int r1) noexcept {
    if (r0 >= r1 || nt <= 0) return;
    const Q10CpuTier tier = q10_cpu_tier();
    if (tier == Q10CpuTier::Avx2 && q10_cpu_tier_ok(Q10CpuTier::Avx2)) {
        q10_rows_lut_avx2_impl(w, rb, n, luts, nt, out, r0, r1);
        return;
    }
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w + static_cast<size_t>(r) * rb;
        for (int t = 0; t < nt; ++t) {
            out[t][r] = q10_dot_q8_0_scalar(row, static_cast<const uint8_t*>(luts[t]), n);
        }
    }
}

void q10_gate_up_lut_avx2_impl(const uint8_t* gate, const uint8_t* up, size_t rb, int n,
                               const void* const* luts, int nt, float* const* ff, int r0, int r1, float limit) noexcept;

void q10_gate_up_lut(const uint8_t* gate, const uint8_t* up, size_t rb, int n,
                     const void* const* luts, int nt, float* const* ff, int r0, int r1, float limit) noexcept {
    if (r0 >= r1 || nt <= 0) return;
    const Q10CpuTier tier = q10_cpu_tier();
    if (tier == Q10CpuTier::Avx2 && q10_cpu_tier_ok(Q10CpuTier::Avx2)) {
        q10_gate_up_lut_avx2_impl(gate, up, rb, n, luts, nt, ff, r0, r1, limit);
        return;
    }
    constexpr int kMaxTok = 64;
    if (nt > kMaxTok) {
        for (int t0 = 0; t0 < nt; t0 += kMaxTok) {
            const int tc = (nt - t0 < kMaxTok) ? (nt - t0) : kMaxTok;
            q10_gate_up_lut(gate, up, rb, n, luts + t0, tc, ff + t0, r0, r1, limit);
        }
        return;
    }
    static thread_local std::vector<float> tmp[kMaxTok];
    float* uo[kMaxTok];
    for (int t = 0; t < nt; ++t) {
        if (tmp[t].size() < static_cast<size_t>(r1)) tmp[t].resize(static_cast<size_t>(r1));
        uo[t] = tmp[t].data();
    }
    q10_rows_lut(gate, rb, n, luts, nt, ff, r0, r1);
    q10_rows_lut(up, rb, n, luts, nt, uo, r0, r1);
    for (int t = 0; t < nt; ++t) {
        for (int r = r0; r < r1; ++r) {
            float g = ff[t][r];
            float u = uo[t][r];
            if (limit > 0.0f) {
                g = g < limit ? g : limit;
                u = u < -limit ? -limit : (u > limit ? limit : u);
            }
            ff[t][r] = g / (1.0f + std::exp(-g)) * u;
        }
    }
}

void q10_rows_tier(Q10CpuTier tier, const uint8_t* w, size_t rb, int n,
                   const void* const* acts_q8_0, int nt, float* const* out, int r0, int r1) noexcept {
    if (r0 >= r1 || nt <= 0) return;
    if (tier == Q10CpuTier::Avx2 && q10_cpu_tier_ok(Q10CpuTier::Avx2)) {
        q10_rows_avx2_impl(w, rb, n, acts_q8_0, nt, out, r0, r1);
        return;
    }
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w + static_cast<size_t>(r) * rb;
        for (int t = 0; t < nt; ++t) {
            out[t][r] = q10_dot_q8_0_scalar(row, static_cast<const uint8_t*>(acts_q8_0[t]), n);
        }
    }
}

void q10_rows(const uint8_t* w, size_t rb, int n,
              const void* const* acts_q8_0, int nt, float* const* out, int r0, int r1) noexcept {
    q10_rows_tier(q10_cpu_tier(), w, rb, n, acts_q8_0, nt, out, r0, r1);
}

}  // namespace strata::ds4::gguf
