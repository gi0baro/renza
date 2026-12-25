#include "nc_gguf.hpp"
#include "ncx_cpu_expert_impl.hpp"
#include "renza_mistral5_mtp.hpp"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

int main() {
    using namespace strata::nemochonk::nc_dq;
    constexpr int rows = 256, cols = 128, blocks = rows * cols / 32;
    std::mt19937 random(39);
    std::vector<uint8_t> in(blocks * 17), out(in.size());
    for (auto& byte : in) byte = random();
    for (int b = 0; b < blocks; ++b) in[b * 17] = b % 256;
    auto* scales = out.data() + rows * cols / 2;
    convert_mxfp4_blk_to_ocp(in.data(), out.data(), scales, rows, cols);

    ncx::cpux::Tables tables;
    const uint8_t unused[2048] = {};
    tables.build(unused);
    // Unit columns make the actual scalar dot kernel return individual weights.
    float x[cols] = {}, y[rows];
    for (int col = 0; col < cols; ++col) {
        x[col] = 1.f;
        ncx::cpux::rows_dot_scalar(tables, ncx::cpux::DC_MX, out.data(), rows, cols, 0, rows, x, y);
        x[col] = 0.f;
        for (int r = 0; r < rows; ++r) {
            const int i = r * cols + col, b = i / 32, lane = i % 32;
            const auto* src = in.data() + b * 17;
            const int e = src[0];
            const int nib = (src[1 + lane % 16] >> (4 * (lane / 16))) & 15;
            if (scales[b] != e || ((out[i / 2] >> (4 * (i % 2))) & 15) != nib) {
                std::fprintf(stderr, "lost MXFP4 code or scale at element %d\n", i);
                return 1;
            }
            float decoded[32];
            dequant_mxfp4_blk(src, decoded);
            const float gguf = decoded[lane];
            bool match = y[r] == gguf;
            if (e == 0) {
                const float magnitude[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
                const float value = (nib & 8 ? -1 : 1) * magnitude[nib & 7];
                match = gguf == 0 && y[r] == std::ldexp(value, -127);
            } else if (e == 255) {
                match = y[r] == 0 && ((nib & 7) ? std::isinf(gguf) && std::signbit(gguf) == bool(nib & 8)
                                                  : std::isnan(gguf));
            }
            if (!match) {
                std::fprintf(stderr, "element %d scale %d: GGUF %g, ncx %g\n", i, e, gguf, y[r]);
                return 1;
            }
        }
    }
    constexpr int width = 64, half_bytes = width / 32 * 34;
    std::vector<uint8_t> fusion(width * 2 * half_bytes);
    for (auto& byte : fusion) byte = random();
    for (int half = 0; half < 2; ++half) {
        const auto split = ncx::mistral5::mtp_half(fusion.data(), width, half);
        if (split.size() != width * half_bytes) {
            std::fprintf(stderr, "wrong Q8_0 split size: %zu\n", split.size());
            return 1;
        }
        for (size_t i = 0; i < fusion.size(); ++i) {
            const int row = i / (2 * half_bytes), col = i % (2 * half_bytes);
            if (col / half_bytes == half && split[row * half_bytes + col % half_bytes] != fusion[i]) {
                std::fprintf(stderr, "Q8_0 split mismatch at byte %zu\n", i);
                return 1;
            }
        }
    }
    std::puts("Q8_0 fusion: both column halves preserve every block byte across 64 rows.");
    ncx::Pack draft;
    ncx::Tensor up, down;
    up.code = down.code = ncx::C_MXFP4;
    up.off = 50ull << 30;
    down.off = 52ull << 30;
    ncx::mistral5::bind_mtp_experts(draft, up, down);
    constexpr size_t experts = 512, side = 4096 * 768 / 32 * 17;
    if (draft.experts.size() != experts || draft.sec_len[4] != experts * 2 * side) {
        std::fprintf(stderr, "wrong MTP expert count or byte size\n");
        return 1;
    }
    for (size_t i = 0; i < experts; ++i) {
        const auto& x = draft.experts[i];
        if (x.off != up.off + i * side || x.w2_file_off != down.off + i * side ||
            x.w2off != side || x.bytes != 2 * side || x.flags || x.p_hit != 1.f / experts) {
            std::fprintf(stderr, "MTP descriptor mismatch at expert %zu\n", i);
            return 1;
        }
    }
    std::puts("MTP directory: 512 pairs in disjoint MXFP4 stacks with uniform priors.");
    std::puts("1024 blocks: codes and scales preserved; equal for scales 1..254. "
              "Scale 0: GGUF zero, ncx 2^-127. Scale 255: GGUF +inf (zero codes yield NaN), ncx zero.");
}
