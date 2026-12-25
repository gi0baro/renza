#pragma once

#include "ncx_pack.hpp"

#include <cstring>

namespace ncx::mistral5 {

void bind_mtp_experts(Pack& draft, const Tensor& up, const Tensor& down);

// eh_proj is [width, 2*width]. Each half-row ends on a Q8_0 block boundary.
inline std::vector<uint8_t> mtp_half(const uint8_t* src, size_t width, size_t half) {
    constexpr size_t block_values = 32, block_bytes = 34;
    const size_t stride = width / block_values * block_bytes;
    std::vector<uint8_t> result(width * stride);
    for (size_t r = 0; r < width; ++r)
        std::memcpy(result.data() + r * stride, src + (2 * r + half) * stride, stride);
    return result;
}

} // namespace ncx::mistral5
