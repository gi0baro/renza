#pragma once

#include "renza_ncx_bridge.hpp"

#include <bit>

namespace renza_ncx {

struct Binding {
    uint64_t model, drafter;
    Layout layout;
};

struct Sections {
    uint64_t gdp, dsa, hidden, ring;

    uint64_t bytes() const { return gdp + dsa + hidden + ring; }
    bool operator==(const Sections&) const = default;
};

// v1: header, int32 ids, device image (in Sections order), XXH64 trailer.
struct Header {
    char magic[8] = "RNZANCX";
    uint32_t version = 1, tokens;
    Binding binding;
    uint32_t pending, decodable;
    Ring mtp;
    Sections sections;
};
static_assert(std::endian::native == std::endian::little && sizeof(int) == 4 && sizeof(size_t) == 8);
static_assert(sizeof(Layout) == 80 && sizeof(Header) == 168);

// Only use trusted engine dimensions and a context-bounded token count.
inline Sections sections(const Layout& l, uint64_t n, bool ring) {
    return {
        l.gdp_layers * (6ull * (l.dq + l.dk + l.dv) + 4ull * l.heads * l.v * l.qk),
        n * l.dsa_layers * (2ull * l.kv_row + 2ull * l.idx_hd),
        2ull * l.dim,
        ring ? l.window * (2ull * l.att_hd + 8) : 0,
    };
}

} // namespace renza_ncx
