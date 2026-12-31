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

// A host image keeps every DSA array at its place for a whole context, so a
// conversation that grows leaves the rows already copied where they are.
inline uint64_t image_bytes(const Layout& l) { return sections(l, l.ctx, true).bytes(); }

// part(offset in the image, bytes) for what n tokens use, in file order.
template<class Part>
void image_parts(const Layout& l, uint64_t n, bool ring, Part part) {
    const Sections used = sections(l, n, ring);
    part(0, used.gdp);
    uint64_t at = used.gdp;
    const uint64_t rows[] = {l.kv_row, l.kv_row, uint64_t{2} * l.idx_hd};
    for (uint32_t layer = 0; layer < l.dsa_layers; ++layer) {
        for (uint64_t row : rows) {
            part(at, n * row);
            at += l.ctx * row;
        }
    }
    part(at, used.hidden + used.ring);
}

} // namespace renza_ncx
