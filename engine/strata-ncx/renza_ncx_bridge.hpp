#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace renza_ncx {

struct Handle;

struct Options {
    std::string model, dmtp_path, kv, taps, mask;
    int ctx = 8192, tmax = -1;
    int cpu_experts_arg = -1, prefix_cache_arg = 1, max_ckpts_arg = 12;
    int spec_arg = 1;
    bool vision = true;
    double vram_cap = 0, ram_gib_arg = -1, reserve_mib = -1;

    bool cache() const { return prefix_cache_arg != 0 && max_ckpts_arg > 0; }

    std::string parse(int argc, const char* const* argv) {
        for (int i = 0; i < argc; ++i) {
            std::string a = argv[i];
            if (i + 1 == argc) return a + " needs a value";
            auto nx = [&]() { return std::string(argv[++i]); };
            if (a == "--kv") kv = nx();
            else if (a == "--dmtp5") dmtp_path = nx();
            else if (a == "--cpu-experts") cpu_experts_arg = std::atoi(nx().c_str());
            else if (a == "--prefix-cache") prefix_cache_arg = std::atoi(nx().c_str());
            else if (a == "--max-ckpts") max_ckpts_arg = std::atoi(nx().c_str());
            else if (a == "--taps") taps = nx();
            else if (a == "--mask") mask = nx();
            else if (a == "--ctx") ctx = std::atoi(nx().c_str());
            else if (a == "--tmax") tmax = std::atoi(nx().c_str());
            else if (a == "--vram-gib") vram_cap = std::atof(nx().c_str());
            else if (a == "--ram-gib") ram_gib_arg = std::atof(nx().c_str());
            else if (a == "--vram-reserve-mib") reserve_mib = std::atof(nx().c_str());
            else if (a == "--vram-reserve") reserve_mib = std::atof(nx().c_str()) * 1024.0;
            else if (a == "--spec") spec_arg = std::atoi(nx().c_str());
            else if (a == "--vision") {
                const auto mode = nx();
                if (mode != "off" && mode != "on") return "ncx --vision expects on or off";
                vision = mode == "on";
            }
            else return "unknown ncx option " + a;
        }
        return {};
    }
};

struct Layout {
    char engine[16];
    uint32_t ctx, vocab, dim, gdp_layers, dsa_layers;
    uint32_t dq, dk, dv, heads, v, qk;
    uint32_t att_hd, idx_hd, kv_type, kv_row, window;
};

struct ModelFile {
    const uint8_t* map;
    size_t size;
};

struct Info {
    int vocab, dim, layers, ctx, chunk, spec;
    Layout layout{};
    ModelFile model{}, drafter{};  // borrowed from the loaded packs
};

struct Ring {
    uint32_t valid, pos, low, high;
};

// The host image the device's DSA rows were last copied to or installed from,
// and how many leading rows have not been written again since.
struct Copied {
    uint64_t image = 0;
    int rows = 0;

    int from(uint64_t to) const { return to == image ? rows : 0; }
};

// The device image is GDP, DSA, last hidden, then the ring if valid; the host
// keeps it as renza_ncx_file.hpp lays it out, under a nonzero name of its own.
// capture copies the DSA rows that image does not hold yet, the rest whole.
// A failed install has touched the device; a dead one cannot be reset.
enum class Transfer { ok, failed, dead };
Transfer end_request(Handle& h, Ring& ring);
Transfer capture(Handle& h, const std::vector<int>& ids, Ring ring, uint8_t* data, uint64_t image);
Transfer install(Handle& h, const std::vector<int>& ids, Ring ring, const uint8_t* data, bool pending, uint64_t image);

Handle* open(const Options& opt, Info& info, bool& started, std::string& why);
void close(Handle* h);
void reset(Handle& h);
bool rewind(Handle& h, int pos);

void* borrow(void* context, size_t bytes);
void release(void* context, void* device, size_t bytes);

struct Picture {
    int start, end;
    std::array<uint8_t, 32> fingerprint;
};
using Pictures = std::vector<Picture>;

// Checkpoints are whole prefixes of live. The first changed, removed or
// inserted picture bounds every candidate, even when the IDs are identical.
inline int reuse_limit(const Pictures& live, const Pictures& request, int n) {
    size_t i = 0;
    while (i < live.size() && i < request.size() && live[i].start == request[i].start &&
           live[i].end == request[i].end && live[i].fingerprint == request[i].fingerprint) ++i;
    if (i < live.size()) n = std::min(n, live[i].start);
    if (i < request.size()) n = std::min(n, request[i].start);
    return n;
}

inline bool cuts_picture(const Pictures& pictures, int pos) {
    return std::any_of(pictures.begin(), pictures.end(), [pos](const Picture& p) {
        return p.start < pos && pos < p.end;
    });
}

// begin returns the resumed length. Supply only new raster lines, before
// the first feed. finish returns the frontier retained after cancellation.
int begin(Handle& h, const int* ids, int n, Pictures pictures);
void image_line(Handle& h, int pos, const float* rows, int width);
int feed(Handle& h, const int* ids, int n);
int finish(Handle& h, bool interrupted);

struct Occurrence { int id, count; };
struct Penalties {
    float repeat, frequency, presence;
#ifdef __CUDACC__
    __host__ __device__
#endif
    float apply(float score, int count) const {
        return (score <= 0 ? score * repeat : score / repeat) - (count * frequency + presence);
    }
};

// The other renza engines truncate on untempered logits. ncx's host
// sampler instead applies temperature first, so give it only survivors.
template<class Candidate>
int filter(Candidate* c, int count, float top_p, float min_p, int top_k) {
    const int k = std::min(top_k, count);
    std::partial_sort(c, c + k, c + count, [](const auto& a, const auto& b) {
        return a.val > b.val || (a.val == b.val && a.id < b.id);
    });
    int keep = k;
    if (top_p < 1) {
        double sum = 0, cumulative = 0;
        const double mx = c[0].val;
        for (int i = 0; i < k; ++i) sum += std::exp(c[i].val - mx);
        for (int i = 0; i < k; ++i) {
            cumulative += std::exp(c[i].val - mx) / sum;
            if (cumulative >= top_p) { keep = i + 1; break; }
        }
    }
    if (min_p > 0) {
        const float threshold = c[0].val + std::log(min_p);
        while (keep > 1 && c[keep - 1].val < threshold) --keep;
    }
    return keep;
}

// Draw is called in order, and only for rows through the first mismatch
// or EOS (inclusive). Row r > 0 proves that draw r-1 was fed.
using Draw = std::function<int(int)>;
int window(Handle& h, int token, int budget, float temp, const Draw& draw);
int pick(Handle& h, int row, float temp, float top_p, float min_p, int top_k,
         const std::vector<Occurrence>& recent, Penalties penalties, std::mt19937_64& rng);

} // namespace renza_ncx
