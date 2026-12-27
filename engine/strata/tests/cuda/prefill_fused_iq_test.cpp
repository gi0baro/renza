// prefill_fused_iq_test - #136: the fused int8 expert kernels for the native packs (moe_fused_iq.hpp, STRATA_PF_FUSED=1)
// on random native expert blobs ([gate rows | up rows | down rows], GGUF blocks) and random routing, per format pair,
// against a double-precision reference: the weights dequantized by strata::quant (renza), times the FP32 activations
// (gate/up, SwiGLU, down), and the same with the kernels' int8 rounding of the activations and H per 32 values (the
// int8-rounded model).  Not a bitwise test: the rules of a build without MMQ (own_only_check) bound both distances.
// The pairs cover every format the kernels take: gate/up IQ2_XXS IQ2_XS IQ2_S IQ3_XXS IQ3_S IQ4_XS, down Q2_0 IQ4_NL.
// Part 1 (reference), per pair: 256 tokens over 64 experts, skewed routing - experts with 0 rows, with one, with
// several 64-row tiles - an all-zero token, per-expert blobs at unrelated (2-byte aligned) addresses, three launches of
// different expert ranges.  Part 2 (timing): one layer at the engine's chunks (2048, 3584, 8192 tokens; 512 experts,
// top 10) on the fused path, for the IQ2_XS, IQ3_XXS and IQ3_S packs' most common layers, with the grouping checked
// and a sample of rows against the reference.  --no-ref, --no-timing,
// --only=NAME, --edge, --chunks=A,B, --blob-shift=N, --host-blobs=N [--expect-fallback | --expect-no-fallback] (the first N experts' blobs in host memory: the weight-staging
// check fails for the launches that hold one and they take the unstaged kernel, same output bits).
// Exit 77 without a CUDA device of sm_80 or newer.
#include "strata/core/emulate.hpp"
#include "strata/prefill/moe_fused_iq_cuda.hpp"   // renza: CUDA-only declarations

#include "strata/quant/dequant.hpp"   // renza: Strata reference
#include "strata/quant/fp16.hpp"     // renza: Strata reference

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
namespace fused = strata::prefill::fused;
using strata::quant::Type;   // renza: GGUF ids

constexpr int N = fused::kMoeEmbd, FF = fused::kMoeFF, FF2 = fused::kMoeGuRows, K = (int) strata::core::kCompiledGeometry.n_expert_used;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

struct Dev {
    void* p = nullptr;
    explicit Dev(size_t n) { ck(cudaMalloc(&p, n), "cudaMalloc"); }
    ~Dev() { (void)cudaFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    template <typename T> T* as() const { return (T*) p; }
};

struct Pair {
    Type gu, d;
    const char* name;
};

size_t type_size(Type t) { return strata::quant::type_info(t)->bytes; }   // renza: Strata reference
int64_t blck_size(Type t) { return strata::quant::type_info(t)->blck; }   // renza: Strata reference
size_t row_size(Type t, int64_t n) { return (size_t) (n / blck_size(t)) * type_size(t); }
int g_blob_shift = 0;   // --blob-shift=N (even, 0-14; the timing part): every expert blob starts N bytes past its 16-byte aligned place, as in the engine's cache slots (stage-ring and slot offsets are only 2-byte aligned)
int g_host_blobs = 0;       // --host-blobs=N (the timing part): the first N experts' blobs in pinned host memory, see timing_part; use with --no-ref (the reference part is not affected)
int g_expect_fallback = 0;  // --expect-fallback (+1) / --expect-no-fallback (-1): with --host-blobs, require that some / no launch took the unstaged kernel

struct Geo {
    size_t gu_row, d_row, up_off, down_off, bytes;
    explicit Geo(const Pair& p) {
        gu_row = row_size(p.gu, N);
        d_row = row_size(p.d, FF);
        up_off = gu_row * FF;
        down_off = 2 * up_off;
        bytes = down_off + d_row * N;
    }
    fused::NativeGeom native(const Pair& p) const {
        fused::NativeGeom g;
        g.gu_type = (int) p.gu; g.d_type = (int) p.d; g.gu_row = gu_row; g.d_row = d_row; g.up_off = up_off;
        g.down_off = down_off;
        return g;
    }
};

bool f16_on() {
    // STRATA_PF_FUSED_F16=1 / STRATA_PF_FUSED_WS=1 (the int8 kernels' f16 mma form, #3779): F16 products too, so the same limits
    const char* f = std::getenv("STRATA_PF_FUSED_F16");
    const char* w = std::getenv("STRATA_PF_FUSED_WS");
    return (f != nullptr && f[0] == '1') || (w != nullptr && w[0] == '1');
}

// random blocks with a sane fp16 scale `d` at each block's start (every format here begins with it): scales chosen so
// that the weights' typical size is that of a 2-3 bit expert (a few hundredths)
void fill_matrix(uint8_t* m, Type t, int64_t rows, int64_t cols, std::mt19937& rng) {
    const size_t bs = type_size(t), nb = (size_t) rows * (size_t) (cols / blck_size(t));
    std::uniform_int_distribution<int> byte(0, 255);
    const float lo = t == Type::IQ3_S ? 0.0004f : t == Type::IQ4_XS ? 0.00005f
                   : t == Type::IQ4_NL ? 0.0002f : t == Type::Q2_0 ? 0.004f : 0.0008f;
    std::uniform_real_distribution<float> sc(lo, 6.0f * lo);
    for (size_t i = 0; i < nb * bs; ++i) m[i] = (uint8_t) byte(rng);
    for (size_t b = 0; b < nb; ++b) {
        const uint16_t h = strata::quant::fp32_to_fp16(sc(rng));   // renza: Strata reference
        std::memcpy(m + b * bs, &h, 2);
    }
}
std::vector<uint8_t> make_blob(const Pair& p, const Geo& g, std::mt19937& rng) {
    std::vector<uint8_t> b(g.bytes);
    fill_matrix(b.data(), p.gu, 2 * FF, N, rng);
    fill_matrix(b.data() + g.down_off, p.d, N, FF, rng);
    return b;
}

// renza: Strata dequantized weights: gate [FF][N], up [FF][N], down [N][FF]
void dequant(const Pair& p, const Geo& g, const std::vector<uint8_t>& b, std::vector<float>& gu, std::vector<float>& dn) {
    gu.resize((size_t) 2 * FF * N);
    dn.resize((size_t) N * FF);
    for (int r = 0; r < 2 * FF; ++r) strata::quant::dequant_row(p.gu, b.data() + (size_t) r * g.gu_row, gu.data() + (size_t) r * N, N);   // renza: Strata reference
    for (int r = 0; r < N; ++r) strata::quant::dequant_row(p.d, b.data() + g.down_off + (size_t) r * g.d_row, dn.data() + (size_t) r * FF, FF);   // renza: Strata reference
}

// activations: N(0, 1) with a few large values (the hidden state has outliers); token `zero` all zero
std::vector<float> make_x(int T, std::mt19937& rng, int zero) {
    std::vector<float> x((size_t) T * N);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_int_distribution<int> pick(0, 199);
    for (float& v : x) v = nd(rng) * (pick(rng) == 0 ? 12.0f : 1.0f);
    if (zero >= 0) std::fill(x.begin() + (size_t) zero * N, x.begin() + (size_t) (zero + 1) * N, 0.0f);
    return x;
}

// K distinct experts per token; `hot` > 0 skews the first choices towards the lowest ids
std::vector<int32_t> make_ids(int T, int E, std::mt19937& rng, int hot, int unused) {
    std::vector<int32_t> ids((size_t) T * K);
    std::uniform_int_distribution<int> any(0, E - 1 - unused);
    for (int t = 0; t < T; ++t)
        for (int k = 0; k < K; ++k) {
            int e;
            bool dup;
            do {
                e = (hot > 0 && k < 3 && (int) (rng() % 4) != 0) ? (int) (rng() % (unsigned) hot) : any(rng);
                dup = false;
                for (int j = 0; j < k; ++j) dup |= ids[(size_t) t * K + j] == e;
            } while (dup);
            ids[(size_t) t * K + k] = e;
        }
    return ids;
}

struct Routing {
    std::vector<int32_t> cnt, off, src;   // per expert; sorted row -> token (rows in pair order within an expert)
    std::vector<int32_t> row_of;          // pair -> sorted row
};
Routing sort_rows(const std::vector<int32_t>& ids, int E) {
    Routing r;
    r.cnt.assign((size_t) E, 0);
    for (int32_t e : ids) ++r.cnt[(size_t) e];
    r.off.assign((size_t) E + 1, 0);
    for (int e = 0; e < E; ++e) r.off[(size_t) e + 1] = r.off[(size_t) e] + r.cnt[(size_t) e];
    std::vector<int32_t> fill(r.off.begin(), r.off.end() - 1);
    r.src.resize(ids.size());
    r.row_of.resize(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) {
        const int32_t p = fill[(size_t) ids[i]]++;
        r.row_of[i] = p;
        r.src[(size_t) p] = (int32_t) (i / K);
    }
    return r;
}

// the fused path: quantize, group on the device, then launches over expert ranges `cuts` (e.g. {0, 20, 64})
struct FusedBufs {
    Dev xa, ha, dm, scratch, slot, src, ids;
    FusedBufs(int T, int64_t rows, int E)
        : xa(fused::act_bytes(T, N)),
          ha(std::max<size_t>(fused::act_bytes(rows, FF), (size_t) rows * FF * 2)),
          dm((size_t) rows * N * 4),
          scratch(fused::group_bytes(rows, E)), slot((size_t) rows * 4), src((size_t) rows * 4),
          ids((size_t) rows * 4) {}
};
void run_fused(const Pair& p, const Geo& geo, FusedBufs& b, const float* x_dev, int T, int E,
               const std::vector<int>& cuts, const std::vector<const uint8_t*>& blob, cudaStream_t s) {
    const int64_t rows = (int64_t) T * K;
    const fused::NativeGeom ng = geo.native(p);
    fused::quantize_act_native(x_dev, T, N, b.xa.p, s);
    fused::group(b.ids.as<int32_t>(), rows, K, E, b.scratch.p, b.slot.as<int32_t>(), b.src.as<int32_t>(), s);
    for (size_t c = 0; c + 1 < cuts.size(); ++c) {
        for (int e0 = cuts[c]; e0 < cuts[c + 1]; e0 += fused::kMaxBatch) {
            fused::Batch bt;
            bt.e0 = e0;
            bt.e1 = std::min(cuts[c + 1], e0 + fused::kMaxBatch);
            for (int e = bt.e0; e < bt.e1; ++e) bt.blob[e - bt.e0] = blob[(size_t) e];
            fused::experts_native(bt, ng, E, rows, b.scratch.p, b.xa.p, b.src.as<int32_t>(), b.ha.p, b.dm.as<float>(), s);
        }
    }
}

struct Err {
    double rms = 0, worst = 0;   // RMS error / RMS of the reference; the worst row's max |error| / its max |ref|
};
// y_a[row_a(i)] against y_b[row_b(i)] for every pair i (rows of N values)
template <typename RA, typename RB>
Err compare(const std::vector<float>& a, RA row_a, const std::vector<float>& b, RB row_b, size_t pairs) {
    double e2 = 0, r2 = 0;
    Err out;
    for (size_t i = 0; i < pairs; ++i) {
        const float* ya = a.data() + (size_t) row_a(i) * N;
        const float* yb = b.data() + (size_t) row_b(i) * N;
        double me = 0, mr = 0;
        for (int o = 0; o < N; ++o) {
            if (!std::isfinite(ya[o])) throw std::runtime_error("a non-finite output");
            const double d = (double) ya[o] - yb[o];
            e2 += d * d;
            r2 += (double) yb[o] * yb[o];
            me = std::max(me, std::fabs(d));
            mr = std::max(mr, (double) std::fabs(yb[o]));
        }
        if (mr > 0) out.worst = std::max(out.worst, me / mr);
        else if (me > 0) out.worst = 1e30;   // a zero row must stay exactly zero
    }
    out.rms = r2 > 0 ? std::sqrt(e2 / r2) : 0;
    return out;
}

// the kernels' int8 rounding per 32 values (quant_act_nat_kernel / the H epilogue), as floats: codes * (amax / 127)
void quant32(const float* in, float* out, int n) {
    for (int b = 0; b < n; b += 32) {
        float am = 0.0f;
        for (int j = 0; j < 32; ++j) am = std::max(am, std::fabs(in[b + j]));
        const float inv = am > 0.0f ? 127.0f / am : 0.0f, d = am / 127.0f;
        for (int j = 0; j < 32; ++j) out[b + j] = (float) std::nearbyint(in[b + j] * inv) * d;
    }
}

std::vector<float> download(const Dev& d, size_t n) {
    std::vector<float> h(n);
    ck(cudaMemcpy(h.data(), d.p, n * 4, cudaMemcpyDeviceToHost), "download");
    return h;
}
std::vector<int32_t> download_i(const Dev& d, size_t n) {
    std::vector<int32_t> h(n);
    ck(cudaMemcpy(h.data(), d.p, n * 4, cudaMemcpyDeviceToHost), "download");
    return h;
}

// A build WITHOUT MMQ has no MMQ distance to measure against.  Its rule, for every pair:
//   (a) the fused path against the int8-rounded model: as above (2e-3 rel RMS, 3e-2 worst row; 5e-3 RMS with STRATA_PF_F16=1);
//   (b) the int8-rounded model's own distance to FP32 stays under the ceiling of the pair's class (a broken model cannot pass relative to itself);
//   (c) the fused path's distance to FP32 is at most kOwnRel (RMS) / kOwnRelWorst (worst row) times the model's, plus kOwnAbs.
// (MMQ and the model are the same distance from FP32 within 1% on every shape; the fused path equals the model to 1.001 x.)  The inputs come from the standard library's distributions, so the numbers differ between platforms
// (libstdc++ on Linux, MSVC on Windows); the ceilings are the larger of the two plus a margin of about 1.5 to 1.75.
// The model's distance to FP32, rel RMS / worst row, the largest over the shapes of the ctest entries (11-11, P4-SPLIT; RTX PRO 5000 sm_120 and
// RTX A4000 sm_86 give the same numbers on Linux, RTX 5070 sm_120 on Windows):
//   i-quant gate/up (base, nt256, f16, q50, q8d entries), Q6_K, Q8_0 / Q8_0:  Linux 1.60e-2 / 2.97e-2, Windows 1.60e-2 / 2.96e-2   -> kCeilDense
//   Q2_0 / Q2_0, reference part: Linux 1.09e-2 / 4.69e-2, Windows 1.14e-2 / 4.50e-2                                        -> kCeilQ2
//   Q2_0 / Q2_0, the 96-pair timing sample: Linux 2.71e-2 / 1.09e-1, Windows 2.42e-2 / 2.41e-1                            -> kCeilQ2Sample
constexpr double kOwnRel = 1.15, kOwnRelWorst = 1.5, kOwnAbs = 1e-3;
struct Ceiling {
    double rms, worst;
};
constexpr Ceiling kCeilDense{2.5e-2, 5.0e-2}, kCeilQ2{2.0e-2, 8.0e-2}, kCeilQ2Sample{4.5e-2, 3.6e-1};
Ceiling model_ceiling(const Pair& p, bool sample) {
    if (p.gu == Type::Q2_0 && p.d == Type::Q2_0) return sample ? kCeilQ2Sample : kCeilQ2;
    return kCeilDense;
}
// ev: the int8-rounded model against FP32, ef: the fused path against FP32 (the same rows)
void own_only_check(const Pair& p, const Err& ev, const Err& ef, bool sample) {
    const std::string where = sample ? " (timing)" : "";
    const Ceiling c = model_ceiling(p, sample);
    if (ev.rms > c.rms || ev.worst > c.worst)
        throw std::runtime_error(std::string(p.name) + ": the int8-rounded model is further from FP32 than the ceiling of its class (no-MMQ rule)" + where);
    if (ef.rms > kOwnRel * ev.rms + kOwnAbs || ef.worst > kOwnRelWorst * ev.worst + kOwnAbs)
        throw std::runtime_error(std::string(p.name) + ": the fused path is further from FP32 than the int8-rounded model (no-MMQ rule)" + where);
}

// part 1: against the double-precision reference
void reference_part(const Pair& p, cudaStream_t s, int T = 256, int E = 64, int ZERO = 77) {
    const Geo geo(p);
    std::mt19937 rng(136 + (unsigned) p.gu * 7 + (unsigned) p.d);
    std::vector<std::vector<uint8_t>> host((size_t) E);
    std::vector<std::unique_ptr<Dev>> dev;
    std::vector<const uint8_t*> blob((size_t) E);
    for (int e = 0; e < E; ++e) {
        host[(size_t) e] = make_blob(p, geo, rng);
        dev.push_back(std::make_unique<Dev>(geo.bytes + 4096 * (size_t) (e % 3) + 64));   // unrelated addresses
        uint8_t* q = dev.back()->as<uint8_t>() + 256 * (size_t) (e % 3) + 2 * (size_t) (e % 2);   // 2-byte aligned
        ck(cudaMemcpy(q, host[(size_t) e].data(), geo.bytes, cudaMemcpyHostToDevice), "blob");
        blob[(size_t) e] = q;
    }
    std::vector<float> x = make_x(T, rng, ZERO);
    const std::vector<int32_t> ids = make_ids(T, E, rng, 2, E >= 64 ? 4 : 4);   // experts 0, 1 hot (several tiles), the last 4 unused
    const int64_t rows = (int64_t) T * K;
    const Routing r = sort_rows(ids, E);
    std::printf("%s - reference part: %d tokens, %d experts, rows per expert: max %d, experts without rows %d\n", p.name,
                T, E, *std::max_element(r.cnt.begin(), r.cnt.end()), (int) std::count(r.cnt.begin(), r.cnt.end(), 0));

    Dev x_dev(x.size() * 4), src_dev((size_t) rows * 4);
    ck(cudaMemcpy(x_dev.p, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
    ck(cudaMemcpy(src_dev.p, r.src.data(), r.src.size() * 4, cudaMemcpyHostToDevice), "src");
    // (the uploads above are on the legacy stream and the work below on a non-blocking one: a cudaMemcpy from pageable
    // memory may return before its DMA lands - on Windows it can wait in the queue until the next synchronous call)
    ck(cudaDeviceSynchronize(), "uploads");
    FusedBufs fb(T, rows, E);
    ck(cudaMemcpy(fb.ids.p, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice), "ids");
    ck(cudaMemset(fb.dm.p, 0xff, (size_t) rows * N * 4), "sentinel");   // an unwritten row is NaN
    ck(cudaDeviceSynchronize(), "uploads");
    run_fused(p, geo, fb, x_dev.as<float>(), T, E, {0, 1, std::min(20, E - 1), E}, blob, s);
    ck(cudaStreamSynchronize(s), "sync");
    const std::vector<float> y_f = download(fb.dm, (size_t) rows * N);
    const std::vector<int32_t> slot = download_i(fb.slot, (size_t) rows), fsrc = download_i(fb.src, (size_t) rows);
    for (int64_t i = 0; i < rows; ++i)
        if (fsrc[(size_t) slot[(size_t) i]] != (int32_t) (i / K)) throw std::runtime_error("group: slot/src disagree");

    // the reference, an expert at a time on all cores
    std::vector<float> ref((size_t) rows * N), ref2((size_t) rows * N);   // ref2: the same with the kernels' int8 rounding
    std::vector<std::thread> th;
    const int nth = std::max(1, std::min(16, (int) std::thread::hardware_concurrency()));
    for (int w = 0; w < nth; ++w)
        th.emplace_back([&, w] {
            std::vector<float> gu, dn, h(FF), h2(FF), hq(FF), xq(N);
            for (int e = w; e < E; e += nth) {
                if (r.cnt[(size_t) e] == 0) continue;
                dequant(p, geo, host[(size_t) e], gu, dn);
                for (int64_t i = 0; i < rows; ++i) {
                    if (ids[(size_t) i] != e) continue;
                    const float* xr = x.data() + (size_t) (i / K) * N;
                    for (int f = 0; f < FF; ++f) {
                        double gt = 0, up = 0;
                        const float *wg = gu.data() + (size_t) f * N, *wu = gu.data() + (size_t) (FF + f) * N;
                        for (int k = 0; k < N; ++k) { gt += (double) wg[k] * xr[k]; up += (double) wu[k] * xr[k]; }
                        h[(size_t) f] = (float) (gt / (1.0 + std::exp(-gt)) * up);
                    }
                    for (int o = 0; o < N; ++o) {
                        double a = 0;
                        const float* wd = dn.data() + (size_t) o * FF;
                        for (int f = 0; f < FF; ++f) a += (double) wd[f] * h[(size_t) f];
                        ref[(size_t) i * N + o] = (float) a;
                    }
                    quant32(xr, xq.data(), N);
                    for (int f = 0; f < FF; ++f) {
                        double gt = 0, up = 0;
                        const float *wg = gu.data() + (size_t) f * N, *wu = gu.data() + (size_t) (FF + f) * N;
                        for (int k = 0; k < N; ++k) { gt += (double) wg[k] * xq[(size_t) k]; up += (double) wu[k] * xq[(size_t) k]; }
                        h2[(size_t) f] = (float) (gt / (1.0 + std::exp(-gt)) * up);
                    }
                    quant32(h2.data(), hq.data(), FF);
                    for (int o = 0; o < N; ++o) {
                        double a = 0;
                        const float* wd = dn.data() + (size_t) o * FF;
                        for (int f = 0; f < FF; ++f) a += (double) wd[f] * hq[(size_t) f];
                        ref2[(size_t) i * N + o] = (float) a;
                    }
                }
            }
        });
    for (auto& t : th) t.join();

    auto pair = [](size_t i) { return (int64_t) i; };
    auto frow = [&](size_t i) { return (int64_t) slot[i]; };
    const Err ef = compare(y_f, frow, ref, pair, (size_t) rows);
    const Err e2 = compare(y_f, frow, ref2, pair, (size_t) rows);
    std::printf("  fused vs the int8-rounded model (same activation / H rounding, double sums): rel RMS %.3e  worst %.3e\n",
                e2.rms, e2.worst);
    // STRATA_PF_F16=1: H's int8 rounding meets values a few F16 ulps from the int8 model's (f16_on); the FP32 reference
    // checks below stay as they are
    if (e2.rms > (f16_on() ? 5e-3 : 2e-3) || e2.worst > 3e-2)
        throw std::runtime_error(std::string(p.name) + ": the fused path differs from its own arithmetic's model");
    std::printf("  fused vs FP32 reference: rel RMS %.3e  worst row max rel %.3e\n", ef.rms, ef.worst);
    double zmax = 0;
    for (int k = 0; k < K && ZERO >= 0; ++k)
        for (int o = 0; o < N; ++o)
            zmax = std::max(zmax, (double) std::fabs(y_f[(size_t) slot[(size_t) (ZERO * K + k)] * N + o]));
    if (zmax != 0) throw std::runtime_error(std::string(p.name) + ": the all-zero token's outputs are not zero");
    // a build without MMQ at all: the rule of kOwnRel (the int8 model's own distance, with a ceiling per class)
    const Err ev = compare(ref2, pair, ref, pair, (size_t) rows);
    std::printf("  int8-rounded model vs FP32 reference: rel RMS %.3e  worst row max rel %.3e\n", ev.rms, ev.worst);
    own_only_check(p, ev, ef, false);
}

// part 2: one layer at a real chunk, timed
void timing_part(const Pair& p, int T, cudaStream_t s) {
    static const int E = [] { const char* v = std::getenv("S20_E"); return v != nullptr && std::atoi(v) > 0 ? std::atoi(v) : (int) strata::core::kCompiledGeometry.n_expert; }();   // S20_E=256: the Coder pack
    const Geo geo(p);
    std::mt19937 rng(1360);
    const int64_t rows = (int64_t) T * K;
    // 512 distinct blobs - the products read each once per tile, as the engine does
    // at a stride of whole blocks of both formats, + 4096 bytes past the end
    size_t unit = type_size(p.gu);
    while (unit % type_size(p.d) != 0 || unit % 16 != 0) unit += type_size(p.gu);
    const size_t stride = (geo.bytes + unit - 1) / unit * unit;
    Dev blobs((size_t) E * stride + 4096);
    ck(cudaMemset(blobs.p, 0, (size_t) E * stride + 4096), "zero");
    {
        std::vector<uint8_t> b = make_blob(p, geo, rng);
        for (int e = 0; e < E; ++e) {
            b[4 + (size_t) (e % 16)] ^= (uint8_t) e;   // not all equal (inside the first block, not its scale)
            ck(cudaMemcpy(blobs.as<uint8_t>() + (size_t) e * stride + g_blob_shift, b.data(), geo.bytes, cudaMemcpyHostToDevice),
               "blob");
        }
    }
    std::vector<const uint8_t*> blob((size_t) E);
    for (int e = 0; e < E; ++e) blob[(size_t) e] = blobs.as<uint8_t>() + (size_t) e * stride + g_blob_shift;
    // --host-blobs=N: the first N experts' blobs live in pinned, mapped HOST memory (the kernels can still read them through the host pointer), not device memory: the weight-staging
    // check of experts_native fails for the launches that hold one, which then take the unstaged kernel (no process exit); the output bits must equal the all-device run's
    struct HostBlobs {
        void* p = nullptr;
        ~HostBlobs() { if (p) (void)cudaFreeHost(p); }
    } host_blobs;
    if (g_host_blobs > 0) {
        const int nh = std::min(g_host_blobs, E);
        ck(cudaHostAlloc(&host_blobs.p, (size_t) nh * stride + 4096, cudaHostAllocMapped), "cudaHostAlloc");
        std::memset(host_blobs.p, 0, (size_t) nh * stride + 4096);
        for (int e = 0; e < nh; ++e) {
            uint8_t* dst = (uint8_t*) host_blobs.p + (size_t) e * stride + g_blob_shift;
            ck(cudaMemcpy(dst, blob[(size_t) e], geo.bytes, cudaMemcpyDeviceToHost), "blob to host");
            blob[(size_t) e] = dst;
        }
    }
    std::vector<float> x = make_x(T, rng, -1);
    const std::vector<int32_t> ids = make_ids(T, E, rng, 0, 0);
    const Routing r = sort_rows(ids, E);
    Dev x_dev(x.size() * 4), src_dev((size_t) rows * 4);
    ck(cudaMemcpy(x_dev.p, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
    ck(cudaMemcpy(src_dev.p, r.src.data(), r.src.size() * 4, cudaMemcpyHostToDevice), "src");
    FusedBufs fb(T, rows, E);
    ck(cudaMemcpy(fb.ids.p, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice), "ids");
    ck(cudaDeviceSynchronize(), "uploads");   // (see reference_part)
    cudaEvent_t a, b;
    ck(cudaEventCreate(&a), "event");
    ck(cudaEventCreate(&b), "event");
    auto once = [&](auto&& f) {
        ck(cudaEventRecord(a, s), "record");
        f();
        ck(cudaEventRecord(b, s), "record");
        ck(cudaEventSynchronize(b), "sync");
        float t = 0;
        ck(cudaEventElapsedTime(&t, a, b), "elapsed");
        return t;
    };
    auto fused_run = [&] { run_fused(p, geo, fb, x_dev.as<float>(), T, E, {0, E}, blob, s); };
    if (std::getenv("S20_IDSDIAG")) {   // which step overwrites the routing ids on the device
        auto check = [&](const char* after) {
            ck(cudaStreamSynchronize(s), "sync");
            const std::vector<int32_t> d = download_i(fb.ids, (size_t) rows);
            int64_t bad = 0;
            for (size_t i = 0; i < (size_t) rows; ++i) bad += d[i] != ids[i];
            std::printf("    ids on the device after %s: %lld of %lld differ (fb.ids %p, fb.dm %p..%p)\n",
                        after, (long long) bad, (long long) rows, fb.ids.p, fb.dm.p,
                        (void*) (fb.dm.as<uint8_t>() + (size_t) rows * N * 4));
        };
        check("the upload");
        fused_run();
        check("a fused run");
    }
    // ~1 s first (the clocks ramp up), then the rounds; the median
    for (float spent = 0; spent < 1000.0f;) spent += once(fused_run);
    std::vector<float> tf;
    for (int rep = 0; rep < 8; ++rep) tf.push_back(once(fused_run));
    std::sort(tf.begin(), tf.end());
    const float t_f = tf[tf.size() / 2];
    std::vector<float> tf2;   // back to back
    for (int rep = 0; rep < 8; ++rep) tf2.push_back(once(fused_run));
    std::sort(tf2.begin(), tf2.end());
    std::printf("  (fused back to back: median %.3f ms, min %.3f; first rounds min %.3f)\n", tf2[4], tf2[0], tf[0]);
    const std::vector<float> y_f = download(fb.dm, (size_t) rows * N);
    const std::vector<int32_t> slot = download_i(fb.slot, (size_t) rows);
    {   // (Aurora S23) a hash of the fused output's bits, to compare two builds bit for bit
        uint64_t hsh = 1469598103934665603ull;
        for (size_t i = 0; i < (size_t) rows; ++i)   // in pair order: the rows of an expert are placed in any order
            for (size_t c = 0; c < (size_t) N; ++c) { uint32_t u; std::memcpy(&u, &y_f[(size_t) slot[i] * N + c], 4); hsh = (hsh ^ u) * 1099511628211ull; }
        std::printf("  fused output bits hash %016llx\n", (unsigned long long) hsh);
    }
    std::printf("%s - timing part: %d tokens x top %d over %d experts, one layer: fused %.3f ms\n", p.name, T, K, E, t_f);
    {   // the grouping: every pair in its expert's rows (the near-identical blobs here would hide a wrong expert)
        const std::vector<int32_t> fsrc = download_i(fb.src, (size_t) rows);
        int64_t bad = 0, bad_src = 0;
        for (size_t i = 0; i < (size_t) rows; ++i) {
            const int e = ids[i];
            bad += slot[i] < r.off[(size_t) e] || slot[i] >= r.off[(size_t) e + 1];
            bad_src += fsrc[(size_t) slot[i]] != (int32_t) (i / K);
        }
        if (bad || bad_src) {
            std::vector<int32_t> tbl((size_t) 4 * E + 2);
            ck(cudaMemcpy(tbl.data(), fb.scratch.p, tbl.size() * 4, cudaMemcpyDeviceToHost), "tables");
            int64_t bad_cnt = 0, bad_off = 0, bad_ids = 0;
            const std::vector<int32_t> d_ids = download_i(fb.ids, (size_t) rows);
            for (size_t i = 0; i < (size_t) rows; ++i) bad_ids += d_ids[i] != ids[i];
            std::printf("  the routing ids on the device: %lld of %lld differ (first %d %d %d)\n", (long long) bad_ids,
                        (long long) rows, d_ids[0], d_ids[1], d_ids[2]);
            const int32_t smin = *std::min_element(slot.begin(), slot.end()), smax = *std::max_element(slot.begin(), slot.end());
            std::printf("  slots %d..%d; off[0..3] %d %d %d %d off[E] %d; fill[0..3] %d %d %d %d; ts[0..3] %d %d %d %d "
                        "ts[E] %d\n", smin, smax, tbl[E], tbl[E + 1], tbl[E + 2], tbl[E + 3], tbl[2 * E], tbl[2 * E + 1],
                        tbl[2 * E + 2], tbl[2 * E + 3], tbl[2 * E + 4], tbl[3 * E + 1], tbl[3 * E + 2], tbl[3 * E + 3],
                        tbl[3 * E + 4], tbl[4 * E + 1]);
            // the group again on these ids, synchronously
            fused::group(fb.ids.as<int32_t>(), rows, K, E, fb.scratch.p, fb.slot.as<int32_t>(), fb.src.as<int32_t>(), s);
            ck(cudaStreamSynchronize(s), "sync");
            std::vector<int32_t> t2((size_t) 4 * E + 2);
            ck(cudaMemcpy(t2.data(), fb.scratch.p, t2.size() * 4, cudaMemcpyDeviceToHost), "tables");
            std::printf("  group() again, synchronized: cnt[0..3] %d %d %d %d off[E] %d\n", t2[0], t2[1], t2[2], t2[3],
                        t2[(size_t) 2 * E]);
            for (int e = 0; e < E; ++e) {
                bad_cnt += tbl[(size_t) e] != r.cnt[(size_t) e];
                bad_off += tbl[(size_t) E + e] != r.off[(size_t) e];
            }
            std::printf("  GROUPING WRONG: %lld pairs outside their expert's rows, %lld src mismatches; tables: %lld counts "
                        "and %lld offsets differ from the host's (cnt[0..3] %d %d %d %d vs %d %d %d %d)\n",
                        (long long) bad, (long long) bad_src, (long long) bad_cnt, (long long) bad_off, tbl[0], tbl[1],
                        tbl[2], tbl[3], r.cnt[0], r.cnt[1], r.cnt[2], r.cnt[3]);
            throw std::runtime_error(std::string(p.name) + ": the grouping is wrong");
        }
    }
    // the fused path against the double-precision reference on a sample of 96 pairs
    {
        std::vector<size_t> pick;
        for (size_t i = 0; i < 96; ++i) pick.push_back((i * 2654435761u) % (size_t) rows);
        std::vector<float> ref(pick.size() * N), ref2(pick.size() * N), yf(pick.size() * N);
        std::vector<uint8_t> hb(geo.bytes);
        std::vector<float> gu, dn, h(FF), xq(N), h2(FF), hq(FF);
        for (size_t j = 0; j < pick.size(); ++j) {
            const size_t i = pick[j];
            const int e = ids[i];
            ck(cudaMemcpy(hb.data(), blob[(size_t) e], geo.bytes, cudaMemcpyDefault), "blob back");   // (default kind: a --host-blobs blob is host memory)
            dequant(p, geo, hb, gu, dn);
            const float* xr = x.data() + (i / K) * N;
            for (int f = 0; f < FF; ++f) {
                double gt = 0, up = 0;
                const float *wg = gu.data() + (size_t) f * N, *wu = gu.data() + (size_t) (FF + f) * N;
                for (int k = 0; k < N; ++k) { gt += (double) wg[k] * xr[k]; up += (double) wu[k] * xr[k]; }
                h[(size_t) f] = (float) (gt / (1.0 + std::exp(-gt)) * up);
            }
            for (int o = 0; o < N; ++o) {
                double a = 0;
                const float* wd = dn.data() + (size_t) o * FF;
                for (int f = 0; f < FF; ++f) a += (double) wd[f] * h[(size_t) f];
                ref[j * N + o] = (float) a;
            }
            quant32(xr, xq.data(), N);
            for (int f = 0; f < FF; ++f) {
                double gt = 0, up = 0;
                const float *wg = gu.data() + (size_t) f * N, *wu = gu.data() + (size_t) (FF + f) * N;
                for (int k = 0; k < N; ++k) { gt += (double) wg[k] * xq[(size_t) k]; up += (double) wu[k] * xq[(size_t) k]; }
                h2[(size_t) f] = (float) (gt / (1.0 + std::exp(-gt)) * up);
            }
            quant32(h2.data(), hq.data(), FF);
            for (int o = 0; o < N; ++o) {
                double a = 0;
                const float* wd = dn.data() + (size_t) o * FF;
                for (int f = 0; f < FF; ++f) a += (double) wd[f] * hq[(size_t) f];
                ref2[j * N + o] = (float) a;
            }
            std::copy_n(y_f.begin() + (ptrdiff_t) ((size_t) slot[i] * N), N, yf.begin() + (ptrdiff_t) (j * N));
        }
        auto id = [](size_t j) { return (int64_t) j; };
        const Err ef = compare(yf, id, ref, id, pick.size());
        std::printf("  sample of %zu pairs vs FP32 reference: fused rel RMS %.3e worst %.3e\n", pick.size(), ef.rms, ef.worst);
        // a build without MMQ: the rule of kOwnRel on the sample
        const Err e2 = compare(yf, id, ref2, id, pick.size()), ev = compare(ref2, id, ref, id, pick.size());
        std::printf("  sample of %zu pairs, fused vs the int8-rounded model: rel RMS %.3e worst %.3e; the model vs FP32: rel RMS %.3e worst %.3e\n",
                    pick.size(), e2.rms, e2.worst, ev.rms, ev.worst);
        if (e2.rms > (f16_on() ? 5e-3 : 2e-3) || e2.worst > 3e-2)
            throw std::runtime_error(std::string(p.name) + ": the fused path differs from its own arithmetic's model (timing)");
        own_only_check(p, ev, ef, true);
    }
    (void)cudaEventDestroy(a);
    (void)cudaEventDestroy(b);
    if (g_host_blobs > 0) {
        const int fbk = fused::staged_blob_fallbacks();
        std::printf("  host blobs (first %d experts): %d launches took the unstaged kernel (the staging check failed; no process exit)\n", g_host_blobs, fbk);
        if (g_expect_fallback > 0 && fbk == 0) throw std::runtime_error(std::string(p.name) + ": --expect-fallback: no launch took the unstaged kernel");
        if (g_expect_fallback < 0 && fbk != 0) throw std::runtime_error(std::string(p.name) + ": --expect-no-fallback: a launch took the unstaged kernel");
    }
}
// --bits-staged: byte identity of the weight-staging kernels against the unstaged kernel of the same formats.  The same experts, input and routing run twice per size:
// first with every blob in device memory (the staged 128-row instances where the pair has them, at blobs 2-byte aligned at eight different offsets modulo 16), then with every
// blob in pinned, mapped HOST memory, where the staging check of experts_native fails and the launch takes the unstaged 64-row instances (sticky for the process, so all the
// staged runs come first).  Every output float of every routed row must be the same bits.  Needs --only=NAME.
struct BitsRun {
    std::vector<float> y;
    std::vector<int32_t> slot;
    uint64_t hash = 0;
};
BitsRun bits_run(const Pair& p, int T, int E, bool host, cudaStream_t s) {
    const Geo geo(p);
    std::mt19937 rng(5100 + (unsigned) p.gu * 7 + (unsigned) p.d + (unsigned) T);
    const int64_t rows = (int64_t) T * K;
    const size_t stride = (geo.bytes + 64 + 15) / 16 * 16;
    constexpr int kDistinct = 8;   // eight different blobs, repeated over the experts with a byte changed in each
    std::vector<std::vector<uint8_t>> base;
    for (int i = 0; i < kDistinct; ++i) base.push_back(make_blob(p, geo, rng));
    Dev blobs((size_t) E * stride + 4096);
    ck(cudaMemset(blobs.p, 0, (size_t) E * stride + 4096), "zero");
    struct HostMem {
        void* p = nullptr;
        ~HostMem() { if (p) (void)cudaFreeHost(p); }
    } hm;
    if (host) {
        ck(cudaHostAlloc(&hm.p, (size_t) E * stride + 4096, cudaHostAllocMapped), "cudaHostAlloc");
        std::memset(hm.p, 0, (size_t) E * stride + 4096);
    }
    std::vector<const uint8_t*> blob((size_t) E);
    for (int e = 0; e < E; ++e) {
        std::vector<uint8_t> b = base[(size_t) (e % kDistinct)];
        b[4 + (size_t) (e % 16)] ^= (uint8_t) e;
        const size_t off = (size_t) e * stride + 2 * (size_t) (e % 8);   // 2-byte aligned, eight positions inside a 16-byte window
        if (host) {
            std::memcpy((uint8_t*) hm.p + off, b.data(), geo.bytes);
            blob[(size_t) e] = (const uint8_t*) hm.p + off;
        } else {
            ck(cudaMemcpy(blobs.as<uint8_t>() + off, b.data(), geo.bytes, cudaMemcpyHostToDevice), "blob");
            blob[(size_t) e] = blobs.as<uint8_t>() + off;
        }
    }
    const std::vector<float> x = make_x(T, rng, T > 3 ? 1 : -1);
    const std::vector<int32_t> ids = make_ids(T, E, rng, 2, 4);   // experts 0 and 1 hot (several tiles), the last 4 unused
    Dev x_dev(x.size() * 4);
    ck(cudaMemcpy(x_dev.p, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
    FusedBufs fb(T, rows, E);
    ck(cudaMemcpy(fb.ids.p, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice), "ids");
    ck(cudaMemset(fb.dm.p, 0xff, (size_t) rows * N * 4), "sentinel");   // an unwritten row is NaN
    ck(cudaDeviceSynchronize(), "uploads");
    run_fused(p, geo, fb, x_dev.as<float>(), T, E, {0, 1, std::min(20, E - 1), E}, blob, s);
    ck(cudaStreamSynchronize(s), "sync");
    BitsRun r;
    r.y = download(fb.dm, (size_t) rows * N);
    r.slot = download_i(fb.slot, (size_t) rows);
    r.hash = 1469598103934665603ull;
    for (size_t i = 0; i < (size_t) rows; ++i)
        for (size_t c = 0; c < (size_t) N; ++c) { uint32_t u; std::memcpy(&u, &r.y[(size_t) r.slot[i] * N + c], 4); r.hash = (r.hash ^ u) * 1099511628211ull; }
    return r;
}
// every pair's staged runs first (the fallback is sticky for the process), then every pair's unstaged runs
void bits_staged(const std::vector<Pair>& ps, const std::vector<int>& sizes, int E, cudaStream_t s) {
    std::vector<BitsRun> staged;
    for (const Pair& p : ps)
        for (int T : sizes) staged.push_back(bits_run(p, T, E, false, s));
    if (fused::staged_blob_fallbacks() != 0) throw std::runtime_error("--bits-staged: a device-blob launch took the unstaged kernel");
    size_t idx = 0;
    for (const Pair& p : ps)
        for (int T : sizes) {
        const BitsRun u = bits_run(p, T, E, true, s);
        if (fused::staged_blob_fallbacks() == 0) throw std::runtime_error(std::string(p.name) + ": --bits-staged: the host-blob run did not take the unstaged kernel");
        const BitsRun& a = staged[idx++];
        int64_t diff = 0, bad = 0, nz = 0;
        for (size_t q = 0; q < (size_t) T * K; ++q) {
            const float* ya = a.y.data() + (size_t) a.slot[q] * N;
            const float* yb = u.y.data() + (size_t) u.slot[q] * N;
            if (std::memcmp(ya, yb, (size_t) N * 4) != 0) ++diff;
            for (int c = 0; c < N; ++c) { bad += !std::isfinite(ya[c]); nz += ya[c] != 0.0f; }
        }
        std::printf("%s - bits-staged: %d tokens x top %d over %d experts: staged vs unstaged %lld of %d rows differ, hash %016llx / %016llx, %lld non-finite, %lld nonzero values\n",
                    p.name, T, K, E, (long long) diff, T * K, (unsigned long long) a.hash, (unsigned long long) u.hash, (long long) bad, (long long) nz);
        if (diff != 0 || a.hash != u.hash) throw std::runtime_error(std::string(p.name) + ": --bits-staged: the staged and unstaged outputs differ");
        if (bad != 0 || nz == 0) throw std::runtime_error(std::string(p.name) + ": --bits-staged: a non-finite or an all-zero output");
    }
}
}  // namespace

int main(int argc, char** argv) {
    try {
        // --turing: the Turing set only (STRATA_PF_FUSED_SM75=1; the ctest entry prefill_fused_iq_test_sm75): skipped (77) unless the card is a compute capability 7.5 one or emulates it (STRATA_EMULATE_CC=75)
        bool turing_only = false;
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], "--turing") == 0) turing_only = true;
        }
        if (turing_only) {
            int cmaj = 0, cmin = 0;
            if (cudaGetDeviceCount(&cmaj) != cudaSuccess || cmaj == 0) { std::printf("no CUDA device: skipped\n"); return 77; }
            (void)cudaDeviceGetAttribute(&cmaj, cudaDevAttrComputeCapabilityMajor, 0);
            (void)cudaDeviceGetAttribute(&cmin, cudaDevAttrComputeCapabilityMinor, 0);
            if (strata::cc_major_of(cmaj) != 7 || strata::cc_minor_of(cmin) != 5) { std::printf("--turing: not a compute capability 7.5 card (and no STRATA_EMULATE_CC=75): skipped\n"); return 77; }
        }

        setenv("STRATA_PF_FUSED", "1", 1);

        int n = 0;
        if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) { std::printf("no CUDA device: skipped\n"); return 77; }
        if (!fused::available()) {
            std::printf("the fused kernels need sm_80 or newer: skipped\n");
            return 77;
        }
        // the opt-in kernel sets (STRATA_PF_FUSED_NT=256, _F16=1, _WS=1): a card that cannot set them up (shared memory,
        // occupancy) falls back to the 512-thread kernels, and a run of those would pass for the wrong kernels - skip it
        {
            const char* nt = std::getenv("STRATA_PF_FUSED_NT");
            const char* f16 = std::getenv("STRATA_PF_FUSED_F16");
            const char* ws = std::getenv("STRATA_PF_FUSED_WS");
            const bool asked = (nt && std::atoi(nt) == 256) || (f16 && f16[0] == '1') || (ws && ws[0] == '1');
            if (asked && !fused::native_wide()) {
                std::printf("STRATA_PF_FUSED_NT / _F16 / _WS: those kernels are not set up on this device (skipped)\n");
                return 77;
            }
        }
        const std::vector<Pair> pairs = {
            {Type::IQ2_S, Type::Q2_0, "IQ2_S / Q2_0"},       {Type::IQ2_XXS, Type::Q2_0, "IQ2_XXS / Q2_0"},
            {Type::IQ2_XS, Type::IQ4_NL, "IQ2_XS / IQ4_NL"}, {Type::IQ3_XXS, Type::IQ4_NL, "IQ3_XXS / IQ4_NL"},
            {Type::IQ3_S, Type::IQ4_NL, "IQ3_S / IQ4_NL"},   {Type::IQ4_XS, Type::Q2_0, "IQ4_XS / Q2_0"},
            // the Coder IQ1_M pack's other pairs (appended: the default timing set takes pairs 0, 1, 4, 3 by index)
            {Type::IQ2_S, Type::IQ4_NL, "IQ2_S / IQ4_NL"},   {Type::IQ3_XXS, Type::Q2_0, "IQ3_XXS / Q2_0"},
            {Type::IQ3_S, Type::Q2_0, "IQ3_S / Q2_0"},       {Type::IQ4_XS, Type::IQ4_NL, "IQ4_XS / IQ4_NL"},
            // the canonical Q2_0 pack (gate/up and down Q2_0; CUDA)
            {Type::Q2_0, Type::Q2_0, "Q2_0 / Q2_0"},
        };
        const char* only = nullptr;   // --only=NAME: the pairs whose name contains NAME
        for (int i = 1; i < argc; ++i)
            if (std::strncmp(argv[i], "--only=", 7) == 0) only = argv[i] + 7;
        bool timing = true, ref = true;   // --no-timing, --no-ref: skip a part
        bool edge = false;                // --edge: the tails and tile boundaries (a handful of tokens, one token, 130 / 517 / 640) for every pair
        std::vector<int> chunks = {2048, 3584, 8192};   // --chunks=A,B: the timing part's chunk sizes
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], "--no-timing") == 0) timing = false;
            if (std::strcmp(argv[i], "--no-ref") == 0) ref = false;
            if (std::strcmp(argv[i], "--edge") == 0) edge = true;
            if (std::strncmp(argv[i], "--blob-shift=", 13) == 0) g_blob_shift = std::atoi(argv[i] + 13);
            if (std::strncmp(argv[i], "--host-blobs=", 13) == 0) g_host_blobs = std::atoi(argv[i] + 13);
            if (std::strcmp(argv[i], "--expect-fallback") == 0) g_expect_fallback = 1;
            if (std::strcmp(argv[i], "--expect-no-fallback") == 0) g_expect_fallback = -1;
            if (std::strncmp(argv[i], "--chunks=", 9) == 0) {
                chunks.clear();
                for (const char* c = argv[i] + 9; *c;) {
                    chunks.push_back(std::atoi(c));
                    while (*c && *c != ',') ++c;
                    if (*c == ',') ++c;
                }
            }
        }
        int pairs_run = 0;   // (the pairs whose kernels this device has; --turing insists on at least one)
        cudaStream_t s = nullptr;
        ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");
        bool bits = false;
        for (int i = 1; i < argc; ++i)
            if (std::strcmp(argv[i], "--bits-staged") == 0) bits = true;
        if (bits) {   // see bits_staged: tails (1, 33, 130, 517 tokens), a tile boundary and a real chunk
            if (!only) throw std::runtime_error("--bits-staged needs --only=NAME");
            std::vector<Pair> sel;
            for (const Pair& p : pairs) {
                if (std::string(p.name).find(only) == std::string::npos) continue;
                if (!fused::native_supported((int) p.gu, (int) p.d)) throw std::runtime_error(std::string(p.name) + ": not covered by the native kernels");
                sel.push_back(p);
            }
            if (sel.empty()) throw std::runtime_error("--bits-staged: no pair matches --only");
            bits_staged(sel, {1, 33, 130, 517, 640, 2048}, 64, s);
            ck(cudaStreamDestroy(s), "destroy");
            std::printf("prefill fused MoE (native formats) staged-vs-unstaged bit identity passed\n");
            return 0;
        }
        for (const Pair& p : pairs) {
            if (only && std::string(p.name).find(only) == std::string::npos) continue;
            if (!fused::native_supported((int) p.gu, (int) p.d)) {
                // the Q2_0 / Q2_0 pair is the Turing opt-in's (STRATA_PF_FUSED_SM75=1; the only pair set up there) or, on sm_80+,
                // STRATA_PF_FUSED_Q2N=1's: skip what this device does not take (--only=NAME still insists)
                const bool turing_pair = p.gu == Type::Q2_0 && p.d == Type::Q2_0;
                int major = 0;
                (void)cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0);
                major = strata::cc_major_of(major);   // (STRATA_EMULATE_CC=75 on a bigger card: the pairs Turing has no kernels for are skipped as on the real card)
                if ((major < 8 || turing_pair) && (!only || turing_only)) { std::printf("%s: not set up on this device (skipped)\n", p.name); continue; }
                throw std::runtime_error(std::string(p.name) + ": not covered by the native kernels");
            }
            ++pairs_run;
            if (ref) reference_part(p, s);
            if (ref && edge) {
                reference_part(p, s, 33, 16, 5);
                reference_part(p, s, 1, 16, -1);
                reference_part(p, s, 130, 32, 77);
                reference_part(p, s, 517, 32, 300);
                if (edge) reference_part(p, s, 640, 16, 300);   // five 64-row tiles an expert: the paired-tile (128-row) kernels
            }
        }
        if (turing_only && pairs_run == 0) throw std::runtime_error("--turing: no pair has kernels on this device (the Turing set was not set up)");
        if (timing) {
            // the IQ2_XS pack's layers (34 of 48 IQ2_S / Q2_0, 11 IQ2_XXS / Q2_0), the IQ3_S pack's most common, IQ3_XXS's
            for (const Pair& p : only ? pairs : std::vector<Pair>{pairs[0], pairs[1], pairs[4], pairs[3]}) {
                if (only && std::string(p.name).find(only) == std::string::npos) continue;
                if (!fused::native_supported((int) p.gu, (int) p.d)) continue;   // (Turing: the Q2_0 pair and the i-quant pairs the Turing set takes)
                for (int T : chunks) timing_part(p, T, s);
            }
        }
        ck(cudaStreamDestroy(s), "destroy");
        std::printf("prefill fused MoE (native formats) parity passed\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "prefill fused MoE (native formats) parity failed: %s\n", e.what());
        return 1;
    }
}
