#include "maya/kernels/exl3.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <type_traits>
#include <utility>

namespace maya::kernels::exl3::legacy {   // exl3_legacy.cu: v1.1.8's decode kernels
bool prepare(cudaStream_t s);
}  // namespace maya::kernels::exl3::legacy
#define EXL3_LEGACY(call) \
    if (use_legacy()) return legacy::call

namespace maya::kernels::exl3 {
namespace {

void launch_check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "exl3 %s: %s\n", what, cudaGetErrorString(e));
    }
}

__global__ void rows_f16_kernel(const float* __restrict__ x, int ldx, const int* __restrict__ idx, int ncols,
                                uint16_t* __restrict__ out) {
    const int r = blockIdx.y;
    const float* src = x + (size_t) (idx != nullptr ? idx[r] : r) * ldx;
    uint16_t* dst = out + (size_t) r * ncols;
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < ncols; c += gridDim.x * blockDim.x)
        dst[c] = __half_as_ushort(__float2half_rn(src[c]));
}
// ---------------------------------------------------------------- per-stream scratch
constexpr size_t kPartFloats = (size_t) 2 << 20;   // split partials: 8 MB
constexpr size_t kCounters = 16384;
constexpr size_t kHFloats = (size_t) 8 * 8192;     // the experts' h
constexpr size_t kUFloats = (size_t) 128 * 4096;   // the experts' up values: a window's 16 tokens x 8, n_ff <= 4096
struct Scratch {
    float* part = nullptr;
    unsigned* cnt = nullptr;
    float* h = nullptr;
    float* u = nullptr;
};
std::mutex g_mu;
std::map<std::pair<int, cudaStream_t>, Scratch> g_scratch;

Scratch* scratch(cudaStream_t s) {
    int dev = 0;
    cudaGetDevice(&dev);
    // (the last stream this thread used: an engine thread per device launches without the lock)
    thread_local int t_dev = -1;
    thread_local cudaStream_t t_s = nullptr;
    thread_local Scratch* t_sc = nullptr;
    if (t_sc != nullptr && t_dev == dev && t_s == s) return t_sc;
    std::lock_guard<std::mutex> lk(g_mu);
    auto it = g_scratch.find({dev, s});
    if (it != g_scratch.end()) {
        t_dev = dev, t_s = s, t_sc = &it->second;
        return &it->second;
    }
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cs) == cudaSuccess && cs != cudaStreamCaptureStatusNone) {
        std::fprintf(stderr, "exl3: scratch for a stream first seen inside a graph capture (call exl3::prepare)\n");
        return nullptr;
    }
    Scratch sc;
    if (cudaMalloc(&sc.part, kPartFloats * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&sc.cnt, kCounters * sizeof(unsigned)) != cudaSuccess ||
        cudaMalloc(&sc.h, kHFloats * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&sc.u, kUFloats * sizeof(float)) != cudaSuccess ||
        cudaMemsetAsync(sc.cnt, 0, kCounters * sizeof(unsigned), s) != cudaSuccess) {
        std::fprintf(stderr, "exl3: scratch did not allocate\n");
        return nullptr;
    }
    cudaStreamSynchronize(s);
    return &(g_scratch[{dev, s}] = sc);
}

// A device's decode kernels: 1 v1.1.8's (exl3_legacy.cu), 2 this file's, 3 v1.1.8's with the weights decoded in F32
// (legacy_f32).  NVIDIA before sm_80 takes v1.1.8's, where this file's tiles run on the CUDA cores and were slower;
// MAYA_GLM_EXL3_DECODE=legacy | new | legacy-f32 picks one on every GPU (A/B), MAYA_GLM_EXL3_DECODE<n> on CUDA<n>
// alone (its ordinal as this process sees it), over the first: a Pascal expert helper on legacy-f32 beside an RTX 20
// trunk on legacy.  Neither set: the engine's default for the device (prefer_legacy_f32), else by its architecture.
// legacy-f32 on sm_6x only: its kernels are built for Pascal alone (exl3_legacy.cu's EXL3_F32_KERNEL), so sm_70 and
// newer take v1.1.8's FP16 decode for it, the same bits.  The token path and the verify windows take the same family
// on a device, so a window stays bit for bit its token path.  Asked once per device.
// a decode-kernel name (MAYA_GLM_EXL3_DECODE's values) -> its number; 0 for none of them (unset, empty, other)
int decode_choice(const char* v) {
    return v == nullptr                         ? 0
           : std::strcmp(v, "legacy") == 0     ? 1
           : std::strcmp(v, "new") == 0        ? 2
           : std::strcmp(v, "legacy-f32") == 0 ? 3
                                               : 0;
}
// an explicit choice for CUDA<dev>: MAYA_GLM_EXL3_DECODE<dev>, else MAYA_GLM_EXL3_DECODE (0: none)
int decode_env(int dev) {
    const int c = decode_choice(std::getenv(("MAYA_EXL3_DECODE" + std::to_string(dev)).c_str()));
    return c != 0 ? c : decode_choice(std::getenv("MAYA_EXL3_DECODE"));
}
std::atomic<int> g_decode_cache[64];     // a device's kernels once asked (0: not asked)

int decode_kernels_of(int dev) {
    if (dev < 0 || dev >= 64) return 2;
    int c = g_decode_cache[dev].load(std::memory_order_acquire);
    if (c == 0) {
        int major = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        c = decode_env(dev);
        if (c == 0) c = major < 8 ? 1 : 2;
        const bool f32_off = c == 3 && major >= 7;   // (legacy-f32's kernels: sm_6x's only)
        if (f32_off) c = 1;
        int first = 0;   // (two threads asking at once: the first answer stands, printed once)
        if (!g_decode_cache[dev].compare_exchange_strong(first, c, std::memory_order_acq_rel)) return first;
    }
    return c;
}
// the current device's
int decode_kernels() {
    int dev = 0;
    cudaGetDevice(&dev);
    return decode_kernels_of(dev);
}
// Whether the current device decodes with v1.1.8's kernels (FP16 or F32 decode)
bool use_legacy() {
    const int c = decode_kernels();
    return c == 1 || c == 3;
}

}  // namespace

bool prepare(cudaStream_t s) {
    EXL3_LEGACY(prepare(s));
    return scratch(s) != nullptr;
}

void rows_f16(const float* x, int ldx, const int* idx, int nrows, int ncols, uint16_t* out, cudaStream_t s) {
    if (nrows <= 0) return;
    rows_f16_kernel<<<dim3((unsigned) std::min(8, (ncols + 255) / 256), (unsigned) nrows), 256, 0, s>>>(x, ldx, idx,
                                                                                                         ncols, out);
    launch_check("rows_f16");
}
}  // namespace maya::kernels::exl3
