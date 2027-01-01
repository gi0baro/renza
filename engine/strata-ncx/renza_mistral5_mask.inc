#include "nc_gguf.hpp"

#include <charconv>

namespace {

struct Mask {
    std::vector<float*> direction;  // by layer, at length 1; null where the file has none
    std::vector<float> strength;
};
Mask g_mask;

constexpr int mask_threads = 256;

// One block per residual stream of a token: h -= strength (h . v) v.
__global__ void mask_project(float* streams, const float* direction, float strength) {
    __shared__ float partial[mask_threads];
    float* h = streams + (size_t)blockIdx.x * H;
    float sum = 0;
    for (int i = threadIdx.x; i < H; i += mask_threads) sum += h[i] * direction[i];
    partial[threadIdx.x] = sum;
    __syncthreads();
    for (int half = mask_threads / 2; half > 0; half /= 2) {
        if (threadIdx.x < half) partial[threadIdx.x] += partial[threadIdx.x + half];
        __syncthreads();
    }
    const float along = strength * partial[0];
    for (int i = threadIdx.x; i < H; i += mask_threads) h[i] -= along * direction[i];
}

// Needs the layer's last write to the streams already queued on e.st.
void mask_layer(Engine& e, int layer, int tokens) {
    if (g_mask.direction.empty() || !g_mask.direction[layer]) return;
    mask_project<<<tokens * R, mask_threads, 0, e.st>>>(e.d_streams, g_mask.direction[layer], g_mask.strength[layer]);
}

// A llama.cpp control vector: F32 tensors direction.N, N the layer. As in the engine the mask was made on
// (sergqwer/strata-nvfp4), a direction acts at length 1 and its stored length is the strength.
bool load_mask(Engine& e, const std::string& path, std::string& why) {
    strata::nemochonk::NcGgufDir file;
    if (!file.open(path, why)) return false;
    g_mask.direction.assign(e.L.size(), nullptr);
    g_mask.strength.assign(e.L.size(), 0.f);
    constexpr std::string_view prefix = "direction.";
    std::vector<float> values;
    for (const auto& [name, tensor] : file.tensors()) {
        size_t layer = 0;
        const char* end = name.data() + name.size();
        const char* digits = name.rfind(prefix, 0) == 0 ? name.data() + prefix.size() : end;
        const auto number = std::from_chars(digits, end, layer);
        if (number.ec != std::errc{} || number.ptr != end || layer >= e.L.size()) {
            why = "mask " + path + ": " + name + " is not the direction of a layer";
            return false;
        }
        if (!file.read_tensor_f32(name, values, why)) return false;
        if (values.size() != (size_t)H) {
            why = "mask " + path + ": " + name + " is not " + std::to_string(H) + " wide";
            return false;
        }
        double length = 0;
        for (float value : values) length += (double)value * value;
        length = std::sqrt(length);
        for (float& value : values) value = (float)(value / length);
        g_mask.direction[layer] = e.dalloc<float>(H);
        CK(cudaMemcpy(g_mask.direction[layer], values.data(), H * sizeof(float), cudaMemcpyHostToDevice));
        g_mask.strength[layer] = (float)length;
    }
    std::fprintf(stderr, "[ncx] mask: %zu directions from %s\n", file.tensors().size(), path.c_str());
    return true;
}

} // namespace
