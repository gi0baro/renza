#include "renza_mistral5_pack.hpp"
#include "renza_mistral5_mtp.hpp"
#include "nc_gguf.hpp"

#include <cmath>
#include <cstring>
#include <utility>

namespace ncx::mistral5 {

constexpr float max_forget = 0.1f;
constexpr auto vocab_key = "tokenizer.ggml.tokens";

// open_gguf validates and skips the encoded values. Keep views until we know the
// architecture; GGUF doesn't require the architecture key to come first.
void Geometry::record(const std::string& key, uint32_t type, const uint8_t* data) {
    if (key.starts_with("mistral5.") || key == vocab_key) fields[key] = {type, data};
}

template<class T>
static T scalar(const uint8_t* data) {
    T value;
    std::memcpy(&value, data, sizeof value);
    return value;
}

bool Geometry::check(std::string& err) const {
    auto mismatch = [&](const std::string& key) {
        err = "gguf is not mistral5 Nano: missing or incompatible " + key;
        return false;
    };
    static constexpr std::pair<const char*, std::string_view> strings[] = {
        {"mistral5.variant", "nano"}, {"mistral5.hybrid_layer_pattern", pattern},
        {"mistral5.router_bias_space", "score"}
    };
    for (auto [key, expected] : strings) {
        auto it = fields.find(key);
        if (it == fields.end() || it->second.type != 8) return mismatch(key);
        const auto* p = it->second.data;
        if (scalar<uint64_t>(p) != expected.size() || std::memcmp(p + 8, expected.data(), expected.size()))
            return mismatch(key);
    }
    static constexpr std::pair<const char*, uint32_t> dimensions[] = {
        {"block_count", 44}, {"embedding_length", 3072}, {"feed_forward_length", 12288},
        {"attention.head_count", 16}, {"attention.head_count_kv", 1},
        {"attention.key_length", 256}, {"attention.value_length", 256}, {"wide_residual.count", 3},
        {"gdp.qk_head_count", 24}, {"gdp.v_head_count", 24}, {"gdp.qk_head_dim", 128},
        {"gdp.v_head_dim", 64}, {"gdp.conv_kernel", 4}, {"gdp.num_householder", 3},
        {"expert_count", experts}, {"expert_used_count", 10}, {"expert_shared_count", 1},
        {"expert_latent_dim", latent}, {"expert_feed_forward_length", hidden},
        {"dsa.head_count", 4}, {"dsa.head_dim", 128}, {"dsa.top_k", 2048}
    };
    for (auto [suffix, expected] : dimensions) {
        const auto key = std::string("mistral5.") + suffix;
        auto it = fields.find(key);
        if (it == fields.end() || it->second.type != 4 || scalar<uint32_t>(it->second.data) != expected)
            return mismatch(key);
    }
    static constexpr std::pair<const char*, float> constants[] = {
        {"attention.layer_norm_rms_epsilon", 1e-5f}, {"wide_residual.max_forget", max_forget},
        {"gdp.decay_lower_bound", 0.f}, // disabled in ds4; ncx passes -1e30 to the recurrence
        {"expert_weight_scale", 3.16f}, {"squared_relu_tanh_clamp_scale", 16.f}
    };
    for (auto [suffix, expected] : constants) {
        const auto key = std::string("mistral5.") + suffix;
        auto it = fields.find(key);
        if (it == fields.end() || it->second.type != 6 || scalar<float>(it->second.data) != expected)
            return mismatch(key);
    }
    auto tokens = fields.find(vocab_key);
    if (tokens == fields.end() || tokens->second.type != 9 || scalar<uint64_t>(tokens->second.data + 4) != 262144)
        return mismatch(vocab_key);
    return true;
}

static float sigmoid(float x) {
    const float e = std::exp(-std::abs(x));
    return (x >= 0 ? 1.f : e) / (1.f + e);
}

std::vector<uint8_t> coefficients(const uint8_t* src, Wide kind) {
    float values[3];
    std::memcpy(values, src, sizeof values);
    for (float& x : values) {
        switch (kind) {
            case Wide::Read: x = sigmoid(x); break;
            case Wide::Write: x = 2.f * sigmoid(x); break;
            case Wide::Retain: x = 1.f - max_forget * sigmoid(-x); break;
        }
    }
    std::vector<uint8_t> result(sizeof values);
    std::memcpy(result.data(), values, sizeof values);
    return result;
}

void add_experts(Pack& pack, int layer, int up_code, uint64_t up, int down_code, uint64_t down) {
    pack.moe_ids.push_back(layer);
    Expert x;
    x.lid = layer;
    x.c1 = up_code;
    x.c2 = down_code;
    x.w1_raw_bytes = matrix_bytes(up_code, hidden, latent);
    x.w2_raw_bytes = matrix_bytes(down_code, latent, hidden);
    x.w2off = x.w1_raw_bytes; // both sides already 64-byte aligned
    x.bytes = x.w2off + x.w2_raw_bytes;
    x.p_hit = 1.f / experts;
    for (uint64_t e = 0; e < experts; ++e) {
        x.off = up + e * x.w1_raw_bytes;
        x.w2_file_off = down + e * x.w2_raw_bytes;
        pack.experts.push_back(x);
        pack.sec_len[4] += x.bytes;
    }
}

void bind_mtp_experts(Pack& draft, const Tensor& up, const Tensor& down) {
    draft.n_experts = experts;
    add_experts(draft, 0, up.code, up.off, down.code, down.off);
}

bool read_expert(const Pack& pack, const Expert& x, void* dst) {
    using strata::nemochonk::nc_dq::convert_mxfp4_blk_to_ocp;
    // One staging matrix per reader, never shared by parallel prefetch jobs.
    thread_local std::vector<uint8_t> raw(x.w1_raw_bytes);
    constexpr size_t codes = hidden * latent / 2;
    auto* out = static_cast<uint8_t*>(dst);
    if (!pack.pread_all(raw.data(), x.off, x.w1_raw_bytes)) return false;
    convert_mxfp4_blk_to_ocp(raw.data(), out, out + codes, hidden, latent);
    out += x.w2off;
    if (!pack.pread_all(raw.data(), x.w2_file_off, x.w2_raw_bytes)) return false;
    convert_mxfp4_blk_to_ocp(raw.data(), out, out + codes, latent, hidden);
    return true;
}

} // namespace ncx::mistral5
