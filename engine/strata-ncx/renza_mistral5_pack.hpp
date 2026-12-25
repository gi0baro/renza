#pragma once

#include "ncx_pack.hpp"

#include <cstdio>
#include <string_view>
#include <utility>

namespace ncx::mistral5 {

inline constexpr std::string_view pattern =
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
inline constexpr int latent = 768, hidden = 4096, experts = 512;

struct Geometry {
    struct Value { uint32_t type; const uint8_t* data; };
    std::unordered_map<std::string, Value> fields;
    void record(const std::string& key, uint32_t type, const uint8_t* data);
    bool check(std::string& err) const;
};

inline bool is_mxfp4_stack(std::string_view name, uint32_t type) {
    return type == 39 && name.ends_with("_exps.weight");
}

bool read_expert(const Pack& pack, const Expert& x, void* dst);
void add_experts(Pack& pack, int layer, int up_code, uint64_t up, int down_code, uint64_t down);

enum class Wide { Read, Write, Retain };
std::vector<uint8_t> coefficients(const uint8_t* src, Wide kind);

// Reuse open_gguf's local RawT directory and its two Tensor constructors.
template<class Find, class Alias, class Synth>
bool bind(Pack& pack, Find find_raw, Alias add_alias, Synth add_synth, std::string& err) {
    std::string src, dst;
    auto alias = [&](const char* from, const char* to) {
        add_alias(dst + to, find_raw(src + from));
    };
    auto wide = [&](const std::string& from, const std::string& to, Wide kind) {
        const auto* t = find_raw(src + from);
        if (!t || t->code != C_F32 || t->bytes != 3 * sizeof(float)) {
            err = "bad wide residual tensor " + src + from;
            return false;
        }
        add_synth(dst + to, C_F32, {3}, coefficients(pack.map + t->off, kind));
        return true;
    };
    auto connection = [&](const std::string& from, const std::string& to) {
        return wide(from + "_read.weight", to + "_connection.reader.read_logit", Wide::Read)
            && wide(from + "_write.weight", to + "_connection.writer.write_logit", Wide::Write)
            && wide(from + "_retain.weight", to + "_connection.writer.discount.retention_logit", Wide::Retain);
    };

    auto attention = [&] {
        alias("attn_q.weight", "attention.wq.weight");
        alias("attn_k.weight", "attention.wk.weight");
        alias("attn_v.weight", "attention.wv.weight");
        alias("attn_output.weight", "attention.wo.weight");
    };
    auto moe = [&] {
        alias("moe_sc_norm.weight", "shortcut_moe_pre_norm.weight");
        alias("ffn_gate_inp.weight", "gate.weight");
        alias("ffn_exp_probs_b", "router_biases");
        alias("moe_down_proj.weight", "routed_expert_down_proj.weight");
        alias("moe_up_norm.weight", "routed_expert_norm.weight");
        alias("moe_up_proj.weight", "routed_expert_up_proj.weight");
        alias("ffn_up_shexp.weight", "shared_experts.w1.weight");
        alias("ffn_down_shexp.weight", "shared_experts.w2.weight");
    };

    alias("token_embd.weight", "tok_embeddings.weight");
    alias("output.weight", "output.weight");
    alias("output_norm.weight", "norm.weight");
    if (!wide("output_wide_read.weight", "wide_residual_readout.read_logit", Wide::Read)) return false;

    pack.n_experts = experts;
    pack.sec_len[4] = 0;
    int block = 0;
    for (size_t pos = 0; pos < pattern.size();) {
        const int layer = static_cast<int>(pack.layer_ids.size());
        pack.layer_ids.push_back(layer);
        dst = "layers." + std::to_string(layer) + ".";
        src = "blk." + std::to_string(block++) + ".";
        alias("attn_norm.weight", "attention_norm.weight");
        if (!connection("attn", "attention")) return false;
        if (pattern[pos++] == 'M') {
            // ds4 already stores [head, step, lane] rows and the raw log of A.
            alias("gdp_q.weight", "attention.wq.weight");
            alias("gdp_k.weight", "attention.wk.weight");
            alias("gdp_v.weight", "attention.wv.weight");
            alias("gdp_gate.weight", "attention.wgate.weight");
            alias("gdp_decay.weight", "attention.wdecay.weight");
            alias("gdp_beta.weight", "attention.wbeta.weight");
            alias("gdp_out.weight", "attention.wo.weight");
            alias("gdp_a_log.weight", "attention.decay.A_log");
            alias("gdp_dt_bias.weight", "attention.decay.dt_bias");
            alias("gdp_o_norm.weight", "attention.o_norm.weight");
            constexpr int taps = 4, channels = 3072 + 9216 + 4608;
            std::vector<uint8_t> conv;
            conv.reserve(channels * taps * sizeof(float));
            for (const char* name : {"gdp_q_conv.weight", "gdp_k_conv.weight", "gdp_v_conv.weight"}) {
                const auto* t = find_raw(src + name);
                if (!t || t->code != C_F32) { err = "bad convolution " + src + name; return false; }
                const auto* first = pack.map + t->off;
                conv.insert(conv.end(), first, first + t->bytes);
            }
            if (conv.size() != channels * taps * sizeof(float)) { err = "bad convolution size in " + src; return false; }
            add_synth(dst + "attention.w_conv1d.weight", C_F32, {channels, taps}, std::move(conv));
        } else {
            attention();
            alias("idx_q_norm.weight", "attention.indexer.q_input_norm.weight");
            alias("idx_q_norm.bias", "attention.indexer.q_input_norm.bias");
            alias("idx_wq_b.weight", "attention.indexer.wq_b.weight");
            alias("idx_wk.weight", "attention.indexer.wk.weight");
            alias("idx_k_norm.weight", "attention.indexer.k_norm.weight");
            alias("idx_k_norm.bias", "attention.indexer.k_norm.bias");
            alias("idx_weights.weight", "attention.indexer.weights_proj.weight");
        }

        // Only dense FFNs have their own ds4 block; MoE shares the mixer's ID.
        if (pattern[pos] != '-' && pattern[pos] != 'E') continue;
        const bool dense = pattern[pos++] == '-';
        if (dense) src = "blk." + std::to_string(block++) + ".";
        alias("ffn_norm.weight", "ffn_norm.weight");
        if (!connection("ffn", "ffn")) return false;
        if (dense) {
            alias("ffn_up.weight", "ffn.ffn.w1.weight");
            alias("ffn_down.weight", "ffn.ffn.w2.weight");
            continue;
        }
        if (!wide("moe_sc_read.weight", "shortcut_moe_reader.read_logit", Wide::Read)) return false;
        moe();
        const auto* up = find_raw(src + "ffn_up_exps.weight");
        const auto* down = find_raw(src + "ffn_down_exps.weight");
        if (!up || !down) { err = "missing expert stack in " + src; return false; }
        add_experts(pack, layer, up->code, up->off, down->code, down->off);
    }
    src = "mtp.";
    dst.clear();
    alias("enorm.weight", "mtp_norm_e.weight");
    alias("hnorm.weight", "mtp_norm_h.weight");
    alias("eh_proj.weight", "mtp_linear.weight");
    alias("shared_head_norm.weight", "mtp_norm.weight");
    dst = "mtp_layers.0.";
    alias("attn_norm.weight", "attention_norm.weight");
    attention();
    alias("ffn_norm.weight", "ffn_norm.weight");
    moe();
    // Delay the MTP directory until requested. add_alias drops the expert dimension.
    for (const char* name : {"ffn_up_exps.weight", "ffn_down_exps.weight"}) {
        if (const auto* stack = find_raw(src + name)) {
            add_alias(dst + name, stack);
            Tensor& t = pack.tensors.back();
            t.shape.assign(stack->dims.rbegin(), stack->dims.rend());
            if (t.code == C_MXFP4) t.fmt = "MXFP4";
        }
    }
    std::fprintf(stderr, "[ncx] mistral5 Nano: %zu blocks (%zu MoE x %d experts = %.2f GiB packed experts)\n",
                 pack.layer_ids.size(), pack.moe_ids.size(), pack.n_experts, pack.sec_len[4] / 1073741824.0);
    return true;
}

} // namespace ncx::mistral5
