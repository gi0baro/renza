#include "nc_gguf.hpp"
#include "renza_mistral5_mtp.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>

namespace {
using namespace ncx;
using namespace strata::nemochonk;

[[noreturn]] void fail(const std::string& msg) {
    std::fprintf(stderr, "%s\n", msg.c_str());
    std::exit(1);
}

constexpr int count = 512, layers = 40, moe = 28;
constexpr uint32_t codes = 4096 * 768 / 2, side = codes + 4096 * 768 / 32;

void check_read(const Pack& pack, const Expert& x) {
    std::vector<uint8_t> slab(x.bytes);
    if (!pack.pread_expert(x, slab.data())) fail("expert read failed");
    for (int w = 0; w < 2; ++w) {
        const auto* src = pack.map + (w ? x.w2_file_off : x.off);
        const auto* dst = slab.data() + w * side;
        for (size_t b = 0; b < side / 17; ++b) {
            if (src[b * 17] != dst[codes + b]) fail("expert scale mismatch");
            for (int i = 0; i < 32; ++i) {
                int a = src[b * 17 + 1 + i % 16] >> (4 * (i / 16));
                int d = dst[b * 16 + i / 2] >> (4 * (i % 2));
                if ((a & 15) != (d & 15)) fail("expert nibble mismatch");
            }
        }
    }
}

void check_fusion(const uint8_t* src) {
    constexpr int width = 3072, stride = width / 32 * 34;
    float original[2 * width], decoded[width];
    for (int half = 0; half < 2; ++half) {
        const auto split = mistral5::mtp_half(src, width, half);
        if (split.size() != width * stride) fail("wrong MTP half size");
        for (int r = 0; r < width; ++r) {
            if (!nc_dq::dequant_row_f32(NcQuantType::Q8_0, src + r * 2 * stride, original, 2 * width) ||
                !nc_dq::dequant_row_f32(NcQuantType::Q8_0, split.data() + r * stride, decoded, width) ||
                std::memcmp(decoded, original + half * width, sizeof decoded))
                fail("MTP fusion mismatch at row " + std::to_string(r));
        }
    }
    std::puts("MTP Q8_0: embedding and hidden halves match scalar decode of all 3072 rows");
}

void check(const Pack& pack, const NcGgufDir& file) {
    if (!pack.is_gguf || !pack.is_mistral5 || pack.iq_experts()) fail("wrong container or expert dispatch");
    if (pack.layer_ids.size() != layers || pack.moe_ids.size() != moe || pack.n_experts != count ||
        pack.experts.size() != moe * count || pack.sec_len[4] != uint64_t(moe) * count * 2 * side)
        fail("wrong layer or expert table size");

    std::set<std::string> unused;
    for (const auto& entry : file.tensors()) unused.insert(entry.first);
    std::string prefix, block;
    size_t looked_up = 0;
    auto source = [&](const std::string& suffix) -> const GgufTensorInfo& {
        const auto name = block + suffix;
        const auto* t = file.find(name);
        if (!t || !unused.erase(name)) fail("missing or already used source: " + name);
        return *t;
    };
    auto lookup = [&](const std::string& suffix, int code, int rows, int cols = 0) {
        const auto name = prefix + suffix;
        const Tensor* t = pack.find(name);
        if (!t) fail("missing " + name);
        ++looked_up;
        std::printf("%s %s [%lld", name.c_str(), t->fmt.c_str(), (long long)t->shape.at(0));
        if (t->shape.size() > 1) std::printf(",%lld", (long long)t->cols());
        std::puts("]");
        std::vector<int64_t> shape{rows};
        if (cols) shape.push_back(cols);
        if (t->code != code || t->shape != shape || t->fwht || t->bytes != matrix_bytes(code, rows, cols ? cols : 1))
            fail("wrong shape, codec or size: " + name);
        return pack.ptr(*t);
    };
    auto alias = [&](const char* suffix, const char* raw, int rows, int cols = 0, int code = C_Q8_0) {
        const auto* data = lookup(suffix, cols ? code : C_F32, rows, cols);
        const auto& t = source(raw);
        const auto dims = cols ? std::vector<int64_t>{cols, rows} : std::vector<int64_t>{rows};
        if (data != pack.map + t.file_offset || t.dims != dims || t.gguf_type != (cols && code == C_Q8_0 ? 8u : 0u))
            fail("wrong alias: " + prefix + suffix);
        return data;
    };
    auto attention = [&] {
        alias("attention.wq.weight", "attn_q.weight", 4096, 3072);
        alias("attention.wk.weight", "attn_k.weight", 256, 3072);
        alias("attention.wv.weight", "attn_v.weight", 256, 3072);
        alias("attention.wo.weight", "attn_output.weight", 3072, 4096);
    };
    auto moe_weights = [&] {
        alias("shortcut_moe_pre_norm.weight", "moe_sc_norm.weight", 3072);
        alias("gate.weight", "ffn_gate_inp.weight", 512, 3072, C_F32);
        alias("router_biases", "ffn_exp_probs_b", 512);
        alias("routed_expert_down_proj.weight", "moe_down_proj.weight", 768, 3072);
        alias("routed_expert_up_proj.weight", "moe_up_proj.weight", 3072, 768);
        alias("routed_expert_norm.weight", "moe_up_norm.weight", 768);
        alias("shared_experts.w1.weight", "ffn_up_shexp.weight", 4096, 3072);
        alias("shared_experts.w2.weight", "ffn_down_shexp.weight", 3072, 4096);
    };
    auto check_experts = [&](const Pack& directory, int slot, int layer) {
        const auto& up = source("ffn_up_exps.weight");
        const auto& down = source("ffn_down_exps.weight");
        if (directory.moe_ids.at(slot) != layer || up.gguf_type != 39 || down.gguf_type != 39 ||
            up.dims != std::vector<int64_t>{768, 4096, count} || down.dims != std::vector<int64_t>{4096, 768, count})
            fail("wrong routed stacks at " + block);
        for (int e = 0; e < count; ++e) {
            const auto& x = directory.expert(slot, e);
            if (x.lid != unsigned(layer) || x.c1 != C_MXFP4 || x.c2 != C_MXFP4 || x.flags || x.p_hit != 1.f / count ||
                x.off != up.file_offset + e * side || x.w2_file_off != down.file_offset + e * side ||
                x.w1_raw_bytes != side || x.w2_raw_bytes != side || x.w2off != side || x.bytes != 2 * side ||
                x.off + side > pack.size || x.w2_file_off + side > pack.size)
                fail("wrong expert: " + block + std::to_string(e));
        }
    };
    auto wide = [&](const std::string& suffix, const std::string& raw) {
        const auto* src = reinterpret_cast<const float*>(pack.map + source(raw).file_offset);
        const auto* dst = reinterpret_cast<const float*>(lookup(suffix, C_F32, 3));
        for (int i = 0; i < 3; ++i) {
            const double s = 1. / (1. + std::exp(-double(src[i])));
            const double expected = raw.ends_with("_retain.weight") ? .9 + .1 * s
                                  : raw.ends_with("_write.weight") ? 2 * s : s;
            if (!(std::abs(dst[i] - expected) < 2e-7)) fail("wide coefficient mismatch: " + prefix + suffix);
        }
    };
    auto connection = [&](const std::string& stem, const std::string& raw) {
        wide(stem + "_connection.reader.read_logit", raw + "_read.weight");
        wide(stem + "_connection.writer.write_logit", raw + "_write.weight");
        wide(stem + "_connection.writer.discount.retention_logit", raw + "_retain.weight");
    };
    alias("tok_embeddings.weight", "token_embd.weight", 262144, 3072);
    alias("output.weight", "output.weight", 262144, 3072);
    alias("norm.weight", "output_norm.weight", 3072);
    wide("wide_residual_readout.read_logit", "output_wide_read.weight");

    // Independent layer schedule from the two GGUF directories, not the pattern walker.
    const std::set<int> dense{0, 1, 38, 39}, single{2, 6, 11, 16, 21, 26, 31, 35};
    const std::set<int> dsa{3, 7, 12, 17, 22, 27, 32, 36};
    int slot = 0;
    for (int l = 0; l < layers; ++l) {
        if (pack.layer_ids[l] != l) fail("wrong logical layer order");
        const int b = l + (l < 2 ? l : l == 39 ? 3 : 2);
        block = "blk." + std::to_string(b) + ".";
        prefix = "layers." + std::to_string(l) + ".";
        alias("attention_norm.weight", "attn_norm.weight", 3072);
        connection("attention", "attn");
        if (pack.find(prefix + "attention.w_gdp_in.weight")) fail("unexpected fused GDP projection");
        if (dsa.contains(l)) {
            attention();
            alias("attention.indexer.q_input_norm.weight", "idx_q_norm.weight", 3072);
            alias("attention.indexer.q_input_norm.bias", "idx_q_norm.bias", 3072);
            alias("attention.indexer.wq_b.weight", "idx_wq_b.weight", 512, 3072);
            alias("attention.indexer.wk.weight", "idx_wk.weight", 128, 3072);
            alias("attention.indexer.k_norm.weight", "idx_k_norm.weight", 128);
            alias("attention.indexer.k_norm.bias", "idx_k_norm.bias", 128);
            alias("attention.indexer.weights_proj.weight", "idx_weights.weight", 4, 3072);
        } else {
            alias("attention.wq.weight", "gdp_q.weight", 3072, 3072);
            alias("attention.wk.weight", "gdp_k.weight", 9216, 3072);
            alias("attention.wv.weight", "gdp_v.weight", 4608, 3072);
            alias("attention.wgate.weight", "gdp_gate.weight", 1536, 3072);
            alias("attention.wdecay.weight", "gdp_decay.weight", 24, 3072);
            alias("attention.wbeta.weight", "gdp_beta.weight", 72, 3072);
            alias("attention.wo.weight", "gdp_out.weight", 3072, 1536);
            alias("attention.decay.A_log", "gdp_a_log.weight", 24);
            alias("attention.decay.dt_bias", "gdp_dt_bias.weight", 24);
            alias("attention.o_norm.weight", "gdp_o_norm.weight", 1536);
            const auto* conv = lookup("attention.w_conv1d.weight", C_F32, 16896, 4);
            for (auto [key, rows] : {std::pair{"gdp_q_conv.weight", 3072}, {"gdp_k_conv.weight", 9216}, {"gdp_v_conv.weight", 4608}}) {
                const auto& t = source(key);
                if (t.nbytes != rows * 4 * sizeof(float) || std::memcmp(conv, pack.map + t.file_offset, t.nbytes))
                    fail("convolution mismatch: " + block + key);
                conv += t.nbytes;
            }
        }
        if (single.contains(l)) continue;
        if (dense.contains(l)) block = "blk." + std::to_string(b + 1) + ".";
        alias("ffn_norm.weight", "ffn_norm.weight", 3072);
        connection("ffn", "ffn");
        if (dense.contains(l)) {
            alias("ffn.ffn.w1.weight", "ffn_up.weight", 12288, 3072);
            alias("ffn.ffn.w2.weight", "ffn_down.weight", 3072, 12288);
            continue;
        }
        wide("shortcut_moe_reader.read_logit", "moe_sc_read.weight");
        moe_weights();
        check_experts(pack, slot++, l);
    }
    check_read(pack, pack.experts.front());
    check_read(pack, pack.experts.back());
    if (unused.size() != 27) fail("expected only the 27 MTP tensors after the trunk");
    prefix.clear();
    block = "mtp.";
    alias("mtp_norm_e.weight", "enorm.weight", 3072);
    alias("mtp_norm_h.weight", "hnorm.weight", 3072);
    check_fusion(alias("mtp_linear.weight", "eh_proj.weight", 3072, 6144));
    alias("mtp_norm.weight", "shared_head_norm.weight", 3072);
    prefix = "mtp_layers.0.";
    alias("attention_norm.weight", "attn_norm.weight", 3072);
    attention();
    alias("ffn_norm.weight", "ffn_norm.weight", 3072);
    moe_weights();
    auto stack = [&](const char* suffix, int rows, int cols) -> const Tensor& {
        const auto* t = pack.find(prefix + suffix);
        if (!t || t->code != C_MXFP4 || t->fmt != "MXFP4" || t->shape != std::vector<int64_t>{count, rows, cols} ||
            t->fwht || t->synth_idx >= 0 || t->bytes != count * side) fail("wrong stack " + prefix + suffix);
        ++looked_up;
        std::printf("%s %s [%d,%d,%d]\n", t->name.c_str(), t->fmt.c_str(), count, rows, cols);
        return *t;
    };
    Pack draft;
    const auto& up = stack("ffn_up_exps.weight", 4096, 768);
    const auto& down = stack("ffn_down_exps.weight", 768, 4096);
    mistral5::bind_mtp_experts(draft, up, down);
    if (draft.experts.size() != count || draft.n_experts != count || draft.sec_len[4] != count * 2 * side)
        fail("wrong MTP directory size");
    check_experts(draft, 0, 0);
    check_read(pack, draft.experts.back());
    if (slot != moe || looked_up != pack.tensors.size()) fail("unexpected internal directory size");
    const std::set<std::string> indexer{
        "mtp.idx_q_norm.weight", "mtp.idx_q_norm.bias", "mtp.idx_wq_b.weight", "mtp.idx_wk.weight",
        "mtp.idx_k_norm.weight", "mtp.idx_k_norm.bias", "mtp.idx_weights.weight"};
    if (unused != indexer) fail("unexpected unused tensors");
    std::puts("MTP: 512 uniform-prior experts, expert 511 reordered and checked; 20 consumed, 7 indexer tensors unused");
    for (const auto& name : unused) std::printf("unused: %s\n", name.c_str());
    std::printf("%zu internal tensors, %zu synthesized; %d x %d experts (first and last read); %zu of %zu consumed, %zu unused\n",
                looked_up, pack.synth_bufs.size(), slot, count, file.tensors().size() - unused.size(), file.tensors().size(), unused.size());
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 2) fail("usage: renza-ncx-check MODEL.gguf");
    ncx::Pack pack;
    strata::nemochonk::NcGgufDir file;
    std::string err;
    if (!pack.open(argv[1], err) || !file.open(argv[1], err)) fail(err);
    check(pack, file);
}
