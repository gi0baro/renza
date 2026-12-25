#include "renza_mistral5_mtp.hpp"

namespace {

// Call before Engine::load, with device 0 current and the final VRAM cap.
[[maybe_unused]] void reserve_mistral5_mtp(Engine& e) {
    size_t free_bytes, total_bytes;
    ncx_mem_info(&free_bytes, &total_bytes);
    constexpr double gib = 1073741824.0;
    const double budget = e.vram_cap_gib > 0 ? std::min(e.vram_cap_gib, total_bytes / gib) : total_bytes / gib;
    const int resident = default_mtp_hot_experts(budget);
    const size_t pair = 2 * ncx::matrix_bytes(ncx::C_MXFP4, IDIM, LAT);
    // Dense weights, proxy, scratch and the largest ring total <137 MiB, plus staging and allocation slack.
    constexpr size_t fixed = 160ull << 20;
    e.mtp_gib_plan = (fixed + resident * pair) / gib;
    e.want_hist = true;
}

bool bind_mistral5_mtp(Engine& e) {
    auto& m = e.mtp;
    // Only the descriptor table lives in m.pack; both stacks are read through the trunk's file.
    ncx::mistral5::bind_mtp_experts(m.pack, *e.need("mtp_layers.0.ffn_up_exps.weight"),
                                   *e.need("mtp_layers.0.ffn_down_exps.weight"));
    const auto* fusion = e.need("mtp_linear.weight");
    if (fusion->code != ncx::C_Q8_0 || fusion->numel() != H * 2 * H) {
        std::fprintf(stderr, "mistral5: expected Q8_0 mtp_linear.weight [%d,%d]\n", H, 2 * H);
        return false;
    }
    auto upload = [&](QLin& w, int half) {
        const auto data = ncx::mistral5::mtp_half(e.pack.ptr(*fusion), H, half);
        w.N = w.K = H;
        w.code = fusion->code;
        w.raw = e.dalloc<uint8_t>(data.size(), &e.bytes_trunk);
        CK(cudaMemcpy(w.raw, data.data(), data.size(), cudaMemcpyHostToDevice));
    };
    upload(m.lin_e, 0);
    upload(m.lin_h, 1);
    return true;
}

// Empty path selects the embedded block, never a second owner of the GGUF mapping.
[[maybe_unused]] bool load_mistral5_mtp(Engine& e) {
    const bool loaded = e.load_dmtp({});
    if (e.d_stage) {
        CK(cudaFree(e.d_stage));
        e.d_stage = nullptr;
        e.stage_cap = 0;
    }
    return loaded;
}

} // namespace
