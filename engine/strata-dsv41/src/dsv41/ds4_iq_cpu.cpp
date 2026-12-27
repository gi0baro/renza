// Strata cleanroom CPU low-bit expert dispatcher for strata-dsv41 (zero ggml-cpu dependency).
// Delegates all GGUF block types (Q1_0, IQ1_S/M, IQ2_XXS/XS/S, IQ3_XXS/S, IQ4_NL/XS, Q2_K..Q6_K)
// to ds4_gg_cpu.cpp (Strata's own cleanroom quant layer + cleanroom Q1_0 CPU kernels).
#include "ds4_gguf_cpu.hpp"

namespace strata::ds4::gguf {

bool iq_cpu_fmt(int tg, int td, int n_embd, int n_ff, IqCpu& f, std::string& err) {
    if (gg_cpu_type(tg) && gg_cpu_type(td)) return gg_cpu_fmt(tg, td, n_embd, n_ff, f, err);
    err = "unsupported low-bit CPU expert type";
    return false;
}

void iq_cpu_quant(int act, const float* x, int k, void* dst) {
    gg_cpu_quant(act, x, k, dst);
}

void iq_cpu_gate_up(const IqCpu& f, const uint8_t* gate, const uint8_t* up, const void* const* act, int nt,
                    float* const* ff, int r0, int r1, float limit) {
    gg_cpu_gate_up(f, gate, up, act, nt, ff, r0, r1, limit);
}

void iq_cpu_down(const IqCpu& f, const uint8_t* down, const void* const* hq, int nt, float* const* out, int r0, int r1) {
    gg_cpu_down(f, down, hq, nt, out, r0, r1);
}

void iq_cpu_iq1s_rows(bool) {}

}  // namespace strata::ds4::gguf
