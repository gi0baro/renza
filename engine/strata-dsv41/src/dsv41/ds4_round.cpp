// Copyright (c) 2026 Peasant Smith and the Project Maya contributors (MIT; https://github.com/mw00/project-maya, v1.1.17).
// Ported into Strata (third_party/project-maya/NOTICE.md, LICENSE); changes are in the git history of this file.
#include "ds4_round.hpp"

#include "ds4_experts_rule.hpp"
#include "ds4_launch.h"   // ds4_dbg
#include "ds4_options.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace strata::ds4 {

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// The drafts' cut on the product of their confidences (DeepInfer's cumulative rule): a draft is verified while the chance
// that it and every draft before it are kept stays at least this - a long window whose later drafts are likely lost is
// not verified whole.  STRATA_DS4_DSPARK_CUM=F, a request's dspark_cum key; 0: off, only the floor on each draft's own
// confidence (dspark_conf).  0.5 is the default on gfx1200 / gfx1201 (RDNA4: R9700, RX 9000) only: measured on 4x R9700, DeepSeek 2.25 bpw,
// six 128-token decodes an arm in one load - 71.7 -> 76.9 tok/s (medians), the same ids.  Project Maya ran 0.5 on a Radeon 8065S (Strix Halo,
// gfx1151: +6.5% decode, the same tokens), but that is a single datapoint on a box the 0.2.7 defaults have not been tested on, so
// Strix keeps 0 until it is; the CUDA measurements in 0.2.7 had it flat, so CUDA keeps 0.  STRATA_DS4_DSPARK_CUM overrides everywhere.
float dspark_cum_default(const strata::ds4::Model& m) {
    static const char* const e = std::getenv("STRATA_DS4_DSPARK_CUM");
    return strata::ds4::dspark_cum_value(e != nullptr, e != nullptr ? (float) std::atof(e) : 0.0f, m.gpus_are_gfx12(),
                                         strata::ds4::defaults_026());
}

namespace {

static std::FILE* g_round_log = nullptr;
static std::string g_round_tag;
static std::vector<float> g_round_conf;
static int g_round_nd = 0;

struct RoundTimes {   // DS4_ROUND_TIMES: where a decode round's time goes (ms, summed), printed at exit
    double draft = 0, verify = 0, step = 0;
    unsigned long long draft_d = 0, verify_d = 0, step_d = 0;
    long rounds = 0, spec_rounds = 0, steps = 0;
    ~RoundTimes() {
        if (ds4_dbg("DS4_ROUND_TIMES") && rounds > 0)
            std::fprintf(stderr, "rounds: %ld (%ld speculative, %ld plain steps): draft %.1f ms (%.2f a round), verify %.1f ms (%.2f), plain step %.1f ms (%.2f)\n",
                         rounds, spec_rounds, steps, draft, spec_rounds ? draft / (double) spec_rounds : 0.0, verify, spec_rounds ? verify / (double) spec_rounds : 0.0,
                         step, steps ? step / (double) steps : 0.0);
        if (ds4_dbg("DS4_ROUND_TIMES") && rounds > 0)
            std::fprintf(stderr, "dispatches a round: draft %.0f, verify %.0f, plain step %.0f\n", spec_rounds ? (double) draft_d / (double) spec_rounds : 0.0, spec_rounds ? (double) verify_d / (double) spec_rounds : 0.0, steps ? (double) step_d / (double) steps : 0.0);
    }
} g_rt;
static void tl_gate(bool open) {
}
static unsigned long long rt_seq() {
    return 0;
}
static double rt_now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

size_t draft_prefix(std::span<const int> drafts, std::span<const int> eog) {
    // renza.h: an end-of-generation token can only be the last, unfed token.
    return (size_t) (std::ranges::find_first_of(drafts, eog) - drafts.begin());
}

}  // namespace

RoundState::RoundState(const Model& m, const ServeOptions& serve) : spec_depth(serve.spec_depth) {
    suffix.enabled = serve.suffix_enabled;
    if (!serve.suffix_cli_set) {
        if (const char* ev = std::getenv("DS4_SUFFIX")) suffix.enabled = std::atoi(ev) != 0;
        else suffix.enabled = m.is_tight_vram();
    }
    if (m.is_tight_vram() && m.draft_block() > 0 && std::getenv("DS4_NO_DSPARK_BACKOFF") == nullptr) {
        dspark_adapt.active = true;
    }
}

// One round of decoding after `tok` (the token at pos(), not fed yet): with the drafter, its drafts while their
// confidence holds (at most `room` - 1 of them), verified together; else a plain step.  `out` gets the tokens that follow
// tok (the accepted drafts, then the trunk's next), the last of them the next round's tok.
bool round(strata::ds4::Model& m, int tok, int room, std::span<const int> eog, bool spec, float conf_min, float temperature,
           float top_p, int top_k, float min_p, unsigned long long seed, unsigned long long& counter,
           std::vector<int>& out, int& offered, int& accepted, std::string& err, RoundState& state, float cum_min) {
    auto& [g_suffix, g_dspark_adapt, g_spec_depth] = state;
    out.clear();
    offered = accepted = 0;
    const bool try_dspark = spec && room > 1 && m.draft_block() > 0 && g_dspark_adapt.should_draft();
    if (try_dspark) {
        std::vector<int> drafts;
        std::vector<float> conf;
        ++g_rt.rounds;
        static const bool tl_init = (tl_gate(false), true);
        (void) tl_init;
        tl_gate(true);
        const double rt0 = rt_now();
        const unsigned long long rs0 = rt_seq();
        if (!m.draft(tok, drafts, conf, err, temperature, top_p, top_k, min_p, seed, counter)) return false;
        g_rt.draft += rt_now() - rt0;
        tl_gate(false);
        g_rt.draft_d += rt_seq() - rs0;
        g_round_conf = conf;
        g_round_nd = (int) drafts.size();
        drafts.resize(draft_prefix(drafts, eog));
        int keep = 0;
        if (cum_min < 0) cum_min = dspark_cum_default(m);
        float cum = 1.0f;
        while (keep < (int) drafts.size() && keep < room - 1 && keep < g_spec_depth && conf[(size_t) keep] >= conf_min &&
               (cum *= conf[(size_t) keep]) >= cum_min)
            ++keep;
        if (keep > 0) {
            drafts.resize((size_t) keep);
            int acc = 0, next = -1;
            const double rt1 = rt_now();
            const unsigned long long rs1 = rt_seq();
            if (!m.verify(tok, drafts, temperature, top_p, top_k, min_p, seed, counter, acc, next, err)) return false;
            g_rt.verify += rt_now() - rt1;
            g_rt.verify_d += rt_seq() - rs1;
            ++g_rt.spec_rounds;
            if (g_round_log != nullptr) {   // DS4_ROUND_LOG: tag, drafts offered, accepted, the confidences
                std::fprintf(g_round_log, "%s\t%d\t%d", g_round_tag.c_str(), keep, acc);
                for (int i = 0; i < keep; ++i) std::fprintf(g_round_log, "\t%.4f", g_round_conf[(size_t) i]);
                std::fprintf(g_round_log, "\n");
            }
            counter += (unsigned long long) acc + 1;
            for (int i = 0; i < acc; ++i) out.push_back(drafts[(size_t) i]);
            out.push_back(next);
            g_dspark_adapt.on_spec(rt_now() - rt0, acc + 1);
            offered = keep;
            accepted = acc;
            return true;
        }
    }
    // Zero-VRAM Suffix Lookahead fallback (100% lossless bit-exact via Model::verify, greedy, 0 bytes VRAM)
    if (spec && temperature <= 0.0f && room > 2 && g_suffix.enabled) {
        std::vector<int> sdrafts;
        if (g_suffix.propose(m.tokens(), tok, room, sdrafts)) sdrafts.resize(draft_prefix(sdrafts, eog));
        if (!sdrafts.empty()) {
            int acc = 0, next = -1;
            const double rt1 = rt_now();
            if (!m.verify(tok, sdrafts, temperature, top_p, top_k, min_p, seed, counter, acc, next, err)) return false;
            g_rt.verify += rt_now() - rt1;
            ++g_rt.spec_rounds;
            ++g_rt.rounds;
            g_suffix.record((int) sdrafts.size(), acc);
            counter += (unsigned long long) acc + 1;
            for (int i = 0; i < acc; ++i) out.push_back(sdrafts[(size_t) i]);
            out.push_back(next);
            offered = (int) sdrafts.size();
            accepted = acc;
            return true;
        }
    }
    const double rt2 = rt_now();
    const unsigned long long rs2 = rt_seq();
    if (!m.step(tok, true, err)) return false;
    out.push_back(m.sample(temperature, top_p, top_k, min_p, seed, counter++));
    const double step_dt = rt_now() - rt2;
    if (!try_dspark) g_dspark_adapt.on_plain(step_dt);
    else g_dspark_adapt.on_spec(step_dt + 20.0, 1);
    g_rt.step += step_dt;
    g_rt.step_d += rt_seq() - rs2;
    ++g_rt.steps;
    return true;
}

}  // namespace strata::ds4
