#include "ds4_round.hpp"

#include "ds4_model.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>

namespace maya::ds4 {

namespace {

// The drafts' cut on the product of their confidences (DeepInfer's cumulative rule, GLM's spec_cum): a draft is
// verified while the chance that it and every draft before it are kept stays at least this - a long window whose later
// drafts are likely lost is not verified whole.  MAYA_DS4_DSPARK_CUM=F, a request's dspark_cum
// key; 0: off, only the floor on each draft's own confidence (dspark_conf).  0.5 by default: a Radeon 8065S, Maya-S,
// greedy over code / chat / a list, two runs: decode 12.04 -> 12.82 tok/s (+6.5%), the same tokens
float dspark_cum_default() {
    static const float v = [] {
        const char* e = std::getenv("MAYA_DS4_DSPARK_CUM");
        return e != nullptr ? (float) std::atof(e) : 0.5f;
    }();
    return v;
}

int draft_prefix(std::span<const int> drafts, std::span<const int> eog) {
    // renza.h: the state must never hold a token past the end of the answer.
    return (int) (std::ranges::find_first_of(drafts, eog) - drafts.begin());
}

int lookup_prefix(Lookup& lk, int max_k, std::span<const int> eog) {
    const int k = lk.sfx.propose(max_k, lk.buf.data());
    return draft_prefix({lk.buf.data(), (size_t) k}, eog);
}

}  // namespace

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// a DS4_ setting as MAYA_DS4_* sets it, else the DS4_* name itself (the model's ds4_env)
const char* ds4_env(const char* name) {
    const char* v = std::getenv((std::string("MAYA_") + name).c_str());
    return v != nullptr ? v : std::getenv(name);
}

// One round of decoding after `tok` (the token at pos(), not fed yet): with the drafter, its drafts while their
// confidence holds (at most `room` - 1 of them) - or the lookup's (lk, above) - verified together; else a plain step.
// `out` gets the tokens that follow tok (the accepted drafts, then the trunk's next), the last of them the next round's
// tok.  dc (DS4_DRAFT_COST, above): how many of the drafts by their cost
bool round(maya::ds4::Model& m, int tok, int room, std::span<const int> eog, bool spec, float conf_min, float temperature,
           float top_p, int top_k, float min_p, unsigned long long seed, unsigned long long& counter,
           std::vector<int>& out, int& offered, int& accepted, std::string& err, float cum_min,
           Lookup* lk, DraftCost* dc) {
    out.clear();
    offered = accepted = 0;
    const double t0 = now_ms();
    int match = 0;
    const bool drafter = spec && room > 1 && m.draft_block() > 0;
    if (drafter) {
        std::vector<int> drafts;
        std::vector<float> conf;
        // (the lookup's proposal first: with one, the drafter makes its first row even past the cut - the lazy head
        //  would skip it at a cut first draft, leaving none to weigh the lookup against; past it, the lazy cut)
        const int k = lk != nullptr ? lookup_prefix(*lk, std::min(room, m.verify_max()) - 1, eog) : 0;
        // a trusted lookup (Lookup, above): its window verified alone, no draft this round
        static const bool trust_on = [] {
            const char* e = ds4_env("DS4_LOOKUP_TRUST");
            return e == nullptr || std::atoi(e) != 0;
        }();
        const bool trust = k > 0 && (lk->trust_req < 0 ? trust_on : lk->trust_req != 0);
        if (trust && lk->draft_ms > 0.0 && lk->policy.trust(lk->t_mtp, k, lk->sfx.last_match())) {
            match = lk->sfx.last_match();
            const int t = lk->policy.choose(lk->t_mtp, k, match).t;
            const std::vector<int> lw(lk->buf.begin(), lk->buf.begin() + (t - 1));
            int acc = 0, next = -1;
            if (!m.verify(tok, lw, temperature, top_p, top_k, min_p, seed, counter, acc, next, err)) return false;
            counter += (unsigned long long) acc + 1;
            for (int i = 0; i < acc; ++i) out.push_back(lw[(size_t) i]);
            out.push_back(next);
            offered = t - 1;
            accepted = acc;
            const double ms = now_ms() - t0 + lk->draft_ms;   // (as a round that drafted: the policy's costs stay alike)
            if (dc != nullptr) dc->alone.observe_cost(t, ms);
            lk->policy.observe(true, t, acc, match, ms);
            ++lk->windows;
            ++lk->trusted;
            lk->offered += t - 1;
            lk->accepted += acc;
            return true;
        }
        // the round's cut for the lazy drafter: the drafts-cost window keeps the drafts under the floor alone (no
        // running product), the plain cut the product too
        const bool dc_win = dc != nullptr && cum_min < 0;
        if (!dc_win && cum_min < 0) cum_min = dspark_cum_default();
        const int max_n = dc_win ? std::min(room - 1, maya::spec::DraftPolicy::kMaxT - 1) : room - 1;
        const double td = now_ms();
        if (!m.draft(tok, drafts, conf, err, temperature, top_p, top_k, min_p, seed, counter, max_n, conf_min,
                     dc_win ? 0.0f : cum_min, k > 0 ? 1 : 0))
            return false;
        if (lk != nullptr) lk->draft_ms = lk->draft_ms > 0.0 ? 0.9 * lk->draft_ms + 0.1 * (now_ms() - td) : now_ms() - td;
        drafts.resize((size_t) draft_prefix(drafts, eog));
        int keep = 0;
        if (dc != nullptr) dc->alone.set_context(m.pos());
        if (dc != nullptr && cum_min < 0) {   // (the drafts under the floor; of those, the window that pays best)
            int n = 0;
            while (n < (int) drafts.size() && n < room - 1 && n < maya::spec::DraftPolicy::kMaxT - 1 &&
                   conf[(size_t) n] >= conf_min)
                ++n;
            double q[maya::spec::DraftPolicy::kMaxT];
            dc->alone.chain(conf.data(), n, q);
            keep = dc->alone.window(q, n, room) - 1;
        } else {
            if (cum_min < 0) cum_min = dspark_cum_default();
            float cum = 1.0f;
            while (keep < (int) drafts.size() && keep < room - 1 && conf[(size_t) keep] >= conf_min &&
                   (cum *= conf[(size_t) keep]) >= cum_min)
                ++keep;
        }
        bool from_lk = false;
        if (lk != nullptr) lk->t_mtp = keep + 1;
        if (lk != nullptr && !drafts.empty() && !m.drafts_sampled()) {
            match = lk->sfx.last_match();
            if (k > 0 && lk->buf[0] == drafts[0]) {
                const maya::spec::DraftPolicy::Pick pk = lk->policy.choose(keep + 1, k, match);
                if (pk.lookup) {
                    keep = pk.t - 1;
                    drafts.assign(lk->buf.begin(), lk->buf.begin() + keep);
                    from_lk = true;
                }
            }
        }
        if (keep > 0) {
            drafts.resize((size_t) keep);
            int acc = 0, next = -1;
            if (!m.verify(tok, drafts, temperature, top_p, top_k, min_p, seed, counter, acc, next, err)) return false;
            counter += (unsigned long long) acc + 1;
            for (int i = 0; i < acc; ++i) out.push_back(drafts[(size_t) i]);
            out.push_back(next);
            offered = keep;
            accepted = acc;
            if (dc != nullptr) {   // (the round's time by its rows, the lookup's windows too; DSpark's drafts' verdicts)
                dc->alone.observe_cost(keep + 1, now_ms() - t0);
                if (!from_lk) dc->alone.observe_drafts(conf.data(), keep, acc);
            }
            if (lk != nullptr) {
                lk->policy.observe(from_lk, keep + 1, acc, match, now_ms() - t0);
                if (from_lk) {
                    ++lk->windows;
                    lk->offered += keep;
                    lk->accepted += acc;
                }
            }
            return true;
        }
    }
    // no drafter this round (DSpark not loaded or off, or resting after a round of drafts below its confidence): the
    // lookup's drafts alone, where the policy expects more committed tokens a millisecond from them than from a plain
    // step - each a point to verify(), as beside DSpark
    if (lk != nullptr && !drafter && room > 1) {
        const int k = lookup_prefix(*lk, std::min(room, m.verify_max()) - 1, eog);
        match = lk->sfx.last_match();
        maya::spec::DraftPolicy::Pick pk;
        if (k > 0) pk = lk->policy.choose(1, k, match);
        if (pk.lookup && pk.t > 1) {
            const std::vector<int> drafts(lk->buf.begin(), lk->buf.begin() + (pk.t - 1));
            int acc = 0, next = -1;
            if (!m.verify(tok, drafts, temperature, top_p, top_k, min_p, seed, counter, acc, next, err)) return false;
            counter += (unsigned long long) acc + 1;
            for (int i = 0; i < acc; ++i) out.push_back(drafts[(size_t) i]);
            out.push_back(next);
            offered = (int) drafts.size();
            accepted = acc;
            lk->policy.observe(true, pk.t, acc, match, now_ms() - t0);
            ++lk->windows;
            lk->offered += offered;
            lk->accepted += acc;
            return true;
        }
    }
    if (!m.step(tok, true, err)) return false;
    out.push_back(m.sample(temperature, top_p, top_k, min_p, seed, counter++));
    if (lk != nullptr) lk->policy.observe(false, 1, 0, match, now_ms() - t0);
    if (dc != nullptr && drafter) dc->alone.observe_cost(1, now_ms() - t0);   // (drafted, none verified)
    return true;
}

}  // namespace maya::ds4
