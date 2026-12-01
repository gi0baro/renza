#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "maya/spec/draft_policy.hpp"
#include "maya/spec/suffix_drafter.hpp"

namespace maya::ds4 {

class Model;

// Prompt lookup beside DSpark (the suffix drafter: the tokens that followed an earlier repeat of the context - code
// edits, quoted text, a list that comes back): a round whose lookup proposal starts with DSpark's first draft verifies
// the lookup's tokens instead where the draft policy (maya/spec/draft_policy.hpp) expects more committed tokens a
// millisecond from them - from this PC's round times by window size and the lookup drafts' acceptance, both measured
// as it decodes - so a lookup window may run past DSpark's block, up to verify_max().  Only which drafts are verified
// changes: verify() keeps a draft the drafter did not draw with probability p(d) (q a point at it), so every token is
// still the model's own draw.  With DS4_DSPARK_SAMPLE=1 (drawn drafts) a round with a lookup proposal takes the
// drafter's argmax as without it, so the choice hangs on no draw; the rounds without one draw their drafts.
// A round with no drafter window (--dspark none or off, or DSpark resting after drafts below its confidence) weighs
// the lookup's drafts against a plain step the same way.  --suffix-draft N: the shortest match it proposes from (3; 0:
// off).  A proposal the policy trusts (DraftPolicy::trust: a long match whose windows measured hold) is verified alone,
// DSpark's draft not made that round (verify() seeds the drafter with the kept tokens as after any window, so the next
// drafted round is current); such a round's time counts with the draft's measured time added, so the policy keeps
// comparing rounds that drafted.  MAYA_DS4_LOOKUP_TRUST=0: every round drafts first (a request's lookup_trust=0|1 key
// over it)
struct Lookup {
    maya::spec::SuffixDrafter sfx;
    maya::spec::DraftPolicy policy;   // (over the engine's life: the round times are this PC's)
    std::vector<int32_t> buf;
    long long windows = 0, offered = 0, accepted = 0;   // the lookup's own rounds and drafts
    long long trusted = 0;                               // ... of them verified alone (no draft made)
    double draft_ms = 0.0;                               // a draft()'s time (EMA)
    int t_mtp = 1;                                       // the last drafted window's tokens (trust's comparison)
    int trust_req = -1;                                  // the request's lookup_trust key (-1: MAYA_DS4_LOOKUP_TRUST)
    Lookup(int min_match, int max_t, size_t cap) : sfx(min_match, 64, cap), policy(max_t), buf((size_t) max_t) {}
    void start(const std::vector<int32_t>& ctx) {   // a request's history: what the state has consumed
        sfx.reset();
        sfx.append(ctx.data(), ctx.size());
    }
};

// DS4_DRAFT_COST=1 (MAYA_DS4_DRAFT_COST): DSpark's window by what a verified row costs on this PC, in place of the
// fixed cut on the product of the confidences (MAYA_DS4_DSPARK_CUM) - the cost-aware window of
// maya/spec/draft_policy.hpp.  Under the floor on each draft's own confidence (dspark_conf), a request alone verifies
// the drafts that commit the most tokens a millisecond at the measured round time of its window's rows; with
// --parallel the windows of a step are planned together at the measured time of a step of that many requests by its
// rows in all, so a request's extra rows are charged for the time they add to the others' tokens too, and a request
// whose drafts are likelier to hold may take more than an even share of the 16 rows.  Every draft is still verified:
// the same tokens, only the speed moves.  A request's own dspark_cum key keeps the fixed cut for it.  Off by default
// (opt-in until measured on GPUs: a choice made from timings)
struct DraftCost {
    maya::spec::DraftPolicy alone;                 // a request alone (and the drafter's acceptance table for all)
    std::vector<maya::spec::DraftPolicy> shared;   // --parallel: steps of n requests at [n - 2], by their rows in all
    explicit DraftCost(int max_t) : alone(max_t), shared(7, maya::spec::DraftPolicy(max_t)) {}
    std::string text() const {   // (the log's line: the measured round times by rows, ms (rounds))
        std::string s = "alone " + alone.cost_text();
        for (size_t i = 0; i < shared.size(); ++i)
            if (!shared[i].cost_text().empty()) s += "; " + std::to_string(i + 2) + " at once " + shared[i].cost_text();
        return s;
    }
};

double now_ms();
const char* ds4_env(const char* name);
bool round(maya::ds4::Model& m, int tok, int room, std::span<const int> eog, bool spec, float conf_min, float temperature,
           float top_p, int top_k, float min_p, unsigned long long seed, unsigned long long& counter,
           std::vector<int>& out, int& offered, int& accepted, std::string& err, float cum_min = -1.0f,
           Lookup* lk = nullptr, DraftCost* dc = nullptr);

}  // namespace maya::ds4
