// Copyright (c) 2026 Peasant Smith and the Project Maya contributors (MIT; https://github.com/mw00/project-maya, v1.1.17).
// Ported into Strata (third_party/project-maya/NOTICE.md, LICENSE); changes are in the git history of this file.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace strata::ds4 {

class Model;
struct ServeOptions;

// Zero-VRAM Suffix / N-gram Lookahead (100% lossless bit-exact via Model::verify, 0 bytes VRAM, ~2 us lookup).
// Matches recent exact suffixes (len 4..6) in token history and proposes up to max_drafts following tokens.
// Includes adaptive backoff when acceptance is low so it never slows non-repetitive text.
struct SuffixDrafter {
    bool enabled = false;
    int max_drafts = 4;
    long long rounds = 0, offered = 0, accepted = 0;
    int win_off = 0, win_acc = 0, win_rounds = 0;
    int backoff_left = 0;

    bool propose(const std::vector<int32_t>& hist, int tok, int room, std::vector<int>& out) {
        out.clear();
        if (!enabled || room <= 2) return false;
        if (backoff_left > 0) {
            --backoff_left;
            return false;
        }
        const int n = (int) hist.size();
        if (n < 8) return false;
        const int lim_back = std::max(0, n - 4096);
        const int cap = std::min(max_drafts, room - 1);
        for (int L = 10; L >= 6; --L) {
            if (n < L + 1) continue;
            for (int pos = n - 3; pos >= lim_back + L - 1; --pos) {
                if (hist[(size_t) pos] != tok) continue;
                bool ok = true;
                for (int k = 1; k < L; ++k) {
                    if (hist[(size_t) (pos - k)] != hist[(size_t) (n - k)]) { ok = false; break; }
                }
                if (ok) {
                    const int avail = std::min(cap, n - 1 - pos);
                    if (avail >= 2) {
                        for (int j = 0; j < avail; ++j) out.push_back(hist[(size_t) (pos + 1 + j)]);
                        return true;
                    }
                }
            }
        }
        return false;
    }

    void record(int off, int acc) {
        ++rounds;
        offered += off;
        accepted += acc;
        win_off += off;
        win_acc += acc;
        ++win_rounds;
        if (win_rounds >= 4) {
            if (win_off > 0 && (double) win_acc / (double) win_off < 0.65) backoff_left = 32;
            win_off = win_acc = win_rounds = 0;
        }
    }
};

// Adaptive backoff for DSpark on tight-VRAM cards (<=16 GiB): compares rolling ms/tok of speculative rounds
// vs plain steps and backs off temporarily when drafting loses on the current workload.
struct DsparkAdaptive {
    bool active = false;
    double plain_ms_tok = 0.0;
    double spec_ms = 0.0;
    int spec_toks = 0;
    int spec_rounds = 0;
    int plain_probe = 0;
    int backoff_left = 0;

    bool should_draft() {
        if (!active) return true;
        if (plain_probe > 0) { --plain_probe; return false; }
        if (backoff_left > 0) { --backoff_left; return false; }
        return true;
    }
    void on_plain(double ms) {
        if (!active) return;
        plain_ms_tok = (plain_ms_tok <= 0.0) ? ms : (0.75 * plain_ms_tok + 0.25 * ms);
    }
    void on_spec(double ms, int toks) {
        if (!active) return;
        spec_ms += ms;
        spec_toks += std::max(1, toks);
        ++spec_rounds;
        if (spec_rounds >= 8) {
            const double sp_ms_tok = spec_ms / (double) std::max(1, spec_toks);
            if (plain_ms_tok <= 0.0) {
                plain_probe = 3;
            } else if (sp_ms_tok > plain_ms_tok * 1.05) {
                backoff_left = 24;
                plain_probe = 2;
            }
            spec_ms = 0.0;
            spec_toks = 0;
            spec_rounds = 0;
        }
    }
};

struct RoundState {
    SuffixDrafter suffix;
    DsparkAdaptive dspark_adapt;
    int spec_depth;

    RoundState(const Model& m, const ServeOptions& serve);
};

double now_ms();
float dspark_cum_default(const Model& m);
bool round(strata::ds4::Model& m, int tok, int room, std::span<const int> eog, bool spec, float conf_min, float temperature,
           float top_p, int top_k, float min_p, unsigned long long seed, unsigned long long& counter,
           std::vector<int>& out, int& offered, int& accepted, std::string& err, RoundState& state, float cum_min = -1.0f);

// After a fatal GPU error (an illegal memory access, a launch failure, a hardware exception) the device context is gone: every later
// CUDA / HIP call of this process fails, so an engine that keeps serving only turns each request into an error until someone restarts
// it (#4350, an unattended agent loop is dead).  The engine says so on stdout and exits; the server starts it again on the next
// request, like any engine death, and fails only the request in flight with a 503 (retryable).
inline bool gpu_fatal_text(const std::string& e) {
    static const char* const k[] = {"illegal memory access", "unspecified launch failure", "hardware exception", "illegal instruction",
                                    "misaligned address", "device-side assert", "uncorrectable ECC", "launch timed out",
                                    "launch failure", "device lost", "ERROR_DEVICE_LOST"};
    for (const char* w : k)
        if (e.find(w) != std::string::npos) return true;
    return false;
}

}  // namespace strata::ds4
