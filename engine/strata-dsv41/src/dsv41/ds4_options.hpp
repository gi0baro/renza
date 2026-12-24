// Copyright (c) 2026 Peasant Smith and the Project Maya contributors (MIT; https://github.com/mw00/project-maya, v1.1.17).
// Ported into Strata (third_party/project-maya/NOTICE.md, LICENSE); changes are in the git history of this file.
#pragma once

#include "ds4_model.hpp"

namespace strata::ds4 {

struct ServeOptions {
    bool spec = true;
    int spec_depth = 64;   // --dspark-depth: at most this many drafts a round
    std::string eos = "1";
    bool suffix_enabled = false;
    bool suffix_cli_set = false;
    bool vision_resident = false, vision_lazy_asked = false;   // (--vision-lazy: the default now, still accepted)
};

enum class OptionResult { unrecognized, parsed, error };

void setup_process();
std::vector<int> parse_ids(const std::string& s);
OptionResult parse_option(int argc, const char* const* argv, int& i, Options& o, ServeOptions& serve, std::string& err);
void finish_options(Options& o, const ServeOptions& serve, bool serve_mode = true);

// argv starts at the first flag, with no program name.
std::string parse_options(int argc, const char* const* argv, Options& o, ServeOptions& serve);

}  // namespace strata::ds4
