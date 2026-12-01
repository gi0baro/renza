#pragma once

#include "ds4_model.hpp"

namespace maya::ds4 {

struct ServeOptions {
    int suffix_draft = 3;
    bool spec = true;
    bool dspark_on_asked = false;   // (--dspark on given: a pack without drafter blocks is then told)
};

enum class OptionResult { unrecognized, parsed, error };

void setup_process();
std::vector<int> parse_ids(const std::string& s);
OptionResult parse_option(int argc, const char* const* argv, int& i, Options& o, ServeOptions& serve, std::string& err);
void finish_options(Options& o, const ServeOptions& serve);

// argv starts at the first flag, with no program name.
std::string parse_options(int argc, const char* const* argv, Options& o, ServeOptions& serve);

}  // namespace maya::ds4
