// Copyright (c) 2026 Peasant Smith and the Project Maya contributors (MIT; https://github.com/mw00/project-maya, v1.1.17).
// Ported into Strata (third_party/project-maya/NOTICE.md, LICENSE); changes are in the git history of this file.
#include "ds4_options.hpp"

#include "ds4_os.hpp"
#include "strata/platform/io_priority.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

#ifndef DS4_BUILD_ID
#define DS4_BUILD_ID "unknown"
#endif

namespace strata::ds4 {

void setup_process() {
    strata::ds4::os::fine_timer();
    strata::platform::restore_normal_io_priority();   // #4733
}

std::vector<int> parse_ids(const std::string& s) {
    std::vector<int> v;
    const char* p = s.c_str();
    while (*p) {
        char* e = nullptr;
        const long x = std::strtol(p, &e, 10);
        if (e == p) break;
        v.push_back((int) x);
        p = e;
        while (*p == ',' || *p == ' ') ++p;
    }
    return v;
}

OptionResult parse_option(int argc, const char* const* argv, int& i, Options& o, ServeOptions& serve, std::string& err) {
    const std::string a = argv[i];
    err.clear();
    auto val = [&](auto assign) -> OptionResult {
        if (i + 1 >= argc) {
            err = a + " needs a value";
            return OptionResult::error;
        }
        assign(argv[++i]);
        return err.empty() ? OptionResult::parsed : OptionResult::error;
    };
    if (a == "--pack") return val([&](const char* v) { o.pack = v; });
    if (a == "--model") return val([&](const char* v) { o.model = v; });
    if (a == "--engram") return val([&](const char* v) { o.engram = v; });
    if (a == "--engram-meta") return val([&](const char* v) { o.engram_meta = v; });
    if (a == "--dspark-gguf") return val([&](const char* v) {
        o.dspark_gguf = v;
        o.dspark = true;
        o.dspark_auto = false;
        serve.spec = true;
    });
    if (a == "--mmproj") return val([&](const char* v) { o.mmproj = v; });
    if (a == "--gpus") return val([&](const char* v) {
        for (int g : parse_ids(v)) o.gpus.push_back(g);
    });
    if (a == "--max-context") return val([&](const char* v) { o.max_context = std::atoll(v); });
    if (a == "--reserve-mib") return val([&](const char* v) { o.reserve_mib = std::atoll(v); });
    if (a == "--vram-experts") return val([&](const char* v) {
        o.vram_experts = std::atof(v);
        o.vram_experts_auto = false;
    });
    if (a == "--cpu-threads") return val([&](const char* v) { o.cpu_threads = std::atoi(v); });
    if (a == "--pcie-frac") return val([&](const char* v) { o.pcie_frac = std::atof(v); });
    if (a == "--expert-profile") return val([&](const char* v) { o.profile = v; });
    if (a == "--profile-readonly") o.profile_readonly = true;   // (read the placement, never write the counts back)
    else if (a == "--ssd-cache") return val([&](const char* v) { o.ssd_cache_gb = std::atof(v); });
    else if (a == "--ssd-policy") return val([&](const std::string& v) {
        o.ssd_policy = v == "lfu" ? 1 : v == "lfulru" ? 2 : 0;
    });
    else if (a == "--eos") return val([&](const char* v) { serve.eos = v; });
    else if (a == "--no-expert-cache") o.expert_cache = false;
    else if (a == "--dspark") return val([&](const std::string& v) {
        if (v == "on" || v == "off" || v == "none" || v == "auto") {
            serve.spec = v != "off";
            o.dspark = v != "none";   // none: not even loaded
            o.dspark_auto = v == "auto";
        } else {
            o.dspark_gguf = v;
            o.dspark = true;
            o.dspark_auto = false;
            serve.spec = true;
        }
    });
    else if (a == "--dspark-conf") return val([&](const char* v) { o.dspark_conf = (float) std::atof(v); });
    else if (a == "--experts") return val([&](const std::string& v) {
        o.experts = v == "auto" ? -1 : std::max(1, std::atoi(v.c_str()));
    });
    else if (a == "--dspark-block") return val([&](const char* v) { o.dspark_block = std::max(0, std::atoi(v)); });
    else if (a == "--dspark-depth") return val([&](const char* v) { serve.spec_depth = std::max(1, std::atoi(v)); });
    else if (a == "--tp") return val([&](const char* v) { o.tp = std::max(1, std::atoi(v)); });
    else if (a == "--prefill-chunk") return val([&](const char* v) { o.prefill_chunk = std::max(0, std::atoi(v)); });
    else if (a == "--threads") return val([&](const std::string& v) { o.threads = v != "off"; });
    else if (a == "--vision") return val([&](const std::string& v) { o.vision = v != "off"; });
    else if (a == "--suffix-lookahead") return val([&](const std::string& v) {
        serve.suffix_enabled = v != "off";
        serve.suffix_cli_set = true;
    });
    else if (a == "--vision-mode") return val([&](const std::string& v) {
        if (v != "auto" && v != "cpu" && v != "gpu") {
            err = "--vision-mode takes auto, cpu, or gpu";
            return;
        }
        o.vision_mode = v;
    });
    else if (a == "--vision-resident") serve.vision_resident = true;
    else if (a == "--vision-lazy") serve.vision_lazy_asked = true;
    else if (a == "--mmap-experts") return val([&](const std::string& v) {
        o.mmap_experts = v == "on" ? 1 : v == "off" ? 0 : -1;
    });
    else if (a == "--verbose" || a == "-v") {
        o.verbose = true;
        std::fprintf(stderr, "ds4: build %s (%s)\n", DS4_BUILD_ID, STRATA_VERSION);
    }
    else if (a == "--parallel") return val([&](const char* v) {   // (--serve: conversations at once)
        o.seqs = std::atoi(v);
        if (o.seqs < 1 || o.seqs > 8) err = "--parallel takes 1 to 8";
    });
    else if (a == "--layer-split") return val([](const char*) {});   // the server's (this engine balances its own split)
    else return OptionResult::unrecognized;
    return OptionResult::parsed;
}

void finish_options(Options& o, const ServeOptions& serve, bool serve_mode) {
    if (o.profile.empty() && !o.pack.empty()) o.profile = o.pack + "/expert-profile.bin";   // "none": no profile
    if (o.profile == "none") o.profile.clear();
    o.vision_lazy = serve_mode && !serve.vision_resident && !o.vision_only;   // (--vision-lazy is the same as the default; kept for configs that name it)
}

std::string parse_options(int argc, const char* const* argv, Options& o, ServeOptions& serve) {
    for (int i = 0; i < argc; ++i) {
        std::string err;
        switch (parse_option(argc, argv, i, o, serve, err)) {
        case OptionResult::unrecognized: return std::string("unknown option ") + argv[i];
        case OptionResult::error: return err;
        case OptionResult::parsed: break;
        }
    }
    if (o.pack.empty() && o.model.empty()) return "--model or --pack is required";
    finish_options(o, serve);
    return {};
}

}  // namespace strata::ds4
