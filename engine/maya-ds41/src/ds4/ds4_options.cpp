#include "ds4_options.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/syscall.h>
#include <unistd.h>

namespace maya::ds4 {

void setup_process() {
    // the kernel's NUMA balancing (kernel.numa_balancing=1) scans memory whose policy migrates on fault: every thread
    // then takes hinting faults - the launch thread hundreds a second, the CPU lane's workers on their shared scratch,
    // each phase as slow as its straggler (a 2-socket Xeon: 3k faults/s decoding).  MPOL_LOCAL as the task policy,
    // before any thread (they inherit it), allocates as the default does but takes the process out of the scan.
    // DS4_NUMA_BALANCE=1: left to the kernel.  (A container needs SYS_NICE for set_mempolicy / mbind.)
    // A policy the user set (numactl --interleave / --membind around the engine) is left as it is: only the default one
    // is replaced.
    int pol_mode = 0;
    const bool pol_default = syscall(SYS_get_mempolicy, &pol_mode, nullptr, 0, nullptr, 0) != 0 || pol_mode == 0;
    if (const char* nb = std::getenv("DS4_NUMA_BALANCE"); pol_default && (nb == nullptr || std::atoi(nb) == 0))
        if (syscall(SYS_set_mempolicy, 4 /* MPOL_LOCAL */, nullptr, 0) != 0)
            std::fprintf(stderr, "ds4: set_mempolicy(MPOL_LOCAL) failed (%s): NUMA balancing still scans the engine\n",
                         std::strerror(errno));
    // cuBLAS gives the same bits run after run only with one stream active or with its workspace pinned (its notes on
    // reproducibility): the chunked prompt path's GEMMs run beside the copy and hc streams, and without this each
    // process could pick other kernels - a long prompt's logits differing from one start to the next.  Before any
    // cuBLAS handle; a setting the caller made stays
    if (std::getenv("CUBLAS_WORKSPACE_CONFIG") == nullptr) {
        setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8", 0);
    }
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
    // a number that really is one, in [lo, hi]: atof("abc") is 0, and 0 means "the file's own scale" - a typo (or
    // a 1e-50 that rounds to float 0) must not quietly become a default-strength run
    auto num = [&](double lo, double hi, bool whole, auto& dst) -> OptionResult {
        return val([&](const char* v) {
            char* end = nullptr;
            const double d = std::strtod(v, &end);
            if (*v == '\0' || end == v || *end != '\0' || !(d >= lo && d <= hi) || (whole && std::trunc(d) != d)) {
                char prefix[128];
                std::snprintf(prefix, sizeof prefix, "%s needs a %s from %g to %g, not \"", a.c_str(),
                              whole ? "whole number" : "number", lo, hi);
                err = std::string(prefix) + v + '"';
                return;
            }
            dst = d;
        });
    };
    if (a == "--pack") return val([&](const char* v) { o.pack = v; });
    if (a == "--gpus") return val([&](const char* v) {
        for (int g : parse_ids(v)) o.gpus.push_back(g);
    });
    if (a == "--max-context") return val([&](const char* v) { o.max_context = std::atoll(v); });
    if (a == "--reserve-mib") return val([&](const char* v) { o.reserve_mib = std::atoll(v), o.reserve_given = true; });
    if (a == "--vram-experts") return val([&](const char* v) { o.vram_experts = std::atof(v); });
    if (a == "--cpu-threads") return val([&](const char* v) { o.cpu_threads = std::atoi(v); });
    if (a == "--pcie-frac") return num(0, 1, false, o.pcie_frac);
    if (a == "--expert-profile") return val([&](const char* v) { o.profile = v; });
    if (a == "--no-expert-cache") o.expert_cache = false;
    else if (a == "--dspark") return val([&](const std::string& v) {
        serve.spec = v != "off";
        o.dspark = v != "none";   // none: not even loaded
        serve.dspark_on_asked = v == "on";
    });
    else if (a == "--dspark-conf") return val([&](const char* v) { o.dspark_conf = (float) std::atof(v); });
    else if (a == "--suffix-draft") return val([&](const char* v) { serve.suffix_draft = std::max(0, std::atoi(v)); });
    else if (a == "--prefill-chunk") return val([&](const char* v) { o.prefill_chunk = std::max(0, std::atoi(v)); });
    else if (a == "--vision") return val([&](const std::string& v) { o.vision = v != "off"; });
    else if (a == "--mmap-experts") return val([&](const std::string& v) {
        o.mmap_experts = v == "on" ? 1 : v == "off" ? 0 : -1;
    });
    else if (a == "--experts") return val([&](const char* v) { o.experts = std::max(1, std::atoi(v)); });
    else if (a == "--verbose" || a == "-v") o.verbose = true;
    else if (a == "--ablate") return val([&](const char* v) { o.ablate = v; });
    else if (a == "--ablate-layer") return num(1, 4096, true, o.ablate_layer);
    else if (a == "--ablate-scale") return num(1e-6, 1e6, false, o.ablate_scale);
    else return OptionResult::unrecognized;
    return OptionResult::parsed;
}

void finish_options(Options& o, const ServeOptions& serve) {
    if (o.profile.empty()) o.profile = o.pack + "/expert-profile.bin";
    if (o.profile == "none") o.profile.clear();
    o.lookup = serve.suffix_draft > 0;   // (its verify windows' buffers, with no drafter too)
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
    if (o.pack.empty()) return "--pack is required";
    finish_options(o, serve);
    return {};
}

}  // namespace maya::ds4
