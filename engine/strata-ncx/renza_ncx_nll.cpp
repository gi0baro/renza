#include "renza_ncx_bridge.hpp"

#include <charconv>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <memory>
#include <span>
#include <stdexcept>
#include <string_view>

namespace renza_ncx {
void copy_logits(Handle& h, float* row);
int copy_prompt_logits(Handle& h, int first, int remaining, std::vector<float>& rows);
}

namespace {
using namespace renza_ncx;
constexpr int prefix = 32;
constexpr int context = 4096;

std::vector<int> read_ids(const char* path) {
    std::ifstream in(path);
    std::string line;
    if (!std::getline(in, line) || in.peek() != EOF || in.bad())
        throw std::runtime_error(std::string("expected one renza-tokenize line in ") + path);
    std::vector<int> ids;
    const char* p = line.data();
    const char* end = p + line.size();
    for (;;) {
        int id;
        auto result = std::from_chars(p, end, id);
        if (result.ec != std::errc{} || id < 0 || (result.ptr != end && *result.ptr != ','))
            throw std::runtime_error(std::string("invalid token id in ") + path);
        ids.push_back(id);
        if (result.ptr == end) break;
        p = result.ptr + 1;
    }
    if (ids.size() <= prefix || ids.size() > context)
        throw std::runtime_error("expected 33..4096 token ids");
    return ids;
}

// ds4.c:ds4_session_token_logprob rounds the individual logprob to float.
float token_nll(std::span<const float> row, int target) {
    float peak = -1.e30f;
    for (float v : row) if (std::isfinite(v)) peak = std::max(peak, v);
    double sum = 0;
    for (float v : row) if (std::isfinite(v)) sum += std::exp(double(v) - peak);
    if (!(sum > 0) || !std::isfinite(row[target])) throw std::runtime_error("unusable logits");
    return -float(double(row[target]) - (peak + std::log(sum)));
}

void score(Handle& h, const Info& info, const char* input, const char* output, bool prompt) {
    auto ids = read_ids(input);
    if (*std::max_element(ids.begin(), ids.end()) >= info.vocab)
        throw std::runtime_error("token id outside vocabulary");
    std::ofstream out(output);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out << "position\ttoken\tnll\n" << std::setprecision(9);
    double sum = 0;
    const int n = int(ids.size());
    auto record = [&](int i, const float* row) {
        float loss = token_nll({row, size_t(info.vocab)}, ids[i]);
        out << i << '\t' << ids[i] << '\t' << loss << '\n';
        sum += loss;
    };
    // With prefix caching off, begin resets the engine even between samples.
    begin(h, ids.data(), prompt ? n : prefix, {});
    if (prompt) {
        std::vector<float> rows;
        for (int start = 0; start < n;) {
            const int end = feed(h, ids.data(), n);
            for (int pos = start; pos < end;) {
                const int count = copy_prompt_logits(h, pos - start, end - pos, rows);
                for (int r = 0; r < count; ++r) {
                    const int target = pos + r + 1;  // including the first token of the next chunk
                    if (target >= prefix && target < n) record(target, rows.data() + size_t(r) * info.vocab);
                }
                pos += count;
            }
            start = end;
        }
        if (finish(h, false) != n) throw std::runtime_error("incomplete prompt");
    } else {
        if (feed(h, ids.data(), prefix) != prefix || finish(h, false) != prefix)
            throw std::runtime_error("expected one 32-token prefill");
        std::vector<float> row(info.vocab);
        for (int i = prefix; i < n; ++i) {
            copy_logits(h, row.data());
            record(i, row.data());
            if (i + 1 < n) window(h, ids[i], 1, 0, [&](int) { return ids[i + 1]; });
        }
    }
    out.close();
    std::printf("%s\tscored=%d\tavg_nll=%.9f\n", input, n - prefix, sum / (n - prefix));
    if (std::fflush(stdout) || std::ferror(stdout)) throw std::runtime_error("cannot write stdout");
}
} // namespace

int main(int argc, char** argv) try {
    renza_ncx::Options opt;
    opt.kv = "bf16";
    bool prompt = false;
    int arg = 1;
    while (arg < argc && std::string_view(argv[arg]).starts_with("--")) {
        std::string_view key = argv[arg++];
        if (key == "--prompt") prompt = true;
        else if (key == "--kv" && arg < argc) opt.kv = argv[arg++];
        else if (key == "--mask" && arg < argc) opt.mask = argv[arg++];
        else throw std::runtime_error("unknown or incomplete option: " + std::string(key));
    }
    if (argc - arg < 3 || (argc - arg) % 2 == 0 || (opt.kv != "bf16" && opt.kv != "q8")) {
        std::fprintf(stderr, "usage: renza-ncx-nll [--kv bf16|q8] [--mask FILE] [--prompt] MODEL INPUT.ids OUTPUT.tsv [INPUT.ids OUTPUT.tsv ...]\n");
        return 2;
    }
    opt.model = argv[arg++];
    opt.ctx = context;
    opt.spec_arg = 0;
    opt.prefix_cache_arg = 0;
    renza_ncx::Info info;
    bool started = false;
    std::string why;
    std::unique_ptr<renza_ncx::Handle, decltype(&renza_ncx::close)> h(
        renza_ncx::open(opt, info, started, why), renza_ncx::close);
    if (!h) throw std::runtime_error(why);
    for (int i = arg; i < argc; i += 2) score(*h, info, argv[i], argv[i + 1], prompt);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "renza-ncx-nll: %s\n", e.what());
    return 1;
}
