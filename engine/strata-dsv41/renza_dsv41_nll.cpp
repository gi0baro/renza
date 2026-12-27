#include "ds4_options.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string_view>

namespace ds4 = strata::ds4;

namespace {
constexpr int kTop = 64;
constexpr int kBeforeLast = 1;

enum class Part { read, seed, write };
struct Job {
    std::string regime;
    Part part;
    int start, reused, read;  // conversation start in ids, live prefix, new rows
    int end() const { return start + reused + read; }  // index of the target
};

std::vector<Job> plan() {
    std::vector<Job> jobs;
    auto fresh = [&](std::string regime, int tokens, Part part = Part::read) {
        int start = jobs.empty() ? 0 : jobs.back().end() + 1;
        jobs.push_back({regime, part, start, 0, tokens});
    };
    auto extend = [&](std::string regime, int tokens, Part part) {
        const Job& prev = jobs.back();
        jobs.push_back({regime, part, prev.start, prev.reused + prev.read, tokens});
    };
    for (int i = 0; i < 16; ++i) fresh("short", 768);
    for (int i = 0; i < 32; ++i) fresh("2k", 2048);
    for (int i = 0; i < 8; ++i) fresh("6k", 6144);
    for (int i = 0; i < 2; ++i) fresh("40k", 40000);
    for (int i = 0; i < 2; ++i) {
        fresh("32k", 32768);
        for (int n : {2048, 3072, 4096}) extend("turn", n, Part::read);
    }
    for (int depth : {4, 32, 32}) {
        std::string name = std::to_string(depth) + "k";
        fresh("seed" + name, depth * 1024, Part::seed);
        for (int cycle = 0; cycle < 100; ++cycle)
            for (int n = 1; n <= 6; ++n) extend("w" + name + "-" + std::to_string(n), n, Part::write);
    }
    return jobs;
}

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
        if (result.ptr == end) return ids;
        p = result.ptr + 1;
    }
}

void feed(ds4::Model& model, const Job& j, const int* ids) {
    std::string why;
    if (j.part == Part::write) {
        // Match verify's T-row head as well as its trunk. All rows stay in the conversation.
        if (!model.feed(ids, j.read, j.read, why)) throw std::runtime_error(why);
        return;
    }
    model.begin_request();
    if (j.reused) model.checkpoint(kBeforeLast);
    else model.reset();
    int left = j.read;
    const int unit = model.feed_unit();
    while (left > unit) {
        left -= unit;
        if (!model.feed(ids, unit, 0, why, left)) throw std::runtime_error(why);
        ids += unit;
    }
    if (!model.feed_mark(ids, left, 1, kBeforeLast, why)) throw std::runtime_error(why);
    model.checkpoint();
    if (!j.reused) model.pin();
}

void score(ds4::Model& model, const std::vector<Job>& jobs, const std::vector<int>& ids, const std::string& dir) {
    const int vocab = model.vocab();
    if (*std::max_element(ids.begin(), ids.begin() + jobs.back().end() + 1) >= vocab)
        throw std::runtime_error("token id outside vocabulary");
    std::ofstream tsv(dir + "/result.tsv"), rows(dir + "/logits.f32", std::ios::binary);
    tsv.exceptions(std::ios::failbit | std::ios::badbit);
    rows.exceptions(std::ios::failbit | std::ios::badbit);
    tsv << "job\tregime\tstart\ttokens\treused\tread\tchunk\ttarget\tnll\ttop1\ttop1_logprob\ttop64\n"
        << std::fixed << std::setprecision(9);
    std::vector<float> logits;
    std::vector<int> order(vocab);
    std::map<std::string, std::pair<double, int>> sums;
    int job = 0;
    for (const Job& j : jobs) {
        std::string name = j.regime + "-" + std::to_string(++job);
        std::fprintf(stderr, "nll job %s reused %d new %d\n", name.c_str(), j.reused, j.read);
        feed(model, j, ids.data() + j.start + j.reused);
        if (model.pos() != j.reused + j.read) throw std::runtime_error(name + ": incomplete feed");
        if (j.part == Part::seed) continue;
        int count = j.part == Part::write ? j.read : 1;
        if (!model.logits(logits) || logits.size() != size_t(count) * vocab)
            throw std::runtime_error(name + ": cannot get the expected logits rows");
        const float* row = logits.data() + (count - 1) * vocab;
        const double peak = *std::max_element(row, row + vocab);
        double sum = 0;
        for (int i = 0; i < vocab; ++i) {
            if (!std::isfinite(row[i])) throw std::runtime_error(name + ": non-finite logits");
            sum += std::exp(row[i] - peak);
        }
        const double lse = peak + std::log(sum);
        const int target = ids[j.end()];
        const double nll = lse - row[target];
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + kTop, order.end(), [&](int a, int b) {
            return row[a] == row[b] ? a < b : row[a] > row[b];
        });
        int chunk = j.part == Part::write ? 0 : model.prompt_chunk();
        tsv << name << '\t' << j.regime << '\t' << j.start << '\t' << j.reused + j.read << '\t' << j.reused
            << '\t' << j.read << '\t' << chunk << '\t' << target << '\t' << nll << '\t' << order[0] << '\t'
            << row[order[0]] - lse << '\t';
        for (int k = 0; k < kTop; ++k)
            tsv << (k ? "," : "") << order[k] << ':' << row[order[k]] - lse;
        tsv << '\n';
        rows.write(reinterpret_cast<const char*>(row), vocab * sizeof(float));
        auto& [total, n] = sums[j.regime];
        total += nll;
        ++n;
    }
    tsv.close();
    rows.close();
    for (const auto& [regime, s] : sums)
        std::printf("mean nll\t%s\t%d\t%.6f\n", regime.c_str(), s.second, s.first / s.second);
}
} // namespace

int main(int argc, char** argv) try {
    const bool plan_only = argc == 2 && std::string_view(argv[1]) == "--plan";
    if (!plan_only && (argc < 4 || std::string_view(argv[3]) != "--")) {
        std::fprintf(stderr, "usage: renza-dsv41-nll --plan | IDS OUT_DIR -- ENGINE-ARGS...\n");
        return 2;
    }
    const auto jobs = plan();
    const int needed = jobs.back().end() + 1;
    int scored = 0;
    std::map<std::string, std::pair<int, int>> counts;
    for (const Job& j : jobs) {
        auto& [n, tokens] = counts[j.regime];
        ++n;
        tokens += j.read;
        if (j.part != Part::seed) ++scored;
    }
    std::printf("plan: %d ids, %d scored rows (seeds unscored)\n", needed, scored);
    if (plan_only) {
        for (const auto& [regime, c] : counts)
            std::printf("%-8s %3d feeds %6d new tokens\n", regime.c_str(), c.first, c.second);
        return 0;
    }
    std::fflush(stdout);
    const auto ids = read_ids(argv[1]);
    if (ids.size() < size_t(needed)) throw std::runtime_error("too few ids: " + std::to_string(ids.size()));
    ds4::setup_process();
    ds4::Options options;
    ds4::ServeOptions serve;
    std::string why = ds4::parse_options(argc - 4, argv + 4, options, serve);
    if (!why.empty()) throw std::runtime_error(why);
    ds4::Model model;
    if (!model.load(options, why)) throw std::runtime_error(why);
    // Without the chunked pass every prompt would be read by the windows: another arithmetic than the one measured.
    if (model.prompt_chunk() <= 0) throw std::runtime_error("the chunked prompt pass is off");
    score(model, jobs, ids, argv[2]);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "renza-dsv41-nll: %s\n", e.what());
    return 1;
}
