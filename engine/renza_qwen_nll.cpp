// renza-qwen-nll: the next-token distribution after fixed prompts read through Qwen's prompt path, for comparing
// prompt-path arithmetic (tests/server/qw_perplexity.sh, tests/server/qw_nll_compare.py).
//
// Each prompt is a slice of one token-id file. sync reads all but its last token through the prompt reader (parts
// over --short-read tokens without <|im_start|>), the first decode window reads the last one, and that window's
// head row is the distribution recorded: NLL of the text's next token, top-1, top-64 in result.tsv, the whole row
// of logits in logits.f32 (float32, one vocab_size() row per prompt, in result.tsv's order).

#include "strata/program/engine.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace program = strata::program;

namespace {

// Strata's --turn-token default: sync cuts a prompt at it (a checkpoint, maybe a short part through the windows)
constexpr int32_t kTurnToken = 248045;
constexpr int kTopK = 64;

struct Fresh {
    const char* regime;
    int count;
    int tokens;
};
// Prompts read from token 0, each its own slice of the text. With the default CPU share armed, chunks under 3072
// tokens are staged and longer ones streamed (prefill.cpp stream_all_min).
constexpr Fresh kFresh[] = {{"short", 16, 768}, {"2k", 48, 2048}, {"6k", 8, 6144}, {"40k", 2, 40000}};
// Conversations: a prompt of kBase tokens (regime 32k), then turns read on top of the live state (regime turn).
constexpr int kConversations = 2;
constexpr int kBase = 32000;
constexpr int kTurns[] = {2000, 3000, 4000};

struct Job {
    std::string name;
    std::string regime;
    size_t start;    // the prompt is ids[start, end), its next token ids[end]
    size_t resume;   // the live state the prompt continues: ids[start, resume); start for a fresh prompt
    size_t end;
};

std::vector<int32_t> read_ids(const char* path) {
    std::ifstream in(path);
    std::string line;
    if (!std::getline(in, line) || in.peek() != EOF || in.bad())
        throw std::runtime_error(std::string("expected one renza-tokenize line in ") + path);
    std::vector<int32_t> ids;
    const char* p = line.data();
    const char* end = p + line.size();
    for (;;) {
        int32_t id;
        auto result = std::from_chars(p, end, id);
        if (result.ec != std::errc{} || id < 0 || (result.ptr != end && *result.ptr != ','))
            throw std::runtime_error(std::string("invalid token id in ") + path);
        ids.push_back(id);
        if (result.ptr == end) break;
        p = result.ptr + 1;
    }
    return ids;
}

std::vector<Job> plan(size_t& used) {
    std::vector<Job> jobs;
    size_t at = 0;
    char name[64];
    for (const Fresh& f : kFresh)
        for (int i = 0; i < f.count; ++i) {
            std::snprintf(name, sizeof name, "%s-%02d", f.regime, i + 1);
            jobs.push_back({name, f.regime, at, at, at + f.tokens});
            at += f.tokens + 1;
        }
    for (int c = 0; c < kConversations; ++c) {
        std::snprintf(name, sizeof name, "conv%d-base", c + 1);
        jobs.push_back({name, "32k", at, at, at + kBase});
        for (size_t t = 0; t < std::size(kTurns); ++t) {
            std::snprintf(name, sizeof name, "conv%d-turn%zu", c + 1, t + 1);
            const size_t prev = jobs.back().end;
            jobs.push_back({name, "turn", at, prev, prev + kTurns[t]});
        }
        at = jobs.back().end + 1;
    }
    used = at;
    return jobs;
}

void check(int status, const char* what, const program::Session& s) {
    if (status != program::kOk) throw std::runtime_error(std::string(what) + ": " + s.error());
}

} // namespace

int main(int argc, char** argv) try {
    if (argc < 4 || std::string(argv[3]) != "--") {
        std::fprintf(stderr, "usage: renza-qwen-nll IDS OUT_DIR -- STRATA-ARGS...\n");
        return 2;
    }
    const std::vector<int32_t> ids = read_ids(argv[1]);
    const std::string out_dir = argv[2];
    size_t used = 0;
    const std::vector<Job> jobs = plan(used);
    if (used > ids.size())
        throw std::runtime_error("the plan needs " + std::to_string(used) + " tokens, the text has " +
                                 std::to_string(ids.size()));
    if (const auto turn = std::find(ids.begin(), ids.begin() + used, kTurnToken); turn != ids.begin() + used)
        throw std::runtime_error("the text holds <|im_start|> at token " + std::to_string(turn - ids.begin()) +
                                 ": sync would cut the prompt there");
    std::printf("plan: %zu prompts over %zu of %zu tokens\n", jobs.size(), used, ids.size());
    std::fflush(stdout);

    std::vector<std::string> args = {"renza-qwen-nll", "--serve"};
    args.insert(args.end(), argv + 4, argv + argc);
    std::vector<char*> engine_argv;
    for (std::string& a : args) engine_argv.push_back(a.data());
    engine_argv.push_back(nullptr);
    program::OpenError open_error;
    std::unique_ptr<program::Engine> engine = program::Engine::open((int) args.size(), engine_argv.data(), open_error);
    if (!engine) throw std::runtime_error("Engine::open (status " + std::to_string(open_error.status) + "): " +
                                          open_error.message);
    std::string why;
    std::unique_ptr<program::Session> session = engine->create_session(engine->max_context(), why);
    if (!session) throw std::runtime_error("create_session: " + why);

    const size_t vocab = (size_t) engine->vocab_size();
    std::FILE* rows = std::fopen((out_dir + "/logits.f32").c_str(), "wb");
    std::FILE* tsv = std::fopen((out_dir + "/result.tsv").c_str(), "w");
    if (!rows || !tsv) throw std::runtime_error("cannot create the result files in " + out_dir);
    std::fprintf(tsv, "job\tregime\tstart\ttokens\treused\tread\tchunk\tprompt_ms\thits\tlookups\ttarget\tnll\ttop1\t"
                      "top1_logprob\ttop%d\n", kTopK);
    std::vector<float> row(vocab);
    std::vector<int32_t> order(vocab);
    std::map<std::string, std::pair<double, int>> sums;
    for (const Job& j : jobs) {
        if (j.resume == j.start) session->invalidate();
        const int64_t n = (int64_t) (j.end - j.start);
        check(session->sync(ids.data() + j.start, n, nullptr, 0, nullptr, nullptr), "sync", *session);
        if (session->reused() != (int64_t) (j.resume - j.start))
            throw std::runtime_error(j.name + ": sync reused " + std::to_string(session->reused()) +
                                     " tokens, expected " + std::to_string(j.resume - j.start));
        int32_t next;
        if (session->decode(program::kNoToken, program::Sampling{}, 1, &next, 1) != 1)
            throw std::runtime_error(j.name + ": decode: " + session->error());
        check(session->copy_logits(row.data()), "copy_logits", *session);
        check(session->finish(), "finish", *session);
        const program::RequestStats& st = session->stats();

        const float peak = *std::max_element(row.begin(), row.end());
        double sum = 0;
        for (float v : row) sum += std::exp(double(v) - peak);
        const double lse = peak + std::log(sum);
        if (!std::isfinite(lse)) throw std::runtime_error(j.name + ": non-finite logits");
        const int32_t target = ids[j.end];
        const double nll = lse - row[(size_t) target];
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + kTopK, order.end(),
                          [&](int32_t a, int32_t b) { return row[(size_t) a] > row[(size_t) b]; });
        std::fprintf(tsv, "%s\t%s\t%zu\t%lld\t%lld\t%lld\t%lld\t%.1f\t%lld\t%lld\t%d\t%.9f\t%d\t%.9f\t", j.name.c_str(),
                     j.regime.c_str(), j.start, (long long) n, (long long) st.reused, (long long) st.prompt_read,
                     (long long) st.chunk, st.prompt_ms, (long long) st.expert_hits, (long long) st.expert_lookups,
                     target, nll, order[0], row[(size_t) order[0]] - lse);
        for (int k = 0; k < kTopK; ++k)
            std::fprintf(tsv, "%s%d:%.6f", k ? "," : "", order[(size_t) k], row[(size_t) order[(size_t) k]] - lse);
        std::fputc('\n', tsv);
        if (std::fwrite(row.data(), sizeof(float), vocab, rows) != vocab || std::fflush(tsv) || std::fflush(rows))
            throw std::runtime_error("cannot write the result files in " + out_dir);
        std::printf("%s\t%s\ttokens=%lld\treused=%lld\tchunk=%lld\tprompt_ms=%.1f\tnll=%.6f\ttop1=%s\n", j.name.c_str(),
                    j.regime.c_str(), (long long) n, (long long) st.reused, (long long) st.chunk, st.prompt_ms, nll,
                    order[0] == target ? "hit" : "miss");
        std::fflush(stdout);
        sums[j.regime].first += nll;
        sums[j.regime].second += 1;
    }
    if (std::fclose(tsv) || std::fclose(rows)) throw std::runtime_error("cannot write the result files in " + out_dir);
    for (const auto& [regime, s] : sums) std::printf("mean nll\t%s\t%d\t%.6f\n", regime.c_str(), s.second, s.first / s.second);
    session.reset();
    if (engine->close() != program::kOk) throw std::runtime_error("close: " + engine->dead_message());
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "renza-qwen-nll: %s\n", e.what());
    return 1;
}
