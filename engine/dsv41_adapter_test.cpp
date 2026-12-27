#include "ds4_model.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace {

constexpr int kVocab = 24;
constexpr int kImageToken = 17;
constexpr int kDim = 64;
constexpr int kEos = 1;
constexpr int kChunk = 3;
constexpr int kVerifyMax = 4;
constexpr uint64_t kMagic = 0x31544f4c53345344ULL;
constexpr char kIdentity[] = "fake-model";

struct Fake {
    enum LoadFailure { load_ok, refuse, late_failure };
    bool draft_loaded = true;
    bool tower = false;
    int loads = 0;
    int saves = 0;
    int resets = 0;
    int requests = 0;
    int sample = 8;
    int next = 9;
    std::vector<int> draft;
    std::vector<int> verified;
    std::vector<int> restored;
    std::vector<int> reads;
    std::vector<int> after;
    std::vector<uint64_t> counters;
    std::vector<uint64_t> seeds;
    std::vector<float> repeats;
    int draft_calls = 0;
    bool cancel_in_feed = false;
    std::string feed_error;
    bool has_logits = false;
    LoadFailure load_failure = load_ok;
    strata::ds4::Options options;
    std::vector<int32_t> ids;
    std::vector<strata::ds4::Image> images;
    std::vector<uint16_t> image_reads;
} fake;

template<typename T>
void put(std::vector<uint8_t>& data, T value) {
    const auto* p = reinterpret_cast<const uint8_t*>(&value);
    data.insert(data.end(), p, p + sizeof(value));
}

}  // namespace

namespace strata::ds4 {

struct Model::Impl {
    std::array<int, 3> kept{-1, -1, -1};
    std::function<void(int64_t)> progress;
    std::function<bool()> cancel;
    bool stopped = false;
    bool slot_held = false;

    bool read(const int* tokens, int n, int rows, std::string& err) {
        stopped = false;
        if (!fake.feed_error.empty()) {
            err = fake.feed_error;
            return false;
        }
        if (progress)
            for (int done = 1; done < n; ++done) progress(done);
        if (fake.cancel_in_feed && cancel && cancel()) {
            stopped = true;
            return false;
        }
        for (const Image& image : fake.images) {
            for (int i = 0; i < n; ++i) {
                const int64_t row = (int64_t) fake.ids.size() + i - image.start;
                if (tokens[i] == kImageToken && row >= 0 && (size_t) row < image.rows->size() / kDim)
                    fake.image_reads.push_back((*image.rows)[(size_t) row * kDim]);
            }
        }
        fake.ids.insert(fake.ids.end(), tokens, tokens + n);
        fake.has_logits = rows != 0;
        slot_held = false;
        return true;
    }
};

Model::Model() : p_(std::make_unique<Impl>()) {}
Model::~Model() { fake.ids.clear(); }
bool Model::load(const Options& o, std::string&) { fake.options = o; return true; }
int Model::vocab() const { return kVocab; }
int Model::dim() const { return kDim; }
int Model::image_token() const { return fake.tower && fake.options.vision ? kImageToken : -1; }
// The tower's span for a padded canvas: image_start, n_h rows of (n_w merged 3x3 patches of 14, image_newline), image_end.
bool Model::encode_image(const uint8_t*, int width, int height, std::vector<uint16_t>& span, std::string&) {
    const int n_w = (width / 14 + 2) / 3, n_h = (height / 14 + 2) / 3;
    span.assign((size_t) (n_h * (n_w + 1) + 2) * kDim, 0x3f80);
    return true;
}
void Model::vision_idle() {}
void Model::set_images(std::vector<Image> images) { fake.images = std::move(images); }
int Model::prompt_chunk() const { return fake.options.prefill_chunk; }
int Model::feed_unit() const { return kChunk; }
int Model::verify_max() const { return kVerifyMax; }
int64_t Model::max_context() const { return fake.options.max_context; }
int Model::draft_block() const { return fake.options.dspark && fake.draft_loaded ? 4 : 0; }
bool Model::gpus_are_gfx12() const { return false; }
bool Model::is_tight_vram() const { return false; }
const std::vector<int32_t>& Model::tokens() const { return fake.ids; }
int64_t Model::pos() const { return fake.ids.size(); }
bool Model::cancelled() const { return p_->stopped; }
void Model::begin_request() { ++fake.requests; }
void Model::set_cancel(std::function<bool()> f) { p_->cancel = std::move(f); }
void Model::set_progress(std::function<void(int64_t)> f) { p_->progress = std::move(f); }
void Model::set_penalties(int, float repeat, float, float) { fake.repeats.push_back(repeat); }
void Model::checkpoint(int slot) { p_->kept.at(slot) = (int) pos(); }
void Model::pin() { p_->kept[2] = p_->kept[1] > 0 ? p_->kept[1] : p_->kept[2]; }

void Model::reset() {
    ++fake.resets;
    fake.ids.clear();
    fake.has_logits = false;
    p_->slot_held = false;
    p_->kept = {-1, -1, -1};
}

int64_t Model::restorable(int64_t limit) const {
    int best = -1;
    for (int p : p_->kept)
        if (p <= limit) best = std::max(best, p);
    return best;
}

bool Model::restore(int64_t limit) {
    const int p = (int) restorable(limit);
    if (p < 0) return false;
    fake.restored.push_back(p);
    fake.ids.resize((size_t) p);
    fake.has_logits = false;
    p_->slot_held = false;
    for (int& kept : p_->kept)
        if (kept > p) kept = -1;
    return true;
}

bool Model::feed(const int* tokens, int n, int rows, std::string& err, int after) {
    fake.reads.push_back(n);
    fake.after.push_back(after);
    return p_->read(tokens, n, rows, err);
}

bool Model::feed_mark(const int* tokens, int n, int rows, int slot, std::string& err) {
    fake.reads.push_back(n);
    fake.after.push_back(0);
    if (n > 1 && !p_->read(tokens, n - 1, 0, err)) return false;
    checkpoint(slot);
    return p_->read(tokens + n - 1, 1, rows, err);
}

bool Model::step(int token, bool logits, std::string& err) { return p_->read(&token, 1, logits, err); }

int Model::sample(float, float, int, float, uint64_t seed, uint64_t counter) {
    fake.seeds.push_back(seed);
    fake.counters.push_back(counter);
    return fake.has_logits ? fake.sample : -1;
}

bool Model::draft(int, std::vector<int>& drafts, std::vector<float>& conf, std::string&, float, float, int, float,
                  uint64_t, uint64_t) {
    ++fake.draft_calls;
    drafts = fake.draft;
    conf.assign(drafts.size(), 1.0f);
    return true;
}

bool Model::verify(int token, const std::vector<int>& drafts, float, float, int, float, uint64_t seed,
                   uint64_t counter, int& accepted, int& next, std::string&) {
    fake.seeds.push_back(seed);
    fake.counters.push_back(counter);
    fake.verified = drafts;
    fake.ids.push_back(token);
    fake.ids.insert(fake.ids.end(), drafts.begin(), drafts.end());
    p_->slot_held = false;
    accepted = (int) drafts.size();
    next = fake.next;
    return true;
}

uint64_t Model::slot_save(std::vector<uint8_t>& out, std::string& err, int64_t) {
    ++fake.saves;
    if (p_->slot_held || pos() == 0) {
        err = "fake slot_save refused";
        return 0;
    }
    put(out, kMagic);
    put(out, uint64_t{sizeof kIdentity});
    out.insert(out.end(), std::begin(kIdentity), std::end(kIdentity));
    put(out, uint64_t(pos()));
    for (int32_t id : fake.ids) put(out, id);
    for (int cp : p_->kept) put(out, cp > 0 ? cp : -1);
    p_->slot_held = true;
    return out.size();
}

bool Model::slot_load(const uint8_t* data, size_t bytes, int64_t n, std::string& err) {
    ++fake.loads;
    constexpr size_t header = 3 * sizeof(uint64_t) + sizeof kIdentity;
    if (bytes != header + (size_t) n * sizeof(int32_t) + sizeof(p_->kept) || fake.load_failure == Fake::refuse) {
        err = "fake slot_load refused";
        return false;
    }
    if (fake.load_failure == Fake::late_failure) {
        reset();
        err = "fake slot_load failed after a write";
        return false;
    }
    fake.ids.resize((size_t) n);
    std::memcpy(fake.ids.data(), data + header, (size_t) n * sizeof(int32_t));
    std::memcpy(p_->kept.data(), data + header + (size_t) n * sizeof(int32_t), sizeof(p_->kept));
    fake.has_logits = p_->slot_held = false;
    return true;
}

}  // namespace strata::ds4

#ifdef RENZA_DSV41_ADAPTER_TEST_MAIN

#include "gguf.h"
#include "dsv41_adapter.h"
#include "third_party/iris/png.h"

#include <unistd.h>

#include <fstream>
#include <initializer_list>
#include <iterator>

#define assert(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #cond); \
        std::abort(); \
    } \
} while (0)

namespace {

char gguf[] = "/tmp/renza-dsv41-gguf-XXXXXX";
char err[256];

void write_gguf() {
    const int fd = mkstemp(gguf);
    assert(fd >= 0);
    FILE* fp = fdopen(fd, "wb");
    assert(fp);
    const auto number = [fp](auto v) { assert(std::fwrite(&v, sizeof(v), 1, fp) == 1); };
    const auto string = [fp, &number](const char* s) {
        const size_t n = std::strlen(s);
        number((uint64_t) n);
        assert(std::fwrite(s, 1, n, fp) == n);
    };
    assert(std::fwrite("GGUF", 1, 4, fp) == 4);
    number(uint32_t{3});
    number(uint64_t{0});
    number(uint64_t{6});
    string("general.architecture"); number(uint32_t{GGUF_VALUE_STRING}); string("deepseek41");
    string("general.name"); number(uint32_t{GGUF_VALUE_STRING}); string("DeepSeek adapter fixture");
    string("deepseek41.block_count"); number(uint32_t{GGUF_VALUE_UINT32}); number(uint32_t{43});
    string("tokenizer.ggml.tokens"); number(uint32_t{GGUF_VALUE_ARRAY}); number(uint32_t{GGUF_VALUE_STRING});
    // The specials the DeepSeek vocabulary requires, BOS and EOS at the real model's ids.
    std::vector<std::string> tokens(kVocab);
    for (int id = 0; id < kVocab; ++id) tokens[id] = std::to_string(id);
    tokens[0] = "<｜begin▁of▁sentence｜>";
    tokens[kEos] = "<｜end▁of▁sentence｜>";
    const char* specials[] = {"<｜System｜>", "<｜User｜>", "<｜Assistant｜>", "<think>", "</think>", "｜DSML｜"};
    const int first_special = kVocab - (int) std::size(specials);
    for (int i = 0; i < (int) std::size(specials); ++i) tokens[first_special + i] = specials[i];
    number(uint64_t{kVocab});
    for (const std::string& token : tokens) string(token.c_str());
    string("tokenizer.ggml.merges"); number(uint32_t{GGUF_VALUE_ARRAY}); number(uint32_t{GGUF_VALUE_STRING});
    number(uint64_t{1});
    string("1 0");
    string("tokenizer.ggml.eos_token_id"); number(uint32_t{GGUF_VALUE_UINT32}); number(uint32_t{kEos});
    assert(std::fclose(fp) == 0);
}

renza_engine_options options() {
    renza_engine_options opt;
    renza_engine_options_init(&opt);
    opt.native_gguf = gguf;
    return opt;
}

void refuse_options(const renza_engine_options& opt, const char* message) {
    renza_engine* e = nullptr;
    assert(dsv41_engine_open(&e, &opt, err, sizeof err) == RENZA_ERROR && !e);
    assert(std::strstr(err, message));
}

void test_options() {
    const renza_engine_options defaults = options();
    renza_engine_options opt = defaults;
#define REFUSE(field, value) opt = defaults; opt.field = value; refuse_options(opt, #field)
    REFUSE(ple_gguf, "/ple");
    REFUSE(mtp_dir, "/mtp");
    REFUSE(spec, 0);
    REFUSE(spec_min_p, 0.1);
    REFUSE(kv, "int8");
    REFUSE(kv_resident, 0);
    REFUSE(pcie_frac, 0.1);
    REFUSE(pool_workers, 4);
    REFUSE(prompt_cache, 0);
    REFUSE(expert_cache, RENZA_OPTION_AUTO);
    REFUSE(max_context, RENZA_OPTION_AUTO);
    REFUSE(vram_reserve_mib, RENZA_OPTION_AUTO);
#undef REFUSE
    opt = defaults;
    const char* informational[] = {"--help", "--version", "--suffix-lookahead"};
    opt.n_extra_args = 1;
    opt.extra_args = informational;
    refuse_options(opt, "unknown option --help");
    ++opt.extra_args;
    refuse_options(opt, "unknown option --version");
    ++opt.extra_args;
    refuse_options(opt, "--suffix-lookahead needs a value");

    opt = defaults;
    opt.pack_dir = "/fake-pack";
    opt.expert_profile = "/fake-profile";
    opt.prefill_chunk = RENZA_OPTION_AUTO;
    opt.max_context = 18;
    opt.vram_reserve_mib = 42;
    const char* extra[] = {"--max-context", "32", "--dspark", "off", "--suffix-lookahead", "off"};
    opt.extra_args = extra;
    opt.n_extra_args = sizeof extra / sizeof *extra;
    renza_engine* e = nullptr;
    assert(dsv41_engine_open(&e, &opt, err, sizeof err) == RENZA_OK);
    assert(fake.options.pack == opt.pack_dir && fake.options.profile == opt.expert_profile && fake.options.vision);
    assert(fake.options.max_context == 32 && fake.options.prefill_chunk == -1);
    assert(fake.options.reserve_mib == 42);
    assert(dsv41_engine_spec(e) == 1 && !dsv41_engine_has_vision(e));
    assert(renza_engine_model_family(e) == RENZA_MODEL_DEEPSEEK41 && renza_engine_model_id(e) == 4);
    assert(dsv41_engine_layer_count(e) == 43 && dsv41_engine_vocab_size(e) == kVocab && dsv41_engine_embd_dim(e) == kDim);
    assert(renza_engine_token_is_stop(e, kEos, RENZA_THINK_NONE));
    renza_vision_embedding image = {};
    image.key = 12;
    const uint8_t encoded[] = {1};
    assert(dsv41_engine_vision_encode_memory(e, encoded, 1, &image, err, sizeof err) == RENZA_ERROR && image.key == 0);
    assert(std::strcmp(err, "no vision encoder") == 0);
    dsv41_engine_close(e);

    opt = defaults;
    opt.prefill_chunk = 16;
    opt.mmproj = "/mmproj";
    const char* off[] = {"--vision", "off", "--suffix-lookahead", "on"};
    opt.extra_args = off;
    opt.n_extra_args = sizeof off / sizeof *off;
    fake.draft_loaded = false;
    fake.tower = true;
    assert(dsv41_engine_open(&e, &opt, err, sizeof err) == RENZA_OK);
    assert(fake.options.model == opt.native_gguf && fake.options.pack.empty() && fake.options.mmproj == opt.mmproj);
    assert(dsv41_engine_spec(e) == kVerifyMax && dsv41_engine_prefill_chunk(e) == 16);
    assert(!fake.options.vision && !dsv41_engine_has_vision(e));
    dsv41_engine_close(e);
}

struct Session {
    renza_engine* e = nullptr;
    renza_session* s = nullptr;
    renza_sampling sampling{};
    int out[kVerifyMax]{};

    explicit Session(int ctx = 12, std::vector<const char*> extra = {"--suffix-lookahead", "off"}) {
        fake = {};
        renza_engine_options opt = options();
        opt.extra_args = extra.data();
        opt.n_extra_args = (int) extra.size();
        opt.max_context = 16;
        assert(dsv41_engine_open(&e, &opt, err, sizeof err) == RENZA_OK);
        assert(dsv41_session_create(&s, e, 17, err, sizeof err) == RENZA_ERROR && !s);
        assert(dsv41_session_create(&s, e, ctx, err, sizeof err) == RENZA_OK);
        renza_session* other = nullptr;
        assert(dsv41_session_create(&other, e, ctx, err, sizeof err) == RENZA_ERROR && !other);
        sampling.seed = 123;
    }

    ~Session() {
        dsv41_session_free(s);
        dsv41_engine_close(e);
    }

    int sync(std::vector<int> ids) {
        renza_tokens prompt = {ids.data(), (int) ids.size(), (int) ids.size()};
        return dsv41_session_sync(s, &prompt, err, sizeof err);
    }

    int decode(int token, int budget = kVerifyMax, int cap = kVerifyMax) {
        return dsv41_session_decode(s, token, &sampling, budget, out, cap, err, sizeof err);
    }

    void history(std::initializer_list<int> want, bool valid = true) const {
        const renza_tokens* hist = renza_session_tokens(s);
        assert((size_t) hist->len == want.size());
        assert(std::equal(want.begin(), want.end(), hist->v));
        assert(renza_session_checkpoint_valid(s) == valid);
        if (valid) assert(std::equal(want.begin(), want.end(), fake.ids.begin(), fake.ids.end()));
    }
};

struct Progress {
    Session& session;
    int from;
    int total;
    std::vector<int> seen;
    std::vector<int> shown;
    int cancel_at = std::numeric_limits<int>::max();

    void install() {
        renza_session_set_progress(session.s, [](void* ud, int done, int total) {
            auto& p = *static_cast<Progress*>(ud);
            assert(total == p.total && p.from == renza_session_reused(p.session.s));
            assert(renza_session_pos(p.session.s) == done && !renza_session_checkpoint_valid(p.session.s));
            assert((size_t) done == fake.ids.size());
            p.seen.push_back(done);
        }, this);
        renza_session_set_display_progress(session.s, [](void* ud, int done, int total) {
            auto& p = *static_cast<Progress*>(ud);
            assert(total == p.total && renza_session_pos(p.session.s) < done && done <= total);
            p.shown.push_back(done);
        }, this);
        renza_session_set_cancel(session.s, [](void* ud) {
            auto& p = *static_cast<Progress*>(ud);
            const int seen = p.seen.empty() ? -1 : p.seen.back();
            return std::max(seen, p.shown.empty() ? -1 : p.shown.back()) >= p.cancel_at;
        }, this);
    }
};

void test_sync() {
    Session t;
    Progress p{t, 0, 5, {}, {}};
    p.install();
    assert(t.sync({2, 3, 4, 5, 6}) == RENZA_OK);
    t.history({2, 3, 4, 5, 6});
    assert((p.seen == std::vector<int>{0, 3, 5}) && (p.shown == std::vector<int>{1, 2}));
    assert((fake.after == std::vector<int>{2, 0}));

    p.from = 5;
    p.total = 7;
    p.seen.clear();
    assert(t.sync({2, 3, 4, 5, 6, 7, 8}) == RENZA_OK);
    assert(p.seen.front() == 5 && fake.resets == 1 && fake.restored.empty());
    p.from = 6;
    p.seen.clear();
    assert(t.sync({2, 3, 4, 5, 6, 7, 9}) == RENZA_OK);
    assert(p.seen.front() == 6 && fake.restored.back() == 6);
    t.history({2, 3, 4, 5, 6, 7, 9});

    assert(t.sync({-2}) == RENZA_ERROR);
    t.history({2, 3, 4, 5, 6, 7, 9});
    p.from = 0;
    p.total = 4;
    p.seen.clear();
    assert(t.sync({3, 4, 5, 6}) == RENZA_OK && fake.resets == 2);
    t.history({3, 4, 5, 6});

    p.from = 4;
    p.total = 9;
    p.cancel_at = 5;
    p.seen.clear();
    p.shown.clear();
    fake.cancel_in_feed = true;
    assert(t.sync({3, 4, 5, 6, 7, 8, 9, 10, 11}) == RENZA_INTERRUPTED);
    assert((p.seen == std::vector<int>{4}) && (p.shown == std::vector<int>{5, 6}) && fake.restored.back() == 4);
    t.history({3, 4, 5, 6});
    assert(t.decode(7) == RENZA_ERROR && t.decode(RENZA_TOKEN_NONE) == RENZA_ERROR);

    p.from = p.cancel_at = 0;
    p.total = 2;
    p.seen.clear();
    assert(t.sync({9, 8}) == RENZA_INTERRUPTED);
    t.history({}, false);
    assert((p.seen == std::vector<int>{0}) && fake.ids.empty());

    p.cancel_at = 100;
    p.seen.clear();
    fake.feed_error = "fake feed failure";
    assert(t.sync({9, 8}) == RENZA_ERROR && std::strcmp(err, "fake feed failure") == 0);
    t.history({}, false);
}

void test_vision() {
    Session t;
    constexpr int count = 4;  // 1x1 merged grid, plus three marker rows
    renza_tokens prompt{};
    renza_tokens_push(&prompt, 2);
    renza_vision_embedding image{};
    image.rows = static_cast<float*>(std::calloc(count * kDim, sizeof(float)));
    assert(image.rows);
    image.rows[0 * kDim] = 0.5f;
    image.rows[1 * kDim] = -1.25f;
    image.rows[2 * kDim] = 2.0f;
    image.rows[3 * kDim] = -0.0f;
    image.token_count = count;
    image.grid_width = image.grid_height = 1;
    image.fingerprint[0] = 42;
    renza_vision_span span{};
    const auto append = [&] { return dsv41_prompt_append_vision(t.e, &prompt, &span, &image, err, sizeof err); };
    const auto sync = [&] { return dsv41_session_sync_multimodal(t.s, &prompt, &span, 1, err, sizeof err); };
    assert(append() == RENZA_ERROR && image.rows && prompt.len == 1 && !span.embedding.rows);
    assert(sync() == RENZA_ERROR && std::strcmp(err, "no vision encoder") == 0);
    fake.tower = true;
    assert(dsv41_engine_has_vision(t.e));
    assert(append() == RENZA_OK && span.token_start == 1 && span.embedding.token_count == count && !image.rows);
    renza_tokens_push(&prompt, 3);
    prompt.v[2] = 4;
    assert(sync() == RENZA_ERROR && std::strstr(err, "not a run of image tokens"));
    prompt.v[2] = kImageToken;
    assert(sync() == RENZA_OK);
    t.history({2, kImageToken, kImageToken, kImageToken, kImageToken, 3});
    assert(fake.images.empty());
    assert((fake.image_reads == std::vector<uint16_t>{0x3f00, 0xbfa0, 0x4000, 0x8000}));
    assert(renza_session_has_vision_state(t.s) && renza_session_vision_state_matches(t.s, &span, 1));
    assert(dsv41_session_save(t.s, "/unused", err, sizeof err) == RENZA_ERROR && fake.saves == 0);
    assert(std::strstr(err, "session with images"));

    renza_tokens_push(&prompt, 4);
    fake.image_reads.clear();
    assert(sync() == RENZA_OK && renza_session_reused(t.s) == 6 && fake.image_reads.empty());
    renza_tokens_push(&prompt, 5);
    renza_session_set_cancel(t.s, [](void*) { return true; }, nullptr);
    assert(sync() == RENZA_INTERRUPTED && fake.images.empty());
    assert(renza_session_pos(t.s) == 7 && renza_session_vision_state_matches(t.s, &span, 1));
    renza_session_set_cancel(t.s, nullptr, nullptr);

    // Image placeholder ids alone don't make a reusable prefix.
    ++span.embedding.fingerprint[0];
    assert(sync() == RENZA_OK && renza_session_reused(t.s) == 0 && fake.image_reads.size() == count);
    assert(renza_session_vision_state_matches(t.s, &span, 1));
    dsv41_session_rewind(t.s, 3);
    t.history({2, kImageToken, kImageToken}, false);
    assert(!renza_session_has_vision_state(t.s) && fake.ids.size() <= span.token_start);
    assert(sync() == RENZA_OK && renza_session_vision_state_matches(t.s, &span, 1));
    assert(t.sync({2, 4}) == RENZA_OK && !renza_session_has_vision_state(t.s));
    renza_vision_embedding_free(&span.embedding);
    renza_tokens_free(&prompt);
}

void test_decode_rewind() {
    Session t;
    assert(t.sync({2, 3, 4}) == RENZA_OK);
    t.sampling.seed = 0;
    assert(t.decode(RENZA_TOKEN_NONE) == 1 && t.out[0] == 8);
    t.history({2, 3, 4});
    assert(t.decode(RENZA_TOKEN_NONE) == RENZA_ERROR);
    fake.draft = {12, kEos, 14};
    fake.next = kEos;
    assert(t.decode(8) == 2 && t.out[0] == 12 && t.out[1] == kEos);
    assert((fake.verified == std::vector<int>{12}));
    assert((fake.counters == std::vector<uint64_t>{3, 4}));
    assert(fake.seeds[0] == fake.seeds[1] && (fake.repeats == std::vector<float>{1}));
    t.history({2, 3, 4, 8, 12});

    dsv41_session_rewind(t.s, 3);
    t.history({2, 3, 4});
    assert(t.decode(RENZA_TOKEN_NONE) == RENZA_ERROR);
    t.sampling.seed = 321;
    t.sampling.penalty_repeat = 1.2f;
    assert(t.decode(8, 4, 1) == 1 && t.out[0] == fake.sample);
    assert(fake.seeds.back() == 321 && fake.counters.back() == 4 && fake.repeats.back() == 1.2f);
    assert(t.decode(8, 1) == 1);
    dsv41_session_rewind(t.s, 4);
    t.history({2, 3, 4, 8}, false);
    assert(t.decode(9) == RENZA_ERROR);
    // The state still holds 2 3 4 8 8: the sync resumes from its checkpoint at 3.
    assert(t.sync({2, 3, 4, 8, 9, 10, 11, 12, 13}) == RENZA_OK);
    assert(renza_session_reused(t.s) == 3);
    assert(t.decode(14) == 1 && fake.counters.back() == 10);  // context forces a plain step
    assert(t.decode(15) == 1 && fake.counters.back() == 11);
    assert(t.decode(16) == RENZA_ERROR);

    assert(t.sync({2}) == RENZA_OK);
    fake.sample = -1;
    assert(t.decode(RENZA_TOKEN_NONE) == RENZA_ERROR);
    t.history({}, false);
    assert(t.sync({2}) == RENZA_OK);
    fake.feed_error = "an illegal memory access was encountered";
    assert(t.decode(8, 1) == RENZA_ENGINE_DEAD);
    fake.feed_error.clear();
    assert(t.sync({2}) == RENZA_ENGINE_DEAD);
}

void test_lookup_cool() {
    {
        Session t(16, {"--suffix-lookahead", "on"});
        assert(t.sync({kEos, 3, 4, 5, 6, 7, 9, kEos, 3, 4, 5, 6}) == RENZA_OK);
        assert(t.decode(RENZA_TOKEN_NONE) == 1 && t.out[0] == 8);
        // 7 instead of the sampled 8 completes the repeated suffix; only 9 precedes EOS.
        fake.next = kEos;
        assert(t.decode(7) == 2 && (fake.verified == std::vector<int>{9}));
    }
    Session t(16);
    assert(t.sync({2, 3, 4}) == RENZA_OK);
    // No drafts offered: the next round rests the drafter, the one after drafts again.
    assert(t.decode(5) == 1 && t.decode(6) == 1 && t.decode(7) == 1 && fake.draft_calls == 2);
    dsv41_session_rewind(t.s, 3);
    assert(t.decode(5) == 1 && fake.draft_calls == 3);
}

std::vector<char> contents(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    assert(f);
    return {std::istreambuf_iterator<char>(f), {}};
}

int load(Session& t, const std::vector<char>& data) {
    FILE* fp = std::tmpfile();
    assert(fp);
    constexpr char prefix[] = "prefix";
    assert(std::fwrite(prefix, sizeof prefix, 1, fp) == 1);
    assert(std::fwrite(data.data(), data.size(), 1, fp) == 1);
    assert(std::fseek(fp, sizeof prefix, SEEK_SET) == 0);
    const int rc = dsv41_session_load(t.s, fp, data.size(), err, sizeof err);
    if (rc == RENZA_OK) assert(std::ftell(fp) == (long) (sizeof prefix + data.size()));
    assert(std::fclose(fp) == 0);
    return rc;
}

bool same_identity(const renza_vision_span& a, const renza_vision_span& b) {
    const renza_vision_embedding &x = a.embedding, &y = b.embedding;
    return a.token_start == b.token_start && x.token_count == y.token_count && x.grid_width == y.grid_width &&
           x.grid_height == y.grid_height && std::memcmp(x.fingerprint, y.fingerprint, sizeof x.fingerprint) == 0 &&
           x.key == y.key;
}

bool same_tokens(const renza_tokens& a, const renza_tokens& b) {
    return a.len == b.len && std::equal(a.v, a.v + a.len, b.v);
}

void test_plan() {
    char path[] = "/tmp/renza-dsv41-png-XXXXXX";
    const int fd = mkstemp(path);
    assert(fd >= 0 && close(fd) == 0);
    png_image* png = png_create(53, 31, 3);
    assert(png);
    for (int i = 0; i < 53 * 31 * 3; ++i) png->data[i] = (uint8_t) (i * 7);
    assert(png_save(png, path) == 0);
    png_free(png);
    const std::vector<char> file = contents(path);
    assert(unlink(path) == 0);
    const auto* bytes = reinterpret_cast<const uint8_t*>(file.data());

    Session t;
    fake.tower = true;
    renza_vision_embedding encoded{};
    assert(dsv41_engine_vision_encode_memory(t.e, bytes, file.size(), &encoded, err, sizeof err) == RENZA_OK);
    renza_tokens appended{}, planned{}, from_cache{};
    for (renza_tokens* p : {&appended, &planned, &from_cache}) renza_tokens_push(p, 2);
    renza_vision_span by_rows{}, by_plan{}, by_cache{};
    assert(dsv41_prompt_append_vision(t.e, &appended, &by_rows, &encoded, err, sizeof err) == RENZA_OK);
    assert(by_rows.embedding.rows && by_rows.embedding.token_count > 4 && by_rows.embedding.key != 0);

    const uint8_t junk[] = {1, 2, 3};
    renza_vision_span untouched{};
    untouched.token_start = 7;
    assert(dsv41_prompt_plan_vision(t.e, &planned, &untouched, junk, sizeof junk, nullptr, err, sizeof err) ==
           RENZA_ERROR);
    assert(planned.len == 1 && untouched.token_start == 7 && untouched.embedding.token_count == 0);

    assert(dsv41_prompt_plan_vision(t.e, &planned, &by_plan, bytes, file.size(), nullptr, err, sizeof err) ==
           RENZA_OK);
    assert(!by_plan.embedding.rows && same_identity(by_plan, by_rows) && same_tokens(planned, appended));
    // A dead engine still plans: nothing the plan reads changes after open.
    assert(t.sync({2}) == RENZA_OK);
    fake.feed_error = "an illegal memory access was encountered";
    assert(t.decode(8, 1) == RENZA_ENGINE_DEAD);
    assert(dsv41_prompt_plan_vision(t.e, &from_cache, &by_cache, nullptr, 0, &by_rows.embedding, err, sizeof err) ==
           RENZA_OK);
    assert(!by_cache.embedding.rows && same_identity(by_cache, by_rows) && same_tokens(from_cache, appended));

    renza_vision_embedding_free(&by_rows.embedding);
    for (renza_tokens* p : {&appended, &planned, &from_cache}) renza_tokens_free(p);
}

void test_rowless() {
    constexpr int count = 4;
    Session t(16);
    fake.tower = true;
    std::vector<float> rows_a(count * kDim), rows_b(count * kDim);
    for (int r = 0; r < count; ++r) {
        rows_a[(size_t) r * kDim] = 1.0f + r;
        rows_b[(size_t) r * kDim] = 5.0f + r;
    }
    const auto image = [](uint32_t start, uint8_t mark, float* rows) {
        renza_vision_span span{};
        span.token_start = start;
        span.embedding.rows = rows;
        span.embedding.token_count = count;
        span.embedding.grid_width = span.embedding.grid_height = 1;
        span.embedding.fingerprint[0] = mark;
        return span;
    };
    const auto sync = [&](std::vector<int> ids, std::vector<renza_vision_span> spans) {
        renza_tokens prompt = {ids.data(), (int) ids.size(), (int) ids.size()};
        return dsv41_session_sync_multimodal(t.s, &prompt, spans.data(), spans.size(), err, sizeof err);
    };
    constexpr int I = kImageToken;
    renza_vision_span a = image(1, 1, rows_a.data()), b = image(7, 2, rows_b.data());
    renza_vision_span held_a = a;
    held_a.embedding.rows = nullptr;

    assert(sync({2, I, I, I, I, 3}, {a}) == RENZA_OK);
    fake.image_reads.clear();
    // The held picture without rows; only the new one is read.
    assert(sync({2, I, I, I, I, 3, 4, I, I, I, I, 5}, {held_a, b}) == RENZA_OK);
    assert(renza_session_reused(t.s) == 6 && (fake.image_reads == std::vector<uint16_t>{0x40a0, 0x40c0, 0x40e0, 0x4100}));
    t.history({2, I, I, I, I, 3, 4, I, I, I, I, 5});
}

void test_save_load() {
    Session t(6);
    char dir[] = "/tmp/renza-dsv41-slots-XXXXXX";
    assert(mkdtemp(dir));
    const std::string path = std::string(dir) + "/slot";
    const auto save = [&](const std::string& p) { return dsv41_session_save(t.s, p.c_str(), err, sizeof err); };
    assert(save(path) == RENZA_UNAVAILABLE);
    assert(t.sync({2, 3, 4}) == RENZA_OK);
    assert(save(path + "/missing") == RENZA_ERROR);
    assert(save(path) == RENZA_OK);
    const auto after_sync = contents(path);
    assert(save(path) == RENZA_OK && contents(path) == after_sync && fake.saves == 1);
    assert(t.decode(RENZA_TOKEN_NONE) == 1);
    assert(save(path) == RENZA_OK && fake.saves == 1 && contents(path) != after_sync);
    const auto after_none = contents(path);

    assert(load(t, after_sync) == RENZA_OK && !fake.has_logits);
    t.history({2, 3, 4});
    assert(t.decode(RENZA_TOKEN_NONE) == 1 && t.out[0] == 8 && fake.counters.back() == 3);
    assert(fake.restored.back() == 2 && fake.reads.back() == 1);
    t.history({2, 3, 4});
    assert(load(t, after_none) == RENZA_OK);
    assert(t.decode(RENZA_TOKEN_NONE) == RENZA_ERROR && t.decode(8) == 1);
    t.history({2, 3, 4, 8});

    assert(t.sync({2}) == RENZA_OK && save(path) == RENZA_OK);
    const auto one_token = contents(path);
    assert(load(t, one_token) == RENZA_OK && t.decode(RENZA_TOKEN_NONE) == 1 && fake.counters.back() == 1);
    t.history({2});

    auto oversized = after_sync;
    const uint64_t count = 7;
    constexpr size_t count_at = 2 * sizeof(uint64_t) + sizeof kIdentity;
    std::memcpy(oversized.data() + count_at, &count, sizeof count);
    const int loads = fake.loads;
    assert(load(t, oversized) == RENZA_ERROR && fake.loads == loads && std::strstr(err, "does not fit"));
    fake.load_failure = Fake::refuse;
    assert(load(t, after_sync) == RENZA_ERROR && fake.loads == loads + 1);
    t.history({2});
    fake.load_failure = Fake::late_failure;
    assert(load(t, after_sync) == RENZA_ERROR && fake.loads == loads + 2);
    t.history({}, false);

    assert(t.sync({2}) == RENZA_OK);
    dsv41_session_rewind(t.s, 0);
    t.history({});
    fake.load_failure = Fake::refuse;
    assert(load(t, after_sync) == RENZA_ERROR);
    t.history({});
    fake.load_failure = Fake::late_failure;
    assert(load(t, after_sync) == RENZA_ERROR);
    t.history({}, false);
    assert(t.sync({2, 3, 4}) == RENZA_OK);
    assert(unlink(path.c_str()) == 0 && rmdir(dir) == 0);
}

void test_load_refusals() {
    char dir[] = "/tmp/renza-dsv41-refusals-XXXXXX";
    assert(mkdtemp(dir));
    const std::string path = std::string(dir) + "/slot";
    std::vector<char> saved;
    {
        Session t;
        assert(t.sync({2, 3, 4}) == RENZA_OK && dsv41_session_save(t.s, path.c_str(), err, sizeof err) == RENZA_OK);
        saved = contents(path);
        constexpr size_t tail_bytes = 16;
        auto bad_magic = saved;
        bad_magic[saved.size() - tail_bytes] ^= 1;
        auto bad_id = saved;
        constexpr int32_t id = -1;
        std::memcpy(bad_id.data() + 3 * sizeof(uint64_t) + sizeof kIdentity, &id, sizeof id);
        assert(t.sync({5}) == RENZA_OK);
        assert(load(t, bad_magic) == RENZA_ERROR && std::strcmp(err, "invalid DeepSeek saved session") == 0);
        assert(load(t, bad_id) == RENZA_ERROR && std::strcmp(err, "saved token is outside the vocabulary") == 0);
        assert(fake.loads == 0);
        t.history({5});
    }
    {
        Session t(12, {"--experts", "3"});
        assert(t.sync({5}) == RENZA_OK);
        assert(load(t, saved) == RENZA_ERROR && fake.loads == 0);
        assert(std::strcmp(err, "the saved session is from a different DeepSeek configuration") == 0);
        t.history({5});
    }
    assert(unlink(path.c_str()) == 0 && rmdir(dir) == 0);
}

}  // namespace

int main() {
    setenv("STRATA_DS4_DSPARK_CUM", "0.5", 1);
    write_gguf();
    test_options();
    test_sync();
    test_vision();
    test_decode_rewind();
    test_lookup_cool();
    test_plan();
    test_rowless();
    test_save_load();
    test_load_refusals();
    assert(unlink(gguf) == 0);
    std::puts("renza-dsv41-adapter-tests: ok");
}

#endif
