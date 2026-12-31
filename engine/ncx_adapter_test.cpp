#include "strata-ncx/renza_ncx_file.hpp"
#include "renza_vision.h"

#define CHECK(cond) do { if (!(cond)) { \
    std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #cond); std::abort(); \
} } while (0)

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {

constexpr int kVocab = 128, kEos = 2, kChunk = 3, kWidth = 4;
struct Score { int id; float val; };
uint8_t model[] = {51, 52};
struct Fake {
    renza_ncx::Options options;
    renza_ncx::Layout layout{};
    renza_ncx::Ring ring{};
    renza_ncx::Transfer result = renza_ncx::Transfer::ok;
    std::vector<uint8_t> image, whole;  // as a file holds them: the last one moved, and what a whole copy holds
    renza_ncx::Copied copied;
    int from = 0;
    renza_ncx::Handle* handle = nullptr;
    bool encoder = false, loan = false, decline = false;
    int borrows = 0, releases = 0, plans = 0;
    renza_ncx::Pictures pictures;
    std::vector<int> positions;
    std::vector<float> rows;
    int installs = 0;
    bool mtp = true;
    std::vector<int> live, draft;
    std::vector<std::vector<int>> saved;
    std::vector<Score> scores;
    std::vector<uint64_t> draws;
    float top_p = 0, min_p = 0;
    int top_k = 0;
} fake;

// A DSA row depends on its own token alone, as the device's on the tokens
// up to it; the rows before `from` are left as the image has them.
void fill(uint8_t* data, const std::vector<int>& ids, bool ring, int from) {
    const size_t n = ids.size();
    const int arrays = 3 * fake.layout.dsa_layers;
    int part = 0;
    renza_ncx::image_parts(fake.layout, n, ring, [&](uint64_t at, uint64_t bytes) {
        const size_t row = part > 0 && part <= arrays ? bytes / n : 0;
        for (size_t i = row * from; i < bytes; ++i) data[at + i] = (uint8_t)(part + i + ids[row ? i / row : i % n]);
        if (part++ > arrays) data[at] = fake.scores.empty() ? 0 : fake.scores.front().id;
    });
}

std::vector<uint8_t> packed(const uint8_t* data, size_t n, bool ring, uint64_t* hidden = nullptr) {
    std::vector<uint8_t> out;
    renza_ncx::image_parts(fake.layout, n, ring, [&](uint64_t at, uint64_t bytes) {
        out.insert(out.end(), data + at, data + at + bytes);
        if (hidden) *hidden = at;
    });
    return out;
}

void rows_rewritten() { fake.copied.rows = std::min(fake.copied.rows, (int)fake.live.size()); }

} // namespace

namespace renza_ncx {

struct Handle {};

Handle* open(const Options& opt, Info& info, bool& started, std::string&) {
    started = true;
    fake = {};
    fake.options = opt;
    info = {kVocab, 3072, 40, opt.ctx, opt.tmax > 0 ? opt.tmax : kChunk, opt.spec_arg ? kWidth : 1};
    info.model = {model, sizeof model};
    info.layout = {"fake", (uint32_t)opt.ctx, kVocab, 3072, 2, 1, 4, 8, 4, 2, 3, 4, 32, 4,
                   opt.kv == "q8" ? 1u : 0u, opt.kv == "q8" ? 34u : 64u, opt.spec_arg ? 4u : 0u};
    fake.layout = info.layout;
    fake.handle = new Handle;
    return fake.handle;
}
void close(Handle* h) {
    CHECK(!fake.encoder && !fake.loan && fake.handle == h);
    delete h;
    fake.handle = nullptr;
}
void reset(Handle&) {
    fake.pictures.clear();
    fake.live.clear();
    fake.saved.clear();
    rows_rewritten();
}

Transfer end_request(Handle&, Ring& ring) {
    ring = {};
    const auto pos = (uint32_t)fake.live.size() - 1;
    if (fake.layout.window && fake.mtp && pos) ring = {1, pos, pos - std::min(pos, fake.layout.window), pos};
    return Transfer::ok;
}

Transfer capture(Handle&, const std::vector<int>& ids, Ring ring, uint8_t* data, uint64_t image) {
    if (ids != fake.live) return Transfer::failed;
    fake.from = fake.copied.from(image);
    fill(data, ids, ring.valid, fake.from);
    fake.image = packed(data, ids.size(), ring.valid);
    std::vector<uint8_t> whole(image_bytes(fake.layout));
    fill(whole.data(), ids, ring.valid, 0);
    fake.whole = packed(whole.data(), ids.size(), ring.valid);
    fake.copied = fake.result == Transfer::ok ? Copied{image, (int)ids.size()} : Copied{};
    return fake.result;
}

Transfer install(Handle& h, const std::vector<int>& ids, Ring ring, const uint8_t* data, bool pending, uint64_t image) {
    ++fake.installs;
    reset(h);
    if (fake.result != Transfer::ok) return fake.result;
    fake.live = ids;
    fake.ring = ring;
    fake.copied = {image, (int)ids.size()};
    uint64_t hidden = 0;
    fake.image = packed(data, ids.size(), ring.valid, &hidden);
    if (pending) fake.scores = {{data[hidden], 1}};
    return Transfer::ok;
}

bool rewind(Handle&, int pos) {
    for (const auto& saved : fake.saved) {
        if ((int)saved.size() == pos) {
            fake.live = saved;
            rows_rewritten();
            while (!fake.pictures.empty() && fake.pictures.back().end > pos) fake.pictures.pop_back();
            return true;
        }
    }
    return false;
}

alignas(256) static uint8_t block[256];
void* borrow(void* context, size_t bytes) {
    CHECK(context == fake.handle && bytes == sizeof block && !fake.loan);
    ++fake.borrows;
    if (fake.decline) return nullptr;
    fake.loan = true;
    return block;
}
void release(void* context, void* device, size_t bytes) {
    CHECK(context == fake.handle && device == block && bytes == sizeof block && fake.loan);
    fake.loan = false;
    ++fake.releases;
}

int begin(Handle& h, const int* ids, int n, Pictures pictures) {
    CHECK(!fake.loan);
    if (!fake.options.cache()) reset(h);
    const int limit = reuse_limit(fake.pictures, pictures, n);
    const auto matches = [&](const auto& v) { return (int)v.size() <= limit && std::equal(v.begin(), v.end(), ids); };
    if (!matches(fake.live)) fake.live.clear();
    for (const auto& saved : fake.saved)
        if (saved.size() > fake.live.size() && matches(saved)) fake.live = saved;
    std::erase_if(fake.saved, [](const auto& v) { return v.size() > fake.live.size(); });
    rows_rewritten();
    fake.pictures = std::move(pictures);
    fake.rows.clear();
    fake.positions.clear();
    return (int)fake.live.size();
}
void image_line(Handle&, int pos, const float* rows, int width) {
    for (int i = 0; i < width; ++i) fake.positions.push_back(pos + i);
    fake.rows.insert(fake.rows.end(), rows, rows + (size_t)width * fake.layout.dim);
}
int feed(Handle&, const int* ids, int n) {
    const int pos = (int)fake.live.size();
    fake.live.insert(fake.live.end(), ids + pos, ids + std::min(n, pos + kChunk));
    return (int)fake.live.size();
}
int finish(Handle& h, bool interrupted) {
    if (!interrupted) fake.saved.push_back(fake.live);
    else if (!fake.options.cache()) reset(h);
    else if (cuts_picture(fake.pictures, fake.live.size())) {
        if (fake.saved.empty()) reset(h);
        else fake.live = fake.saved.back();
    }
    while (!fake.pictures.empty() && fake.pictures.back().end > (int)fake.live.size()) fake.pictures.pop_back();
    rows_rewritten();
    return (int)fake.live.size();
}

int window(Handle&, int token, int budget, float, const Draw& draw) {
    fake.live.push_back(token);
    for (int i = 0;; ++i) {
        const int id = draw(i);
        if (id == kEos || i + 1 == budget || i == (int)fake.draft.size() || fake.draft[i] != id) return i + 1;
        fake.live.push_back(id);
    }
}

// Stand in for the GPU shortlist with scripted logits. The production
// adapter supplies the history, penalties, normalized filters and row RNG.
int pick(Handle&, int, float temp, float top_p, float min_p, int top_k,
         const std::vector<Occurrence>& recent, Penalties penalties, std::mt19937_64& rng) {
    fake.top_p = top_p;
    fake.top_k = top_k;
    fake.min_p = min_p;
    auto scores = fake.scores;
    for (auto& [id, score] : scores)
        for (auto entry : recent)
            if (entry.id == id) score = penalties.apply(score, entry.count);
    const int keep = filter(scores.data(), (int)scores.size(), top_p, min_p, top_k);
    if (temp <= 0) return scores.front().id;
    auto copy = rng;
    fake.draws.push_back(copy());
    std::vector<double> weights;
    for (int i = 0; i < keep; ++i) weights.push_back(std::exp((scores[i].val - scores.front().val) / temp));
    return scores[std::discrete_distribution<int>(weights.begin(), weights.end())(rng)].id;
}

} // namespace renza_ncx

struct renza_mistral5_vision {};

renza_mistral5_vision* renza_mistral5_vision_open(const char* path, bool gpu, char*, size_t) {
    CHECK(gpu && fake.handle && fake.options.model == path && fake.options.vision);
    fake.encoder = true;
    return new renza_mistral5_vision;
}

void renza_mistral5_vision_close(renza_mistral5_vision* enc) {
    CHECK(fake.encoder && fake.handle && !fake.loan);
    fake.encoder = false;
    delete enc;
}

// The fake image {w, h, color}: what both entries report, rows aside.
static void describe(const uint8_t* src, renza_vision_rows* out) {
    out->grid_width = src[0];
    out->grid_height = src[1];
    out->token_count = (src[0] + 1) * src[1];
    out->embd_dim = fake.layout.dim;
    out->fingerprint[0] = 1;
    out->fingerprint[7] = 2;
    out->fingerprint[31] = src[2];
}

extern "C" bool renza_mistral5_vision_plan(const renza_mistral5_vision*, const uint8_t* src, size_t len,
                                           renza_vision_rows* out, char* err, size_t cap) {
    CHECK(fake.encoder && !fake.loan);
    ++fake.plans;
    *out = {};
    if (len != 3) {
        std::snprintf(err, cap, "undecodable");
        return false;
    }
    describe(src, out);
    return true;
}

bool renza_mistral5_vision_encode(const renza_mistral5_vision*, const uint8_t* src, size_t len,
                                 const renza_vision_lender* lender, renza_vision_rows* out, char* err, size_t cap) {
    CHECK(fake.encoder && len == 3 && lender);
    const size_t bytes = sizeof renza_ncx::block;
    void* device = lender->borrow(lender->context, bytes);
    if (!device) {
        std::snprintf(err, cap, "no slots");
        return false;
    }
    lender->release(lender->context, device, bytes);
    if (!src[2]) {
        std::snprintf(err, cap, "projection failed");
        return false;
    }
    describe(src, out);
    const size_t n = out->token_count * out->embd_dim;
    out->rows = static_cast<float*>(std::malloc(n * sizeof(float)));
    for (size_t i = 0; i < n; ++i) out->rows[i] = (float)(src[2] * 100000 + i);
    return true;
}

#ifdef RENZA_NCX_ADAPTER_TEST_MAIN
#include "ncx_adapter.h"
#include "gguf.h"
#include <cstring>
#include <unistd.h>

namespace {

char gguf[] = "/tmp/renza-ncx-gguf-XXXXXX";
char err[256];

void write_gguf() {
    const int fd = mkstemp(gguf);
    CHECK(fd >= 0);
    FILE* fp = fdopen(fd, "wb");
    CHECK(fp);
    const auto number = [fp](auto v) { CHECK(std::fwrite(&v, sizeof(v), 1, fp) == 1); };
    const auto string = [fp, &number](const std::string& s) {
        number((uint64_t)s.size());
        CHECK(std::fwrite(s.data(), 1, s.size(), fp) == s.size());
    };
    CHECK(std::fwrite("GGUF", 1, 4, fp) == 4);
    number(uint32_t{3}); number(uint64_t{0}); number(uint64_t{5});
    string("general.architecture"); number(uint32_t{GGUF_VALUE_STRING}); string("mistral5");
    string("tokenizer.ggml.pre"); number(uint32_t{GGUF_VALUE_STRING}); string("tekken");
    string("tokenizer.ggml.tekken_special_count"); number(uint32_t{GGUF_VALUE_UINT32}); number(uint32_t{64});
    string("tokenizer.ggml.tokens"); number(uint32_t{GGUF_VALUE_ARRAY}); number(uint32_t{GGUF_VALUE_STRING});
    number(uint64_t{kVocab});
    string("<unk>"); string("<s>"); string("</s>"); string("[INST]"); string("[/INST]");
    string("[IMG]"); string("[IMG_BREAK]"); string("[IMG_END]");
    for (int i = 8; i < kVocab; ++i) string(std::to_string(i));
    string("tokenizer.ggml.merges"); number(uint32_t{GGUF_VALUE_ARRAY}); number(uint32_t{GGUF_VALUE_STRING});
    number(uint64_t{0});
    CHECK(std::fclose(fp) == 0);
}

renza_engine_options options() {
    renza_engine_options o;
    renza_engine_options_init(&o);
    o.native_gguf = gguf;
    return o;
}

void test_options() {
    renza_engine* e = nullptr;
    bool started = false;
    auto o = options();
    const auto open = [&] { return ncx_engine_open(&e, &o, &started, err, sizeof err); };
#define REFUSE(field, value) o = options(); o.field = value; \
    CHECK(open() == RENZA_ERROR && !e && !started && std::strstr(err, #field))
    REFUSE(pack_dir, "pack");
    REFUSE(ple_gguf, "ple");
    REFUSE(expert_profile, "profile");
    REFUSE(expert_cache, RENZA_OPTION_AUTO);
    REFUSE(spec, 2);
    REFUSE(spec_min_p, 0.1);
    REFUSE(mtp_dir, "draft");
    REFUSE(kv, "int8");
    REFUSE(kv_resident, 1);
    REFUSE(mmproj, "tower");
    REFUSE(pcie_frac, 0.5);
    REFUSE(pool_workers, 4);
    REFUSE(prompt_cache, 1);
    REFUSE(max_context, RENZA_OPTION_AUTO);
    REFUSE(vram_reserve_mib, RENZA_OPTION_AUTO);
#undef REFUSE
    o = options();
    const char* bad[] = {"--predict", "1,2", "--ctx"};
    o.extra_args = bad;
    o.n_extra_args = 2;
    CHECK(open() == RENZA_ERROR && !started && std::strstr(err, "--predict"));
    o.extra_args = bad + 2;
    o.n_extra_args = 1;
    CHECK(open() == RENZA_ERROR && !started && std::strstr(err, "needs a value"));
    o = options();
    o.prefill_chunk = RENZA_OPTION_AUTO;
    CHECK(open() == RENZA_OK && started);
    CHECK(fake.options.model == gguf && fake.options.dmtp_path.empty() && fake.options.spec_arg == 1);
    CHECK(fake.options.ctx == 8192 && fake.options.tmax == -1 && fake.options.max_ckpts_arg == 12);
    CHECK(ncx_engine_spec(e) == kWidth && ncx_engine_prefill_chunk(e) == kChunk);
    CHECK(renza_engine_model_family(e) == RENZA_MODEL_MISTRAL5 && renza_engine_model_id(e) == 8);
    CHECK(ncx_engine_vocab_size(e) == kVocab && ncx_engine_layer_count(e) == 40 && ncx_engine_embd_dim(e) == 3072);
    CHECK(renza_engine_token_eos(e) == kEos && !ncx_engine_has_vision(e));
    renza_vision_embedding image{};
    image.key = 12;
    const uint8_t bytes[] = {1};
    CHECK(ncx_engine_vision_encode_memory(e, bytes, 1, &image, err, sizeof err) == RENZA_ERROR && !image.key);
    ncx_engine_close(e);

    o.max_context = 16;
    o.prefill_chunk = 8;
    o.vram_reserve_mib = 42;
    const char* args[] = {"--ctx", "32", "--dmtp5", "other", "--cpu-experts", "3", "--kv", "q8",
                          "--max-ckpts", "4", "--vram-gib", "20.5", "--ram-gib", "30", "--tmax", "16", "--vram-reserve", "0.5"};
    o.extra_args = args;
    o.n_extra_args = (int)std::size(args) - 4;
    CHECK(open() == RENZA_OK);
    CHECK(fake.options.ctx == 32 && fake.options.tmax == 8 && fake.options.reserve_mib == 42);
    CHECK(fake.options.kv == "q8" && fake.options.cpu_experts_arg == 3 && fake.options.dmtp_path == "other");
    CHECK(fake.options.max_ckpts_arg == 4 && fake.options.vram_cap == 20.5 && fake.options.ram_gib_arg == 30);
    ncx_engine_close(e);
    o.n_extra_args += 4;
    CHECK(open() == RENZA_OK && ncx_engine_prefill_chunk(e) == 16 && fake.options.reserve_mib == 512);
    ncx_engine_close(e);
}

struct Session {
    renza_engine* e = nullptr;
    renza_session* s = nullptr;
    renza_sampling r{};
    int out[kWidth]{};

    explicit Session(int ctx = 16, std::vector<const char*> args = {}) {
        auto o = options();
        o.extra_args = args.data();
        o.n_extra_args = (int)args.size();
        o.max_context = ctx;
        bool started = false;
        CHECK(ncx_engine_open(&e, &o, &started, err, sizeof err) == RENZA_OK);
        CHECK(ncx_session_create(&s, e, ctx + 1, err, sizeof err) == RENZA_ERROR && !s);
        CHECK(ncx_session_create(&s, e, ctx, err, sizeof err) == RENZA_OK);
        renza_session* other = nullptr;
        CHECK(ncx_session_create(&other, e, ctx, err, sizeof err) == RENZA_ERROR && !other);
        history({}, false);
    }
    ~Session() {
        ncx_session_free(s);
        ncx_engine_close(e);
    }
    void history(std::initializer_list<int> want, bool valid = true) const {
        const auto* t = renza_session_tokens(s);
        CHECK(renza_session_pos(s) == (int)want.size() && std::equal(want.begin(), want.end(), t->v));
        CHECK(renza_session_checkpoint_valid(s) == valid);
        if (valid) CHECK(std::equal(want.begin(), want.end(), fake.live.begin(), fake.live.end()));
    }
    int sync(std::vector<int> p) {
        renza_tokens t{p.data(), (int)p.size(), (int)p.size()};
        return ncx_session_sync(s, &t, err, sizeof err);
    }
    int decode(int token, int budget = kWidth, int cap = kWidth) {
        return ncx_session_decode(s, token, &r, budget, out, cap, err, sizeof err);
    }
};

void test_sync() {
    Session t;
    struct Progress {
        renza_session* s;
        std::vector<int> done;
        int cancel_at;
    } p{t.s, {}, 6};
    renza_session_set_progress(t.s, [](void* ud, int done, int total) {
        auto& p = *static_cast<Progress*>(ud);
        CHECK(total == 7 && renza_session_pos(p.s) == done && !renza_session_checkpoint_valid(p.s));
        CHECK((int)fake.live.size() == done && std::equal(fake.live.begin(), fake.live.end(), renza_session_tokens(p.s)->v));
        if (p.done.empty()) CHECK(renza_session_reused(p.s) == done);
        p.done.push_back(done);
    }, &p);
    renza_session_set_cancel(t.s, [](void* ud) {
        auto& p = *static_cast<Progress*>(ud);
        return p.done.back() >= p.cancel_at;
    }, &p);
    const std::vector<int> prompt{1, 3, 5, 6, 7, 8, 4};
    CHECK(t.sync(prompt) == RENZA_INTERRUPTED && (p.done == std::vector<int>{0, 3, 6}));
    t.history({1, 3, 5, 6, 7, 8});
    CHECK(t.decode(RENZA_TOKEN_NONE) == RENZA_ERROR && t.decode(3) == RENZA_ERROR);
    p.done.clear();
    p.cancel_at = 9;
    CHECK(t.sync(prompt) == RENZA_OK && (p.done == std::vector<int>{6, 7}));
    p.done.clear();
    CHECK(t.sync(prompt) == RENZA_OK && (p.done == std::vector<int>{7}));
    CHECK(t.sync({kVocab}) == RENZA_ERROR && t.sync({}) == RENZA_ERROR);
    t.history({1, 3, 5, 6, 7, 8, 4});
    p.done.clear();
    p.cancel_at = 0;
    CHECK(t.sync({8, 7, 6, 5, 4, 3, 2}) == RENZA_INTERRUPTED && p.done.front() == 0);
    t.history({}, false);
    renza_session_set_cancel(t.s, nullptr, nullptr);
    renza_session_set_progress(t.s, nullptr, nullptr);
    CHECK(t.sync({3, 5}) == RENZA_OK && t.sync({3, 5, 7}) == RENZA_OK);
    CHECK(t.sync({3, 5, 8}) == RENZA_OK && renza_session_reused(t.s) == 2);
    t.history({3, 5, 8});
    ncx_session_invalidate(t.s);
    t.history({}, false);
    CHECK(t.sync({3, 5, 8}) == RENZA_OK && !renza_session_reused(t.s));
}

void test_windows() {
    Session t(10);
    CHECK(t.sync({3, 4}) == RENZA_OK);
    fake.scores = {{7, 3}, {8, 1}};
    CHECK(t.decode(RENZA_TOKEN_NONE, 0) == RENZA_ERROR && t.decode(kVocab) == RENZA_ERROR);
    CHECK(t.decode(RENZA_TOKEN_NONE) == 1 && t.out[0] == 7);
    t.history({3, 4});
    CHECK(t.decode(RENZA_TOKEN_NONE) == RENZA_ERROR && t.decode(7, 1, 0) == RENZA_ERROR);
    fake.draft = {7, 8, 7};
    CHECK(t.decode(6) == 2 && t.out[0] == 7 && t.out[1] == 7);
    t.history({3, 4, 6, 7});
    fake.draft = {7, 7, 7};
    CHECK(t.decode(7, 2) == 2 && t.decode(7, 4, 1) == 1);
    t.history({3, 4, 6, 7, 7, 7, 7});
    CHECK(t.decode(7) == 1 && t.decode(7) == 1 && t.decode(7) == RENZA_ERROR);
    ncx_session_rewind(t.s, 2);
    t.history({3, 4});
    CHECK(t.decode(RENZA_TOKEN_NONE) == RENZA_ERROR);
    fake.scores = {{7, 3}, {kEos, 2}};
    t.r.penalty_last_n = 2;
    t.r.penalty_repeat = 2;
    fake.draft = {7, kEos, 7};
    CHECK(t.decode(6) == 2 && t.out[0] == 7 && t.out[1] == kEos);
    t.history({3, 4, 6, 7});
    ncx_session_rewind(t.s, 3);
    t.history({3, 4, 6}, false);
    CHECK(t.decode(9) == RENZA_ERROR);
    CHECK(t.sync({3, 4, 6, 9}) == RENZA_OK && renza_session_reused(t.s) == 2);
    ncx_session_rewind(t.s, -1);
    t.history({}, false);
}

void test_sampling() {
    Session t;
    fake.scores = {{7, -1}, {8, -3.4f}};
    t.r.penalty_last_n = 3;
    t.r.penalty_repeat = 2;
    t.r.penalty_freq = 0.5f;
    t.r.penalty_present = 0.5f;
    CHECK(t.sync({7, 7, 6, 7}) == RENZA_OK && t.decode(RENZA_TOKEN_NONE) == 1 && t.out[0] == 8);
    CHECK(t.decode(9) == 1 && t.out[0] == 7);

    t.r = {};
    t.r.temperature = 1;
    t.r.min_p = 0.05f;
    t.r.seed = 123456789012345ULL;
    fake.scores = {{6, 1.1f}, {7, 1.2f}, {8, 1.3f}};
    CHECK(t.sync({3, 4}) == RENZA_OK);
    std::vector<int> plain;
    int token = RENZA_TOKEN_NONE;
    for (int i = 0; i < kWidth + 1; ++i) {
        CHECK(t.decode(token) == 1);
        plain.push_back(token = t.out[0]);
    }
    CHECK(fake.top_p == 1 && fake.top_k == 512 && fake.min_p == 0.05f);
    const auto draws = fake.draws;
    CHECK(draws[0] != draws[1]);
    fake.draws.clear();
    CHECK(t.sync({3, 4}) == RENZA_OK && t.decode(RENZA_TOKEN_NONE) == 1 && t.out[0] == plain[0]);
    fake.draft.assign(plain.begin() + 1, plain.end() - 1);
    CHECK(t.decode(t.out[0]) == kWidth && std::equal(plain.begin() + 1, plain.end(), t.out));
    CHECK(fake.draws == draws);
    CHECK(t.sync({3, 4, plain[0], plain[1]}) == RENZA_OK && t.decode(RENZA_TOKEN_NONE) == 1);
    CHECK(fake.draws.back() == draws[2]);
    t.r.seed = 0;
    t.r.top_k = 3;
    t.r.top_p = 0.9f;
    CHECK(t.decode(5, 1) == 1 && fake.top_k == 3 && fake.top_p == 0.9f);
    const auto clock_draw = fake.draws.back();
    ncx_session_rewind(t.s, 4);
    CHECK(t.decode(5, 1) == 1 && fake.draws.back() == clock_draw);

    t.r.top_k = 1024;
    CHECK(t.decode(5, 1) == 1 && fake.top_k == 512);
    std::vector<Score> tied;
    for (int id = 2048; id >= 0; --id) tied.push_back({id, 1});
    CHECK(renza_ncx::filter(tied.data(), (int)tied.size(), 1, 0.05f, fake.top_k) == 512 && tied[511].id == 511);

    Score candidates[] = {{6, 0}, {4, 1}, {3, 1}, {9, -1}};
    CHECK(renza_ncx::filter(candidates, 4, 1, 0, 3) == 3 && candidates[0].id == 3);
    CHECK(renza_ncx::filter(candidates, 4, 1, 0.4f, 4) == 2);
    CHECK(renza_ncx::filter(candidates, 4, 0.9f, 0, 4) == 3);
    CHECK(renza_ncx::filter(candidates, 4, 0.4f, 0.4f, 4) == 2);
}

using Bytes = std::vector<uint8_t>;

Bytes read_file(const char* path) {
    FILE* fp = std::fopen(path, "rb");
    CHECK(fp && std::fseek(fp, 0, SEEK_END) == 0);
    const long n = std::ftell(fp);
    CHECK(n > 0);
    std::rewind(fp);
    Bytes data(n);
    CHECK(std::fread(data.data(), 1, n, fp) == (size_t)n && std::fclose(fp) == 0);
    return data;
}

int load(Session& t, const Bytes& data, uint64_t bytes, bool trailer = true) {
    FILE* fp = std::tmpfile();
    CHECK(fp && std::fputs("KVC", fp) >= 0 && std::fwrite(data.data(), 1, data.size(), fp) == data.size());
    if (trailer) CHECK(std::fputc('!', fp) != EOF);
    CHECK(std::fseek(fp, 3, SEEK_SET) == 0);
    const int rc = ncx_session_load(t.s, fp, bytes, err, sizeof err);
    if (rc == RENZA_OK) CHECK(std::ftell(fp) == (long)bytes + 3 && std::fgetc(fp) == '!');
    CHECK(std::fclose(fp) == 0);
    return rc;
}

void test_files() {
    using renza_ncx::Header;
    const std::string file = std::string(gguf) + ".ncx";
    const char* path = file.c_str();
    ncx_snapshot* snap = nullptr;
    CHECK(ncx_snapshot_bytes(nullptr) == 0);
    ncx_snapshot_free(nullptr);
    Bytes saved, image;
    {
        Session t;
        CHECK(ncx_session_save(t.s, path, err, sizeof err) == RENZA_UNAVAILABLE && access(path, F_OK) != 0);
        CHECK(ncx_session_capture(t.s, &snap, err, sizeof err) == RENZA_UNAVAILABLE && !snap);
        CHECK(t.sync({1, 3, 5, 6, 7, 8, 4}) == RENZA_OK);
        fake.scores = {{9, 1}};
        CHECK(ncx_session_save(t.s, path, err, sizeof err) == RENZA_OK);
        saved = read_file(path);
        image = fake.image;
        CHECK(saved.size() == sizeof(Header) + 7 * sizeof(int) + image.size() + sizeof(uint64_t));
        CHECK(std::equal(image.begin(), image.end(), saved.begin() + sizeof(Header) + 7 * sizeof(int)));
        CHECK(ncx_session_capture(t.s, &snap, err, sizeof err) == RENZA_OK && ncx_snapshot_bytes(snap) >= saved.size());
        CHECK(t.decode(RENZA_TOKEN_NONE) == 1 && t.out[0] == 9);
        CHECK(t.sync({4, 3}) == RENZA_OK);
        fake.scores = {{11, 1}};
        renza_vision_span span{};
        span.embedding.token_count = 1;
        renza_session_set_test_images(t.s, &span, 1);
        CHECK(ncx_session_save(t.s, path, err, sizeof err) == RENZA_ERROR && read_file(path) == saved);
        CHECK(ncx_session_capture(t.s, &snap, err, sizeof err) == RENZA_ERROR && snap);
        t.history({4, 3});
        renza_session_set_test_images(t.s, nullptr, 0);
        const std::string impossible = file + "/missing";
        CHECK(ncx_session_save(t.s, impossible.c_str(), err, sizeof err) == RENZA_ERROR);
        CHECK(ncx_snapshot_write(snap, impossible.c_str(), err, sizeof err) == RENZA_ERROR);
        t.history({4, 3});
        CHECK(load(t, saved, saved.size()) == RENZA_OK && fake.image == image);
        t.history({1, 3, 5, 6, 7, 8, 4});
        CHECK(fake.ring.valid && fake.ring.pos == 6 && fake.ring.low == 2 && fake.ring.high == 6);
        CHECK(t.decode(RENZA_TOKEN_NONE) == 1 && t.out[0] == 9);
        CHECK(t.decode(9) == 1 && ncx_session_save(t.s, path, err, sizeof err) == RENZA_OK);
        const auto generated = read_file(path);
        CHECK(t.sync({4, 3}) == RENZA_OK);
        CHECK(load(t, generated, generated.size()) == RENZA_OK && t.decode(RENZA_TOKEN_NONE) == RENZA_ERROR);
        t.history({1, 3, 5, 6, 7, 8, 4, 9});
        CHECK(t.decode(7) == 1);
    }
    // Snapshot-only I/O has no engine or current request to borrow from.
    fake = {};
    CHECK(ncx_snapshot_write(snap, path, err, sizeof err) == RENZA_OK && read_file(path) == saved);
    CHECK(unlink(path) == 0);
    {
        Session t;
        CHECK(t.sync({6, 3}) == RENZA_OK);
        fake.scores = {{17, 1}};
        const auto refuse = [&](const Bytes& data, uint64_t count, bool trailer = true) {
            CHECK(load(t, data, count, trailer) == RENZA_ERROR && err[0] && fake.installs == 0);
            t.history({6, 3});
        };
        refuse(saved, sizeof(Header) - 1);
        refuse(saved, saved.size() - 1);
        refuse(saved, saved.size() + 1);
        refuse(saved, UINT64_MAX);
        for (size_t n : {sizeof(Header) - 1, sizeof(Header) + 1, saved.size() / 2, saved.size() - 1})
            refuse(Bytes(saved.begin(), saved.begin() + n), saved.size(), false);
        for (size_t at : {offsetof(Header, magic), offsetof(Header, version), offsetof(Header, tokens),
                          offsetof(Header, binding), offsetof(Header, pending), offsetof(Header, decodable),
                          offsetof(Header, mtp), offsetof(Header, sections), sizeof(Header), saved.size() / 2,
                          saved.size() - 1}) {
            Bytes bad = saved;
            bad[at] ^= 0xff;
            refuse(bad, bad.size());
        }
        CHECK(t.decode(RENZA_TOKEN_NONE) == 1 && t.out[0] == 17);
        CHECK(ncx_session_install(t.s, snap, err, sizeof err) == RENZA_OK && fake.image == image);
        CHECK(t.decode(RENZA_TOKEN_NONE) == 1 && t.out[0] == 9);
        ncx_session_free(t.s);
        CHECK(ncx_session_create(&t.s, t.e, 5, err, sizeof err) == RENZA_OK);
        CHECK(t.sync({3}) == RENZA_OK);
        CHECK(load(t, saved, saved.size()) == RENZA_ERROR && std::strstr(err, "fit"));
        CHECK(ncx_session_install(t.s, snap, err, sizeof err) == RENZA_ERROR && std::strstr(err, "fit"));
        t.history({3});
    }
    for (bool different_model : {false, true}) {
        model[1] += different_model;
        Session t(16, {"--kv", different_model ? "bf16" : "q8"});
        model[1] -= different_model;
        CHECK(t.sync({6, 3}) == RENZA_OK);
        CHECK(load(t, saved, saved.size()) == RENZA_ERROR && std::strstr(err, "configuration"));
        CHECK(ncx_session_install(t.s, snap, err, sizeof err) == RENZA_ERROR && fake.installs == 0);
        t.history({6, 3});
    }
    {
        Session t;
        CHECK(t.sync({3, 5}) == RENZA_OK);
        fake.result = renza_ncx::Transfer::failed;
        CHECK(load(t, saved, saved.size()) == RENZA_ERROR);
        t.history({}, false);
        CHECK(t.sync({3}) == RENZA_OK);
        CHECK(ncx_session_install(t.s, snap, err, sizeof err) == RENZA_ERROR);
        t.history({}, false);
        fake.result = renza_ncx::Transfer::ok;
        CHECK(ncx_session_install(t.s, snap, err, sizeof err) == RENZA_OK);
        CHECK(t.decode(RENZA_TOKEN_NONE) == 1 && t.out[0] == 9);
        fake.mtp = false;
        CHECK(ncx_session_capture(t.s, &snap, err, sizeof err) == RENZA_OK);
        CHECK(t.sync({4, 8}) == RENZA_OK);
        CHECK(ncx_session_install(t.s, snap, err, sizeof err) == RENZA_OK && !fake.ring.valid);
        t.history({1, 3, 5, 6, 7, 8, 4});
        CHECK(t.decode(RENZA_TOKEN_NONE) == RENZA_ERROR && t.decode(9) == 1);
        fake.result = renza_ncx::Transfer::failed;
        CHECK(ncx_session_capture(t.s, &snap, err, sizeof err) == RENZA_ERROR && !snap);
        t.history({1, 3, 5, 6, 7, 8, 4, 9});
        CHECK(t.decode(5) == 1);
        fake.result = renza_ncx::Transfer::dead;
        CHECK(load(t, saved, saved.size()) == RENZA_ENGINE_DEAD);
        t.history({}, false);
        CHECK(t.sync({3}) == RENZA_ENGINE_DEAD && t.decode(5) == RENZA_ENGINE_DEAD);
        CHECK(ncx_session_save(t.s, path, err, sizeof err) == RENZA_ENGINE_DEAD && access(path, F_OK) != 0);
        CHECK(ncx_session_capture(t.s, &snap, err, sizeof err) == RENZA_ENGINE_DEAD && !snap);
        CHECK(ncx_session_install(t.s, snap, err, sizeof err) == RENZA_ENGINE_DEAD);
    }
}

void test_interrupted_snapshot() {
    Session t;
    renza_session_set_cancel(t.s, [](void*) { return !fake.live.empty(); }, nullptr);
    CHECK(t.sync({1, 3, 7, 8, 9}) == RENZA_INTERRUPTED);
    ncx_snapshot* snap = nullptr;
    CHECK(ncx_session_capture(t.s, &snap, err, sizeof err) == RENZA_OK);
    ncx_session_invalidate(t.s);
    CHECK(ncx_session_capture(t.s, &snap, err, sizeof err) == RENZA_UNAVAILABLE && snap);
    CHECK(ncx_session_install(t.s, snap, err, sizeof err) == RENZA_OK);
    ncx_snapshot_free(snap);
    t.history({1, 3, 7});
    CHECK(t.decode(RENZA_TOKEN_NONE) == RENZA_ERROR && t.decode(9) == RENZA_ERROR);
    renza_session_set_cancel(t.s, nullptr, nullptr);
    CHECK(t.sync({1, 3, 7, 8, 9}) == RENZA_OK && renza_session_reused(t.s) == 3);
}

void test_vision() {
    FILE* fp = std::fopen(gguf, "r+b");
    CHECK(fp && std::fseek(fp, 65536, SEEK_SET) == 0 && std::fputs("GGUF", fp) >= 0 && std::fclose(fp) == 0);
    {
        Session disabled(32, {"--vision", "off"});
        CHECK(!ncx_engine_has_vision(disabled.e));
    }
    Session t(64);
    CHECK(ncx_engine_has_vision(t.e));
    renza_vision_span images[2]{};
    renza_tokens prompt{};
    renza_tokens_push(&prompt, 5);  // literal [IMG] outside a span
    auto encode = [&](uint8_t w, uint8_t h, uint8_t color, renza_vision_embedding& em) {
        const uint8_t input[] = {w, h, color};
        return ncx_engine_vision_encode_memory(t.e, input, sizeof input, &em, err, sizeof err);
    };
    auto append = [&](int i, int w, int h, int color) {
        renza_vision_embedding em{};
        CHECK(encode(w, h, color, em) == RENZA_OK);
        CHECK((int)em.grid_width == w && (int)em.grid_height == h && (int)em.token_count == (w + 1) * h);
        CHECK(em.fingerprint[31] == color && em.key == 0x0200000000000001ULL);
        float* rows = em.rows;
        const int start = prompt.len;
        CHECK(ncx_prompt_append_vision(t.e, &prompt, &images[i], &em, err, sizeof err) == RENZA_OK);
        CHECK(!em.rows && !em.token_count && !em.key && !em.fingerprint[31]);
        CHECK(images[i].embedding.rows == rows && (int)images[i].token_start == start);
    };
    const auto sync = [&](int count) {
        return ncx_session_sync_multimodal(t.s, &prompt, images, count, err, sizeof err);
    };
    append(0, 2, 2, 1);
    // Make the first picture's prefix long enough for an ncx checkpoint.
    while (prompt.len < 16) renza_tokens_push(&prompt, 3);
    append(1, 1, 3, 2);
    renza_tokens_push(&prompt, 4);
    CHECK(fake.borrows == 2 && fake.releases == 2 && !fake.loan);
    std::vector<int> ids{5, 5, 5, 6, 5, 5, 7};
    ids.resize(16, 3);
    ids.insert(ids.end(), {5, 6, 5, 6, 5, 7, 4});
    CHECK(std::equal(ids.begin(), ids.end(), prompt.v, prompt.v + prompt.len));
    renza_session_set_progress(t.s, [](void* ud, int done, int total) {
        auto* s = static_cast<renza_session*>(ud);
        CHECK(total == 23 && renza_session_pos(s) == done && !renza_session_checkpoint_valid(s));
        CHECK(renza_session_has_vision_state(s));
    }, t.s);
    CHECK(sync(2) == RENZA_OK && fake.live == ids && !renza_session_reused(t.s));
    renza_session_set_progress(t.s, nullptr, nullptr);
    CHECK((fake.positions == std::vector<int>{1, 2, 4, 5, 16, 18, 20}));
    const auto check_rows = [](std::initializer_list<int> starts) {
        const size_t dim = fake.layout.dim;
        CHECK(fake.rows.size() == starts.size() * dim);
        size_t offset = 0;
        for (int start : starts)
            for (size_t i = 0; i < dim; ++i) CHECK(fake.rows[offset++] == start + i);
    };
    const int d = fake.layout.dim;
    check_rows({100000, 100000 + d, 100000 + 3*d, 100000 + 4*d, 200000, 200000 + 2*d, 200000 + 4*d});
    CHECK(renza_session_vision_state_matches(t.s, images, 2) && renza_session_has_vision_state(t.s));
    CHECK(ncx_session_save(t.s, gguf, err, sizeof err) == RENZA_ERROR && std::strstr(err, "images"));
    fake.scores = {{9, 1}};
    fake.draft = {9, 9};
    CHECK(t.decode(RENZA_TOKEN_NONE) == 1 && t.decode(t.out[0]) == 3);
    for (int i = 0; i < 4; ++i) renza_tokens_push(&prompt, 9);
    renza_tokens_push(&prompt, 3);
    CHECK(sync(2) == RENZA_OK && renza_session_reused(t.s) == 26 && fake.rows.empty());
    CHECK(t.decode(RENZA_TOKEN_NONE) == 1 && t.decode(t.out[0]) == 3);
    renza_vision_embedding_free(&images[1].embedding);
    CHECK(encode(1, 3, 3, images[1].embedding) == RENZA_OK);
    CHECK(!renza_session_vision_prefix_matches(t.s, images, 2));
    CHECK(sync(2) == RENZA_OK && !renza_session_reused(t.s));  // same IDs and 64-bit key
    check_rows({100000, 100000 + d, 100000 + 3*d, 100000 + 4*d, 300000, 300000 + 2*d, 300000 + 4*d});
    CHECK(t.sync(ids) == RENZA_OK && !renza_session_reused(t.s) && !renza_session_has_vision_state(t.s));

    prompt.len = 16;
    CHECK(sync(1) == RENZA_OK && !renza_session_reused(t.s));
    prompt.len = 23;
    renza_session_set_cancel(t.s, [](void* ud) {
        auto* s = static_cast<renza_session*>(ud);
        CHECK(renza_session_has_vision_state(s));
        return renza_session_pos(s) >= 19;
    }, t.s);
    CHECK(sync(2) == RENZA_INTERRUPTED && renza_session_reused(t.s) == 16);
    CHECK(renza_session_pos(t.s) == 16 && renza_session_vision_state_matches(t.s, images, 1));
    CHECK(t.decode(4) == RENZA_ERROR);
    renza_session_set_cancel(t.s, nullptr, nullptr);
    CHECK(sync(2) == RENZA_OK && renza_session_reused(t.s) == 16);
    check_rows({300000, 300000 + 2*d, 300000 + 4*d});
    prompt.v[17] = 4;
    CHECK(sync(2) == RENZA_ERROR && renza_session_vision_state_matches(t.s, images, 2));
    renza_vision_embedding_free(&images[1].embedding);
    prompt.len = 16;
    append(1, 3, 1, 4);
    CHECK(sync(2) == RENZA_OK && renza_session_reused(t.s) == 16);
    ids.resize(16);
    ids.insert(ids.end(), {5, 5, 5, 7});
    CHECK(fake.live == ids);
    check_rows({400000, 400000 + d, 400000 + 2*d});
    ncx_session_rewind(t.s, 18);
    CHECK(!renza_session_checkpoint_valid(t.s));
    CHECK(sync(2) == RENZA_OK && renza_session_reused(t.s) == 20);
    renza_vision_embedding em{};
    em.key = 12;
    CHECK(encode(1, 1, 0, em) == RENZA_ERROR && !em.key && !em.rows && std::strstr(err, "projection failed"));
    CHECK(fake.borrows == 5 && fake.releases == 5 && !fake.loan);
    fake.decline = true;
    CHECK(encode(1, 1, 1, em) == RENZA_ERROR && std::strstr(err, "no slots"));
    CHECK(fake.borrows == 6 && fake.releases == 5 && !fake.loan);
    for (auto& image : images) renza_vision_embedding_free(&image.embedding);
    renza_tokens_free(&prompt);
}

void test_planned() {
    Session t(64);
    const auto encode = [&](uint8_t w, uint8_t h, uint8_t color) {
        const uint8_t input[] = {w, h, color};
        renza_vision_embedding em{};
        CHECK(ncx_engine_vision_encode_memory(t.e, input, sizeof input, &em, err, sizeof err) == RENZA_OK);
        return em;
    };
    const auto plan = [&](renza_tokens& prompt, renza_vision_span& span, const uint8_t* bytes, size_t len,
                          const renza_vision_embedding* cached = nullptr) {
        const int borrows = fake.borrows;
        const int rc = ncx_prompt_plan_vision(t.e, &prompt, &span, bytes, len, cached, err, sizeof err);
        CHECK(fake.borrows == borrows && !fake.loan);
        return rc;
    };

    // Plan against encode + append: the same tokens and span fields, no rows.
    const uint8_t bytes[] = {3, 2, 7};
    renza_tokens appended{}, planned{}, cached{};
    for (auto* p : {&appended, &planned, &cached}) renza_tokens_push(p, 3);
    renza_vision_span with_rows{}, from_file{}, from_cache{};
    renza_vision_embedding em = encode(3, 2, 7);
    const renza_vision_embedding copy = em;  // its rows are never read through cached
    CHECK(plan(cached, from_cache, nullptr, 0, &copy) == RENZA_OK && fake.plans == 0);
    CHECK(ncx_prompt_append_vision(t.e, &appended, &with_rows, &em, err, sizeof err) == RENZA_OK);
    CHECK(plan(planned, from_file, bytes, sizeof bytes) == RENZA_OK && fake.plans == 1);
    for (const auto* p : {&planned, &cached}) CHECK(p->len == appended.len && std::equal(p->v, p->v + p->len, appended.v));
    for (const auto* span : {&from_file, &from_cache}) {
        const auto& a = with_rows.embedding;
        const auto& b = span->embedding;
        CHECK(!b.rows && a.rows && span->token_start == with_rows.token_start && b.token_count == a.token_count);
        CHECK(b.grid_width == a.grid_width && b.grid_height == a.grid_height && b.key == a.key);
        CHECK(!std::memcmp(b.fingerprint, a.fingerprint, sizeof a.fingerprint));
    }
    // On error prompt and span are unchanged.
    renza_vision_span untouched{};
    untouched.token_start = 99;
    CHECK(plan(planned, untouched, bytes, 2) == RENZA_ERROR && std::strstr(err, "undecodable"));
    renza_vision_embedding flat = copy;
    flat.grid_height = 0;
    CHECK(plan(planned, untouched, nullptr, 0, &flat) == RENZA_ERROR && fake.plans == 2);
    CHECK(planned.len == appended.len && untouched.token_start == 99 && !untouched.embedding.token_count);
    renza_vision_embedding_free(&with_rows.embedding);
    for (auto* p : {&appended, &planned, &cached}) renza_tokens_free(p);

    // A continuation: the held picture comes without rows, the new one with.
    renza_tokens prompt{};
    renza_vision_span first[1]{};
    renza_tokens_push(&prompt, 3);
    em = encode(2, 2, 1);
    CHECK(ncx_prompt_append_vision(t.e, &prompt, &first[0], &em, err, sizeof err) == RENZA_OK);
    while (prompt.len < 16) renza_tokens_push(&prompt, 3);
    CHECK(ncx_session_sync_multimodal(t.s, &prompt, first, 1, err, sizeof err) == RENZA_OK);
    fake.scores = {{9, 1}};
    fake.draft = {9, 9};
    CHECK(t.decode(RENZA_TOKEN_NONE) == 1 && t.decode(t.out[0]) == 3);
    const renza_tokens* book = renza_session_tokens(t.s);
    const int held = book->len;
    renza_tokens next{};
    renza_vision_span images[2]{};
    renza_tokens_push(&next, 3);
    const uint8_t picture[] = {2, 2, 1};
    CHECK(plan(next, images[0], picture, sizeof picture) == RENZA_OK);
    for (int i = next.len; i < held; ++i) renza_tokens_push(&next, book->v[i]);
    CHECK(std::equal(book->v, book->v + held, next.v));
    renza_tokens_push(&next, t.out[2]);
    renza_tokens_push(&next, 4);
    em = encode(1, 3, 2);
    CHECK(ncx_prompt_append_vision(t.e, &next, &images[1], &em, err, sizeof err) == RENZA_OK);
    renza_tokens_push(&next, 4);
    CHECK(ncx_session_sync_multimodal(t.s, &next, images, 2, err, sizeof err) == RENZA_OK);
    CHECK(renza_session_reused(t.s) == held && renza_session_vision_state_matches(t.s, images, 2));
    const int start = images[1].token_start, d = fake.layout.dim;
    CHECK((fake.positions == std::vector<int>{start, start + 2, start + 4}));
    CHECK(fake.rows.size() == 3u * d && fake.rows[0] == 200000 && fake.rows[d] == 200000 + 2 * d);
    CHECK(fake.rows[2 * d] == 200000 + 4 * d);
    CHECK(renza_session_pos(t.s) == next.len && std::equal(fake.live.begin(), fake.live.end(), next.v, next.v + next.len));

    // Both held, from the server's cached embeddings: no lines at all.
    CHECK(t.decode(RENZA_TOKEN_NONE) == 1);
    renza_tokens again{};
    renza_vision_span both[2]{};
    const renza_vision_embedding cached_first = images[0].embedding, cached_second = images[1].embedding;
    renza_tokens_push(&again, 3);
    CHECK(plan(again, both[0], nullptr, 0, &cached_first) == RENZA_OK);
    for (int i = again.len; i < (int)images[1].token_start; ++i) renza_tokens_push(&again, next.v[i]);
    CHECK(plan(again, both[1], nullptr, 0, &cached_second) == RENZA_OK && fake.plans == 3);
    for (int i = again.len; i < next.len; ++i) renza_tokens_push(&again, next.v[i]);
    renza_tokens_push(&again, t.out[0]);
    renza_tokens_push(&again, 5);
    CHECK(ncx_session_sync_multimodal(t.s, &again, both, 2, err, sizeof err) == RENZA_OK);
    CHECK(renza_session_reused(t.s) == next.len && fake.positions.empty() && fake.rows.empty());

    // Fixed at open: planning still works on a dead engine.
    CHECK(t.sync({3, 4}) == RENZA_OK);
    fake.result = renza_ncx::Transfer::dead;
    ncx_snapshot* snap = nullptr;
    CHECK(ncx_session_capture(t.s, &snap, err, sizeof err) == RENZA_ENGINE_DEAD && !snap);
    renza_vision_embedding gone{};
    CHECK(ncx_engine_vision_encode_memory(t.e, picture, sizeof picture, &gone, err, sizeof err) == RENZA_ENGINE_DEAD);
    renza_tokens late{};
    renza_vision_span span{};
    CHECK(plan(late, span, picture, sizeof picture) == RENZA_OK && late.len == 6 && !span.embedding.rows);
    for (auto& image : images) renza_vision_embedding_free(&image.embedding);
    renza_vision_embedding_free(&first[0].embedding);
    for (auto* p : {&prompt, &next, &again, &late}) renza_tokens_free(p);
}

// The server's turns: capture with the sampled token unfed, other work, install, feed it.
void test_paused_answer() {
    Session t(32);
    t.r.temperature = 1;
    t.r.seed = 987654321;
    fake.scores = {{6, 1.1f}, {7, 1.2f}, {8, 1.3f}};
    const auto answer = [&](int pause_after, ncx_snapshot** snap) {
        CHECK(t.sync({3, 4}) == RENZA_OK && t.decode(RENZA_TOKEN_NONE) == 1);
        std::vector<int> tokens{t.out[0]};
        while (tokens.size() < 8) {
            if ((int)tokens.size() == pause_after) {
                CHECK(ncx_session_capture(t.s, snap, err, sizeof err) == RENZA_OK);
                const auto r = t.r;
                t.r.seed = 5;
                CHECK(t.sync({5, 6, 7}) == RENZA_OK && t.decode(RENZA_TOKEN_NONE) == 1 && t.decode(t.out[0]) == 1);
                t.r = r;
                CHECK(ncx_session_install(t.s, *snap, err, sizeof err) == RENZA_OK && fake.ring.valid);
                CHECK(renza_session_pos(t.s) == 2 + pause_after - 1);
            }
            CHECK(t.decode(tokens.back()) == 1);
            tokens.push_back(t.out[0]);
        }
        return tokens;
    };
    ncx_snapshot* snap = nullptr;
    const auto alone = answer(0, &snap);
    const auto draws = fake.draws;
    fake.draws.clear();
    const auto paused = answer(4, &snap);
    CHECK(paused == alone);
    fake.draws.erase(fake.draws.begin() + 4, fake.draws.begin() + 6);  // the other conversation's two
    CHECK(fake.draws == draws);
    ncx_snapshot_free(snap);
}

// A copy brought up to date holds, and writes, what a copy taken whole does.
void test_updated_copy() {
    const std::string file = std::string(gguf) + ".ncx";
    Session t(32);
    ncx_snapshot *kept = nullptr, *other = nullptr;
    const auto update = [&](ncx_snapshot** snap, int from) {
        CHECK(ncx_session_capture(t.s, snap, err, sizeof err) == RENZA_OK && fake.from == from);
        CHECK(fake.image == fake.whole);
        CHECK(ncx_snapshot_write(*snap, file.c_str(), err, sizeof err) == RENZA_OK);
        const auto written = read_file(file.c_str());
        const auto image = written.begin() + sizeof(renza_ncx::Header) + fake.live.size() * sizeof(int);
        CHECK(Bytes(image, written.end() - sizeof(uint64_t)) == fake.whole);
    };
    CHECK(t.sync({1, 3, 5, 6}) == RENZA_OK);
    update(&kept, 0);
    CHECK(t.sync({1, 3, 5, 6, 7, 8, 9}) == RENZA_OK);
    update(&kept, 4);
    update(&kept, 7);
    // Back to the checkpoint at 4: the rows after it are others now.
    CHECK(t.sync({1, 3, 5, 6, 2, 2, 2, 2}) == RENZA_OK && renza_session_reused(t.s) == 4);
    update(&kept, 4);
    // Shorter than the copy: its image starts again.
    CHECK(t.sync({1, 3, 5, 6, 2}) == RENZA_OK && renza_session_reused(t.s) == 4);
    update(&kept, 0);
    update(&other, 0);
    CHECK(t.sync({1, 3, 5, 6, 2, 4, 4}) == RENZA_OK);
    update(&kept, 0);
    CHECK(ncx_session_install(t.s, other, err, sizeof err) == RENZA_OK);
    CHECK(t.sync({1, 3, 5, 6, 2, 9, 9, 9}) == RENZA_OK && renza_session_reused(t.s) == 5);
    update(&other, 5);
    ncx_snapshot_free(kept);
    ncx_snapshot_free(other);
    CHECK(unlink(file.c_str()) == 0);
}

void test_off() {
    Session t(8, {"--spec", "0", "--prefix-cache", "0"});
    CHECK(ncx_engine_spec(t.e) == 1 && t.sync({3}) == RENZA_OK);
    fake.draft = {9, 9};
    fake.scores = {{9, 1}};
    CHECK(t.decode(4) == 1);
    CHECK(t.sync({3, 4, 9}) == RENZA_OK && !renza_session_reused(t.s));
    ncx_snapshot* snap = nullptr;
    CHECK(ncx_session_capture(t.s, &snap, err, sizeof err) == RENZA_OK);
    fake.scores = {{11, 1}};
    CHECK(ncx_session_install(t.s, snap, err, sizeof err) == RENZA_OK && !fake.ring.valid);
    CHECK(t.decode(RENZA_TOKEN_NONE) == 1 && t.out[0] == 9);
    ncx_snapshot_free(snap);
    renza_session_set_cancel(t.s, [](void*) { return true; }, nullptr);
    CHECK(t.sync({3, 4}) == RENZA_INTERRUPTED);
    t.history({}, false);
}

} // namespace

int main() {
    write_gguf();
    test_options();
    test_sync();
    test_windows();
    test_sampling();
    test_off();
    test_paused_answer();
    test_updated_copy();
    test_files();
    test_interrupted_snapshot();
    test_vision();
    test_planned();
    CHECK(unlink(gguf) == 0);
    std::puts("renza-ncx-adapter-tests: ok");
}
#endif
