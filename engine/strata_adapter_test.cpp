// The adapter's renza.h bookkeeping over a fake of strata/program/engine.hpp (linked instead of Strata's library):
// the argv it builds, the history and status rules of sync / decode / rewind, the explicit end of a request.

#include "gguf.h"
#include "renza.h"
#include "renza_common.h"
#include "renza_strata.h"
#include "strata_adapter.h"
#include "renza_vision.h"
#include "strata/program/engine.hpp"

#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace program = strata::program;

namespace {

int failures = 0;

#define CHECK(cond)                                                                       \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
            ++failures;                                                                   \
        }                                                                                 \
    } while (0)

constexpr int kEmbd = 2;
constexpr int kEos = 99;
constexpr int kSkipped = 77;
const char* gguf = nullptr;   // the native GGUF: the adapter reads the tokenizer from it
std::vector<std::string> calls;
uint32_t vision_width = 0;
int engine_width = kEmbd;
bool vision_open_fails = false;
bool engine_open_fails = false;
bool encode_fails = false;
const char* vision_sync_error = nullptr;
alignas(256) uint8_t vision_buffer[512];
const uint8_t encoded_image[] = {1, 2, 3};
float* encoded_rows = nullptr;

// What the fake engine was asked and what it answers next.
struct Fake {
    std::vector<std::string> argv;
    bool dead = false;
    bool refuse_loan = false;
    bool refill_fails = false;
    std::string message = "fake failure";
    std::string info = "fake=1";
    std::vector<int64_t> eos = {kEos};
    int sync_status = program::kOk;
    int64_t held = -1;
    int64_t reused = 0;
    std::vector<std::vector<int32_t>> syncs;
    std::vector<std::vector<float>> sync_rows;
    std::vector<program::ImageSpan> sync_images;
    std::vector<int32_t> decode_out = {7, 8, 9};
    int decode_status = program::kOk;
    std::vector<int32_t> decode_fed;
    program::Sampling sampling;
    int finishes = 0;
    int invalidates = 0;
    bool request_open = false;
    program::RequestStats stats;
    // Strata's histories: what the request in flight has read, and what the last one ended kept
    std::vector<int32_t> consumed, live;
    int32_t prompt_last = 0;   // the token the first decode window reads
    int save_status = program::kOk;
    int load_status = program::kOk;
    int saves = 0;
    int loads = 0;
    int capture_refusal = 0;   // 1: refuse and keep the copy passed, 2: refuse after emptying it
};

Fake* fake = nullptr;

}  // namespace

extern "C" {

renza_engine_text* __real_renza_engine_text_open_qwen4(const char*, char*, size_t);
void __real_renza_engine_text_close(renza_engine_text*);

renza_engine_text* __wrap_renza_engine_text_open_qwen4(const char* path, char* err, size_t errlen) {
    calls.emplace_back("text open");
    return __real_renza_engine_text_open_qwen4(path, err, errlen);
}

void __wrap_renza_engine_text_close(renza_engine_text* text) {
    if (text != nullptr) calls.emplace_back("text close");
    __real_renza_engine_text_close(text);
}

}

struct renza_vision_encoder {};

renza_vision_encoder* renza_vision_encoder_open(const char* path, uint32_t max_tokens, char* err, size_t errlen) {
    calls.emplace_back("vision open");
    CHECK(std::strcmp(path, "/mmproj.gguf") == 0 && max_tokens == 1024);
    if (vision_open_fails) {
        renza_set_err(err, errlen, "fake vision open failure");
        return nullptr;
    }
    return new renza_vision_encoder;
}

uint32_t renza_vision_encoder_embd_dim(const renza_vision_encoder*) { return vision_width; }

// What the fake encoder makes of encoded_image, rows aside.
void fake_geometry(renza_vision_rows* out) {
    out->token_count = 2;
    out->embd_dim = vision_width;
    out->grid_width = 2;
    out->grid_height = 1;
    for (size_t i = 0; i < sizeof(out->fingerprint); ++i) out->fingerprint[i] = (uint8_t) (0x80 + i);
}

bool renza_vision_encoder_plan(const renza_vision_encoder*, const uint8_t* encoded, size_t len, renza_vision_rows* out,
                               char* err, size_t errlen) {
    calls.emplace_back("vision plan");
    *out = {};
    if (len != sizeof(encoded_image) || std::memcmp(encoded, encoded_image, len) != 0) {
        renza_set_err(err, errlen, "fake undecodable image");
        return false;
    }
    fake_geometry(out);
    return true;
}

bool renza_vision_encoder_encode(renza_vision_encoder*, const uint8_t* encoded, size_t len,
                                  const renza_vision_lender* lender, renza_vision_rows* out, char* err, size_t errlen) {
    calls.emplace_back("vision encode");
    CHECK(len == sizeof(encoded_image) && std::memcmp(encoded, encoded_image, len) == 0);
    *out = {};
    CHECK(lender && lender->borrow && lender->release);
    void* device = lender->borrow(lender->context, sizeof vision_buffer);
    if (!device) {
        renza_set_err(err, errlen, "generic borrow failure");
        return false;
    }
    CHECK(device == vision_buffer);
    if (encode_fails || vision_sync_error) {
        lender->release(lender->context, device, sizeof vision_buffer);
        renza_set_err(err, errlen, "fake encode failure");
        return false;
    }
    fake_geometry(out);
    out->rows = static_cast<float*>(std::malloc(out->token_count * vision_width * sizeof(float)));
    for (size_t i = 0; i < out->token_count * vision_width; ++i) out->rows[i] = (float) i + 0.5f;
    encoded_rows = out->rows;
    lender->release(lender->context, device, sizeof vision_buffer);
    return true;
}

const char* renza_vision_encoder_sync_error() { return vision_sync_error; }

void renza_vision_rows_free(renza_vision_rows* rows) {
    CHECK(rows->rows == encoded_rows);
    std::free(rows->rows);
    *rows = {};
    encoded_rows = nullptr;
}

void renza_vision_encoder_close(renza_vision_encoder* encoder) {
    if (encoder == nullptr) return;
    calls.emplace_back("vision close");
    delete encoder;
}

struct program::Engine::State : Fake {};

namespace strata::program {

Engine::Engine() : state_(std::make_unique<State>()) {}
Engine::~Engine() { close(); }

std::unique_ptr<Engine> Engine::open(int argc, char** argv, OpenError& error) {
    calls.emplace_back("engine open");
    if (engine_open_fails) {
        error.status = kExitFailure;
        error.message = "fake engine open failure";
        return nullptr;
    }
    std::unique_ptr<Engine> e(new Engine());
    e->state_->argv.assign(argv, argv + argc);
    fake = e->state_.get();
    return e;
}

std::unique_ptr<Session> Engine::create_session(int64_t ctx, std::string&) {
    std::unique_ptr<Session> s(new Session(*this, ctx));
    session_ = s.get();
    return s;
}

void* Engine::lend_vision(size_t bytes, std::string& error) {
    calls.emplace_back("lend");
    CHECK(bytes == sizeof vision_buffer);
    if (state_->refuse_loan) {
        error = "fake cache too small";
        return nullptr;
    }
    return vision_buffer;
}

void Engine::release_vision(const char* sync_error) {
    calls.emplace_back("release");
    if (sync_error || state_->refill_fails) {
        state_->dead = true;
        state_->message = sync_error ? sync_error : "fake refill failure";
    }
}

int Engine::close() {
    if (state_ == nullptr) return kOk;
    calls.emplace_back("engine close");
    if (session_ != nullptr) session_->engine_ = nullptr;
    session_ = nullptr;
    if (fake == static_cast<Fake*>(state_.get())) fake = nullptr;
    state_.reset();
    return kOk;
}

bool Engine::dead() const { return state_->dead; }
const std::string& Engine::dead_message() const { return state_->message; }
const std::string& Engine::info() const { return state_->info; }
int64_t Engine::spec() const { return 4; }
int64_t Engine::prefill_chunk() const { return 8192; }
int64_t Engine::max_context() const { return 64; }
int64_t Engine::vocab_size() const { return 100; }
int64_t Engine::embd_dim() const { return engine_width; }
int64_t Engine::layer_count() const { return 48; }
bool Engine::has_vision() const { return true; }
const std::vector<int64_t>& Engine::eos_ids() const { return state_->eos; }

Session::Session(Engine& engine, int64_t ctx) : engine_(&engine), ctx_(ctx) {}
Session::~Session() {
    if (engine_ != nullptr) engine_->session_ = nullptr;
}

int Session::sync(const int32_t* ids, int64_t n, const ImageSpan* images, size_t image_count,
                  const ProgressFn& progress, const CancelFn&) {
    Fake& st = *engine_->state_;
    if (st.dead) return kDead;
    if (st.sync_status == kRefused) return kRefused;
    st.syncs.emplace_back(ids, ids + n);
    st.sync_images.clear();
    std::vector<float> rows;
    for (size_t i = 0; i < image_count; ++i) {
        st.sync_images.push_back(images[i]);
        if (images[i].rows != nullptr)
            rows.insert(rows.end(), images[i].rows, images[i].rows + images[i].token_count * engine_->embd_dim());
    }
    st.sync_rows.push_back(rows);
    st.request_open = true;
    st.consumed.assign(ids, ids + (st.sync_status == kOk ? n - 1 : std::max<int64_t>(st.held, 0)));
    st.prompt_last = ids[n - 1];
    if (progress) progress(SyncProgress{st.reused, n, st.reused, 0.0});
    return st.sync_status;
}

int64_t Session::reused() const { return engine_->state_->reused; }
int64_t Session::held() const { return engine_->state_->held; }

int Session::decode(int32_t token, const Sampling& sampling, int, int32_t* out, int cap) {
    Fake& st = *engine_->state_;
    st.decode_fed.push_back(token);
    st.sampling = sampling;
    if (st.decode_status != kOk) return st.decode_status;
    const int n = std::min<int>(cap, (int) st.decode_out.size());
    std::copy(st.decode_out.begin(), st.decode_out.begin() + n, out);
    st.consumed.push_back(token == kNoToken ? st.prompt_last : token);
    st.consumed.insert(st.consumed.end(), out, out + n - 1);
    return n;
}

int Session::finish() {
    Fake& st = *engine_->state_;
    if (st.request_open) {
        ++st.finishes;
        st.live = st.consumed;
    }
    st.request_open = false;
    return st.dead ? kDead : kOk;
}

const RequestStats& Session::stats() const { return engine_->state_->stats; }

void Session::invalidate() {
    finish();
    engine_->state_->live.clear();
    ++engine_->state_->invalidates;
}

// The fake's session file: Strata's live ids, raw.
int Session::save(const std::string& path, std::vector<int32_t>& tokens) {
    Fake& st = *engine_->state_;
    if (st.request_open || st.live.empty()) return kUnavailable;
    ++st.saves;
    if (st.save_status != kOk) return st.save_status;
    std::FILE* f = std::fopen(path.c_str(), "wb");
    CHECK(f != nullptr && std::fwrite(st.live.data(), sizeof(int32_t), st.live.size(), f) == st.live.size());
    std::fclose(f);
    tokens = st.live;
    return kOk;
}

int Session::load(const std::string& path, std::vector<int32_t>& tokens) {
    Fake& st = *engine_->state_;
    if (st.request_open) return kRefused;
    ++st.loads;
    if (st.load_status == kInvalidated) st.live.clear();
    if (st.load_status != kOk) return st.load_status;
    std::FILE* f = std::fopen(path.c_str(), "rb");
    CHECK(f != nullptr);
    std::vector<int32_t> ids;
    int32_t id;
    while (std::fread(&id, sizeof id, 1, f) == 1) ids.push_back(id);
    std::fclose(f);
    st.live = tokens = ids;
    return kOk;
}

struct SessionCopyData {
    std::vector<int32_t> ids;
};

int Session::capture(SessionCopy& copy) {
    const Fake& st = *engine_->state_;
    if (st.request_open || st.live.empty()) return kUnavailable;
    if (st.capture_refusal) {
        if (st.capture_refusal == 2) copy.data_.reset();
        return kRefused;
    }
    copy.data_ = std::make_shared<SessionCopyData>(SessionCopyData{st.live});
    return kOk;
}

int Session::install(const SessionCopy& copy, std::vector<int32_t>& ids) {
    Fake& st = *engine_->state_;
    if (st.request_open) return kRefused;
    st.live = ids = copy.tokens();
    return kOk;
}

const std::vector<int32_t>& SessionCopy::tokens() const {
    static const std::vector<int32_t> empty;
    return data_ ? data_->ids : empty;
}

size_t SessionCopy::bytes() const { return tokens().size() * sizeof(int32_t); }

int SessionCopy::write(const std::string& path, std::string&) const {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return kRefused;
    const bool ok = std::fwrite(tokens().data(), sizeof(int32_t), tokens().size(), f) == tokens().size();
    return std::fclose(f) == 0 && ok ? kOk : kRefused;
}

int64_t Session::ctx() const { return ctx_; }
const std::string& Session::error() const { return engine_->state_->message; }

uint64_t image_rows_key(const float*, size_t) { return 0; }

}  // namespace strata::program

namespace {

renza_tokens tokens_of(std::vector<int> ids) {
    renza_tokens t = {};
    for (int id : ids) renza_tokens_push(&t, id);
    return t;
}

std::vector<int> history(const renza_session* s) {
    const renza_tokens* t = renza_session_tokens(s);
    return std::vector<int>(t->v, t->v + t->len);
}

struct Opened {
    renza_engine* engine = nullptr;
    renza_session* session = nullptr;
};

Opened open_engine(const char* const* extra, int n_extra) {
    renza_engine_options opt;
    renza_engine_options_init(&opt);
    opt.pack_dir = "/pack";
    opt.native_gguf = gguf;
    opt.extra_args = extra;
    opt.n_extra_args = n_extra;
    Opened o;
    char err[256];
    CHECK(strata_engine_open(&o.engine, &opt, err, sizeof err) == RENZA_OK);
    CHECK(strata_session_create(&o.session, o.engine, 32, err, sizeof err) == RENZA_OK);
    return o;
}

void close_engine(Opened& o) {
    strata_session_free(o.session);
    strata_engine_close(o.engine);
}

void test_argv() {
    renza_engine_options opt;
    renza_engine_options_init(&opt);
    opt.pack_dir = "/pack";
    opt.native_gguf = gguf;
    opt.expert_cache = RENZA_OPTION_AUTO;
    opt.prefill_chunk = 8192;
    opt.spec_min_p = 0.70;
    opt.mmproj = "/mmproj.gguf";
    const char* extra[] = {"--adapt-swaps", "0"};
    opt.extra_args = extra;
    opt.n_extra_args = 2;
    renza_engine* e = nullptr;
    char err[256];
    CHECK(renza_engine_open(&e, &opt, err, sizeof err) == RENZA_OK);
    const std::vector<std::string> want = {"renza", "--serve", "--pack", "/pack", "--native", gguf,
                                           "--expert-cache", "auto", "--prefill", "8192", "--spec-min-p",
                                           "0.69999999999999996", "--vision", "--adapt-swaps", "0"};
    CHECK(fake != nullptr && fake->argv == want);
    CHECK(renza_engine_model_family(e) == RENZA_MODEL_QWEN4);
    CHECK(renza_engine_model_id(e) == RENZA_MODEL_ID_QWEN4);
    CHECK(renza_engine_vocab_size(e) == 100);
    CHECK(std::strcmp(renza_strata_engine_info(e), "fake=1") == 0);
    CHECK(renza_strata_token_is_eos(e, kEos) && !renza_strata_token_is_eos(e, kEos - 1));
    renza_engine_close(e);
    CHECK(renza_engine_open(&e, &opt, err, sizeof err) == RENZA_ERROR && e == nullptr);
    CHECK(std::strcmp(err, "an engine was already opened in this process") == 0);
    bool printed = true;
    CHECK(renza_strata_open_status(&printed) == 0 && !printed);
}

void test_vision_open_failures() {
    renza_engine_options opt;
    renza_engine_options_init(&opt);
    opt.native_gguf = gguf;
    opt.mmproj = "/mmproj.gguf";
    renza_engine* e = nullptr;
    char err[256];
    calls.clear();
    CHECK(strata_engine_open(&e, &opt, err, sizeof err) == RENZA_ERROR && e == nullptr);
    CHECK(calls.empty());

    opt.pack_dir = "/pack";
    opt.native_gguf = "/nonexistent/native.gguf";
    CHECK(strata_engine_open(&e, &opt, err, sizeof err) == RENZA_ERROR && e == nullptr);
    CHECK((calls == std::vector<std::string>{"text open"}));
    opt.native_gguf = gguf;

    calls.clear();
    vision_open_fails = true;
    CHECK(strata_engine_open(&e, &opt, err, sizeof err) == RENZA_ERROR && e == nullptr);
    CHECK(std::strcmp(err, "fake vision open failure") == 0);
    CHECK((calls == std::vector<std::string>{"text open", "vision open", "text close"}));
    vision_open_fails = false;

    calls.clear();
    ++vision_width;
    CHECK(strata_engine_open(&e, &opt, err, sizeof err) == RENZA_ERROR && e == nullptr);
    CHECK(std::strstr(err, "does not match native GGUF embedding width") != nullptr);
    CHECK((calls == std::vector<std::string>{"text open", "vision open", "vision close", "text close"}));
    --vision_width;

    calls.clear();
    engine_open_fails = true;
    CHECK(strata_engine_open(&e, &opt, err, sizeof err) == RENZA_ERROR && e == nullptr);
    CHECK(std::strcmp(err, "fake engine open failure") == 0);
    CHECK((calls == std::vector<std::string>{"text open", "vision open", "engine open", "vision close", "text close"}));
    engine_open_fails = false;
}

bool empty_embedding(const renza_vision_embedding& em) {
    return em.rows == nullptr && em.token_count == 0 && em.grid_width == 0 && em.grid_height == 0 && em.key == 0 &&
           std::all_of(std::begin(em.fingerprint), std::end(em.fingerprint), [](uint8_t b) { return b == 0; });
}

void test_vision_encode() {
    renza_engine_options opt;
    renza_engine_options_init(&opt);
    opt.pack_dir = "/pack";
    opt.native_gguf = gguf;
    opt.mmproj = "/mmproj.gguf";
    renza_engine* e = nullptr;
    char err[256];
    engine_width = (int) vision_width;
    calls.clear();
    CHECK(strata_engine_open(&e, &opt, err, sizeof err) == RENZA_OK);
    CHECK((calls == std::vector<std::string>{"text open", "vision open", "engine open"}));
    CHECK(strata_engine_has_vision(e));
    calls.clear();
    renza_vision_embedding em = {};
    CHECK(strata_engine_vision_encode_memory(e, encoded_image, sizeof(encoded_image), &em, err, sizeof err) == RENZA_OK);
    CHECK((calls == std::vector<std::string>{"vision encode", "lend", "release"}));
    CHECK(em.rows == encoded_rows && em.token_count == 2 && em.grid_width == 2 && em.grid_height == 1);
    CHECK(em.key == UINT64_C(0x8786858483828180));
    for (size_t i = 0; i < sizeof(em.fingerprint); ++i) CHECK(em.fingerprint[i] == (uint8_t) (0x80 + i));
    const std::vector<float> want_rows(em.rows, em.rows + em.token_count * vision_width);

    renza_tokens prompt = tokens_of({1});
    renza_vision_span span = {};
    CHECK(strata_prompt_append_vision(e, &prompt, &span, &em, err, sizeof err) == RENZA_OK);
    CHECK(empty_embedding(em));
    CHECK((std::vector<int>(prompt.v, prompt.v + prompt.len) ==
           std::vector<int>{1, 248053, (int) program::kImagePad, (int) program::kImagePad, 248054}));
    CHECK(span.token_start == 2 && span.embedding.rows == encoded_rows);
    renza_session* s = nullptr;
    CHECK(strata_session_create(&s, e, 32, err, sizeof err) == RENZA_OK);
    CHECK(strata_session_sync_multimodal(s, &prompt, &span, 1, err, sizeof err) == RENZA_OK);
    CHECK(fake->sync_rows.back() == want_rows && fake->sync_images.size() == 1);
    const program::ImageSpan& image = fake->sync_images.front();
    CHECK(image.start == span.token_start && image.token_count == 2 && image.grid_width == 2 &&
          image.grid_height == 1 && image.rows == encoded_rows && image.key == span.embedding.key);
    CHECK(renza_session_vision_prefix_matches(s, &span, 1));
    renza_vision_embedding_free(&span.embedding);
    CHECK(empty_embedding(span.embedding));
    renza_tokens_free(&prompt);

    calls.clear();
    encode_fails = true;
    em.key = 1;
    CHECK(strata_engine_vision_encode_memory(e, encoded_image, sizeof(encoded_image), &em, err, sizeof err) == RENZA_ERROR);
    CHECK(empty_embedding(em) && std::strcmp(err, "fake encode failure") == 0);
    CHECK((calls == std::vector<std::string>{"vision encode", "lend", "release"}));
    encode_fails = false;

    calls.clear();
    fake->refuse_loan = true;
    CHECK(strata_engine_vision_encode_memory(e, encoded_image, sizeof(encoded_image), &em, err, sizeof err) == RENZA_ERROR);
    CHECK(empty_embedding(em) && std::strcmp(err, "fake cache too small") == 0);
    CHECK((calls == std::vector<std::string>{"vision encode", "lend"}));
    CHECK(fake->request_open && fake->finishes == 0 && fake->invalidates == 0);
    fake->refuse_loan = false;
    strata_session_free(s);

    calls.clear();
    fake->refill_fails = true;
    CHECK(strata_engine_vision_encode_memory(e, encoded_image, sizeof(encoded_image), &em, err, sizeof err) == RENZA_ENGINE_DEAD);
    CHECK(empty_embedding(em) && encoded_rows == nullptr && std::strcmp(err, "fake refill failure") == 0);
    CHECK((calls == std::vector<std::string>{"vision encode", "lend", "release"}));
    calls.clear();
    em.key = 1;
    CHECK(strata_engine_vision_encode_memory(e, encoded_image, sizeof(encoded_image), &em, err, sizeof err) == RENZA_ENGINE_DEAD);
    CHECK(empty_embedding(em) && calls.empty());
    strata_engine_close(e);
    CHECK((calls == std::vector<std::string>{"engine close", "vision close", "text close"}));
    CHECK(strata_engine_open(&e, &opt, err, sizeof err) == RENZA_OK);
    vision_sync_error = "fake synchronization failure";
    CHECK(strata_engine_vision_encode_memory(e, encoded_image, sizeof(encoded_image), &em, err, sizeof err) == RENZA_ENGINE_DEAD);
    CHECK(empty_embedding(em) && std::strcmp(err, vision_sync_error) == 0);
    vision_sync_error = nullptr;
    strata_engine_close(e);
    engine_width = kEmbd;

    const char* vision_only[] = {"--vision"};
    Opened o = open_engine(vision_only, 1);
    calls.clear();
    em.key = 1;
    CHECK(strata_engine_vision_encode_memory(o.engine, encoded_image, sizeof(encoded_image), &em, err, sizeof err) == RENZA_ERROR);
    CHECK(empty_embedding(em) && std::strstr(err, "no vision encoder linked") != nullptr && calls.empty());
    close_engine(o);
    CHECK((calls == std::vector<std::string>{"engine close", "text close"}));
}

bool same_span(const renza_vision_span& a, const renza_vision_span& b) {
    const renza_vision_embedding &x = a.embedding, &y = b.embedding;
    return a.token_start == b.token_start && x.token_count == y.token_count && x.grid_width == y.grid_width &&
           x.grid_height == y.grid_height && x.key == y.key &&
           std::memcmp(x.fingerprint, y.fingerprint, sizeof x.fingerprint) == 0;
}

// Placing an image without the encoder: the tokens and span of an append, no rows; a sync that skips them.
void test_vision_plan() {
    renza_engine_options opt;
    renza_engine_options_init(&opt);
    opt.pack_dir = "/pack";
    opt.native_gguf = gguf;
    opt.mmproj = "/mmproj.gguf";
    renza_engine* e = nullptr;
    char err[256];
    engine_width = (int) vision_width;
    CHECK(strata_engine_open(&e, &opt, err, sizeof err) == RENZA_OK);
    renza_vision_embedding em = {};
    CHECK(strata_engine_vision_encode_memory(e, encoded_image, sizeof(encoded_image), &em, err, sizeof err) == RENZA_OK);
    const renza_vision_embedding encoded = em;
    renza_tokens appended = tokens_of({1}), planned = tokens_of({1}), from_cache = tokens_of({1});
    renza_vision_span by_append = {}, by_plan = {}, by_cache = {};
    CHECK(strata_prompt_append_vision(e, &appended, &by_append, &em, err, sizeof err) == RENZA_OK);
    calls.clear();
    CHECK(strata_prompt_plan_vision(e, &planned, &by_plan, encoded_image, sizeof(encoded_image), nullptr, err,
                                    sizeof err) == RENZA_OK);
    CHECK((calls == std::vector<std::string>{"vision plan"}));
    calls.clear();
    CHECK(strata_prompt_plan_vision(e, &from_cache, &by_cache, nullptr, 0, &encoded, err, sizeof err) == RENZA_OK);
    CHECK(calls.empty());
    const std::vector<int> want(appended.v, appended.v + appended.len);
    CHECK(std::vector<int>(planned.v, planned.v + planned.len) == want);
    CHECK(std::vector<int>(from_cache.v, from_cache.v + from_cache.len) == want);
    CHECK(same_span(by_plan, by_append) && same_span(by_cache, by_append));
    CHECK(by_plan.embedding.rows == nullptr && by_cache.embedding.rows == nullptr);

    const uint8_t garbage[] = {9};
    renza_vision_span untouched = by_plan;
    CHECK(strata_prompt_plan_vision(e, &planned, &untouched, garbage, sizeof garbage, nullptr, err, sizeof err) ==
          RENZA_ERROR);
    CHECK(std::strcmp(err, "fake undecodable image") == 0 && planned.len == (int) want.size());
    CHECK(std::memcmp(&untouched, &by_plan, sizeof untouched) == 0);

    // a prompt with the held image (no rows) and a new one after it: the rows of the new one only, also when a
    // fed token re-syncs from the adapter's copy
    renza_vision_span fresh = {};
    CHECK(strata_engine_vision_encode_memory(e, encoded_image, sizeof(encoded_image), &em, err, sizeof err) == RENZA_OK);
    const std::vector<float> fresh_rows(em.rows, em.rows + em.token_count * vision_width);
    renza_tokens_push(&planned, 2);
    CHECK(strata_prompt_append_vision(e, &planned, &fresh, &em, err, sizeof err) == RENZA_OK);
    renza_tokens_push(&planned, 3);
    const renza_vision_span spans[2] = {by_plan, fresh};
    renza_session* s = nullptr;
    CHECK(strata_session_create(&s, e, 32, err, sizeof err) == RENZA_OK);
    CHECK(strata_session_sync_multimodal(s, &planned, spans, 2, err, sizeof err) == RENZA_OK);
    CHECK(fake->sync_images.size() == 2 && fake->sync_images[0].rows == nullptr &&
          fake->sync_images[0].key == by_append.embedding.key && fake->sync_images[1].rows == fresh.embedding.rows);
    CHECK(fake->sync_rows.back() == fresh_rows);
    CHECK(renza_session_vision_prefix_matches(s, spans, 2));
    renza_vision_embedding_free(&fresh.embedding);
    renza_sampling sampling = {};
    int out[4];
    CHECK(strata_session_decode(s, 4, &sampling, 8, out, 4, err, sizeof err) == 3);
    CHECK(fake->sync_images.size() == 2 && fake->sync_images[0].rows == nullptr &&
          fake->sync_images[1].rows != nullptr && fake->sync_rows.back() == fresh_rows);
    strata_session_free(s);
    renza_vision_embedding_free(&by_append.embedding);
    renza_tokens_free(&appended);
    renza_tokens_free(&planned);
    renza_tokens_free(&from_cache);
    strata_engine_close(e);
    engine_width = kEmbd;
}

struct Progress {
    std::vector<int> done;
    int pos_seen = -1;
    const renza_session* session = nullptr;
};

void on_progress(void* ud, int done, int total) {
    Progress* p = static_cast<Progress*>(ud);
    p->done.push_back(done);
    p->done.push_back(total);
    p->pos_seen = renza_session_pos(p->session);
}

void test_sync_decode() {
    Opened o = open_engine(nullptr, 0);
    Progress progress;
    progress.session = o.session;
    renza_session_set_progress(o.session, on_progress, &progress);
    fake->reused = 2;
    renza_tokens prompt = tokens_of({1, 2, 3, 4});
    char err[256];
    CHECK(strata_session_sync(o.session, &prompt, err, sizeof err) == RENZA_OK);
    CHECK((progress.done == std::vector<int>{2, 4}) && progress.pos_seen == 2);
    CHECK(history(o.session) == (std::vector<int>{1, 2, 3, 4}));
    CHECK(renza_session_checkpoint_valid(o.session) && renza_session_reused(o.session) == 2);

    renza_sampling sampling = {};
    int out[4];
    CHECK(strata_session_decode(o.session, RENZA_TOKEN_NONE, &sampling, 8, out, 4, err, sizeof err) == 3);
    CHECK(fake->decode_fed.back() == program::kNoToken);
    CHECK(fake->sampling.top_p == 1.0f && fake->sampling.penalty_repeat == 1.0f && fake->sampling.top_k == 0);
    CHECK(history(o.session) == (std::vector<int>{1, 2, 3, 4, 7, 8}));
    CHECK(strata_session_decode(o.session, RENZA_TOKEN_NONE, &sampling, 8, out, 4, err, sizeof err) == RENZA_ERROR);
    CHECK(strata_session_decode(o.session, 9, &sampling, 8, out, 4, err, sizeof err) == 3);
    CHECK(history(o.session) == (std::vector<int>{1, 2, 3, 4, 7, 8, 9, 7, 8}));

    // a token right after a sync: the engine syncs it as part of the prompt, then decodes with none
    CHECK(strata_session_sync(o.session, &prompt, err, sizeof err) == RENZA_OK);
    CHECK(strata_session_decode(o.session, 5, &sampling, 8, out, 4, err, sizeof err) == 3);
    CHECK((fake->syncs.back() == std::vector<int32_t>{1, 2, 3, 4, 5}));
    CHECK(fake->decode_fed.back() == program::kNoToken);
    CHECK(history(o.session) == (std::vector<int>{1, 2, 3, 4, 5, 7, 8}));

    renza_strata_request_stats stats;
    fake->stats.generated = 3;
    CHECK(renza_strata_session_finish(o.session, &stats, err, sizeof err) == RENZA_OK && stats.generated == 3);
    CHECK(!renza_session_checkpoint_valid(o.session));
    CHECK(renza_strata_session_finish(o.session, &stats, err, sizeof err) == RENZA_ERROR);

    fake->decode_status = program::kInvalidated;
    CHECK(strata_session_sync(o.session, &prompt, err, sizeof err) == RENZA_OK);
    CHECK(strata_session_decode(o.session, RENZA_TOKEN_NONE, &sampling, 8, out, 4, err, sizeof err) == RENZA_ERROR);
    CHECK(!renza_session_checkpoint_valid(o.session) && renza_session_pos(o.session) == 0);
    renza_tokens_free(&prompt);
    close_engine(o);
}

void test_sync_results() {
    const char* no_cache[] = {"--prompt-cache", "0"};
    for (int cache_off = 0; cache_off < 2; ++cache_off) {
        Opened o = open_engine(no_cache, cache_off ? 2 : 0);
        renza_tokens prompt = tokens_of({1, 2, 3, 4, 5, 6});
        char err[256];
        renza_strata_request_stats stats;
        fake->sync_status = program::kInterrupted;
        fake->held = 3;
        CHECK(strata_session_sync(o.session, &prompt, err, sizeof err) == RENZA_INTERRUPTED);
        CHECK(history(o.session) == (std::vector<int>{1, 2, 3}));
        CHECK(renza_session_checkpoint_valid(o.session) == !cache_off);

        fake->sync_status = program::kRefused;
        CHECK(strata_session_sync(o.session, &prompt, err, sizeof err) == RENZA_ERROR);
        CHECK(history(o.session) == (std::vector<int>{1, 2, 3}));
        CHECK(renza_strata_session_finish(o.session, &stats, err, sizeof err) == RENZA_OK);
        CHECK(strata_session_sync(o.session, &prompt, err, sizeof err) == RENZA_ERROR);
        CHECK(renza_strata_session_finish(o.session, &stats, err, sizeof err) == RENZA_ERROR);

        fake->sync_status = program::kInvalidated;
        CHECK(strata_session_sync(o.session, &prompt, err, sizeof err) == RENZA_ERROR);
        CHECK(renza_session_pos(o.session) == 0 && !renza_session_checkpoint_valid(o.session));
        CHECK(renza_strata_session_finish(o.session, &stats, err, sizeof err) == RENZA_OK);
        renza_tokens_free(&prompt);
        close_engine(o);
    }
}

void test_images_rewind_dead() {
    Opened o = open_engine(nullptr, 0);
    renza_tokens prompt = tokens_of({1, (int) program::kImagePad, (int) program::kImagePad, 2, 3});
    float rows[2 * kEmbd] = {0.5f, 1.5f, 2.5f, 3.5f};
    renza_vision_span image = {};
    image.token_start = 1;
    image.embedding.rows = rows;
    image.embedding.token_count = 2;
    image.embedding.grid_width = 2;
    image.embedding.grid_height = 1;
    char err[256];
    CHECK(strata_session_sync_multimodal(o.session, &prompt, &image, 1, err, sizeof err) == RENZA_OK);
    CHECK(renza_session_has_vision_state(o.session));
    renza_snapshot* snap = nullptr;
    CHECK(renza_session_capture(o.session, &snap, err, sizeof err) == RENZA_ERROR);
    CHECK(!snap && fake->request_open);
    // the rows need only live for the call: a fed token re-syncs them from the adapter's copy
    std::memset(rows, 0, sizeof rows);
    renza_sampling sampling = {};
    int out[4];
    CHECK(strata_session_decode(o.session, 4, &sampling, 8, out, 4, err, sizeof err) == 3);
    CHECK((fake->sync_rows.back() == std::vector<float>{0.5f, 1.5f, 2.5f, 3.5f}));

    const int finishes = fake->finishes;
    strata_session_rewind(o.session, 2);
    CHECK(fake->finishes == finishes + 1);
    CHECK(renza_session_pos(o.session) == 2 && !renza_session_checkpoint_valid(o.session));
    CHECK(!renza_session_has_vision_state(o.session));

    strata_session_invalidate(o.session);
    CHECK(fake->invalidates == 1 && renza_session_pos(o.session) == 0);

    fake->dead = true;
    CHECK(renza_session_capture(o.session, &snap, err, sizeof err) == RENZA_ENGINE_DEAD);
    CHECK(renza_session_install(o.session, snap, err, sizeof err) == RENZA_ENGINE_DEAD);
    CHECK(strata_session_sync(o.session, &prompt, err, sizeof err) == RENZA_ENGINE_DEAD);
    CHECK(std::strcmp(err, "fake failure") == 0);
    renza_strata_request_stats stats;
    CHECK(renza_strata_session_finish(o.session, &stats, err, sizeof err) == RENZA_ENGINE_DEAD);
    renza_tokens_free(&prompt);
    close_engine(o);
}

std::string temp_path(const char* name) {
    return "/tmp/renza-adapter-tests-" + std::to_string((long) getpid()) + "-" + name;
}

std::vector<char> file_bytes(const std::string& path) {
    std::vector<char> bytes;
    if (std::FILE* f = std::fopen(path.c_str(), "rb")) {
        char c;
        while (std::fread(&c, 1, 1, f) == 1) bytes.push_back(c);
        std::fclose(f);
    }
    return bytes;
}

const char kStoreHead[] = "head";

// The saved bytes in the middle of a larger file, as the KV store holds them; fp is at their start.
std::FILE* stored(const std::vector<char>& saved) {
    std::FILE* f = std::tmpfile();
    std::fwrite(kStoreHead, 1, sizeof kStoreHead, f);
    std::fwrite(saved.data(), 1, saved.size(), f);
    std::fwrite("trailer", 1, 7, f);
    std::fseek(f, sizeof kStoreHead, SEEK_SET);
    return f;
}

int load(renza_session* s, const std::vector<char>& saved, long* end = nullptr) {
    std::FILE* f = stored(saved);
    char err[256];
    const int status = strata_session_load(s, f, saved.size(), err, sizeof err);
    if (end != nullptr) *end = std::ftell(f);
    std::fclose(f);
    return status;
}

struct SaveInProgress {
    renza_session* session = nullptr;
    std::string path;
    int status = RENZA_OK;
};

void save_in_progress(void* ud, int, int) {
    SaveInProgress* p = static_cast<SaveInProgress*>(ud);
    char err[256];
    p->status = strata_session_save(p->session, p->path.c_str(), err, sizeof err);
}

void test_save_unavailable() {
    Opened o = open_engine(nullptr, 0);
    const std::string path = temp_path("unavailable");
    char err[256];
    CHECK(strata_session_save(o.session, path.c_str(), err, sizeof err) == RENZA_UNAVAILABLE);
    renza_snapshot* snap = nullptr;
    CHECK(renza_session_capture(o.session, &snap, err, sizeof err) == RENZA_UNAVAILABLE && !snap);
    CHECK(renza_session_install(o.session, snap, err, sizeof err) == RENZA_ERROR);
    SaveInProgress in_progress{o.session, path};
    renza_session_set_progress(o.session, save_in_progress, &in_progress);
    renza_tokens prompt = tokens_of({1, 2, 3, 4});
    CHECK(strata_session_sync(o.session, &prompt, err, sizeof err) == RENZA_OK);
    CHECK(in_progress.status == RENZA_UNAVAILABLE);
    renza_session_set_progress(o.session, nullptr, nullptr);
    strata_session_rewind(o.session, 2);
    CHECK(strata_session_save(o.session, path.c_str(), err, sizeof err) == RENZA_UNAVAILABLE);
    CHECK(fake->saves == 0 && file_bytes(path).empty());
    close_engine(o);

    const char* no_cache[] = {"--prompt-cache", "0"};
    o = open_engine(no_cache, 2);
    CHECK(strata_session_sync(o.session, &prompt, err, sizeof err) == RENZA_OK);
    CHECK(strata_session_save(o.session, path.c_str(), err, sizeof err) == RENZA_UNAVAILABLE);
    CHECK(renza_session_capture(o.session, &snap, err, sizeof err) == RENZA_UNAVAILABLE && !snap);
    CHECK(fake->saves == 0 && fake->request_open && file_bytes(path).empty());
    renza_tokens_free(&prompt);
    close_engine(o);
}

void test_save_load_round_trip() {
    Opened o = open_engine(nullptr, 0);
    renza_tokens prompt = tokens_of({1, 2, 3, 4});
    renza_sampling sampling = {};
    int out[4];
    char err[256];
    CHECK(strata_session_sync(o.session, &prompt, err, sizeof err) == RENZA_OK);
    const std::string after_sync = temp_path("after-sync");
    CHECK(strata_session_save(o.session, after_sync.c_str(), err, sizeof err) == RENZA_OK);
    CHECK(fake->finishes == 1 && !fake->request_open);
    CHECK(history(o.session) == (std::vector<int>{1, 2, 3, 4}) && renza_session_checkpoint_valid(o.session));
    // the save ended Strata's request: the first decode syncs the history again and reads its last token
    CHECK(strata_session_decode(o.session, RENZA_TOKEN_NONE, &sampling, 8, out, 4, err, sizeof err) == 3);
    CHECK((fake->syncs.back() == std::vector<int32_t>{1, 2, 3, 4}) && fake->decode_fed.back() == program::kNoToken);
    CHECK(history(o.session) == (std::vector<int>{1, 2, 3, 4, 7, 8}));
    const std::string after_decode = temp_path("after-decode");
    CHECK(strata_session_save(o.session, after_decode.c_str(), err, sizeof err) == RENZA_OK);
    CHECK(strata_session_decode(o.session, 9, &sampling, 8, out, 4, err, sizeof err) == 3);
    CHECK((fake->syncs.back() == std::vector<int32_t>{1, 2, 3, 4, 7, 8, 9}));
    CHECK(history(o.session) == (std::vector<int>{1, 2, 3, 4, 7, 8, 9, 7, 8}));

    const std::vector<char> saved_after_sync = file_bytes(after_sync);
    long end = 0;
    CHECK(load(o.session, saved_after_sync, &end) == RENZA_OK);
    CHECK(end == (long) (sizeof kStoreHead + saved_after_sync.size()));
    CHECK((fake->live == std::vector<int32_t>{1, 2, 3}));
    CHECK(history(o.session) == (std::vector<int>{1, 2, 3, 4}) && renza_session_checkpoint_valid(o.session));
    CHECK(strata_session_decode(o.session, RENZA_TOKEN_NONE, &sampling, 8, out, 4, err, sizeof err) == 3);
    CHECK((fake->syncs.back() == std::vector<int32_t>{1, 2, 3, 4}));

    strata_session_invalidate(o.session);
    CHECK(load(o.session, file_bytes(after_decode)) == RENZA_OK);
    CHECK(history(o.session) == (std::vector<int>{1, 2, 3, 4, 7, 8}) && renza_session_checkpoint_valid(o.session));
    CHECK(strata_session_decode(o.session, RENZA_TOKEN_NONE, &sampling, 8, out, 4, err, sizeof err) == RENZA_ERROR);
    CHECK(strata_session_decode(o.session, 9, &sampling, 8, out, 4, err, sizeof err) == 3);
    CHECK((fake->syncs.back() == std::vector<int32_t>{1, 2, 3, 4, 7, 8, 9}));
    std::remove(after_sync.c_str());
    std::remove(after_decode.c_str());
    renza_tokens_free(&prompt);
    close_engine(o);
}

void test_snapshot_unread() {
    Opened o = open_engine(nullptr, 0);
    renza_tokens prompt = tokens_of({1, 2, 3, 4});
    renza_snapshot* snap = nullptr;
    char err[128];
    CHECK(strata_session_sync(o.session, &prompt, err, sizeof err) == RENZA_OK);
    CHECK(renza_session_capture(o.session, &snap, err, sizeof err) == RENZA_OK && renza_snapshot_bytes(snap) > 0);
    const std::string saved = temp_path("live"), written = temp_path("copy");
    CHECK(strata_session_save(o.session, saved.c_str(), err, sizeof err) == RENZA_OK);
    renza_tokens_push(&prompt, 5);
    CHECK(strata_session_sync(o.session, &prompt, err, sizeof err) == RENZA_OK);
    CHECK(renza_snapshot_write(snap, written.c_str(), err, sizeof err) == RENZA_OK);
    CHECK(file_bytes(written) == file_bytes(saved));
    CHECK(renza_session_install(o.session, snap, err, sizeof err) == RENZA_OK);
    CHECK(history(o.session) == (std::vector<int>{1, 2, 3, 4}));
    renza_sampling sampling = {};
    int out[4];
    CHECK(strata_session_decode(o.session, RENZA_TOKEN_NONE, &sampling, 8, out, 4, err, sizeof err) == 3);
    renza_snapshot_free(snap);
    renza_tokens_free(&prompt);
    std::remove(written.c_str());
    std::remove(saved.c_str());
    close_engine(o);
}

void test_snapshot_capture_refused() {
    Opened o = open_engine(nullptr, 0);
    renza_tokens prompt = tokens_of({1, 2, 3, 4});
    renza_snapshot* snap = nullptr;
    char err[128];
    CHECK(strata_session_sync(o.session, &prompt, err, sizeof err) == RENZA_OK);
    CHECK(renza_session_capture(o.session, &snap, err, sizeof err) == RENZA_OK);
    const std::string first = temp_path("first"), kept = temp_path("kept");
    CHECK(renza_snapshot_write(snap, first.c_str(), err, sizeof err) == RENZA_OK);
    renza_tokens_push(&prompt, 5);
    CHECK(strata_session_sync(o.session, &prompt, err, sizeof err) == RENZA_OK);
    // refused with the previous copy kept: the same snapshot, still with the first capture's unread token
    fake->capture_refusal = 1;
    renza_snapshot* const previous = snap;
    CHECK(renza_session_capture(o.session, &snap, err, sizeof err) == RENZA_ERROR && snap == previous);
    CHECK(renza_snapshot_write(snap, kept.c_str(), err, sizeof err) == RENZA_OK);
    CHECK(file_bytes(kept) == file_bytes(first));
    // refused after the engine gave the previous copy up: no snapshot is left
    fake->capture_refusal = 2;
    CHECK(renza_session_capture(o.session, &snap, err, sizeof err) == RENZA_ERROR && !snap);
    // a first capture that is refused leaves none either
    fake->capture_refusal = 1;
    CHECK(renza_session_capture(o.session, &snap, err, sizeof err) == RENZA_ERROR && !snap);
    renza_tokens_free(&prompt);
    std::remove(first.c_str());
    std::remove(kept.c_str());
    close_engine(o);
}

void test_load_refused() {
    Opened o = open_engine(nullptr, 0);
    renza_tokens prompt = tokens_of({1, 2, 3, 4});
    renza_sampling sampling = {};
    int out[4];
    char err[256];
    CHECK(strata_session_sync(o.session, &prompt, err, sizeof err) == RENZA_OK);
    const std::string path = temp_path("refused");
    CHECK(strata_session_save(o.session, path.c_str(), err, sizeof err) == RENZA_OK);
    const std::vector<char> saved = file_bytes(path);
    std::remove(path.c_str());
    CHECK(strata_session_decode(o.session, RENZA_TOKEN_NONE, &sampling, 8, out, 4, err, sizeof err) == 3);

    fake->load_status = program::kRefused;
    fake->message = "session file: saved with another model (model fingerprint differs)";
    CHECK(load(o.session, saved) == RENZA_ERROR);
    CHECK(history(o.session) == (std::vector<int>{1, 2, 3, 4, 7, 8}) && renza_session_checkpoint_valid(o.session));
    CHECK(strata_session_decode(o.session, 9, &sampling, 8, out, 4, err, sizeof err) == 3);
    CHECK((fake->syncs.back() == std::vector<int32_t>{1, 2, 3, 4, 7, 8, 9}));

    // renza's part of the file is checked before Strata reads it
    const int loads = fake->loads;
    std::vector<char> corrupt = saved;
    corrupt[corrupt.size() - sizeof(int32_t) * 2 - 1] ^= 1;
    CHECK(load(o.session, corrupt) == RENZA_ERROR && fake->loads == loads);
    CHECK(renza_session_checkpoint_valid(o.session));

    // a transfer that failed after the state was touched: the session is emptied, the engine lives
    fake->load_status = program::kInvalidated;
    CHECK(load(o.session, saved) == RENZA_ERROR);
    CHECK(renza_session_pos(o.session) == 0 && !renza_session_checkpoint_valid(o.session));
    CHECK(strata_session_sync(o.session, &prompt, err, sizeof err) == RENZA_OK);
    renza_tokens_free(&prompt);
    close_engine(o);
}

void test_deepseek_snapshots_unavailable() {
    renza_engine e{};
    e.family = RENZA_MODEL_DEEPSEEK41;
    renza_session s{};
    s.engine = &e;
    renza_snapshot* snap = nullptr;
    char err[128];
    CHECK(renza_session_capture(&s, &snap, err, sizeof err) == RENZA_UNAVAILABLE && !snap);
    CHECK(renza_session_install(&s, snap, err, sizeof err) == RENZA_UNAVAILABLE);
}

void test_deepseek_metadata() {
    char path[] = "/tmp/renza-deepseek-XXXXXX";
    const int fd = mkstemp(path);
    CHECK(fd >= 0);
    if (fd < 0) return;
    std::FILE* fp = fdopen(fd, "wb");
    CHECK(fp != nullptr);
    if (fp == nullptr) {
        close(fd);
        unlink(path);
        return;
    }
    const auto put = [fp](auto v) { CHECK(std::fwrite(&v, sizeof(v), 1, fp) == 1); };
    const auto string = [fp, &put](const char* s) {
        const size_t n = std::strlen(s);
        put((uint64_t) n);
        CHECK(std::fwrite(s, 1, n, fp) == n);
    };
    CHECK(std::fwrite("GGUF", 1, 4, fp) == 4);
    put(uint32_t{3});
    put(uint64_t{0});
    put(uint64_t{6});
    const char name[] = "DeepSeek metadata fixture";
    constexpr uint32_t layers = 43;
    constexpr uint32_t eos = 1;
    constexpr int user = 4;
    constexpr int assistant = 5;
    constexpr int think_start = 6;
    constexpr int think_end = 7;
    const char* tokens[] = {"normal", "<｜end▁of▁sentence｜>", "<｜begin▁of▁sentence｜>", "<｜System｜>",
                            "<｜User｜>", "<｜Assistant｜>", "<think>", "</think>", "｜DSML｜"};
    const char* merges[] = {"n o", "no r", "nor m", "norm a", "norma l"};
    string("general.architecture"); put(uint32_t{GGUF_VALUE_STRING}); string("deepseek41");
    string("general.name"); put(uint32_t{GGUF_VALUE_STRING}); string(name);
    string("deepseek41.block_count"); put(uint32_t{GGUF_VALUE_UINT32}); put(layers);
    string("tokenizer.ggml.tokens"); put(uint32_t{GGUF_VALUE_ARRAY}); put(uint32_t{GGUF_VALUE_STRING});
    put(uint64_t{std::size(tokens)});
    for (const char* token : tokens) string(token);
    string("tokenizer.ggml.merges"); put(uint32_t{GGUF_VALUE_ARRAY}); put(uint32_t{GGUF_VALUE_STRING});
    put(uint64_t{std::size(merges)});
    for (const char* merge : merges) string(merge);
    string("tokenizer.ggml.eos_token_id"); put(uint32_t{GGUF_VALUE_UINT32}); put(eos);
    CHECK(std::fclose(fp) == 0);

    char err[256] = {};
    renza_engine_options opt;
    renza_engine_options_init(&opt);
    opt.native_gguf = path;
    renza_engine* opened = nullptr;
    CHECK(renza_engine_open(&opened, &opt, err, sizeof err) == RENZA_ERROR && opened == nullptr);
    CHECK(std::strcmp(err, "the DeepSeek model and native GGUF have different vocabulary sizes") == 0);

    renza_engine_text* text = renza_engine_text_open(path, err, sizeof err);
    CHECK(unlink(path) == 0);
    CHECK(text != nullptr);
    if (text == nullptr) return;

    renza_engine e{RENZA_MODEL_DEEPSEEK41, RENZA_MODEL_ID_DEEPSEEK41, text, nullptr};
    CHECK(std::strcmp(renza_engine_model_name(&e), name) == 0);
    CHECK(renza_engine_text_vocab_size(text) == (int) std::size(tokens));
    CHECK(renza_engine_text_arch_u32(text, "block_count") == layers);
    renza_tokens out = tokens_of({0});
    const std::string chat = std::string(tokens[user]) + "normal" + tokens[think_end];
    renza_engine_tokenize_chat(&e, chat.data(), chat.size(), &out);
    CHECK((std::vector<int>(out.v, out.v + out.len) == std::vector<int>{0, user, 0, think_end}));
    renza_tokens_free(&out);
    size_t len = 0;
    char* piece = renza_engine_token_text(&e, 0, &len);
    CHECK(len == 6 && std::strcmp(piece, "normal") == 0);
    std::free(piece);
    piece = renza_engine_token_text(&e, user, &len);
    CHECK(len == std::strlen(tokens[user]) && std::strcmp(piece, tokens[user]) == 0);
    std::free(piece);
    CHECK(renza_engine_token_eos(&e) == eos);
    CHECK(renza_engine_token_user(&e) == user && renza_engine_token_assistant(&e) == assistant);
    CHECK(renza_engine_token_is_stop(&e, eos, RENZA_THINK_HIGH));
    CHECK(!renza_engine_token_is_stop(&e, 0, RENZA_THINK_NONE));
    CHECK(renza_engine_token_is_stop(&e, think_start, RENZA_THINK_NONE));
    CHECK(renza_engine_token_is_stop(&e, think_end, RENZA_THINK_NONE));
    CHECK(!renza_engine_token_is_stop(&e, think_end, RENZA_THINK_HIGH));
    renza_engine_text_close(text);
}

// The save / load tests say their names (renza-adapter-tests: <name>: ok).
void run(const char* name, void (*test)()) {
    const int before = failures;
    test();
    std::printf("renza-adapter-tests: %s: %s\n", name, failures == before ? "ok" : "FAILED");
}

}  // namespace

int main(int argc, char** argv) {
    test_deepseek_snapshots_unavailable();
    test_deepseek_metadata();
    if (failures) return 1;
    gguf = argc > 1 ? argv[1] : "";
    if (std::FILE* f = std::fopen(gguf, "rb")) {
        std::fclose(f);
    } else {
        std::printf("SKIP: no native GGUF at '%s'\n", gguf);
        return kSkipped;
    }
    char err[256];
    renza_engine_text* text = renza_engine_text_open(gguf, err, sizeof err);
    if (text == nullptr) {
        std::fprintf(stderr, "renza-adapter-tests: %s\n", err);
        return 1;
    }
    vision_width = (uint32_t) renza_engine_text_arch_u32(text, "embedding_length");
    CHECK(vision_width > 0);
    renza_engine_text_close(text);
    test_vision_open_failures();
    test_vision_encode();
    test_vision_plan();
    test_argv();
    test_sync_decode();
    test_sync_results();
    test_images_rewind_dead();
    run("save refused when not idle", test_save_unavailable);
    run("save and load round trip", test_save_load_round_trip);
    run("snapshot freezes unread token", test_snapshot_unread);
    run("refused capture keeps the previous snapshot or leaves none", test_snapshot_capture_refused);
    run("load refused (identity mismatch), session still usable", test_load_refused);
    if (failures) {
        std::fprintf(stderr, "renza-adapter-tests: %d failed\n", failures);
        return 1;
    }
    std::printf("renza-adapter-tests: ok\n");
    return 0;
}
