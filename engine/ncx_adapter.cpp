#include "ncx_adapter.h"
#include "renza_common.h"
#include "renza_vision.h"
extern "C" {
#include "gguf.h"
}
#include "strata-ncx/renza_ncx_file.hpp"

#define XXH_INLINE_ALL
#include "strata-ncx/third_party/zstd-dec/common/xxhash.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <sys/mman.h>
#include <unistd.h>
#include <cmath>
#include <memory>
#include <string_view>

namespace bridge = renza_ncx;

namespace {

struct Unmap {
    size_t bytes = 0;
    void operator()(uint8_t* image) const { munmap(image, bytes); }
};
using Image = std::unique_ptr<uint8_t, Unmap>;

uint64_t images = 0;

}

struct ncx_snapshot {
    bridge::Header header{};
    std::vector<int> ids;
    Image data;
    uint64_t image = 0;

    // Address space for a whole context: the system backs the pages written.
    void reserve(const bridge::Layout& layout) {
        data.reset();
        const size_t bytes = bridge::image_bytes(layout);
        void* fresh = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (fresh == MAP_FAILED) throw std::bad_alloc();
        data = Image(static_cast<uint8_t*>(fresh), Unmap{bytes});
        image = ++images;
    }

    template<class Part>
    void parts(Part part) const {
        bridge::image_parts(header.binding.layout, header.tokens, header.mtp.valid, [&](uint64_t at, uint64_t bytes) {
            if (bytes) part(data.get() + at, bytes);
        });
    }
};

namespace {

struct NcxEngine {
    std::unique_ptr<bridge::Handle, decltype(&bridge::close)> handle{nullptr, bridge::close};
    // Reverse destruction order: unpin before the bridge resets CUDA.
    std::unique_ptr<renza_mistral5_vision, decltype(&renza_mistral5_vision_close)> encoder{nullptr, renza_mistral5_vision_close};
    int img = -1, brk = -1, end = -1;
    bridge::Info info;
    bridge::Binding binding;
    bool dead = false;
    bool session_live = false;
};

struct NcxSession {
    bool decodable = false;
    bool pending = false;
    bool sampling_set = false;
    renza_sampling sampling{};
    uint64_t seed = 0;
    std::mt19937_64 rng;
    std::vector<int> index;
    std::vector<bridge::Occurrence> recent;
};

NcxEngine& backend(const renza_engine* e) { return *static_cast<NcxEngine*>(e->backend); }
NcxSession& state(const renza_session* s) { return *static_cast<NcxSession*>(s->backend); }

int error(char* err, size_t errlen, const std::string& msg, int code = RENZA_ERROR) {
    renza_set_err(err, errlen, msg.c_str());
    return code;
}

int dead(char* err, size_t errlen) {
    return error(err, errlen, "ncx device fault transferring a session", RENZA_ENGINE_DEAD);
}

// Like Strata's session_model_fingerprint, sample up to 1 MiB at each
// end without overlap. Use the loaded mapping, not a later reopen by path.
uint64_t fingerprint(bridge::ModelFile file) {
    if (!file.map) return 0;
    constexpr size_t sample = 1u << 20;
    const size_t head = std::min(sample, file.size);
    const size_t tail = std::min(sample, file.size - head);
    const auto hash = XXH64(file.map, head, file.size);
    return tail ? XXH64(file.map + file.size - tail, tail, hash) : hash;
}

std::string options(const renza_engine_options& o, bridge::Options& opt) {
#define REFUSE(field, unset) if (o.field != unset) return #field " is not supported by ncx"
    REFUSE(pack_dir, nullptr);
    REFUSE(ple_gguf, nullptr);
    REFUSE(expert_profile, nullptr);
    REFUSE(expert_cache, RENZA_OPTION_DEFAULT);
    REFUSE(spec, RENZA_OPTION_DEFAULT);
    REFUSE(mtp_dir, nullptr);
    REFUSE(spec_min_p, RENZA_OPTION_DEFAULT);
    REFUSE(kv, nullptr);
    REFUSE(kv_resident, RENZA_OPTION_DEFAULT);
    REFUSE(mmproj, nullptr);
    REFUSE(pcie_frac, RENZA_OPTION_DEFAULT);
    REFUSE(pool_workers, RENZA_OPTION_DEFAULT);
    REFUSE(prompt_cache, RENZA_OPTION_DEFAULT);
#undef REFUSE
    if (o.max_context == RENZA_OPTION_AUTO) return "max_context has no auto value";
    if (o.vram_reserve_mib == RENZA_OPTION_AUTO) return "vram_reserve_mib has no auto value";
    opt.model = o.native_gguf;
    if (o.max_context != RENZA_OPTION_DEFAULT) opt.ctx = o.max_context;
    if (o.prefill_chunk != RENZA_OPTION_DEFAULT && o.prefill_chunk != RENZA_OPTION_AUTO) opt.tmax = o.prefill_chunk;
    if (o.vram_reserve_mib != RENZA_OPTION_DEFAULT) opt.reserve_mib = o.vram_reserve_mib;
    return opt.parse(o.n_extra_args, o.extra_args);
}

bool open_vision(NcxEngine& b, const char* path, char* err, size_t errlen) {
    // The encoder's open treats a missing tail as an error. Probe only the
    // same 64 KiB boundary, so failures opening a present encoder propagate.
    renza_model model;
    if (!renza_model_open(&model, path, err, errlen)) return false;
    std::unique_ptr<renza_model, decltype(&renza_model_close)> close(&model, renza_model_close);
    renza_tensor_table table;
    if (!renza_model_read_tensors(&model, &table, err, errlen)) return false;
    uint64_t end = table.data_pos;
    for (size_t i = 0; i < table.n; ++i) {
        const auto& t = table.tensors[i];
        end = std::max(end, t.offset + t.bytes);
    }
    renza_tensor_table_free(&table);
    constexpr uint64_t alignment = 65536;
    const uint64_t tail = (end + alignment - 1) / alignment * alignment;
    if (tail + 4 > model.size || std::memcmp(model.map + tail, "GGUF", 4)) return true;

    renza_array_ref tokens;
    if (!renza_model_get_array(&model, "tokenizer.ggml.tokens", &tokens)) {
        renza_set_err(err, errlen, "missing Mistral 5 vocabulary");
        return false;
    }
    renza_cursor c = renza_cursor_at(&model, tokens.data_pos);
    for (int i = 0; i < b.info.vocab; ++i) {
        renza_str token;
        if (!renza_cursor_string(&c, &token)) {
            renza_set_err(err, errlen, c.error);
            return false;
        }
        const std::string_view name(token.ptr, token.len);
        if (name == "[IMG]") b.img = i;
        if (name == "[IMG_BREAK]") b.brk = i;
        if (name == "[IMG_END]") b.end = i;
        if (b.img >= 0 && b.brk >= 0 && b.end >= 0) break;
    }
    if (b.img < 0) {
        renza_set_err(err, errlen, "missing Mistral 5 [IMG] token");
        return false;
    }
    b.encoder.reset(renza_mistral5_vision_open(path, true, err, errlen));
    return b.encoder != nullptr;
}

bool valid_grid(const NcxEngine& b, const renza_vision_embedding& em) {
    if (!em.grid_width || !em.grid_height) return false;
    const uint64_t patches = (uint64_t)em.grid_width * em.grid_height;
    return em.token_count == patches ||
           (b.brk >= 0 && b.end >= 0 && em.token_count == patches + em.grid_height);
}

int image_token(const NcxEngine& b, const renza_vision_embedding& em, uint32_t i) {
    const uint32_t stride = em.token_count / em.grid_height;
    if (i % stride < em.grid_width) return b.img;
    return i + 1 == em.token_count ? b.end : b.brk;
}

renza_vision_embedding embedding(const renza_vision_rows& rows) {
    renza_vision_embedding em{};
    em.rows = rows.rows;
    em.token_count = rows.token_count;
    em.grid_width = rows.grid_width;
    em.grid_height = rows.grid_height;
    static_assert(sizeof em.fingerprint == sizeof rows.fingerprint);
    std::memcpy(em.fingerprint, rows.fingerprint, sizeof em.fingerprint);
    for (int i = 0; i < 8; ++i) em.key |= (uint64_t)em.fingerprint[i] << (8 * i);
    return em;
}

// Appends the image's tokens and fills *span; em's grid is valid.
void place(const NcxEngine& b, renza_tokens* prompt, renza_vision_span* span, const renza_vision_embedding& em) {
    span->token_start = prompt->len;
    for (uint32_t i = 0; i < em.token_count; ++i) renza_tokens_push(prompt, image_token(b, em, i));
    span->embedding = em;
}

bool same_sampling(const renza_sampling& a, const renza_sampling& b) {
    return a.temperature == b.temperature && a.top_k == b.top_k && a.top_p == b.top_p && a.min_p == b.min_p &&
           a.penalty_last_n == b.penalty_last_n && a.penalty_repeat == b.penalty_repeat &&
           a.penalty_freq == b.penalty_freq && a.penalty_present == b.penalty_present && a.seed == b.seed;
}

void count_recent(NcxSession& st, const renza_tokens& tokens, int vocab) {
    const auto& r = st.sampling;
    st.recent.clear();
    if (r.penalty_last_n <= 0 || ((r.penalty_repeat == 0 || r.penalty_repeat == 1) &&
                                 r.penalty_freq == 0 && r.penalty_present == 0)) return;
    if (st.index.empty()) st.index.resize(vocab, -1);
    for (int i = std::max(0, tokens.len - r.penalty_last_n); i < tokens.len; ++i) {
        const int id = tokens.v[i];
        int& idx = st.index[id];
        if (idx == -1) {
            idx = (int)st.recent.size();
            st.recent.push_back({id, 1});
        } else ++st.recent[idx].count;
    }
    for (const auto& entry : st.recent) st.index[entry.id] = -1;
}

} // namespace

int ncx_engine_open(renza_engine** out, const renza_engine_options* opt, bool* started, char* err, size_t errlen) {
    *out = nullptr;
    bridge::Options args;
    std::string why = options(*opt, args);
    if (!why.empty()) return error(err, errlen, why);
    if (args.ctx < 1) return error(err, errlen, "max_context must be positive");
    std::unique_ptr<renza_engine_text, decltype(&renza_engine_text_close)> text(
        renza_engine_text_open(opt->native_gguf, err, errlen), renza_engine_text_close);
    if (!text) return RENZA_ERROR;
    auto b = std::make_unique<NcxEngine>();
    b->handle.reset(bridge::open(args, b->info, *started, why));
    if (!b->handle) return error(err, errlen, why);
    if (b->info.vocab != renza_engine_text_vocab_size(text.get()))
        return error(err, errlen, "ncx and the native GGUF have different vocabulary sizes");
    if (args.vision && !open_vision(*b, opt->native_gguf, err, errlen)) return RENZA_ERROR;
    b->binding = {fingerprint(b->info.model), fingerprint(b->info.drafter), b->info.layout};
    *out = new renza_engine{RENZA_MODEL_MISTRAL5, RENZA_MODEL_ID_MISTRAL5_NANO, text.release(), b.release()};
    return RENZA_OK;
}

void ncx_engine_close(renza_engine* e) {
    if (!e) return;
    delete &backend(e);
    renza_engine_text_close(e->text);
    delete e;
}

int ncx_engine_vocab_size(const renza_engine* e) { return backend(e).info.vocab; }
int ncx_engine_embd_dim(const renza_engine* e) { return backend(e).info.dim; }
int ncx_engine_layer_count(const renza_engine* e) { return backend(e).info.layers; }
int ncx_engine_prefill_chunk(const renza_engine* e) { return backend(e).info.chunk; }
int ncx_engine_spec(const renza_engine* e) { return backend(e).info.spec; }
bool ncx_engine_has_vision(const renza_engine* e) { return backend(e).encoder != nullptr; }

int ncx_engine_vision_encode_memory(renza_engine* e, const uint8_t* encoded, size_t encoded_len,
                                    renza_vision_embedding* out, char* err, size_t errlen) {
    *out = {};
    auto& b = backend(e);
    if (b.dead) return dead(err, errlen);
    if (!b.encoder) return error(err, errlen, "no vision encoder");
    const renza_vision_lender lender{b.handle.get(), bridge::borrow, bridge::release};
    renza_vision_rows rows{};
    if (!renza_mistral5_vision_encode(b.encoder.get(), encoded, encoded_len, &lender, &rows, err, errlen))
        return RENZA_ERROR;
    *out = embedding(rows);
    return RENZA_OK;
}

int ncx_prompt_append_vision(const renza_engine* e, renza_tokens* prompt, renza_vision_span* span,
                             renza_vision_embedding* embedding, char* err, size_t errlen) {
    auto& b = backend(e);
    if (b.dead) return dead(err, errlen);
    if (!b.encoder) return error(err, errlen, "no vision encoder");
    if (!embedding->rows || !valid_grid(b, *embedding)) return error(err, errlen, "invalid Mistral 5 image grid");
    place(b, prompt, span, *embedding);
    *embedding = {};
    return RENZA_OK;
}

// Reads only the encoder and the marker IDs, both fixed at open: no dead, no lock.
int ncx_prompt_plan_vision(const renza_engine* e, renza_tokens* prompt, renza_vision_span* span,
                           const uint8_t* encoded, size_t encoded_len, const renza_vision_embedding* cached,
                           char* err, size_t errlen) {
    auto& b = backend(e);
    if (!b.encoder) return error(err, errlen, "no vision encoder");
    renza_vision_embedding em{};
    if (cached) em = *cached;
    else {
        renza_vision_rows rows{};
        if (!renza_mistral5_vision_plan(b.encoder.get(), encoded, encoded_len, &rows, err, errlen))
            return RENZA_ERROR;
        em = embedding(rows);
    }
    em.rows = nullptr;
    if (!valid_grid(b, em)) return error(err, errlen, "invalid Mistral 5 image grid");
    place(b, prompt, span, em);
    return RENZA_OK;
}

int ncx_session_create(renza_session** out, renza_engine* e, int ctx_size, char* err, size_t errlen) {
    *out = nullptr;
    NcxEngine& b = backend(e);
    if (b.dead) return dead(err, errlen);
    if (ctx_size < 1 || ctx_size > b.info.ctx) return error(err, errlen, "session context is outside [1, max_context]");
    if (b.session_live) return error(err, errlen, "a session already exists");
    renza_session* s = renza_session_book_new();
    s->engine = e;
    s->ctx = ctx_size;
    s->backend = new NcxSession;
    b.session_live = true;
    *out = s;
    return RENZA_OK;
}

void ncx_session_free(renza_session* s) {
    if (!s) return;
    ncx_session_invalidate(s);
    backend(s->engine).session_live = false;
    delete &state(s);
    renza_session_book_free(s);
}

int ncx_session_sync(renza_session* s, const renza_tokens* prompt, char* err, size_t errlen) {
    return ncx_session_sync_multimodal(s, prompt, nullptr, 0, err, errlen);
}

int ncx_session_sync_multimodal(renza_session* s, const renza_tokens* prompt, const renza_vision_span* images,
                                size_t image_count, char* err, size_t errlen) {
    NcxEngine& b = backend(s->engine);
    if (b.dead) return dead(err, errlen);
    if (image_count && !b.encoder) return error(err, errlen, "no vision encoder");
    if (image_count && !images) return error(err, errlen, "missing image spans");
    const int n = prompt->len;
    const int* ids = prompt->v;
    if (n < 1 || n >= s->ctx) return error(err, errlen, "prompt length is outside [1, ctx)");
    if (!std::all_of(ids, ids + n, [&](int id) { return id >= 0 && id < b.info.vocab; }))
        return error(err, errlen, "prompt token is outside the vocabulary");

    bridge::Pictures pictures;
    for (size_t i = 0; i < image_count; ++i) {
        const auto& em = images[i].embedding;
        const uint32_t start = images[i].token_start;
        const uint64_t end = (uint64_t)start + em.token_count;
        if ((!pictures.empty() && start < (uint32_t)pictures.back().end) || end > (uint64_t)n || !valid_grid(b, em))
            return error(err, errlen, "invalid Mistral 5 image span");
        for (uint32_t j = 0; j < em.token_count; ++j)
            if (ids[start + j] != image_token(b, em, j)) return error(err, errlen, "wrong Mistral 5 image tokens");
        bridge::Picture p{(int)start, (int)end, {}};
        static_assert(p.fingerprint.size() == sizeof em.fingerprint);
        std::copy_n(em.fingerprint, p.fingerprint.size(), p.fingerprint.begin());
        pictures.push_back(p);
    }

    NcxSession& st = state(s);
    st.decodable = st.pending = st.sampling_set = false;
    s->checkpoint_valid = false;
    s->syncing_images = image_count != 0;
    s->reused = bridge::begin(*b.handle, ids, n, std::move(pictures));
    renza_session_book_assign(s, ids, s->reused, images, image_count);
    for (size_t i = s->image_count; i < image_count; ++i) {
        const auto& em = images[i].embedding;
        const uint32_t stride = em.token_count / em.grid_height;
        // Separators are ordinary token_embd.weight rows. Leave their IDs
        // to the target gather and send just the projected raster lines.
        for (uint32_t j = 0; j < em.token_count; j += stride)
            bridge::image_line(*b.handle, images[i].token_start + j, em.rows + (size_t)j * b.info.dim, em.grid_width);
    }
    for (;;) {
        if (s->progress) s->progress(s->progress_ud, s->tokens.len, n);
        if (s->tokens.len == n) break;
        if (s->cancel && s->cancel(s->cancel_ud)) {
            const int kept = bridge::finish(*b.handle, true);
            s->syncing_images = false;
            renza_session_book_assign(s, ids, kept, images, image_count);
            s->checkpoint_valid = kept > 0;
            return error(err, errlen, "stopped while reading the prompt", RENZA_INTERRUPTED);
        }
        const int done = bridge::feed(*b.handle, ids, n);
        while (s->tokens.len < done) renza_tokens_push(&s->tokens, ids[s->tokens.len]);
    }
    bridge::finish(*b.handle, false);
    s->syncing_images = false;
    if (s->image_count != image_count) renza_session_book_assign(s, ids, n, images, image_count);
    s->checkpoint_valid = st.pending = st.decodable = true;
    return RENZA_OK;
}

int ncx_session_decode(renza_session* s, int token, const renza_sampling* sampling, int budget, int* out,
                        int cap, char* err, size_t errlen) {
    NcxEngine& b = backend(s->engine);
    NcxSession& st = state(s);
    if (b.dead) return dead(err, errlen);
    if (!s->checkpoint_valid || !st.decodable) return error(err, errlen, "decode needs a successful sync first");
    const bool none = token == RENZA_TOKEN_NONE;
    if (none && !st.pending) return error(err, errlen, "RENZA_TOKEN_NONE is only for the first decode after a sync");
    if (!none && (token < 0 || token >= b.info.vocab)) return error(err, errlen, "decode token is outside the vocabulary");
    const int q = s->tokens.len - (none ? 1 : 0);
    if (budget < 1 || cap < 1 || q > s->ctx - 2)
        return error(err, errlen, "the context has no room for the token and the one after it, or no budget");
    const int room = b.info.spec > s->ctx - q ? 1 : std::min({budget, cap, b.info.spec, s->ctx - q - 1});

    const auto& r = *sampling;
    if (!st.sampling_set || !same_sampling(st.sampling, r)) {
        st.sampling_set = true;
        st.sampling = r;
        st.seed = r.seed ? r.seed : (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count();
    }
    const float temp = std::isfinite(r.temperature) && r.temperature > 0 ? r.temperature : 0;
    const float top_p = r.top_p <= 0 || r.top_p >= 1 ? 1 : r.top_p;
    constexpr int max_candidates = 512;
    const int top_k = r.top_k > 0 ? std::min(r.top_k, max_candidates) : max_candidates;
    const bridge::Penalties penalties{r.penalty_repeat == 0 ? 1 : r.penalty_repeat, r.penalty_freq, r.penalty_present};
    const auto draw = [&](int row) {
        if (row > 0) renza_tokens_push(&s->tokens, out[row - 1]);
        count_recent(st, s->tokens, b.info.vocab);
        if (temp > 0) {
            std::seed_seq key{(uint32_t)st.seed, (uint32_t)(st.seed >> 32), (uint32_t)s->tokens.len};
            st.rng.seed(key);
        }
        out[row] = bridge::pick(*b.handle, row, temp, top_p, r.min_p, top_k, st.recent, penalties, st.rng);
        return out[row];
    };
    st.pending = false;
    if (none) {
        draw(0);
        return 1;
    }
    renza_tokens_push(&s->tokens, token);
    return bridge::window(*b.handle, token, room, temp, draw);
}

void ncx_session_rewind(renza_session* s, int pos) {
    if (backend(s->engine).dead || !renza_session_book_rewind(s, pos)) return;
    state(s).pending = false;
    s->checkpoint_valid = bridge::rewind(*backend(s->engine).handle, s->tokens.len);
}

void ncx_session_invalidate(renza_session* s) {
    auto& b = backend(s->engine);
    if (!b.dead) bridge::reset(*b.handle);
    renza_session_book_invalidate(s);
    NcxSession& st = state(s);
    st.decodable = st.pending = st.sampling_set = false;
}

namespace {

const char* refusal(const renza_session* s, const bridge::Header& h) {
    const auto& binding = backend(s->engine).binding;
    const auto& l = binding.layout;
    const bridge::Header format{};
    if (std::memcmp(h.magic, format.magic, sizeof h.magic) || h.version != format.version)
        return "not an ncx saved session";
    if (std::memcmp(&binding, &h.binding, sizeof binding)) return "different ncx model or configuration";
    if (!h.tokens || h.tokens >= (uint32_t)s->ctx) return "the saved history does not fit this session";
    if (h.decodable > 1 || h.pending > h.decodable) return "invalid saved decode state";
    const auto& m = h.mtp;
    if (m.valid) {
        if (m.valid != 1 || !l.window || m.pos != h.tokens - 1 || m.low >= m.pos || m.pos - m.low > l.window ||
            m.high < m.pos || m.high > l.ctx) return "invalid saved MTP history";
    } else if (m.pos || m.low || m.high) return "unexpected saved MTP history";
    if (h.sections != bridge::sections(l, h.tokens, m.valid)) return "invalid ncx session section lengths";
    return nullptr;
}

uint64_t checksum(const ncx_snapshot& snap) {
    XXH64_state_t hash;
    XXH64_reset(&hash, 0);
    XXH64_update(&hash, &snap.header, sizeof snap.header);
    XXH64_update(&hash, snap.ids.data(), snap.ids.size() * sizeof(int));
    snap.parts([&](const uint8_t* part, uint64_t bytes) { XXH64_update(&hash, part, bytes); });
    return XXH64_digest(&hash);
}

int transfer_failure(renza_session* s, bridge::Transfer result, bool installing, char* err, size_t errlen) {
    auto& b = backend(s->engine);
    b.dead = result == bridge::Transfer::dead;
    if (installing || b.dead) ncx_session_invalidate(s);
    if (b.dead) return dead(err, errlen);
    return error(err, errlen, installing ? "failed to restore ncx state" : "failed to capture ncx state");
}

int restore(renza_session* s, const ncx_snapshot& snap, char* err, size_t errlen) {
    auto& b = backend(s->engine);
    const auto& h = snap.header;
    bridge::Transfer result;
    try {
        result = bridge::install(*b.handle, snap.ids, h.mtp, snap.data.get(), h.pending, snap.image);
    } catch (const std::bad_alloc&) {
        result = bridge::Transfer::failed;
    }
    if (result != bridge::Transfer::ok) return transfer_failure(s, result, true, err, errlen);
    renza_session_book_assign(s, snap.ids.data(), (int)h.tokens, nullptr, 0);
    s->checkpoint_valid = true;
    auto& st = state(s);
    st.pending = h.pending;
    st.decodable = h.decodable;
    st.sampling_set = false;
    return RENZA_OK;
}

} // namespace

int ncx_session_load(renza_session* s, FILE* fp, uint64_t bytes, char* err, size_t errlen) try {
    if (backend(s->engine).dead) return dead(err, errlen);
    ncx_snapshot snap;
    auto& h = snap.header;
    uint64_t trailer;
    const char* truncated = "truncated or unreadable ncx saved session";
    if (bytes < sizeof h + sizeof trailer || std::fread(&h, sizeof h, 1, fp) != 1) return error(err, errlen, truncated);
    if (const char* why = refusal(s, h)) return error(err, errlen, why);
    if (bytes != sizeof h + h.tokens * sizeof(int) + h.sections.bytes() + sizeof trailer)
        return error(err, errlen, "wrong ncx saved session length");
    snap.ids.resize(h.tokens);
    if (std::fread(snap.ids.data(), sizeof(int), h.tokens, fp) != h.tokens) return error(err, errlen, truncated);
    for (int id : snap.ids)
        if ((uint32_t)id >= h.binding.layout.vocab) return error(err, errlen, "saved token is outside the vocabulary");
    snap.reserve(h.binding.layout);
    bool read = true;
    snap.parts([&](uint8_t* part, uint64_t bytes) { read = read && std::fread(part, bytes, 1, fp) == 1; });
    if (!read || std::fread(&trailer, sizeof trailer, 1, fp) != 1) return error(err, errlen, truncated);
    if (trailer != checksum(snap)) return error(err, errlen, "ncx saved session checksum mismatch");
    return restore(s, snap, err, errlen);
} catch (const std::bad_alloc&) {
    return error(err, errlen, "cannot allocate the saved session");
}

int ncx_session_install(renza_session* s, const ncx_snapshot* snap, char* err, size_t errlen) {
    if (backend(s->engine).dead) return dead(err, errlen);
    if (!snap) return error(err, errlen, "missing ncx snapshot");
    if (const char* why = refusal(s, snap->header)) return error(err, errlen, why);
    return restore(s, *snap, err, errlen);
}

int ncx_session_capture(renza_session* s, ncx_snapshot** snap, char* err, size_t errlen) try {
    auto& b = backend(s->engine);
    if (b.dead) return dead(err, errlen);
    if (!s->checkpoint_valid) return error(err, errlen, "the session is not at a state it can save", RENZA_UNAVAILABLE);
    if (s->image_count) return error(err, errlen, "cannot save a session with images");
    // Take ownership before changing anything: even a failed refresh cannot
    // leave a partial image in the caller's slot or require two full copies.
    std::unique_ptr<ncx_snapshot> dst(*snap);
    *snap = nullptr;
    if (!dst) dst = std::make_unique<ncx_snapshot>();
    auto& h = dst->header;
    // An image that held more tokens would keep their pages: start it again.
    if (!dst->data || (uint32_t)s->tokens.len < h.tokens || std::memcmp(&h.binding, &b.binding, sizeof b.binding))
        dst->reserve(b.binding.layout);
    h.binding = b.binding;
    h.tokens = s->tokens.len;
    h.pending = state(s).pending;
    h.decodable = state(s).decodable;
    const auto ended = bridge::end_request(*b.handle, h.mtp);
    if (ended != bridge::Transfer::ok) return transfer_failure(s, ended, false, err, errlen);
    state(s).sampling_set = false;
    h.sections = bridge::sections(b.binding.layout, h.tokens, h.mtp.valid);
    dst->ids.assign(s->tokens.v, s->tokens.v + h.tokens);
    const auto result = bridge::capture(*b.handle, dst->ids, h.mtp, dst->data.get(), dst->image);
    if (result != bridge::Transfer::ok) return transfer_failure(s, result, false, err, errlen);
    *snap = dst.release();
    return RENZA_OK;
} catch (const std::bad_alloc&) {
    return error(err, errlen, "cannot allocate the session snapshot");
}

size_t ncx_snapshot_bytes(const ncx_snapshot* snap) {
    return snap ? sizeof(*snap) + snap->ids.capacity() * sizeof(int) + snap->header.sections.bytes() : 0;
}

void ncx_snapshot_free(ncx_snapshot* snap) { delete snap; }

int ncx_snapshot_write(const ncx_snapshot* snap, const char* path, char* err, size_t errlen) try {
    if (!snap) return error(err, errlen, "missing ncx snapshot");
    std::string tmp = std::string(path) + ".XXXXXX";
    const int fd = mkstemp(tmp.data());
    if (fd < 0) return error(err, errlen, std::strerror(errno));
    FILE* f = fdopen(fd, "wb");
    const auto& h = snap->header;
    const uint64_t trailer = checksum(*snap);
    bool ok = f && std::fwrite(&h, sizeof h, 1, f) == 1 &&
              std::fwrite(snap->ids.data(), sizeof(int), h.tokens, f) == h.tokens;
    snap->parts([&](const uint8_t* part, uint64_t bytes) { ok = ok && std::fwrite(part, bytes, 1, f) == 1; });
    ok = ok && std::fwrite(&trailer, sizeof trailer, 1, f) == 1 && std::fflush(f) == 0 && fsync(fd) == 0;
    int failure = errno;
    if (!f) close(fd);
    else if (std::fclose(f) != 0 && ok) {
        failure = errno;
        ok = false;
    }
    if (ok && std::rename(tmp.c_str(), path) == 0) return RENZA_OK;
    if (ok) failure = errno;
    unlink(tmp.c_str());
    return error(err, errlen, std::strerror(failure));
} catch (const std::bad_alloc&) {
    return error(err, errlen, "cannot allocate the snapshot filename");
}

int ncx_session_save(renza_session* s, const char* path, char* err, size_t errlen) {
    ncx_snapshot* snap = nullptr;
    const int rc = ncx_session_capture(s, &snap, err, errlen);
    if (rc != RENZA_OK) return rc;
    const int written = ncx_snapshot_write(snap, path, err, errlen);
    ncx_snapshot_free(snap);
    return written;
}
