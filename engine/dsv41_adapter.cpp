#include "dsv41_adapter.h"
#include "renza_common.h"
#include "image.h"

#include "ds4_options.hpp"
#include "ds4_round.hpp"

#include <unistd.h>

#include <algorithm>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>

namespace ds4 = strata::ds4;

static_assert(std::is_same_v<int, int32_t>);

namespace {

constexpr char kNoVision[] = "no vision encoder";
constexpr uint64_t kSlotMagic = 0x31544f4c53345344ULL;  // DS4SLOT1
constexpr char kTailMagic[8] = {'R', 'E', 'N', 'Z', 'A', 'D', '4', '2'};
constexpr int kPromptEnd = 0;
constexpr int kBeforeLast = 1;

struct SavedTail {
    char magic[8];
    uint32_t pending;
    int32_t experts;
};
static_assert(sizeof(SavedTail) == 16);

struct Dsv41Engine {
    ds4::Model model;
    ds4::Options options;
    ds4::ServeOptions serve;
    std::unique_ptr<ds4::RoundState> round;
    int eos = -1;
    bool session_live = false;
    bool dead = false;
    std::string dead_message;
};

struct Dsv41Session {
    bool decodable = false;
    bool pending = false;
    bool replay_last = false;
    bool cool = false;
    uint64_t seed = 0;
    bool sampling_set = false;
    renza_sampling sampling{};
    std::vector<uint8_t> saved;
    std::vector<int> got;
};

Dsv41Engine& backend(const renza_engine* e) { return *static_cast<Dsv41Engine*>(e->backend); }
Dsv41Session& state(const renza_session* s) { return *static_cast<Dsv41Session*>(s->backend); }

int error(char* err, size_t errlen, const std::string& msg, int code = RENZA_ERROR) {
    renza_set_err(err, errlen, msg.c_str());
    return code;
}

int dead_error(const Dsv41Engine& b, char* err, size_t errlen) {
    return error(err, errlen, b.dead_message, RENZA_ENGINE_DEAD);
}

bool check_broken(Dsv41Engine& b, const std::string& why) {
    if (!b.dead && ds4::gpu_fatal_text(why)) {
        b.dead = true;
        b.dead_message = "the DeepSeek engine is dead: " + why;
    }
    return b.dead;
}

void drop_saved(Dsv41Session& st) { std::vector<uint8_t>().swap(st.saved); }

void invalidate(renza_session* s) {
    state(s) = {};
    renza_session_book_invalidate(s);
}

int failed(renza_session* s, const std::string& why, char* err, size_t errlen) {
    Dsv41Engine& b = backend(s->engine);
    invalidate(s);
    if (check_broken(b, why)) return dead_error(b, err, errlen);
    b.model.reset();
    return error(err, errlen, why);
}

std::string dsv41_args(const renza_engine_options& o, std::vector<std::string>& args) {
#define REFUSE(field, unset) if (o.field != unset) return #field " is not supported by DeepSeek"
    REFUSE(ple_gguf, nullptr);
    REFUSE(mtp_dir, nullptr);
    REFUSE(spec, RENZA_OPTION_DEFAULT);
    REFUSE(spec_min_p, RENZA_OPTION_DEFAULT);
    REFUSE(kv, nullptr);
    REFUSE(kv_resident, RENZA_OPTION_DEFAULT);
    REFUSE(pcie_frac, RENZA_OPTION_DEFAULT);
    REFUSE(pool_workers, RENZA_OPTION_DEFAULT);
    REFUSE(prompt_cache, RENZA_OPTION_DEFAULT);
    REFUSE(expert_cache, RENZA_OPTION_DEFAULT);
#undef REFUSE
    if (o.max_context == RENZA_OPTION_AUTO) return "max_context has no auto value";
    if (o.vram_reserve_mib == RENZA_OPTION_AUTO) return "vram_reserve_mib has no auto value";

    const auto put = [&](const char* flag, const std::string& value) {
        args.emplace_back(flag);
        args.push_back(value);
    };
    put("--model", o.native_gguf);
    if (o.mmproj) put("--mmproj", o.mmproj);
    if (o.pack_dir) put("--pack", o.pack_dir);
    if (o.expert_profile) put("--expert-profile", o.expert_profile);
    // The parser clamps an explicit negative --prefill-chunk to zero.
    if (o.prefill_chunk != RENZA_OPTION_DEFAULT && o.prefill_chunk != RENZA_OPTION_AUTO)
        put("--prefill-chunk", std::to_string(o.prefill_chunk));
    if (o.max_context != RENZA_OPTION_DEFAULT) put("--max-context", std::to_string(o.max_context));
    if (o.vram_reserve_mib != RENZA_OPTION_DEFAULT) put("--reserve-mib", std::to_string(o.vram_reserve_mib));
    for (int i = 0; i < o.n_extra_args; ++i) args.emplace_back(o.extra_args[i]);
    return {};
}

bool same_sampling(const renza_sampling& a, const renza_sampling& b) {
    return a.temperature == b.temperature && a.top_k == b.top_k && a.top_p == b.top_p && a.min_p == b.min_p &&
           a.penalty_last_n == b.penalty_last_n && a.penalty_repeat == b.penalty_repeat &&
           a.penalty_freq == b.penalty_freq && a.penalty_present == b.penalty_present && a.seed == b.seed;
}

void apply_sampling(Dsv41Engine& b, Dsv41Session& st, const renza_sampling& r) {
    if (st.sampling_set && same_sampling(st.sampling, r)) return;
    st.sampling_set = true;
    st.sampling = r;
    st.seed = r.seed != 0 ? r.seed : (uint64_t) std::chrono::steady_clock::now().time_since_epoch().count();
    b.model.set_penalties(r.penalty_last_n, r.penalty_repeat == 0 ? 1 : r.penalty_repeat,
                          r.penalty_freq, r.penalty_present);
}

bool valid_id(int id, int vocab) { return id >= 0 && id < vocab; }

bool write_save(const char* path, const std::vector<uint8_t>& slot, const ds4::Options& opt, bool pending,
                std::string& why) {
    SavedTail tail{};
    std::memcpy(tail.magic, kTailMagic, sizeof tail.magic);
    tail.pending = pending;
    tail.experts = opt.experts;

    std::string tmp = std::string(path) + ".XXXXXX";
    const int fd = mkstemp(tmp.data());
    if (fd < 0) {
        why = std::strerror(errno);
        return false;
    }
    FILE* f = fdopen(fd, "wb");
    bool ok = f && std::fwrite(slot.data(), 1, slot.size(), f) == slot.size() &&
              std::fwrite(&tail, sizeof tail, 1, f) == 1 && std::fflush(f) == 0 && fsync(fd) == 0;
    if (!ok) why = std::strerror(errno);
    if (f) {
        if (std::fclose(f) != 0 && ok) {
            why = std::strerror(errno);
            ok = false;
        }
    } else close(fd);
    if (ok && std::rename(tmp.c_str(), path) == 0) return true;
    if (ok) why = std::strerror(errno);
    unlink(tmp.c_str());
    return false;
}

// A rewind can leave earlier checkpoints in the engine even when the book is invalid.
// Compare the image identities at the candidate checkpoint, not at the live frontier.
bool vision_prefix_matches(const renza_session* s, int pos, const renza_vision_span* images, size_t count) {
    renza_session prefix = *s;
    prefix.checkpoint_valid = true;
    prefix.tokens.len = pos;
    while (prefix.image_count > 0 && prefix.images[prefix.image_count - 1].token_start >= (uint32_t) pos)
        --prefix.image_count;
    if (prefix.image_count > 0) {
        const renza_vision_span& last = prefix.images[prefix.image_count - 1];
        if (last.token_start + last.embedding.token_count > (uint32_t) pos) return false;
    }
    return renza_session_vision_prefix_matches(&prefix, images, count);
}

void set_identity(renza_vision_embedding& out, const uint8_t* fingerprint) {
    std::memcpy(out.fingerprint, fingerprint, sizeof out.fingerprint);
    for (int i = 0; i < 8; ++i) out.key |= (uint64_t) fingerprint[i] << (8 * i);
}

// token_count copies of the image token, the marker rows' included.
void place_image(int token, renza_tokens* prompt, renza_vision_span* span, const renza_vision_embedding& embedding) {
    span->token_start = (uint32_t) prompt->len;
    for (uint32_t i = 0; i < embedding.token_count; ++i) renza_tokens_push(prompt, token);
    span->embedding = embedding;
}

uint64_t slot_word(const uint8_t* bytes) {
    uint64_t value;
    std::memcpy(&value, bytes, sizeof value);
    return value;
}

}  // namespace

int dsv41_engine_open(renza_engine** out, const renza_engine_options* opt, char* err, size_t errlen) {
    ds4::setup_process();
    *out = nullptr;
    std::unique_ptr<renza_engine_text, decltype(&renza_engine_text_close)> text(
        renza_engine_text_open(opt->native_gguf, err, errlen), renza_engine_text_close);
    if (!text) return RENZA_ERROR;

    std::vector<std::string> args;
    std::string why = dsv41_args(*opt, args);
    if (!why.empty()) return error(err, errlen, why);
    std::vector<const char*> argv;
    for (const std::string& arg : args) argv.push_back(arg.c_str());
    ds4::Options options;
    ds4::ServeOptions serve;
    why = ds4::parse_options((int) argv.size(), argv.data(), options, serve);
    if (!why.empty()) return error(err, errlen, why);
    if (options.max_context < 1 || options.max_context > std::numeric_limits<int>::max())
        return error(err, errlen, "max_context is outside the supported range");
    if (options.reserve_mib < 0) return error(err, errlen, "vram_reserve_mib cannot be negative");

    auto b = std::make_unique<Dsv41Engine>();
    if (!b->model.load(options, why)) return error(err, errlen, why);
    if (b->model.vocab() != renza_engine_text_vocab_size(text.get()))
        return error(err, errlen, "the DeepSeek model and native GGUF have different vocabulary sizes");
    b->options = std::move(options);
    b->serve = serve;
    if (serve.spec && b->options.dspark && !b->options.dspark_auto && b->model.draft_block() == 0)
        std::fprintf(stderr, "strata-dsv41: warning: DSpark requested, but this model has no DSpark drafter blocks; "
                             "decoding without a drafter\n");
    b->round = std::make_unique<ds4::RoundState>(b->model, serve);
    auto e = new renza_engine{RENZA_MODEL_DEEPSEEK41, RENZA_MODEL_ID_DEEPSEEK41, text.release(), b.release()};
    backend(e).eos = renza_engine_token_eos(e);
    *out = e;
    return RENZA_OK;
}

void dsv41_engine_close(renza_engine* e) {
    if (!e) return;
    delete &backend(e);
    renza_engine_text_close(e->text);
    delete e;
}

int dsv41_engine_vocab_size(const renza_engine* e) { return backend(e).model.vocab(); }
int dsv41_engine_embd_dim(const renza_engine* e) { return backend(e).model.dim(); }
int dsv41_engine_layer_count(const renza_engine* e) { return renza_engine_text_arch_u32(e->text, "block_count"); }
int dsv41_engine_prefill_chunk(const renza_engine* e) { return backend(e).model.prompt_chunk(); }
int dsv41_engine_spec(const renza_engine* e) {
    const Dsv41Engine& b = backend(e);
    return b.serve.spec && (b.round->suffix.enabled || b.model.draft_block() > 0) ? b.model.verify_max() : 1;
}
bool dsv41_engine_has_vision(const renza_engine* e) { return backend(e).model.image_token() >= 0; }

int dsv41_engine_vision_encode_memory(renza_engine* e, const uint8_t* encoded, size_t encoded_len,
                                     renza_vision_embedding* out, char* err, size_t errlen) {
    *out = {};
    Dsv41Engine& b = backend(e);
    if (b.dead) return dead_error(b, err, errlen);
    if (!dsv41_engine_has_vision(e)) return error(err, errlen, kNoVision);

    renza_image image;
    if (!renza_image_decode_memory(&image, encoded, encoded_len, err, errlen)) return RENZA_ERROR;
    renza_deepseek41_image canvas;
    const bool prepared = renza_image_preprocess_deepseek41(&canvas, &image, err, errlen);
    uint8_t fingerprint[sizeof out->fingerprint];
    static_assert(sizeof fingerprint == sizeof image.fingerprint);
    std::memcpy(fingerprint, image.fingerprint, sizeof fingerprint);
    renza_image_free(&image);
    if (!prepared) return RENZA_ERROR;

    ds4::Model& m = b.model;
    std::vector<uint16_t> span;
    std::string why;
    // The API encodes one image at a time, independently of any later sync.
    const bool encoded_ok = m.encode_image(canvas.rgb, canvas.padded_width, canvas.padded_height, span, why);
    m.vision_idle();
    std::free(canvas.rgb);
    if (!encoded_ok) return check_broken(b, why) ? dead_error(b, err, errlen) : error(err, errlen, why);
    if (span.size() != (size_t) canvas.token_count * m.dim())
        return error(err, errlen, "the DeepSeek vision tower returned an unexpected span length");

    out->rows = static_cast<float*>(renza_xcalloc(span.size(), sizeof(float)));
    for (size_t i = 0; i < span.size(); ++i) out->rows[i] = std::bit_cast<float>((uint32_t) span[i] << 16);
    out->token_count = canvas.token_count;
    out->grid_width = canvas.llm_grid_width;
    out->grid_height = canvas.llm_grid_height;
    set_identity(*out, fingerprint);
    return RENZA_OK;
}

int dsv41_prompt_append_vision(const renza_engine* e, renza_tokens* prompt, renza_vision_span* span,
                               renza_vision_embedding* embedding, char* err, size_t errlen) {
    const Dsv41Engine& b = backend(e);
    if (b.dead) return dead_error(b, err, errlen);
    const int token = b.model.image_token();
    if (token < 0) return error(err, errlen, kNoVision);
    if (!embedding->rows || !embedding->token_count) return error(err, errlen, "empty DeepSeek image embedding");
    place_image(token, prompt, span, *embedding);
    *embedding = {};
    return RENZA_OK;
}

int dsv41_prompt_plan_vision(const renza_engine* e, renza_tokens* prompt, renza_vision_span* span,
                             const uint8_t* encoded, size_t encoded_len, const renza_vision_embedding* cached,
                             char* err, size_t errlen) {
    // The image token is fixed at load: no lock, and no look at dead.
    const int token = backend(e).model.image_token();
    if (token < 0) return error(err, errlen, kNoVision);
    renza_vision_embedding planned{};
    if (cached) {
        planned = *cached;
        planned.rows = nullptr;
    } else {
        renza_image image;
        if (!renza_image_decode_memory(&image, encoded, encoded_len, err, errlen)) return RENZA_ERROR;
        const bool counted = renza_deepseek41_image_grid(&image, &planned.grid_width, &planned.grid_height,
                                                         &planned.token_count, err, errlen);
        static_assert(sizeof planned.fingerprint == sizeof image.fingerprint);
        set_identity(planned, image.fingerprint);
        renza_image_free(&image);
        if (!counted) return RENZA_ERROR;
    }
    place_image(token, prompt, span, planned);
    return RENZA_OK;
}

int dsv41_session_create(renza_session** out, renza_engine* e, int ctx_size, char* err, size_t errlen) {
    *out = nullptr;
    Dsv41Engine& b = backend(e);
    if (b.dead) return dead_error(b, err, errlen);
    if (ctx_size < 1 || ctx_size > b.model.max_context())
        return error(err, errlen, "session context is outside [1, max_context]");
    if (b.session_live) return error(err, errlen, "a session already exists");
    renza_session* s = renza_session_book_new();
    s->engine = e;
    s->ctx = ctx_size;
    s->backend = new Dsv41Session;
    b.session_live = true;
    *out = s;
    return RENZA_OK;
}

void dsv41_session_free(renza_session* s) {
    if (!s) return;
    dsv41_session_invalidate(s);
    backend(s->engine).session_live = false;
    delete &state(s);
    renza_session_book_free(s);
}

int dsv41_session_sync(renza_session* s, const renza_tokens* prompt, char* err, size_t errlen) {
    return dsv41_session_sync_multimodal(s, prompt, nullptr, 0, err, errlen);
}

int dsv41_session_sync_multimodal(renza_session* s, const renza_tokens* prompt, const renza_vision_span* images,
                                  size_t image_count, char* err, size_t errlen) {
    Dsv41Engine& b = backend(s->engine);
    if (b.dead) return dead_error(b, err, errlen);
    ds4::Model& m = b.model;
    const int image_token = m.image_token();
    if (image_count != 0 && image_token < 0) return error(err, errlen, kNoVision);
    if (image_count != 0 && !images) return error(err, errlen, "missing image spans");
    const int n = prompt->len;
    if (n < 1 || n >= s->ctx) return error(err, errlen, "prompt length is outside [1, ctx)");
    const int* ids = prompt->v;
    const int vocab = b.model.vocab();
    if (!std::all_of(ids, ids + n, [vocab](int id) { return valid_id(id, vocab); }))
        return error(err, errlen, "prompt token is outside the vocabulary");

    uint64_t end = 0;
    for (size_t i = 0; i < image_count; ++i) {
        const renza_vision_span& span = images[i];
        const uint32_t start = span.token_start;
        if (start < end || !span.embedding.token_count)
            return error(err, errlen, "invalid DeepSeek image span");
        end = (uint64_t) start + span.embedding.token_count;
        if (end > (uint64_t) n ||
            !std::all_of(ids + start, ids + end, [image_token](int id) { return id == image_token; }))
            return error(err, errlen, "a picture's span is not a run of image tokens in the prompt");
    }

    m.begin_request();
    // The engine's own tokens, as upstream: an unkept rewind can truncate only the book.
    const std::vector<int32_t>& state_ids = m.tokens();
    const int held = (int) state_ids.size();
    const int common = (int) (std::mismatch(state_ids.begin(), state_ids.begin() + std::min(held, n), ids).first -
                              state_ids.begin());
    const bool continued = held > 0 && common == held && held < n &&
                           vision_prefix_matches(s, held, images, image_count);
    int from = 0;
    state(s) = {};
    if (continued) from = held;
    else {
        int kept = (int) m.restorable(std::min(common, n - 1));
        while (kept > 0 && !vision_prefix_matches(s, kept, images, image_count))
            kept = (int) m.restorable(kept - 1);
        if (kept >= 0) {
            if (!m.restore(kept)) return failed(s, "could not restore the prompt prefix", err, errlen);
            from = (int) m.pos();
        } else m.reset();
    }
    if (from > 0) m.checkpoint(kBeforeLast);
    if (image_count > 0) {
        std::vector<ds4::Image> spans;
        for (size_t i = 0; i < image_count; ++i) {
            const renza_vision_span& span = images[i];
            const renza_vision_embedding& em = span.embedding;
            if (span.token_start + em.token_count <= (uint32_t) from) continue;
            auto rows = std::make_shared<std::vector<uint16_t>>((size_t) em.token_count * m.dim());
            for (size_t j = 0; j < rows->size(); ++j) (*rows)[j] = std::bit_cast<uint32_t>(em.rows[j]) >> 16;
            spans.push_back({span.token_start, std::move(rows)});
        }
        m.set_images(std::move(spans));
    }
    s->syncing_images = image_count > 0;
    const int previous_reuse = s->reused;
    s->reused = from;
    s->checkpoint_valid = false;
    s->tokens.len = from;
    const auto progress = [&](int done) {
        while (s->tokens.len < done) {
            const int id = ids[s->tokens.len];
            renza_tokens_push(&s->tokens, id);
        }
        if (s->progress) s->progress(s->progress_ud, done, n);
    };
    const auto cancel = [&] { return s->cancel && s->cancel(s->cancel_ud); };
    progress(from);
    if (s->cancel) m.set_cancel(cancel);
    int done = from;
    // The engine reports progress relative to the feed's start and commits pos only at its end.
    if (s->display_progress) m.set_progress([&](int64_t relative) {
        s->display_progress(s->display_progress_ud, (int) std::min<int64_t>(done + relative, n), n);
    });
    std::string why;
    bool ok = true, stopped = false;
    const int unit = m.feed_unit();
    while (ok && done < n) {
        if (cancel()) {
            stopped = true;
            break;
        }
        const int piece = std::min(unit, n - done);
        const int after = n - done - piece;
        ok = after == 0 ? m.feed_mark(ids + done, piece, 1, kBeforeLast, why)
                        : m.feed(ids + done, piece, 0, why, after);
        if (ok) {
            done += piece;
            progress(done);
        }
    }
    m.set_cancel({});
    m.set_progress({});
    if (image_count > 0) m.set_images({});
    s->syncing_images = false;
    if (stopped || (!ok && m.cancelled())) {
        if (!ok && check_broken(b, why)) {
            s->reused = previous_reuse;
            invalidate(s);
            return dead_error(b, err, errlen);
        }
        const bool kept = from > 0 && m.restore(from) && m.pos() == from;
        if (!kept) m.reset();
        const int pos = kept ? from : 0;
        if (image_count || s->image_count) renza_session_book_assign(s, ids, pos, images, image_count);
        else s->tokens.len = pos;
        s->checkpoint_valid = kept;
        return error(err, errlen, "stopped while reading the prompt", RENZA_INTERRUPTED);
    }
    if (!ok) {
        s->reused = previous_reuse;
        return failed(s, why, err, errlen);
    }
    m.checkpoint(kPromptEnd);
    if (!continued) m.pin();   // (a new run of prompts: where it may be rendered again from)
    if (image_count || s->image_count) renza_session_book_assign(s, ids, n, images, image_count);
    s->checkpoint_valid = true;
    state(s).decodable = state(s).pending = true;
    return RENZA_OK;
}

int dsv41_session_decode(renza_session* s, int token, const renza_sampling* sampling, int budget, int* out, int cap,
                         char* err, size_t errlen) {
    Dsv41Engine& b = backend(s->engine);
    if (b.dead) return dead_error(b, err, errlen);
    Dsv41Session& st = state(s);
    if (!s->checkpoint_valid || !st.decodable)
        return error(err, errlen, "decode needs a successful sync or load first");
    const bool none = token == RENZA_TOKEN_NONE;
    if (none && !st.pending) return error(err, errlen, "RENZA_TOKEN_NONE is only for the first decode after a sync");
    const int q = s->tokens.len - (none ? 1 : 0);
    int room = std::min(budget, cap);
    if (room < 1 || q > s->ctx - 2)
        return error(err, errlen, "the context has no room for the token and the one after it, or no budget");
    if (!none && !valid_id(token, b.model.vocab())) return error(err, errlen, "decode token is outside the vocabulary");
    if (dsv41_engine_spec(s->engine) > s->ctx - q) room = 1;

    ds4::Model& m = b.model;
    std::string why;
    if (none && st.replay_last) {
        drop_saved(st);
        if (q == 0) m.reset();
        else if (m.restorable(q) != q || !m.restore(q))
            return failed(s, "the slot did not keep the state before the last prompt token", err, errlen);
        if (!m.feed_mark(s->tokens.v + q, 1, 1, kBeforeLast, why)) return failed(s, why, err, errlen);
        m.checkpoint(kPromptEnd);
    }
    apply_sampling(b, st, *sampling);
    const float top_p = sampling->top_p <= 0 || sampling->top_p >= 1 ? 1 : sampling->top_p;
    auto& got = st.got;
    if (none) {
        got.clear();
        got.push_back(m.sample(sampling->temperature, top_p, sampling->top_k, sampling->min_p, st.seed, m.pos()));
    } else {
        drop_saved(st);
        unsigned long long counter = (unsigned long long) m.pos() + 1;
        const bool try_spec = b.serve.spec && !st.cool;
        int offered = 0, accepted = 0;
        if (!ds4::round(m, token, room, {&b.eos, 1}, try_spec, b.options.dspark_conf, sampling->temperature, top_p,
                        sampling->top_k, sampling->min_p, st.seed, counter, got, offered, accepted, why, *b.round))
            return failed(s, why, err, errlen);
        st.cool = try_spec && m.draft_block() > 0 && offered == 0;
    }
    if (got.back() < 0) return failed(s, "the sample failed", err, errlen);
    if (!none) renza_tokens_push(&s->tokens, token);
    for (size_t i = 0; i + 1 < got.size(); ++i) renza_tokens_push(&s->tokens, got[i]);
    st.replay_last = st.pending = false;
    std::copy(got.begin(), got.end(), out);
    return (int) got.size();
}

void dsv41_session_rewind(renza_session* s, int pos) {
    Dsv41Engine& b = backend(s->engine);
    if (b.dead) return;
    const size_t old_count = s->image_count;
    if (!renza_session_book_rewind(s, pos)) return;
    ds4::Model& m = b.model;
    Dsv41Session& st = state(s);
    st.cool = false;
    drop_saved(st);
    st.replay_last = st.pending = false;
    pos = s->tokens.len;
    const int64_t kept = m.restorable(pos);
    if (s->image_count < old_count) {
        const int start = (int) s->images[s->image_count].token_start;
        if (pos > start || kept != pos) {
            // No identity remains for the dropped span: don't leave any of it in the engine's history.
            if (!m.restore(std::min(pos, start))) m.reset();
            return;
        }
    }
    if (kept != pos) return;
    s->checkpoint_valid = m.restore(pos);
}

void dsv41_session_invalidate(renza_session* s) {
    Dsv41Engine& b = backend(s->engine);
    if (b.dead) return;
    b.model.reset();
    invalidate(s);
}

int dsv41_session_save(renza_session* s, const char* path, char* err, size_t errlen) {
    Dsv41Engine& b = backend(s->engine);
    if (b.dead) return dead_error(b, err, errlen);
    if (!s->checkpoint_valid) return error(err, errlen, "the session is not at a state it can save", RENZA_UNAVAILABLE);
    if (s->image_count != 0) return error(err, errlen, "cannot save a session with images");
    Dsv41Session& st = state(s);
    std::string why;
    if (st.saved.empty() && b.model.slot_save(st.saved, why) == 0) {
        drop_saved(st);
        if (check_broken(b, why)) {
            invalidate(s);
            return dead_error(b, err, errlen);
        }
        return error(err, errlen, why);
    }
    return write_save(path, st.saved, b.options, st.pending, why) ? RENZA_OK : error(err, errlen, why);
}

int dsv41_session_load(renza_session* s, FILE* fp, uint64_t bytes, char* err, size_t errlen) {
    Dsv41Engine& b = backend(s->engine);
    if (b.dead) return dead_error(b, err, errlen);
    constexpr size_t word = sizeof(uint64_t);
    const char* invalid = "invalid DeepSeek saved session";
    std::vector<uint8_t> data;
    if (bytes < sizeof(SavedTail) + 3 * word || bytes > data.max_size()) return error(err, errlen, invalid);
    data.resize((size_t) bytes);
    if (std::fread(data.data(), 1, data.size(), fp) != data.size())
        return error(err, errlen, "the saved session is truncated or unreadable");
    SavedTail tail;
    const size_t slot_bytes = data.size() - sizeof tail;
    std::memcpy(&tail, data.data() + slot_bytes, sizeof tail);
    if (std::memcmp(tail.magic, kTailMagic, sizeof tail.magic) != 0 || tail.pending > 1)
        return error(err, errlen, invalid);
    if (tail.experts != b.options.experts)
        return error(err, errlen, "the saved session is from a different DeepSeek configuration");
    const uint64_t identity_bytes = slot_word(data.data() + word);
    if (slot_word(data.data()) != kSlotMagic || identity_bytes > slot_bytes - 3 * word)
        return error(err, errlen, invalid);
    const size_t tokens_at = 3 * word + (size_t) identity_bytes;
    const uint64_t n = slot_word(data.data() + tokens_at - word);
    if (n > (uint64_t) s->ctx || (tail.pending && n == (uint64_t) s->ctx))
        return error(err, errlen, "the saved history does not fit this session");
    if (n == 0 || n > (slot_bytes - tokens_at) / sizeof(int32_t)) return error(err, errlen, invalid);
    const int vocab = b.model.vocab();
    for (size_t i = 0; i < n; ++i) {
        int32_t token;
        std::memcpy(&token, data.data() + tokens_at + i * sizeof token, sizeof token);
        if (!valid_id(token, vocab)) return error(err, errlen, "saved token is outside the vocabulary");
    }

    ds4::Model& m = b.model;
    const int64_t before = m.pos();
    const bool kept_zero = before == 0 && m.restorable(0) == 0;
    std::string why;
    if (!m.slot_load(data.data(), slot_bytes, (int64_t) n, why)) {
        if (check_broken(b, why)) {
            invalidate(s);
            return dead_error(b, err, errlen);
        }
        // The engine leaves pos and checkpoints alone until commit, but its write guard resets both on failure.
        if (before != m.pos() || (kept_zero && m.restorable(0) < 0)) invalidate(s);
        return error(err, errlen, why);
    }
    if (tail.pending && n > 1 && m.restorable((int64_t) n - 1) != (int64_t) n - 1)
        return failed(s, "the slot did not keep the state before the last prompt token", err, errlen);
    const auto& ids = m.tokens();
    renza_session_book_assign(s, ids.data(), (int) ids.size(), nullptr, 0);
    s->checkpoint_valid = true;
    Dsv41Session& st = state(s);
    st = {};
    st.decodable = true;
    st.replay_last = st.pending = tail.pending != 0;
    return RENZA_OK;
}
