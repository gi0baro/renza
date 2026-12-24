#include <stdlib.h>

#include "dsv41_adapter.h"
#include "renza_common.h"
#include "strata_adapter.h"

static bool engine_opened;

int renza_engine_open(renza_engine **out, const renza_engine_options *opt, char *err, size_t errlen) {
    if (engine_opened) {
        if (out) *out = NULL;
        renza_set_err(err, errlen, "an engine was already opened in this process");
        return RENZA_ERROR;
    }
    if (!out || !opt || !opt->native_gguf)
        return strata_engine_open(out, opt, err, errlen);

    int status;
    switch (renza_engine_gguf_family(opt->native_gguf)) {
    case RENZA_MODEL_DEEPSEEK41:
        status = dsv41_engine_open(out, opt, err, errlen);
        break;
    default:  /* Let Strata report its option and GGUF errors in their original order. */
    case RENZA_MODEL_QWEN4:
        status = strata_engine_open(out, opt, err, errlen);
        break;
    }
    engine_opened = status == RENZA_OK;
    return status;
}

void renza_engine_close(renza_engine *e) {
    if (!e) return;
    switch (e->family) {
    case RENZA_MODEL_QWEN4:
        strata_engine_close(e);
        return;
    case RENZA_MODEL_DEEPSEEK41:
        dsv41_engine_close(e);
        return;
    default: abort();
    }
}

int renza_engine_vocab_size(const renza_engine *e) {
    switch (e->family) {
    case RENZA_MODEL_QWEN4: return strata_engine_vocab_size(e);
    case RENZA_MODEL_DEEPSEEK41: return dsv41_engine_vocab_size(e);
    default: abort();
    }
}

int renza_engine_embd_dim(const renza_engine *e) {
    switch (e->family) {
    case RENZA_MODEL_QWEN4: return strata_engine_embd_dim(e);
    case RENZA_MODEL_DEEPSEEK41: return dsv41_engine_embd_dim(e);
    default: abort();
    }
}

int renza_engine_layer_count(const renza_engine *e) {
    switch (e->family) {
    case RENZA_MODEL_QWEN4: return strata_engine_layer_count(e);
    case RENZA_MODEL_DEEPSEEK41: return dsv41_engine_layer_count(e);
    default: abort();
    }
}

int renza_engine_prefill_chunk(const renza_engine *e) {
    switch (e->family) {
    case RENZA_MODEL_QWEN4: return strata_engine_prefill_chunk(e);
    case RENZA_MODEL_DEEPSEEK41: return dsv41_engine_prefill_chunk(e);
    default: abort();
    }
}

int renza_engine_spec(const renza_engine *e) {
    switch (e->family) {
    case RENZA_MODEL_QWEN4: return strata_engine_spec(e);
    case RENZA_MODEL_DEEPSEEK41: return dsv41_engine_spec(e);
    default: abort();
    }
}

bool renza_engine_has_vision(const renza_engine *e) {
    switch (e->family) {
    case RENZA_MODEL_QWEN4: return strata_engine_has_vision(e);
    case RENZA_MODEL_DEEPSEEK41: return dsv41_engine_has_vision(e);
    default: abort();
    }
}

int renza_engine_vision_encode_memory(renza_engine *e, const uint8_t *encoded, size_t encoded_len,
                                      renza_vision_embedding *out, char *err, size_t errlen) {
    switch (e->family) {
    case RENZA_MODEL_QWEN4: return strata_engine_vision_encode_memory(e, encoded, encoded_len, out, err, errlen);
    case RENZA_MODEL_DEEPSEEK41: return dsv41_engine_vision_encode_memory(e, encoded, encoded_len, out, err, errlen);
    default: abort();
    }
}

int renza_prompt_append_vision(const renza_engine *e, renza_tokens *prompt, renza_vision_span *span,
                               renza_vision_embedding *embedding, char *err, size_t errlen) {
    switch (e->family) {
    case RENZA_MODEL_QWEN4: return strata_prompt_append_vision(e, prompt, span, embedding, err, errlen);
    case RENZA_MODEL_DEEPSEEK41: return dsv41_prompt_append_vision(e, prompt, span, embedding, err, errlen);
    default: abort();
    }
}

int renza_session_create(renza_session **out, renza_engine *e, int ctx_size, char *err, size_t errlen) {
    switch (e->family) {
    case RENZA_MODEL_QWEN4: return strata_session_create(out, e, ctx_size, err, errlen);
    case RENZA_MODEL_DEEPSEEK41: return dsv41_session_create(out, e, ctx_size, err, errlen);
    default: abort();
    }
}

void renza_session_free(renza_session *s) {
    if (!s || !s->engine) {
        renza_session_book_free(s);
        return;
    }
    switch (s->engine->family) {
    case RENZA_MODEL_QWEN4:
        strata_session_free(s);
        return;
    case RENZA_MODEL_DEEPSEEK41:
        dsv41_session_free(s);
        return;
    default: abort();
    }
}

int renza_session_sync(renza_session *s, const renza_tokens *prompt, char *err, size_t errlen) {
    if (!s->engine) return renza_session_no_engine(err, errlen);
    switch (s->engine->family) {
    case RENZA_MODEL_QWEN4: return strata_session_sync(s, prompt, err, errlen);
    case RENZA_MODEL_DEEPSEEK41: return dsv41_session_sync(s, prompt, err, errlen);
    default: abort();
    }
}

int renza_session_sync_multimodal(renza_session *s, const renza_tokens *prompt, const renza_vision_span *images,
                                  size_t image_count, char *err, size_t errlen) {
    if (!s->engine) return renza_session_no_engine(err, errlen);
    switch (s->engine->family) {
    case RENZA_MODEL_QWEN4: return strata_session_sync_multimodal(s, prompt, images, image_count, err, errlen);
    case RENZA_MODEL_DEEPSEEK41: return dsv41_session_sync_multimodal(s, prompt, images, image_count, err, errlen);
    default: abort();
    }
}

int renza_session_decode(renza_session *s, int token, const renza_sampling *sampling, int budget, int *out, int cap,
                         char *err, size_t errlen) {
    if (!s->engine) return renza_session_no_engine(err, errlen);
    switch (s->engine->family) {
    case RENZA_MODEL_QWEN4: return strata_session_decode(s, token, sampling, budget, out, cap, err, errlen);
    case RENZA_MODEL_DEEPSEEK41: return dsv41_session_decode(s, token, sampling, budget, out, cap, err, errlen);
    default: abort();
    }
}

void renza_session_rewind(renza_session *s, int pos) {
    if (!s || !s->engine) {
        renza_session_book_rewind(s, pos);
        return;
    }
    switch (s->engine->family) {
    case RENZA_MODEL_QWEN4:
        strata_session_rewind(s, pos);
        return;
    case RENZA_MODEL_DEEPSEEK41:
        dsv41_session_rewind(s, pos);
        return;
    default: abort();
    }
}

void renza_session_invalidate(renza_session *s) {
    if (!s || !s->engine) {
        renza_session_book_invalidate(s);
        return;
    }
    switch (s->engine->family) {
    case RENZA_MODEL_QWEN4:
        strata_session_invalidate(s);
        return;
    case RENZA_MODEL_DEEPSEEK41:
        dsv41_session_invalidate(s);
        return;
    default: abort();
    }
}

int renza_session_save(renza_session *s, const char *path, char *err, size_t errlen) {
    if (!s->engine) return renza_session_no_engine(err, errlen);
    switch (s->engine->family) {
    case RENZA_MODEL_QWEN4: return strata_session_save(s, path, err, errlen);
    case RENZA_MODEL_DEEPSEEK41: return dsv41_session_save(s, path, err, errlen);
    default: abort();
    }
}

int renza_session_load(renza_session *s, FILE *fp, uint64_t bytes, char *err, size_t errlen) {
    if (!s->engine) return renza_session_no_engine(err, errlen);
    switch (s->engine->family) {
    case RENZA_MODEL_QWEN4: return strata_session_load(s, fp, bytes, err, errlen);
    case RENZA_MODEL_DEEPSEEK41: return dsv41_session_load(s, fp, bytes, err, errlen);
    default: abort();
    }
}

static int snapshots_unavailable(char *err, size_t errlen) {
    renza_set_err(err, errlen, "this engine does not support session snapshots");
    return RENZA_UNAVAILABLE;
}

int renza_session_capture(renza_session *s, renza_snapshot **snap, char *err, size_t errlen) {
    if (!s->engine) return renza_session_no_engine(err, errlen);
    switch (s->engine->family) {
    case RENZA_MODEL_QWEN4: return strata_session_capture(s, snap, err, errlen);
    case RENZA_MODEL_DEEPSEEK41: return snapshots_unavailable(err, errlen);
    default: abort();
    }
}

int renza_session_install(renza_session *s, const renza_snapshot *snap, char *err, size_t errlen) {
    if (!s->engine) return renza_session_no_engine(err, errlen);
    switch (s->engine->family) {
    case RENZA_MODEL_QWEN4: return strata_session_install(s, snap, err, errlen);
    case RENZA_MODEL_DEEPSEEK41: return snapshots_unavailable(err, errlen);
    default: abort();
    }
}

/* Only the Strata engine makes snapshots, so these take no family. */
int renza_snapshot_write(const renza_snapshot *snap, const char *path, char *err, size_t errlen) {
    return strata_snapshot_write(snap, path, err, errlen);
}

size_t renza_snapshot_bytes(const renza_snapshot *snap) {
    return strata_snapshot_bytes(snap);
}

void renza_snapshot_free(renza_snapshot *snap) {
    strata_snapshot_free(snap);
}
