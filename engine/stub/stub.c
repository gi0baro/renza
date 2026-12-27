/* Stub engine: implements renza.h with no inference behind it.  The token
 * history, the vision identities, the think-mode helpers and the tokenizer
 * (engine/renza_common.c over text/) are real; everything that needs the
 * model's weights (session create, sync, decode, image encoding) fails with
 * an error.  A saved session holds the history only (magic, count, ids). */

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "renza_common.h"

static const char STUB_NO_ENGINE[] = "no inference engine linked (renza stub engine)";
static const char STUB_NO_ENCODER[] = "no vision encoder linked (renza stub engine)";
static const char STUB_SAVED_MAGIC[8] = {'R', 'E', 'N', 'Z', 'A', 'S', 'T', 'B'};

typedef struct {
    int embd_dim;
    int layer_count;
    int prefill_chunk;
    int spec;
} stub_engine;

/* Only the tokenizer and the model's metadata are loaded, from native_gguf. */
int renza_engine_open(renza_engine **out, const renza_engine_options *opt,
                      char *err, size_t errlen) {
    if (out) *out = NULL;
    if (!out || !opt || !opt->native_gguf) {
        renza_set_err(err, errlen, "missing native GGUF path or engine output");
        return RENZA_ERROR;
    }
    const renza_model_family family = renza_engine_gguf_family(opt->native_gguf);
    renza_engine_text *text = family == RENZA_MODEL_MISTRAL5 ?
        renza_engine_text_open(opt->native_gguf, err, errlen) :
        renza_engine_text_open_qwen4(opt->native_gguf, err, errlen);
    if (!text) return RENZA_ERROR;
    stub_engine *b = renza_xcalloc(1, sizeof(*b));
    b->embd_dim = renza_engine_text_arch_u32(text, "embedding_length");
    b->layer_count = renza_engine_text_arch_u32(text, "block_count");
    b->prefill_chunk = opt->prefill_chunk > 0 ? opt->prefill_chunk : 0;
    b->spec = opt->spec > 0 ? opt->spec : 1;
    renza_engine *e = renza_xcalloc(1, sizeof(*e));
    const int id = family == RENZA_MODEL_MISTRAL5 ? RENZA_MODEL_ID_MISTRAL5_NANO : RENZA_MODEL_ID_QWEN4;
    *e = (renza_engine){family, id, text, b};
    *out = e;
    return RENZA_OK;
}

void renza_engine_close(renza_engine *e) {
    if (!e) return;
    renza_engine_text_close(e->text);
    free(e->backend);
    free(e);
}

int renza_engine_vocab_size(const renza_engine *e) {
    return renza_engine_text_vocab_size(e->text);
}

int renza_engine_embd_dim(const renza_engine *e) {
    return ((const stub_engine *)e->backend)->embd_dim;
}

int renza_engine_layer_count(const renza_engine *e) {
    return ((const stub_engine *)e->backend)->layer_count;
}

int renza_engine_prefill_chunk(const renza_engine *e) {
    return ((const stub_engine *)e->backend)->prefill_chunk;
}

int renza_engine_spec(const renza_engine *e) {
    return ((const stub_engine *)e->backend)->spec;
}

bool renza_engine_has_vision(const renza_engine *e) {
    (void)e;
    return false;
}

int renza_engine_vision_encode_memory(renza_engine *e, const uint8_t *encoded,
                                      size_t encoded_len, renza_vision_embedding *out,
                                      char *err, size_t errlen) {
    (void)e;
    (void)encoded;
    (void)encoded_len;
    if (out) memset(out, 0, sizeof(*out));
    renza_set_err(err, errlen, STUB_NO_ENCODER);
    return RENZA_ERROR;
}

/* The image token ids belong to the encoder's model; without one there is
 * no embedding to place. */
int renza_prompt_append_vision(const renza_engine *e, renza_tokens *prompt,
                               renza_vision_span *span, renza_vision_embedding *embedding,
                               char *err, size_t errlen) {
    (void)e;
    (void)prompt;
    (void)span;
    (void)embedding;
    renza_set_err(err, errlen, STUB_NO_ENCODER);
    return RENZA_ERROR;
}

int renza_prompt_plan_vision(const renza_engine *e, renza_tokens *prompt,
                             renza_vision_span *span, const uint8_t *encoded,
                             size_t encoded_len, const renza_vision_embedding *cached,
                             char *err, size_t errlen) {
    (void)e;
    (void)prompt;
    (void)span;
    (void)encoded;
    (void)encoded_len;
    (void)cached;
    renza_set_err(err, errlen, STUB_NO_ENCODER);
    return RENZA_ERROR;
}

int renza_session_create(renza_session **out, renza_engine *e, int ctx_size,
                         char *err, size_t errlen) {
    (void)e;
    (void)ctx_size;
    if (out) *out = NULL;
    renza_set_err(err, errlen, STUB_NO_ENGINE);
    return RENZA_ERROR;
}

void renza_session_free(renza_session *s) {
    renza_session_book_free(s);
}

int renza_session_sync(renza_session *s, const renza_tokens *prompt,
                       char *err, size_t errlen) {
    return renza_session_sync_multimodal(s, prompt, NULL, 0, err, errlen);
}

int renza_session_sync_multimodal(renza_session *s, const renza_tokens *prompt,
                                  const renza_vision_span *images, size_t image_count,
                                  char *err, size_t errlen) {
    (void)s;
    (void)prompt;
    (void)images;
    (void)image_count;
    renza_set_err(err, errlen, STUB_NO_ENGINE);
    return RENZA_ERROR;
}

int renza_session_decode(renza_session *s, int token, const renza_sampling *sampling,
                         int budget, int *out, int cap, char *err, size_t errlen) {
    (void)s;
    (void)token;
    (void)sampling;
    (void)budget;
    (void)out;
    (void)cap;
    renza_set_err(err, errlen, STUB_NO_ENGINE);
    return RENZA_ERROR;
}

void renza_session_rewind(renza_session *s, int pos) {
    renza_session_book_rewind(s, pos);
}

void renza_session_invalidate(renza_session *s) {
    renza_session_book_invalidate(s);
}

static int can_save(const renza_session *s, char *err, size_t errlen) {
    if (!s->checkpoint_valid) {
        renza_set_err(err, errlen, "the session is not at a state it can save");
        return RENZA_UNAVAILABLE;
    }
    if (s->image_count > 0) {
        renza_set_err(err, errlen, "a session holding images is not saved");
        return RENZA_ERROR;
    }
    return RENZA_OK;
}

static int write_history(const renza_tokens *tokens, const char *path, char *err, size_t errlen) {
    FILE *fp = fopen(path, "wb");
    if (!fp) {
        renza_set_err(err, errlen, "cannot create the saved session");
        return RENZA_ERROR;
    }
    const uint32_t n = (uint32_t)tokens->len;
    bool ok = fwrite(STUB_SAVED_MAGIC, sizeof(STUB_SAVED_MAGIC), 1, fp) == 1 &&
              fwrite(&n, sizeof(n), 1, fp) == 1 &&
              (n == 0 || fwrite(tokens->v, sizeof(int), n, fp) == n);
    if (fclose(fp) != 0) ok = false;
    if (!ok) {
        remove(path);
        renza_set_err(err, errlen, "cannot write the saved session");
        return RENZA_ERROR;
    }
    return RENZA_OK;
}

int renza_session_save(renza_session *s, const char *path, char *err, size_t errlen) {
    const int rc = can_save(s, err, errlen);
    return rc == RENZA_OK ? write_history(&s->tokens, path, err, errlen) : rc;
}

static void install_history(renza_session *s, const int *ids, int n) {
    renza_session_book_assign(s, ids, n, NULL, 0);
    s->checkpoint_valid = true;
}

struct renza_snapshot {
    renza_tokens tokens;
};

static int snapshot_support(char *err, size_t errlen) {
    const char *disabled = getenv("RENZA_STUB_NO_SNAPSHOTS");
    if (disabled && !strcmp(disabled, "1")) {
        renza_set_err(err, errlen, "session snapshots disabled on the stub");
        return RENZA_UNAVAILABLE;
    }
    return RENZA_OK;
}

int renza_session_capture(renza_session *s, renza_snapshot **snap, char *err, size_t errlen) {
    int rc = snapshot_support(err, errlen);
    if (rc != RENZA_OK) return rc;
    rc = can_save(s, err, errlen);
    if (rc != RENZA_OK) return rc;
    if (!*snap) *snap = renza_xcalloc(1, sizeof(**snap));
    renza_tokens_copy(&(*snap)->tokens, &s->tokens);
    return RENZA_OK;
}

int renza_session_install(renza_session *s, const renza_snapshot *snap, char *err, size_t errlen) {
    const int rc = snapshot_support(err, errlen);
    if (rc != RENZA_OK) return rc;
    if (!snap) {
        renza_set_err(err, errlen, "missing session snapshot");
        return RENZA_ERROR;
    }
    install_history(s, snap->tokens.v, snap->tokens.len);
    return RENZA_OK;
}

int renza_snapshot_write(const renza_snapshot *snap, const char *path, char *err, size_t errlen) {
    if (!snap) {
        renza_set_err(err, errlen, "missing session snapshot");
        return RENZA_ERROR;
    }
    return write_history(&snap->tokens, path, err, errlen);
}

size_t renza_snapshot_bytes(const renza_snapshot *snap) {
    return snap ? sizeof(*snap) + (size_t)snap->tokens.cap * sizeof(int) : 0;
}

void renza_snapshot_free(renza_snapshot *snap) {
    if (!snap) return;
    renza_tokens_free(&snap->tokens);
    free(snap);
}

int renza_session_load(renza_session *s, FILE *fp, uint64_t bytes, char *err, size_t errlen) {
    char magic[sizeof(STUB_SAVED_MAGIC)];
    uint32_t n = 0;
    if (bytes < sizeof(magic) + sizeof(n) || fread(magic, sizeof(magic), 1, fp) != 1 ||
        memcmp(magic, STUB_SAVED_MAGIC, sizeof(magic)) != 0 || fread(&n, sizeof(n), 1, fp) != 1 ||
        bytes != sizeof(magic) + sizeof(n) + (uint64_t)n * sizeof(int)) {
        renza_set_err(err, errlen, "not a saved stub session");
        return RENZA_ERROR;
    }
    int *ids = renza_xcalloc(n ? n : 1, sizeof(int));
    if (n && fread(ids, sizeof(int), n, fp) != n) {
        free(ids);
        renza_set_err(err, errlen, "the saved session is truncated");
        return RENZA_ERROR;
    }
    install_history(s, ids, (int)n);
    free(ids);
    return RENZA_OK;
}
