#ifndef RENZA_STRATA_ADAPTER_H
#define RENZA_STRATA_ADAPTER_H

#include "renza.h"

#ifdef __cplusplus
extern "C" {
#endif

int strata_engine_open(renza_engine **out, const renza_engine_options *opt, char *err, size_t errlen);
void strata_engine_close(renza_engine *e);
int strata_engine_vocab_size(const renza_engine *e);
int strata_engine_embd_dim(const renza_engine *e);
int strata_engine_layer_count(const renza_engine *e);
int strata_engine_prefill_chunk(const renza_engine *e);
int strata_engine_spec(const renza_engine *e);
bool strata_engine_has_vision(const renza_engine *e);
int strata_engine_vision_encode_memory(renza_engine *e, const uint8_t *encoded, size_t encoded_len,
                                       renza_vision_embedding *out, char *err, size_t errlen);
int strata_prompt_append_vision(const renza_engine *e, renza_tokens *prompt, renza_vision_span *span,
                                renza_vision_embedding *embedding, char *err, size_t errlen);
int strata_prompt_plan_vision(const renza_engine *e, renza_tokens *prompt, renza_vision_span *span,
                              const uint8_t *encoded, size_t encoded_len, const renza_vision_embedding *cached,
                              char *err, size_t errlen);
int strata_session_create(renza_session **out, renza_engine *e, int ctx_size, char *err, size_t errlen);
void strata_session_free(renza_session *s);
int strata_session_sync(renza_session *s, const renza_tokens *prompt, char *err, size_t errlen);
int strata_session_sync_multimodal(renza_session *s, const renza_tokens *prompt, const renza_vision_span *images,
                                   size_t image_count, char *err, size_t errlen);
int strata_session_decode(renza_session *s, int token, const renza_sampling *sampling, int budget, int *out, int cap,
                          char *err, size_t errlen);
void strata_session_rewind(renza_session *s, int pos);
void strata_session_invalidate(renza_session *s);
int strata_session_save(renza_session *s, const char *path, char *err, size_t errlen);
int strata_session_load(renza_session *s, FILE *fp, uint64_t bytes, char *err, size_t errlen);
int strata_session_capture(renza_session *s, renza_snapshot **snap, char *err, size_t errlen);
int strata_session_install(renza_session *s, const renza_snapshot *snap, char *err, size_t errlen);
int strata_snapshot_write(const renza_snapshot *snap, const char *path, char *err, size_t errlen);
size_t strata_snapshot_bytes(const renza_snapshot *snap);
void strata_snapshot_free(renza_snapshot *snap);

#ifdef __cplusplus
}
#endif

#endif
