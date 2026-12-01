#ifndef RENZA_MAYA_DS41_ADAPTER_H
#define RENZA_MAYA_DS41_ADAPTER_H

#include "renza.h"

#ifdef __cplusplus
extern "C" {
#endif

int maya_engine_open(renza_engine **out, const renza_engine_options *opt, char *err, size_t errlen);
void maya_engine_close(renza_engine *e);
int maya_engine_vocab_size(const renza_engine *e);
int maya_engine_embd_dim(const renza_engine *e);
int maya_engine_layer_count(const renza_engine *e);
int maya_engine_prefill_chunk(const renza_engine *e);
int maya_engine_spec(const renza_engine *e);
bool maya_engine_has_vision(const renza_engine *e);
int maya_engine_vision_encode_memory(renza_engine *e, const uint8_t *encoded, size_t encoded_len,
                                       renza_vision_embedding *out, char *err, size_t errlen);
int maya_prompt_append_vision(const renza_engine *e, renza_tokens *prompt, renza_vision_span *span,
                                renza_vision_embedding *embedding, char *err, size_t errlen);
int maya_session_create(renza_session **out, renza_engine *e, int ctx_size, char *err, size_t errlen);
void maya_session_free(renza_session *s);
int maya_session_sync(renza_session *s, const renza_tokens *prompt, char *err, size_t errlen);
int maya_session_sync_multimodal(renza_session *s, const renza_tokens *prompt, const renza_vision_span *images,
                                   size_t image_count, char *err, size_t errlen);
int maya_session_decode(renza_session *s, int token, const renza_sampling *sampling, int budget, int *out, int cap,
                          char *err, size_t errlen);
void maya_session_rewind(renza_session *s, int pos);
void maya_session_invalidate(renza_session *s);
int maya_session_save(renza_session *s, const char *path, char *err, size_t errlen);
int maya_session_load(renza_session *s, FILE *fp, uint64_t bytes, char *err, size_t errlen);

#ifdef __cplusplus
}
#endif

#endif
