/* GGUF binding shared by the Qwen and Mistral vision encoders. */
#ifndef RENZA_VISION_BINDER_H
#define RENZA_VISION_BINDER_H

#include "gguf.h"
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

/* ds4's binder exits on the first bad tensor; here the first failure is
 * recorded and the remaining lookups are no-ops. */
typedef struct {
    const renza_model *m;
    const renza_tensor_table *t;
    char *err;
    size_t errlen;
    bool failed;
} binder;

__attribute__((format(printf, 2, 3)))
static void bind_fail(binder *b, const char *fmt, ...) {
    if (b->failed) return;
    b->failed = true;
    if (!b->err || b->errlen == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(b->err, b->errlen, fmt, ap);
    va_end(ap);
}

static bool str_is(renza_str s, const char *want) {
    return s.len == strlen(want) && memcmp(s.ptr, want, (size_t)s.len) == 0;
}

static bool model_get_f32_compat(const renza_model *m, const char *key, float *out) {
    for (uint64_t i = 0; i < m->n_kv; i++) {
        const renza_kv *kv = &m->kv[i];
        if (!str_is(kv->key, key)) continue;
        const uint8_t *p = m->map + kv->value_pos;
        switch (kv->type) {
        case GGUF_VALUE_FLOAT32: memcpy(out, p, sizeof(*out)); return true;
        case GGUF_VALUE_FLOAT64: { double v; memcpy(&v, p, sizeof(v)); *out = (float)v; return true; }
        case GGUF_VALUE_UINT32: { uint32_t v; memcpy(&v, p, sizeof(v)); *out = (float)v; return true; }
        case GGUF_VALUE_INT32: { int32_t v; memcpy(&v, p, sizeof(v)); *out = (float)v; return true; }
        default: return false;
        }
    }
    return false;
}

static uint32_t required_u32(binder *b, const char *key) {
    uint32_t v = 0;
    if (!renza_model_get_u32(b->m, key, &v)) bind_fail(b, "required metadata key is missing: %s", key);
    return v;
}

static void config_expect_u32(binder *b, const char *name, uint32_t got, uint32_t expected) {
    if (got != expected) bind_fail(b, "expected %s=%u, got %u", name, expected, got);
}

static const renza_tensor *required_tensor(binder *b, const char *name) {
    const renza_tensor *t = renza_tensor_find(b->t, name);
    if (!t) bind_fail(b, "required tensor is missing: %s", name);
    return t;
}

#endif
