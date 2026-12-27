/* Mistral 5 vision encoder and prompt span, from DwarfStar's ds4.c (MIT). */
#include "mistral5.h"
#include "mistral5_ref.h"
#include "binder.h"
#include "image.h"

#include <cuda_runtime_api.h>
#include <float.h>
#include <pthread.h>

static const renza_tensor *matrix(binder *b, const char *name, uint64_t in, uint64_t out) {
    const renza_tensor *t = required_tensor(b, name);
    if (t && (!tensor_type_is_m5_matrix(t->type) || t->ndim != 2 || t->dim[0] != in || t->dim[1] != out))
        bind_fail(b, "invalid Mistral 5 matrix: %s", name);
    return t;
}

static const renza_tensor *vector(binder *b, const char *name, uint64_t n, bool optional) {
    const renza_tensor *t = optional ? renza_tensor_find(b->t, name) : required_tensor(b, name);
    if (t && (t->type != DS4_TENSOR_F32 || t->ndim != 1 || t->dim[0] != n))
        bind_fail(b, "invalid Mistral 5 vector: %s", name);
    return t;
}

/* --- Mistral 5 Vision Encoder (Pixtral-style ViT + 2D RoPE + PatchMerger + GELU MLP) --- */

static void mistral5_vision_weights_bind(binder *b, m5_weights *vw) {
    const renza_model *vm = b->m;
    renza_str arch = {0};
    if (!renza_model_get_string(vm, "general.architecture", &arch) || !str_is(arch, "mistral5-vision")) {
        bind_fail(b, "expected a Mistral 5 vision encoder");
        return;
    }
    vw->dim                = required_u32(b, "mistral5.vision.embedding_length");
    vw->ff_dim             = required_u32(b, "mistral5.vision.feed_forward_length");
    vw->n_layers           = required_u32(b, "mistral5.vision.block_count");
    vw->n_heads            = required_u32(b, "mistral5.vision.attention.head_count");
    vw->patch_size         = required_u32(b, "mistral5.vision.patch_size");
    vw->spatial_merge_size = required_u32(b, "mistral5.vision.spatial_merge_size");
    vw->max_image_size     = required_u32(b, "mistral5.vision.image_size");
    vw->proj_dim           = required_u32(b, "mistral5.vision.projection_dim");
    if (vw->n_layers == 0 || vw->n_layers > DS4_M5_VISION_MAX_LAYERS ||
        vw->n_heads == 0 || (vw->dim % vw->n_heads) != 0 ||
        vw->patch_size == 0 || vw->spatial_merge_size == 0) {
        bind_fail(b, "invalid Mistral 5 vision encoder metadata");
        return;
    }
    vw->head_dim = vw->dim / vw->n_heads;
    if ((vw->head_dim & 3u) != 0u) {
        bind_fail(b, "Mistral 5 vision head_dim must be a multiple of 4 for 2D RoPE");
        return;
    }
    vw->rope_theta = 10000.0f;
    (void)model_get_f32_compat(vm, "mistral5.vision.rope_theta", &vw->rope_theta);
    vw->norm_eps = 1e-5f;
    (void)model_get_f32_compat(vm, "mistral5.vision.norm_eps", &vw->norm_eps);
    uint32_t gt = 0;
    if (renza_model_get_u32(vm, "mistral5.vision.gelu_tanh", &gt)) vw->gelu_tanh = (gt != 0);
    vw->use_img_breaks = true;
    uint32_t uib = 1;
    if (renza_model_get_u32(vm, "mistral5.vision.use_img_breaks", &uib)) vw->use_img_breaks = (uib != 0);
    vw->mean[0] = 0.48145466f; vw->mean[1] = 0.45782750f; vw->mean[2] = 0.40821073f;
    vw->std[0]  = 0.26862954f; vw->std[1]  = 0.26130258f; vw->std[2]  = 0.27577711f;
    (void)model_get_f32_compat(vm, "mistral5.vision.image_mean_r", &vw->mean[0]);
    (void)model_get_f32_compat(vm, "mistral5.vision.image_mean_g", &vw->mean[1]);
    (void)model_get_f32_compat(vm, "mistral5.vision.image_mean_b", &vw->mean[2]);
    (void)model_get_f32_compat(vm, "mistral5.vision.image_std_r", &vw->std[0]);
    (void)model_get_f32_compat(vm, "mistral5.vision.image_std_g", &vw->std[1]);
    (void)model_get_f32_compat(vm, "mistral5.vision.image_std_b", &vw->std[2]);

    const uint64_t D = vw->dim, FF = vw->ff_dim, E = vw->proj_dim;
    const uint64_t P = vw->patch_size, S = vw->spatial_merge_size;
    if (!D || !FF || !E || !vw->max_image_size || P > 256u || S > 32u ||
        vw->max_image_size > 16384u || P*S > vw->max_image_size) {
        bind_fail(b, "invalid Mistral 5 vision dimensions");
        return;
    }

    vw->patch_conv    = matrix(b, "v.patch_conv.weight", 3*P*P, D);
    vw->ln_pre        = vector(b, "v.ln_pre.weight", D, true);
    vw->pre_proj_norm = vector(b, "v.pre_proj_norm.weight", D, true);
    vw->patch_merger  = matrix(b, "v.patch_merger.weight", D*S*S, D);
    vw->proj0_w       = matrix(b, "v.proj.0.weight", D, E);
    vw->proj0_b       = vector(b, "v.proj.0.bias", E, true);
    vw->proj2_w       = matrix(b, "v.proj.2.weight", E, E);
    vw->proj2_b       = vector(b, "v.proj.2.bias", E, true);

    for (uint32_t i = 0; i < vw->n_layers && !b->failed; i++) {
        char name[96];
#define VIS_NAME(suffix) (snprintf(name, sizeof(name), "v.blk.%u.%s.weight", i, suffix), name)
        vw->layer[i].attn_norm = vector(b, VIS_NAME("attn_norm"), D, false);
        vw->layer[i].attn_q    = matrix(b, VIS_NAME("attn_q"), D, D);
        vw->layer[i].attn_k    = matrix(b, VIS_NAME("attn_k"), D, D);
        vw->layer[i].attn_v    = matrix(b, VIS_NAME("attn_v"), D, D);
        vw->layer[i].attn_out  = matrix(b, VIS_NAME("attn_out"), D, D);
        vw->layer[i].ffn_norm  = vector(b, VIS_NAME("ffn_norm"), D, false);
        vw->layer[i].ffn_gate  = matrix(b, VIS_NAME("ffn_gate"), D, FF);
        vw->layer[i].ffn_down  = matrix(b, VIS_NAME("ffn_down"), FF, D);
        vw->layer[i].ffn_up    = matrix(b, VIS_NAME("ffn_up"), D, FF);
#undef VIS_NAME
        if (b->failed) return;

        /* One transfer, independent of tensor directory order. */
        const renza_tensor *t[] = {
            vw->layer[i].attn_norm, vw->layer[i].attn_q, vw->layer[i].attn_k,
            vw->layer[i].attn_v, vw->layer[i].attn_out, vw->layer[i].ffn_norm,
            vw->layer[i].ffn_gate, vw->layer[i].ffn_down, vw->layer[i].ffn_up,
        };
        uint64_t start = UINT64_MAX, end = 0;
        for (size_t j = 0; j < sizeof(t) / sizeof(t[0]); j++) {
            if (t[j]->offset < start) start = t[j]->offset;
            if (t[j]->offset + t[j]->bytes > end) end = t[j]->offset + t[j]->bytes;
        }
        vw->layer[i].offset = start;
        vw->layer[i].bytes = end - start;
    }
}

/* Keep the whole stack on device. The patch extractor and final spatial
 * merge are shared with the CPU reference. Only one residual stream crosses
 * the device boundary in each direction. */
static bool m5_vis_bf16(const m5_weights *vw) {
    if (vw->head_dim != 128) return false;
    for (uint32_t i = 0; i < vw->n_layers; i++) {
        if (vw->layer[i].attn_q->type != DS4_TENSOR_BF16 ||
            vw->layer[i].attn_k->type != DS4_TENSOR_BF16 ||
            vw->layer[i].attn_v->type != DS4_TENSOR_BF16 ||
            vw->layer[i].attn_out->type != DS4_TENSOR_BF16 ||
            vw->layer[i].ffn_gate->type != DS4_TENSOR_BF16 ||
            vw->layer[i].ffn_up->type != DS4_TENSOR_BF16 ||
            vw->layer[i].ffn_down->type != DS4_TENSOR_BF16) return false;
    }
    return true;
}

static bool take_vision(renza_model *vision, renza_model *lm, const renza_tensor_table *t,
                        char *err, size_t errlen) {
    uint64_t end = t->data_pos;
    for (uint64_t i = 0; i < t->n; i++) {
        const renza_tensor *tensor = t->tensors + i;
        if (!tensor->bytes) {
            renza_set_error(err, errlen, "unknown language tensor size locating Mistral 5 vision");
            return false;
        }
        if (end < tensor->offset + tensor->bytes) end = tensor->offset + tensor->bytes;
    }
    const uint64_t alignment = 65536;
    const uint64_t offset = (end + alignment - 1) / alignment * alignment;
    return renza_model_take_tail(vision, lm, offset, err, errlen);
}

static void bind_language(binder *b, renza_mistral5_vision *enc) {
    renza_str arch;
    if (!renza_model_get_string(b->m, "general.architecture", &arch) || !str_is(arch, "mistral5")) {
        bind_fail(b, "expected a Mistral 5 language model");
        return;
    }
    const uint32_t E = required_u32(b, "mistral5.embedding_length");
    config_expect_u32(b, "Mistral 5 vision projection_dim", enc->w.proj_dim, E);
    renza_array_ref tokens;
    if (!renza_model_get_array(b->m, "tokenizer.ggml.tokens", &tokens) || tokens.type != GGUF_VALUE_STRING) {
        bind_fail(b, "expected tokenizer.ggml.tokens string array");
        return;
    }
    const renza_tensor *emb = matrix(b, "token_embd.weight", E, tokens.len);
    if (b->failed || !enc->w.use_img_breaks) return;

    renza_cursor c = renza_cursor_at(b->m, tokens.data_pos);
    uint64_t brk = tokens.len, end = tokens.len;
    for (uint64_t i = 0; i < tokens.len; i++) {
        renza_str tok;
        if (!renza_cursor_string(&c, &tok)) {
            bind_fail(b, "%s", c.error);
            return;
        }
        if (str_is(tok, "[IMG_BREAK]")) brk = i;
        if (str_is(tok, "[IMG_END]")) end = i;
        if (brk < tokens.len && end < tokens.len) {
            const uint8_t *data = b->m->map + emb->offset;
            enc->markers = xmalloc((size_t)2 * E * sizeof(float));
            qwen4_ref_row(data, emb, brk, enc->markers);
            qwen4_ref_row(data, emb, end, enc->markers + E);
            return;
        }
    }
}

renza_mistral5_vision *renza_mistral5_vision_open(const char *model_path, bool gpu,
                                                 char *err, size_t errlen) {
    renza_model lm;
    if (!renza_model_open(&lm, model_path, err, errlen)) return NULL;
    renza_tensor_table text = {0};
    renza_mistral5_vision *enc = xcalloc(1, sizeof(*enc));
    enc->model.fd = -1;
    if (!renza_model_read_tensors(&lm, &text, err, errlen) ||
        !take_vision(&enc->model, &lm, &text, err, errlen) ||
        !renza_model_read_tensors(&enc->model, &enc->table, err, errlen)) goto fail;

    binder b = {.m = &enc->model, .t = &enc->table, .err = err, .errlen = errlen};
    mistral5_vision_weights_bind(&b, &enc->w);
    if (b.failed) goto fail;
    b.m = &lm;
    b.t = &text;
    bind_language(&b, enc);
    if (b.failed) goto fail;
    if (gpu) {
        if (!m5_vis_bf16(&enc->w)) {
            renza_set_error(err, errlen, "Mistral 5 GPU blocks require BF16 matrices and head_dim 128");
            goto fail;
        }
        const size_t bytes = enc->model.size - enc->table.data_pos;
        cudaError_t status = cudaMallocHost((void **)&enc->pinned, bytes);
        if (status != cudaSuccess) {
            renza_set_error(err, errlen, "pinning Mistral 5 weights: %s", cudaGetErrorString(status));
            goto fail;
        }
        memcpy(enc->pinned, enc->model.map + enc->table.data_pos, bytes);
    }
    renza_tensor_table_free(&text);
    renza_model_close(&lm);
    return enc;

fail:
    renza_tensor_table_free(&text);
    renza_model_close(&lm);
    renza_mistral5_vision_close(enc);
    return NULL;
}

void renza_mistral5_vision_close(renza_mistral5_vision *enc) {
    if (!enc) return;
    if (enc->pinned) cudaFreeHost(enc->pinned);
    free(enc->markers);
    renza_tensor_table_free(&enc->table);
    renza_model_close(&enc->model);
    free(enc);
}

static bool m5_finite(const float *p) {
    uint32_t bits;
    memcpy(&bits, p, sizeof(bits));
    return (bits & 0x7f800000u) != 0x7f800000u;
}

typedef struct {
    const renza_mistral5_vision *vm;
    const renza_tensor *w;
    const float *x;
    float *y;
    uint32_t n_tok, in_dim, out_dim, tid, n_threads;
} m5_vis_mm_task;

static void *m5_vis_mm_worker(void *arg) {
    m5_vis_mm_task *t = (m5_vis_mm_task *)arg;
    for (uint32_t i = t->tid; i < t->n_tok; i += t->n_threads) {
        qwen4_ref_matvec(t->vm, t->w, t->x + (size_t)i * t->in_dim, t->y + (size_t)i * t->out_dim);
    }
    return NULL;
}

static void m5_vis_mm_mt(const renza_mistral5_vision *vm, const renza_tensor *w,
                         const float *x, float *y, uint32_t n_tok) {
    const uint32_t in_dim = (uint32_t)w->dim[0];
    const uint32_t out_dim = (uint32_t)(w->ndim >= 2 ? w->dim[1] : 1u);
    uint32_t nt = 8u;
    if (n_tok < nt) nt = n_tok;
    if (nt <= 1u) {
        for (uint32_t i = 0; i < n_tok; i++) {
            qwen4_ref_matvec(vm, w, x + (size_t)i * in_dim, y + (size_t)i * out_dim);
        }
        return;
    }
    pthread_t th[16];
    m5_vis_mm_task tasks[16];
    if (nt > 16u) nt = 16u;
    for (uint32_t k = 0; k < nt; k++) {
        tasks[k].vm = vm; tasks[k].w = w; tasks[k].x = x; tasks[k].y = y;
        tasks[k].n_tok = n_tok; tasks[k].in_dim = in_dim; tasks[k].out_dim = out_dim;
        tasks[k].tid = k; tasks[k].n_threads = nt;
        if (k > 0 && pthread_create(&th[k], NULL, m5_vis_mm_worker, &tasks[k]) != 0)
            renza_die("Mistral 5 vision: pthread_create failed");
    }
    m5_vis_mm_worker(&tasks[0]);
    for (uint32_t k = 1; k < nt; k++) {
        if (pthread_join(th[k], NULL) != 0) renza_die("Mistral 5 vision: pthread_join failed");
    }
}

static inline float m5_vis_gelu(float x, bool tanh_approx) {
    if (tanh_approx) {
        const float c = 0.7978845608028654f; /* sqrt(2/pi) */
        return 0.5f * x * (1.0f + tanhf(c * (x + 0.044715f * x * x * x)));
    }
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
}

static void m5_vis_cpu(const renza_mistral5_vision *vm, const m5_weights *vw,
                        float *h, const float *rope_cos, const float *rope_sin, uint32_t Np) {
    const uint32_t D = vw->dim, FF = vw->ff_dim, H = vw->n_heads;
    const uint32_t HD = vw->head_dim, half = HD / 2u;
    float *xn   = xmalloc((size_t)Np * D * sizeof(float));
    float *Q    = xmalloc((size_t)Np * D * sizeof(float));
    float *Kbuf = xmalloc((size_t)Np * D * sizeof(float));
    float *Vbuf = xmalloc((size_t)Np * D * sizeof(float));
    float *O    = xmalloc((size_t)Np * D * sizeof(float));
    float *tmp  = xmalloc((size_t)Np * D * sizeof(float));
    float *fg   = xmalloc((size_t)Np * FF * sizeof(float));
    float *fu   = xmalloc((size_t)Np * FF * sizeof(float));
    float *sc   = xmalloc((size_t)Np * sizeof(float));
    const float scale = 1.0f / sqrtf((float)HD);

    for (uint32_t il = 0; il < vw->n_layers; il++) {
        const float *an = qwen4_ref_f32(vm, vw->layer[il].attn_norm);
        for (uint32_t i = 0; i < Np; i++) {
            qwen4_ref_rms(xn + (size_t)i * D, h + (size_t)i * D, an, D, vw->norm_eps);
        }
        m5_vis_mm_mt(vm, vw->layer[il].attn_q, xn, Q, Np);
        m5_vis_mm_mt(vm, vw->layer[il].attn_k, xn, Kbuf, Np);
        m5_vis_mm_mt(vm, vw->layer[il].attn_v, xn, Vbuf, Np);

        /* Apply interleaved complex 2D RoPE to Q and K */
        for (uint32_t i = 0; i < Np; i++) {
            const float *rc = rope_cos + (size_t)i * half;
            const float *rs = rope_sin + (size_t)i * half;
            for (uint32_t hd = 0; hd < H; hd++) {
                float *qh = Q + ((size_t)i * H + hd) * HD;
                float *kh = Kbuf + ((size_t)i * H + hd) * HD;
                for (uint32_t j = 0; j < half; j++) {
                    const float c = rc[j], s = rs[j];
                    const float q0 = qh[2u * j], q1 = qh[2u * j + 1u];
                    qh[2u * j]      = q0 * c - q1 * s;
                    qh[2u * j + 1u] = q0 * s + q1 * c;
                    const float k0 = kh[2u * j], k1 = kh[2u * j + 1u];
                    kh[2u * j]      = k0 * c - k1 * s;
                    kh[2u * j + 1u] = k0 * s + k1 * c;
                }
            }
        }

        /* Bidirectional softmax attention */
        memset(O, 0, (size_t)Np * D * sizeof(float));
        for (uint32_t hd = 0; hd < H; hd++) {
            for (uint32_t i = 0; i < Np; i++) {
                const float *qi = Q + ((size_t)i * H + hd) * HD;
                float mx = -FLT_MAX;
                for (uint32_t j = 0; j < Np; j++) {
                    const float *kj = Kbuf + ((size_t)j * H + hd) * HD;
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < HD; d++) dot += qi[d] * kj[d];
                    sc[j] = dot * scale;
                    if (sc[j] > mx) mx = sc[j];
                }
                double denom = 0.0;
                for (uint32_t j = 0; j < Np; j++) {
                    sc[j] = expf(sc[j] - mx);
                    denom += (double)sc[j];
                }
                const float inv_d = (float)(1.0 / denom);
                float *oi = O + ((size_t)i * H + hd) * HD;
                for (uint32_t j = 0; j < Np; j++) {
                    const float p = sc[j] * inv_d;
                    const float *vj = Vbuf + ((size_t)j * H + hd) * HD;
                    for (uint32_t d = 0; d < HD; d++) oi[d] += p * vj[d];
                }
            }
        }
        m5_vis_mm_mt(vm, vw->layer[il].attn_out, O, tmp, Np);
        for (size_t i = 0; i < (size_t)Np * D; i++) h[i] += tmp[i];

        /* SwiGLU FFN */
        const float *fn = qwen4_ref_f32(vm, vw->layer[il].ffn_norm);
        for (uint32_t i = 0; i < Np; i++) {
            qwen4_ref_rms(xn + (size_t)i * D, h + (size_t)i * D, fn, D, vw->norm_eps);
        }
        m5_vis_mm_mt(vm, vw->layer[il].ffn_gate, xn, fg, Np);
        m5_vis_mm_mt(vm, vw->layer[il].ffn_up, xn, fu, Np);
        for (size_t i = 0; i < (size_t)Np * FF; i++) {
            const float gv = fg[i];
            fg[i] = (gv / (1.0f + expf(-gv))) * fu[i];
        }
        m5_vis_mm_mt(vm, vw->layer[il].ffn_down, fg, tmp, Np);
        for (size_t i = 0; i < (size_t)Np * D; i++) h[i] += tmp[i];
    }

    free(sc); free(fu); free(fg); free(tmp); free(O); free(Vbuf); free(Kbuf); free(Q); free(xn);
}

/* renza: the resize target, the merged grid and the token count follow from
 * the picture's dimensions alone. The encoder and renza_mistral5_vision_plan
 * share them, as ds4's deepseek_image_grid (93f3f52) does for DeepSeek. */
typedef struct {
    uint32_t th, tw, Hp, Wp, Hm, Wm, tokens;
} m5_grid;

static m5_grid mistral5_image_grid(const renza_mistral5_vision *vm, uint32_t width, uint32_t height) {
    const m5_weights *vw = &vm->w;
    const uint32_t P = vw->patch_size;
    const uint32_t S = vw->spatial_merge_size;
    const uint32_t unit = P * S;
    uint32_t th = height, tw = width;
    const uint32_t max_side = vw->max_image_size;
    if (th > max_side || tw > max_side) {
        const double sc = (double)max_side / (double)(th > tw ? th : tw);
        th = (uint32_t)lround((double)th * sc);
        tw = (uint32_t)lround((double)tw * sc);
    }
    th = ((th + unit / 2u) / unit) * unit;
    tw = ((tw + unit / 2u) / unit) * unit;
    if (th < unit) th = unit;
    if (tw < unit) tw = unit;
    if (th > max_side) th = (max_side / unit) * unit;
    if (tw > max_side) tw = (max_side / unit) * unit;

    m5_grid g = {.th = th, .tw = tw, .Hp = th / P, .Wp = tw / P};
    g.Hm = g.Hp / S;
    g.Wm = g.Wp / S;
    g.tokens = vm->markers ? g.Hm * g.Wm + g.Hm : g.Hm * g.Wm;
    return g;
}

/* What the encoder returns for the image, except the rows. */
static void mistral5_vision_describe(const renza_mistral5_vision *vm, const renza_image *image,
                                     const m5_grid *g, renza_vision_rows *out) {
    out->token_count = g->tokens;
    out->embd_dim = vm->w.proj_dim;
    out->grid_width = g->Wm;
    out->grid_height = g->Hm;
    memcpy(out->fingerprint, image->fingerprint, sizeof(out->fingerprint));
}

static int mistral5_vision_encode_image(const renza_mistral5_vision *vm, const renza_image *image,
                                        const renza_vision_lender *lender, renza_vision_rows *out,
                                        char *err, size_t err_cap) {
    if (!vm || !image || !image->rgb || !image->width || !image->height) {
        if (err && err_cap) snprintf(err, err_cap, "invalid Mistral 5 vision input");
        return 0;
    }
    const m5_weights *vw = &vm->w;
    const uint32_t P = vw->patch_size;
    const uint32_t S = vw->spatial_merge_size;
    const m5_grid g = mistral5_image_grid(vm, image->width, image->height);
    const uint32_t th = g.th, tw = g.tw;
    const uint32_t Hp = g.Hp, Wp = g.Wp;
    const uint32_t Np = Hp * Wp;
    const uint32_t Hm = g.Hm, Wm = g.Wm;
    const uint32_t Nm = Hm * Wm;
    const uint32_t D = vw->dim, HD = vw->head_dim, E = vw->proj_dim;

    /* 1. Bilinear resize + CLIP RGB normalization into CHW float buffer */
    float *chw = xmalloc((size_t)3u * th * tw * sizeof(float));
    for (uint32_t y = 0; y < th; y++) {
        const double sy = ((double)y + 0.5) * (double)image->height / (double)th - 0.5;
        int y0 = (int)floor(sy);
        const double fy = sy - (double)y0;
        int y1 = y0 + 1;
        if (y0 < 0) y0 = 0;
        if (y1 >= (int)image->height) y1 = (int)image->height - 1;
        for (uint32_t x = 0; x < tw; x++) {
            const double sx = ((double)x + 0.5) * (double)image->width / (double)tw - 0.5;
            int x0 = (int)floor(sx);
            const double fx = sx - (double)x0;
            int x1 = x0 + 1;
            if (x0 < 0) x0 = 0;
            if (x1 >= (int)image->width) x1 = (int)image->width - 1;
            const uint8_t *p00 = image->rgb + ((size_t)y0 * image->width + (size_t)x0) * 3u;
            const uint8_t *p01 = image->rgb + ((size_t)y0 * image->width + (size_t)x1) * 3u;
            const uint8_t *p10 = image->rgb + ((size_t)y1 * image->width + (size_t)x0) * 3u;
            const uint8_t *p11 = image->rgb + ((size_t)y1 * image->width + (size_t)x1) * 3u;
            for (uint32_t c = 0; c < 3u; c++) {
                const double v0 = (double)p00[c] * (1.0 - fx) + (double)p01[c] * fx;
                const double v1 = (double)p10[c] * (1.0 - fx) + (double)p11[c] * fx;
                const float val = (float)((v0 * (1.0 - fy) + v1 * fy) / 255.0);
                chw[((size_t)c * th + y) * tw + x] = (val - vw->mean[c]) / vw->std[c];
            }
        }
    }

    /* 2. Extract non-overlapping patches [Np, 3*P*P] in [C, py, px] order */
    const uint32_t patch_dim = 3u * P * P;
    float *patches = xmalloc((size_t)Np * patch_dim * sizeof(float));
    for (uint32_t py = 0; py < Hp; py++) {
        for (uint32_t px = 0; px < Wp; px++) {
            float *dst = patches + ((size_t)py * Wp + px) * patch_dim;
            uint32_t k = 0;
            for (uint32_t c = 0; c < 3u; c++) {
                for (uint32_t dy = 0; dy < P; dy++) {
                    const float *row = chw + ((size_t)c * th + (py * P + dy)) * tw + (px * P);
                    for (uint32_t dx = 0; dx < P; dx++) dst[k++] = row[dx];
                }
            }
        }
    }
    free(chw);

    /* 3. patch_conv + ln_pre */
    float *h = xmalloc((size_t)Np * D * sizeof(float));
    m5_vis_mm_mt(vm, vw->patch_conv, patches, h, Np);
    free(patches);
    if (vw->ln_pre) {
        const float *g = qwen4_ref_f32(vm, vw->ln_pre);
        for (uint32_t i = 0; i < Np; i++) {
            qwen4_ref_rms(h + (size_t)i * D, h + (size_t)i * D, g, D, vw->norm_eps);
        }
    }

    /* 4. Precompute 2D RoPE (freqs[::2] for row, freqs[1::2] for col) */
    const uint32_t half = HD / 2u;
    const uint32_t qtr = HD / 4u;
    float *rope_cos = xmalloc((size_t)Np * half * sizeof(float));
    float *rope_sin = xmalloc((size_t)Np * half * sizeof(float));
    float *inv_freq = xmalloc((size_t)half * sizeof(float));
    for (uint32_t k = 0; k < half; k++) {
        inv_freq[k] = 1.0f / powf(vw->rope_theta, (float)(2u * k) / (float)HD);
    }
    for (uint32_t py = 0; py < Hp; py++) {
        for (uint32_t px = 0; px < Wp; px++) {
            const size_t base = ((size_t)py * Wp + px) * half;
            for (uint32_t m = 0; m < qtr; m++) {
                const float ah = (float)py * inv_freq[2u * m];
                const float aw = (float)px * inv_freq[2u * m + 1u];
                rope_cos[base + m]       = cosf(ah);
                rope_sin[base + m]       = sinf(ah);
                rope_cos[base + qtr + m] = cosf(aw);
                rope_sin[base + qtr + m] = sinf(aw);
            }
        }
    }
    free(inv_freq);

    /* 5. Bidirectional attention and SwiGLU. Keep the CPU reference for
     * small fixtures, CPU inference and non-BF16 encoders. */
    if (vm->pinned) {
        if (!m5_vis_gpu(vm, h, rope_cos, rope_sin, Np, lender, err, err_cap)) {
            free(rope_sin); free(rope_cos); free(h);
            return 0;
        }
    } else {
        m5_vis_cpu(vm, vw, h, rope_cos, rope_sin, Np);
    }
    free(rope_sin); free(rope_cos);

    /* 6. Optional pre_mm_projector_norm */
    if (vw->pre_proj_norm) {
        const float *gn = qwen4_ref_f32(vm, vw->pre_proj_norm);
        for (uint32_t i = 0; i < Np; i++) {
            qwen4_ref_rms(h + (size_t)i * D, h + (size_t)i * D, gn, D, vw->norm_eps);
        }
    }

    /* 7. PatchMerger: unfold [D, Hp, Wp] into channel-outer [D, S, S] per merged token */
    const uint32_t merge_in = D * S * S;
    float *merged_in = xmalloc((size_t)Nm * merge_in * sizeof(float));
    for (uint32_t my = 0; my < Hm; my++) {
        for (uint32_t mx = 0; mx < Wm; mx++) {
            float *dst = merged_in + ((size_t)my * Wm + mx) * merge_in;
            for (uint32_t d = 0; d < D; d++) {
                for (uint32_t sy = 0; sy < S; sy++) {
                    for (uint32_t sx = 0; sx < S; sx++) {
                        const uint32_t py = my * S + sy;
                        const uint32_t px = mx * S + sx;
                        dst[((size_t)d * S + sy) * S + sx] = h[((size_t)py * Wp + px) * D + d];
                    }
                }
            }
        }
    }
    free(h);

    float *merged = xmalloc((size_t)Nm * D * sizeof(float));
    m5_vis_mm_mt(vm, vw->patch_merger, merged_in, merged, Nm);
    free(merged_in);

    /* 8. Vision-Language Projection MLP: proj.0 -> GELU -> proj.2 */
    float *p0 = xmalloc((size_t)Nm * E * sizeof(float));
    m5_vis_mm_mt(vm, vw->proj0_w, merged, p0, Nm);
    free(merged);
    const float *b0 = vw->proj0_b ? qwen4_ref_f32(vm, vw->proj0_b) : NULL;
    for (uint32_t i = 0; i < Nm; i++) {
        float *row = p0 + (size_t)i * E;
        for (uint32_t d = 0; d < E; d++) {
            const float v = row[d] + (b0 ? b0[d] : 0.0f);
            row[d] = m5_vis_gelu(v, vw->gelu_tanh);
        }
    }
    const uint32_t total = g.tokens;
    float *p2 = xmalloc((size_t)total * E * sizeof(float));
    m5_vis_mm_mt(vm, vw->proj2_w, p0, p2, Nm);
    free(p0);
    if (vw->proj2_b) {
        const float *b2 = qwen4_ref_f32(vm, vw->proj2_b);
        for (uint32_t i = 0; i < Nm; i++) {
            float *row = p2 + (size_t)i * E;
            for (uint32_t d = 0; d < E; d++) row[d] += b2[d];
        }
    }

    /* A single NaN can spoil the attention state of every later token.
     * Reject it before the server caches or injects this image. */
    for (size_t i = 0; i < (size_t)Nm * E; i++) {
        if (!m5_finite(p2 + i)) {
            free(p2);
            if (err && err_cap) snprintf(err, err_cap, "Mistral 5 vision encoder produced a non-finite value");
            return 0;
        }
    }

    if (vm->markers) {
        /* Mistral-Common / Pixtral layout: [IMG]*gw [IMG_BREAK] ... [IMG]*gw [IMG_END] */
        for (uint32_t r = Hm; r-- > 0;) {
            float *line = p2 + (size_t)r * (Wm + 1u) * E;
            memmove(line, p2 + (size_t)r * Wm * E, (size_t)Wm * E * sizeof(float));
            const float *marker = vm->markers + (r + 1u == Hm ? E : 0);
            memcpy(line + (size_t)Wm * E, marker, E * sizeof(float));
        }
    }
    out->rows = p2;
    mistral5_vision_describe(vm, image, &g, out);
    return 1;
}

bool renza_mistral5_vision_encode(const renza_mistral5_vision *enc, const uint8_t *encoded,
                                 size_t encoded_len, const renza_vision_lender *lender,
                                 renza_vision_rows *out, char *err, size_t errlen) {
    memset(out, 0, sizeof(*out));
    renza_image image;
    if (!renza_image_decode_memory(&image, encoded, encoded_len, err, errlen)) return false;
    bool ok = mistral5_vision_encode_image(enc, &image, lender, out, err, errlen);
    renza_image_free(&image);
    return ok;
}

bool renza_mistral5_vision_plan(const renza_mistral5_vision *enc, const uint8_t *encoded,
                                size_t encoded_len, renza_vision_rows *out, char *err, size_t errlen) {
    memset(out, 0, sizeof(*out));
    renza_image image;
    if (!renza_image_decode_memory(&image, encoded, encoded_len, err, errlen)) return false;
    const m5_grid g = mistral5_image_grid(enc, image.width, image.height);
    mistral5_vision_describe(enc, &image, &g, out);
    renza_image_free(&image);
    return true;
}
