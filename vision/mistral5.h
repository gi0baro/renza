/* DwarfStar's Mistral 5 vision encoder, ds4.c (MIT). */
#ifndef RENZA_MISTRAL5_VISION_H
#define RENZA_MISTRAL5_VISION_H

#include "renza_vision.h"
#include "gguf.h"

#define DS4_M5_VISION_MAX_LAYERS 64

typedef struct {
    uint32_t dim;
    uint32_t ff_dim;
    uint32_t n_layers;
    uint32_t n_heads;
    uint32_t head_dim;
    uint32_t patch_size;
    uint32_t spatial_merge_size;
    uint32_t max_image_size;
    uint32_t proj_dim;
    float    rope_theta;
    float    norm_eps;
    bool     gelu_tanh;
    bool     use_img_breaks;
    float    mean[3];
    float    std[3];
    const renza_tensor *patch_conv;
    const renza_tensor *ln_pre;
    const renza_tensor *pre_proj_norm;
    const renza_tensor *patch_merger;
    const renza_tensor *proj0_w;
    const renza_tensor *proj0_b;
    const renza_tensor *proj2_w;
    const renza_tensor *proj2_b;
    struct {
        uint64_t offset, bytes;
        const renza_tensor *attn_norm;
        const renza_tensor *attn_q;
        const renza_tensor *attn_k;
        const renza_tensor *attn_v;
        const renza_tensor *attn_out;
        const renza_tensor *ffn_norm;
        const renza_tensor *ffn_gate;
        const renza_tensor *ffn_down;
        const renza_tensor *ffn_up;
    } layer[DS4_M5_VISION_MAX_LAYERS];
} m5_weights;

struct renza_mistral5_vision {
    renza_model model;
    renza_tensor_table table;
    m5_weights w;
    uint8_t *pinned;
    float *markers;  /* [IMG_BREAK], [IMG_END] */
};

#ifdef __cplusplus
extern "C" {
#endif

bool m5_vis_gpu(const renza_mistral5_vision *enc, float *h, const float *cs, const float *sn,
                uint32_t rows, const renza_vision_lender *lender, char *err, size_t errlen);

#ifdef __cplusplus
}
#endif

#endif
