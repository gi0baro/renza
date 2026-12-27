/* renza's image encoder: DwarfStar's native Qwen3.8 (Qwen3-VL) vision tower
 * on CUDA, over a llama.cpp mmproj GGUF (clip / qwen3vl_merger). */
#ifndef RENZA_VISION_H
#define RENZA_VISION_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RENZA_VISION_MIN_TOKENS 64u
#define RENZA_VISION_MAX_TOKENS_LIMIT 16383u
#define RENZA_VISION_IMAGE_FINGERPRINT_BYTES 32u

typedef struct renza_vision_encoder renza_vision_encoder;

/* One encoded image.  rows is token_count x embd_dim floats from malloc
 * (released with free()).  Qwen rows are in raster order over the merged
 * grid: row i is at x = i % grid_width, y = i / grid_width (ds4's
 * 2x2-window patch order makes merged row i the window at that position).
 * fingerprint is the SHA-256 of the decoded, oriented image. */
typedef struct {
    float *rows;
    uint32_t token_count;
    uint32_t embd_dim;
    uint32_t grid_width;
    uint32_t grid_height;
    uint8_t fingerprint[RENZA_VISION_IMAGE_FINGERPRINT_BYTES];
} renza_vision_rows;

/* One contiguous 256-byte-aligned device range, ready for use on return,
 * or NULL on failure. Both callbacks are required for a non-NULL lender.
 * release runs after synchronization, also on failure. NULL lender means
 * cudaMalloc/cudaFree. CPU mode never calls the lender. */
typedef struct {
    void *context;
    void *(*borrow)(void *context, size_t bytes);
    void (*release)(void *context, void *device, size_t bytes);
} renza_vision_lender;

/* Pins the mmproj tensor data in host memory, creates the CUDA0 cuBLAS
 * handle and encodes one blank image of max_tokens in device memory it
 * frees again, so the handle's own allocations exist before anything else
 * sizes itself to the card. max_tokens is in [RENZA_VISION_MIN_TOKENS,
 * RENZA_VISION_MAX_TOKENS_LIMIT].
 * Only one encoder may be open in a process.  NULL with a message in err
 * on failure. */
renza_vision_encoder *renza_vision_encoder_open(const char *mmproj_path, uint32_t max_tokens,
                                                char *err, size_t errlen);
/* The width of a row (the mmproj's projection_dim). */
uint32_t renza_vision_encoder_embd_dim(const renza_vision_encoder *enc);
/* Decodes a PNG or JPEG held in memory, resizes it to between
 * RENZA_VISION_MIN_TOKENS and the encoder's max tokens and encodes it.  On
 * success *out is new rows the caller owns; otherwise *out is zeroed and
 * err holds the reason. */
bool renza_vision_encoder_encode(renza_vision_encoder *enc, const uint8_t *encoded, size_t encoded_len,
                                 const renza_vision_lender *lender, renza_vision_rows *out,
                                 char *err, size_t errlen);
/* What renza_vision_encoder_encode returns for the same bytes, with rows
 * NULL: decodes the image and sizes it, never touches the card.  Reads only
 * what is fixed at open, so it may run beside an encode on another thread.
 * Same error contract as renza_vision_encoder_encode. */
bool renza_vision_encoder_plan(const renza_vision_encoder *enc, const uint8_t *encoded, size_t encoded_len,
                               renza_vision_rows *out, char *err, size_t errlen);
/* For the Qwen lender's release callback: NULL if synchronization succeeded,
 * otherwise the CUDA error. In the latter case the range cannot be reused. */
const char *renza_vision_encoder_sync_error(void);
/* Frees rows and zeroes *rows.  NULL is a no-op. */
void renza_vision_rows_free(renza_vision_rows *rows);
void renza_vision_encoder_close(renza_vision_encoder *enc);

/* Mistral 5: the encoder is appended to the language GGUF. GPU mode pins
 * the tensor data at open; gpu=false selects the memory-mapped CPU reference.
 * GPU mode uses the caller's current CUDA device. No CPU fallback. */
typedef struct renza_mistral5_vision renza_mistral5_vision;
renza_mistral5_vision *renza_mistral5_vision_open(const char *model_path, bool gpu,
                                                 char *err, size_t errlen);

/* Same ownership and error contract as renza_vision_encoder_encode. The
 * grid excludes separators. With breaks enabled and both markers present,
 * token_count = (grid_width + 1) * grid_height: each raster line ends in
 * the language embedding of [IMG_BREAK], or [IMG_END] on the last line. */
bool renza_mistral5_vision_encode(const renza_mistral5_vision *enc, const uint8_t *encoded,
                                 size_t encoded_len, const renza_vision_lender *lender,
                                 renza_vision_rows *out, char *err, size_t errlen);
/* renza_mistral5_vision_encode's result without rows (rows NULL), from the
 * decoded image's dimensions; reads only what is fixed at open, never the card. */
bool renza_mistral5_vision_plan(const renza_mistral5_vision *enc, const uint8_t *encoded,
                                size_t encoded_len, renza_vision_rows *out, char *err, size_t errlen);
void renza_mistral5_vision_close(renza_mistral5_vision *enc);

#ifdef __cplusplus
}
#endif

#endif
