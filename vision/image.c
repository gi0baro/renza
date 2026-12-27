/* Image decode and preprocessing extracted from DwarfStar's ds4_image.c (MIT). */
#include "image.h"

#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define JPEG_IMPLEMENTATION
#define PNG_IMPLEMENTATION
#include "third_party/iris/jpeg.h"
#include "third_party/iris/png.h"

typedef struct {
    uint32_t state[8];
    uint64_t bytes;
    uint8_t block[64];
    size_t used;
} renza_sha256;

static const uint32_t renza_sha256_k[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

static uint32_t renza_rotr32(uint32_t value, unsigned bits) {
    return (value >> bits) | (value << (32u - bits));
}

static void renza_sha256_block(renza_sha256 *sha, const uint8_t block[64]) {
    uint32_t w[64];
    for (unsigned i = 0; i < 16; i++) {
        w[i] = ((uint32_t)block[i * 4] << 24) |
               ((uint32_t)block[i * 4 + 1] << 16) |
               ((uint32_t)block[i * 4 + 2] << 8) |
               (uint32_t)block[i * 4 + 3];
    }
    for (unsigned i = 16; i < 64; i++) {
        uint32_t s0 = renza_rotr32(w[i - 15], 7) ^ renza_rotr32(w[i - 15], 18) ^
                      (w[i - 15] >> 3);
        uint32_t s1 = renza_rotr32(w[i - 2], 17) ^ renza_rotr32(w[i - 2], 19) ^
                      (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = sha->state[0], b = sha->state[1];
    uint32_t c = sha->state[2], d = sha->state[3];
    uint32_t e = sha->state[4], f = sha->state[5];
    uint32_t g = sha->state[6], h = sha->state[7];
    for (unsigned i = 0; i < 64; i++) {
        uint32_t s1 = renza_rotr32(e, 6) ^ renza_rotr32(e, 11) ^ renza_rotr32(e, 25);
        uint32_t ch = (e & f) ^ (~e & g);
        uint32_t t1 = h + s1 + ch + renza_sha256_k[i] + w[i];
        uint32_t s0 = renza_rotr32(a, 2) ^ renza_rotr32(a, 13) ^ renza_rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = s0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    sha->state[0] += a; sha->state[1] += b;
    sha->state[2] += c; sha->state[3] += d;
    sha->state[4] += e; sha->state[5] += f;
    sha->state[6] += g; sha->state[7] += h;
}

static void renza_sha256_init(renza_sha256 *sha) {
    static const uint32_t initial[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    memcpy(sha->state, initial, sizeof(initial));
    sha->bytes = 0;
    sha->used = 0;
}

static void renza_sha256_update(renza_sha256 *sha, const void *data, size_t len) {
    const uint8_t *p = data;
    sha->bytes += len;
    while (len) {
        size_t take = 64 - sha->used;
        if (take > len) take = len;
        memcpy(sha->block + sha->used, p, take);
        sha->used += take;
        p += take;
        len -= take;
        if (sha->used == 64) {
            renza_sha256_block(sha, sha->block);
            sha->used = 0;
        }
    }
}

static void renza_sha256_final(renza_sha256 *sha, uint8_t out[32]) {
    uint64_t bits = sha->bytes * 8u;
    sha->block[sha->used++] = 0x80;
    if (sha->used > 56) {
        memset(sha->block + sha->used, 0, 64 - sha->used);
        renza_sha256_block(sha, sha->block);
        sha->used = 0;
    }
    memset(sha->block + sha->used, 0, 56 - sha->used);
    for (unsigned i = 0; i < 8; i++) {
        sha->block[63 - i] = (uint8_t)(bits >> (i * 8));
    }
    renza_sha256_block(sha, sha->block);
    for (unsigned i = 0; i < 8; i++) {
        out[i * 4] = (uint8_t)(sha->state[i] >> 24);
        out[i * 4 + 1] = (uint8_t)(sha->state[i] >> 16);
        out[i * 4 + 2] = (uint8_t)(sha->state[i] >> 8);
        out[i * 4 + 3] = (uint8_t)sha->state[i];
    }
}

static void renza_image_error(char *error, size_t cap, const char *message) {
    if (!error || cap == 0) return;
    snprintf(error, cap, "%s", message);
}

static uint16_t renza_exif_u16(const uint8_t *p, int little) {
    return little ? (uint16_t)(p[0] | (p[1] << 8))
                  : (uint16_t)((p[0] << 8) | p[1]);
}

static uint32_t renza_exif_u32(const uint8_t *p, int little) {
    if (little) {
        return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
               ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
    }
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}

static int renza_jpeg_orientation(const uint8_t *data, size_t len) {
    size_t pos = 2;
    while (pos + 4 <= len && data[pos] == 0xff) {
        uint8_t marker = data[pos + 1];
        pos += 2;
        if (marker == 0xd8 || (marker >= 0xd0 && marker <= 0xd9)) continue;
        if (pos + 2 > len) break;
        size_t segment = ((size_t)data[pos] << 8) | data[pos + 1];
        if (segment < 2 || segment > len - pos) break;
        if (marker == 0xe1 && segment >= 14 &&
            memcmp(data + pos + 2, "Exif\0\0", 6) == 0) {
            const uint8_t *tiff = data + pos + 8;
            size_t tiff_len = segment - 8;
            if (tiff_len < 8) break;
            int little = tiff[0] == 'I' && tiff[1] == 'I';
            int big = tiff[0] == 'M' && tiff[1] == 'M';
            if ((!little && !big) || renza_exif_u16(tiff + 2, little) != 42) break;
            uint32_t ifd = renza_exif_u32(tiff + 4, little);
            if (ifd > tiff_len || tiff_len - ifd < 2) break;
            uint16_t count = renza_exif_u16(tiff + ifd, little);
            size_t entries = (size_t)count * 12;
            if (entries > tiff_len - ifd - 2) break;
            for (uint16_t i = 0; i < count; i++) {
                const uint8_t *entry = tiff + ifd + 2 + (size_t)i * 12;
                if (renza_exif_u16(entry, little) == 0x0112 &&
                    renza_exif_u16(entry + 2, little) == 3 &&
                    renza_exif_u32(entry + 4, little) == 1) {
                    int orientation = renza_exif_u16(entry + 8, little);
                    return orientation >= 1 && orientation <= 8 ? orientation : 1;
                }
            }
        }
        if (marker == 0xda) break;
        pos += segment;
    }
    return 1;
}

static int renza_oriented_rgb(
        renza_image *out,
        const uint8_t *pixels,
        uint32_t width,
        uint32_t height,
        uint32_t channels,
        int orientation) {
    uint32_t out_width = orientation >= 5 ? height : width;
    uint32_t out_height = orientation >= 5 ? width : height;
    size_t bytes = (size_t)out_width * out_height * 3;
    uint8_t *rgb = malloc(bytes);
    if (!rgb) return 0;

    for (uint32_t y = 0; y < height; y++) {
        for (uint32_t x = 0; x < width; x++) {
            uint32_t ox = x, oy = y;
            switch (orientation) {
                case 2: ox = width - 1 - x; break;
                case 3: ox = width - 1 - x; oy = height - 1 - y; break;
                case 4: oy = height - 1 - y; break;
                case 5: ox = y; oy = x; break;
                case 6: ox = height - 1 - y; oy = x; break;
                case 7: ox = height - 1 - y; oy = width - 1 - x; break;
                case 8: ox = y; oy = width - 1 - x; break;
                default: break;
            }
            const uint8_t *src = pixels + ((size_t)y * width + x) * channels;
            uint8_t *dst = rgb + ((size_t)oy * out_width + ox) * 3;
            if (channels < 3) {
                dst[0] = dst[1] = dst[2] = src[0];
            } else {
                dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2];
            }
        }
    }

    out->width = out_width;
    out->height = out_height;
    out->rgb = rgb;
    renza_sha256 sha;
    renza_sha256_init(&sha);
    renza_sha256_update(&sha, &out_width, sizeof(out_width));
    renza_sha256_update(&sha, &out_height, sizeof(out_height));
    renza_sha256_update(&sha, rgb, bytes);
    renza_sha256_final(&sha, out->fingerprint);
    return 1;
}

int renza_image_decode_memory(
        renza_image *out,
        const uint8_t *encoded,
        size_t encoded_len,
        char *error,
        size_t error_cap) {
    if (!out) return 0;
    memset(out, 0, sizeof(*out));
    if (!encoded || encoded_len == 0 || encoded_len > RENZA_IMAGE_MAX_ENCODED_BYTES) {
        renza_image_error(error, error_cap, "image is empty or exceeds the 64 MiB encoded limit");
        return 0;
    }

    if (encoded_len >= 8 &&
        memcmp(encoded, "\x89PNG\r\n\x1a\n", 8) == 0) {
        png_image *decoded = png_load_mem(encoded, encoded_len);
        if (!decoded) {
            renza_image_error(error, error_cap, "invalid or unsupported PNG image");
            return 0;
        }
        int ok = renza_oriented_rgb(out, decoded->data,
                                  (uint32_t)decoded->width,
                                  (uint32_t)decoded->height,
                                  (uint32_t)decoded->channels, 1);
        png_free(decoded);
        if (!ok) renza_image_error(error, error_cap, "unable to allocate decoded PNG pixels");
        return ok;
    }
    if (encoded_len >= 2 && encoded[0] == 0xff && encoded[1] == 0xd8) {
        jpeg_image *decoded = jpeg_load_mem(encoded, encoded_len);
        if (!decoded) {
            renza_image_error(error, error_cap, "invalid or unsupported JPEG image");
            return 0;
        }
        int orientation = renza_jpeg_orientation(encoded, encoded_len);
        int ok = renza_oriented_rgb(out, decoded->data,
                                  (uint32_t)decoded->width,
                                  (uint32_t)decoded->height,
                                  (uint32_t)decoded->channels, orientation);
        jpeg_free(decoded);
        if (!ok) renza_image_error(error, error_cap, "unable to allocate decoded JPEG pixels");
        return ok;
    }

    renza_image_error(error, error_cap, "image must be JPEG or PNG");
    return 0;
}

int renza_image_decode_file(
        renza_image *out,
        const char *path,
        char *error,
        size_t error_cap) {
    if (!out || !path || !path[0]) {
        renza_image_error(error, error_cap, "image path is empty");
        return 0;
    }
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        if (error && error_cap) snprintf(error, error_cap, "%s: %s", path, strerror(errno));
        return 0;
    }
    if (fseek(fp, 0, SEEK_END) != 0) goto io_error;
    long end = ftell(fp);
    if (end <= 0 || (unsigned long)end > RENZA_IMAGE_MAX_ENCODED_BYTES) {
        fclose(fp);
        renza_image_error(error, error_cap, "image is empty or exceeds the 64 MiB encoded limit");
        return 0;
    }
    if (fseek(fp, 0, SEEK_SET) != 0) goto io_error;
    size_t len = (size_t)end;
    uint8_t *data = malloc(len);
    if (!data) {
        fclose(fp);
        renza_image_error(error, error_cap, "unable to allocate encoded image buffer");
        return 0;
    }
    if (fread(data, 1, len, fp) != len) {
        free(data);
        goto io_error;
    }
    fclose(fp);
    int ok = renza_image_decode_memory(out, data, len, error, error_cap);
    free(data);
    return ok;

io_error:
    if (error && error_cap) snprintf(error, error_cap, "%s: %s", path, strerror(errno));
    fclose(fp);
    return 0;
}

void renza_image_free(renza_image *image) {
    if (!image) return;
    free(image->rgb);
    memset(image, 0, sizeof(*image));
}

static double renza_cubic(double x, double a) {
    x = fabs(x);
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    if (x < 2.0) return ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a;
    return 0.0;
}

typedef struct {
    const uint8_t *src;
    float *dst;
    uint32_t src_width, src_height, dst_width, dst_height, dst_stride;
    uint32_t first_y, end_y;
} renza_resize_rows;

static void *renza_resize_bicubic_rows(void *context) {
    const renza_resize_rows *rows = context;
    const uint8_t *src = rows->src;
    float *dst = rows->dst;
    const uint32_t src_width = rows->src_width, src_height = rows->src_height;
    const uint32_t dst_width = rows->dst_width, dst_height = rows->dst_height;
    const uint32_t dst_stride = rows->dst_stride;
    double scale_x = (double)src_width / dst_width;
    double scale_y = (double)src_height / dst_height;
    double filter_x = scale_x >= 1.0 ? 1.0 / scale_x : 1.0;
    double filter_y = scale_y >= 1.0 ? 1.0 / scale_y : 1.0;
    double support_x = scale_x >= 1.0 ? 2.0 * scale_x : 2.0;
    double support_y = scale_y >= 1.0 ? 2.0 * scale_y : 2.0;

    for (uint32_t dy = rows->first_y; dy < rows->end_y; dy++) {
        double center_y = scale_y * ((double)dy + 0.5);
        int y0 = (int)(center_y - support_y + 0.5);
        int y1 = (int)(center_y + support_y + 0.5);
        if (y0 < 0) y0 = 0;
        if (y1 > (int)src_height) y1 = (int)src_height;
        for (uint32_t dx = 0; dx < dst_width; dx++) {
            double center_x = scale_x * ((double)dx + 0.5);
            int x0 = (int)(center_x - support_x + 0.5);
            int x1 = (int)(center_x + support_x + 0.5);
            if (x0 < 0) x0 = 0;
            if (x1 > (int)src_width) x1 = (int)src_width;
            double sum[3] = {0, 0, 0};
            double weight_sum = 0;
            for (int iy = y0; iy < y1; iy++) {
                double wy = renza_cubic(((double)iy + 0.5 - center_y) * filter_y,
                                      -0.5);
                for (int ix = x0; ix < x1; ix++) {
                    double wx = renza_cubic(((double)ix + 0.5 - center_x) * filter_x,
                                          -0.5);
                    double weight = wx * wy;
                    const uint8_t *pixel = src +
                        ((size_t)iy * src_width + (uint32_t)ix) * 3;
                    sum[0] += pixel[0] * weight;
                    sum[1] += pixel[1] * weight;
                    sum[2] += pixel[2] * weight;
                    weight_sum += weight;
                }
            }
            float *pixel = dst + ((size_t)dy * dst_stride + dx) * 3;
            for (unsigned c = 0; c < 3; c++) {
                double value = round(sum[c] / weight_sum);
                if (value < 0.0) value = 0.0;
                if (value > 255.0) value = 255.0;
                pixel[c] = (float)value;
            }
        }
    }
    return NULL;
}

static void renza_resize_rgb_bicubic(
        const uint8_t *src,
        uint32_t src_width,
        uint32_t src_height,
        float *dst,
        uint32_t dst_width,
        uint32_t dst_height,
        uint32_t dst_stride) {
    enum { MAX_WORKERS = 8 };
    /* Separate output row ranges use the original horizontal and vertical
     * coordinates, including when the destination is a padded canvas. */
    const uint64_t work = (uint64_t)(src_width > dst_width ? src_width : dst_width) *
                          (src_height > dst_height ? src_height : dst_height);
    uint32_t workers = work / 65536u < MAX_WORKERS ? (uint32_t)(work / 65536u) : MAX_WORKERS;
    if (workers > dst_height) workers = dst_height;
    renza_resize_rows whole = {src, dst, src_width, src_height, dst_width, dst_height,
                             dst_stride, 0, dst_height};
    if (workers < 2u) {
        renza_resize_bicubic_rows(&whole);
        return;
    }
    renza_resize_rows rows[MAX_WORKERS];
    pthread_t threads[MAX_WORKERS - 1];
    uint32_t started = 0;
    for (; started + 1u < workers; started++) {
        rows[started] = whole;
        rows[started].first_y = (uint64_t)dst_height * started / workers;
        rows[started].end_y = (uint64_t)dst_height * (started + 1u) / workers;
        if (pthread_create(&threads[started], NULL, renza_resize_bicubic_rows, &rows[started])) break;
    }
    whole.first_y = (uint64_t)dst_height * started / workers;
    renza_resize_bicubic_rows(&whole);
    for (uint32_t i = 0; i < started; i++) {
        if (pthread_join(threads[i], NULL)) abort();
    }
}

int renza_image_size_qwen4(
        renza_image_patches *out,
        uint32_t width,
        uint32_t height,
        uint32_t min_image_tokens,
        uint32_t max_image_tokens,
        char *error,
        size_t error_cap) {
    const uint32_t patch = 16, factor = 32;
    memset(out, 0, sizeof(*out));
    if (width == 0 || height == 0 || min_image_tokens == 0 || max_image_tokens < min_image_tokens) {
        renza_image_error(error, error_cap, "invalid Qwen3.8 image preprocessing parameters");
        return 0;
    }
    const double h = height, w = width;
    if (fmax(h, w) / fmin(h, w) > 200.0) {
        renza_image_error(error, error_cap, "image aspect ratio must be below 200");
        return 0;
    }
    /* Qwen2VL smart_resize: round to the factor, then scale into [min, max] pixels */
    const double min_pixels = (double)min_image_tokens * factor * factor;
    const double max_pixels = (double)max_image_tokens * factor * factor;
    double h_bar = fmax(factor, round(h / factor) * factor);
    double w_bar = fmax(factor, round(w / factor) * factor);
    if (h_bar * w_bar > max_pixels) {
        const double beta = sqrt(h * w / max_pixels);
        h_bar = fmax(factor, floor(h / beta / factor) * factor);
        w_bar = fmax(factor, floor(w / beta / factor) * factor);
    } else if (h_bar * w_bar < min_pixels) {
        const double beta = sqrt(min_pixels / (h * w));
        h_bar = ceil(h * beta / factor) * factor;
        w_bar = ceil(w * beta / factor) * factor;
    }
    const uint32_t target_height = (uint32_t)h_bar, target_width = (uint32_t)w_bar;
    if (target_width > RENZA_IMAGE_MAX_DIMENSION || target_height > RENZA_IMAGE_MAX_DIMENSION ||
        (uint64_t)target_width * target_height > RENZA_IMAGE_MAX_PIXELS) {
        renza_image_error(error, error_cap, "resized image is too large");
        return 0;
    }
    const uint32_t grid_height = target_height / patch, grid_width = target_width / patch;
    out->content_width = target_width;
    out->content_height = target_height;
    out->padded_width = target_width;
    out->padded_height = target_height;
    out->grid_width = grid_width;
    out->grid_height = grid_height;
    out->patch_count = grid_height * grid_width;
    out->image_token_count = out->patch_count / 4;
    return 1;
}

int renza_image_preprocess_qwen4(
        renza_image_patches *out,
        const renza_image *image,
        uint32_t min_image_tokens,
        uint32_t max_image_tokens,
        char *error,
        size_t error_cap) {
    const uint32_t patch = 16;
    if (!out) return 0;
    memset(out, 0, sizeof(*out));
    if (!image || !image->rgb) {
        renza_image_error(error, error_cap, "invalid Qwen3.8 image preprocessing parameters");
        return 0;
    }
    renza_image_patches size;
    if (!renza_image_size_qwen4(&size, image->width, image->height, min_image_tokens, max_image_tokens,
                                error, error_cap))
        return 0;
    const uint32_t target_height = size.content_height, target_width = size.content_width;
    float *canvas = malloc((size_t)target_height * target_width * 3 * sizeof(float));
    if (!canvas) {
        renza_image_error(error, error_cap, "unable to allocate resized image");
        return 0;
    }
    if (target_width == image->width && target_height == image->height) {
        for (size_t i = 0; i < (size_t)target_height * target_width * 3; i++) canvas[i] = image->rgb[i];
    } else {
        renza_resize_rgb_bicubic(image->rgb, image->width, image->height,
                               canvas, target_width, target_height, target_width);
    }
    for (size_t i = 0; i < (size_t)target_height * target_width * 3; i++) {
        canvas[i] = (canvas[i] / 255.0f - 0.5f) / 0.5f;
    }
    const uint32_t grid_height = size.grid_height, grid_width = size.grid_width;
    const size_t patch_values = (size_t)size.patch_count * 3 * patch * patch;
    float *patches = malloc(patch_values * sizeof(float));
    if (!patches) {
        free(canvas);
        renza_image_error(error, error_cap, "unable to allocate vision patches");
        return 0;
    }
    size_t index = 0;
    for (uint32_t block_y = 0; block_y < grid_height / 2; block_y++) {
        for (uint32_t block_x = 0; block_x < grid_width / 2; block_x++) {
            for (uint32_t merge_y = 0; merge_y < 2; merge_y++) {
                for (uint32_t merge_x = 0; merge_x < 2; merge_x++) {
                    const uint32_t patch_y = block_y * 2 + merge_y, patch_x = block_x * 2 + merge_x;
                    for (uint32_t channel = 0; channel < 3; channel++) {
                        for (uint32_t y = 0; y < patch; y++) {
                            for (uint32_t x = 0; x < patch; x++) {
                                patches[index++] = canvas[((size_t)(patch_y * patch + y) * target_width +
                                                           patch_x * patch + x) * 3 + channel];
                            }
                        }
                    }
                }
            }
        }
    }
    free(canvas);
    *out = size;
    out->patches = patches;
    return 1;
}

void renza_image_patches_free(renza_image_patches *patches) {
    if (!patches) return;
    free(patches->patches);
    memset(patches, 0, sizeof(*patches));
}

static uint32_t renza_align_u32(uint32_t value, uint32_t factor) {
    return (value + factor - 1) / factor * factor;
}

static uint32_t renza_deepseek4_grid_tokens(
        uint32_t height,
        uint32_t width,
        uint32_t *grid_height,
        uint32_t *grid_width) {
    const uint32_t h = (height / 14u + 2u) / 3u;
    const uint32_t w = (width / 14u + 2u) / 3u;
    uint64_t count = (uint64_t)h * (w + 1u) + 2u;
    if (grid_height) *grid_height = h;
    if (grid_width) *grid_width = w;
    return count <= UINT32_MAX ? (uint32_t)count : UINT32_MAX;
}

static int renza_deepseek4_solve_resize(
        uint32_t height,
        uint32_t width,
        uint32_t budget,
        uint32_t *best_height,
        uint32_t *best_width) {
    const double ratio = (double)height / width;
    const double max_w_float = sqrt(((double)budget - 2.0) / ratio + 0.25) - 0.5;
    const double max_h_float = max_w_float * ratio;
    uint32_t max_h, max_w;
    if (max_w_float < 1.0) {
        max_w = 1;
        max_h = (budget - 2u) / (max_w + 1u);
        if (max_h == 0) return 0;
        *best_width = max_w * 42u;
        *best_height = max_h * 42u;
    } else if (max_h_float < 1.0) {
        max_h = 1u;
        max_w = (budget - 2u) / max_h - 1u;
        if (max_w <= 1u) return 0;
        *best_width = max_w * 42u;
        *best_height = max_h * 42u;
    } else {
        max_w = (uint32_t)floor(max_w_float);
        max_h = (uint32_t)floor(max_h_float);
        if (max_w == 0 || max_h == 0) return 0;
        const double scale = fmin((double)max_w * 42.0 / width,
                                  (double)max_h * 42.0 / height);
        *best_width = (uint32_t)floor(width * scale / 14.0) * 14u;
        *best_height = (uint32_t)floor(height * scale / 14.0) * 14u;
    }
    return *best_width != 0 && *best_height != 0;
}

static int renza_deepseek4_safe_resize(
        uint32_t height,
        uint32_t width,
        uint32_t *best_height,
        uint32_t *best_width,
        uint32_t *llm_height,
        uint32_t *llm_width) {
    const uint32_t max_tokens = 1024u;
    uint32_t budget = max_tokens;
    uint32_t tokens = renza_deepseek4_grid_tokens(
            *best_height, *best_width, llm_height, llm_width);
    while (tokens > max_tokens) {
        if (budget <= 4u ||
            !renza_deepseek4_solve_resize(height, width, budget,
                                        best_height, best_width)) {
            return 0;
        }
        tokens = renza_deepseek4_grid_tokens(
                *best_height, *best_width, llm_height, llm_width);
        budget--;
    }
    return 1;
}

/* Use exactly the same resize when counting V4.1 placeholders before
 * inference as when building the actual patch tensor. */
static int renza_deepseek_image_grid(const renza_image *image,
                                     uint32_t *width, uint32_t *height,
                                     uint32_t *cols, uint32_t *rows,
                                     uint32_t *tokens,
                                     char *error, size_t error_cap) {
    uint32_t planned_width = image->width;
    uint32_t planned_height = image->height;
    const uint64_t planned_pixels =
        (uint64_t)planned_width * planned_height;
    const uint32_t min_pixels = 295936u;
    if (planned_pixels < min_pixels) {
        const double scale = sqrt((double)min_pixels / planned_pixels);
        planned_width = (uint32_t)(planned_width * scale);
        planned_height = (uint32_t)(planned_height * scale);
        if (planned_width == 0) planned_width = 1;
        if (planned_height == 0) planned_height = 1;
    }

    uint32_t best_width = renza_align_u32(planned_width, 14u);
    uint32_t best_height = renza_align_u32(planned_height, 14u);
    uint32_t llm_height = 0, llm_width = 0;
    if (!renza_deepseek4_safe_resize(planned_height, planned_width,
                                   &best_height, &best_width,
                                   &llm_height, &llm_width)) {
        renza_image_error(error, error_cap,
                        "unable to fit image within the vision token budget");
        return 0;
    }
    if (best_width > RENZA_IMAGE_MAX_DIMENSION ||
        best_height > RENZA_IMAGE_MAX_DIMENSION ||
        (uint64_t)best_width * best_height > RENZA_IMAGE_MAX_PIXELS) {
        renza_image_error(error, error_cap,
                        "resized image exceeds the decoded image limits");
        return 0;
    }

    *width = best_width;
    *height = best_height;
    *cols = llm_width;
    *rows = llm_height;
    /* renza: the span length too, so that the plan and the canvas share it. */
    *tokens = llm_height * (llm_width + 1u) + 2u;
    return 1;
}

int renza_deepseek41_image_grid(const renza_image *image, uint32_t *cols,
                                uint32_t *rows, uint32_t *tokens,
                                char *error, size_t error_cap) {
    uint32_t w, h;
    return image && image->width && image->height && cols && rows && tokens &&
        renza_deepseek_image_grid(image, &w, &h, cols, rows, tokens, error, error_cap);
}

static int renza_image_preprocess_deepseek(
        renza_deepseek41_image *out,
        const renza_image *image,
        char *error,
        size_t error_cap) {
    if (!out) return 0;
    memset(out, 0, sizeof(*out));
    if (!image || !image->rgb || image->width == 0 || image->height == 0) {
        renza_image_error(error, error_cap,
                        "invalid DeepSeek V4.1 image preprocessing input");
        return 0;
    }

    uint32_t best_width, best_height, llm_width, llm_height, token_count;
    if (!renza_deepseek_image_grid(image, &best_width, &best_height,
                                   &llm_width, &llm_height, &token_count,
                                   error, error_cap)) return 0;

    size_t canvas_values = (size_t)best_width * best_height * 3u;
    float *canvas = malloc(canvas_values * sizeof(*canvas));
    if (!canvas) {
        renza_image_error(error, error_cap, "unable to allocate resized image");
        return 0;
    }
    for (size_t i = 0; i < canvas_values; i++) canvas[i] = 127.0f;

    const double scale = fmin((double)best_width / image->width,
                              (double)best_height / image->height);
    uint32_t content_width = (uint32_t)lrint(image->width * scale);
    uint32_t content_height = (uint32_t)lrint(image->height * scale);
    if (content_width < 1) content_width = 1;
    if (content_height < 1) content_height = 1;
    if (content_width > best_width) content_width = best_width;
    if (content_height > best_height) content_height = best_height;
    uint32_t offset_x = (uint32_t)lrint((best_width - content_width) * 0.5);
    uint32_t offset_y = (uint32_t)lrint((best_height - content_height) * 0.5);

    float *resized = canvas + ((size_t)offset_y * best_width + offset_x) * 3u;
    renza_resize_rgb_bicubic(image->rgb, image->width, image->height,
                           resized, content_width, content_height, best_width);
    uint8_t *rgb = malloc(canvas_values);
    if (!rgb) {
        free(canvas);
        renza_image_error(error, error_cap, "unable to allocate RGB8 canvas");
        return 0;
    }
    for (size_t i = 0; i < canvas_values; i++) {
        float value = roundf(canvas[i]);
        if (value < 0.0f) value = 0.0f;
        if (value > 255.0f) value = 255.0f;
        rgb[i] = (uint8_t)value;
    }
    free(canvas);

    const uint32_t grid_height = best_height / 14u;
    const uint32_t grid_width = best_width / 14u;
    out->content_width = content_width;
    out->content_height = content_height;
    out->padded_width = best_width;
    out->padded_height = best_height;
    out->offset_x = offset_x;
    out->offset_y = offset_y;
    out->grid_width = grid_width;
    out->grid_height = grid_height;
    out->llm_grid_width = llm_width;
    out->llm_grid_height = llm_height;
    out->token_count = token_count;
    out->rgb = rgb;
    return 1;
}

int renza_image_preprocess_deepseek41(
        renza_deepseek41_image *out, const renza_image *image,
        char *error, size_t error_cap) {
    return renza_image_preprocess_deepseek(out, image, error, error_cap);
}

