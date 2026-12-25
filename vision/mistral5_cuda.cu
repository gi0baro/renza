/* Mistral 5 vision blocks, from DwarfStar's ds4_mistral5_cuda.cuh,
 * ds4_qwen4_cuda.cuh and ds4_cuda.cu (MIT). */
#include "mistral5.h"

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <algorithm>
#include <stdio.h>

namespace {

__device__ __forceinline__ float sum(float x) {
    for (int d = 16; d; d >>= 1) x += __shfl_xor_sync(0xffffffff, x, d);
    return x;
}

__device__ __forceinline__ float block_sum(float x, float *shared) {
    x = sum(x);
    if (!(threadIdx.x & 31)) shared[threadIdx.x / 32] = x;
    __syncthreads();
    float result = 0;
    for (unsigned i = 0; i < blockDim.x / 32; i++) result += shared[i];
    __syncthreads();
    return result;
}

/* 4. Standalone RMSNorm */
__global__ void rmsnorm_kernel(float *out, const float *x, const float *w,
        uint32_t T, uint32_t D, uint32_t dst_row_offset, float eps) {
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    __shared__ float sh_sum[8];
    const float *xt = x + (uint64_t)t * D;
    float *yt = out + (uint64_t)(dst_row_offset + t) * D;
    float ss = 0.0f;
    for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) {
        const float v = xt[d];
        ss += v * v;
    }
    const float inv = rsqrtf(block_sum(ss, sh_sum) / (float)D + eps);
    for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) {
        yt[d] = xt[d] * inv * w[d];
    }
}

__device__ static float warp_sum_f32(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__global__ static void glm53_f32_to_bf16_kernel(
        __nv_bfloat16 *out,
        const float *x,
        uint64_t n) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2bfloat16(x[i]);
}

__global__ static void glm53_matvec_bf16_f32_kernel(
        float *out,
        const uint16_t *weights,
        const float *x,
        uint32_t in_dim,
        uint32_t out_dim) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t col = blockIdx.x * 8u + warp;
    const uint32_t row = blockIdx.y;
    float sum = 0.0f;
    if (col < out_dim) {
        const uint16_t *wrow = weights + (uint64_t)col * in_dim;
        const float *xrow = x + (uint64_t)row * in_dim;
        for (uint32_t i = lane; i < in_dim; i += 32u) {
            const float w = __uint_as_float((uint32_t)wrow[i] << 16);
            sum = fmaf(w, xrow[i], sum);
        }
    }
    sum = warp_sum_f32(sum);
    if (lane == 0u && col < out_dim) {
        out[(uint64_t)row * out_dim + col] = sum;
    }
}

__global__ static void swiglu_kernel(float *out, const float *gate, const float *up, uint32_t n, float clamp, float weight) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = gate[i];
    float u = up[i];
    if (clamp > 1.0e-6f) {
        g = fminf(g, clamp);
        u = fminf(fmaxf(u, -clamp), clamp);
    }
    float s = g / (1.0f + expf(-g));
    out[i] = s * u * weight;
}

__global__ static void add_kernel(float *out, const float *a, const float *b, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = a[i] + b[i];
}

/* One warp owns a patch/head. Rotate Q and K once, then accumulate the
 * bidirectional softmax without materializing a patches-by-patches matrix. */
__global__ void vis_rotate(float2 *q, float2 *k, const float *cs, const float *sn, unsigned heads) {
    unsigned pair = threadIdx.x;
    unsigned pos = blockIdx.x / heads * 64 + pair;
    unsigned i = blockIdx.x * 64 + pair;
    float c = cs[pos], s = sn[pos];
    float2 a = q[i], b = k[i];
    q[i] = make_float2(a.x*c - a.y*s, a.x*s + a.y*c);
    k[i] = make_float2(b.x*c - b.y*s, b.x*s + b.y*c);
}

__global__ void vis_attend(float4 *out, const float4 *q, const float4 *k, const float4 *v,
                            unsigned rows, unsigned heads) {
    unsigned h = blockIdx.y;
    unsigned row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= rows) return;
    unsigned i = (row * heads + h) * 32 + threadIdx.x;
    float4 a = q[i], acc = make_float4(0,0,0,0);
    float mx = -INFINITY, den = 0;
    for (unsigned j = 0; j < rows; j++) {
        unsigned b = (j * heads + h) * 32 + threadIdx.x;
        float4 t = k[b], u = v[b];
        float score = sum(a.x*t.x + a.y*t.y + a.z*t.z + a.w*t.w) * rsqrtf(128.0f);
        float next = fmaxf(mx, score), old = expf(mx-next), prob = expf(score-next);
        acc.x = acc.x*old + prob*u.x;
        acc.y = acc.y*old + prob*u.y;
        acc.z = acc.z*old + prob*u.z;
        acc.w = acc.w*old + prob*u.w;
        den = den*old + prob;
        mx = next;
    }
    out[i] = make_float4(acc.x/den, acc.y/den, acc.z/den, acc.w/den);
}

struct gpu {
    char *err;
    size_t errlen;
    cublasHandle_t handle;
    __nv_bfloat16 *scratch;

    bool cuda_ok(cudaError_t status, const char *what) {
        if (status == cudaSuccess) return true;
        if (err && errlen) snprintf(err, errlen, "CUDA %s: %s", what, cudaGetErrorString(status));
        return false;
    }

    bool cublas_ok(cublasStatus_t status, const char *what) {
        if (status == CUBLAS_STATUS_SUCCESS) return true;
        if (err && errlen) snprintf(err, errlen, "cuBLAS %s: %s", what, cublasGetStatusString(status));
        return false;
    }

    bool matmul(float *out, const float *x, const uint16_t *weights, uint32_t in_dim,
                uint32_t out_dim, uint32_t n_rows);
    bool attention(float *out, float *q, float *k, const float *v, const float *cosine,
                   const float *sine, uint32_t rows, uint32_t heads);
};

constexpr unsigned matvec_rows = 8;
constexpr size_t workspace_bytes = 4u * 1024 * 1024;  // cuBLAS workspace for sm_86

bool gpu::matmul(float *out, const float *x, const uint16_t *weights, uint32_t in_dim,
                 uint32_t out_dim, uint32_t n_rows) {
    if (n_rows <= matvec_rows) {
        const dim3 grid((out_dim + 7u) / 8u, n_rows, 1u);
        glm53_matvec_bf16_f32_kernel<<<grid, 256u>>>(out, weights, x, in_dim, out_dim);
        return cuda_ok(cudaGetLastError(), "GLM-5.3 BF16/F32 matvec launch");
    }
    const uint64_t input_elements = (uint64_t)n_rows * in_dim;
    glm53_f32_to_bf16_kernel<<<(input_elements + 255u) / 256u, 256>>>(scratch, x, input_elements);
    if (!cuda_ok(cudaGetLastError(), "GLM-5.3 BF16 activation conversion launch")) return false;
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const cublasStatus_t status = cublasGemmEx(
            handle,
            CUBLAS_OP_T, CUBLAS_OP_N,
            (int)out_dim, (int)n_rows, (int)in_dim,
            &alpha,
            weights, CUDA_R_16BF, (int)in_dim,
            scratch, CUDA_R_16BF, (int)in_dim,
            &beta,
            out, CUDA_R_32F, (int)out_dim,
            CUDA_R_32F, CUBLAS_GEMM_DEFAULT);
    return cublas_ok(status, "GLM-5.3 BF16 matmul");
}

bool gpu::attention(float *out, float *q, float *k, const float *v, const float *cosine,
                    const float *sine, uint32_t rows, uint32_t heads) {
    vis_rotate<<<rows*heads,64>>>((float2 *)q, (float2 *)k, cosine, sine, heads);
    if (!cuda_ok(cudaGetLastError(), "Mistral vision RoPE")) return false;
    /* Neighbouring queries in the same head read the same K and V rows.
     * Group them so they can share cache lines. On Strix Halo the old
     * per-patch layout could time out the GPU on a single large image. */
    const unsigned queries = 8;
    const dim3 grid((rows + queries - 1) / queries, heads);
    vis_attend<<<grid,dim3(32, queries)>>>((float4 *)out, (const float4 *)q, (const float4 *)k,
                                          (const float4 *)v, rows, heads);
    return cuda_ok(cudaGetLastError(), "Mistral vision attention");
}

static bool run(gpu &g, const renza_mistral5_vision *enc, float *h, const float *cs, const float *sn,
                uint32_t rows, uint8_t *weights, float *x) {
    const auto &w = enc->w;
    const size_t n = (size_t)rows * w.dim, ff = (size_t)rows * w.ff_dim, rot = (size_t)rows * 64;
    float *norm = x + n, *q = norm + n, *k = q + n, *v = k + n;
    float *gate = v + n, *up = gate + ff, *cosine = up + ff, *sine = cosine + rot;
    g.scratch = (__nv_bfloat16 *)(sine + rot);

    auto upload = [&](void *dst, const void *src, size_t bytes) {
        return g.cuda_ok(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice), "vision upload");
    };
    if (!upload(x, h, n * sizeof(float)) || !upload(cosine, cs, rot * sizeof(float)) ||
        !upload(sine, sn, rot * sizeof(float))) return false;

    for (uint32_t i = 0; i < w.n_layers; i++) {
        const auto &l = w.layer[i];
        if (!upload(weights, enc->pinned + (l.offset - enc->table.data_pos), l.bytes)) return false;
        auto weight = [&](const renza_tensor *t) { return weights + (t->offset - l.offset); };
        auto mm = [&](float *dst, const float *src, const renza_tensor *t) {
            return g.matmul(dst, src, (const uint16_t *)weight(t), t->dim[0], t->dim[1], rows);
        };
        auto rms = [&](const renza_tensor *t) {
            rmsnorm_kernel<<<rows, 256>>>(norm, x, (const float *)weight(t), rows, w.dim, 0, w.norm_eps);
            return g.cuda_ok(cudaGetLastError(), "Mistral 5 rmsnorm");
        };
        auto add = [&]() {
            add_kernel<<<(n + 255) / 256, 256>>>(x, x, q, n);
            return g.cuda_ok(cudaGetLastError(), "add launch");
        };
        if (!rms(l.attn_norm) || !mm(q, norm, l.attn_q) || !mm(k, norm, l.attn_k) ||
            !mm(v, norm, l.attn_v) || !g.attention(norm, q, k, v, cosine, sine, rows, w.n_heads) ||
            !mm(q, norm, l.attn_out) || !add() || !rms(l.ffn_norm) ||
            !mm(gate, norm, l.ffn_gate) || !mm(up, norm, l.ffn_up)) return false;
        swiglu_kernel<<<(ff + 255) / 256, 256>>>(gate, gate, up, ff, 0.0f, 1.0f);
        if (!g.cuda_ok(cudaGetLastError(), "swiglu launch") || !mm(q, gate, l.ffn_down) || !add() ||
            !g.cuda_ok(cudaStreamSynchronize(0), "Mistral 5 block")) return false;
    }
    return g.cuda_ok(cudaMemcpy(h, x, n * sizeof(float), cudaMemcpyDeviceToHost), "vision download");
}

} // namespace

extern "C" bool m5_vis_gpu(const renza_mistral5_vision *enc, float *h, const float *cs, const float *sn,
                           uint32_t rows, const renza_vision_lender *lender, char *err, size_t errlen) {
    const auto &w = enc->w;
    const size_t n = (size_t)rows * w.dim, ff = (size_t)rows * w.ff_dim, rot = (size_t)rows * 64;
    if (n > UINT32_MAX || ff > UINT32_MAX) {
        if (err && errlen) snprintf(err, errlen, "Mistral 5 vision GPU tensor too large");
        return false;
    }
    size_t block = 0;
    for (uint32_t i = 0; i < w.n_layers; i++) block = std::max(block, (size_t)w.layer[i].bytes);
    block = (block + 255) & ~(size_t)255;
    const size_t workspace = rows > matvec_rows ? workspace_bytes : 0;
    const size_t scratch = rows > matvec_rows ? std::max(n, ff) * sizeof(__nv_bfloat16) : 0;
    const size_t bytes = workspace + block + (5*n + 2*ff + 2*rot) * sizeof(float) + scratch;

    gpu g = {err, errlen, nullptr, nullptr};
    void *base = nullptr;
    if (lender) {
        base = lender->borrow(lender->context, bytes);
        if (!base) {
            if (err && errlen) snprintf(err, errlen, "unable to borrow %zu bytes for Mistral 5 vision", bytes);
            return false;
        }
    } else if (!g.cuda_ok(cudaMalloc(&base, bytes), "vision allocation")) {
        return false;
    }

    bool ok = !workspace ||
        (g.cublas_ok(cublasCreate(&g.handle), "create") &&
         g.cublas_ok(cublasSetMathMode(g.handle, CUBLAS_TF32_TENSOR_OP_MATH), "math mode") &&
         g.cublas_ok(cublasSetWorkspace(g.handle, base, workspace), "workspace"));
    uint8_t *weights = (uint8_t *)base + workspace;
    if (ok) ok = run(g, enc, h, cs, sn, rows, weights, (float *)(weights + block));
    if (!ok) g.cuda_ok(cudaStreamSynchronize(0), "finish vision");
    if (g.handle && !g.cublas_ok(cublasDestroy(g.handle), "destroy")) ok = false;
    if (lender) lender->release(lender->context, base, bytes);
    else if (!g.cuda_ok(cudaFree(base), "free vision")) ok = false;
    return ok;
}
