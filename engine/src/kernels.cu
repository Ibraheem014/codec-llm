// kernels.cu - all cvllm v1 decode kernels (no cuBLAS / cuDNN, no AVX-512 host code)
#include "kernels.h"
#include <cuda_bf16.h>
#include <cstdio>

// ---------------------------------------------------------------- helpers
__device__ __forceinline__ float bf16_to_f32(uint16_t u) {
    return __bfloat162float(__ushort_as_bfloat16(u));
}

__device__ __forceinline__ float warpReduceSum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return __shfl_sync(0xffffffffu, v, 0);
}

// returns sum broadcast to all threads; sh must hold >= 32 floats, destroyed
__device__ __forceinline__ float blockReduceSum(float v, float* sh) {
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    v = warpReduceSum(v);
    if (lane == 0) sh[wid] = v;
    __syncthreads();
    int nw = (blockDim.x + 31) >> 5;
    if (wid == 0) {
        float t = (threadIdx.x < nw) ? sh[threadIdx.x] : 0.f;
        t = warpReduceSum(t);
        if (lane == 0) sh[0] = t;
    }
    __syncthreads();
    float r = sh[0];
    __syncthreads();
    return r;
}

// ---------------------------------------------------------------- init_y
__global__ void init_y_kernel(float* __restrict__ y, const float* __restrict__ yprev,
                              float beta, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = yprev ? beta * yprev[i] : 0.f;
}

void cvl_init_y(float* y, const float* yprev, float beta, int n, cudaStream_t s) {
    int blk = 256, grid = (n + blk - 1) / blk;
    init_y_kernel<<<grid, blk, 0, s>>>(y, yprev, beta, n);
}

__global__ void zero_kernel(float* __restrict__ p, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = 0.f;
}

void cvl_zero(float* p, size_t n, cudaStream_t s) {
    int blk = 256;
    size_t grid = (n + blk - 1) / blk;
    if (grid > 1u << 20) grid = 1u << 20;
    zero_kernel<<<(unsigned)grid, blk, 0, s>>>(p, n);
}

// ---------------------------------------------------------------- GEMV
// Load 8 consecutive column weights for rows row0..row0+7 (row0 a multiple of 8).
template <int DT, int G>
__device__ __forceinline__ void gemv_load8(const char* __restrict__ codes,
                                           const __half* __restrict__ scales,
                                           const __half* __restrict__ mins, int col,
                                           int row0, int n_out, float* w) {
    if constexpr (DT == DT_Q4G32 || DT == DT_Q4G64) {
        uint32_t v =
            *(const uint32_t*)(codes + (size_t)col * (n_out >> 1) + (row0 >> 1));
        int g = row0 / G;
        float sc = __half2float(scales[(size_t)col * (n_out / G) + g]);
        float mn = __half2float(mins[(size_t)col * (n_out / G) + g]);
#pragma unroll
        for (int j = 0; j < 8; j++) w[j] = mn + sc * (float)((v >> (4 * j)) & 0xF);
    } else if constexpr (DT == DT_Q8) {
        const int8_t* cp = (const int8_t*)(codes + (size_t)col * n_out + row0);
        float sc = __half2float(scales[(size_t)col * (n_out >> 5) + (row0 >> 5)]);
#pragma unroll
        for (int j = 0; j < 8; j++) w[j] = sc * (float)cp[j];
    } else {
        const uint16_t* cp = (const uint16_t*)(codes + (size_t)(col * n_out + row0) * 2);
#pragma unroll
        for (int j = 0; j < 8; j++) w[j] = bf16_to_f32(cp[j]);
    }
}

// Column-major W: column i contiguous. One warp owns 256 output rows (8 rows per
// lane). Block = 4 warps = 1024 rows. gridDim.y splits the input columns.
template <int DT, int G>
__global__ void gemv_kernel(const char* __restrict__ codes,
                            const __half* __restrict__ scales,
                            const __half* __restrict__ mins,
                            const float* __restrict__ x, const int* __restrict__ idx,
                            const float* __restrict__ vals, const int* __restrict__ count,
                            float* __restrict__ y, float beta,
                            const float* __restrict__ yprev, int n_in, int n_out,
                            int k_split) {
    extern __shared__ float sh[];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r0 = blockIdx.x * GEMV_ROWS_PER_CTA + warp * GEMV_WARP_ROWS;

    const int ncol = idx ? *count : n_in;
    const int k0 = (int)((long long)ncol * blockIdx.y / k_split);
    const int k1 = (int)((long long)ncol * (blockIdx.y + 1) / k_split);
    const int width = k1 - k0;
    if (idx) {
        int* shidx = (int*)sh;
        float* shval = sh + width;
        for (int t = threadIdx.x; t < width; t += blockDim.x) {
            shidx[t] = idx[k0 + t];
            shval[t] = vals[k0 + t];
        }
    } else {
        for (int t = threadIdx.x; t < width; t += blockDim.x) sh[t] = x[k0 + t];
    }
    __syncthreads();

    float acc[8];
#pragma unroll
    for (int j = 0; j < 8; j++) acc[j] = 0.f;

    const int row0 = r0 + lane * 8;
    if (row0 + 8 <= n_out) {
        int t = 0;
        for (; t + 3 < width; t += 4) {
            int c[4];
            float xv[4];
#pragma unroll
            for (int u = 0; u < 4; u++) {
                if (idx) {
                    c[u] = ((const int*)sh)[t + u];
                    xv[u] = (sh + width)[t + u];
                } else {
                    c[u] = k0 + t + u;
                    xv[u] = sh[t + u];
                }
            }
            float w[4][8];
#pragma unroll
            for (int u = 0; u < 4; u++)
                gemv_load8<DT, G>(codes, scales, mins, c[u], row0, n_out, w[u]);
#pragma unroll
            for (int u = 0; u < 4; u++)
#pragma unroll
                for (int j = 0; j < 8; j++) acc[j] = fmaf(xv[u], w[u][j], acc[j]);
        }
        for (; t < width; t++) {
            int col;
            float xi;
            if (idx) {
                col = ((const int*)sh)[t];
                xi = (sh + width)[t];
            } else {
                col = k0 + t;
                xi = sh[t];
            }
            float w[8];
            gemv_load8<DT, G>(codes, scales, mins, col, row0, n_out, w);
#pragma unroll
            for (int j = 0; j < 8; j++) acc[j] = fmaf(xi, w[j], acc[j]);
        }
#pragma unroll
        for (int j = 0; j < 8; j++) {
            int o = row0 + j;
            if (k_split == 1)
                y[o] = (yprev ? beta * yprev[o] : 0.f) + acc[j];
            else
                atomicAdd(&y[o], acc[j]);
        }
    } else {
        // tail rows
        for (int t = 0; t < width; t++) {
            int col;
            float xi;
            if (idx) {
                col = ((const int*)sh)[t];
                xi = (sh + width)[t];
            } else {
                col = k0 + t;
                xi = sh[t];
            }
            for (int j = 0; j < 8; j++) {
                int o = row0 + j;
                if (o >= n_out) continue;
                float w;
                if constexpr (DT == DT_Q4G32 || DT == DT_Q4G64) {
                    const uint8_t* cb =
                        (const uint8_t*)(codes + (size_t)col * (n_out >> 1) + (o >> 1));
                    int nib = (o & 1) ? (*cb >> 4) : (*cb & 0xF);
                    int g = o / G;
                    float sc = __half2float(scales[(size_t)col * (n_out / G) + g]);
                    float mn = __half2float(mins[(size_t)col * (n_out / G) + g]);
                    w = mn + sc * (float)nib;
                } else if constexpr (DT == DT_Q8) {
                    float sc =
                        __half2float(scales[(size_t)col * (n_out >> 5) + (o >> 5)]);
                    w = sc * (float)((const int8_t*)(codes + (size_t)col * n_out))[o];
                } else {
                    w = bf16_to_f32(
                        ((const uint16_t*)(codes + (size_t)col * n_out * 2))[o]);
                }
                float v = xi * w;
                if (k_split == 1)
                    y[o] = (yprev ? beta * yprev[o] : 0.f) + v;
                else
                    atomicAdd(&y[o], v);
            }
        }
    }
}

int cvl_gemv_k_split(int n_out, int n_in, int ctas_total) {
    int gridx = (n_out + GEMV_ROWS_PER_CTA - 1) / GEMV_ROWS_PER_CTA;
    if (gridx < 1) gridx = 1;
    int ks = (ctas_total + gridx - 1) / gridx;
    if (ks < 1) ks = 1;
    int maxks = n_in / 16;
    if (maxks < 1) maxks = 1;
    if (ks > maxks) ks = maxks;
    return ks;
}

void cvl_gemv(const LinearW& W, const float* x, const int* idx, const float* vals,
              const int* count, float* y, float beta, const float* yprev, int k_split,
              cudaStream_t s, bool init_y) {
    if (k_split < 1) k_split = 1;
    int gridx = (W.n_out + GEMV_ROWS_PER_CTA - 1) / GEMV_ROWS_PER_CTA;
    dim3 grid(gridx, k_split);
    int block = 32 * GEMV_WARPS;
    if (k_split > 1 && (init_y || yprev != nullptr))
        cvl_init_y(y, yprev, beta, W.n_out, s);
    // shared: dense 4B/col, list 8B/col
    // allocate max possible width
    int ncol = W.n_in;
    size_t shmem = (size_t)(idx ? 8 : 4) * ((ncol + k_split - 1) / k_split + 1);
    switch (W.dt) {
        case DT_Q4G32:
            gemv_kernel<DT_Q4G32, 32><<<grid, block, shmem, s>>>(
                W.codes, W.scales, W.mins, x, idx, vals, count, y, beta, yprev, W.n_in,
                W.n_out, k_split);
            break;
        case DT_Q4G64:
            gemv_kernel<DT_Q4G64, 64><<<grid, block, shmem, s>>>(
                W.codes, W.scales, W.mins, x, idx, vals, count, y, beta, yprev, W.n_in,
                W.n_out, k_split);
            break;
        case DT_Q8:
            gemv_kernel<DT_Q8, 32><<<grid, block, shmem, s>>>(
                W.codes, W.scales, W.mins, x, idx, vals, count, y, beta, yprev, W.n_in,
                W.n_out, k_split);
            break;
        default:
            gemv_kernel<DT_BF16, 0><<<grid, block, shmem, s>>>(
                W.codes, W.scales, W.mins, x, idx, vals, count, y, beta, yprev, W.n_in,
                W.n_out, k_split);
            break;
    }
}

// ---------------------------------------------------------------- rmsnorm
// H/blockDim <= RMSNORM_REGCAP keeps the values in registers so the normalise pass
// need not re-read global memory; anything beyond is handled by a strided fallback.
#define RMSNORM_REGCAP 16
__global__ void rmsnorm_kernel(const float* __restrict__ x,
                               const uint16_t* __restrict__ w, float* __restrict__ y,
                               int n, float eps) {
    __shared__ float red[32];
    const int stride = blockDim.x;
    float vals[RMSNORM_REGCAP];
    int idx[RMSNORM_REGCAP];
    int cnt = 0;
    float ss = 0.f;
    int i = threadIdx.x;
    for (int k = 0; i < n && k < RMSNORM_REGCAP; i += stride, k++) {
        float v = x[i];
        vals[k] = v;
        idx[k] = i;
        cnt = k + 1;
        ss += v * v;
    }
    int tail0 = i;
    for (; i < n; i += stride) {
        float v = x[i];
        ss += v * v;
    }
    float r = rsqrtf(blockReduceSum(ss, red) / (float)n + eps);
    for (int k = 0; k < cnt; k++) y[idx[k]] = vals[k] * r * bf16_to_f32(w[idx[k]]);
    for (int j = tail0; j < n; j += stride) y[j] = x[j] * r * bf16_to_f32(w[j]);
}

void cvl_rmsnorm(const float* x, const uint16_t* w, float* y, int n, float eps,
                 cudaStream_t s) {
    rmsnorm_kernel<<<1, 256, 0, s>>>(x, w, y, n, eps);
}

__global__ void add_rmsnorm_kernel(float* __restrict__ x, const float* __restrict__ y,
                                   const uint16_t* __restrict__ w,
                                   float* __restrict__ out, int n, float eps) {
    __shared__ float red[32];
    const int stride = blockDim.x;
    float vals[RMSNORM_REGCAP];
    int idx[RMSNORM_REGCAP];
    int cnt = 0;
    float ss = 0.f;
    int i = threadIdx.x;
    for (int k = 0; i < n && k < RMSNORM_REGCAP; i += stride, k++) {
        float v = x[i] + y[i];
        x[i] = v;
        vals[k] = v;
        idx[k] = i;
        cnt = k + 1;
        ss += v * v;
    }
    int tail0 = i;
    for (; i < n; i += stride) {
        float v = x[i] + y[i];
        x[i] = v;
        ss += v * v;
    }
    float r = rsqrtf(blockReduceSum(ss, red) / (float)n + eps);
    for (int k = 0; k < cnt; k++) out[idx[k]] = vals[k] * r * bf16_to_f32(w[idx[k]]);
    for (int j = tail0; j < n; j += stride) out[j] = x[j] * r * bf16_to_f32(w[j]);
}

void cvl_add_rmsnorm(float* x, const float* y, const uint16_t* w, float* out, int n,
                     float eps, cudaStream_t s) {
    add_rmsnorm_kernel<<<1, 256, 0, s>>>(x, y, w, out, n, eps);
}

// Fused q/k rmsnorm+RoPE and v fp16 store. grid = nh + 2*nkv, block = max(128, hd/2).
__global__ void qk_norm_rope_v_kernel(const float* __restrict__ qkv,
                                      const uint16_t* __restrict__ qnorm,
                                      const uint16_t* __restrict__ knorm,
                                      const float* __restrict__ cost,
                                      const float* __restrict__ sint,
                                      const int* __restrict__ dpos, int nh, int nkv,
                                      int hd, int maxpos, float eps,
                                      float* __restrict__ qout,
                                      __half* __restrict__ kcache,
                                      __half* __restrict__ vcache) {
    __shared__ float red[32];
    const int half = hd >> 1;
    const int t = threadIdx.x;
    const int idx = blockIdx.x;
    const int pos = *dpos;
    if (idx < nh) {
        const float* x = qkv + (size_t)idx * hd;
        float a = 0.f, b = 0.f;
        if (t < half) {
            a = x[t];
            b = x[t + half];
        }
        float r = rsqrtf(blockReduceSum(a * a + b * b, red) / (float)hd + eps);
        if (t < half) {
            float A = a * r * bf16_to_f32(qnorm[t]);
            float B = b * r * bf16_to_f32(qnorm[t + half]);
            float c = cost[(size_t)pos * half + t];
            float s = sint[(size_t)pos * half + t];
            qout[(size_t)idx * hd + t] = A * c - B * s;
            qout[(size_t)idx * hd + t + half] = B * c + A * s;
        }
    } else if (idx < nh + nkv) {
        const int h = idx - nh;
        const float* x = qkv + (size_t)(nh + h) * hd;
        float a = 0.f, b = 0.f;
        if (t < half) {
            a = x[t];
            b = x[t + half];
        }
        float r = rsqrtf(blockReduceSum(a * a + b * b, red) / (float)hd + eps);
        if (t < half) {
            float A = a * r * bf16_to_f32(knorm[t]);
            float B = b * r * bf16_to_f32(knorm[t + half]);
            float c = cost[(size_t)pos * half + t];
            float s = sint[(size_t)pos * half + t];
            __half* dst = kcache + ((size_t)h * maxpos + pos) * hd;
            dst[t] = __float2half(A * c - B * s);
            dst[t + half] = __float2half(B * c + A * s);
        }
    } else {
        const int h = idx - nh - nkv;
        const float* src = qkv + (size_t)(nh + nkv + h) * hd;
        __half* dst = vcache + ((size_t)h * maxpos + pos) * hd;
        for (int i = t; i < hd; i += blockDim.x) dst[i] = __float2half(src[i]);
    }
}

void cvl_qk_norm_rope_v(const float* qkv, const uint16_t* qnorm, const uint16_t* knorm,
                        const float* cost, const float* sint, const int* dpos, int nh,
                        int nkv, int hd, int maxpos, float eps, float* qout,
                        __half* kcache, __half* vcache, cudaStream_t s) {
    int block = hd / 2 > 128 ? hd / 2 : 128;
    qk_norm_rope_v_kernel<<<nh + 2 * nkv, block, 0, s>>>(
        qkv, qnorm, knorm, cost, sint, dpos, nh, nkv, hd, maxpos, eps, qout, kcache,
        vcache);
}

// ---------------------------------------------------------------- attention
struct H4 {
    __half a, b, c, d;
};

// grid = (nh, splits), block = 32
__global__ void attn_partial_kernel(const float* __restrict__ q_rope,
                                    const __half* __restrict__ kcache,
                                    const __half* __restrict__ vcache,
                                    const int* __restrict__ dpos, int nh, int nkv,
                                    int hd, int maxpos, int splits, float scale,
                                    float* __restrict__ m_out, float* __restrict__ l_out,
                                    float* __restrict__ acc_out) {
    const int qh = blockIdx.x;
    const int sid = blockIdx.y;
    const int kh = qh / (nh / nkv);
    const int lane = threadIdx.x & 31;
    const int pos = *dpos;
    const int L = pos + 1;
    const int chunk = (maxpos + splits - 1) / splits;
    int p0 = sid * chunk;
    int p1 = min(p0 + chunk, L);
    if (p0 > p1) p0 = p1;

    float4 q = *((const float4*)(q_rope + (size_t)qh * hd + lane * 4));
    float qa = q.x, qb = q.y, qc = q.z, qd = q.w;
    float m = -INFINITY, l = 0.f;
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    const __half* K = kcache + (size_t)kh * maxpos * hd;
    const __half* V = vcache + (size_t)kh * maxpos * hd;
    for (int p = p0; p < p1; p++) {
        H4 kk = *((const H4*)(K + (size_t)p * hd + lane * 4));
        float s = qa * __half2float(kk.a) + qb * __half2float(kk.b) +
                  qc * __half2float(kk.c) + qd * __half2float(kk.d);
        s = warpReduceSum(s) * scale;
        float mnew = fmaxf(m, s);
        float corr = __expf(m - mnew);
        float pw = __expf(s - mnew);
        l = l * corr + pw;
        H4 vv = *((const H4*)(V + (size_t)p * hd + lane * 4));
        a0 = a0 * corr + pw * __half2float(vv.a);
        a1 = a1 * corr + pw * __half2float(vv.b);
        a2 = a2 * corr + pw * __half2float(vv.c);
        a3 = a3 * corr + pw * __half2float(vv.d);
        m = mnew;
    }
    if (lane == 0) {
        m_out[qh * splits + sid] = m;
        l_out[qh * splits + sid] = l;
    }
    float* ap = acc_out + ((size_t)(qh * splits + sid)) * hd + lane * 4;
    ap[0] = a0;
    ap[1] = a1;
    ap[2] = a2;
    ap[3] = a3;
}

void cvl_attn_partial(const float* q_rope, const __half* kcache, const __half* vcache,
                      const int* dpos, int nh, int nkv, int hd, int maxpos, int splits,
                      float scale, float* m, float* l, float* acc, cudaStream_t s) {
    dim3 grid(nh, splits);
    attn_partial_kernel<<<grid, 32, 0, s>>>(q_rope, kcache, vcache, dpos, nh, nkv, hd,
                                           maxpos, splits, scale, m, l, acc);
}

// grid = nh, block = 32
__global__ void attn_combine_kernel(const float* __restrict__ m,
                                    const float* __restrict__ l,
                                    const float* __restrict__ acc,
                                    float* __restrict__ out, int nh, int hd, int splits) {
    const int qh = blockIdx.x;
    const int lane = threadIdx.x & 31;
    float gm = -INFINITY;
    for (int sid = 0; sid < splits; sid++) gm = fmaxf(gm, m[qh * splits + sid]);
    float denom = 0.f;
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    for (int sid = 0; sid < splits; sid++) {
        float e = __expf(m[qh * splits + sid] - gm);
        denom += l[qh * splits + sid] * e;
        const float* ap = acc + ((size_t)(qh * splits + sid)) * hd + lane * 4;
        a0 += ap[0] * e;
        a1 += ap[1] * e;
        a2 += ap[2] * e;
        a3 += ap[3] * e;
    }
    float inv = 1.f / denom;
    float* o = out + (size_t)qh * hd + lane * 4;
    o[0] = a0 * inv;
    o[1] = a1 * inv;
    o[2] = a2 * inv;
    o[3] = a3 * inv;
}

void cvl_attn_combine(const float* m, const float* l, const float* acc, float* out,
                      int nh, int hd, int splits, cudaStream_t s) {
    attn_combine_kernel<<<nh, 32, 0, s>>>(m, l, acc, out, nh, hd, splits);
}

// ---------------------------------------------------------------- elementwise
__global__ void silu_mul_kernel(const float* __restrict__ gu, float* __restrict__ act,
                                int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gu[i];
        float u = gu[n + i];
        act[i] = (g / (1.f + __expf(-g))) * u;
    }
}

void cvl_silu_mul(const float* gu, float* act, int n, cudaStream_t s) {
    int blk = 256, grid = (n + blk - 1) / blk;
    silu_mul_kernel<<<grid, blk, 0, s>>>(gu, act, n);
}

__global__ void residual_add_kernel(float* __restrict__ x, const float* __restrict__ y,
                                    int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i];
}

void cvl_residual_add(float* x, const float* y, int n, cudaStream_t s) {
    int blk = 256, grid = (n + blk - 1) / blk;
    residual_add_kernel<<<grid, blk, 0, s>>>(x, y, n);
}

__global__ void embed_kernel(const uint16_t* __restrict__ emb,
                             const int* __restrict__ tok, float* __restrict__ x, int H) {
    const uint16_t* r = emb + (size_t)(*tok) * H;
    for (int i = threadIdx.x; i < H; i += blockDim.x) x[i] = bf16_to_f32(r[i]);
}

void cvl_embed(const uint16_t* emb, const int* tok, float* x, int H, cudaStream_t s) {
    embed_kernel<<<1, 256, 0, s>>>(emb, tok, x, H);
}

// ---------------------------------------------------------------- argmax / nll
__global__ void reduce_max_kernel(const float* __restrict__ logits, int V,
                                  float* __restrict__ pmax, int* __restrict__ pidx,
                                  int nblk) {
    int chunk = (V + nblk - 1) / nblk;
    int lo = blockIdx.x * chunk;
    int hi = min(lo + chunk, V);
    float bm = -INFINITY;
    int bi = lo;
    for (int i = lo + threadIdx.x; i < hi; i += blockDim.x) {
        float v = logits[i];
        if (v > bm) {
            bm = v;
            bi = i;
        }
    }
    __shared__ float sm[256];
    __shared__ int si[256];
    sm[threadIdx.x] = bm;
    si[threadIdx.x] = bi;
    __syncthreads();
    for (int st = blockDim.x >> 1; st > 0; st >>= 1) {
        if (threadIdx.x < st) {
            if (sm[threadIdx.x + st] > sm[threadIdx.x]) {
                sm[threadIdx.x] = sm[threadIdx.x + st];
                si[threadIdx.x] = si[threadIdx.x + st];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        pmax[blockIdx.x] = sm[0];
        pidx[blockIdx.x] = si[0];
    }
}

void cvl_reduce_max(const float* logits, int V, float* pmax, int* pidx, int nblk,
                    cudaStream_t s) {
    reduce_max_kernel<<<nblk, 256, 0, s>>>(logits, V, pmax, pidx, nblk);
}

__global__ void argmax_final_kernel(const float* __restrict__ pmax,
                                    const int* __restrict__ pidx, int nblk,
                                    int* __restrict__ best, float* __restrict__ gmax) {
    __shared__ float sm[256];
    __shared__ int si[256];
    sm[threadIdx.x] = (threadIdx.x < nblk) ? pmax[threadIdx.x] : -INFINITY;
    si[threadIdx.x] = (threadIdx.x < nblk) ? pidx[threadIdx.x] : 0;
    __syncthreads();
    for (int st = blockDim.x >> 1; st > 0; st >>= 1) {
        if (threadIdx.x < st) {
            if (sm[threadIdx.x + st] > sm[threadIdx.x]) {
                sm[threadIdx.x] = sm[threadIdx.x + st];
                si[threadIdx.x] = si[threadIdx.x + st];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        *best = si[0];
        if (gmax) *gmax = sm[0];
    }
}

void cvl_argmax_final(const float* pmax, const int* pidx, int nblk, int* best,
                      float* gmax, cudaStream_t s) {
    argmax_final_kernel<<<1, 256, 0, s>>>(pmax, pidx, nblk, best, gmax);
}

__global__ void reduce_sumexp_kernel(const float* __restrict__ logits, int V,
                                     const float* __restrict__ gmax,
                                     float* __restrict__ psum, int nblk) {
    int chunk = (V + nblk - 1) / nblk;
    int lo = blockIdx.x * chunk;
    int hi = min(lo + chunk, V);
    float gm = *gmax;
    float acc = 0.f;
    for (int i = lo + threadIdx.x; i < hi; i += blockDim.x) acc += __expf(logits[i] - gm);
    __shared__ float red[32];
    acc = blockReduceSum(acc, red);
    if (threadIdx.x == 0) psum[blockIdx.x] = acc;
}

void cvl_reduce_sumexp(const float* logits, int V, const float* gmax, float* psum,
                       int nblk, cudaStream_t s) {
    reduce_sumexp_kernel<<<nblk, 256, 0, s>>>(logits, V, gmax, psum, nblk);
}

__global__ void nll_final_kernel(const float* __restrict__ psum, int nblk,
                                 const float* __restrict__ gmax,
                                 const float* __restrict__ logits,
                                 const int* __restrict__ target,
                                 double* __restrict__ acc) {
    __shared__ float red[32];
    float s = 0.f;
    for (int i = threadIdx.x; i < nblk; i += blockDim.x) s += psum[i];
    s = blockReduceSum(s, red);
    if (threadIdx.x == 0) {
        double nll = (double)*gmax + log((double)s) - (double)logits[*target];
        atomicAdd(acc, nll);
    }
}

void cvl_nll_final(const float* psum, int nblk, const float* gmax, const float* logits,
                   const int* target, double* acc, cudaStream_t s) {
    nll_final_kernel<<<1, 256, 0, s>>>(psum, nblk, gmax, logits, target, acc);
}

// ---------------------------------------------------------------- finalize
__global__ void finalize_kernel(const int* __restrict__ best, int* __restrict__ d_tok,
                                int* __restrict__ dpos, const int* __restrict__ advance,
                                int* __restrict__ out_tokens, int max_out) {
    if (threadIdx.x == 0) {
        int pos = *dpos;
        if (out_tokens && pos < max_out) out_tokens[pos] = *d_tok;
        if (*advance) {
            d_tok[0] = *best;
            dpos[0] = pos + 1;
        }
    }
}

void cvl_finalize(const int* best, int* d_tok, int* dpos, const int* advance,
                  int* out_tokens, int max_out, cudaStream_t s) {
    finalize_kernel<<<1, 1, 0, s>>>(best, d_tok, dpos, advance, out_tokens, max_out);
}

// ---------------------------------------------------------------- v2 bit-plane
// Per-token level decision over a bp6 linear's input channels.
//   tot = sum_i xhat_i^2 cn2[i];  L_i = argmin_L xhat_i^2 err2[L][i]/tot + (lam/n)*2L
// xhat_i is the (optionally RMSNorm-normalised) activation. The grid-wide sums are
// combined with atomics plus a device barrier (all G CTAs are co-resident).
__global__ void bp_decide_kernel(float* __restrict__ x,
                                 const float* __restrict__ yres,
                                 const uint16_t* __restrict__ wnorm,
                                 const float* __restrict__ cn2,
                                 const float* __restrict__ err2, int n, float eps,
                                 float lam, float* __restrict__ g1,
                                 float* __restrict__ g2, int* __restrict__ arrive,
                                 int* __restrict__ lidx, float* __restrict__ lval,
                                 int* __restrict__ llev, int* __restrict__ lcnt,
                                 double* __restrict__ statL,
                                 unsigned long long* __restrict__ hist,
                                 float* __restrict__ hout) {
    __shared__ float red[32];
    const int stride = gridDim.x * blockDim.x;
    const int start = blockIdx.x * blockDim.x + threadIdx.x;
    float s1 = 0.f, s2 = 0.f;
    for (int i = start; i < n; i += stride) {
        float v = yres ? x[i] + yres[i] : x[i];
        x[i] = v;
        float wv = wnorm ? bf16_to_f32(wnorm[i]) : 1.f;
        s1 += v * v;
        s2 += cn2 ? (v * v * wv * wv * cn2[i]) : 0.f;
    }
    s1 = blockReduceSum(s1, red);
    s2 = blockReduceSum(s2, red);
    if (threadIdx.x == 0) {
        atomicAdd(g1, s1);
        atomicAdd(g2, s2);
        __threadfence();
        atomicAdd(arrive, 1);
        volatile int* av = arrive;
        while (*av < (int)gridDim.x) {
        }
    }
    __syncthreads();
    volatile float* vg1 = g1;
    float S1 = *vg1;
    float S2 = *(volatile float*)g2;
    float r = wnorm ? rsqrtf(S1 / (float)n + eps) : 1.f;
    float tot = fmaxf(r * r * S2, 1e-12f);
    float rate = lam / (float)n;
    float mysum = 0.f;
    int myh[4] = {0, 0, 0, 0};
    const bool decide = (cn2 != nullptr);
    for (int i = start; i < n; i += stride) {
        float wv = wnorm ? bf16_to_f32(wnorm[i]) : 1.f;
        float xh = x[i] * r * wv;
        if (hout) hout[i] = xh;
        if (!decide) continue;
        float e = xh * xh / tot;
        float c0 = e * cn2[i];
        float c1 = e * err2[i] + rate * 2.f;
        float c2 = e * err2[n + i] + rate * 4.f;
        float c3 = e * err2[2 * n + i] + rate * 6.f;
        float best = c0;
        int L = 0;
        if (c1 < best) { best = c1; L = 1; }
        if (c2 < best) { best = c2; L = 2; }
        if (c3 < best) { best = c3; L = 3; }
        myh[L]++;
        mysum += (float)L;
        if (L > 0) {
            int pos = atomicAdd(lcnt, 1);
            lidx[pos] = i;
            lval[pos] = xh;
            llev[pos] = L;
        }
    }
    if (statL) {
        float bsum = blockReduceSum(mysum, red);
        if (threadIdx.x == 0 && bsum != 0.f) atomicAdd(statL, (double)bsum);
    }
    if (hist) {
#pragma unroll
        for (int j = 0; j < 4; j++) {
            float bh = blockReduceSum((float)myh[j], red);
            if (threadIdx.x == 0 && bh > 0.f)
                atomicAdd(&hist[j], (unsigned long long)(bh + 0.5f));
        }
    }
}

void cvl_bp_decide(float* x, const float* yres, const uint16_t* wnorm,
                   const BPW& w, float eps, float lam, float* g1, float* g2,
                   int* arrive, int* lidx, float* lval, int* llev, int* lcnt,
                   double* statL, unsigned long long* hist, float* hout,
                   cudaStream_t s) {
    int block = 256;
    int G = (w.n_in + block - 1) / block;
    if (G > 64) G = 64;
    if (G < 1) G = 1;
    bp_decide_kernel<<<G, block, 0, s>>>(x, yres, wnorm, w.cn2, w.err2, w.n_in, eps,
                                         lam, g1, g2, arrive, lidx, lval, llev, lcnt,
                                         statL, hist, hout);
}

// Bit-plane GEMV. Same split-K structure as the v1 list path: grid
// (n_out/1024, k_split), one warp owns 256 output rows (8 rows/lane); each warp
// iterates its slice of the active list. L is uniform across the warp (all lanes
// share the column), so the per-level loads are non-divergent.
// Bit-plane GEMV. grid (n_out/1024, k_split); one warp owns 256 output rows
// (8 rows/lane). The active list slice is staged into shared memory (coalesced) so
// the per-entry ramp is a shared load rather than three broadcast global loads;
// L is warp-uniform, so the per-level plane loads are non-divergent.
#define BP_SHCAP 512
template <int G>
__global__ void bp_gemv_kernel(const uint8_t* __restrict__ planes,
                               const __half2* __restrict__ mns,
                               const int* __restrict__ lidx,
                               const float* __restrict__ lval,
                               const int* __restrict__ llev,
                               const int* __restrict__ lcnt, float* __restrict__ y,
                               int n_in, int n_out) {
    extern __shared__ char shraw[];
    int* shidx = (int*)shraw;
    float* shval = (float*)(shidx + BP_SHCAP);
    int* shlev = (int*)(shval + BP_SHCAP);

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r0 = blockIdx.x * GEMV_ROWS_PER_CTA + warp * GEMV_WARP_ROWS;
    const int cnt = *lcnt;
    const int k0 = (int)((long long)cnt * blockIdx.y / gridDim.y);
    const int k1 = (int)((long long)cnt * (blockIdx.y + 1) / gridDim.y);
    const int nrow4 = n_out >> 2;
    const size_t pstride = (size_t)n_in * nrow4;
    const int lpg = G / 8;
    const int leader = (lane / lpg) * lpg;
    const int row0 = r0 + lane * 8;
    // warp-uniform: a straddling warp takes the scalar tail path so the
    // __shfl_sync below always has all 32 lanes participating
    const bool fast = (r0 + GEMV_WARP_ROWS <= n_out);
    const size_t mrow = (size_t)(r0 / G + lane / lpg);
    const size_t poff = (size_t)(r0 >> 2) + lane * 2;

    float acc[8];
#pragma unroll
    for (int j = 0; j < 8; j++) acc[j] = 0.f;

    for (int base = k0; base < k1; base += BP_SHCAP) {
        const int m = min(BP_SHCAP, k1 - base);
        for (int t = threadIdx.x; t < m; t += blockDim.x) {
            shidx[t] = lidx[base + t];
            shval[t] = lval[base + t];
            shlev[t] = llev[base + t];
        }
        __syncthreads();
        if (fast) {
            // 4-way unrolled: issue all plane + (mn,scale) loads for four entries
            // before consuming any of them, so the loop is not one latency per entry.
            int t = 0;
            for (; t + 3 < m; t += 4) {
                int col[4], L[4];
                float xv[4];
                uint16_t p0[4], p1[4], p2[4];
                unsigned int mvs[4];
#pragma unroll
                for (int u = 0; u < 4; u++) {
                    col[u] = shidx[t + u];
                    L[u] = shlev[t + u];
                    xv[u] = shval[t + u];
                    p0[u] = 0; p1[u] = 0; p2[u] = 0; mvs[u] = 0;
                }
#pragma unroll
                for (int u = 0; u < 4; u++) {
                    const uint8_t* pp = planes + (size_t)col[u] * nrow4 + poff;
                    if (L[u] >= 1) p0[u] = *(const uint16_t*)(pp);
                    if (L[u] >= 2) p1[u] = *(const uint16_t*)(pp + pstride);
                    if (L[u] >= 3) p2[u] = *(const uint16_t*)(pp + 2 * pstride);
                }
#pragma unroll
                for (int u = 0; u < 4; u++)
                    if (lane == leader)
                        mvs[u] = *(const unsigned int*)(mns + (size_t)col[u] * (n_out / G) + mrow);
#pragma unroll
                for (int u = 0; u < 4; u++)
                    mvs[u] = __shfl_sync(0xffffffffu, mvs[u], leader);
#pragma unroll
                for (int u = 0; u < 4; u++) {
                    const __half2 ms = *(__half2*)&mvs[u];
                    const float mn = __low2float(ms);
                    const float sc = __high2float(ms);
                    const float off = (L[u] == 1) ? 7.5f : ((L[u] == 2) ? 1.5f : 0.f);
#pragma unroll
                    for (int j = 0; j < 8; j++) {
                        int sh = j * 2;
                        int q = ((p0[u] >> sh) & 3) << 4;
                        if (L[u] >= 2) q |= ((p1[u] >> sh) & 3) << 2;
                        if (L[u] >= 3) q |= (p2[u] >> sh) & 3;
                        acc[j] = fmaf(xv[u], mn + sc * ((float)q + off), acc[j]);
                    }
                }
            }
            for (; t < m; t++) {
                const int col = shidx[t];
                const int L = shlev[t];
                const float xv = shval[t];
                unsigned int mv = 0;
                if (lane == leader)
                    mv = *(const unsigned int*)(mns + (size_t)col * (n_out / G) + mrow);
                mv = __shfl_sync(0xffffffffu, mv, leader);
                const __half2 ms = *(__half2*)&mv;
                const float mn = __low2float(ms);
                const float sc = __high2float(ms);
                const uint8_t* pp = planes + (size_t)col * nrow4 + poff;
                uint16_t p0 = 0, p1 = 0, p2 = 0;
                if (L >= 1) p0 = *(const uint16_t*)(pp);
                if (L >= 2) p1 = *(const uint16_t*)(pp + pstride);
                if (L >= 3) p2 = *(const uint16_t*)(pp + 2 * pstride);
                const float off = (L == 1) ? 7.5f : ((L == 2) ? 1.5f : 0.f);
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    int sh = j * 2;
                    int q = ((p0 >> sh) & 3) << 4;
                    if (L >= 2) q |= ((p1 >> sh) & 3) << 2;
                    if (L >= 3) q |= (p2 >> sh) & 3;
                    acc[j] = fmaf(xv, mn + sc * ((float)q + off), acc[j]);
                }
            }
        } else if (row0 < n_out) {
            for (int t = 0; t < m; t++) {
                const int col = shidx[t];
                const int L = shlev[t];
                const float xv = shval[t];
                const float off = (L == 1) ? 7.5f : ((L == 2) ? 1.5f : 0.f);
                const __half2 ms = mns[(size_t)col * (n_out / G) + row0 / G];
                const float mn = __low2float(ms), sc = __high2float(ms);
                for (int j = 0; j < 8; j++) {
                    int o = row0 + j;
                    if (o >= n_out) continue;
                    uint8_t pv[3] = {0, 0, 0};
                    for (int pp2 = 0; pp2 < L; pp2++)
                        pv[pp2] = ((planes + (size_t)pp2 * pstride)[(size_t)col * nrow4 +
                                                                   (o >> 2)] >>
                                   ((o & 3) * 2)) &
                                  3;
                    int q = (pv[0] << 4) | (pv[1] << 2) | pv[2];
                    acc[j] = fmaf(xv, mn + sc * ((float)q + off), acc[j]);
                }
            }
        }
        __syncthreads();
    }
    if (fast) {
#pragma unroll
        for (int j = 0; j < 8; j++) atomicAdd(&y[row0 + j], acc[j]);
    } else {
        for (int j = 0; j < 8; j++) {
            int o = row0 + j;
            if (o < n_out) atomicAdd(&y[o], acc[j]);
        }
    }
}

void cvl_bp_gemv(const BPW& w, const int* lidx, const float* lval, const int* llev,
                 const int* lcnt, float* y, int k_split, cudaStream_t s) {
    if (k_split < 1) k_split = 1;
    int gridx = (w.n_out + GEMV_ROWS_PER_CTA - 1) / GEMV_ROWS_PER_CTA;
    dim3 grid(gridx, k_split);
    int block = 32 * GEMV_WARPS;
    size_t shmem = (size_t)BP_SHCAP * 12;
    switch (w.G) {
        case 64:
            bp_gemv_kernel<64><<<grid, block, shmem, s>>>(w.planes, w.mns, lidx, lval,
                                                          llev, lcnt, y, w.n_in, w.n_out);
            break;
        default:
            bp_gemv_kernel<128><<<grid, block, shmem, s>>>(w.planes, w.mns, lidx, lval,
                                                           llev, lcnt, y, w.n_in, w.n_out);
            break;
    }
}

// ---------------------------------------------------------------- ref metrics
__global__ void ref_metrics_kernel(const float* __restrict__ logits,
                                   const float* __restrict__ gmax,
                                   const float* __restrict__ psum, int nblk,
                                   const int* __restrict__ rids,
                                   const float* __restrict__ rlogp,
                                   const float* __restrict__ rlogrest, int topk,
                                   const int* __restrict__ best,
                                   float* __restrict__ kld_out,
                                   int* __restrict__ top1_out) {
    __shared__ float red[32];
    float s = 0.f;
    for (int i = threadIdx.x; i < nblk; i += blockDim.x) s += psum[i];
    s = blockReduceSum(s, red);
    const float gm = *gmax;
    const float logS = logf(s);
    float kl = 0.f, qsum = 0.f;
    for (int i = threadIdx.x; i < topk; i += blockDim.x) {
        float logq = logits[rids[i]] - gm - logS;
        kl += expf(rlogp[i]) * (rlogp[i] - logq);
        qsum += expf(logq);
    }
    kl = blockReduceSum(kl, red);
    qsum = blockReduceSum(qsum, red);
    if (threadIdx.x == 0) {
        float qrest = fmaxf(1.f - qsum, 1e-12f);
        float lr = *rlogrest;
        if (isfinite(lr)) {
            float prest = expf(lr);
            if (prest > 0.f) kl += prest * (lr - logf(qrest));
        }
        *kld_out = kl;
        *top1_out = (*best == rids[0]) ? 1 : 0;
    }
}

void cvl_ref_metrics(const float* logits, const float* gmax, const float* psum,
                     int nblk, const int* rids, const float* rlogp,
                     const float* rlogrest, int topk, const int* best, float* kld_out,
                     int* top1_out, cudaStream_t s) {
    ref_metrics_kernel<<<1, 128, 0, s>>>(logits, gmax, psum, nblk, rids, rlogp,
                                         rlogrest, topk, best, kld_out, top1_out);
}

// ---------------------------------------------------------------- v3 bp6g128i
// Decision fused into the GEMV CTA: one pass over n_in computes rms + tot and
// caches the CTA's column slice in shared; each warp then decides L per column it
// owns, reads only planes 0..L-1 (one contiguous 16+128L byte segment per column
// chunk) and accumulates 16 rows/lane. Warps of a CTA take columns interleaved and
// are reduced in shared, then one atomicAdd of 512 outputs (so the o/down epilogues
// land straight in the residual stream).
template <int MODE, int STREAM>
__global__ void bp_gemv3_kernel(const uint8_t* __restrict__ data,
                                const float* __restrict__ rd,
                                const float* __restrict__ hvec,
                                const uint16_t* __restrict__ wn, int n_in, int n_out,
                                int F, float eps, float lam, float* __restrict__ y,
                                double* __restrict__ statL,
                                unsigned long long* __restrict__ hist) {
    extern __shared__ char shraw3[];
    const int chunks = (n_out + 511) >> 9;
    const int c = blockIdx.x;
    const int W = blockDim.x >> 5;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int k0 = (int)((long long)n_in * blockIdx.y / gridDim.y);
    const int k1 = (int)((long long)n_in * (blockIdx.y + 1) / gridDim.y);
    const int width = k1 - k0;
    float* shz = (float*)shraw3;
    float* shacc = shz + width;
    __shared__ float red[32];

    float s1 = 0.f, s2 = 0.f;
    for (int i = threadIdx.x; i < n_in; i += blockDim.x) {
        float z;
        if (MODE == 0) {
            float hv = hvec[i];
            z = hv * bf16_to_f32(wn[i]);
            s1 += hv * hv;
        } else if (MODE == 1) {
            z = hvec[i];
        } else {
            float g = hvec[i];
            z = (g / (1.f + __expf(-g))) * hvec[F + i];
        }
        s2 += z * z * rd[i * 4];
        if (i >= k0 && i < k1) shz[i - k0] = z;
    }
    s1 = blockReduceSum(s1, red);
    s2 = blockReduceSum(s2, red);
    const float r = (MODE == 0) ? rsqrtf(s1 / (float)n_in + eps) : 1.f;
    const float tot = fmaxf(r * r * s2, 1e-12f);
    const float rate = lam / (float)n_in;
    __syncthreads();

    float acc[16];
#pragma unroll
    for (int j = 0; j < 16; j++) acc[j] = 0.f;
    const size_t colstride = (size_t)chunks * 400;
    float myL = 0.f;
    int myh[4] = {0, 0, 0, 0};
    for (int t = warp; t < width; t += W) {
        const int i = k0 + t;
        const float xh = shz[t] * r;
        const float* rdi = rd + (size_t)i * 4;
        const float e = xh * xh / tot;
        const float c0 = e * rdi[0];
        const float c1 = e * rdi[1] + rate * 2.f;
        const float c2 = e * rdi[2] + rate * 4.f;
        const float c3 = e * rdi[3] + rate * 6.f;
        float best = c0;
        int L = 0;
        if (c1 < best) { best = c1; L = 1; }
        if (c2 < best) { best = c2; L = 2; }
        if (c3 < best) { best = c3; L = 3; }
        if (c == 0 && lane == 0) {
            myL += (float)L;
            myh[L]++;
        }
        if (L == 0) continue;
        const uint8_t* base = data + (size_t)i * colstride + (size_t)c * 400;
        unsigned int mv = 0;
        if ((lane & 7) == 0) mv = *(const unsigned int*)(base + ((lane >> 3) << 2));
        mv = __shfl_sync(0xffffffffu, mv, (lane >> 3) << 3);
        const __half2 ms = *(__half2*)&mv;
        const float mn = __low2float(ms);
        const float sc = __high2float(ms);
        const float off = (L == 1) ? 7.5f : ((L == 2) ? 1.5f : 0.f);
        const float xm = xh * (mn + sc * off);
        const float xs = xh * sc;
        const uint8_t* pp = base + 16 + lane * 4;
        const uint32_t p0 = *(const uint32_t*)(pp);
        uint32_t p1 = 0, p2 = 0;
        if (L >= 2) p1 = *(const uint32_t*)(pp + 128);
        if (L >= 3) p2 = *(const uint32_t*)(pp + 256);
        if (STREAM) {
            const float v = (float)(p0 + p1 + p2);
#pragma unroll
            for (int j = 0; j < 16; j++) acc[j] += v;
        } else {
#pragma unroll
            for (int j = 0; j < 16; j++) {
                const int sh = (j & 3) * 2, by = (j >> 2) * 8;
                int q = ((p0 >> (by + sh)) & 3) << 4;
                if (L >= 2) q |= ((p1 >> (by + sh)) & 3) << 2;
                if (L >= 3) q |= (p2 >> (by + sh)) & 3;
                acc[j] += xs * (float)q + xm;
            }
        }
    }
    if (c == 0) {
        if (statL) {
            float tot2 = blockReduceSum(myL, red);
            if (threadIdx.x == 0 && tot2 != 0.f) atomicAdd(statL, (double)tot2);
        }
        if (hist) {
#pragma unroll
            for (int j = 0; j < 4; j++) {
                float bh = blockReduceSum((float)myh[j], red);
                if (threadIdx.x == 0 && bh > 0.f)
                    atomicAdd(&hist[j], (unsigned long long)(bh + 0.5f));
            }
        }
    }
    const int row_base = c * 512 + lane * 16;
    const bool valid = (row_base + 16 <= n_out);
#pragma unroll
    for (int j = 0; j < 16; j++)
        shacc[warp * 512 + lane * 16 + j] = valid ? acc[j] : 0.f;
    __syncthreads();
    for (int e = threadIdx.x; e < 512; e += blockDim.x) {
        float sv = 0.f;
        for (int w = 0; w < W; w++) sv += shacc[w * 512 + e];
        const int row = c * 512 + e;
        if (row < n_out && sv != 0.f) atomicAdd(&y[row], sv);
    }
}

#define BP3_LAUNCH(MODE, STREAM)                                              \
    bp_gemv3_kernel<MODE, STREAM><<<grid, block, shmem, s>>>(                 \
        w.data, w.rd, hvec, wn, w.n_in, w.n_out, F, eps, lam, y, statL, hist)

void cvl_bp_gemv3(const BPW3& w, int mode, const float* hvec, const uint16_t* wn,
                  int F, float eps, float lam, float* y, int ks, int stream,
                  double* statL, unsigned long long* hist, cudaStream_t s) {
    if (ks < 1) ks = 1;
    int gridx = (w.n_out + 511) / 512;
    dim3 grid(gridx, ks);
    int block = 128;
    int width = (w.n_in + ks - 1) / ks;
    size_t shmem = (size_t)(width + 4 * 512) * 4;
    if (mode == 0) {
        if (stream) BP3_LAUNCH(0, 1); else BP3_LAUNCH(0, 0);
    } else if (mode == 1) {
        if (stream) BP3_LAUNCH(1, 1); else BP3_LAUNCH(1, 0);
    } else {
        if (stream) BP3_LAUNCH(2, 1); else BP3_LAUNCH(2, 0);
    }
}

// ---------------------------------------------------------------- v3.1 bandwidth-optimal
// Exact IEEE-754 fp32 bit patterns from solve_enf6() (shared identically with convert.py & ref_cvl_numpy.py)
__device__ static constexpr uint32_t BP31_ENF6_C2_U32[4] = {
    0xbfbfc49eu, 0xbee4c63cu, 0x3ee4c63cu, 0x3fbfc49eu
};
__device__ const uint32_t BP31_ENF6_C4_DEV[16] = {
    0xc02b68f2u, 0xbffc54c4u, 0xbfbec800u, 0xbf8fbab4u,
    0xbf51f4cau, 0xbf0f1337u, 0xbea65abeu, 0xbdda4a76u,
    0x3dda4a76u, 0x3ea65abeu, 0x3f0f1337u, 0x3f51f4cau,
    0x3f8fbab4u, 0x3fbec800u, 0x3ffc54c4u, 0x402b68f2u
};
__device__ const uint32_t BP31_ENF6_C6_DEV[64] = {
    0xc0642ff9u, 0xc04294bfu, 0xc02cf6f4u, 0xc01c8f9bu,
    0xc00f7d88u, 0xc0049188u, 0xbff5ecf0u, 0xbfe4bc73u,
    0xbfd4f03eu, 0xbfc64d47u, 0xbfb8d478u, 0xbfac5aa8u,
    0xbfa079eau, 0xbf95227eu, 0xbf8a7fbfu, 0xbf807c67u,
    0xbf6d8b31u, 0xbf5aa3bdu, 0xbf48af43u, 0xbf379a2cu,
    0xbf26e562u, 0xbf168466u, 0xbf06ce04u, 0xbeef595au,
    0xbed1870eu, 0xbeb41028u, 0xbe97693cu, 0xbe76ce38u,
    0xbe3f46f4u, 0xbe0806b9u, 0xbda2c71au, 0xbcd8d521u,
    0x3cd8d521u, 0x3da2c71au, 0x3e0806b9u, 0x3e3f46f4u,
    0x3e76ce38u, 0x3e97693cu, 0x3eb41028u, 0x3ed1870eu,
    0x3eef595au, 0x3f06ce04u, 0x3f168466u, 0x3f26e562u,
    0x3f379a2cu, 0x3f48af43u, 0x3f5aa3bdu, 0x3f6d8b31u,
    0x3f807c67u, 0x3f8a7fbfu, 0x3f95227eu, 0x3fa079eau,
    0x3fac5aa8u, 0x3fb8d478u, 0x3fc64d47u, 0x3fd4f03eu,
    0x3fe4bc73u, 0x3ff5ecf0u, 0x40049188u, 0x400f7d88u,
    0x401c8f9bu, 0x402cf6f4u, 0x404294bfu, 0x40642ff9u
};

__device__ __forceinline__ double warpReduceSumD(double v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return __shfl_sync(0xffffffffu, v, 0);
}

__device__ __forceinline__ void blockReduceSum2(float& v1, float& v2, float* sh) {
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    v1 = warpReduceSum(v1);
    v2 = warpReduceSum(v2);
    if (lane == 0) {
        sh[wid] = v1;
        sh[32 + wid] = v2;
    }
    __syncthreads();
    int nw = (blockDim.x + 31) >> 5;
    if (wid == 0) {
        float t1 = (threadIdx.x < nw) ? sh[threadIdx.x] : 0.f;
        float t2 = (threadIdx.x < nw) ? sh[32 + threadIdx.x] : 0.f;
        t1 = warpReduceSum(t1);
        t2 = warpReduceSum(t2);
        if (lane == 0) {
            sh[0] = t1;
            sh[32] = t2;
        }
    }
    __syncthreads();
    v1 = sh[0];
    v2 = sh[32];
    __syncthreads();
}

__device__ __forceinline__ void blockReduceSum2D(double& v1, double& v2, double* sh) {
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    v1 = warpReduceSumD(v1);
    v2 = warpReduceSumD(v2);
    if (lane == 0) {
        sh[wid] = v1;
        sh[32 + wid] = v2;
    }
    __syncthreads();
    int nw = (blockDim.x + 31) >> 5;
    if (wid == 0) {
        double t1 = (threadIdx.x < nw) ? sh[threadIdx.x] : 0.0;
        double t2 = (threadIdx.x < nw) ? sh[32 + threadIdx.x] : 0.0;
        t1 = warpReduceSumD(t1);
        t2 = warpReduceSumD(t2);
        if (lane == 0) {
            sh[0] = t1;
            sh[32] = t2;
        }
    }
    __syncthreads();
    v1 = sh[0];
    v2 = sh[32];
    __syncthreads();
}

__device__ __forceinline__ unsigned long long warpReduceSumU64(unsigned long long v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ unsigned long long blockReduceSumU64(unsigned long long v,
                                                                unsigned long long* sh) {
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    v = warpReduceSumU64(v);
    if (lane == 0) sh[wid] = v;
    __syncthreads();
    int nw = (blockDim.x + 31) >> 5;
    unsigned long long r = 0ULL;
    if (wid == 0) {
        unsigned long long t = (threadIdx.x < nw) ? sh[threadIdx.x] : 0ULL;
        t = warpReduceSumU64(t);
        if (lane == 0) r = t;
    }
    return r;
}

template <int MODE, int REGCAP4 = 6>
__global__ void bp31_decide_kernel(const float* __restrict__ hvec,
                                   const uint16_t* __restrict__ wn,
                                   const float* __restrict__ rd,
                                   int n_in, int F, float eps, float lam,
                                   float* __restrict__ xhat,
                                   uint8_t* __restrict__ level,
                                   double* __restrict__ statL,
                                   unsigned long long* __restrict__ hist) {
    __shared__ float red[64];
    __shared__ unsigned long long red64[32];
    if ((n_in & 3) == 0 && n_in <= REGCAP4 * 512 * 4) {
        // Fast vectorized 1-CTA path: up to REGCAP4 float4s per thread for blockDim.x=512
        float4 z4[REGCAP4];
        float s1 = 0.f, s2 = 0.f;
        const int n4 = n_in >> 2;
        const float4* h4 = reinterpret_cast<const float4*>(hvec);
        const float4* rd4 = reinterpret_cast<const float4*>(rd);
        int cnt4 = 0;
        int i4 = threadIdx.x;
        for (int k = 0; i4 < n4 && k < REGCAP4; i4 += blockDim.x, k++) {
            float4 hv = __ldg(&h4[i4]);
            float4 zv;
            if constexpr (MODE == 0) {
                uint64_t w64 = __ldg(&reinterpret_cast<const uint64_t*>(wn)[i4]);
                float w0 = bf16_to_f32((uint16_t)(w64 & 0xFFFFu));
                float w1 = bf16_to_f32((uint16_t)((w64 >> 16) & 0xFFFFu));
                float w2 = bf16_to_f32((uint16_t)((w64 >> 32) & 0xFFFFu));
                float w3 = bf16_to_f32((uint16_t)((w64 >> 48) & 0xFFFFu));
                s1 += hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
                zv = make_float4(hv.x * w0, hv.y * w1, hv.z * w2, hv.w * w3);
            } else if constexpr (MODE == 1) {
                zv = hv;
            } else {
                float4 uv = __ldg(&h4[(F >> 2) + i4]);
                zv = make_float4(
                    (hv.x / (1.f + __expf(-hv.x))) * uv.x,
                    (hv.y / (1.f + __expf(-hv.y))) * uv.y,
                    (hv.z / (1.f + __expf(-hv.z))) * uv.z,
                    (hv.w / (1.f + __expf(-hv.w))) * uv.w);
            }
            z4[k] = zv;
            cnt4 = k + 1;
            float4 c2 = __ldg(&rd4[i4]);
            s2 += zv.x * zv.x * c2.x + zv.y * zv.y * c2.y +
                  zv.z * zv.z * c2.z + zv.w * zv.w * c2.w;
        }
        blockReduceSum2(s1, s2, red);
        const float r = (MODE == 0) ? rsqrtf(s1 / (float)n_in + eps) : 1.f;
        const float tot = fmaxf(r * r * s2, 1e-12f);
        const float inv_tot = 1.f / tot;
        const float rate = lam / (float)n_in;
        const float r2 = rate * 2.f, r4 = rate * 4.f, r6 = rate * 6.f;
        float4* xh4 = reinterpret_cast<float4*>(xhat);
        uchar4* lv4 = reinterpret_cast<uchar4*>(level);
        const float4* rd0 = rd4;
        const float4* rd1 = reinterpret_cast<const float4*>(rd + n_in);
        const float4* rd2 = reinterpret_cast<const float4*>(rd + (size_t)n_in * 2);
        const float4* rd3 = reinterpret_cast<const float4*>(rd + (size_t)n_in * 3);
        unsigned int myh[4] = {0u, 0u, 0u, 0u};

        for (int k = 0; k < cnt4; k++) {
            int idx4 = threadIdx.x + k * blockDim.x;
            float4 zv = z4[k];
            float4 xh = make_float4(zv.x * r, zv.y * r, zv.z * r, zv.w * r);
            xh4[idx4] = xh;
            if (lam == 0.f) {
                lv4[idx4] = make_uchar4(3, 3, 3, 3);
            } else {
                float4 c0v = __ldg(&rd0[idx4]);
                float4 c1v = __ldg(&rd1[idx4]);
                float4 c2v = __ldg(&rd2[idx4]);
                float4 c3v = __ldg(&rd3[idx4]);
                auto pick = [&](float xval, float d0, float d1, float d2, float d3) -> uint8_t {
                    float e = (xval * xval) * inv_tot;
                    float best = e * d0;
                    int L = 0;
                    float v1 = e * d1 + r2; if (v1 < best) { best = v1; L = 1; }
                    float v2 = e * d2 + r4; if (v2 < best) { best = v2; L = 2; }
                    float v3 = e * d3 + r6; if (v3 < best) { L = 3; }
                    myh[L]++;
                    return (uint8_t)L;
                };
                lv4[idx4] = make_uchar4(
                    pick(xh.x, c0v.x, c1v.x, c2v.x, c3v.x),
                    pick(xh.y, c0v.y, c1v.y, c2v.y, c3v.y),
                    pick(xh.z, c0v.z, c1v.z, c2v.z, c3v.z),
                    pick(xh.w, c0v.w, c1v.w, c2v.w, c3v.w));
            }
        }
        if (lam == 0.f) {
            if (threadIdx.x == 0) {
                if (statL) *statL += (double)(3ULL * (unsigned long long)n_in);
                if (hist) hist[3] += (unsigned long long)n_in;
            }
        } else if (statL || hist) {
            unsigned long long packed = ((unsigned long long)myh[0]) |
                                        ((unsigned long long)myh[1] << 16) |
                                        ((unsigned long long)myh[2] << 32) |
                                        ((unsigned long long)myh[3] << 48);
            unsigned long long tot_p = blockReduceSumU64(packed, red64);
            if (threadIdx.x == 0) {
                unsigned long long h0 = tot_p & 0xFFFFULL;
                unsigned long long h1 = (tot_p >> 16) & 0xFFFFULL;
                unsigned long long h2 = (tot_p >> 32) & 0xFFFFULL;
                unsigned long long h3 = (tot_p >> 48) & 0xFFFFULL;
                if (statL) *statL += (double)(h1 + 2ULL * h2 + 3ULL * h3);
                if (hist) {
                    hist[0] += h0;
                    hist[1] += h1;
                    hist[2] += h2;
                    hist[3] += h3;
                }
            }
        }
        return;
    }
    constexpr int REGCAP = 24;
    float z[REGCAP];
    float s1 = 0.f, s2 = 0.f;
    int cnt = 0;
    int i = threadIdx.x;
    for (int k = 0; i < n_in && k < REGCAP; i += blockDim.x, k++) {
        float zv;
        if constexpr (MODE == 0) {
            float hv = hvec[i];
            zv = hv * bf16_to_f32(wn[i]);
            s1 += hv * hv;
        } else if constexpr (MODE == 1) {
            zv = hvec[i];
        } else {
            float g = hvec[i];
            zv = (g / (1.f + __expf(-g))) * hvec[F + i];
        }
        z[k] = zv;
        cnt = k + 1;
        s2 += zv * zv * rd[i];
    }
    int tail0 = i;
    for (; i < n_in; i += blockDim.x) {
        float zv;
        if constexpr (MODE == 0) {
            float hv = hvec[i];
            zv = hv * bf16_to_f32(wn[i]);
            s1 += hv * hv;
        } else if constexpr (MODE == 1) {
            zv = hvec[i];
        } else {
            float g = hvec[i];
            zv = (g / (1.f + __expf(-g))) * hvec[F + i];
        }
        s2 += zv * zv * rd[i];
    }
    blockReduceSum2(s1, s2, red);
    const float r = (MODE == 0) ? rsqrtf(s1 / (float)n_in + eps) : 1.f;
    const float tot = fmaxf(r * r * s2, 1e-12f);
    const float inv_tot = 1.f / tot;
    const float rate = lam / (float)n_in;
    const float* err1 = rd + n_in;
    const float* err2 = rd + (size_t)n_in * 2;
    const float* err3 = rd + (size_t)n_in * 3;
    unsigned int myh[4] = {0u, 0u, 0u, 0u};

    for (int k = 0; k < cnt; k++) {
        int idx = threadIdx.x + k * blockDim.x;
        float xh = z[k] * r;
        xhat[idx] = xh;
        int L = 3;
        if (lam != 0.f) {
            float e = (xh * xh) * inv_tot;
            float c0 = e * rd[idx];
            float c1 = e * err1[idx] + rate * 2.f;
            float c2 = e * err2[idx] + rate * 4.f;
            float c3 = e * err3[idx] + rate * 6.f;
            float best = c0;
            L = 0;
            if (c1 < best) { best = c1; L = 1; }
            if (c2 < best) { best = c2; L = 2; }
            if (c3 < best) { best = c3; L = 3; }
        }
        level[idx] = (uint8_t)L;
        myh[L]++;
    }
    for (int j = tail0; j < n_in; j += blockDim.x) {
        float zv;
        if constexpr (MODE == 0) {
            zv = hvec[j] * bf16_to_f32(wn[j]);
        } else if constexpr (MODE == 1) {
            zv = hvec[j];
        } else {
            float g = hvec[j];
            zv = (g / (1.f + __expf(-g))) * hvec[F + j];
        }
        float xh = zv * r;
        xhat[j] = xh;
        int L = 3;
        if (lam != 0.f) {
            float e = (xh * xh) * inv_tot;
            float c0 = e * rd[j];
            float c1 = e * err1[j] + rate * 2.f;
            float c2 = e * err2[j] + rate * 4.f;
            float c3 = e * err3[j] + rate * 6.f;
            float best = c0;
            L = 0;
            if (c1 < best) { best = c1; L = 1; }
            if (c2 < best) { best = c2; L = 2; }
            if (c3 < best) { best = c3; L = 3; }
        }
        level[j] = (uint8_t)L;
        myh[L]++;
    }
    if (statL || hist) {
        unsigned long long packed = ((unsigned long long)myh[0]) |
                                    ((unsigned long long)myh[1] << 16) |
                                    ((unsigned long long)myh[2] << 32) |
                                    ((unsigned long long)myh[3] << 48);
        unsigned long long tot_p = blockReduceSumU64(packed, red64);
        if (threadIdx.x == 0) {
            unsigned long long h0 = tot_p & 0xFFFFULL;
            unsigned long long h1 = (tot_p >> 16) & 0xFFFFULL;
            unsigned long long h2 = (tot_p >> 32) & 0xFFFFULL;
            unsigned long long h3 = (tot_p >> 48) & 0xFFFFULL;
            if (statL) *statL += (double)(h1 + 2ULL * h2 + 3ULL * h3);
            if (hist) {
                hist[0] += h0;
                hist[1] += h1;
                hist[2] += h2;
                hist[3] += h3;
            }
        }
    }
}

template <int MODE>
__global__ void bp31_decide_p1_kernel(const float* __restrict__ hvec,
                                      const uint16_t* __restrict__ wn,
                                      const float* __restrict__ rd,
                                      int n_in, int F,
                                      float* __restrict__ xhat,
                                      float* __restrict__ s_part) {
    __shared__ float red[64];
    float s1 = 0.f, s2 = 0.f;
    if ((n_in & 3) == 0) {
        const int n4 = n_in >> 2;
        const int stride = gridDim.x * blockDim.x;
        const float4* h4 = reinterpret_cast<const float4*>(hvec);
        const float4* rd4 = reinterpret_cast<const float4*>(rd);
        float4* xh4 = reinterpret_cast<float4*>(xhat);
        for (int i4 = blockIdx.x * blockDim.x + threadIdx.x; i4 < n4; i4 += stride) {
            float4 hv = __ldg(&h4[i4]);
            float4 zv;
            if constexpr (MODE == 0) {
                uint64_t w64 = __ldg(&reinterpret_cast<const uint64_t*>(wn)[i4]);
                float w0 = bf16_to_f32((uint16_t)(w64 & 0xFFFFu));
                float w1 = bf16_to_f32((uint16_t)((w64 >> 16) & 0xFFFFu));
                float w2 = bf16_to_f32((uint16_t)((w64 >> 32) & 0xFFFFu));
                float w3 = bf16_to_f32((uint16_t)((w64 >> 48) & 0xFFFFu));
                s1 += hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
                zv = make_float4(hv.x * w0, hv.y * w1, hv.z * w2, hv.w * w3);
            } else if constexpr (MODE == 1) {
                zv = hv;
            } else {
                float4 uv = __ldg(&h4[(F >> 2) + i4]);
                zv = make_float4(
                    (hv.x / (1.f + __expf(-hv.x))) * uv.x,
                    (hv.y / (1.f + __expf(-hv.y))) * uv.y,
                    (hv.z / (1.f + __expf(-hv.z))) * uv.z,
                    (hv.w / (1.f + __expf(-hv.w))) * uv.w);
            }
            xh4[i4] = zv;
            float4 c2 = __ldg(&rd4[i4]);
            s2 += zv.x * zv.x * c2.x + zv.y * zv.y * c2.y +
                  zv.z * zv.z * c2.z + zv.w * zv.w * c2.w;
        }
    } else {
        const int stride = gridDim.x * blockDim.x;
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_in; i += stride) {
            float zv;
            if constexpr (MODE == 0) {
                float hv = hvec[i];
                zv = hv * bf16_to_f32(wn[i]);
                s1 += hv * hv;
            } else if constexpr (MODE == 1) {
                zv = hvec[i];
            } else {
                float g = hvec[i];
                zv = (g / (1.f + __expf(-g))) * hvec[F + i];
            }
            xhat[i] = zv;
            s2 += zv * zv * rd[i];
        }
    }
    blockReduceSum2(s1, s2, red);
    if (threadIdx.x == 0) {
        s_part[blockIdx.x] = s1;
        s_part[gridDim.x + blockIdx.x] = s2;
    }
}

__global__ void bp31_decide_p2_kernel(const float* __restrict__ s_part,
                                      const float* __restrict__ rd,
                                      int n_in, int has_norm, float eps, float lam,
                                      int G_p1,
                                      float* __restrict__ xhat,
                                      uint8_t* __restrict__ level,
                                      double* __restrict__ statL,
                                      unsigned long long* __restrict__ hist) {
    __shared__ unsigned long long red64[32];
    float s1 = 0.f, s2 = 0.f;
    for (int b = 0; b < G_p1; b++) {
        if (has_norm) s1 += s_part[b];
        s2 += s_part[G_p1 + b];
    }
    const float r = has_norm ? rsqrtf(s1 / (float)n_in + eps) : 1.f;
    const float tot = fmaxf(r * r * s2, 1e-12f);
    const float inv_tot = 1.f / tot;
    const float rate = lam / (float)n_in;
    const float r2 = rate * 2.f, r4 = rate * 4.f, r6 = rate * 6.f;
    unsigned int myh[4] = {0u, 0u, 0u, 0u};

    if ((n_in & 3) == 0) {
        const int n4 = n_in >> 2;
        const int stride = gridDim.x * blockDim.x;
        float4* xh4 = reinterpret_cast<float4*>(xhat);
        uchar4* lv4 = reinterpret_cast<uchar4*>(level);
        const float4* rd0 = reinterpret_cast<const float4*>(rd);
        const float4* rd1 = reinterpret_cast<const float4*>(rd + n_in);
        const float4* rd2 = reinterpret_cast<const float4*>(rd + (size_t)n_in * 2);
        const float4* rd3 = reinterpret_cast<const float4*>(rd + (size_t)n_in * 3);
        for (int i4 = blockIdx.x * blockDim.x + threadIdx.x; i4 < n4; i4 += stride) {
            float4 zv = xh4[i4];
            float4 xh = make_float4(zv.x * r, zv.y * r, zv.z * r, zv.w * r);
            xh4[i4] = xh;
            if (lam == 0.f) {
                lv4[i4] = make_uchar4(3, 3, 3, 3);
            } else {
                float4 c0v = __ldg(&rd0[i4]);
                float4 c1v = __ldg(&rd1[i4]);
                float4 c2v = __ldg(&rd2[i4]);
                float4 c3v = __ldg(&rd3[i4]);
                auto pick = [&](float xval, float d0, float d1, float d2, float d3) -> uint8_t {
                    float e = (xval * xval) * inv_tot;
                    float best = e * d0;
                    int L = 0;
                    float v1 = e * d1 + r2; if (v1 < best) { best = v1; L = 1; }
                    float v2 = e * d2 + r4; if (v2 < best) { best = v2; L = 2; }
                    float v3 = e * d3 + r6; if (v3 < best) { L = 3; }
                    myh[L]++;
                    return (uint8_t)L;
                };
                lv4[i4] = make_uchar4(
                    pick(xh.x, c0v.x, c1v.x, c2v.x, c3v.x),
                    pick(xh.y, c0v.y, c1v.y, c2v.y, c3v.y),
                    pick(xh.z, c0v.z, c1v.z, c2v.z, c3v.z),
                    pick(xh.w, c0v.w, c1v.w, c2v.w, c3v.w));
            }
        }
    } else {
        const float* err1 = rd + n_in;
        const float* err2 = rd + (size_t)n_in * 2;
        const float* err3 = rd + (size_t)n_in * 3;
        const int stride = gridDim.x * blockDim.x;
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_in; i += stride) {
            float xh = xhat[i] * r;
            xhat[i] = xh;
            int L = 3;
            if (lam != 0.f) {
                float e = (xh * xh) * inv_tot;
                float best = e * rd[i];
                L = 0;
                float c1 = e * err1[i] + r2; if (c1 < best) { best = c1; L = 1; }
                float c2 = e * err2[i] + r4; if (c2 < best) { best = c2; L = 2; }
                float c3 = e * err3[i] + r6; if (c3 < best) { best = c3; L = 3; }
            }
            level[i] = (uint8_t)L;
            if (lam != 0.f) myh[L]++;
        }
    }
    if (lam == 0.f) {
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            if (statL) atomicAdd(statL, (double)(3ULL * (unsigned long long)n_in));
            if (hist) atomicAdd(&hist[3], (unsigned long long)n_in);
        }
    } else if (statL || hist) {
        unsigned long long packed = ((unsigned long long)myh[0]) |
                                    ((unsigned long long)myh[1] << 16) |
                                    ((unsigned long long)myh[2] << 32) |
                                    ((unsigned long long)myh[3] << 48);
        unsigned long long tot_p = blockReduceSumU64(packed, red64);
        if (threadIdx.x == 0) {
            unsigned long long h0 = tot_p & 0xFFFFULL;
            unsigned long long h1 = (tot_p >> 16) & 0xFFFFULL;
            unsigned long long h2 = (tot_p >> 32) & 0xFFFFULL;
            unsigned long long h3 = (tot_p >> 48) & 0xFFFFULL;
            if (statL) atomicAdd(statL, (double)(h1 + 2ULL * h2 + 3ULL * h3));
            if (hist) {
                if (h0) atomicAdd(&hist[0], h0);
                if (h1) atomicAdd(&hist[1], h1);
                if (h2) atomicAdd(&hist[2], h2);
                if (h3) atomicAdd(&hist[3], h3);
            }
        }
    }
}

void cvl_bp31_decide(const BPW31& w, int mode, const float* hvec, const uint16_t* wn,
                     int F, float eps, float lam, float* xhat, uint8_t* level,
                     double* statL, unsigned long long* hist, float* scratch,
                     cudaStream_t s) {
    static int two_pass_min = -1;
    if (two_pass_min < 0) {
        const char* e = getenv("CVL_DECIDE_2PASS");
        two_pass_min = e ? atoi(e) : 8192;
    }
    if (scratch && w.n_in >= two_pass_min) {
        int blk = (w.n_in >= 8192) ? 256 : 128;
        int n_work = ((w.n_in & 3) == 0) ? (w.n_in >> 2) : w.n_in;
        int G = (n_work + blk - 1) / blk;
        if (G > 32) G = 32;
        if (G < 1) G = 1;
        if (mode == 0) {
            bp31_decide_p1_kernel<0><<<G, blk, 0, s>>>(hvec, wn, w.rd, w.n_in, F, xhat, scratch);
        } else if (mode == 1) {
            bp31_decide_p1_kernel<1><<<G, blk, 0, s>>>(hvec, wn, w.rd, w.n_in, F, xhat, scratch);
        } else {
            bp31_decide_p1_kernel<2><<<G, blk, 0, s>>>(hvec, wn, w.rd, w.n_in, F, xhat, scratch);
        }
        bp31_decide_p2_kernel<<<G, blk, 0, s>>>(scratch, w.rd, w.n_in, (mode == 0) ? 1 : 0,
                                                eps, lam, G, xhat, level, statL, hist);
        return;
    }
    constexpr int blk = 512;
    if (w.n_in <= 4096) {
        if (mode == 0) {
            bp31_decide_kernel<0, 2><<<1, blk, 0, s>>>(hvec, wn, w.rd, w.n_in, F, eps, lam,
                                                       xhat, level, statL, hist);
        } else if (mode == 1) {
            bp31_decide_kernel<1, 2><<<1, blk, 0, s>>>(hvec, wn, w.rd, w.n_in, F, eps, lam,
                                                       xhat, level, statL, hist);
        } else {
            bp31_decide_kernel<2, 2><<<1, blk, 0, s>>>(hvec, wn, w.rd, w.n_in, F, eps, lam,
                                                       xhat, level, statL, hist);
        }
    } else {
        if (mode == 0) {
            bp31_decide_kernel<0, 6><<<1, blk, 0, s>>>(hvec, wn, w.rd, w.n_in, F, eps, lam,
                                                       xhat, level, statL, hist);
        } else if (mode == 1) {
            bp31_decide_kernel<1, 6><<<1, blk, 0, s>>>(hvec, wn, w.rd, w.n_in, F, eps, lam,
                                                       xhat, level, statL, hist);
        } else {
            bp31_decide_kernel<2, 6><<<1, blk, 0, s>>>(hvec, wn, w.rd, w.n_in, F, eps, lam,
                                                       xhat, level, statL, hist);
        }
    }
}

#define BP31_SHCAP 1024
#define BP31_WARPS 4
#define BP31_UNROLL 4

template <int G, int SB, int CB, int STREAM>
__global__ void bp31_gemv_kernel(const uint8_t* __restrict__ codes,
                                 const uint8_t* __restrict__ scales,
                                 const float* __restrict__ xhat,
                                 const uint8_t* __restrict__ level,
                                 float* __restrict__ partial,
                                 int n_in, int n_out, int k_split) {
    __shared__ union {
        struct {
            int col[BP31_SHCAP];
            float x[BP31_SHCAP];
            uint8_t L[BP31_SHCAP];
        } act;
        float acc[BP31_WARPS * 512];
    } smem;
    __shared__ int sh_warp_cnt[BP31_WARPS];
    __shared__ float sh_C2[4];
    __shared__ float sh_C4[16];
    __shared__ float sh_C6[64];
    (void)sh_C2; (void)sh_C4; (void)sh_C6;

    const int k0 = (int)((long long)n_in * blockIdx.y / k_split);
    const int k1 = (int)((long long)n_in * (blockIdx.y + 1) / k_split);
    const int width = k1 - k0;
    if (width <= 0) return;

    if constexpr (!STREAM) {
        if (threadIdx.x < 64) {
            if constexpr (CB == CB_ENF6) {
                sh_C6[threadIdx.x] = __uint_as_float(BP31_ENF6_C6_DEV[threadIdx.x]);
                if (threadIdx.x < 16)
                    sh_C4[threadIdx.x] = __uint_as_float(BP31_ENF6_C4_DEV[threadIdx.x]);
                if (threadIdx.x < 4)
                    sh_C2[threadIdx.x] = __uint_as_float(BP31_ENF6_C2_U32[threadIdx.x]);
            } else {
                sh_C6[threadIdx.x] = (2.0f * (float)threadIdx.x - 63.0f) / 63.0f;
                if (threadIdx.x < 16) {
                    int b = threadIdx.x * 4;
                    sh_C4[threadIdx.x] = (2.0f * ((float)b + 1.5f) - 63.0f) / 63.0f;
                }
                if (threadIdx.x < 4) {
                    int b = threadIdx.x * 16;
                    sh_C2[threadIdx.x] = (2.0f * ((float)b + 7.5f) - 63.0f) / 63.0f;
                }
            }
        }
    }

    const int c = blockIdx.x;
    const int chunks = (n_out + 511) >> 9;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int ng_c = 512 / G;
    const int lpg = G / 16;
    const int g_in_chunk = lane / lpg;
    const size_t chunk_off = (size_t)c * n_in;
    const uint8_t* sup_base = (SB == 1) ? (scales + (size_t)chunks * n_in * 16) : nullptr;
    (void)ng_c; (void)sup_base;

    float acc[16];
#pragma unroll
    for (int j = 0; j < 16; j++) acc[j] = 0.f;

    for (int base = k0; base < k1; base += BP31_SHCAP) {
        const int m = min(BP31_SHCAP, k1 - base);
        int n_act = 0;
        for (int sub = 0; sub < m; sub += blockDim.x) {
            const int t = sub + threadIdx.x;
            const uint8_t lv = (t < m) ? __ldg(&level[base + t]) : 0;
            const float xv = (!STREAM && lv > 0) ? __ldg(&xhat[base + t]) : 0.f;
            const unsigned mask = __ballot_sync(0xffffffffu, lv > 0);
            const int w_cnt = __popc(mask);
            const int w_off = __popc(mask & ((1u << lane) - 1u));
            if (lane == 0) sh_warp_cnt[warp] = w_cnt;
            __syncthreads();
            int w_base = 0;
            int tot_sub = 0;
#pragma unroll
            for (int w = 0; w < BP31_WARPS; w++) {
                if (w < warp) w_base += sh_warp_cnt[w];
                tot_sub += sh_warp_cnt[w];
            }
            if (lv > 0) {
                const int pos = n_act + w_base + w_off;
                smem.act.col[pos] = base + t;
                smem.act.x[pos] = xv;
                smem.act.L[pos] = lv;
            }
            n_act += tot_sub;
            __syncthreads();
        }

        int t = warp * BP31_UNROLL;
        for (; t + (BP31_UNROLL - 1) < n_act; t += BP31_WARPS * BP31_UNROLL) {
            int col[BP31_UNROLL];
            int L[BP31_UNROLL];
            float xv[BP31_UNROLL];
            uint32_t p0[BP31_UNROLL], p1[BP31_UNROLL], p2[BP31_UNROLL];
            float sc[BP31_UNROLL];
            uint32_t sc_bits[BP31_UNROLL];
            (void)xv; (void)sc; (void)sc_bits;

#pragma unroll
            for (int u = 0; u < BP31_UNROLL; u++) {
                col[u] = smem.act.col[t + u];
                L[u] = (int)smem.act.L[t + u];
                xv[u] = smem.act.x[t + u];
                p1[u] = 0u;
                p2[u] = 0u;
            }
#pragma unroll
            for (int u = 0; u < BP31_UNROLL; u++) {
                const size_t ci = chunk_off + (size_t)col[u];
                if constexpr (SB == 1) {
                    uint8_t sub_u = __ldg(&scales[ci * 16 + g_in_chunk]);
                    uint16_t sup_u = __ldg(&((const uint16_t*)sup_base)[ci]);
                    if constexpr (STREAM) {
                        sc_bits[u] = ((uint32_t)sup_u << 16) | (uint32_t)sub_u;
                    } else {
                        sc[u] = __half2float(__ushort_as_half(sup_u)) * ((float)sub_u / 255.0f);
                    }
                } else {
                    uint16_t sc_u = __ldg(&((const uint16_t*)scales)[ci * ng_c + g_in_chunk]);
                    if constexpr (STREAM) {
                        sc_bits[u] = (uint32_t)sc_u;
                    } else {
                        sc[u] = __half2float(__ushort_as_half(sc_u));
                    }
                }
                const uint32_t* pp = (const uint32_t*)(codes + ci * 384);
                p0[u] = __ldg(&pp[lane]);
                if (L[u] >= 2) p1[u] = __ldg(&pp[32 + lane]);
                if (L[u] >= 3) p2[u] = __ldg(&pp[64 + lane]);
            }

            if constexpr (STREAM) {
#pragma unroll
                for (int u = 0; u < BP31_UNROLL; u++) {
                    float fv = (float)(p0[u] ^ p1[u] ^ p2[u] ^ sc_bits[u]);
#pragma unroll
                    for (int j = 0; j < 16; j++) acc[j] += fv;
                }
            } else {
#pragma unroll
                for (int u = 0; u < BP31_UNROLL; u++) {
                    const float xs = xv[u] * sc[u];
                    if (L[u] == 1) {
#pragma unroll
                        for (int j = 0; j < 16; j++) {
                            uint32_t idx = (p0[u] >> (j * 2)) & 3u;
                            acc[j] = fmaf(xs, sh_C2[idx], acc[j]);
                        }
                    } else if (L[u] == 2) {
#pragma unroll
                        for (int j = 0; j < 16; j++) {
                            uint32_t b0 = (j == 0) ? ((p0[u] << 2) & 0x0Cu) : ((p0[u] >> (j * 2 - 2)) & 0x0Cu);
                            uint32_t b1 = (p1[u] >> (j * 2)) & 0x03u;
                            uint32_t idx = b0 | b1;
                            acc[j] = fmaf(xs, sh_C4[idx], acc[j]);
                        }
                    } else {
#pragma unroll
                        for (int j = 0; j < 16; j++) {
                            uint32_t b0 = (j < 2) ? ((p0[u] << (4 - j * 2)) & 0x30u) : ((p0[u] >> (j * 2 - 4)) & 0x30u);
                            uint32_t b1 = (j == 0) ? ((p1[u] << 2) & 0x0Cu) : ((p1[u] >> (j * 2 - 2)) & 0x0Cu);
                            uint32_t b2 = (p2[u] >> (j * 2)) & 0x03u;
                            uint32_t idx = b0 | b1 | b2;
                            acc[j] = fmaf(xs, sh_C6[idx], acc[j]);
                        }
                    }
                }
            }
        }
        for (t = (n_act & ~(BP31_UNROLL - 1)) + warp; t < n_act; t += BP31_WARPS) {
            const int col = smem.act.col[t];
            const int L = (int)smem.act.L[t];
            const float xv = smem.act.x[t];
            const size_t ci = chunk_off + (size_t)col;
            float sc = 0.f;
            uint32_t sc_bits = 0u;
            (void)xv; (void)sc; (void)sc_bits;
            if constexpr (SB == 1) {
                uint8_t sub_u = __ldg(&scales[ci * 16 + g_in_chunk]);
                uint16_t sup_u = __ldg(&((const uint16_t*)sup_base)[ci]);
                if constexpr (STREAM) {
                    sc_bits = ((uint32_t)sup_u << 16) | (uint32_t)sub_u;
                } else {
                    sc = __half2float(__ushort_as_half(sup_u)) * ((float)sub_u / 255.0f);
                }
            } else {
                uint16_t sc_u = __ldg(&((const uint16_t*)scales)[ci * ng_c + g_in_chunk]);
                if constexpr (STREAM) {
                    sc_bits = (uint32_t)sc_u;
                } else {
                    sc = __half2float(__ushort_as_half(sc_u));
                }
            }
            const uint32_t* pp = (const uint32_t*)(codes + ci * 384);
            const uint32_t p0 = __ldg(&pp[lane]);
            uint32_t p1 = 0u, p2 = 0u;
            if (L >= 2) p1 = __ldg(&pp[32 + lane]);
            if (L >= 3) p2 = __ldg(&pp[64 + lane]);
            if constexpr (STREAM) {
                float fv = (float)(p0 ^ p1 ^ p2 ^ sc_bits);
#pragma unroll
                for (int j = 0; j < 16; j++) acc[j] += fv;
            } else {
                const float xs = xv * sc;
                if (L == 1) {
#pragma unroll
                    for (int j = 0; j < 16; j++) {
                        uint32_t idx = (p0 >> (j * 2)) & 3u;
                        acc[j] = fmaf(xs, sh_C2[idx], acc[j]);
                    }
                } else if (L == 2) {
#pragma unroll
                    for (int j = 0; j < 16; j++) {
                        uint32_t b0 = (j == 0) ? ((p0 << 2) & 0x0Cu) : ((p0 >> (j * 2 - 2)) & 0x0Cu);
                        uint32_t b1 = (p1 >> (j * 2)) & 0x03u;
                        uint32_t idx = b0 | b1;
                        acc[j] = fmaf(xs, sh_C4[idx], acc[j]);
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < 16; j++) {
                        uint32_t b0 = (j < 2) ? ((p0 << (4 - j * 2)) & 0x30u) : ((p0 >> (j * 2 - 4)) & 0x30u);
                        uint32_t b1 = (j == 0) ? ((p1 << 2) & 0x0Cu) : ((p1 >> (j * 2 - 2)) & 0x0Cu);
                        uint32_t b2 = (p2 >> (j * 2)) & 0x03u;
                        uint32_t idx = b0 | b1 | b2;
                        acc[j] = fmaf(xs, sh_C6[idx], acc[j]);
                    }
                }
            }
        }
        __syncthreads();
    }

    const int row_base = c * 512 + lane * 16;
    const bool valid = (row_base < n_out);
#pragma unroll
    for (int j = 0; j < 16; j++) {
        smem.acc[warp * 512 + lane * 16 + j] = (valid && (row_base + j < n_out)) ? acc[j] : 0.f;
    }
    __syncthreads();
    for (int e = threadIdx.x; e < 512; e += blockDim.x) {
        float sv = 0.f;
        if constexpr (BP31_WARPS == 8) {
            float s0 = (smem.acc[0 * 512 + e] + smem.acc[1 * 512 + e]) +
                       (smem.acc[2 * 512 + e] + smem.acc[3 * 512 + e]);
            float s1 = (smem.acc[4 * 512 + e] + smem.acc[5 * 512 + e]) +
                       (smem.acc[6 * 512 + e] + smem.acc[7 * 512 + e]);
            sv = s0 + s1;
        } else {
#pragma unroll
            for (int w = 0; w < BP31_WARPS; w++) sv += smem.acc[w * 512 + e];
        }
        partial[((size_t)c * k_split + blockIdx.y) * 512 + e] = sv;
    }
}

template <int G, int SB, int CB>
static inline void launch_bp31_gemv_stream(const BPW31& w, const float* xhat,
                                           const uint8_t* level, float* partial,
                                           int k_split, int stream_only,
                                           cudaStream_t s) {
    int chunks = (w.n_out + 511) / 512;
    dim3 grid(chunks, k_split);
    int block = 32 * BP31_WARPS;
    if (stream_only) {
        bp31_gemv_kernel<G, SB, CB, 1><<<grid, block, 0, s>>>(
            w.codes, w.scales, xhat, level, partial, w.n_in, w.n_out, k_split);
    } else {
        bp31_gemv_kernel<G, SB, CB, 0><<<grid, block, 0, s>>>(
            w.codes, w.scales, xhat, level, partial, w.n_in, w.n_out, k_split);
    }
}

void cvl_bp31_gemv(const BPW31& w, const float* xhat, const uint8_t* level,
                   float* partial, int k_split, int stream_only, cudaStream_t s) {
    if (k_split < 1) k_split = 1;
    if (w.G == 32) {
        if (w.sb == 1) {
            if (w.cb == CB_SYM6)
                launch_bp31_gemv_stream<32, 1, CB_SYM6>(w, xhat, level, partial, k_split, stream_only, s);
            else
                launch_bp31_gemv_stream<32, 1, CB_ENF6>(w, xhat, level, partial, k_split, stream_only, s);
        } else {
            if (w.cb == CB_SYM6)
                launch_bp31_gemv_stream<32, 0, CB_SYM6>(w, xhat, level, partial, k_split, stream_only, s);
            else
                launch_bp31_gemv_stream<32, 0, CB_ENF6>(w, xhat, level, partial, k_split, stream_only, s);
        }
    } else if (w.G == 64) {
        if (w.cb == CB_SYM6)
            launch_bp31_gemv_stream<64, 0, CB_SYM6>(w, xhat, level, partial, k_split, stream_only, s);
        else
            launch_bp31_gemv_stream<64, 0, CB_ENF6>(w, xhat, level, partial, k_split, stream_only, s);
    } else {
        if (w.cb == CB_SYM6)
            launch_bp31_gemv_stream<128, 0, CB_SYM6>(w, xhat, level, partial, k_split, stream_only, s);
        else
            launch_bp31_gemv_stream<128, 0, CB_ENF6>(w, xhat, level, partial, k_split, stream_only, s);
    }
}

template <int G, int ROT, bool RES_ADD, int STREAM>
__global__ void bp31_reduce_kernel(const float* __restrict__ partial,
                                   const float* __restrict__ rht_signs,
                                   float* __restrict__ y,
                                   int n_out, int k_split) {
    if constexpr (G == 32) {
        const int chunks_per_row = 512 / 32;  // 16 groups per 512-row chunk
        const int g_global = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
        const int c = g_global / chunks_per_row;
        const int e = (g_global % chunks_per_row) * 32 + (threadIdx.x & 31);
        const int row = c * 512 + e;
        if (row >= n_out) return;

        float val = 0.f;
        const float* pbase = partial + (size_t)c * k_split * 512 + e;
        int k = 0;
        for (; k + 3 < k_split; k += 4) {
            float p0 = __ldg(&pbase[(size_t)k * 512]);
            float p1 = __ldg(&pbase[(size_t)(k + 1) * 512]);
            float p2 = __ldg(&pbase[(size_t)(k + 2) * 512]);
            float p3 = __ldg(&pbase[(size_t)(k + 3) * 512]);
            val = (((val + p0) + p1) + p2) + p3;
        }
        for (; k < k_split; k++) {
            val += __ldg(&pbase[(size_t)k * 512]);
        }

        if constexpr (!STREAM && ROT != ROT_NONE) {
            const int lane = e & 31;
#pragma unroll
            for (int s = 1; s < 32; s <<= 1) {
                float other = __shfl_xor_sync(0xffffffffu, val, s);
                val = (lane & s) ? (other - val) : (val + other);
            }
            val *= 0.17677669529663688f;
            if constexpr (ROT == ROT_RHT) {
                val *= rht_signs[lane];
            }
        }

        if constexpr (!STREAM && RES_ADD) {
            y[row] += val;
        } else {
            y[row] = val;
        }
        return;
    }

    const int c = blockIdx.x;
    const int e = threadIdx.x;
    const int row = c * 512 + e;

    float val = 0.f;
    const float* pbase = partial + (size_t)c * k_split * 512 + e;
    for (int k = 0; k < k_split; k++) {
        val += pbase[(size_t)k * 512];
    }

    if constexpr (!STREAM && ROT != ROT_NONE) {
        const int lane = e & 31;
#pragma unroll
        for (int s = 1; s < 32; s <<= 1) {
            float other = __shfl_xor_sync(0xffffffffu, val, s);
            val = (lane & s) ? (other - val) : (val + other);
        }
        if constexpr (G > 32) {
            __shared__ float sh[512];
            sh[e] = val;
            __syncthreads();
            for (int s = 32; s < G; s <<= 1) {
                float other = sh[e ^ s];
                __syncthreads();
                val = (e & s) ? (other - val) : (val + other);
                sh[e] = val;
                __syncthreads();
            }
        }
        constexpr float inv_sqrt_g = (G == 32) ? 0.17677669529663688f
                                   : (G == 64) ? 0.125f
                                               : 0.08838834764831844f;
        val *= inv_sqrt_g;
        if constexpr (ROT == ROT_RHT) {
            val *= rht_signs[e & (G - 1)];
        }
    }

    if (row < n_out) {
        if constexpr (!STREAM && RES_ADD) {
            y[row] += val;
        } else {
            y[row] = val;
        }
    }
}

template <int G, int ROT, bool RES_ADD>
static inline void launch_bp31_reduce_stream(const BPW31& w, const float* partial,
                                             float* y, int k_split, int stream_only,
                                             cudaStream_t s) {
    int chunks = (w.n_out + 511) / 512;
    int grid = chunks;
    int blk = 512;
    if constexpr (G == 32) {
        blk = (chunks <= 16) ? 64 : 128;
        grid = chunks * (512 / blk);
    }
    if (stream_only) {
        bp31_reduce_kernel<G, ROT, RES_ADD, 1><<<grid, blk, 0, s>>>(
            partial, w.rht_signs, y, w.n_out, k_split);
    } else {
        bp31_reduce_kernel<G, ROT, RES_ADD, 0><<<grid, blk, 0, s>>>(
            partial, w.rht_signs, y, w.n_out, k_split);
    }
}

template <int G, int ROT>
static inline void launch_bp31_reduce_res(const BPW31& w, const float* partial,
                                          float* y, int k_split, bool res_add,
                                          int stream_only, cudaStream_t s) {
    if (res_add)
        launch_bp31_reduce_stream<G, ROT, true>(w, partial, y, k_split, stream_only, s);
    else
        launch_bp31_reduce_stream<G, ROT, false>(w, partial, y, k_split, stream_only, s);
}

template <int G>
static inline void launch_bp31_reduce_rot(const BPW31& w, const float* partial,
                                          float* y, int k_split, bool res_add,
                                          int stream_only, cudaStream_t s) {
    if (w.rot == ROT_HAD)
        launch_bp31_reduce_res<G, ROT_HAD>(w, partial, y, k_split, res_add, stream_only, s);
    else if (w.rot == ROT_RHT)
        launch_bp31_reduce_res<G, ROT_RHT>(w, partial, y, k_split, res_add, stream_only, s);
    else
        launch_bp31_reduce_res<G, ROT_NONE>(w, partial, y, k_split, res_add, stream_only, s);
}

void cvl_bp31_reduce(const BPW31& w, const float* partial, float* y, int k_split,
                     bool res_add, int stream_only, cudaStream_t s) {
    if (k_split < 1) k_split = 1;
    if (w.G == 32)
        launch_bp31_reduce_rot<32>(w, partial, y, k_split, res_add, stream_only, s);
    else if (w.G == 64)
        launch_bp31_reduce_rot<64>(w, partial, y, k_split, res_add, stream_only, s);
    else
        launch_bp31_reduce_rot<128>(w, partial, y, k_split, res_add, stream_only, s);
}

__global__ void bp31_count_levels_kernel(const uint8_t* __restrict__ level, int n_in,
                                         double* __restrict__ statL,
                                         unsigned long long* __restrict__ hist) {
    __shared__ float red[32];
    float myL = 0.f;
    int myh[4] = {0, 0, 0, 0};
    for (int i = threadIdx.x; i < n_in; i += blockDim.x) {
        int L = (int)level[i];
        if (L >= 0 && L <= 3) {
            myh[L]++;
            myL += (float)L;
        }
    }
    if (statL) {
        float bsum = blockReduceSum(myL, red);
        if (threadIdx.x == 0 && bsum != 0.f) *statL += (double)bsum;
    }
    if (hist) {
#pragma unroll
        for (int j = 0; j < 4; j++) {
            float bh = blockReduceSum((float)myh[j], red);
            if (threadIdx.x == 0 && bh > 0.f)
                hist[j] += (unsigned long long)(bh + 0.5f);
        }
    }
}

void cvl_bp31_count_levels(const uint8_t* level, int n_in, double* statL,
                           unsigned long long* hist, cudaStream_t s) {
    bp31_count_levels_kernel<<<1, 256, 0, s>>>(level, n_in, statL, hist);
}

__global__ void bp31_accum_rec_stats_kernel(const Bp31RecStatItem* __restrict__ items,
                                            int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const Bp31RecStatItem it = items[i];
        *it.dst_statL += it.rec_statL;
#pragma unroll
        for (int j = 0; j < 4; j++) it.dst_hist[j] += it.rec_hist[j];
    }
}

void cvl_bp31_accum_rec_stats(const Bp31RecStatItem* items, int n, cudaStream_t s) {
    if (n <= 0) return;
    int blk = 256;
    int grid = (n + blk - 1) / blk;
    bp31_accum_rec_stats_kernel<<<grid, blk, 0, s>>>(items, n);
}

// ---------------------------------------------------------------- deterministic Q8 GEMV
template <int STREAM>
__global__ void q8_gemv_det_kernel(const char* __restrict__ codes,
                                   const __half* __restrict__ scales,
                                   const float* __restrict__ x,
                                   float* __restrict__ partial,
                                   float* __restrict__ y,
                                   int n_in, int n_out, int k_split) {
    __shared__ float sh_x[BP31_SHCAP];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r0 = blockIdx.x * GEMV_ROWS_PER_CTA + warp * GEMV_WARP_ROWS;
    const int row0 = r0 + lane * 8;
    const int k0 = (int)((long long)n_in * blockIdx.y / k_split);
    const int k1 = (int)((long long)n_in * (blockIdx.y + 1) / k_split);
    const int width = k1 - k0;
    if (width <= 0) return;

    float acc[8];
#pragma unroll
    for (int j = 0; j < 8; j++) acc[j] = 0.f;

    const bool full8 = (row0 + 8 <= n_out);
    for (int base = k0; base < k1; base += BP31_SHCAP) {
        const int m = min(BP31_SHCAP, k1 - base);
        if constexpr (!STREAM) {
            for (int t = threadIdx.x; t < m; t += blockDim.x) {
                sh_x[t] = __ldg(&x[base + t]);
            }
            __syncthreads();
        }
        if (full8) {
            int t = 0;
            for (; t + 3 < m; t += 4) {
                int c[4];
                float xv[4];
                uint64_t cw[4];
                uint16_t shw[4];
                float sc[4];
                (void)xv; (void)sc;
#pragma unroll
                for (int u = 0; u < 4; u++) {
                    c[u] = base + t + u;
                    xv[u] = STREAM ? 0.f : sh_x[t + u];
                    cw[u] = __ldg((const uint64_t*)(codes + (size_t)c[u] * n_out + row0));
                    shw[u] = __ldg((const uint16_t*)(scales + (size_t)c[u] * (n_out >> 5) + (row0 >> 5)));
                }
                if constexpr (STREAM) {
#pragma unroll
                    for (int u = 0; u < 4; u++) {
                        uint64_t f = cw[u] ^ (uint64_t)shw[u];
                        float fv = (float)((uint32_t)f ^ (uint32_t)(f >> 32));
#pragma unroll
                        for (int j = 0; j < 8; j++) acc[j] += fv;
                    }
                } else {
#pragma unroll
                    for (int u = 0; u < 4; u++) {
                        sc[u] = __half2float(__ushort_as_half(shw[u])) * xv[u];
                        const int8_t* cp = reinterpret_cast<const int8_t*>(&cw[u]);
#pragma unroll
                        for (int j = 0; j < 8; j++) acc[j] = fmaf(sc[u], (float)cp[j], acc[j]);
                    }
                }
            }
            for (; t < m; t++) {
                int col = base + t;
                uint64_t cw = __ldg((const uint64_t*)(codes + (size_t)col * n_out + row0));
                uint16_t shw = __ldg((const uint16_t*)(scales + (size_t)col * (n_out >> 5) + (row0 >> 5)));
                if constexpr (STREAM) {
                    uint64_t f = cw ^ (uint64_t)shw;
                    float fv = (float)((uint32_t)f ^ (uint32_t)(f >> 32));
#pragma unroll
                    for (int j = 0; j < 8; j++) acc[j] += fv;
                } else {
                    float sc = __half2float(__ushort_as_half(shw)) * sh_x[t];
                    const int8_t* cp = reinterpret_cast<const int8_t*>(&cw);
#pragma unroll
                    for (int j = 0; j < 8; j++) acc[j] = fmaf(sc, (float)cp[j], acc[j]);
                }
            }
        } else if (row0 < n_out) {
            for (int t = 0; t < m; t++) {
                int col = base + t;
                float xv = STREAM ? 0.f : sh_x[t];
                (void)xv;
                for (int j = 0; j < 8; j++) {
                    int o = row0 + j;
                    if (o >= n_out) continue;
                    int8_t qv = __ldg((const int8_t*)(codes + (size_t)col * n_out + o));
                    uint16_t shw = __ldg((const uint16_t*)(scales + (size_t)col * (n_out >> 5) + (o >> 5)));
                    if constexpr (STREAM) {
                        acc[j] += (float)((uint32_t)(uint8_t)qv ^ (uint32_t)shw);
                    } else {
                        acc[j] += __half2float(__ushort_as_half(shw)) * xv * (float)qv;
                    }
                }
            }
        }
        if constexpr (!STREAM) {
            __syncthreads();
        }
    }

    float* dst = (k_split == 1) ? y : (partial + (size_t)blockIdx.y * n_out);
    if (full8) {
#pragma unroll
        for (int j = 0; j < 8; j++) dst[row0 + j] = acc[j];
    } else {
        for (int j = 0; j < 8; j++) {
            int o = row0 + j;
            if (o < n_out) dst[o] = acc[j];
        }
    }
}

template <int STREAM>
__global__ void q8_reduce_kernel(const float* __restrict__ partial,
                                 float* __restrict__ y, int n_out, int k_split) {
    int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o < n_out) {
        float sum = 0.f;
        for (int k = 0; k < k_split; k++) {
            sum += partial[(size_t)k * n_out + o];
        }
        y[o] = sum;
    }
}

void cvl_q8_gemv_det(const LinearW& W, const float* x, float* partial, float* y,
                     int k_split, int stream_only, cudaStream_t s) {
    if (k_split < 1) k_split = 1;
    int gridx = (W.n_out + GEMV_ROWS_PER_CTA - 1) / GEMV_ROWS_PER_CTA;
    dim3 grid(gridx, k_split);
    int block = 32 * GEMV_WARPS;
    if (stream_only) {
        q8_gemv_det_kernel<1><<<grid, block, 0, s>>>(W.codes, W.scales, x, partial, y,
                                                      W.n_in, W.n_out, k_split);
        if (k_split > 1) {
            int rgrid = (W.n_out + 255) / 256;
            q8_reduce_kernel<1><<<rgrid, 256, 0, s>>>(partial, y, W.n_out, k_split);
        }
    } else {
        q8_gemv_det_kernel<0><<<grid, block, 0, s>>>(W.codes, W.scales, x, partial, y,
                                                      W.n_in, W.n_out, k_split);
        if (k_split > 1) {
            int rgrid = (W.n_out + 255) / 256;
            q8_reduce_kernel<0><<<rgrid, 256, 0, s>>>(partial, y, W.n_out, k_split);
        }
    }
}
