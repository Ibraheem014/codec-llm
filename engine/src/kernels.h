// kernels.h - device kernel launchers for the cvllm decode engine
#pragma once
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "cvl.h"

// A linear weight, column-major. codes points at the codes blob (bf16 / nibbles /
// int8), scales/mins at the separate fp16 arrays; all three already offset into
// the tensor's device buffer.
struct LinearW {
    const char* codes = nullptr;
    const __half* scales = nullptr;
    const __half* mins = nullptr;
    int dt = DT_BF16;
    int group = 0;
    int n_in = 0;
    int n_out = 0;
};

// GEMV tile configuration (must match kernels.cu).
constexpr int GEMV_WARP_ROWS = 256;
constexpr int GEMV_WARPS = 4;
constexpr int GEMV_ROWS_PER_CTA = GEMV_WARP_ROWS * GEMV_WARPS;

void cvl_init_y(float* y, const float* yprev, float beta, int n, cudaStream_t s);
void cvl_zero(float* p, size_t n, cudaStream_t s);

// Dense (idx==nullptr) or active-column-list (idx/vals/count in device memory).
// If init_y is false and yprev==nullptr, caller guarantees y is already zeroed.
void cvl_gemv(const LinearW& W, const float* x, const int* idx, const float* vals,
              const int* count, float* y, float beta, const float* yprev,
              int k_split, cudaStream_t s, bool init_y = true);

// Suggested k_split for a shape targeting ~ctas_total CTAs.
int cvl_gemv_k_split(int n_out, int n_in, int ctas_total);

void cvl_rmsnorm(const float* x, const uint16_t* w, float* y, int n, float eps,
                 cudaStream_t s);

// out = rmsnorm(x + y); also updates x += y.
void cvl_add_rmsnorm(float* x, const float* y, const uint16_t* w, float* out, int n,
                     float eps, cudaStream_t s);

// Fused q/k norm+RoPE and v store: grid = nh + 2*nkv.
void cvl_qk_norm_rope_v(const float* qkv, const uint16_t* qnorm, const uint16_t* knorm,
                        const float* cost, const float* sint, const int* dpos, int nh,
                        int nkv, int hd, int maxpos, float eps, float* qout,
                        __half* kcache, __half* vcache, cudaStream_t s);

void cvl_attn_partial(const float* q_rope, const __half* kcache, const __half* vcache,
                      const int* dpos, int nh, int nkv, int hd, int maxpos, int splits,
                      float scale, float* m, float* l, float* acc, cudaStream_t s);

void cvl_attn_combine(const float* m, const float* l, const float* acc,
                      float* out, int nh, int hd, int splits, cudaStream_t s);

void cvl_silu_mul(const float* gu, float* act, int n, cudaStream_t s);
void cvl_residual_add(float* x, const float* y, int n, cudaStream_t s);
void cvl_embed(const uint16_t* emb, const int* tok, float* x, int H, cudaStream_t s);

void cvl_reduce_max(const float* logits, int V, float* pmax, int* pidx, int nblk,
                    cudaStream_t s);
void cvl_argmax_final(const float* pmax, const int* pidx, int nblk, int* best,
                      float* gmax, cudaStream_t s);
void cvl_reduce_sumexp(const float* logits, int V, const float* gmax, float* psum,
                       int nblk, cudaStream_t s);
void cvl_nll_final(const float* psum, int nblk, const float* gmax, const float* logits,
                   const int* target, double* acc, cudaStream_t s);

void cvl_finalize(const int* best, int* d_tok, int* dpos, const int* advance,
                  int* out_tokens, int max_out, cudaStream_t s);

// ---------------------------------------------------------------- v2 bit-plane
// bp6g{G} linear: 3 bit-planes (each [n_in][n_out/4] B, 4 outputs/byte) +
// fp16 (mn,scale) half2 per (column, group) + fp32 RD tables
// cn2[n_in], err2[3][n_in] (L = 1,2,3 planes read).
struct BPW {
    const uint8_t* planes = nullptr;  // plane p at planes + p*n_in*(n_out/4)
    const __half2* mns = nullptr;     // [n_in][n_out/G]
    const float* cn2 = nullptr;       // [n_in]
    const float* err2 = nullptr;      // [3][n_in]
    int G = 128, n_in = 0, n_out = 0;
};

// Per-token level decision + active list. Multi-CTA with a device barrier; the
// caller must zero g1/g2/arrive/lcnt once per decode step. statL/hist accumulate
// across steps (never zeroed) for the avg-bits / histogram report.
void cvl_bp_decide(float* x, const float* yres, const uint16_t* wnorm,
                   const BPW& w, float eps, float lam, float* g1, float* g2,
                   int* arrive, int* lidx, float* lval, int* llev, int* lcnt,
                   double* statL, unsigned long long* hist, float* hout,
                   cudaStream_t s);

void cvl_bp_gemv(const BPW& w, const int* lidx, const float* lval, const int* llev,
                 const int* lcnt, float* y, int k_split, cudaStream_t s);

// v3 plane-interleaved bp6g128i: per (column, chunk of 512 rows)
// [meta 4x half2][plane0 128B][plane1 128B][plane2 128B]; RD [n_in][4] fp32.
struct BPW3 {
    const uint8_t* data = nullptr;  // [n_in][chunks][400]
    const float* rd = nullptr;      // [n_in][4]
    int n_in = 0, n_out = 0;
};

// mode: 0 = RMSNorm'ed input (hvec, wn), 1 = raw input, 2 = silu(g)*u from hvec.
// Decision, plane reads and residuals all happen inside the GEMV CTAs.
void cvl_bp_gemv3(const BPW3& w, int mode, const float* hvec, const uint16_t* wn,
                  int F, float eps, float lam, float* y, int ks, int stream,
                  double* statL, unsigned long long* hist, cudaStream_t s);

// ---------------------------------------------------------------- v3.1 bandwidth-optimal
// Layout: codes [chunks][n_in][3][128 B] (BP_R=512 rows/chunk, 128B aligned planes),
//         scales: sb==0 -> [chunks][n_in][512/G] __half;
//                 sb==1 -> [chunks][n_in][16] uint8_t || [chunks][n_in] __half,
//         rd: SOA [4][n_in] fp32 (cn2, err2_1, err2_2, err2_3).
struct BPW31 {
    const uint8_t* codes = nullptr;
    const uint8_t* scales = nullptr;
    const float* rd = nullptr;
    const float* rht_signs = nullptr;
    int G = 32;
    int rot = ROT_NONE;
    int sb = 0;
    int cb = CB_ENF6;
    int n_in = 0;
    int n_out = 0;
};

struct Bp31RecStatItem {
    double* dst_statL;
    unsigned long long* dst_hist;
    double rec_statL;
    unsigned long long rec_hist[4];
};

// Tiny fused norm/act + RDO decision pass writing contiguous xhat[n_in] & level[n_in].
// mode: 0 = RMSNorm(hvec, wn), 1 = raw(hvec), 2 = silu(hvec[:F]) * hvec[F:].
// scratch must hold >= 64 floats (e.g. shared partial buffer).
void cvl_bp31_decide(const BPW31& w, int mode, const float* hvec, const uint16_t* wn,
                     int F, float eps, float lam, float* xhat, uint8_t* level,
                     double* statL, unsigned long long* hist, float* scratch,
                     cudaStream_t s);

// Column-unrolled GEMV writing deterministic k_split partials [chunks][k_split][512].
// If direct_y != nullptr (only valid when k_split == 1 && rot == ROT_NONE && !res_add && !stream_only),
// writes directly to direct_y and caller skips cvl_bp31_reduce.
void cvl_bp31_gemv(const BPW31& w, const float* xhat, const uint8_t* level,
                   float* partial, int k_split, int stream_only, cudaStream_t s);

// Deterministic ascending k=0..k_split-1 sum + optional epilogue FWHT/RHT + optional y[row]+=val.
void cvl_bp31_reduce(const BPW31& w, const float* partial, float* y, int k_split,
                     bool res_add, int stream_only, cudaStream_t s);

// Deterministic level counter for bwbench Phase 1 snapshot.
void cvl_bp31_count_levels(const uint8_t* level, int n_in, double* statL,
                           unsigned long long* hist, cudaStream_t s);

// Single-launch stat accumulator for bwbench Phase 2 stream-only steps.
void cvl_bp31_accum_rec_stats(const Bp31RecStatItem* items, int n, cudaStream_t s);

// Deterministic DT_Q8 GEMV + ascending-k reduction (for lm_head and gemvbench).
void cvl_q8_gemv_det(const LinearW& W, const float* x, float* partial, float* y,
                     int k_split, int stream_only, cudaStream_t s);

// ppl --ref: KL(p||q), top-1 agreement and position count vs a .cvref entry.
void cvl_ref_metrics(const float* logits, const float* gmax, const float* psum,
                     int nblk, const int* rids, const float* rlogp,
                     const float* rlogrest, int topk, const int* best, float* kld_out,
                     int* top1_out, cudaStream_t s);
