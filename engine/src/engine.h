// engine.h - cvllm decode engine: weights, buffers, per-token bit-plane decision,
// CUDA-graph decode step (v1 dense + v2 activation-adaptive bit-plane)
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>
#include "cvl.h"
#include "kernels.h"

inline void ck2_impl(int rc, const char* what) {
    if (rc != 0) {
        fprintf(stderr, "CUDA error in %s: %d\n", what, rc);
        exit(1);
    }
}
#define CK2(x) ck2_impl((int)(x), #x)

// One linear layer's runtime state (v1 dense/quant kernel + v2/v3/v3.1 bit-plane).
struct LinRT {
    LinearW w;   // dtype/group/n_in/n_out + codes/scales/mins pointers
    bool bp = false;
    BPW bw;
    bool bp3 = false;
    BPW3 bw3;
    bool bp31 = false;
    BPW31 bw31;
    int n_in = 0, n_out = 0;
    // per-token decision state (v2)
    int *idx = nullptr, *lev = nullptr;
    float *val = nullptr;
    int* cnt = nullptr;
    float *g1 = nullptr, *g2 = nullptr;
    int* arrive = nullptr;
    // v3.1 per-linear state
    float* xhat = nullptr;
    uint8_t* level = nullptr;
    uint8_t* rec_levels = nullptr;
    double* rec_statL = nullptr;
    unsigned long long* rec_hist = nullptr;
    float* rht_signs_d = nullptr;
    int ks31 = 1;
    // cumulative stats for avg-bits / histogram reporting
    double* statL = nullptr;
    unsigned long long* hist = nullptr;
    // output buffer (per layer)
    float* out = nullptr;
};

struct LayerW {
    LinRT qkv, o, gu, down;
    const uint16_t *input_ln = nullptr, *post_ln = nullptr;
    const uint16_t *q_norm = nullptr, *k_norm = nullptr;
    __half *kcache = nullptr, *vcache = nullptr;
};

class Engine {
public:
    Config cfg;
    int max_pos = 0;
    int splits = 1;
    bool use_list = false;
    bool has_bp = false;      // any v2 bit-plane tensor present
    bool has_bp3 = false;     // any v3 plane-interleaved tensor present
    bool has_bp31 = false;    // any v3.1 bandwidth-optimal tensor present
    bool stream_only = false; // bwbench: run the GEMVs with loads only, no math
    std::string mode = "dec";
    std::string fmt, lm_fmt;
    // per-linear-type lambda (0 = dense 6-bit)
    float lam_qkv = 0.f, lam_o = 0.f, lam_gu = 0.f, lam_down = 0.f, lam_lm = 0.f;
    long long steps = 0;      // decode steps executed (for avg-bits)

    void init(const std::string& path, int max_pos, bool use_list, const std::string& mode);
    ~Engine();

    void set_stream_only(bool s);
    void snapshot_rec_levels();

    void set_tok(int t);
    void set_pos(int p);
    void set_target(int t);
    void set_advance(int a);
    void reset_nll();
    void replay();
    void launch_decode_only();

    int get_tok();
    int get_pos();
    int get_best();
    void get_logits(std::vector<float>& out);
    void get_out_tokens(std::vector<int>& out, int n);
    double get_nll();

    double bench_gemv(const std::string& name, int reps);

    size_t weight_bytes() const { return weight_bytes_; }
    size_t linear_bytes() const { return linear_bytes_; }
    int layers() const { return L_; }
    size_t tensor_bytes(const std::string& n) { return file_.get(n).bytes; }
    double weight_count() const;

    // ref-metrics plumbing (ppl --ref): per-position KL / top-1 written by the graph
    int ref_topk = 0;          // 0 = disabled; set before init()
    void enable_ref(int topk) { ref_topk = topk; }
    void set_ref_entry(const int* ids, const float* logp, float logrest);
    void get_ref_pos(float& kld, int& top1);

    // avg bits read per weight + level histogram over all linears incl. lm_head
    double avg_bits(bool include_lm = true) const;
    void avg_bits_breakdown(double& data_bpw, double& meta_bpw, bool include_lm = true) const;
    void level_hist(long long h[4]) const;
    void reset_stats();

private:
    CVLFile file_;
    cudaStream_t stream_ = nullptr;
    std::map<std::string, void*> dev_;
    std::vector<LayerW> layers_;
    LinRT lm_;
    const uint16_t* emb_ = nullptr;
    const uint16_t* final_norm_ = nullptr;
    int V_ = 0, H_ = 0, F_ = 0, NH_ = 0, NKV_ = 0, HD_ = 0, L_ = 0;
    int q8_lm_ks_ = 1;

    float *ws_ = nullptr;        // gemv outputs (v1 dense), zeroed per step
    size_t ws_floats_ = 0;
    float* zws_ = nullptr;       // per-layer outputs + decision gates, zeroed per step
    size_t zws_floats_ = 0;
    float* partial_ = nullptr;   // v3.1 shared deterministic split-K partial buffer
    size_t partial_floats_ = 0;
    Bp31RecStatItem* rec_items_d_ = nullptr;
    int n_rec_items_ = 0;
    float *x_ = nullptr, *h_ = nullptr, *q_rope_ = nullptr, *attn_ = nullptr,
          *act_ = nullptr, *logits_ = nullptr;
    float *am_ = nullptr, *al_ = nullptr, *aacc_ = nullptr;
    float *pmax_ = nullptr, *psum_ = nullptr, *gmax_ = nullptr;
    int *pidx_ = nullptr, *dbest_ = nullptr, *dtok_ = nullptr, *dpos_ = nullptr,
        *dadv_ = nullptr, *dtgt_ = nullptr, *dout_ = nullptr;
    double* dnll_ = nullptr;
    const float *cost_ = nullptr, *sint_ = nullptr;

    int nblk_ = 1;
    int max_out_ = 0;
    size_t weight_bytes_ = 0, linear_bytes_ = 0;
    cudaGraphExec_t gexec_ = nullptr;
    cudaGraph_t graph_ = nullptr;

    // ref metrics buffers
    int *drids_ = nullptr, *dtop1_pos_ = nullptr;
    float *drlogp_ = nullptr, *drlogrest_ = nullptr, *dkld_pos_ = nullptr;

    void* upload(const TensorInfo& t);
    void build_graph();
    void rebuild_graph();
    void autotune_v31();
    void launch_step();
    void launch_step_v3();
    void launch_step_v31();
    void gemv3(LinRT& lin, int mode, const float* hvec, const uint16_t* wn, float lam,
               float* y);
    void gemv31(LinRT& lin, int mode, const float* hvec, const uint16_t* wn, float lam,
                float* y, bool res_add);
    void do_gemv(LinRT& lin, const float* src, float lam);
    void do_decide(LinRT& lin, float* x, const float* yres, const uint16_t* wn,
                   float lam, float* hout);
    void alloc_lin(LinRT& lin, float* outbuf);
};
