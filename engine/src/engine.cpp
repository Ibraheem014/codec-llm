// engine.cpp - cvllm engine (v1 dense + v2 activation-adaptive bit-plane)
#include "engine.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define CK(x)                                                        \
    do {                                                             \
        cudaError_t e_ = (x);                                        \
        if (e_ != cudaSuccess) {                                     \
            fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #x, __FILE__, __LINE__, \
                    cudaGetErrorString(e_));                         \
            exit(1);                                                 \
        }                                                            \
    } while (0)

static void* dev_alloc(size_t bytes) {
    void* p = nullptr;
    CK(cudaMalloc(&p, bytes ? bytes : 1));
    CK(cudaMemset(p, 0, bytes ? bytes : 1));
    return p;
}

void* Engine::upload(const TensorInfo& t) {
    FILE* fp = fopen(file_.path.c_str(), "rb");
    if (!fp) { fprintf(stderr, "cannot open %s\n", file_.path.c_str()); exit(1); }
    _fseeki64(fp, (long long)t.offset, SEEK_SET);
    std::vector<char> buf(t.bytes);
    if (fread(buf.data(), 1, t.bytes, fp) != t.bytes) {
        fprintf(stderr, "short read on %s\n", t.name.c_str());
        exit(1);
    }
    fclose(fp);
    void* d = dev_alloc(t.bytes);
    CK(cudaMemcpy(d, buf.data(), t.bytes, cudaMemcpyHostToDevice));
    weight_bytes_ += t.bytes;
    return d;
}

static LinearW make_linear(void* base, const TensorInfo& t) {
    LinearW w;
    w.dt = t.dtype;
    w.group = t.group;
    w.n_in = t.n_in;
    w.n_out = t.n_out;
    char* b = (char*)base;
    w.codes = b + (t.codes_off - t.offset);
    w.scales = (const __half*)(b + (t.scales_off - t.offset));
    w.mins = (const __half*)(b + (t.mins_off - t.offset));
    return w;
}

static BPW3 make_bpw3(void* base, const TensorInfo& t) {
    BPW3 b;
    char* raw = (char*)base;
    b.data = (const uint8_t*)(raw + (t.codes_off - t.offset));
    b.rd = (const float*)(raw + (t.mins_off - t.offset));
    b.n_in = t.n_in;
    b.n_out = t.n_out;
    return b;
}

static BPW31 make_bpw31(void* base, const TensorInfo& t, const float* rht_signs_d) {
    BPW31 b;
    char* raw = (char*)base;
    b.codes = (const uint8_t*)(raw + (t.codes_off - t.offset));
    b.scales = (const uint8_t*)(raw + (t.scales_off - t.offset));
    b.rd = (const float*)(raw + (t.mins_off - t.offset));
    b.rht_signs = rht_signs_d;
    b.G = t.group;
    b.rot = t.rot;
    b.sb = t.sb;
    b.cb = t.cb;
    b.n_in = t.n_in;
    b.n_out = t.n_out;
    return b;
}

static BPW make_bpw(void* base, const TensorInfo& t) {
    BPW b;
    char* raw = (char*)base;
    b.planes = (const uint8_t*)(raw + (t.codes_off - t.offset));
    b.mns = (const __half2*)(raw + (t.scales_off - t.offset));
    b.cn2 = (const float*)(raw + (t.mins_off - t.offset));
    b.err2 = b.cn2 + t.n_in;
    b.G = t.group;
    b.n_in = t.n_in;
    b.n_out = t.n_out;
    return b;
}

void Engine::alloc_lin(LinRT& lin, float* outbuf) {
    lin.n_in = lin.w.n_in;
    lin.n_out = lin.w.n_out;
    lin.out = outbuf;
    if (lin.bp) {
        lin.idx = (int*)dev_alloc(4 * lin.n_in);
        lin.val = (float*)dev_alloc(4 * lin.n_in);
        lin.lev = (int*)dev_alloc(4 * lin.n_in);
        lin.statL = (double*)dev_alloc(8);
        lin.hist = (unsigned long long*)dev_alloc(32);
    } else if (use_list) {
        lin.idx = (int*)dev_alloc(4 * lin.n_in);
        std::vector<int> id(lin.n_in);
        for (int i = 0; i < lin.n_in; i++) id[i] = i;
        CK(cudaMemcpy(lin.idx, id.data(), 4 * lin.n_in, cudaMemcpyHostToDevice));
        lin.cnt = (int*)dev_alloc(4);
        int c = lin.n_in;
        CK(cudaMemcpy(lin.cnt, &c, 4, cudaMemcpyHostToDevice));
    }
}

static int ksplit_for(int n_out, int n_in, int sm, int wtar, int warps_t) {
    int gridx = (n_out + GEMV_ROWS_PER_CTA - 1) / GEMV_ROWS_PER_CTA;
    if (gridx < 1) gridx = 1;
    int ks = (n_in + wtar - 1) / wtar;
    int ksw = (int)(((long long)warps_t * GEMV_WARP_ROWS + n_out - 1) / n_out);
    if (ks < ksw) ks = ksw;
    int minks = (2 * sm + gridx - 1) / gridx;
    if (ks < minks) ks = minks;
    int maxks = n_in / 8;
    if (maxks < 1) maxks = 1;
    if (ks > maxks) ks = maxks;
    if (ks < 1) ks = 1;
    if (const char* e = getenv("CVL_KSPLIT")) { int v = atoi(e); if (v > 0) ks = v; }
    return ks;
}

void Engine::init(const std::string& path, int max_pos_in, bool use_list_in,
                  const std::string& mode_in) {
    file_ = CVLFile::load(path);
    cfg = file_.cfg;
    fmt = file_.fmt;
    lm_fmt = file_.lm_fmt;
    max_pos = max_pos_in;
    use_list = use_list_in;
    mode = mode_in;
    H_ = cfg.hidden; L_ = cfg.layers; NH_ = cfg.heads; NKV_ = cfg.kv_heads;
    HD_ = cfg.hd; F_ = cfg.ffn; V_ = cfg.vocab;
    splits = (max_pos + 7) / 8;
    if (splits < 1) splits = 1;
    if (splits > 128) splits = 128;
    if (const char* se = getenv("CVL_SPLITS")) { int v = atoi(se); if (v > 0) splits = v; }
    CK(cudaStreamCreate(&stream_));

    for (auto& kv : file_.tensors) {
        dev_[kv.first] = upload(kv.second);
        if (!kv.second.rowmajor) linear_bytes_ += kv.second.bytes;
    }

    emb_ = (const uint16_t*)dev_["embed"];
    final_norm_ = (const uint16_t*)dev_["norm"];

    auto setup = [&](LinRT& lin, const std::string& name, float* outbuf) {
        const TensorInfo& t = file_.get(name);
        lin.bp = (t.dtype == DT_BP6);
        lin.bp3 = (t.dtype == DT_BP6I);
        lin.bp31 = (t.dtype == DT_BP6V31);
        if (lin.bp31) {
            if (t.rot == ROT_RHT && !t.rht_signs.empty()) {
                std::vector<float> sgn(t.rht_signs.size());
                for (size_t i = 0; i < t.rht_signs.size(); i++) sgn[i] = (float)t.rht_signs[i];
                lin.rht_signs_d = (float*)dev_alloc(4 * sgn.size());
                CK(cudaMemcpy(lin.rht_signs_d, sgn.data(), 4 * sgn.size(), cudaMemcpyHostToDevice));
            }
            lin.bw31 = make_bpw31(dev_[name], t, lin.rht_signs_d);
            lin.w.dt = t.dtype; lin.w.group = t.group; lin.w.n_in = t.n_in;
            lin.w.n_out = t.n_out;
            has_bp31 = true;
            lin.n_in = t.n_in; lin.n_out = t.n_out; lin.out = outbuf;
            lin.xhat = (float*)dev_alloc(4 * (size_t)t.n_in);
            lin.level = (uint8_t*)dev_alloc((size_t)t.n_in);
            lin.rec_levels = (uint8_t*)dev_alloc((size_t)t.n_in);
            lin.statL = (double*)dev_alloc(8);
            lin.hist = (unsigned long long*)dev_alloc(32);
            lin.rec_statL = (double*)dev_alloc(8);
            lin.rec_hist = (unsigned long long*)dev_alloc(32);
            return;
        }
        if (lin.bp3) {
            lin.bw3 = make_bpw3(dev_[name], t);
            lin.w.dt = t.dtype; lin.w.group = t.group; lin.w.n_in = t.n_in;
            lin.w.n_out = t.n_out;
            has_bp3 = true;
            lin.n_in = t.n_in; lin.n_out = t.n_out; lin.out = outbuf;
            lin.statL = (double*)dev_alloc(8);
            lin.hist = (unsigned long long*)dev_alloc(32);
            return;
        }
        if (lin.bp) {
            lin.bw = make_bpw(dev_[name], t);
            lin.w.dt = t.dtype; lin.w.group = t.group; lin.w.n_in = t.n_in;
            lin.w.n_out = t.n_out;
            has_bp = true;
        } else {
            lin.w = make_linear(dev_[name], t);
            lin.bw.n_in = t.n_in; lin.bw.n_out = t.n_out; lin.bw.G = t.group;
        }
        alloc_lin(lin, outbuf);
    };

    layers_.resize(L_);
    // total zeroed workspace: per-layer gemv outputs + per-linear decision gates + logits
    int nlin = 4 * L_ + 1;
    size_t outs_per_layer = (size_t)cfg.qkv_out + H_ + 2 * F_ + H_;
    zws_floats_ = (size_t)L_ * outs_per_layer + (size_t)nlin * 4 + V_;
    zws_ = (float*)dev_alloc(4 * zws_floats_);
    float* p = zws_;
    for (int l = 0; l < L_; l++) {
        LayerW& lw = layers_[l];
        std::string pre = "l" + std::to_string(l) + ".";
        setup(lw.qkv, pre + "qkv", p); p += cfg.qkv_out;
        setup(lw.o, pre + "o", p); p += H_;
        setup(lw.gu, pre + "gu", p); p += 2 * F_;
        setup(lw.down, pre + "down", p); p += H_;
        lw.input_ln = (const uint16_t*)dev_[pre + "input_ln"];
        lw.post_ln = (const uint16_t*)dev_[pre + "post_ln"];
        lw.q_norm = (const uint16_t*)dev_[pre + "q_norm"];
        lw.k_norm = (const uint16_t*)dev_[pre + "k_norm"];
    }
    setup(lm_, "lm", p); p += V_;
    logits_ = lm_.out;
    // decision gates / list counts for every linear, carved from zws_
    for (int l = 0; l < L_; l++) {
        LinRT* v[4] = {&layers_[l].qkv, &layers_[l].o, &layers_[l].gu, &layers_[l].down};
        for (int j = 0; j < 4; j++) {
            v[j]->g1 = p; p += 1; v[j]->g2 = p; p += 1;
            v[j]->arrive = (int*)p; p += 1;
            if (!use_list || v[j]->bp) v[j]->cnt = (int*)p;
            p += 1;
        }
    }
    lm_.g1 = p; p += 1; lm_.g2 = p; p += 1;
    lm_.arrive = (int*)p; p += 1;
    if (!use_list || lm_.bp) lm_.cnt = (int*)p;
    p += 1;
    // host-side cos/sin tables (RoPE NeoX, pairs (i, i+hd/2))
    int half = HD_ / 2;
    std::vector<float> cosh((size_t)max_pos * half), sinh((size_t)max_pos * half);
    for (int pp = 0; pp < max_pos; pp++)
        for (int i = 0; i < half; i++) {
            double inv = std::exp(-2.0 * i / HD_ * std::log(cfg.theta));
            double a = (double)pp * inv;
            cosh[(size_t)pp * half + i] = (float)std::cos(a);
            sinh[(size_t)pp * half + i] = (float)std::sin(a);
        }
    float* dc = (float*)dev_alloc(sizeof(float) * cosh.size());
    float* ds = (float*)dev_alloc(sizeof(float) * sinh.size());
    CK(cudaMemcpy(dc, cosh.data(), sizeof(float) * cosh.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(ds, sinh.data(), sizeof(float) * sinh.size(), cudaMemcpyHostToDevice));
    cost_ = dc;
    sint_ = ds;

    x_ = (float*)dev_alloc(4 * H_);
    h_ = (float*)dev_alloc(4 * H_);
    q_rope_ = (float*)dev_alloc(4 * cfg.o_in);
    attn_ = (float*)dev_alloc(4 * cfg.o_in);
    act_ = (float*)dev_alloc(4 * F_);
    am_ = (float*)dev_alloc(4 * NH_ * splits);
    al_ = (float*)dev_alloc(4 * NH_ * splits);
    aacc_ = (float*)dev_alloc(4 * (size_t)NH_ * splits * HD_);
    gmax_ = (float*)dev_alloc(4);
    nblk_ = 128;
    pmax_ = (float*)dev_alloc(4 * nblk_);
    psum_ = (float*)dev_alloc(4 * nblk_);
    pidx_ = (int*)dev_alloc(4 * nblk_);
    dbest_ = (int*)dev_alloc(4);
    dtok_ = (int*)dev_alloc(4);
    dpos_ = (int*)dev_alloc(4);
    dadv_ = (int*)dev_alloc(4);
    dtgt_ = (int*)dev_alloc(4);
    dnll_ = (double*)dev_alloc(8);
    max_out_ = max_pos + 8;
    dout_ = (int*)dev_alloc(4 * max_out_);

    size_t kvn = (size_t)L_ * NKV_ * max_pos * HD_;
    for (int l = 0; l < L_; l++) {
        layers_[l].kcache = (__half*)dev_alloc(kvn / L_ * 2);
        layers_[l].vcache = (__half*)dev_alloc(kvn / L_ * 2);
    }
    if (ref_topk > 0) {
        drids_ = (int*)dev_alloc(4 * ref_topk);
        drlogp_ = (float*)dev_alloc(4 * ref_topk);
        drlogrest_ = (float*)dev_alloc(4);
        dkld_pos_ = (float*)dev_alloc(4);
        dtop1_pos_ = (int*)dev_alloc(4);
    }
    if (has_bp31) {
        autotune_v31();
        size_t need = 0;
        auto consider = [&](const LinRT& lin) {
            if (lin.bp31) {
                size_t chunks = ((size_t)lin.n_out + 511) / 512;
                size_t nf = chunks * (size_t)lin.ks31 * 512;
                if (nf > need) need = nf;
            }
        };
        for (auto& lw : layers_) {
            consider(lw.qkv); consider(lw.o); consider(lw.gu); consider(lw.down);
        }
        consider(lm_);
        if (lm_.w.dt == DT_Q8 && q8_lm_ks_ > 1) {
            size_t nf = (size_t)lm_.n_out * (size_t)q8_lm_ks_;
            if (nf > need) need = nf;
        }
        partial_floats_ = need ? need : 1;
        partial_ = (float*)dev_alloc(4 * partial_floats_);
        // Explicitly reset state and scratch before graph capture
        CK(cudaMemsetAsync(dpos_, 0, 4, stream_));
        CK(cudaMemsetAsync(dtok_, 0, 4, stream_));
        CK(cudaMemsetAsync(dadv_, 0, 4, stream_));
        CK(cudaMemsetAsync(dtgt_, 0, 4, stream_));
        CK(cudaMemsetAsync(dnll_, 0, 8, stream_));
        CK(cudaMemsetAsync(x_, 0, 4 * (size_t)H_, stream_));
        CK(cudaMemsetAsync(h_, 0, 4 * (size_t)H_, stream_));
        CK(cudaMemsetAsync(zws_, 0, 4 * zws_floats_, stream_));
        CK(cudaMemsetAsync(partial_, 0, 4 * partial_floats_, stream_));
        reset_stats();
        CK(cudaStreamSynchronize(stream_));
    }
    build_graph();
}

Engine::~Engine() {
    if (gexec_) cudaGraphExecDestroy(gexec_);
    if (graph_) cudaGraphDestroy(graph_);
    if (partial_) cudaFree(partial_);
    if (rec_items_d_) cudaFree(rec_items_d_);
}

void Engine::do_decide(LinRT& lin, float* x, const float* yres,
                       const uint16_t* wn, float lam, float* hout) {
    if (!lin.bp) {
        if (wn == nullptr) return;
        if (yres)
            cvl_add_rmsnorm(x, yres, wn, hout, lin.n_in, cfg.eps, stream_);
        else
            cvl_rmsnorm(x, wn, hout, lin.n_in, cfg.eps, stream_);
        return;
    }
    cvl_bp_decide(x, yres, wn, lin.bw, cfg.eps, lam, lin.g1, lin.g2, lin.arrive,
                  lin.idx, lin.val, lin.lev, lin.cnt, lin.statL, lin.hist, hout,
                  stream_);
}

void Engine::do_gemv(LinRT& lin, const float* src, float lam) {
    static int sm = -1;
    if (sm < 0) { int d = 0, v = 0; cudaGetDevice(&d);
        cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, d); sm = v; }
    int wtar = 96, warps_t = 1024;
    if (const char* we = getenv("CVL_W")) { int v = atoi(we); if (v > 0) wtar = v; }
    if (const char* we = getenv("CVL_WARPS")) { int v = atoi(we); if (v > 0) warps_t = v; }
    int ks = ksplit_for(lin.n_out, lin.n_in, sm, wtar, warps_t);
    if (lin.bp) {
        cvl_bp_gemv(lin.bw, lin.idx, lin.val, lin.lev, lin.cnt, lin.out, ks, stream_);
    } else if (use_list) {
        cvl_gemv(lin.w, nullptr, lin.idx, src, lin.cnt, lin.out, 0.f, nullptr, ks,
                 stream_, false);
    } else {
        cvl_gemv(lin.w, src, nullptr, nullptr, nullptr, lin.out, 0.f, nullptr, ks,
                 stream_, false);
    }
}

static int ksplit3_for(int n_out, int n_in, int sm) {
    int gridx = (n_out + 511) / 512;
    if (gridx < 1) gridx = 1;
    int ks = (n_in + 95) / 96;
    int minks = (2 * sm + gridx - 1) / gridx;
    if (ks < minks) ks = minks;
    int maxks = n_in / 8;
    if (maxks < 1) maxks = 1;
    if (ks > maxks) ks = maxks;
    if (ks < 1) ks = 1;
    if (const char* e = getenv("CVL_KSPLIT3")) { int v = atoi(e); if (v > 0) ks = v; }
    return ks;
}

void Engine::gemv3(LinRT& lin, int mode, const float* hvec, const uint16_t* wn,
                   float lam, float* y) {
    static int sm = -1;
    if (sm < 0) { int d = 0, v = 0; cudaGetDevice(&d);
        cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, d); sm = v; }
    int ks = ksplit3_for(lin.n_out, lin.n_in, sm);
    cvl_bp_gemv3(lin.bw3, mode, hvec, wn, F_, cfg.eps, lam, y, ks,
                 stream_only ? 1 : 0, lin.statL, lin.hist, stream_);
}

void Engine::launch_step_v3() {
    cvl_zero(zws_, zws_floats_, stream_);
    cvl_embed(emb_, dtok_, x_, H_, stream_);
    for (int l = 0; l < L_; l++) {
        LayerW& lw = layers_[l];
        gemv3(lw.qkv, 0, x_, lw.input_ln, lam_qkv, lw.qkv.out);
        cvl_qk_norm_rope_v(lw.qkv.out, lw.q_norm, lw.k_norm, cost_, sint_, dpos_, NH_,
                           NKV_, HD_, max_pos, cfg.eps, q_rope_, lw.kcache, lw.vcache,
                           stream_);
        cvl_attn_partial(q_rope_, lw.kcache, lw.vcache, dpos_, NH_, NKV_, HD_, max_pos,
                         splits, cfg.attn_scale, am_, al_, aacc_, stream_);
        cvl_attn_combine(am_, al_, aacc_, attn_, NH_, HD_, splits, stream_);
        gemv3(lw.o, 1, attn_, nullptr, lam_o, x_);       // residual epilogue
        gemv3(lw.gu, 0, x_, lw.post_ln, lam_gu, lw.gu.out);
        gemv3(lw.down, 2, lw.gu.out, nullptr, lam_down, x_);  // silu from gu, residual
    }
    gemv3(lm_, 0, x_, final_norm_, lam_lm, logits_);
    cvl_reduce_max(logits_, V_, pmax_, pidx_, nblk_, stream_);
    cvl_argmax_final(pmax_, pidx_, nblk_, dbest_, mode == "ppl" ? gmax_ : nullptr,
                     stream_);
    if (mode == "ppl") {
        cvl_reduce_sumexp(logits_, V_, gmax_, psum_, nblk_, stream_);
        cvl_nll_final(psum_, nblk_, gmax_, logits_, dtgt_, dnll_, stream_);
        if (ref_topk > 0)
            cvl_ref_metrics(logits_, gmax_, psum_, nblk_, drids_, drlogp_, drlogrest_,
                            ref_topk, dbest_, dkld_pos_, dtop1_pos_, stream_);
    }
    cvl_finalize(dbest_, dtok_, dpos_, dadv_, dout_, max_out_, stream_);
}

void Engine::gemv31(LinRT& lin, int mode_in, const float* hvec, const uint16_t* wn,
                    float lam, float* y, bool res_add) {
    if (!stream_only) {
        cvl_bp31_decide(lin.bw31, mode_in, hvec, wn, F_, cfg.eps, lam,
                        lin.xhat, lin.level, nullptr, lin.hist, partial_, stream_);
        cvl_bp31_gemv(lin.bw31, lin.xhat, lin.level, partial_, lin.ks31, 0, stream_);
        cvl_bp31_reduce(lin.bw31, partial_, y, lin.ks31, res_add, 0, stream_);
    } else {
        cvl_bp31_gemv(lin.bw31, lin.xhat, lin.rec_levels, partial_, lin.ks31, 1, stream_);
        cvl_bp31_reduce(lin.bw31, partial_, y, lin.ks31, res_add, 1, stream_);
    }
}

void Engine::launch_step_v31() {
    cvl_embed(emb_, dtok_, x_, H_, stream_);
    for (int l = 0; l < L_; l++) {
        LayerW& lw = layers_[l];
        gemv31(lw.qkv, 0, x_, lw.input_ln, lam_qkv, lw.qkv.out, false);
        cvl_qk_norm_rope_v(lw.qkv.out, lw.q_norm, lw.k_norm, cost_, sint_, dpos_, NH_,
                           NKV_, HD_, max_pos, cfg.eps, q_rope_, lw.kcache, lw.vcache,
                           stream_);
        cvl_attn_partial(q_rope_, lw.kcache, lw.vcache, dpos_, NH_, NKV_, HD_, max_pos,
                         splits, cfg.attn_scale, am_, al_, aacc_, stream_);
        cvl_attn_combine(am_, al_, aacc_, attn_, NH_, HD_, splits, stream_);
        gemv31(lw.o, 1, attn_, nullptr, lam_o, x_, true);
        gemv31(lw.gu, 0, x_, lw.post_ln, lam_gu, lw.gu.out, false);
        gemv31(lw.down, 2, lw.gu.out, nullptr, lam_down, x_, true);
    }
    if (lm_.bp31) {
        gemv31(lm_, 0, x_, final_norm_, lam_lm, logits_, false);
    } else if (lm_.w.dt == DT_Q8) {
        if (!stream_only) cvl_rmsnorm(x_, final_norm_, h_, H_, cfg.eps, stream_);
        cvl_q8_gemv_det(lm_.w, h_, partial_, logits_, q8_lm_ks_, stream_only ? 1 : 0, stream_);
    } else {
        cvl_rmsnorm(x_, final_norm_, h_, H_, cfg.eps, stream_);
        do_gemv(lm_, h_, lam_lm);
    }
    if (stream_only && n_rec_items_ > 0) {
        cvl_bp31_accum_rec_stats(rec_items_d_, n_rec_items_, stream_);
    }
    cvl_reduce_max(logits_, V_, pmax_, pidx_, nblk_, stream_);
    cvl_argmax_final(pmax_, pidx_, nblk_, dbest_, mode == "ppl" ? gmax_ : nullptr,
                     stream_);
    if (mode == "ppl") {
        cvl_reduce_sumexp(logits_, V_, gmax_, psum_, nblk_, stream_);
        cvl_nll_final(psum_, nblk_, gmax_, logits_, dtgt_, dnll_, stream_);
        if (ref_topk > 0)
            cvl_ref_metrics(logits_, gmax_, psum_, nblk_, drids_, drlogp_, drlogrest_,
                            ref_topk, dbest_, dkld_pos_, dtop1_pos_, stream_);
    }
    cvl_finalize(dbest_, dtok_, dpos_, dadv_, dout_, max_out_, stream_);
}

void Engine::autotune_v31() {
    const char* env_ks3 = getenv("CVL_KSPLIT3");
    int forced_ks3 = (env_ks3 && atoi(env_ks3) > 0) ? atoi(env_ks3) : 0;
    const char* env_ks = getenv("CVL_KSPLIT");
    int forced_ks_q8 = (env_ks && atoi(env_ks) > 0) ? atoi(env_ks) : 0;

    int sm = 84;
    {
        int dev = 0, v = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev);
        if (v > 0) sm = v;
    }

    int max_in = 0, max_out = 0;
    size_t max_part = 0;
    auto scan = [&](const LinRT& lin) {
        if (lin.n_in > max_in) max_in = lin.n_in;
        if (lin.n_out > max_out) max_out = lin.n_out;
        if (lin.bp31) {
            size_t ch = ((size_t)lin.n_out + 511) / 512;
            int mk = (ch >= 128) ? 16 : 84;
            size_t nf = ch * (size_t)mk * 512;
            if (nf > max_part) max_part = nf;
        } else if (lin.w.dt == DT_Q8) {
            size_t nf = (size_t)lin.n_out * 16;
            if (nf > max_part) max_part = nf;
        }
    };
    for (auto& lw : layers_) {
        scan(lw.qkv); scan(lw.o); scan(lw.gu); scan(lw.down);
    }
    scan(lm_);

    float* tmp_x = (float*)dev_alloc(4 * (size_t)max_in);
    uint8_t* tmp_lev_dense = (uint8_t*)dev_alloc((size_t)max_in);
    uint8_t* tmp_lev_mix = (uint8_t*)dev_alloc((size_t)max_in);
    float* tmp_y = (float*)dev_alloc(4 * (size_t)max_out);
    float* tmp_part = (float*)dev_alloc(4 * (max_part ? max_part : 1));
    {
        std::vector<float> hx(max_in, 0.1f);
        std::vector<uint8_t> hld(max_in, 3);
        std::vector<uint8_t> hlm(max_in);
        for (int i = 0; i < max_in; i++) {
            hlm[i] = (i % 20 == 0) ? 0 : ((i % 7 == 0) ? 1 : ((i % 3 == 0) ? 2 : 3));
        }
        CK(cudaMemcpy(tmp_x, hx.data(), 4 * (size_t)max_in, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(tmp_lev_dense, hld.data(), (size_t)max_in, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(tmp_lev_mix, hlm.data(), (size_t)max_in, cudaMemcpyHostToDevice));
    }

    cudaEvent_t ev0, ev1;
    CK(cudaEventCreate(&ev0));
    CK(cudaEventCreate(&ev1));

    // Warm up GPU clocks before timing any k_split candidate
    if (!layers_.empty() && layers_[0].gu.bp31) {
        for (int r = 0; r < 50; r++) {
            cvl_bp31_gemv(layers_[0].gu.bw31, tmp_x, tmp_lev_dense, tmp_part, 16, 0, stream_);
            cvl_bp31_reduce(layers_[0].gu.bw31, tmp_part, tmp_y, 16, false, 0, stream_);
        }
        CK(cudaStreamSynchronize(stream_));
    }

    struct ShapeKey {
        int n_in, n_out, dt, G, rot, sb, cb, is_dense;
        bool operator<(const ShapeKey& o) const {
            if (n_in != o.n_in) return n_in < o.n_in;
            if (n_out != o.n_out) return n_out < o.n_out;
            if (dt != o.dt) return dt < o.dt;
            if (G != o.G) return G < o.G;
            if (rot != o.rot) return rot < o.rot;
            if (sb != o.sb) return sb < o.sb;
            if (cb != o.cb) return cb < o.cb;
            return is_dense < o.is_dense;
        }
    };
    std::map<ShapeKey, int> cache;
    const int cands[] = {1, 2, 4, 6, 7, 8, 12, 14, 16, 21, 24, 32, 42, 48, 63, 84};

    auto gcd_int = [](int a, int b) {
        while (b) { int t = a % b; a = b; b = t; }
        return a;
    };

    auto tune_lin = [&](LinRT& lin, float lam) {
        if (!lin.bp31) return;
        int max_ks = lin.n_in / 4;
        if (max_ks < 1) max_ks = 1;
        if (forced_ks3 > 0) {
            lin.ks31 = forced_ks3 < max_ks ? forced_ks3 : max_ks;
            return;
        }
        int chunks = (lin.n_out + 511) / 512;
        int cap_ks = (chunks >= 128) ? 16 : 84;
        if (max_ks > cap_ks) max_ks = cap_ks;
        auto env_ks_if = [&](const char* nm) -> int {
            const char* ev = getenv(nm);
            return (ev && atoi(ev) > 0) ? atoi(ev) : 0;
        };
        int sh_forced = 0;
        if (chunks == 12 && lin.n_in == 4096) sh_forced = env_ks_if("CVL_KS_QKV");
        else if (chunks == 8 && lin.n_in == 4096) sh_forced = env_ks_if("CVL_KS_O");
        else if (chunks == 48 && lin.n_in == 4096) sh_forced = env_ks_if("CVL_KS_GU");
        else if (chunks == 8 && lin.n_in == 12288) sh_forced = env_ks_if("CVL_KS_DOWN");
        if (sh_forced > 0) {
            lin.ks31 = sh_forced < max_ks ? sh_forced : max_ks;
            return;
        }
        ShapeKey key{lin.n_in, lin.n_out, lin.w.dt, lin.bw31.G, lin.bw31.rot,
                     lin.bw31.sb, lin.bw31.cb, (lam == 0.f) ? 1 : 0};
        auto it = cache.find(key);
        if (it != cache.end()) {
            lin.ks31 = it->second;
            return;
        }

        // Deterministic SM-wave-aligned anchor k_split
        int unit = sm / gcd_int(sm, chunks);
        int target_ctas = (chunks >= 128) ? chunks
                        : (lin.n_in >= 6144) ? 8 * sm
                        : (chunks >= 48)  ? 8 * sm
                        : (chunks == 12 && lin.n_in >= 4096) ? 9 * sm
                        : (chunks >= 12)  ? 6 * sm
                        : (chunks == 8 && lin.n_in == 4096) ? 6 * sm
                        : (chunks == 8)   ? 4 * sm
                        : 2 * sm;
        int det_ks = ((target_ctas / chunks) / unit) * unit;
        if (det_ks < unit) det_ks = unit;
        while (det_ks > max_ks && det_ks > unit) det_ks -= unit;
        if (det_ks > max_ks) det_ks = max_ks;
        if (det_ks < 1) det_ks = 1;

        const uint8_t* lev = (lam == 0.f) ? tmp_lev_dense : tmp_lev_mix;
        const bool live_tune = (getenv("CVL_AUTOTUNE") && atoi(getenv("CVL_AUTOTUNE")) > 0);

        int best_ks = det_ks;
        float best_ms = 0.f;
        if (live_tune) {
            auto bench_ks = [&](int ks) {
                for (int r = 0; r < 10; r++) {
                    cvl_bp31_gemv(lin.bw31, tmp_x, lev, tmp_part, ks, 0, stream_);
                    cvl_bp31_reduce(lin.bw31, tmp_part, tmp_y, ks, false, 0, stream_);
                }
                CK(cudaEventRecord(ev0, stream_));
                for (int r = 0; r < 30; r++) {
                    cvl_bp31_gemv(lin.bw31, tmp_x, lev, tmp_part, ks, 0, stream_);
                    cvl_bp31_reduce(lin.bw31, tmp_part, tmp_y, ks, false, 0, stream_);
                }
                CK(cudaEventRecord(ev1, stream_));
                CK(cudaEventSynchronize(ev1));
                float ms = 0.f;
                CK(cudaEventElapsedTime(&ms, ev0, ev1));
                return ms;
            };
            (void)bench_ks(det_ks);
            best_ms = bench_ks(det_ks);
            for (int ks : cands) {
                if (ks > max_ks) break;
                if (ks == det_ks) continue;
                float ms = bench_ks(ks);
                if (ms < best_ms) {
                    best_ms = ms;
                    best_ks = ks;
                }
            }
        } else {
            // Execute deterministic anchor on scratch to warm up kernels cleanly
            cvl_bp31_gemv(lin.bw31, tmp_x, lev, tmp_part, det_ks, 0, stream_);
            cvl_bp31_reduce(lin.bw31, tmp_part, tmp_y, det_ks, false, 0, stream_);
            CK(cudaStreamSynchronize(stream_));
        }
        cache[key] = best_ks;
        lin.ks31 = best_ks;
        if (getenv("CVL_LOG_KS")) {
            fprintf(stderr, "ks31 (%d x %d, lam=%.3f): det=%d best=%d (%.3fms)\n",
                    lin.n_in, lin.n_out, lam, det_ks, best_ks, best_ms);
        }
    };

    for (auto& lw : layers_) {
        tune_lin(lw.qkv, lam_qkv);
        tune_lin(lw.o, lam_o);
        tune_lin(lw.gu, lam_gu);
        tune_lin(lw.down, lam_down);
    }
    if (lm_.bp31) {
        tune_lin(lm_, lam_lm);
    } else if (lm_.w.dt == DT_Q8) {
        int max_ks = lm_.n_in / 4;
        if (max_ks < 1) max_ks = 1;
        if (max_ks > 16) max_ks = 16;
        if (forced_ks_q8 > 0) {
            q8_lm_ks_ = forced_ks_q8 < max_ks ? forced_ks_q8 : max_ks;
        } else {
            int det_ks = (lm_.n_in >= 4096) ? 5 : 4;
            if (det_ks > max_ks) det_ks = max_ks;
            int best_ks = det_ks;
            float best_ms = 0.f;
            if (getenv("CVL_AUTOTUNE") && atoi(getenv("CVL_AUTOTUNE")) > 0) {
                auto bench_q8 = [&](int ks) {
                    for (int r = 0; r < 10; r++)
                        cvl_q8_gemv_det(lm_.w, tmp_x, tmp_part, tmp_y, ks, 0, stream_);
                    CK(cudaEventRecord(ev0, stream_));
                    for (int r = 0; r < 30; r++)
                        cvl_q8_gemv_det(lm_.w, tmp_x, tmp_part, tmp_y, ks, 0, stream_);
                    CK(cudaEventRecord(ev1, stream_));
                    CK(cudaEventSynchronize(ev1));
                    float ms = 0.f;
                    CK(cudaEventElapsedTime(&ms, ev0, ev1));
                    return ms;
                };
                (void)bench_q8(det_ks);
                best_ms = bench_q8(det_ks);
                for (int ks : cands) {
                    if (ks > max_ks) break;
                    if (ks == det_ks) continue;
                    float ms = bench_q8(ks);
                    if (ms < best_ms) {
                        best_ms = ms;
                        best_ks = ks;
                    }
                }
            } else {
                cvl_q8_gemv_det(lm_.w, tmp_x, tmp_part, tmp_y, det_ks, 0, stream_);
                CK(cudaStreamSynchronize(stream_));
            }
            q8_lm_ks_ = best_ks;
            if (getenv("CVL_LOG_KS")) {
                fprintf(stderr, "q8_lm_ks (%d x %d): det=%d best=%d (%.3fms)\n",
                        lm_.n_in, lm_.n_out, det_ks, best_ks, best_ms);
            }
        }
    }

    CK(cudaEventDestroy(ev0));
    CK(cudaEventDestroy(ev1));
    CK(cudaFree(tmp_x));
    CK(cudaFree(tmp_lev_dense));
    CK(cudaFree(tmp_lev_mix));
    CK(cudaFree(tmp_y));
    CK(cudaFree(tmp_part));
}

double Engine::weight_count() const {
    double w = 0;
    for (auto& lw : layers_)
        for (const LinRT* p : {&lw.qkv, &lw.o, &lw.gu, &lw.down})
            w += (double)p->n_in * p->n_out;
    w += (double)lm_.n_in * lm_.n_out;
    return w;
}

void Engine::launch_step() {
    if (has_bp31) { launch_step_v31(); return; }
    if (has_bp3) { launch_step_v3(); return; }
    cvl_zero(zws_, zws_floats_, stream_);
    cvl_embed(emb_, dtok_, x_, H_, stream_);
    for (int l = 0; l < L_; l++) {
        LayerW& lw = layers_[l];
        const uint16_t* inln = lw.input_ln;
        const float* dnprev = (l == 0) ? nullptr : layers_[l - 1].down.out;
        do_decide(lw.qkv, x_, dnprev, inln, lam_qkv, lw.qkv.bp ? nullptr : h_);
        do_gemv(lw.qkv, h_, lam_qkv);
        cvl_qk_norm_rope_v(lw.qkv.out, lw.q_norm, lw.k_norm, cost_, sint_, dpos_, NH_,
                           NKV_, HD_, max_pos, cfg.eps, q_rope_, lw.kcache, lw.vcache,
                           stream_);
        cvl_attn_partial(q_rope_, lw.kcache, lw.vcache, dpos_, NH_, NKV_, HD_, max_pos,
                         splits, cfg.attn_scale, am_, al_, aacc_, stream_);
        cvl_attn_combine(am_, al_, aacc_, attn_, NH_, HD_, splits, stream_);
        do_decide(lw.o, attn_, nullptr, nullptr, lam_o, nullptr);
        do_gemv(lw.o, attn_, lam_o);
        do_decide(lw.gu, x_, lw.o.out, lw.post_ln, lam_gu, lw.gu.bp ? nullptr : h_);
        do_gemv(lw.gu, h_, lam_gu);
        cvl_silu_mul(lw.gu.out, act_, F_, stream_);
        do_decide(lw.down, act_, nullptr, nullptr, lam_down, nullptr);
        do_gemv(lw.down, act_, lam_down);
    }
    do_decide(lm_, x_, layers_[L_ - 1].down.out, final_norm_, lam_lm,
              lm_.bp ? nullptr : h_);
    do_gemv(lm_, h_, lam_lm);
    cvl_reduce_max(logits_, V_, pmax_, pidx_, nblk_, stream_);
    cvl_argmax_final(pmax_, pidx_, nblk_, dbest_, mode == "ppl" ? gmax_ : nullptr,
                     stream_);
    if (mode == "ppl") {
        cvl_reduce_sumexp(logits_, V_, gmax_, psum_, nblk_, stream_);
        cvl_nll_final(psum_, nblk_, gmax_, logits_, dtgt_, dnll_, stream_);
        if (ref_topk > 0)
            cvl_ref_metrics(logits_, gmax_, psum_, nblk_, drids_, drlogp_, drlogrest_,
                            ref_topk, dbest_, dkld_pos_, dtop1_pos_, stream_);
    }
    cvl_finalize(dbest_, dtok_, dpos_, dadv_, dout_, max_out_, stream_);
}

void Engine::build_graph() {
    CK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
    launch_step();
    CK(cudaStreamEndCapture(stream_, &graph_));
    CK(cudaGraphInstantiate(&gexec_, graph_, 0));
}

void Engine::rebuild_graph() {
    CK(cudaStreamSynchronize(stream_));
    if (gexec_) { cudaGraphExecDestroy(gexec_); gexec_ = nullptr; }
    if (graph_) { cudaGraphDestroy(graph_); graph_ = nullptr; }
    build_graph();
}

void Engine::set_stream_only(bool s) {
    if (stream_only == s) return;
    stream_only = s;
    rebuild_graph();
}

void Engine::snapshot_rec_levels() {
    if (!has_bp31) return;
    CK(cudaStreamSynchronize(stream_));
    std::vector<LinRT*> ptrs;
    for (auto& lw : layers_) {
        if (lw.qkv.bp31) ptrs.push_back(&lw.qkv);
        if (lw.o.bp31) ptrs.push_back(&lw.o);
        if (lw.gu.bp31) ptrs.push_back(&lw.gu);
        if (lw.down.bp31) ptrs.push_back(&lw.down);
    }
    if (lm_.bp31) ptrs.push_back(&lm_);
    for (LinRT* lin : ptrs) {
        CK(cudaMemcpyAsync(lin->rec_levels, lin->level, (size_t)lin->n_in,
                           cudaMemcpyDeviceToDevice, stream_));
        CK(cudaMemsetAsync(lin->rec_statL, 0, 8, stream_));
        CK(cudaMemsetAsync(lin->rec_hist, 0, 32, stream_));
        cvl_bp31_count_levels(lin->rec_levels, lin->n_in, lin->rec_statL,
                              lin->rec_hist, stream_);
    }
    CK(cudaStreamSynchronize(stream_));
    std::vector<Bp31RecStatItem> items(ptrs.size());
    for (size_t i = 0; i < ptrs.size(); i++) {
        LinRT* lin = ptrs[i];
        items[i].dst_statL = lin->statL;
        items[i].dst_hist = lin->hist;
        CK(cudaMemcpy(&items[i].rec_statL, lin->rec_statL, 8, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(items[i].rec_hist, lin->rec_hist, 32, cudaMemcpyDeviceToHost));
    }
    if (rec_items_d_) { cudaFree(rec_items_d_); rec_items_d_ = nullptr; }
    n_rec_items_ = (int)items.size();
    if (n_rec_items_ > 0) {
        rec_items_d_ = (Bp31RecStatItem*)dev_alloc(sizeof(Bp31RecStatItem) * items.size());
        CK(cudaMemcpy(rec_items_d_, items.data(),
                      sizeof(Bp31RecStatItem) * items.size(), cudaMemcpyHostToDevice));
    }
}

void Engine::replay() { CK(cudaGraphLaunch(gexec_, stream_)); steps++; }
void Engine::launch_decode_only() { launch_step(); steps++; }

void Engine::set_tok(int t) { CK(cudaMemcpyAsync(dtok_, &t, 4, cudaMemcpyHostToDevice, stream_)); }
void Engine::set_pos(int p) { CK(cudaMemcpyAsync(dpos_, &p, 4, cudaMemcpyHostToDevice, stream_)); }
void Engine::set_target(int t) { CK(cudaMemcpyAsync(dtgt_, &t, 4, cudaMemcpyHostToDevice, stream_)); }
void Engine::set_advance(int a) { CK(cudaMemcpyAsync(dadv_, &a, 4, cudaMemcpyHostToDevice, stream_)); }
void Engine::reset_nll() { CK(cudaMemsetAsync(dnll_, 0, 8, stream_)); }

int Engine::get_tok() { int t; CK(cudaMemcpy(&t, dtok_, 4, cudaMemcpyDeviceToHost)); return t; }
int Engine::get_pos() { int t; CK(cudaMemcpy(&t, dpos_, 4, cudaMemcpyDeviceToHost)); return t; }
int Engine::get_best() { int t; CK(cudaMemcpy(&t, dbest_, 4, cudaMemcpyDeviceToHost)); return t; }
double Engine::get_nll() { double t; CK(cudaMemcpy(&t, dnll_, 8, cudaMemcpyDeviceToHost)); return t; }
void Engine::get_logits(std::vector<float>& out) {
    out.resize(V_);
    CK(cudaMemcpy(out.data(), logits_, 4 * V_, cudaMemcpyDeviceToHost));
}
void Engine::get_out_tokens(std::vector<int>& out, int n) {
    out.resize(n);
    CK(cudaMemcpy(out.data(), dout_, 4 * n, cudaMemcpyDeviceToHost));
}

// ---------------------------------------------------------------- ref metrics
void Engine::set_ref_entry(const int* ids, const float* logp, float logrest) {
    CK(cudaMemcpyAsync(drids_, ids, 4 * ref_topk, cudaMemcpyHostToDevice, stream_));
    CK(cudaMemcpyAsync(drlogp_, logp, 4 * ref_topk, cudaMemcpyHostToDevice, stream_));
    CK(cudaMemcpyAsync(drlogrest_, &logrest, 4, cudaMemcpyHostToDevice, stream_));
}

void Engine::get_ref_pos(float& kld, int& top1) {
    CK(cudaMemcpy(&kld, dkld_pos_, 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&top1, dtop1_pos_, 4, cudaMemcpyDeviceToHost));
}

// ---------------------------------------------------------------- reporting
void Engine::reset_stats() {
    auto z = [&](LinRT& lin) {
        if (!lin.bp && !lin.bp3 && !lin.bp31) return;
        CK(cudaMemsetAsync(lin.statL, 0, 8, stream_));
        CK(cudaMemsetAsync(lin.hist, 0, 32, stream_));
    };
    for (auto& lw : layers_) { z(lw.qkv); z(lw.o); z(lw.gu); z(lw.down); }
    z(lm_);
    steps = 0;
}

void Engine::avg_bits_breakdown(double& data_bpw, double& meta_bpw, bool include_lm) const {
    double dbits = 0.0, mbits = 0.0, wts = 0.0;
    auto add = [&](const LinRT& lin) {
        if (lin.bp31) {
            unsigned long long h[4] = {0, 0, 0, 0};
            CK(cudaMemcpy(h, lin.hist, 32, cudaMemcpyDeviceToHost));
            double n_act = (double)(h[1] + h[2] + h[3]);
            dbits += (2.0 * (double)h[1] + 4.0 * (double)h[2] + 6.0 * (double)h[3]) * (double)lin.n_out;
            double mb = (lin.bw31.sb == 1)
                            ? ((16.0 + 8.0 * 16.0) / 512.0)
                            : (16.0 / (double)lin.bw31.G);
            mbits += mb * n_act * (double)lin.n_out;
            wts += (double)steps * (double)lin.n_in * (double)lin.n_out;
        } else if (lin.bp || lin.bp3) {
            double s = 0;
            CK(cudaMemcpy(&s, lin.statL, 8, cudaMemcpyDeviceToHost));
            dbits += 2.0 * s * (double)lin.n_out;
            if (lin.bp) {
                unsigned long long h[4] = {0, 0, 0, 0};
                CK(cudaMemcpy(h, lin.hist, 32, cudaMemcpyDeviceToHost));
                double n_act = (double)(h[1] + h[2] + h[3]);
                mbits += (32.0 / (double)lin.bw.G) * n_act * (double)lin.n_out;
            } else {
                mbits += (16.0 * 8.0 / 512.0) * (double)steps * (double)lin.n_in * (double)lin.n_out;
            }
            wts += (double)steps * (double)lin.n_in * (double)lin.n_out;
        } else if (has_bp31) {
            double w = (double)steps * (double)lin.n_in * (double)lin.n_out;
            if (lin.w.dt == DT_Q8) {
                dbits += 8.0 * w;
                mbits += 0.5 * w;
            } else if (lin.w.dt == DT_BF16) {
                dbits += 16.0 * w;
            } else if (lin.w.dt == DT_Q4G32) {
                dbits += 4.0 * w;
                mbits += 1.0 * w;
            } else if (lin.w.dt == DT_Q4G64) {
                dbits += 4.0 * w;
                mbits += 0.5 * w;
            }
            wts += w;
        }
    };
    for (auto& lw : layers_) { add(lw.qkv); add(lw.o); add(lw.gu); add(lw.down); }
    if (include_lm) add(lm_);
    data_bpw = wts > 0 ? dbits / wts : 0.0;
    meta_bpw = wts > 0 ? mbits / wts : 0.0;
}

double Engine::avg_bits(bool include_lm) const {
    if (has_bp31) {
        double d = 0.0, m = 0.0;
        avg_bits_breakdown(d, m, include_lm);
        return d + m;
    }
    double bits = 0, wts = 0;
    auto add = [&](const LinRT& lin) {
        if (!lin.bp && !lin.bp3) return;
        double s = 0;
        CK(cudaMemcpy(&s, lin.statL, 8, cudaMemcpyDeviceToHost));
        bits += 2.0 * (double)s * lin.n_out;
        wts += (double)steps * lin.n_in * lin.n_out;
    };
    for (auto& lw : layers_) { add(lw.qkv); add(lw.o); add(lw.gu); add(lw.down); }
    if (include_lm) add(lm_);
    return wts > 0 ? bits / wts : 0.0;
}

void Engine::level_hist(long long h[4]) const {
    for (int i = 0; i < 4; i++) h[i] = 0;
    auto add = [&](const LinRT& lin) {
        if (!lin.bp && !lin.bp3 && !lin.bp31) return;
        unsigned long long v[4];
        CK(cudaMemcpy(v, lin.hist, 32, cudaMemcpyDeviceToHost));
        for (int i = 0; i < 4; i++) h[i] += (long long)v[i];
    };
    for (auto& lw : layers_) { add(lw.qkv); add(lw.o); add(lw.gu); add(lw.down); }
    add(lm_);
}

double Engine::bench_gemv(const std::string& name, int reps) {
    const TensorInfo& t = file_.get(name);
    if (t.dtype == DT_BP6V31) {
        const LinRT* ref_lin = nullptr;
        for (int l = 0; l < L_; l++) {
            std::string pre = "l" + std::to_string(l) + ".";
            if (name == pre + "qkv") ref_lin = &layers_[l].qkv;
            else if (name == pre + "o") ref_lin = &layers_[l].o;
            else if (name == pre + "gu") ref_lin = &layers_[l].gu;
            else if (name == pre + "down") ref_lin = &layers_[l].down;
        }
        if (name == "lm") ref_lin = &lm_;
        BPW31 bw = ref_lin ? ref_lin->bw31 : make_bpw31(dev_[name], t, nullptr);
        int ks = ref_lin ? ref_lin->ks31 : ksplit3_for(t.n_out, t.n_in, 84);
        size_t chunks = ((size_t)t.n_out + 511) / 512;
        size_t need = chunks * (size_t)ks * 512;
        float* tmp_part = nullptr;
        float* part = partial_;
        if (!part || partial_floats_ < need) {
            tmp_part = (float*)dev_alloc(4 * need);
            part = tmp_part;
        }
        float* xhat = (float*)dev_alloc(4 * (size_t)t.n_in);
        uint8_t* level = (uint8_t*)dev_alloc((size_t)t.n_in);
        float* out = (float*)dev_alloc(4 * (size_t)t.n_out);
        {
            std::vector<float> hx(t.n_in, 1.f);
            std::vector<uint8_t> hl(t.n_in, 3);
            CK(cudaMemcpy(xhat, hx.data(), 4 * (size_t)t.n_in, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(level, hl.data(), (size_t)t.n_in, cudaMemcpyHostToDevice));
        }
        for (int i = 0; i < 5; i++) {
            cvl_bp31_gemv(bw, xhat, level, part, ks, 0, stream_);
            cvl_bp31_reduce(bw, part, out, ks, false, 0, stream_);
        }
        cudaEvent_t a, b;
        cudaEventCreate(&a); cudaEventCreate(&b);
        cudaEventRecord(a, stream_);
        for (int i = 0; i < reps; i++) {
            cvl_bp31_gemv(bw, xhat, level, part, ks, 0, stream_);
            cvl_bp31_reduce(bw, part, out, ks, false, 0, stream_);
        }
        cudaEventRecord(b, stream_);
        cudaEventSynchronize(b);
        float ms = 0;
        cudaEventElapsedTime(&ms, a, b);
        cudaEventDestroy(a); cudaEventDestroy(b);
        cudaFree(xhat); cudaFree(level); cudaFree(out);
        if (tmp_part) cudaFree(tmp_part);
        return ms / reps;
    }
    if (t.dtype == DT_Q8) {
        LinearW w = (name == "lm") ? lm_.w : make_linear(dev_[name], t);
        int ks = (name == "lm" && has_bp31) ? q8_lm_ks_ : 8;
        if (const char* e = getenv("CVL_KSPLIT")) { int v = atoi(e); if (v > 0) ks = v; }
        if (ks > w.n_in / 4) ks = w.n_in / 4;
        if (ks < 1) ks = 1;
        size_t need = (size_t)w.n_out * (size_t)ks;
        float* tmp_part = nullptr;
        float* part = partial_;
        if (!part || partial_floats_ < need) {
            tmp_part = (float*)dev_alloc(4 * need);
            part = tmp_part;
        }
        float* src = (float*)dev_alloc(4 * (size_t)w.n_in);
        float* out = (float*)dev_alloc(4 * (size_t)w.n_out);
        for (int i = 0; i < 5; i++) cvl_q8_gemv_det(w, src, part, out, ks, 0, stream_);
        cudaEvent_t a, b;
        cudaEventCreate(&a); cudaEventCreate(&b);
        cudaEventRecord(a, stream_);
        for (int i = 0; i < reps; i++) {
            cvl_q8_gemv_det(w, src, part, out, ks, 0, stream_);
        }
        cudaEventRecord(b, stream_);
        cudaEventSynchronize(b);
        float ms = 0;
        cudaEventElapsedTime(&ms, a, b);
        cudaEventDestroy(a); cudaEventDestroy(b);
        cudaFree(src); cudaFree(out);
        if (tmp_part) cudaFree(tmp_part);
        return ms / reps;
    }
    LinRT lin;
    if (t.dtype == DT_BP6) {
        lin.bp = true;
        lin.bw = make_bpw(dev_[name], t);
        lin.n_in = t.n_in; lin.n_out = t.n_out;
        lin.idx = (int*)dev_alloc(4 * t.n_in);
        lin.val = (float*)dev_alloc(4 * t.n_in);
        lin.lev = (int*)dev_alloc(4 * t.n_in);
        {
            int* hl = (int*)malloc(4 * t.n_in);
            for (int i = 0; i < t.n_in; i++) hl[i] = 3;
            CK(cudaMemcpy(lin.lev, hl, 4 * t.n_in, cudaMemcpyHostToDevice));
            free(hl);
        }
        lin.out = (float*)dev_alloc(4 * t.n_out);
        int* hc = (int*)malloc(4 * t.n_in);
        float* hv = (float*)malloc(4 * t.n_in);
        for (int i = 0; i < t.n_in; i++) { hc[i] = i; hv[i] = 1.f; }
        CK(cudaMemcpy(lin.idx, hc, 4 * t.n_in, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(lin.val, hv, 4 * t.n_in, cudaMemcpyHostToDevice));

        lin.cnt = (int*)dev_alloc(4);
        int c = t.n_in;
        CK(cudaMemcpy(lin.cnt, &c, 4, cudaMemcpyHostToDevice));
        free(hc); free(hv);
    } else {
        lin.w = (name == "lm") ? lm_.w : make_linear(dev_[name], t);
        lin.n_in = t.n_in; lin.n_out = t.n_out;
        lin.out = (float*)dev_alloc(4 * t.n_out);
    }
    float* src = lin.bp ? nullptr : (float*)dev_alloc(4 * lin.n_in);
    for (int i = 0; i < 5; i++) do_gemv(lin, src, 0.f);
    cudaEvent_t a, b;
    cudaEventCreate(&a); cudaEventCreate(&b);
    cudaEventRecord(a, stream_);
    for (int i = 0; i < reps; i++) {
        CK(cudaMemsetAsync(lin.out, 0, 4 * lin.n_out, stream_));
        do_gemv(lin, src, 0.f);
    }
    cudaEventRecord(b, stream_);
    cudaEventSynchronize(b);
    float ms = 0;
    cudaEventElapsedTime(&ms, a, b);
    return ms / reps;
}
