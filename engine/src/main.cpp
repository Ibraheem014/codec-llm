// main.cpp - cvllm CLI: bench / ppl / gen / gemvbench / logits
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include "engine.h"

static std::vector<int> read_i32(const std::string& p) {
    FILE* f = fopen(p.c_str(), "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", p.c_str()); exit(1); }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    std::vector<int> v(n / 4);
    if (fread(v.data(), 4, v.size(), f) != v.size()) { fprintf(stderr, "short read\n"); exit(1); }
    fclose(f);
    return v;
}
static void write_bytes(const std::string& p, const void* d, size_t n) {
    FILE* f = fopen(p.c_str(), "wb");
    if (!f) { fprintf(stderr, "cannot write %s\n", p.c_str()); exit(1); }
    fwrite(d, 1, n, f);
    fclose(f);
}
static const char* argval(int argc, char** argv, const char* k, const char* def = nullptr) {
    for (int i = 2; i + 1 < argc; i++)
        if (!strcmp(argv[i], k)) return argv[i + 1];
    return def;
}
static int argint(int argc, char** argv, const char* k, int def) {
    const char* v = argval(argc, argv, k, nullptr);
    return v ? atoi(v) : def;
}
static float argfloat(int argc, char** argv, const char* k, float def) {
    const char* v = argval(argc, argv, k, nullptr);
    return v ? (float)atof(v) : def;
}
static bool has_flag(int argc, char** argv, const char* k) {
    for (int i = 2; i < argc; i++)
        if (!strcmp(argv[i], k)) return true;
    return false;
}

// ---------------------------------------------------------------- .cvref reader
struct CVRef {
    int n_windows = 0, ctx = 0, topk = 0, vocab = 0;
    std::vector<int> tokens;
    std::vector<int> ids;
    std::vector<float> logp;
    std::vector<float> logrest;
    bool load(const std::string& p) {
        FILE* f = fopen(p.c_str(), "rb");
        if (!f) { fprintf(stderr, "cannot open %s\n", p.c_str()); return false; }
        char magic[8];
        if (fread(magic, 1, 8, f) != 8 || memcmp(magic, "CVREF1\0\0", 8) != 0) {
            fprintf(stderr, "%s: bad CVREF magic\n", p.c_str());
            fclose(f);
            return false;
        }
        int hdr[4];
        if (fread(hdr, 4, 4, f) != 4) { fclose(f); return false; }
        n_windows = hdr[0]; ctx = hdr[1]; topk = hdr[2]; vocab = hdr[3];
        tokens.resize((size_t)n_windows * ctx);
        if (fread(tokens.data(), 4, tokens.size(), f) != tokens.size()) { fclose(f); return false; }
        size_t npos = (size_t)n_windows * (ctx - 1);
        ids.resize(npos * topk);
        logp.resize(npos * topk);
        logrest.resize(npos);
        for (size_t i = 0; i < npos; i++) {
            if (fread(&ids[i * topk], 4, topk, f) != (size_t)topk) { fclose(f); return false; }
            if (fread(&logp[i * topk], 4, topk, f) != (size_t)topk) { fclose(f); return false; }
            if (fread(&logrest[i], 4, 1, f) != 1) { fclose(f); return false; }
        }
        fclose(f);
        return true;
    }
};

static void report_stats(Engine& eng) {
    long long h[4];
    eng.level_hist(h);
    double tot = (double)(h[0] + h[1] + h[2] + h[3]);
    printf("avg_bits=%.4f (body %.4f)  hist L0/L1/L2/L3 = %lld/%lld/%lld/%lld",
           eng.avg_bits(true), eng.avg_bits(false), h[0], h[1], h[2], h[3]);
    if (tot > 0)
        printf(" (%.1f%%/%.1f%%/%.1f%%/%.1f%%)", 100.0 * h[0] / tot, 100.0 * h[1] / tot,
               100.0 * h[2] / tot, 100.0 * h[3] / tot);
    if (eng.has_bp31) {
        double db = 0, mb = 0, dbb = 0, mbb = 0;
        eng.avg_bits_breakdown(db, mb, true);
        eng.avg_bits_breakdown(dbb, mbb, false);
        printf("  [data %.4f + meta %.4f; body %.4f + %.4f]", db, mb, dbb, mbb);
    }
    printf("\n");
}

static void apply_lambdas(Engine& eng, int argc, char** argv) {
    float lam = argfloat(argc, argv, "--lambda", 0.f);
    eng.lam_qkv = argfloat(argc, argv, "--lambda-qkv", lam);
    eng.lam_o = argfloat(argc, argv, "--lambda-o", lam);
    eng.lam_gu = argfloat(argc, argv, "--lambda-gu", lam);
    eng.lam_down = argfloat(argc, argv, "--lambda-down", lam);
    eng.lam_lm = argfloat(argc, argv, "--lambda-lm", lam);
}

int main(int argc, char** argv) {
    if (argc < 2) {
        printf("usage: cvllm <bench|ppl|gen|gemvbench|logits> --model F.cvl ...\n");
        return 1;
    }
    setvbuf(stdout, nullptr, _IONBF, 0);
    std::string cmd = argv[1];
    const char* model = argval(argc, argv, "--model");
    if (!model) { fprintf(stderr, "need --model\n"); return 1; }
    bool use_list = has_flag(argc, argv, "--list");
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);

    if (cmd == "bench") {
        int plen = argint(argc, argv, "--prompt-len", 16);
        int gen = argint(argc, argv, "--gen", 256);
        int warm = argint(argc, argv, "--warmup", 8);
        Engine eng;
        apply_lambdas(eng, argc, argv);
        eng.init(model, plen + gen + warm + 8, use_list, "dec");
        std::vector<int> prompt(plen);
        for (int i = 0; i < plen; i++) prompt[i] = (i * 131 + 7) % eng.cfg.vocab;
        eng.set_advance(1);
        for (int i = 0; i < plen; i++) { eng.set_tok(prompt[i]); eng.set_pos(i); eng.replay(); }
        for (int i = 0; i < warm; i++) eng.replay();
        eng.reset_stats();
        cudaDeviceSynchronize();
        cudaEventRecord(ev0, 0);
        for (int i = 0; i < gen; i++) eng.replay();
        cudaEventRecord(ev1, 0);
        cudaEventSynchronize(ev1);
        float ms = 0;
        cudaEventElapsedTime(&ms, ev0, ev1);
        double tps = gen / (ms / 1000.0);
        double eb = (eng.has_bp || eng.has_bp3 || eng.has_bp31)
                        ? eng.avg_bits(true) / 8.0 * eng.weight_count() / 1e9
                        : eng.linear_bytes() / 1e9;
        double gbps = eb * (double)gen * 1000.0 / ms;
        printf("bench: %.2f tok/s  %.3f ms/token  %.3f GB/token  %.1f GB/s eff  (fmt %s lm %s, stream=%d)\n",
               tps, ms / gen, eb, gbps, eng.fmt.c_str(), eng.lm_fmt.c_str(),
               (int)eng.stream_only);
        report_stats(eng);
        return 0;
    }

    if (cmd == "bwbench") {
        int plen = argint(argc, argv, "--prompt-len", 16);
        int gen = argint(argc, argv, "--gen", 64);
        Engine eng;
        apply_lambdas(eng, argc, argv);
        eng.init(model, plen + gen + 16, use_list, "dec");
        std::vector<int> prompt(plen);
        for (int i = 0; i < plen; i++) prompt[i] = (i * 131 + 7) % eng.cfg.vocab;
        eng.set_advance(1);
        for (int i = 0; i < plen; i++) { eng.set_tok(prompt[i]); eng.set_pos(i); eng.replay(); }
        for (int i = 0; i < 8; i++) eng.replay();
        if (eng.has_bp31) eng.snapshot_rec_levels();
        eng.set_stream_only(true);
        eng.reset_stats();
        cudaDeviceSynchronize();
        cudaEventRecord(ev0, 0);
        for (int i = 0; i < gen; i++) eng.replay();
        cudaEventRecord(ev1, 0);
        cudaEventSynchronize(ev1);
        float ms = 0;
        cudaEventElapsedTime(&ms, ev0, ev1);
        double eb = (eng.has_bp || eng.has_bp3 || eng.has_bp31)
                        ? eng.avg_bits(true) / 8.0 * eng.weight_count() / 1e9
                        : eng.linear_bytes() / 1e9;
        printf("bwbench: %.3f ms/step  %.3f GB/token  %.1f GB/s ceiling (stream-only GEMV)\n",
               ms / gen, eb, eb * (double)gen * 1000.0 / ms);
        report_stats(eng);
        return 0;
    }

    if (cmd == "ppl") {
        const char* tf = argval(argc, argv, "--tokens");
        int ctx = argint(argc, argv, "--ctx", 1024);
        int chunks = argint(argc, argv, "--chunks", 8);
        const char* rf = argval(argc, argv, "--ref");
        if (!tf) { fprintf(stderr, "need --tokens\n"); return 1; }
        std::vector<int> toks = read_i32(tf);
        CVRef ref;
        bool with_ref = false;
        if (rf) {
            if (!ref.load(rf)) return 1;
            with_ref = true;
            if (ref.ctx != ctx || ref.n_windows != chunks) {
                fprintf(stderr, "ref: %d windows x %d ctx (topk %d) does not match --ctx %d --chunks %d\n",
                        ref.n_windows, ref.ctx, ref.topk, ctx, chunks);
                return 1;
            }
            printf("ref: %d windows x %d ctx, topk %d, vocab %d\n", ref.n_windows,
                   ref.ctx, ref.topk, ref.vocab);
        }
        Engine eng;
        apply_lambdas(eng, argc, argv);
        if (with_ref) eng.enable_ref(ref.topk);
        eng.init(model, ctx, use_list, "ppl");
        eng.set_advance(0);
        eng.reset_nll();
        double full_sum = 0, half_sum = 0, kld_all = 0, kld_half = 0;
        long long full_n = 0, half_n = 0, top1_all = 0, top1_half = 0, kld_n = 0, kld_nh = 0;
        int half_start = ctx / 2;
        for (int c = 0; c < chunks; c++) {
            long base = (long)c * ctx;
            if (base + ctx > (long)toks.size()) break;
            for (int t = 1; t < ctx; t++) {
                eng.set_tok(toks[base + t - 1]);
                eng.set_pos(t - 1);
                eng.set_target(toks[base + t]);
                if (with_ref) {
                    size_t e = (size_t)c * (ctx - 1) + (t - 1);
                    eng.set_ref_entry(&ref.ids[e * ref.topk], &ref.logp[e * ref.topk],
                                      ref.logrest[e]);
                }
                eng.reset_nll();
                eng.replay();
                double nll = eng.get_nll();
                full_sum += nll; full_n++;
                bool h = (t >= half_start);
                if (h) { half_sum += nll; half_n++; }
                if (with_ref) {
                    float kl; int t1;
                    eng.get_ref_pos(kl, t1);
                    kld_all += kl; kld_n++;
                    top1_all += t1;
                    if (h) { kld_half += kl; kld_nh++; top1_half += t1; }
                }
            }
        }
        double ppl_full = std::exp(full_sum / full_n);
        double ppl_half = half_n ? std::exp(half_sum / half_n) : 0;
        printf("ppl: full-window %.4f (n=%lld)   second-half %.4f (n=%lld)   ctx=%d chunks=%d fmt=%s lm=%s",
               ppl_full, full_n, ppl_half, half_n, ctx, chunks, eng.fmt.c_str(),
               eng.lm_fmt.c_str());
        printf("\n");
        if (eng.has_bp || eng.has_bp3 || eng.has_bp31) report_stats(eng);
        if (with_ref && kld_n > 0) {
            printf("ref: kld(all)=%.6f top1(all)=%.4f kld(half)=%.6f top1(half)=%.4f  (n=%lld/%lld)\n",
                   kld_all / kld_n, (double)top1_all / kld_n, kld_half / kld_nh,
                   (double)top1_half / kld_nh, kld_n, kld_nh);
        }
        return 0;
    }

    if (cmd == "gen") {
        const char* in = argval(argc, argv, "--in");
        const char* out = argval(argc, argv, "--out");
        int n = argint(argc, argv, "--n", 128);
        if (!in || !out) { fprintf(stderr, "need --in --out\n"); return 1; }
        std::vector<int> prompt = read_i32(in);
        Engine eng;
        apply_lambdas(eng, argc, argv);
        eng.init(model, (int)prompt.size() + n + 8, use_list, "dec");
        eng.set_advance(1);
        for (size_t i = 0; i < prompt.size(); i++) {
            eng.set_tok(prompt[i]); eng.set_pos((int)i); eng.replay();
        }
        for (int i = 0; i < n; i++) eng.replay();
        std::vector<int> outs;
        eng.get_out_tokens(outs, (int)prompt.size() + n);
        std::vector<int> g(outs.begin() + prompt.size(), outs.end());
        write_bytes(out, g.data(), g.size() * 4);
        printf("gen: wrote %zu tokens to %s\n", g.size(), out);
        if (eng.has_bp || eng.has_bp3 || eng.has_bp31) report_stats(eng);
        return 0;
    }

    if (cmd == "gemvbench") {
        int reps = argint(argc, argv, "--reps", 50);
        Engine eng;
        apply_lambdas(eng, argc, argv);
        eng.init(model, 64, use_list, "dec");
        int L = eng.layers();
        const char* shapes[] = {"qkv", "o", "gu", "down"};
        double tot_ms = 0;
        size_t tot_bytes = 0;
        for (int i = 0; i < 4; i++) {
            double ms = 0;
            size_t bytes = 0;
            for (int l = 0; l < L; l++) {
                std::string nm = "l" + std::to_string(l) + "." + shapes[i];
                ms += eng.bench_gemv(nm, reps);
                bytes += eng.tensor_bytes(nm);
            }
            printf("gemvbench: %-6s x%-3d  %.3f ms  %.3f MB  %.1f GB/s\n", shapes[i], L,
                   ms, bytes / 1e6, bytes / (ms * 1e6));
            tot_ms += ms; tot_bytes += bytes;
        }
        {
            double ms = eng.bench_gemv("lm", reps);
            size_t bytes = eng.tensor_bytes("lm");
            printf("gemvbench: %-6s      %.3f ms  %.3f MB  %.1f GB/s\n", "lm", ms,
                   bytes / 1e6, bytes / (ms * 1e6));
            tot_ms += ms; tot_bytes += bytes;
        }
        printf("gemvbench: TOTAL per-token %.3f ms  %.3f GB  %.1f GB/s  (est %.1f tok/s)\n",
               tot_ms, tot_bytes / 1e9, tot_bytes / (tot_ms * 1e6), 1000.0 / tot_ms);
        return 0;
    }

    if (cmd == "logits") {
        const char* tf = argval(argc, argv, "--tokens");
        const char* out = argval(argc, argv, "--out");
        int gen = argint(argc, argv, "--gen", 32);
        if (!tf || !out) { fprintf(stderr, "need --tokens --out\n"); return 1; }
        std::vector<int> prompt = read_i32(tf);
        Engine eng;
        apply_lambdas(eng, argc, argv);
        eng.init(model, (int)prompt.size() + gen + 8, use_list, "dec");
        int V = eng.cfg.vocab;
        int P = (int)prompt.size();
        eng.set_advance(0);
        std::vector<float> logits((size_t)P * V);
        for (int i = 0; i < P; i++) {
            eng.set_tok(prompt[i]);
            eng.set_pos(i);
            eng.replay();
            std::vector<float> lg;
            eng.get_logits(lg);
            memcpy(&logits[(size_t)i * V], lg.data(), 4 * V);
        }
        int best = eng.get_best();
        eng.set_advance(1);
        eng.set_tok(best);
        eng.set_pos(P);
        for (int i = 0; i < gen; i++) eng.replay();
        std::vector<int> outs;
        eng.get_out_tokens(outs, P + gen);
        std::vector<int> g(outs.begin() + P, outs.end());
        std::vector<char> blob(8 + 4 * (size_t)P * V + 4 + 4 * g.size());
        char* p = blob.data();
        memcpy(p, &P, 4); p += 4;
        memcpy(p, &V, 4); p += 4;
        memcpy(p, logits.data(), 4 * (size_t)P * V); p += 4 * (size_t)P * V;
        int G = (int)g.size();
        memcpy(p, &G, 4); p += 4;
        memcpy(p, g.data(), 4 * g.size());
        write_bytes(out, blob.data(), blob.size());
        printf("logits: wrote %d x %d logits + %d gen tokens to %s\n", P, V, G, out);
        return 0;
    }

    fprintf(stderr, "unknown command %s\n", cmd.c_str());
    return 1;
}
