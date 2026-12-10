// Black-box acceptance tests for codec_moe_cuda (M2).
//
// Tests against the frozen C ABI in ggml/include/codec_moe_cuda.h and the
// .cmoe v1 binary format & quantizer defined by tools/convert_cmoe.py:
//   1. Lifecycle: codec_moe_init / is_active / has_layer / set_lambda / free
//   2. Output parity at lambda=0 vs independent fp32 dequantized reference:
//      - inkling2_loop (SiTU beta=4.0, lb=25.0, rot="rht", SB=512 multi-SB)
//      - qwen4exp (SwiGLU, rot="had")
//      - n_tokens == 1 decode AND n_tokens > 1 batched prefill (with non-contiguous ids_stride_elems & sub-chunking)
//   3. Output-space RDO at lambda > 0:
//      - High-gate expert + high-activation channel gets L >= 2
//      - Low-gate tail expert + small activation channel drops to L = 0 or L = 1
//      - Verifies level_hist[4] and pcie_bytes_transferred < pcie_bytes_unpruned_6b
//   4. Plane-1 hot VRAM cache & inkling2_loop 3-pass amplification:
//      - Verifies cache_hits > 0 and loop_cache_hits[1..2] > loop_cache_hits[0]

#include "codec_moe_cuda.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

#define CHECK_CUDA(expr)                                                                 \
    do {                                                                                 \
        cudaError_t err__ = (expr);                                                      \
        if (err__ != cudaSuccess) {                                                      \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n",                         \
                         #expr, __FILE__, __LINE__, cudaGetErrorString(err__));          \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

#define CHECK_TRUE(cond, msg)                                                            \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "ASSERTION FAILED at %s:%d: %s\n",                      \
                         __FILE__, __LINE__, (msg));                                     \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

// Exact IEEE-754 fp32 constants for E-NF6 (from engine/convert.py / tools/convert_cmoe.py)
static const uint32_t ENF6_C2_U32[4] = {
    0xBFBFC49Eu, 0xBEE4C63Cu, 0x3EE4C63Cu, 0x3FBFC49Eu
};
static const uint32_t ENF6_C4_U32[16] = {
    0xC02B68F2u, 0xBFFC54C4u, 0xBFBEC800u, 0xBF8FBAB4u,
    0xBF51F4CAu, 0xBF0F1337u, 0xBEA65ABEu, 0xBDDA4A76u,
    0x3DDA4A76u, 0x3EA65ABEu, 0x3F0F1337u, 0x3F51F4CAu,
    0x3F8FBAB4u, 0x3FBEC800u, 0x3FFC54C4u, 0x402B68F2u
};
static const uint32_t ENF6_C6_U32[64] = {
    0xC0642FF9u, 0xC04294BFu, 0xC02CF6F4u, 0xC01C8F9Bu, 0xC00F7D88u, 0xC0049188u, 0xBFF5ECF0u, 0xBFE4BC73u,
    0xBFD4F03Eu, 0xBFC64D47u, 0xBFB8D478u, 0xBFAC5AA8u, 0xBFA079EAu, 0xBF95227Eu, 0xBF8A7FBFu, 0xBF807C67u,
    0xBF6D8B31u, 0xBF5AA3BDu, 0xBF48AF43u, 0xBF379A2Cu, 0xBF26E562u, 0xBF168466u, 0xBF06CE04u, 0xBEEF595Au,
    0xBED1870Eu, 0xBEB41028u, 0xBE97693Cu, 0xBE76CE38u, 0xBE3F46F4u, 0xBE0806B9u, 0xBDA2C71Au, 0xBCD8D521u,
    0x3CD8D521u, 0x3DA2C71Au, 0x3E0806B9u, 0x3E3F46F4u, 0x3E76CE38u, 0x3E97693Cu, 0x3EB41028u, 0x3ED1870Eu,
    0x3EEF595Au, 0x3F06CE04u, 0x3F168466u, 0x3F26E562u, 0x3F379A2Cu, 0x3F48AF43u, 0x3F5AA3BDu, 0x3F6D8B31u,
    0x3F807C67u, 0x3F8A7FBFu, 0x3F95227Eu, 0x3FA079EAu, 0x3FAC5AA8u, 0x3FB8D478u, 0x3FC64D47u, 0x3FD4F03Eu,
    0x3FE4BC73u, 0x3FF5ECF0u, 0x40049188u, 0x400F7D88u, 0x401C8F9Bu, 0x402CF6F4u, 0x404294BFu, 0x40642FF9u
};

static inline float u32_to_f32(uint32_t u) {
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static void get_enf6_tables(float C2[4], float C4[16], float C6[64], float TB[63]) {
    static const uint32_t tb_u32[63] = {
        0xC05358E7u, 0xC037BBD0u, 0xC024B8B5u, 0xC015D00Bu, 0xC009FC79u, 0xBFFF70E3u, 0xBFED3D23u, 0xBFDCDB1Fu,
        0xBFCD8731u, 0xBFBF794Du, 0xBFB28080u, 0xBFA675C5u, 0xBF9AB897u, 0xBF8FBC03u, 0xBF856A74u, 0xBF775F0Fu,
        0xBF63F220u, 0xBF51862Au, 0xBF40034Fu, 0xBF2F5220u, 0xBF1E9770u, 0xBF0E8DB1u, 0xBEFE45A4u, 0xBEE08A05u,
        0xBEC2A453u, 0xBEA59B4Bu, 0xBE894AB2u, 0xBE5B240Fu, 0xBE237F8Bu, 0xBDD93B23u, 0xBD58CD38u, 0x00000000u,
        0x3D58CD38u, 0x3DD93B23u, 0x3E237F8Bu, 0x3E5B240Fu, 0x3E894AB2u, 0x3EA59B4Bu, 0x3EC2A453u, 0x3EE08A05u,
        0x3EFE45A4u, 0x3F0E8DB1u, 0x3F1E9770u, 0x3F2F5220u, 0x3F40034Fu, 0x3F51862Au, 0x3F63F220u, 0x3F775F0Fu,
        0x3F856A74u, 0x3F8FBC03u, 0x3F9AB897u, 0x3FA675C5u, 0x3FB28080u, 0x3FBF794Du, 0x3FCD8731u, 0x3FDCDB1Fu,
        0x3FED3D23u, 0x3FFF70E3u, 0x4009FC79u, 0x4015D00Bu, 0x4024B8B5u, 0x4037BBD0u, 0x405358E7u
    };
    for (int i = 0; i < 4; ++i) C2[i] = u32_to_f32(ENF6_C2_U32[i]);
    for (int i = 0; i < 16; ++i) C4[i] = u32_to_f32(ENF6_C4_U32[i]);
    for (int i = 0; i < 64; ++i) C6[i] = u32_to_f32(ENF6_C6_U32[i]);
    for (int i = 0; i < 63; ++i) TB[i] = u32_to_f32(tb_u32[i]);
}

// IEEE-754 fp32 <-> fp16 round-to-nearest-even
static uint16_t f32_to_f16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        uint32_t shift = static_cast<uint32_t>(14 - exp);
        uint32_t half_m = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t half_way = 1u << (shift - 1u);
        if (rem > half_way || (rem == half_way && (half_m & 1u))) half_m++;
        return static_cast<uint16_t>(sign | half_m);
    } else if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    uint32_t half_m = mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half_m & 1u))) {
        half_m++;
        if (half_m == 0x400u) {
            half_m = 0;
            exp++;
            if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (half_m & 0x3FFu));
}

static float f16_to_f32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            exp = 1;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x3FFu;
            out = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    return u32_to_f32(out);
}

static void fwht32(float v[32]) {
    for (int h = 1; h < 32; h *= 2) {
        for (int i = 0; i < 32; i += 2 * h) {
            for (int j = 0; j < h; ++j) {
                float a = v[i + j];
                float b = v[i + j + h];
                v[i + j] = a + b;
                v[i + j + h] = a - b;
            }
        }
    }
    const float inv_sqrt32 = 0.17677669529663689f;
    for (int i = 0; i < 32; ++i) v[i] *= inv_sqrt32;
}

struct XorShift32 {
    uint32_t state;
    explicit XorShift32(uint32_t seed) : state(seed ? seed : 1u) {}
    uint32_t next_u32() {
        uint32_t x = state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        state = x;
        return x;
    }
    float next_uniform(float lo, float hi) {
        return lo + (hi - lo) * (static_cast<float>(next_u32() & 0xFFFFFFu) / 16777216.0f);
    }
    float next_normal(float sigma) {
        float u1 = std::max(1e-6f, next_uniform(0.0f, 1.0f));
        float u2 = next_uniform(0.0f, 1.0f);
        return sigma * std::sqrt(-2.0f * std::log(u1)) * std::cos(6.28318530718f * u2);
    }
};

struct QuantizedMatrix {
    int n_expert;
    int n_in;
    int n_out;
    int n_groups;
    int n_sb;
    int col_plane_bytes;
    std::vector<uint8_t> plane0;
    std::vector<uint8_t> plane1;
    std::vector<uint8_t> plane2;
    std::vector<uint8_t> sub_scales;
    std::vector<uint16_t> sup_scales;
    std::vector<float> rd;
    // Exact dequantized L=3 matrix in output space: [n_expert][n_out][n_in]
    std::vector<float> w_ref_l3;
};

static QuantizedMatrix build_quantized_matrix(
    int n_expert, int n_in, int n_out,
    const std::string & rot, const int rht_signs[32],
    XorShift32 & rng, float weight_std) {
    float C2[4], C4[16], C6[64], TB[63];
    get_enf6_tables(C2, C4, C6, TB);

    QuantizedMatrix m;
    m.n_expert = n_expert;
    m.n_in = n_in;
    m.n_out = n_out;
    m.n_groups = n_out / 32;
    m.n_sb = (n_out + 511) / 512;
    m.col_plane_bytes = n_out / 4;

    const size_t plane_bytes = static_cast<size_t>(n_expert) * n_in * m.col_plane_bytes;
    m.plane0.assign(plane_bytes, 0);
    m.plane1.assign(plane_bytes, 0);
    m.plane2.assign(plane_bytes, 0);
    m.sub_scales.assign(static_cast<size_t>(n_expert) * n_in * m.n_groups, 0);
    m.sup_scales.assign(static_cast<size_t>(n_expert) * n_in * m.n_sb, 0);
    m.rd.assign(static_cast<size_t>(n_expert) * 4 * n_in, 0.0f);
    m.w_ref_l3.assign(static_cast<size_t>(n_expert) * n_out * n_in, 0.0f);

    std::vector<float> w_rot(n_out);
    std::vector<float> sc_cont(m.n_groups);
    std::vector<float> sc_q(m.n_groups);
    std::vector<uint8_t> q_col(n_out);

    for (int e = 0; e < n_expert; ++e) {
        for (int i = 0; i < n_in; ++i) {
            // Generate random W[:, i] and transform into W_rot
            for (int g = 0; g < m.n_groups; ++g) {
                float grp[32];
                float sum2 = 0.0f;
                for (int r = 0; r < 32; ++r) {
                    float val = rng.next_normal(weight_std);
                    if (rot == "rht") val *= static_cast<float>(rht_signs[r]);
                    grp[r] = val;
                }
                if (rot == "had" || rot == "rht") {
                    fwht32(grp);
                }
                for (int r = 0; r < 32; ++r) {
                    w_rot[g * 32 + r] = grp[r];
                    sum2 += grp[r] * grp[r];
                }
                float std_g = std::max(1e-6f, std::sqrt(sum2 / 32.0f));
                // 3 LSQ steps
                float sc = std_g;
                for (int it = 0; it < 3; ++it) {
                    float num = 0.0f, den = 0.0f;
                    for (int r = 0; r < 32; ++r) {
                        float v = grp[r] / sc;
                        int q = static_cast<int>(std::lower_bound(TB, TB + 63, v) - TB);
                        float c = C6[q];
                        num += grp[r] * c;
                        den += c * c;
                    }
                    sc = std::max(1e-6f, num / std::max(1e-12f, den));
                }
                sc_cont[g] = sc;
            }

            // Super-block scale quantization (SB=512 = 16 groups)
            for (int sb = 0; sb < m.n_sb; ++sb) {
                int g0 = sb * 16;
                int g1 = std::min(m.n_groups, g0 + 16);
                float smax = 1e-6f;
                for (int g = g0; g < g1; ++g) smax = std::max(smax, sc_cont[g]);
                uint16_t smax_h = f32_to_f16(smax);
                float smax_q = std::max(1e-6f, f16_to_f32(smax_h));
                m.sup_scales[(static_cast<size_t>(e) * n_in + i) * m.n_sb + sb] = smax_h;
                for (int g = g0; g < g1; ++g) {
                    int u = static_cast<int>(std::llround(sc_cont[g] / smax_q * 255.0f));
                    u = std::max(1, std::min(255, u));
                    m.sub_scales[(static_cast<size_t>(e) * n_in + i) * m.n_groups + g] = static_cast<uint8_t>(u);
                    sc_q[g] = smax_q * (static_cast<float>(u) / 255.0f);
                }
            }

            // Quantize with final quantized scales + compute RD + reconstruct exact L=3 reference
            double rd0 = 0.0, rd1 = 0.0, rd2 = 0.0, rd3 = 0.0;
            for (int g = 0; g < m.n_groups; ++g) {
                float grp_rec[32];
                for (int r = 0; r < 32; ++r) {
                    int o = g * 32 + r;
                    float wv = w_rot[o];
                    float v = wv / sc_q[g];
                    uint8_t q = static_cast<uint8_t>(std::lower_bound(TB, TB + 63, v) - TB);
                    q_col[o] = q;

                    float r1 = sc_q[g] * C2[q >> 4];
                    float r2 = sc_q[g] * C4[q >> 2];
                    float r3 = sc_q[g] * C6[q];
                    grp_rec[r] = r3;

                    rd0 += static_cast<double>(wv) * wv;
                    rd1 += static_cast<double>(wv - r1) * (wv - r1);
                    rd2 += static_cast<double>(wv - r2) * (wv - r2);
                    rd3 += static_cast<double>(wv - r3) * (wv - r3);
                }
                if (rot == "had" || rot == "rht") {
                    fwht32(grp_rec);
                }
                for (int r = 0; r < 32; ++r) {
                    float val = grp_rec[r];
                    if (rot == "rht") val *= static_cast<float>(rht_signs[r]);
                    int o = g * 32 + r;
                    m.w_ref_l3[(static_cast<size_t>(e) * n_out + o) * n_in + i] = val;
                }
            }

            size_t rd_base = static_cast<size_t>(e) * 4 * n_in + i;
            m.rd[rd_base + 0 * n_in] = static_cast<float>(rd0);
            m.rd[rd_base + 1 * n_in] = static_cast<float>(rd1);
            m.rd[rd_base + 2 * n_in] = static_cast<float>(rd2);
            m.rd[rd_base + 3 * n_in] = static_cast<float>(rd3);

            // Pack 4 outputs/byte into plane0, plane1, plane2
            size_t p_off = (static_cast<size_t>(e) * n_in + i) * m.col_plane_bytes;
            for (int b = 0; b < m.col_plane_bytes; ++b) {
                uint8_t q0 = q_col[4 * b + 0];
                uint8_t q1 = q_col[4 * b + 1];
                uint8_t q2 = q_col[4 * b + 2];
                uint8_t q3 = q_col[4 * b + 3];
                m.plane0[p_off + b] = static_cast<uint8_t>(((q0 >> 4) & 3) | (((q1 >> 4) & 3) << 2) | (((q2 >> 4) & 3) << 4) | (((q3 >> 4) & 3) << 6));
                m.plane1[p_off + b] = static_cast<uint8_t>(((q0 >> 2) & 3) | (((q1 >> 2) & 3) << 2) | (((q2 >> 2) & 3) << 4) | (((q3 >> 2) & 3) << 6));
                m.plane2[p_off + b] = static_cast<uint8_t>((q0 & 3) | ((q1 & 3) << 2) | ((q2 & 3) << 4) | ((q3 & 3) << 6));
            }
        }
    }
    return m;
}

struct SyntheticCmoe {
    std::string path;
    std::string arch;
    std::string rot;
    std::string ffn_op;
    float situ_beta;
    float situ_linear_beta;
    int n_layer_phys;
    int n_expert;
    int n_expert_used;
    int n_embd;
    int n_ff_exp;
    int core_start;
    int core_end;
    int n_passes;
    std::vector<QuantizedMatrix> gu_layers;
    std::vector<QuantizedMatrix> dn_layers;
};

static size_t align256(size_t v) { return (v + 255u) & ~size_t(255u); }

static SyntheticCmoe create_synthetic_cmoe(
    const std::string & path,
    const std::string & arch,
    const std::string & rot,
    const std::string & ffn_op,
    float situ_beta,
    float situ_linear_beta,
    int n_layer_phys,
    int n_expert,
    int n_expert_used,
    int n_embd,
    int n_ff_exp,
    int core_start,
    int core_end,
    int n_passes,
    uint32_t seed) {
    static const int rht_signs_32[32] = {
        1, -1, 1, 1, -1, 1, -1, -1, 1, 1, -1, 1, -1, 1, 1, -1,
        -1, 1, 1, -1, 1, -1, 1, 1, -1, -1, 1, -1, 1, 1, -1, 1
    };

    SyntheticCmoe model;
    model.path = path;
    model.arch = arch;
    model.rot = rot;
    model.ffn_op = ffn_op;
    model.situ_beta = situ_beta;
    model.situ_linear_beta = situ_linear_beta;
    model.n_layer_phys = n_layer_phys;
    model.n_expert = n_expert;
    model.n_expert_used = n_expert_used;
    model.n_embd = n_embd;
    model.n_ff_exp = n_ff_exp;
    model.core_start = core_start;
    model.core_end = core_end;
    model.n_passes = n_passes;

    XorShift32 rng(seed);
    for (int l = 0; l < n_layer_phys; ++l) {
        model.gu_layers.push_back(build_quantized_matrix(n_expert, n_embd, 2 * n_ff_exp, rot, rht_signs_32, rng, 0.25f));
        model.dn_layers.push_back(build_quantized_matrix(n_expert, n_ff_exp, n_embd, rot, rht_signs_32, rng, 0.25f));
    }

    const size_t HEADER_RESERVE = 1u << 20;
    size_t cursor = align256(HEADER_RESERVE);

    struct BlobRef { size_t off; const void * ptr; size_t bytes; };
    std::vector<BlobRef> blobs;

    auto alloc_blob = [&](const void * ptr, size_t bytes) -> std::pair<size_t, size_t> {
        size_t off = cursor;
        blobs.push_back({off, ptr, bytes});
        cursor = align256(cursor + bytes);
        return {off, bytes};
    };

    std::ostringstream js;
    js << "{\n";
    js << "  \"magic\": \"CMOE\",\n";
    js << "  \"version\": 1,\n";
    js << "  \"arch\": \"" << arch << "\",\n";
    js << "  \"rot\": \"" << rot << "\",\n";
    if (rot == "rht") {
        js << "  \"rht_signs\": [";
        for (int i = 0; i < 32; ++i) js << (i ? ", " : "") << rht_signs_32[i];
        js << "],\n";
    }
    js << "  \"group\": 32,\n";
    js << "  \"sb_rows\": 512,\n";
    js << "  \"config\": {\n";
    js << "    \"n_layer_phys\": " << n_layer_phys << ",\n";
    js << "    \"n_expert\": " << n_expert << ",\n";
    js << "    \"n_expert_used\": " << n_expert_used << ",\n";
    js << "    \"n_embd\": " << n_embd << ",\n";
    js << "    \"n_ff_exp\": " << n_ff_exp << ",\n";
    js << "    \"ffn_op\": \"" << ffn_op << "\",\n";
    js << "    \"situ_beta\": " << situ_beta << ",\n";
    js << "    \"situ_linear_beta\": " << situ_linear_beta << ",\n";
    js << "    \"core_start\": " << core_start << ",\n";
    js << "    \"core_end\": " << core_end << ",\n";
    js << "    \"n_passes\": " << n_passes << "\n";
    js << "  },\n";
    js << "  \"layers\": [\n";

    auto emit_mat = [&](const QuantizedMatrix & mat, const char * name, bool comma) {
        auto p0 = alloc_blob(mat.plane0.data(), mat.plane0.size());
        auto p1 = alloc_blob(mat.plane1.data(), mat.plane1.size());
        auto p2 = alloc_blob(mat.plane2.data(), mat.plane2.size());
        auto ss = alloc_blob(mat.sub_scales.data(), mat.sub_scales.size());
        auto sp = alloc_blob(mat.sup_scales.data(), mat.sup_scales.size() * sizeof(uint16_t));
        auto rd = alloc_blob(mat.rd.data(), mat.rd.size() * sizeof(float));
        js << "      \"" << name << "\": {\n";
        js << "        \"n_expert\": " << mat.n_expert << ",\n";
        js << "        \"n_in\": " << mat.n_in << ",\n";
        js << "        \"n_out\": " << mat.n_out << ",\n";
        js << "        \"n_groups\": " << mat.n_groups << ",\n";
        js << "        \"n_sb\": " << mat.n_sb << ",\n";
        js << "        \"col_plane_bytes\": " << mat.col_plane_bytes << ",\n";
        js << "        \"plane0\": {\"offset\": " << p0.first << ", \"bytes\": " << p0.second << "},\n";
        js << "        \"plane1\": {\"offset\": " << p1.first << ", \"bytes\": " << p1.second << "},\n";
        js << "        \"plane2\": {\"offset\": " << p2.first << ", \"bytes\": " << p2.second << "},\n";
        js << "        \"sub_scales\": {\"offset\": " << ss.first << ", \"bytes\": " << ss.second << "},\n";
        js << "        \"sup_scales\": {\"offset\": " << sp.first << ", \"bytes\": " << sp.second << "},\n";
        js << "        \"rd\": {\"offset\": " << rd.first << ", \"bytes\": " << rd.second << "}\n";
        js << "      }" << (comma ? "," : "") << "\n";
    };

    for (int l = 0; l < n_layer_phys; ++l) {
        js << "    {\n";
        emit_mat(model.gu_layers[l], "gate_up", true);
        emit_mat(model.dn_layers[l], "down", false);
        js << "    }" << (l + 1 < n_layer_phys ? "," : "") << "\n";
    }
    js << "  ]\n}\n";

    std::string hdr_str = js.str();
    CHECK_TRUE(8 + hdr_str.size() <= HEADER_RESERVE, "JSON header exceeds 1 MiB reserve");

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    CHECK_TRUE(ofs.good(), "Failed to open synthetic .cmoe for writing");
    ofs.write("CMOE", 4);
    uint32_t json_len = static_cast<uint32_t>(hdr_str.size());
    ofs.write(reinterpret_cast<const char *>(&json_len), 4);
    ofs.write(hdr_str.data(), hdr_str.size());
    std::vector<char> zeros(align256(HEADER_RESERVE) - 8 - hdr_str.size(), 0);
    ofs.write(zeros.data(), zeros.size());

    size_t file_pos = align256(HEADER_RESERVE);
    for (const auto & b : blobs) {
        if (b.off > file_pos) {
            std::vector<char> pad(b.off - file_pos, 0);
            ofs.write(pad.data(), pad.size());
            file_pos = b.off;
        }
        ofs.write(reinterpret_cast<const char *>(b.ptr), b.bytes);
        file_pos += b.bytes;
    }
    size_t final_pad = align256(file_pos) - file_pos;
    if (final_pad > 0) {
        std::vector<char> pad(final_pad, 0);
        ofs.write(pad.data(), pad.size());
    }
    ofs.close();
    CHECK_TRUE(ofs.good(), "Failed writing synthetic .cmoe");
    return model;
}

static std::vector<float> cpu_reference_ffn(
    const SyntheticCmoe & m,
    int phys_layer,
    const std::vector<float> & cur,
    const std::vector<int32_t> & ids_strided,
    int64_t ids_stride_elems,
    const std::vector<float> & weights,
    int n_tokens) {
    const QuantizedMatrix & gu = m.gu_layers[phys_layer];
    const QuantizedMatrix & dn = m.dn_layers[phys_layer];
    const int n_embd = m.n_embd;
    const int n_ff = m.n_ff_exp;
    const int K = m.n_expert_used;
    const bool is_situ = (m.ffn_op == "situ");

    std::vector<float> dst(static_cast<size_t>(n_tokens) * n_embd, 0.0f);
    std::vector<float> gu_out(2 * n_ff);
    std::vector<float> act(n_ff);

    for (int t = 0; t < n_tokens; ++t) {
        const float * x = cur.data() + static_cast<size_t>(t) * n_embd;
        float * y = dst.data() + static_cast<size_t>(t) * n_embd;

        for (int k = 0; k < K; ++k) {
            int e = ids_strided[static_cast<size_t>(t) * ids_stride_elems + k];
            float gk = weights[static_cast<size_t>(t) * K + k];
            const float * w_gu = gu.w_ref_l3.data() + static_cast<size_t>(e) * (2 * n_ff) * n_embd;
            const float * w_dn = dn.w_ref_l3.data() + static_cast<size_t>(e) * n_embd * n_ff;

            for (int o = 0; o < 2 * n_ff; ++o) {
                double acc = 0.0;
                const float * row = w_gu + static_cast<size_t>(o) * n_embd;
                for (int i = 0; i < n_embd; ++i) {
                    acc += static_cast<double>(row[i]) * x[i];
                }
                gu_out[o] = static_cast<float>(acc);
            }

            for (int j = 0; j < n_ff; ++j) {
                float g = gu_out[j];
                float u = gu_out[n_ff + j];
                if (is_situ) {
                    float sig = 1.0f / (1.0f + std::exp(-g));
                    float g_cap = m.situ_beta * std::tanh(g / m.situ_beta);
                    float u_cap = (m.situ_linear_beta > 0.0f)
                        ? m.situ_linear_beta * std::tanh(u / m.situ_linear_beta)
                        : u;
                    act[j] = g_cap * sig * u_cap;
                } else {
                    float sig = 1.0f / (1.0f + std::exp(-g));
                    act[j] = (g * sig) * u;
                }
            }

            for (int o = 0; o < n_embd; ++o) {
                double acc = 0.0;
                const float * row = w_dn + static_cast<size_t>(o) * n_ff;
                for (int j = 0; j < n_ff; ++j) {
                    acc += static_cast<double>(row[j]) * act[j];
                }
                y[o] += gk * static_cast<float>(acc);
            }
        }
    }
    return dst;
}

static void check_parity(
    const SyntheticCmoe & m,
    int phys_layer,
    int virtual_layer,
    int n_tokens,
    int64_t ids_stride_elems,
    cudaStream_t stream,
    uint32_t seed,
    const char * label) {
    XorShift32 rng(seed);
    const int n_embd = m.n_embd;
    const int K = m.n_expert_used;

    std::vector<float> h_cur(static_cast<size_t>(n_tokens) * n_embd);
    for (float & v : h_cur) v = rng.next_normal(0.5f);

    std::vector<int32_t> h_ids(static_cast<size_t>(n_tokens) * ids_stride_elems, -999);
    std::vector<float> h_weights(static_cast<size_t>(n_tokens) * K);

    for (int t = 0; t < n_tokens; ++t) {
        // Choose K distinct experts in [0, n_expert)
        std::vector<int> pool(m.n_expert);
        for (int e = 0; e < m.n_expert; ++e) pool[e] = e;
        for (int k = 0; k < K; ++k) {
            int j = k + static_cast<int>(rng.next_u32() % static_cast<uint32_t>(m.n_expert - k));
            std::swap(pool[k], pool[j]);
            h_ids[static_cast<size_t>(t) * ids_stride_elems + k] = pool[k];
        }
        float wsum = 0.0f;
        for (int k = 0; k < K; ++k) {
            float w = rng.next_uniform(0.05f, 1.0f);
            h_weights[static_cast<size_t>(t) * K + k] = w;
            wsum += w;
        }
        float scale = (m.ffn_op == "situ") ? 8.0f : 1.0f;
        for (int k = 0; k < K; ++k) {
            h_weights[static_cast<size_t>(t) * K + k] = h_weights[static_cast<size_t>(t) * K + k] / wsum * scale;
        }
    }

    float * d_cur = nullptr;
    int32_t * d_ids = nullptr;
    float * d_weights = nullptr;
    float * d_dst = nullptr;

    CHECK_CUDA(cudaMalloc(&d_cur, h_cur.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_weights, h_weights.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_dst, h_cur.size() * sizeof(float)));

    CHECK_CUDA(cudaMemcpy(d_cur, h_cur.data(), h_cur.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_weights, h_weights.data(), h_weights.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(d_dst, 0xFF, h_cur.size() * sizeof(float))); // poison dst

    bool ok = codec_moe_dispatch_ffn(
        phys_layer, virtual_layer,
        d_cur, d_ids, ids_stride_elems,
        d_weights, d_dst,
        n_embd, n_tokens, K,
        stream);
    CHECK_TRUE(ok, "codec_moe_dispatch_ffn returned false");
    CHECK_CUDA(cudaStreamSynchronize(stream));

    std::vector<float> h_dst(h_cur.size());
    CHECK_CUDA(cudaMemcpy(h_dst.data(), d_dst, h_dst.size() * sizeof(float), cudaMemcpyDeviceToHost));

    std::vector<float> ref = cpu_reference_ffn(m, phys_layer, h_cur, h_ids, ids_stride_elems, h_weights, n_tokens);

    double err2 = 0.0, ref2 = 0.0;
    float max_abs = 0.0f;
    for (size_t idx = 0; idx < ref.size(); ++idx) {
        CHECK_TRUE(std::isfinite(h_dst[idx]), "Non-finite CUDA output");
        float diff = std::fabs(h_dst[idx] - ref[idx]);
        max_abs = std::max(max_abs, diff);
        err2 += static_cast<double>(diff) * diff;
        ref2 += static_cast<double>(ref[idx]) * ref[idx];
    }
    double rel_l2 = std::sqrt(err2 / std::max(1e-12, ref2));
    std::printf("[PASS-CHECK] %-42s rel_l2=%.6e max_abs=%.6e\n", label, rel_l2, max_abs);
    CHECK_TRUE(rel_l2 < 1e-3, "Output parity rel_l2 >= 1e-3");
    CHECK_TRUE(max_abs < 5e-3f, "Output parity max_abs >= 5e-3");

    CHECK_CUDA(cudaFree(d_cur));
    CHECK_CUDA(cudaFree(d_ids));
    CHECK_CUDA(cudaFree(d_weights));
    CHECK_CUDA(cudaFree(d_dst));
}

static void test_inkling2_loop(cudaStream_t stream, const std::string & tmp_path) {
    std::printf("\n=== Suite 1: inkling2_loop (SiTU, RHT, 3x loop) ===\n");
    CHECK_TRUE(!codec_moe_is_active(), "codec_moe_is_active should be false before init");

    SyntheticCmoe m = create_synthetic_cmoe(
        tmp_path,
        "inkling2_loop",
        "rht",
        "situ",
        4.0f,
        25.0f,
        /*n_layer_phys=*/4,
        /*n_expert=*/16,
        /*n_expert_used=*/8,
        /*n_embd=*/512,
        /*n_ff_exp=*/384, // gate_up n_out=768 (192B/col, n_sb=2), down n_out=512 (128B/col, n_sb=1)
        /*core_start=*/1,
        /*core_end=*/3,
        /*n_passes=*/3,
        /*seed=*/1001u);

    CHECK_TRUE(codec_moe_init(tmp_path.c_str(), 0.0f, 64, 0), "codec_moe_init failed for inkling2_loop");
    CHECK_TRUE(codec_moe_is_active(), "codec_moe_is_active should be true after init");
    for (int l = 0; l < 4; ++l) {
        CHECK_TRUE(codec_moe_has_layer(l), "codec_moe_has_layer expected true");
    }
    CHECK_TRUE(!codec_moe_has_layer(-1), "codec_moe_has_layer(-1) expected false");
    CHECK_TRUE(!codec_moe_has_layer(4), "codec_moe_has_layer(4) expected false");

    // 1. lambda = 0 output parity: single-token decode
    check_parity(m, 0, 0, /*n_tokens=*/1, /*ids_stride_elems=*/8, stream, 2001u, "inkling2_loop SiTU decode (n=1)");
    // 2. lambda = 0 output parity: batched prefill with non-contiguous ids_stride_elems
    check_parity(m, 1, 1, /*n_tokens=*/12, /*ids_stride_elems=*/13, stream, 2002u, "inkling2_loop SiTU prefill (n=12, strided)");
    // 3. lambda = 0 larger batch exercising sub-chunking
    check_parity(m, 2, 2, /*n_tokens=*/40, /*ids_stride_elems=*/8, stream, 2003u, "inkling2_loop SiTU batch (n=40)");

    // 4. lambda > 0 RDO behavior: dominant expert + spike activation vs tail experts + tiny activations
    {
        codec_moe_reset_stats();
        codec_moe_set_lambda(0.02f);

        std::vector<float> h_cur(m.n_embd, 0.005f);
        for (int i = 0; i < 16; ++i) h_cur[i] = 8.0f;

        std::vector<int32_t> h_ids = {0, 1, 2, 3, 4, 5, 6, 7};
        std::vector<float> h_weights = {7.65f, 0.05f, 0.05f, 0.05f, 0.05f, 0.05f, 0.05f, 0.05f};

        float * d_cur = nullptr, * d_weights = nullptr, * d_dst = nullptr;
        int32_t * d_ids = nullptr;
        CHECK_CUDA(cudaMalloc(&d_cur, h_cur.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_weights, h_weights.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_dst, h_cur.size() * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(d_cur, h_cur.data(), h_cur.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_weights, h_weights.data(), h_weights.size() * sizeof(float), cudaMemcpyHostToDevice));

        CHECK_TRUE(codec_moe_dispatch_ffn(3, 3, d_cur, d_ids, 8, d_weights, d_dst, m.n_embd, 1, 8, stream),
                   "RDO dispatch failed");
        CHECK_CUDA(cudaStreamSynchronize(stream));

        codec_moe_stats_t st{};
        codec_moe_get_stats(&st);
        std::printf("[RDO] hist=[%llu, %llu, %llu, %llu] pcie=%llu unpruned=%llu\n",
                    (unsigned long long) st.level_hist[0],
                    (unsigned long long) st.level_hist[1],
                    (unsigned long long) st.level_hist[2],
                    (unsigned long long) st.level_hist[3],
                    (unsigned long long) st.pcie_bytes_transferred,
                    (unsigned long long) st.pcie_bytes_unpruned_6b);

        CHECK_TRUE(st.vram_plane0_bytes > 0, "vram_plane0_bytes == 0");
        CHECK_TRUE(st.vram_meta_bytes > 0, "vram_meta_bytes == 0");
        CHECK_TRUE(st.ram_plane1_bytes > 0, "ram_plane1_bytes == 0");
        CHECK_TRUE(st.ram_plane2_bytes > 0, "ram_plane2_bytes == 0");
        CHECK_TRUE(st.level_hist[0] + st.level_hist[1] > 0, "Expected tail/small channels at L=0 or L=1");
        CHECK_TRUE(st.level_hist[2] + st.level_hist[3] > 0, "Expected high-gate/high-act channels at L>=2");
        CHECK_TRUE(st.pcie_bytes_unpruned_6b > 0, "pcie_bytes_unpruned_6b == 0");
        CHECK_TRUE(st.pcie_bytes_transferred < st.pcie_bytes_unpruned_6b,
                   "Expected RDO pcie_bytes_transferred < pcie_bytes_unpruned_6b");

        CHECK_CUDA(cudaFree(d_cur));
        CHECK_CUDA(cudaFree(d_ids));
        CHECK_CUDA(cudaFree(d_weights));
        CHECK_CUDA(cudaFree(d_dst));
    }

    // 5. Plane-1 hot cache & 3x loop amplification test (re-init fresh so cache starts cold)
    codec_moe_free();
    CHECK_TRUE(codec_moe_init(tmp_path.c_str(), 0.0f, 64, 0), "re-init for cache test failed");
    {
        codec_moe_reset_stats();
        std::vector<float> h_cur(m.n_embd, 0.25f);
        std::vector<int32_t> h_ids = {0, 1, 2, 3, 4, 5, 6, 7};
        std::vector<float> h_weights(8, 1.0f);

        float * d_cur = nullptr, * d_weights = nullptr, * d_dst = nullptr;
        int32_t * d_ids = nullptr;
        CHECK_CUDA(cudaMalloc(&d_cur, h_cur.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_weights, h_weights.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_dst, h_cur.size() * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(d_cur, h_cur.data(), h_cur.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_weights, h_weights.data(), h_weights.size() * sizeof(float), cudaMemcpyHostToDevice));

        // Core layers [1, 3): pass 0 virtual={1,2}, pass 1 virtual={4,5}, pass 2 virtual={6,7}
        for (int tok = 0; tok < 2; ++tok) {
            for (int pass = 0; pass < 3; ++pass) {
                for (int phys = 1; phys < 3; ++phys) {
                    int virt = (pass == 0) ? phys : (m.n_layer_phys + (pass - 1) * (m.core_end - m.core_start) + (phys - m.core_start));
                    CHECK_TRUE(codec_moe_dispatch_ffn(phys, virt, d_cur, d_ids, 8, d_weights, d_dst, m.n_embd, 1, 8, stream),
                               "loop cache dispatch failed");
                }
                // Ensure copy_stream promotions from pass complete before next pass checks directory
                CHECK_CUDA(cudaDeviceSynchronize());
            }
        }

        codec_moe_stats_t st{};
        codec_moe_get_stats(&st);
        std::printf("[CACHE-LOOP] hits=%llu misses=%llu loop_hits=[%llu, %llu, %llu] loop_misses=[%llu, %llu, %llu]\n",
                    (unsigned long long) st.cache_hits,
                    (unsigned long long) st.cache_misses,
                    (unsigned long long) st.loop_cache_hits[0],
                    (unsigned long long) st.loop_cache_hits[1],
                    (unsigned long long) st.loop_cache_hits[2],
                    (unsigned long long) st.loop_cache_misses[0],
                    (unsigned long long) st.loop_cache_misses[1],
                    (unsigned long long) st.loop_cache_misses[2]);

        CHECK_TRUE(st.cache_hits > 0, "Expected Plane-1 cache_hits > 0");
        CHECK_TRUE(st.loop_cache_hits[1] > st.loop_cache_hits[0], "Expected loop_cache_hits[1] > loop_cache_hits[0]");
        CHECK_TRUE(st.loop_cache_hits[2] > st.loop_cache_hits[0], "Expected loop_cache_hits[2] > loop_cache_hits[0]");

        CHECK_CUDA(cudaFree(d_cur));
        CHECK_CUDA(cudaFree(d_ids));
        CHECK_CUDA(cudaFree(d_weights));
        CHECK_CUDA(cudaFree(d_dst));
    }

    codec_moe_free();
    CHECK_TRUE(!codec_moe_is_active(), "codec_moe_is_active should be false after free");
}

static void test_qwen4exp(cudaStream_t stream, const std::string & tmp_path) {
    std::printf("\n=== Suite 2: qwen4exp (SwiGLU, Hadamard) ===\n");
    SyntheticCmoe m = create_synthetic_cmoe(
        tmp_path,
        "qwen4exp",
        "had",
        "silu",
        0.0f,
        0.0f,
        /*n_layer_phys=*/2,
        /*n_expert=*/16,
        /*n_expert_used=*/8,
        /*n_embd=*/512,
        /*n_ff_exp=*/256, // gate_up n_out=512 (128B/col), down n_out=512 (128B/col)
        /*core_start=*/0,
        /*core_end=*/0,
        /*n_passes=*/1,
        /*seed=*/3003u);

    CHECK_TRUE(codec_moe_init(tmp_path.c_str(), 0.0f, 32, 0), "codec_moe_init failed for qwen4exp");
    CHECK_TRUE(codec_moe_is_active(), "codec_moe_is_active should be true");
    CHECK_TRUE(codec_moe_has_layer(0) && codec_moe_has_layer(1), "has_layer(0,1) expected true");
    CHECK_TRUE(!codec_moe_has_layer(2), "has_layer(2) expected false");

    check_parity(m, 0, 0, /*n_tokens=*/1, /*ids_stride_elems=*/8, stream, 4001u, "qwen4exp SwiGLU decode (n=1)");
    check_parity(m, 1, 1, /*n_tokens=*/10, /*ids_stride_elems=*/12, stream, 4002u, "qwen4exp SwiGLU prefill (n=10, strided)");

    // RDO check
    codec_moe_reset_stats();
    codec_moe_set_lambda(0.02f);
    std::vector<float> h_cur(m.n_embd, 0.005f);
    for (int i = 0; i < 16; ++i) h_cur[i] = 6.0f;
    std::vector<int32_t> h_ids = {0, 1, 2, 3, 4, 5, 6, 7};
    std::vector<float> h_weights = {0.93f, 0.01f, 0.01f, 0.01f, 0.01f, 0.01f, 0.01f, 0.01f};

    float * d_cur = nullptr, * d_weights = nullptr, * d_dst = nullptr;
    int32_t * d_ids = nullptr;
    CHECK_CUDA(cudaMalloc(&d_cur, h_cur.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_weights, h_weights.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_dst, h_cur.size() * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_cur, h_cur.data(), h_cur.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_weights, h_weights.data(), h_weights.size() * sizeof(float), cudaMemcpyHostToDevice));

    CHECK_TRUE(codec_moe_dispatch_ffn(0, 0, d_cur, d_ids, 8, d_weights, d_dst, m.n_embd, 1, 8, stream),
               "qwen4exp RDO dispatch failed");
    CHECK_CUDA(cudaStreamSynchronize(stream));

    codec_moe_stats_t st{};
    codec_moe_get_stats(&st);
    CHECK_TRUE(st.level_hist[0] + st.level_hist[1] > 0, "qwen4exp expected L0/L1 pruned channels");
    CHECK_TRUE(st.level_hist[2] + st.level_hist[3] > 0, "qwen4exp expected L2/L3 active channels");
    CHECK_TRUE(st.pcie_bytes_transferred < st.pcie_bytes_unpruned_6b,
               "qwen4exp expected RDO PCIe reduction");

    CHECK_CUDA(cudaFree(d_cur));
    CHECK_CUDA(cudaFree(d_ids));
    CHECK_CUDA(cudaFree(d_weights));
    CHECK_CUDA(cudaFree(d_dst));

    codec_moe_free();
    CHECK_TRUE(!codec_moe_is_active(), "codec_moe_is_active should be false after free");
}

} // namespace

int main() {
    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaSetDevice(0));
    CHECK_CUDA(cudaStreamCreate(&stream));

    std::string tmp_dir;
    if (const char * t = std::getenv("TEMP")) {
        tmp_dir = t;
    } else if (const char * t2 = std::getenv("TMP")) {
        tmp_dir = t2;
    } else {
        tmp_dir = ".";
    }
    std::string p1 = tmp_dir + "\\test_inkling2_loop_tmp.cmoe";
    std::string p2 = tmp_dir + "\\test_qwen4exp_tmp.cmoe";

    test_inkling2_loop(stream, p1);
    test_qwen4exp(stream, p2);

    std::remove(p1.c_str());
    std::remove(p2.c_str());
    CHECK_CUDA(cudaStreamDestroy(stream));

    std::printf("\nALL codec_moe_cuda TESTS PASSED!\n");
    return 0;
}
