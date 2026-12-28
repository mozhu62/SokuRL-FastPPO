// VNextFastInfer.cpp
// Pure C++ AVX2+FMA3 Zero-Allocation Streaming Inference Engine for SuikaPolicyVNext ("Suika-Griffin-v1")
// Exact float32 parity (< 1e-5) with PyTorch `SuikaPolicyVNext.step_features` + `sample_action_with_log_prob`!
// Zero PyTorch dependency -> runs directly inside 0-Torch worker subprocesses with L3-shared 10.5 MB weights!
//
// Build (MSVC x64 locally):
//   cl /nologo /utf-8 /O2 /Ob2 /Oi /Ot /arch:AVX2 /LD /EHsc VNextFastInfer.cpp /Fe:VNextFastInfer.dll

#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace {

constexpr uint32_t kMagic = 0x564E5831u; // "VNX1"

// Exact verified SuikaVNextConfig dimensions (matched against best_calibrated.pt)
constexpr int kNAct        = 4922;
constexpr int kEmbAct      = 16;
constexpr int kNChars      = 21;
constexpr int kEmbChar     = 16;
constexpr int kNObjAct     = 890;
constexpr int kEmbObjAct   = 12;
constexpr int kNCard       = 483;
constexpr int kEmbCard     = 8;
constexpr int kNWeatherIds = 24;
constexpr int kEmbWActive  = 16;
constexpr int kEmbWDisp    = 12;

constexpr int kSelfRaw     = 168;
constexpr int kSelfKeep    = 160; // drops keyhold cols 48..55
constexpr int kOppRaw      = 169;
constexpr int kOppKeep     = 161; // drops keyhold cols 48..55
constexpr int kRelDim      = 34;
constexpr int kCardDim     = 108;
constexpr int kWeatherDim  = 41;
constexpr int kObjDim      = 56;
constexpr int kExtraDim    = 96;

constexpr int kMaxEnemy    = 24;
constexpr int kMaxOwn      = 24;

constexpr int kSelfIn      = kSelfKeep + kEmbAct + kEmbChar;      // 192
constexpr int kOppIn       = kOppKeep + kEmbAct + kEmbChar;       // 193
constexpr int kCardIn      = kCardDim + 10 * kEmbCard;            // 188
constexpr int kWeatherIn   = kWeatherDim + kEmbWActive + kEmbWDisp; // 69
constexpr int kObjIn       = kObjDim + kEmbObjAct;                // 68

constexpr int kStemSelf    = 128;
constexpr int kStemOpp     = 128;
constexpr int kStemRel     = 64;
constexpr int kStemCard    = 64;
constexpr int kStemWeather = 64;
constexpr int kStemTotal   = kStemSelf + kStemOpp + kStemRel + kStemCard + kStemWeather; // 448

constexpr int kDModel      = 256;
constexpr int kDEnemy      = 128;
constexpr int kDBg         = 128;
constexpr int kDObjAttn    = 128;
constexpr int kEnemyHeads  = 4;
constexpr int kEnemyHD     = 32;
constexpr int kBgHeads     = 2;
constexpr int kBgHD        = 64;
constexpr int kTrunkIn     = kDModel + 2 * kDEnemy + kDBg;        // 640
constexpr int kTrunkFF     = 512;
constexpr int kTempFF      = 384;
constexpr int kFilmSites   = 3;
constexpr int kFilmTotal   = kFilmSites * 2 * kDModel;            // 1536

constexpr int kLocalWin    = 64;
constexpr int kLocalHeads  = 4;
constexpr int kLocalHD     = 64;
constexpr int kRopeHalf    = 32;

constexpr int kNIntent     = 9;
constexpr int kNDir        = 9;
constexpr int kNBtn        = 6;
constexpr int kNTrig       = 2;
constexpr int kNHold       = 4;
constexpr int kInvalidInt  = 5;
constexpr int kBtnHidden   = 128;
constexpr int kTrigHidden  = 64;
constexpr int kHoldHidden  = 128;
constexpr int kWeatherNone = 22;

constexpr float kRmsEps    = 1e-6f;
constexpr float kInvSqrt2  = 0.70710678118654752440f;

constexpr int kMotionFinalDir[kNIntent] = {0, 5, 3, 4, 2, 0, 5, 4, 1};

// ------------------------------------------------------------------
// Flat POD Weights Struct (~10.48 MB) - Mapped directly in SharedMemory
// ------------------------------------------------------------------

struct alignas(32) VNextWeights {
    uint32_t magic;
    uint32_t version;
    uint32_t flags; // bit0=drop_keyhold, bit1=filter_vfx, bit2=use_weather_film, bit3=use_opp_film, bit4=film_rel_weather
    uint32_t _pad0;

    // Embeddings
    float act_emb[kNAct * kEmbAct];
    float char_emb[kNChars * kEmbChar];
    float obj_emb[kNObjAct * kEmbObjAct];
    float card_emb[kNCard * kEmbCard];
    float wa_emb[kNWeatherIds * kEmbWActive];
    float wd_emb[kNWeatherIds * kEmbWDisp];

    // 5 Stems: Linear(in, out) + RMSNorm(out) + SiLU
    float s_self_w[kStemSelf * kSelfIn];
    float s_self_b[kStemSelf];
    float s_self_rms[kStemSelf];

    float s_opp_w[kStemOpp * kOppIn];
    float s_opp_b[kStemOpp];
    float s_opp_rms[kStemOpp];

    float s_rel_w[kStemRel * kRelDim];
    float s_rel_b[kStemRel];
    float s_rel_rms[kStemRel];

    float s_card_w[kStemCard * kCardIn];
    float s_card_b[kStemCard];
    float s_card_rms[kStemCard];

    float s_weather_w[kStemWeather * kWeatherIn];
    float s_weather_b[kStemWeather];
    float s_weather_rms[kStemWeather];

    // Query: Linear(448, 256) + RMSNorm(256)
    float query_w[kDModel * kStemTotal];
    float query_b[kDModel];
    float query_rms[kDModel];

    // Dual FiLM (precomputed weather_ref[64] + w_proj + opp_table)
    float weather_ref[kStemWeather];
    float film_w_proj_w[kFilmTotal * kStemWeather];
    float film_w_proj_b[kFilmTotal];
    float film_opp_table[kNChars * kFilmTotal];

    // Enemy Object Pool
    float en_in_w[kDEnemy * kObjIn];
    float en_in_b[kDEnemy];
    float en_in_rms[kDEnemy];

    float en_sa_norm[kDEnemy];
    float en_sa_q[kDObjAttn * kDEnemy];
    float en_sa_k[kDObjAttn * kDEnemy];
    float en_sa_v[kDObjAttn * kDEnemy];
    float en_sa_o[kDEnemy * kDObjAttn];

    float en_kv_norm[kDEnemy];
    float en_ca_q[kDObjAttn * kDModel];
    float en_ca_k[kDObjAttn * kDEnemy];
    float en_ca_v[kDObjAttn * kDEnemy];
    float en_ca_o[kDEnemy * kDObjAttn];

    float ca_empty[kDEnemy];
    float mp_empty[kDEnemy];
    float ln_ca[kDEnemy];
    float ln_mp[kDEnemy];

    // Own Tactical Object Pool
    float bg_in_w[kDBg * kObjIn];
    float bg_in_b[kDBg];
    float bg_in_rms[kDBg];

    float bg_ca_q[kDObjAttn * kDModel];
    float bg_ca_k[kDObjAttn * kDBg];
    float bg_ca_v[kDObjAttn * kDBg];
    float bg_ca_o[kDBg * kDObjAttn];

    float bg_empty[kDBg];
    float ln_bc[kDBg];

    // Spatial Trunk: trunk_in + 2 SwiGLU blocks
    float trunk_in_w[kDModel * kTrunkIn];
    float trunk_in_b[kDModel];

    float blk1_norm[kDModel];
    float blk1_w_gate[kTrunkFF * kDModel];
    float blk1_w_val[kTrunkFF * kDModel];
    float blk1_w_out[kDModel * kTrunkFF];

    float blk2_norm[kDModel];
    float blk2_w_gate[kTrunkFF * kDModel];
    float blk2_w_val[kTrunkFF * kDModel];
    float blk2_w_out[kDModel * kTrunkFF];

    // Temporal Core: extra_in + RG-LRU + SlidingWindowGQA + temp_ffn + final_norm
    float extra_norm[kExtraDim];
    float extra_w[kDModel * kExtraDim];
    float extra_b[kDModel];

    float rglru_norm[kDModel];
    float rglru_x_w[kDModel * kDModel];
    float rglru_gate_w[kDModel * kDModel];
    float rglru_gate_b[kDModel];
    float rglru_r_w[kDModel * kDModel];
    float rglru_r_b[kDModel];
    float rglru_i_w[kDModel * kDModel];
    float rglru_i_b[kDModel];
    float rglru_out_w[kDModel * kDModel];
    float rglru_out_b[kDModel];
    float rglru_c_log_a[kDModel]; // precomputed c * logsigmoid(a_param)

    float la_norm[kDModel];
    float la_q_w[kDModel * kDModel];
    float la_k_w[kDModel * kDModel];
    float la_v_w[kDModel * kDModel];
    float la_o_w[kDModel * kDModel];
    float rope_inv_freq[kRopeHalf];

    float temp_norm[kDModel];
    float temp_w_gate[kTempFF * kDModel];
    float temp_w_val[kTempFF * kDModel];
    float temp_w_out[kDModel * kTempFF];

    float final_norm[kDModel];

    // 5 Action Heads
    float h_intent_w[kNIntent * kDModel];
    float h_intent_b[kNIntent];

    float h_dir_w[kNDir * kDModel];
    float h_dir_b[kNDir];

    float h_btn_0_w[kBtnHidden * (kDModel + kNDir)];
    float h_btn_0_b[kBtnHidden];
    float h_btn_2_w[kNBtn * kBtnHidden];
    float h_btn_2_b[kNBtn];

    float h_trig_0_w[kTrigHidden * (kDModel + kNIntent)];
    float h_trig_0_b[kTrigHidden];
    float h_trig_2_w[kNTrig * kTrigHidden];
    float h_trig_2_b[kNTrig];

    float h_hold_0_w[kHoldHidden * (kDModel + kNIntent + kNDir + kNBtn)];
    float h_hold_0_b[kHoldHidden];
    float h_hold_2_w[kNHold * kHoldHidden];
    float h_hold_2_b[kNHold];
};

// Streaming state matching PyTorch LiveStateVNext exact C-contiguous layout!
struct alignas(32) VNextStreamState {
    float    rglru_h[kDModel];
    float    k_ring[kLocalHeads][kLocalWin][kLocalHD];
    float    v_ring[kLocalHeads][kLocalWin][kLocalHD];
    uint8_t  kv_valid[kLocalWin];
    int64_t  kv_step;
    uint64_t rng_state;
};

// Action output struct (returned by vnext_infer_step_and_act)
struct VNextActionOut {
    int32_t intent;
    int32_t eff_dir;
    int32_t trig;
    int32_t hold;
    int32_t buttons_mask;
    float   buttons_vec[kNBtn];
    float   log_prob;
    float   entropy;
};

// ------------------------------------------------------------------
// Fast AVX2 + FMA3 Primitives
// ------------------------------------------------------------------

inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(s);
    __m128 s2 = _mm_add_ps(s, sh);
    __m128 sh2 = _mm_movehl_ps(sh, s2);
    return _mm_cvtss_f32(_mm_add_ss(s2, sh2));
}

inline float dot_avx2(const float* __restrict a, const float* __restrict b, int n) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int k = 0;
    for (; k + 15 < n; k += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k),     _mm256_loadu_ps(b + k),     acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k + 8), _mm256_loadu_ps(b + k + 8), acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    for (; k + 7 < n; k += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k), _mm256_loadu_ps(b + k), acc0);
    }
    float s = hsum256_ps(acc0);
    for (; k < n; ++k) s += a[k] * b[k];
    return s;
}

// 4-row unrolled AVX2+FMA3 matrix-vector multiply: y[out_dim] = W[out_dim, in_dim] * x[in_dim] + bias (optional)
inline void matvec_avx2(
    float* __restrict y,
    const float* __restrict W,
    const float* __restrict x,
    const float* __restrict bias,
    int out_dim,
    int in_dim
) {
    int r = 0;
    for (; r + 3 < out_dim; r += 4) {
        const float* w0 = W + (size_t)(r + 0) * in_dim;
        const float* w1 = W + (size_t)(r + 1) * in_dim;
        const float* w2 = W + (size_t)(r + 2) * in_dim;
        const float* w3 = W + (size_t)(r + 3) * in_dim;
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();
        int k = 0;
        for (; k + 7 < in_dim; k += 8) {
            __m256 xv = _mm256_loadu_ps(x + k);
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + k), xv, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + k), xv, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + k), xv, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + k), xv, a3);
        }
        float s0 = hsum256_ps(a0);
        float s1 = hsum256_ps(a1);
        float s2 = hsum256_ps(a2);
        float s3 = hsum256_ps(a3);
        for (; k < in_dim; ++k) {
            float xv = x[k];
            s0 += w0[k] * xv;
            s1 += w1[k] * xv;
            s2 += w2[k] * xv;
            s3 += w3[k] * xv;
        }
        if (bias) {
            y[r + 0] = s0 + bias[r + 0];
            y[r + 1] = s1 + bias[r + 1];
            y[r + 2] = s2 + bias[r + 2];
            y[r + 3] = s3 + bias[r + 3];
        } else {
            y[r + 0] = s0;
            y[r + 1] = s1;
            y[r + 2] = s2;
            y[r + 3] = s3;
        }
    }
    for (; r < out_dim; ++r) {
        float s = dot_avx2(W + (size_t)r * in_dim, x, in_dim);
        y[r] = bias ? (s + bias[r]) : s;
    }
}

// Residual add variant: y[out_dim] += W * x + bias
inline void matvec_add_avx2(
    float* __restrict y,
    const float* __restrict W,
    const float* __restrict x,
    const float* __restrict bias,
    int out_dim,
    int in_dim
) {
    int r = 0;
    for (; r + 3 < out_dim; r += 4) {
        const float* w0 = W + (size_t)(r + 0) * in_dim;
        const float* w1 = W + (size_t)(r + 1) * in_dim;
        const float* w2 = W + (size_t)(r + 2) * in_dim;
        const float* w3 = W + (size_t)(r + 3) * in_dim;
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();
        int k = 0;
        for (; k + 7 < in_dim; k += 8) {
            __m256 xv = _mm256_loadu_ps(x + k);
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + k), xv, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + k), xv, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + k), xv, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + k), xv, a3);
        }
        float s0 = hsum256_ps(a0);
        float s1 = hsum256_ps(a1);
        float s2 = hsum256_ps(a2);
        float s3 = hsum256_ps(a3);
        for (; k < in_dim; ++k) {
            float xv = x[k];
            s0 += w0[k] * xv;
            s1 += w1[k] * xv;
            s2 += w2[k] * xv;
            s3 += w3[k] * xv;
        }
        if (bias) {
            y[r + 0] += s0 + bias[r + 0];
            y[r + 1] += s1 + bias[r + 1];
            y[r + 2] += s2 + bias[r + 2];
            y[r + 3] += s3 + bias[r + 3];
        } else {
            y[r + 0] += s0;
            y[r + 1] += s1;
            y[r + 2] += s2;
            y[r + 3] += s3;
        }
    }
    for (; r < out_dim; ++r) {
        float s = dot_avx2(W + (size_t)r * in_dim, x, in_dim);
        y[r] += bias ? (s + bias[r]) : s;
    }
}

inline void rms_norm(float* __restrict y, const float* __restrict x, const float* __restrict w, int dim) {
    __m256 sq = _mm256_setzero_ps();
    int i = 0;
    for (; i + 7 < dim; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        sq = _mm256_fmadd_ps(v, v, sq);
    }
    float s = hsum256_ps(sq);
    for (; i < dim; ++i) s += x[i] * x[i];
    float inv = 1.0f / std::sqrt(s / static_cast<float>(dim) + kRmsEps);
    __m256 vinv = _mm256_set1_ps(inv);
    i = 0;
    for (; i + 7 < dim; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        __m256 wv = _mm256_loadu_ps(w + i);
        _mm256_storeu_ps(y + i, _mm256_mul_ps(_mm256_mul_ps(v, vinv), wv));
    }
    for (; i < dim; ++i) y[i] = x[i] * inv * w[i];
}

inline float silu_f(float x) {
    return x / (1.0f + std::exp(-x));
}

inline float sigmoid_f(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

inline float gelu_exact_f(float x) {
    return 0.5f * x * (1.0f + std::erff(x * kInvSqrt2));
}

inline float bce_with_logits_f(float z, float target) {
    float az = std::fabs(z);
    return (z > 0.0f ? z : 0.0f) - z * target + std::log1p(std::exp(-az));
}

inline int clamp_i(int64_t v, int lo, int hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return static_cast<int>(v);
}

inline void stem_forward(
    float* __restrict out,
    const float* __restrict in,
    const float* __restrict W,
    const float* __restrict b,
    const float* __restrict rms_w,
    int out_dim,
    int in_dim
) {
    matvec_avx2(out, W, in, b, out_dim, in_dim);
    rms_norm(out, out, rms_w, out_dim);
    for (int i = 0; i < out_dim; ++i) out[i] = silu_f(out[i]);
}

inline bool is_tactical_token(const float* tok) {
    bool active = tok[1] > 0.5f;
    if (!active) return false;
    bool ct_known = tok[21] > 0.5f;
    bool can_hit = (!ct_known) || (tok[22] > 0.0f) || (tok[23] > 0.5f);
    bool live_atk = (tok[3] > 0.0f) && can_hit;
    bool future_atk = (tok[43] > 0.5f) || (tok[46] > 0.5f) || (tok[48] > 0.5f);
    bool has_hurt = tok[4] > 0.0f;
    return live_atk || future_atk || has_hurt;
}

inline void swiglu_block(
    float* __restrict x,
    const float* __restrict norm_w,
    const float* __restrict w_gate,
    const float* __restrict w_val,
    const float* __restrict w_out,
    const float* __restrict film_gamma,
    const float* __restrict film_beta,
    int dim,
    int hidden_dim
) {
    alignas(32) float h[kDModel];
    alignas(32) float gate[kTrunkFF];
    alignas(32) float val[kTrunkFF];
    rms_norm(h, x, norm_w, dim);
    if (film_gamma != nullptr && film_beta != nullptr) {
        for (int i = 0; i < dim; ++i) {
            h[i] = h[i] * (1.0f + film_gamma[i]) + film_beta[i];
        }
    }
    matvec_avx2(gate, w_gate, h, nullptr, hidden_dim, dim);
    matvec_avx2(val,  w_val,  h, nullptr, hidden_dim, dim);
    for (int i = 0; i < hidden_dim; ++i) {
        gate[i] = silu_f(gate[i]) * val[i];
    }
    matvec_add_avx2(x, w_out, gate, nullptr, dim, hidden_dim);
}

inline uint64_t xorshift64star(uint64_t& s) {
    if (s == 0) s = 0x9E3779B97F4A7C15ULL;
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    return s * 0x2545F4914F6CDD1DULL;
}

inline float rand_uniform01(uint64_t& rng) {
    // 24-bit uniform in [0, 1)
    uint32_t r = static_cast<uint32_t>(xorshift64star(rng) >> 40);
    return static_cast<float>(r) * (1.0f / 16777216.0f);
}

inline void log_softmax_and_probs(const float* logits, float* logp, float* probs, int n) {
    float mx = logits[0];
    for (int i = 1; i < n; ++i) {
        if (logits[i] > mx) mx = logits[i];
    }
    double sum_e = 0.0;
    for (int i = 0; i < n; ++i) {
        double e = std::exp(static_cast<double>(logits[i] - mx));
        probs[i] = static_cast<float>(e);
        sum_e += e;
    }
    float lse = mx + static_cast<float>(std::log(sum_e));
    float inv = static_cast<float>(1.0 / sum_e);
    for (int i = 0; i < n; ++i) {
        logp[i] = logits[i] - lse;
        probs[i] *= inv;
    }
}

inline int sample_categorical(const float* probs, int n, uint64_t& rng) {
    float u = rand_uniform01(rng);
    float acc = 0.0f;
    for (int i = 0; i < n - 1; ++i) {
        acc += probs[i];
        if (u < acc) return i;
    }
    return n - 1;
}

inline int argmax_f(const float* a, int n) {
    int best = 0;
    float bv = a[0];
    for (int i = 1; i < n; ++i) {
        if (a[i] > bv) {
            bv = a[i];
            best = i;
        }
    }
    return best;
}

// Compute 6-button logits for given (core[256], dir_idx)
inline void compute_btn_logits(
    const VNextWeights* W,
    const float* core,
    int dir_idx,
    float* out_btn6
) {
    alignas(32) float in[kDModel + kNDir];
    std::memcpy(in, core, kDModel * sizeof(float));
    std::memset(in + kDModel, 0, kNDir * sizeof(float));
    in[kDModel + clamp_i(dir_idx, 0, kNDir - 1)] = 1.0f;

    alignas(32) float hid[kBtnHidden];
    matvec_avx2(hid, W->h_btn_0_w, in, W->h_btn_0_b, kBtnHidden, kDModel + kNDir);
    for (int i = 0; i < kBtnHidden; ++i) hid[i] = silu_f(hid[i]);
    matvec_avx2(out_btn6, W->h_btn_2_w, hid, W->h_btn_2_b, kNBtn, kBtnHidden);
}

inline void compute_trig_logits(
    const VNextWeights* W,
    const float* core,
    int intent_idx,
    float* out_trig2
) {
    alignas(32) float in[kDModel + kNIntent];
    std::memcpy(in, core, kDModel * sizeof(float));
    std::memset(in + kDModel, 0, kNIntent * sizeof(float));
    in[kDModel + clamp_i(intent_idx, 0, kNIntent - 1)] = 1.0f;

    alignas(32) float hid[kTrigHidden];
    matvec_avx2(hid, W->h_trig_0_w, in, W->h_trig_0_b, kTrigHidden, kDModel + kNIntent);
    for (int i = 0; i < kTrigHidden; ++i) hid[i] = silu_f(hid[i]);
    matvec_avx2(out_trig2, W->h_trig_2_w, hid, W->h_trig_2_b, kNTrig, kTrigHidden);
}

inline void compute_hold_logits(
    const VNextWeights* W,
    const float* core,
    int intent_idx,
    int eff_dir,
    const float* eff_btn,
    float* out_hold4
) {
    constexpr int kInDim = kDModel + kNIntent + kNDir + kNBtn;
    alignas(32) float in[kInDim];
    std::memcpy(in, core, kDModel * sizeof(float));
    std::memset(in + kDModel, 0, (kNIntent + kNDir) * sizeof(float));
    in[kDModel + clamp_i(intent_idx, 0, kNIntent - 1)] = 1.0f;
    in[kDModel + kNIntent + clamp_i(eff_dir, 0, kNDir - 1)] = 1.0f;
    std::memcpy(in + kDModel + kNIntent + kNDir, eff_btn, kNBtn * sizeof(float));

    alignas(32) float hid[kHoldHidden];
    matvec_avx2(hid, W->h_hold_0_w, in, W->h_hold_0_b, kHoldHidden, kInDim);
    for (int i = 0; i < kHoldHidden; ++i) hid[i] = silu_f(hid[i]);
    matvec_avx2(out_hold4, W->h_hold_2_w, hid, W->h_hold_2_b, kNHold, kHoldHidden);
}

inline bool is_skill_intent(int iy) {
    return (iy == 1) || (iy == 2) || (iy == 3) || (iy == 4) || (iy == 8);
}

// Core single-frame forward: matches `SuikaPolicyVNext.step_features` to < 1e-5
void step_features_impl(
    const VNextWeights* W,
    VNextStreamState* st,
    const float* x_self,
    const float* x_opp,
    const float* x_rel,
    const float* x_card,
    const float* x_weather,
    const int64_t* x_ids,
    const int64_t* x_card_idx,
    const int64_t* x_weather_ids,
    const float* x_obj_e,
    const int64_t* x_obj_e_act,
    const uint8_t* x_obj_e_mask,
    const float* x_obj_b,
    const int64_t* x_obj_b_act,
    const uint8_t* x_obj_b_mask,
    const float* x_extra,
    float* out_core
) {
    const bool filter_vfx      = (W->flags & 2u) != 0;
    const bool use_weather_flm = (W->flags & 4u) != 0;
    const bool use_opp_flm     = (W->flags & 8u) != 0;
    const bool rel_weather     = (W->flags & 16u) != 0;

    // 1. Stems
    alignas(32) float sa_in[kSelfIn];
    std::memcpy(sa_in, x_self, 48 * sizeof(float));
    std::memcpy(sa_in + 48, x_self + 56, 112 * sizeof(float));
    int act0 = clamp_i(x_ids[0], 0, kNAct - 1);
    int act1 = clamp_i(x_ids[1], 0, kNAct - 1);
    int ch0  = clamp_i(x_ids[2], 0, kNChars - 1);
    int ch1  = clamp_i(x_ids[3], 0, kNChars - 1);
    std::memcpy(sa_in + 160, W->act_emb + (size_t)act0 * kEmbAct, kEmbAct * sizeof(float));
    std::memcpy(sa_in + 176, W->char_emb + (size_t)ch0 * kEmbChar, kEmbChar * sizeof(float));

    alignas(32) float so_in[kOppIn];
    std::memcpy(so_in, x_opp, 48 * sizeof(float));
    std::memcpy(so_in + 48, x_opp + 56, 113 * sizeof(float));
    std::memcpy(so_in + 161, W->act_emb + (size_t)act1 * kEmbAct, kEmbAct * sizeof(float));
    std::memcpy(so_in + 177, W->char_emb + (size_t)ch1 * kEmbChar, kEmbChar * sizeof(float));

    alignas(32) float sc_in[kCardIn];
    std::memcpy(sc_in, x_card, kCardDim * sizeof(float));
    for (int k = 0; k < 10; ++k) {
        int cid = clamp_i(x_card_idx[k], 0, kNCard - 1);
        std::memcpy(sc_in + kCardDim + k * kEmbCard, W->card_emb + (size_t)cid * kEmbCard, kEmbCard * sizeof(float));
    }

    alignas(32) float sw_in[kWeatherIn];
    std::memcpy(sw_in, x_weather, kWeatherDim * sizeof(float));
    int wa_id = clamp_i(x_weather_ids[0], 0, kNWeatherIds - 1);
    int wd_id = clamp_i(x_weather_ids[1], 0, kNWeatherIds - 1);
    std::memcpy(sw_in + kWeatherDim, W->wa_emb + (size_t)wa_id * kEmbWActive, kEmbWActive * sizeof(float));
    std::memcpy(sw_in + kWeatherDim + kEmbWActive, W->wd_emb + (size_t)wd_id * kEmbWDisp, kEmbWDisp * sizeof(float));

    alignas(32) float q_in[kStemTotal];
    float* st_self    = q_in;
    float* st_opp     = q_in + kStemSelf;
    float* st_rel     = st_opp + kStemOpp;
    float* st_card    = st_rel + kStemRel;
    float* st_weather = st_card + kStemCard;

    stem_forward(st_self,    sa_in, W->s_self_w,    W->s_self_b,    W->s_self_rms,    kStemSelf,    kSelfIn);
    stem_forward(st_opp,     so_in, W->s_opp_w,     W->s_opp_b,     W->s_opp_rms,     kStemOpp,     kOppIn);
    stem_forward(st_rel,     x_rel, W->s_rel_w,     W->s_rel_b,     W->s_rel_rms,     kStemRel,     kRelDim);
    stem_forward(st_card,    sc_in, W->s_card_w,    W->s_card_b,    W->s_card_rms,    kStemCard,    kCardIn);
    stem_forward(st_weather, sw_in, W->s_weather_w, W->s_weather_b, W->s_weather_rms, kStemWeather, kWeatherIn);

    // 2. Query + Dual FiLM
    alignas(32) float q_norm[kDModel];
    matvec_avx2(q_norm, W->query_w, q_in, W->query_b, kDModel, kStemTotal);
    rms_norm(q_norm, q_norm, W->query_rms, kDModel);

    alignas(32) float film[kFilmTotal];
    if (use_opp_flm) {
        std::memcpy(film, W->film_opp_table + (size_t)ch1 * kFilmTotal, kFilmTotal * sizeof(float));
    } else {
        std::memset(film, 0, kFilmTotal * sizeof(float));
    }

    if (use_weather_flm) {
        bool is_clear = (x_weather_ids[0] == kWeatherNone) && (x_weather_ids[1] == kWeatherNone);
        if (is_clear) {
            for (int i = 0; i < kWeatherDim; ++i) {
                if (x_weather[i] != 0.0f) {
                    is_clear = false;
                    break;
                }
            }
        }
        if (rel_weather) {
            if (!is_clear) {
                alignas(32) float w_delta[kStemWeather];
                for (int i = 0; i < kStemWeather; ++i) w_delta[i] = st_weather[i] - W->weather_ref[i];
                matvec_add_avx2(film, W->film_w_proj_w, w_delta, nullptr, kFilmTotal, kStemWeather);
            }
        } else {
            matvec_add_avx2(film, W->film_w_proj_w, st_weather, W->film_w_proj_b, kFilmTotal, kStemWeather);
        }
    }

    alignas(32) float trunk_cat[kTrunkIn];
    float* q_vec  = trunk_cat;
    float* ca_vec = trunk_cat + kDModel;
    float* mp_vec = ca_vec + kDEnemy;
    float* bc_vec = mp_vec + kDEnemy;

    // FiLM site 0 on query -> SiLU
    const float* g0 = film;
    const float* b0 = film + kDModel;
    for (int i = 0; i < kDModel; ++i) {
        q_vec[i] = silu_f(q_norm[i] * (1.0f + g0[i]) + b0[i]);
    }

    // 3. Enemy Object Attention Pool (0 FLOPs when n_e == 0!)
    int e_idx[kMaxEnemy];
    int n_e = 0;
    for (int j = 0; j < kMaxEnemy; ++j) {
        if (x_obj_e_mask[j]) {
            const float* tok = x_obj_e + (size_t)j * kObjDim;
            if (!filter_vfx || is_tactical_token(tok)) {
                e_idx[n_e++] = j;
            }
        }
    }

    if (n_e == 0) {
        std::memcpy(ca_vec, W->ca_empty, kDEnemy * sizeof(float));
        std::memcpy(mp_vec, W->mp_empty, kDEnemy * sizeof(float));
    } else {
        alignas(32) float et[kMaxEnemy][kDEnemy];
        alignas(32) float et_n[kMaxEnemy][kDEnemy];
        alignas(32) float sa_q[kMaxEnemy][kDObjAttn];
        alignas(32) float sa_k[kMaxEnemy][kDObjAttn];
        alignas(32) float sa_v[kMaxEnemy][kDObjAttn];

        for (int m = 0; m < n_e; ++m) {
            int j = e_idx[m];
            alignas(32) float oi[kObjIn];
            std::memcpy(oi, x_obj_e + (size_t)j * kObjDim, kObjDim * sizeof(float));
            int ea = clamp_i(x_obj_e_act[j], 0, kNObjAct - 1);
            std::memcpy(oi + kObjDim, W->obj_emb + (size_t)ea * kEmbObjAct, kEmbObjAct * sizeof(float));
            stem_forward(et[m], oi, W->en_in_w, W->en_in_b, W->en_in_rms, kDEnemy, kObjIn);
            rms_norm(et_n[m], et[m], W->en_sa_norm, kDEnemy);
            matvec_avx2(sa_q[m], W->en_sa_q, et_n[m], nullptr, kDObjAttn, kDEnemy);
            matvec_avx2(sa_k[m], W->en_sa_k, et_n[m], nullptr, kDObjAttn, kDEnemy);
            matvec_avx2(sa_v[m], W->en_sa_v, et_n[m], nullptr, kDObjAttn, kDEnemy);
        }

        const float scale_e = 1.0f / std::sqrt(static_cast<float>(kEnemyHD));
        for (int m = 0; m < n_e; ++m) {
            alignas(32) float attn_y[kDObjAttn];
            for (int h = 0; h < kEnemyHeads; ++h) {
                int off = h * kEnemyHD;
                float scores[kMaxEnemy];
                float mx = -std::numeric_limits<float>::infinity();
                for (int k = 0; k < n_e; ++k) {
                    float sc = dot_avx2(sa_q[m] + off, sa_k[k] + off, kEnemyHD) * scale_e;
                    scores[k] = sc;
                    if (sc > mx) mx = sc;
                }
                float sum_w = 0.0f;
                for (int k = 0; k < n_e; ++k) {
                    scores[k] = std::exp(scores[k] - mx);
                    sum_w += scores[k];
                }
                float inv_w = 1.0f / sum_w;
                float* yh = attn_y + off;
                std::memset(yh, 0, kEnemyHD * sizeof(float));
                for (int k = 0; k < n_e; ++k) {
                    float w = scores[k] * inv_w;
                    const float* vk = sa_v[k] + off;
                    for (int d = 0; d < kEnemyHD; ++d) yh[d] += w * vk[d];
                }
            }
            matvec_add_avx2(et[m], W->en_sa_o, attn_y, nullptr, kDEnemy, kDObjAttn);
        }

        // Cross-attention `en_ca` + MaxPool `mp`
        alignas(32) float ca_q[kDObjAttn];
        alignas(32) float ca_k[kMaxEnemy][kDObjAttn];
        alignas(32) float ca_v[kMaxEnemy][kDObjAttn];
        matvec_avx2(ca_q, W->en_ca_q, q_vec, nullptr, kDObjAttn, kDModel);

        alignas(32) float mp_raw[kDEnemy];
        std::memcpy(mp_raw, et[0], kDEnemy * sizeof(float));
        for (int m = 0; m < n_e; ++m) {
            if (m > 0) {
                for (int d = 0; d < kDEnemy; ++d) {
                    if (et[m][d] > mp_raw[d]) mp_raw[d] = et[m][d];
                }
            }
            alignas(32) float kv_n[kDEnemy];
            rms_norm(kv_n, et[m], W->en_kv_norm, kDEnemy);
            matvec_avx2(ca_k[m], W->en_ca_k, kv_n, nullptr, kDObjAttn, kDEnemy);
            matvec_avx2(ca_v[m], W->en_ca_v, kv_n, nullptr, kDObjAttn, kDEnemy);
        }

        alignas(32) float ca_y[kDObjAttn];
        for (int h = 0; h < kEnemyHeads; ++h) {
            int off = h * kEnemyHD;
            float scores[kMaxEnemy];
            float mx = -std::numeric_limits<float>::infinity();
            for (int k = 0; k < n_e; ++k) {
                float sc = dot_avx2(ca_q + off, ca_k[k] + off, kEnemyHD) * scale_e;
                scores[k] = sc;
                if (sc > mx) mx = sc;
            }
            float sum_w = 0.0f;
            for (int k = 0; k < n_e; ++k) {
                scores[k] = std::exp(scores[k] - mx);
                sum_w += scores[k];
            }
            float inv_w = 1.0f / sum_w;
            float* yh = ca_y + off;
            std::memset(yh, 0, kEnemyHD * sizeof(float));
            for (int k = 0; k < n_e; ++k) {
                float w = scores[k] * inv_w;
                const float* vk = ca_v[k] + off;
                for (int d = 0; d < kEnemyHD; ++d) yh[d] += w * vk[d];
            }
        }
        alignas(32) float ca_raw[kDEnemy];
        matvec_avx2(ca_raw, W->en_ca_o, ca_y, nullptr, kDEnemy, kDObjAttn);
        rms_norm(ca_vec, ca_raw, W->ln_ca, kDEnemy);
        rms_norm(mp_vec, mp_raw, W->ln_mp, kDEnemy);
    }

    // 4. Own Tactical Object Pool (0 FLOPs when n_b == 0!)
    int b_idx[kMaxOwn];
    int n_b = 0;
    for (int j = 0; j < kMaxOwn; ++j) {
        if (x_obj_b_mask[j]) {
            const float* tok = x_obj_b + (size_t)j * kObjDim;
            if (!filter_vfx || is_tactical_token(tok)) {
                b_idx[n_b++] = j;
            }
        }
    }

    if (n_b == 0) {
        std::memcpy(bc_vec, W->bg_empty, kDBg * sizeof(float));
    } else {
        alignas(32) float bg_q[kDObjAttn];
        alignas(32) float bg_k[kMaxOwn][kDObjAttn];
        alignas(32) float bg_v[kMaxOwn][kDObjAttn];
        matvec_avx2(bg_q, W->bg_ca_q, q_vec, nullptr, kDObjAttn, kDModel);
        for (int m = 0; m < n_b; ++m) {
            int j = b_idx[m];
            alignas(32) float oi[kObjIn];
            std::memcpy(oi, x_obj_b + (size_t)j * kObjDim, kObjDim * sizeof(float));
            int ba = clamp_i(x_obj_b_act[j], 0, kNObjAct - 1);
            std::memcpy(oi + kObjDim, W->obj_emb + (size_t)ba * kEmbObjAct, kEmbObjAct * sizeof(float));
            alignas(32) float bt[kDBg];
            stem_forward(bt, oi, W->bg_in_w, W->bg_in_b, W->bg_in_rms, kDBg, kObjIn);
            matvec_avx2(bg_k[m], W->bg_ca_k, bt, nullptr, kDObjAttn, kDBg);
            matvec_avx2(bg_v[m], W->bg_ca_v, bt, nullptr, kDObjAttn, kDBg);
        }

        const float scale_b = 1.0f / std::sqrt(static_cast<float>(kBgHD));
        alignas(32) float bc_y[kDObjAttn];
        for (int h = 0; h < kBgHeads; ++h) {
            int off = h * kBgHD;
            float scores[kMaxOwn];
            float mx = -std::numeric_limits<float>::infinity();
            for (int k = 0; k < n_b; ++k) {
                float sc = dot_avx2(bg_q + off, bg_k[k] + off, kBgHD) * scale_b;
                scores[k] = sc;
                if (sc > mx) mx = sc;
            }
            float sum_w = 0.0f;
            for (int k = 0; k < n_b; ++k) {
                scores[k] = std::exp(scores[k] - mx);
                sum_w += scores[k];
            }
            float inv_w = 1.0f / sum_w;
            float* yh = bc_y + off;
            std::memset(yh, 0, kBgHD * sizeof(float));
            for (int k = 0; k < n_b; ++k) {
                float w = scores[k] * inv_w;
                const float* vk = bg_v[k] + off;
                for (int d = 0; d < kBgHD; ++d) yh[d] += w * vk[d];
            }
        }
        alignas(32) float bc_raw[kDBg];
        matvec_avx2(bc_raw, W->bg_ca_o, bc_y, nullptr, kDBg, kDObjAttn);
        rms_norm(bc_vec, bc_raw, W->ln_bc, kDBg);
    }

    // 5. Spatial Trunk (trunk_in + 2 FiLM-modulated SwiGLU blocks)
    alignas(32) float h_stream[kDModel];
    matvec_avx2(h_stream, W->trunk_in_w, trunk_cat, W->trunk_in_b, kDModel, kTrunkIn);
    swiglu_block(
        h_stream, W->blk1_norm, W->blk1_w_gate, W->blk1_w_val, W->blk1_w_out,
        film + 1 * 2 * kDModel, film + 1 * 2 * kDModel + kDModel, kDModel, kTrunkFF
    );
    swiglu_block(
        h_stream, W->blk2_norm, W->blk2_w_gate, W->blk2_w_val, W->blk2_w_out,
        film + 2 * 2 * kDModel, film + 2 * 2 * kDModel + kDModel, kDModel, kTrunkFF
    );

    // 6. Temporal Extra injection
    alignas(32) float ex_n[kExtraDim];
    rms_norm(ex_n, x_extra, W->extra_norm, kExtraDim);
    matvec_add_avx2(h_stream, W->extra_w, ex_n, W->extra_b, kDModel, kExtraDim);

    // 7. RG-LRU exact O(1) streaming step
    {
        alignas(32) float x_n[kDModel];
        alignas(32) float xv[kDModel];
        alignas(32) float rv[kDModel];
        alignas(32) float iv[kDModel];
        alignas(32) float gv[kDModel];
        rms_norm(x_n, h_stream, W->rglru_norm, kDModel);
        matvec_avx2(xv, W->rglru_x_w,    x_n, nullptr,         kDModel, kDModel);
        matvec_avx2(rv, W->rglru_r_w,    x_n, W->rglru_r_b,    kDModel, kDModel);
        matvec_avx2(iv, W->rglru_i_w,    x_n, W->rglru_i_b,    kDModel, kDModel);
        matvec_avx2(gv, W->rglru_gate_w, x_n, W->rglru_gate_b, kDModel, kDModel);

        alignas(32) float gated[kDModel];
        for (int d = 0; d < kDModel; ++d) {
            float r = sigmoid_f(rv[d]);
            float ig = sigmoid_f(iv[d]);
            float a_t = std::exp(r * W->rglru_c_log_a[d]);
            float h_new = a_t * st->rglru_h[d] + (1.0f - a_t) * ig * xv[d];
            st->rglru_h[d] = h_new;
            gated[d] = h_new * gelu_exact_f(gv[d]);
        }
        matvec_add_avx2(h_stream, W->rglru_out_w, gated, W->rglru_out_b, kDModel, kDModel);
    }

    // 8. 64-Frame Sliding-Window MHA with RoPE + Ring KV Cache
    {
        alignas(32) float h_n[kDModel];
        alignas(32) float qv[kDModel];
        alignas(32) float kv[kDModel];
        alignas(32) float vv[kDModel];
        rms_norm(h_n, h_stream, W->la_norm, kDModel);
        matvec_avx2(qv, W->la_q_w, h_n, nullptr, kDModel, kDModel);
        matvec_avx2(kv, W->la_k_w, h_n, nullptr, kDModel, kDModel);
        matvec_avx2(vv, W->la_v_w, h_n, nullptr, kDModel, kDModel);

        float pos = static_cast<float>(st->kv_step);
        alignas(32) float r_cos[kRopeHalf];
        alignas(32) float r_sin[kRopeHalf];
        for (int j = 0; j < kRopeHalf; ++j) {
            float ang = pos * W->rope_inv_freq[j];
            r_cos[j] = std::cos(ang);
            r_sin[j] = std::sin(ang);
        }

        int slot = static_cast<int>(st->kv_step % kLocalWin);
        st->kv_valid[slot] = 1;
        for (int h = 0; h < kLocalHeads; ++h) {
            float* qh = qv + h * kLocalHD;
            float* kh = kv + h * kLocalHD;
            float* vh = vv + h * kLocalHD;
            float* kr = st->k_ring[h][slot];
            float* vr = st->v_ring[h][slot];
            for (int j = 0; j < kRopeHalf; ++j) {
                float c = r_cos[j], s = r_sin[j];
                float q1 = qh[j], q2 = qh[j + kRopeHalf];
                qh[j]             = q1 * c - q2 * s;
                qh[j + kRopeHalf] = q1 * s + q2 * c;
                float k1 = kh[j], k2 = kh[j + kRopeHalf];
                kr[j]             = k1 * c - k2 * s;
                kr[j + kRopeHalf] = k1 * s + k2 * c;
            }
            std::memcpy(vr, vh, kLocalHD * sizeof(float));
        }

        // Gather active ring indices once (usually 0..min(kv_step, 63))
        int v_slots[kLocalWin];
        int n_val = 0;
        for (int s = 0; s < kLocalWin; ++s) {
            if (st->kv_valid[s]) v_slots[n_val++] = s;
        }

        const float scale_la = 1.0f / std::sqrt(static_cast<float>(kLocalHD));
        alignas(32) float la_y[kDModel];
        for (int h = 0; h < kLocalHeads; ++h) {
            const float* qh = qv + h * kLocalHD;
            float scores[kLocalWin];
            float mx = -std::numeric_limits<float>::infinity();
            for (int vi = 0; vi < n_val; ++vi) {
                int s = v_slots[vi];
                float sc = dot_avx2(qh, st->k_ring[h][s], kLocalHD) * scale_la;
                scores[vi] = sc;
                if (sc > mx) mx = sc;
            }
            float sum_w = 0.0f;
            for (int vi = 0; vi < n_val; ++vi) {
                scores[vi] = std::exp(scores[vi] - mx);
                sum_w += scores[vi];
            }
            float inv_w = 1.0f / sum_w;
            float* yh = la_y + h * kLocalHD;
            std::memset(yh, 0, kLocalHD * sizeof(float));
            for (int vi = 0; vi < n_val; ++vi) {
                __m256 wv = _mm256_set1_ps(scores[vi] * inv_w);
                const float* vs = st->v_ring[h][v_slots[vi]];
                for (int d = 0; d < kLocalHD; d += 8) {
                    __m256 acc = _mm256_loadu_ps(yh + d);
                    acc = _mm256_fmadd_ps(wv, _mm256_loadu_ps(vs + d), acc);
                    _mm256_storeu_ps(yh + d, acc);
                }
            }
        }
        matvec_add_avx2(h_stream, W->la_o_w, la_y, nullptr, kDModel, kDModel);
        st->kv_step += 1;
    }

    // 9. Temporal SwiGLU FFN + Final RMSNorm
    swiglu_block(
        h_stream, W->temp_norm, W->temp_w_gate, W->temp_w_val, W->temp_w_out,
        nullptr, nullptr, kDModel, kTempFF
    );
    rms_norm(out_core, h_stream, W->final_norm, kDModel);
}

void sample_action_impl(
    const VNextWeights* W,
    const float* core,
    uint64_t& rng,
    float temperature,
    float btn_temp,
    float intent_temp,
    float hold_temp,
    int greedy,
    int charge_lock_btn,
    float charge_continue_threshold,
    int compute_log_prob,
    VNextActionOut* out
) {
    float t_act = temperature > 1e-4f ? temperature : 1e-4f;
    float t_btn = btn_temp    > 1e-4f ? btn_temp    : 1e-4f;
    float t_int = intent_temp > 1e-4f ? intent_temp : 1e-4f;
    float t_hld = hold_temp   > 1e-4f ? hold_temp   : 1e-4f;

    alignas(32) float il[kNIntent];
    alignas(32) float dl[kNDir];
    matvec_avx2(il, W->h_intent_w, core, W->h_intent_b, kNIntent, kDModel);
    matvec_avx2(dl, W->h_dir_w,    core, W->h_dir_b,    kNDir,    kDModel);
    for (int i = 0; i < kNIntent; ++i) il[i] /= t_int;
    il[kInvalidInt] = -1e9f;
    for (int i = 0; i < kNDir; ++i) dl[i] /= t_act;

    bool lock_active = false;
    int cb_safe = clamp_i(charge_lock_btn, 0, kNBtn - 1);
    if (!greedy && charge_lock_btn >= 0) {
        float lp_tmp[kNIntent], p_tmp[kNIntent];
        log_softmax_and_probs(il, lp_tmp, p_tmp, kNIntent);
        float p_i0 = p_tmp[0];
        if (p_i0 >= charge_continue_threshold) {
            int d_star = argmax_f(dl, kNDir);
            float bl_star[kNBtn];
            compute_btn_logits(W, core, d_star, bl_star);
            float p_b_star = sigmoid_f(bl_star[cb_safe] / t_btn);
            if ((p_i0 * p_b_star) >= charge_continue_threshold) {
                lock_active = true;
                for (int i = 0; i < kNIntent; ++i) il[i] = -1e9f;
                il[0] = 0.0f;
            }
        }
    }

    float logp_i[kNIntent], p_i[kNIntent];
    float logp_d[kNDir],    p_d[kNDir];
    log_softmax_and_probs(il, logp_i, p_i, kNIntent);
    log_softmax_and_probs(dl, logp_d, p_d, kNDir);

    int intent  = greedy ? argmax_f(il, kNIntent) : sample_categorical(p_i, kNIntent, rng);
    int raw_dir = greedy ? argmax_f(dl, kNDir)    : sample_categorical(p_d, kNDir, rng);

    float bl[kNBtn];
    compute_btn_logits(W, core, raw_dir, bl);
    for (int k = 0; k < kNBtn; ++k) bl[k] /= t_btn;
    if (lock_active) bl[cb_safe] = 30.0f;

    float p_b[kNBtn], raw_btn[kNBtn];
    for (int k = 0; k < kNBtn; ++k) {
        p_b[k] = sigmoid_f(bl[k]);
        if (greedy) {
            raw_btn[k] = (bl[k] > 0.0f) ? 1.0f : 0.0f;
        } else {
            raw_btn[k] = (rand_uniform01(rng) < p_b[k]) ? 1.0f : 0.0f;
        }
    }

    float tl[kNTrig], logp_t[kNTrig], p_t[kNTrig];
    compute_trig_logits(W, core, intent, tl);
    tl[0] /= t_btn;
    tl[1] /= t_btn;
    log_softmax_and_probs(tl, logp_t, p_t, kNTrig);
    int raw_trig = greedy ? argmax_f(tl, kNTrig) : sample_categorical(p_t, kNTrig, rng);

    bool is_direct = (intent == 0);
    bool is_skill  = is_skill_intent(intent);
    int trig = is_skill ? raw_trig : 0;

    int eff_dir = is_direct ? raw_dir : kMotionFinalDir[intent];
    float eff_btn[kNBtn];
    if (is_direct) {
        std::memcpy(eff_btn, raw_btn, kNBtn * sizeof(float));
    } else if (is_skill) {
        std::memset(eff_btn, 0, kNBtn * sizeof(float));
        eff_btn[1 + trig] = 1.0f;
    } else {
        std::memset(eff_btn, 0, kNBtn * sizeof(float));
    }

    float hl[kNHold], logp_h[kNHold], p_h[kNHold];
    compute_hold_logits(W, core, intent, eff_dir, eff_btn, hl);
    for (int k = 0; k < kNHold; ++k) hl[k] /= t_hld;
    log_softmax_and_probs(hl, logp_h, p_h, kNHold);
    int hold = greedy ? argmax_f(hl, kNHold) : sample_categorical(p_h, kNHold, rng);

    int bmask = 0;
    for (int k = 0; k < kNBtn; ++k) {
        if (eff_btn[k] > 0.5f) bmask |= (1 << k);
    }

    out->intent = intent;
    out->eff_dir = eff_dir;
    out->trig = trig;
    out->hold = hold;
    out->buttons_mask = bmask;
    std::memcpy(out->buttons_vec, eff_btn, kNBtn * sizeof(float));

    if (compute_log_prob) {
        float lp_intent = logp_i[intent];
        float ent_intent = 0.0f;
        for (int i = 0; i < kNIntent; ++i) {
            if (p_i[i] > 0.0f) ent_intent -= p_i[i] * logp_i[i];
        }
        float lp_dir = logp_d[eff_dir];
        float ent_dir = 0.0f;
        for (int i = 0; i < kNDir; ++i) ent_dir -= p_d[i] * logp_d[i];

        float lp_btn = 0.0f, ent_btn = 0.0f;
        for (int k = 0; k < kNBtn; ++k) {
            lp_btn  -= bce_with_logits_f(bl[k], eff_btn[k]);
            ent_btn += bce_with_logits_f(bl[k], p_b[k]);
        }

        float lp_trig = logp_t[trig];
        float ent_trig = -(p_t[0] * logp_t[0] + p_t[1] * logp_t[1]);

        float lp_hold = logp_h[hold];
        float ent_hold = 0.0f;
        for (int k = 0; k < kNHold; ++k) ent_hold -= p_h[k] * logp_h[k];

        out->log_prob = lp_intent + (is_direct ? (lp_dir + lp_btn) : 0.0f) + (is_skill ? lp_trig : 0.0f) + lp_hold;
        out->entropy  = ent_intent + (is_direct ? (ent_dir + ent_btn) : 0.0f) + (is_skill ? ent_trig : 0.0f) + ent_hold;
    } else {
        out->log_prob = 0.0f;
        out->entropy  = 0.0f;
    }
}

} // namespace

extern "C" {

__declspec(dllexport) int32_t vnext_infer_weights_size() {
    return static_cast<int32_t>(sizeof(VNextWeights));
}

__declspec(dllexport) int32_t vnext_infer_state_size() {
    return static_cast<int32_t>(sizeof(VNextStreamState));
}

__declspec(dllexport) uint32_t vnext_infer_magic() {
    return kMagic;
}

__declspec(dllexport) void* vnext_state_create(uint64_t seed) {
    auto* st = new VNextStreamState();
    std::memset(st, 0, sizeof(VNextStreamState));
    st->rng_state = (seed != 0) ? seed : 0x9E3779B97F4A7C15ULL;
    return st;
}

__declspec(dllexport) void vnext_state_destroy(void* ptr) {
    delete static_cast<VNextStreamState*>(ptr);
}

__declspec(dllexport) void vnext_state_reset_match(void* ptr) {
    auto* st = static_cast<VNextStreamState*>(ptr);
    uint64_t saved_rng = st->rng_state;
    std::memset(st, 0, sizeof(VNextStreamState));
    st->rng_state = saved_rng;
}

__declspec(dllexport) void vnext_state_reset_round(void* ptr) {
    auto* st = static_cast<VNextStreamState*>(ptr);
    // Wipes ONLY 64-frame local KV cache, PRESERVING rglru_h opponent memory & rng_state!
    std::memset(st->k_ring, 0, sizeof(st->k_ring));
    std::memset(st->v_ring, 0, sizeof(st->v_ring));
    std::memset(st->kv_valid, 0, sizeof(st->kv_valid));
    st->kv_step = 0;
}

__declspec(dllexport) void vnext_state_get_snapshot(
    const void* ptr,
    float* rglru_h_out,
    float* k_ring_out,
    float* v_ring_out,
    uint8_t* kv_valid_out,
    int64_t* kv_step_out
) {
    const auto* st = static_cast<const VNextStreamState*>(ptr);
    std::memcpy(rglru_h_out, st->rglru_h, sizeof(st->rglru_h));
    std::memcpy(k_ring_out,  st->k_ring,  sizeof(st->k_ring));
    std::memcpy(v_ring_out,  st->v_ring,  sizeof(st->v_ring));
    std::memcpy(kv_valid_out, st->kv_valid, sizeof(st->kv_valid));
    *kv_step_out = st->kv_step;
}

__declspec(dllexport) void vnext_state_set_snapshot(
    void* ptr,
    const float* rglru_h_in,
    const float* k_ring_in,
    const float* v_ring_in,
    const uint8_t* kv_valid_in,
    int64_t kv_step_in
) {
    auto* st = static_cast<VNextStreamState*>(ptr);
    std::memcpy(st->rglru_h,  rglru_h_in,  sizeof(st->rglru_h));
    std::memcpy(st->k_ring,   k_ring_in,   sizeof(st->k_ring));
    std::memcpy(st->v_ring,   v_ring_in,   sizeof(st->v_ring));
    std::memcpy(st->kv_valid, kv_valid_in, sizeof(st->kv_valid));
    st->kv_step = kv_step_in;
}

__declspec(dllexport) int32_t vnext_infer_step_and_act(
    const void* weights_ptr,
    void* state_ptr,
    const float* x_self,
    const float* x_opp,
    const float* x_rel,
    const float* x_card,
    const float* x_weather,
    const int64_t* x_ids,
    const int64_t* x_card_idx,
    const int64_t* x_weather_ids,
    const float* x_obj_e,
    const int64_t* x_obj_e_act,
    const uint8_t* x_obj_e_mask,
    const float* x_obj_b,
    const int64_t* x_obj_b_act,
    const uint8_t* x_obj_b_mask,
    const float* x_extra,
    int32_t skip_action,
    int32_t compute_log_prob,
    int32_t greedy,
    int32_t charge_lock_btn,
    float temperature,
    float btn_temp,
    float intent_temp,
    float hold_temp,
    float charge_continue_threshold,
    float* out_core_opt,
    VNextActionOut* out_action
) {
    const auto* W = static_cast<const VNextWeights*>(weights_ptr);
    if (!W || W->magic != kMagic) return -1;
    auto* st = static_cast<VNextStreamState*>(state_ptr);
    if (!st) return -2;

    alignas(32) float core[kDModel];
    step_features_impl(
        W, st,
        x_self, x_opp, x_rel, x_card, x_weather,
        x_ids, x_card_idx, x_weather_ids,
        x_obj_e, x_obj_e_act, x_obj_e_mask,
        x_obj_b, x_obj_b_act, x_obj_b_mask,
        x_extra, core
    );
    if (out_core_opt != nullptr) {
        std::memcpy(out_core_opt, core, kDModel * sizeof(float));
    }

    if (!skip_action && out_action != nullptr) {
        sample_action_impl(
            W, core, st->rng_state,
            temperature, btn_temp, intent_temp, hold_temp,
            greedy, charge_lock_btn, charge_continue_threshold,
            compute_log_prob, out_action
        );
    } else if (out_action != nullptr) {
        std::memset(out_action, 0, sizeof(VNextActionOut));
    }
    return 0;
}

// Deterministic evaluation helper for unit parity testing against PyTorch `evaluate_actions`
__declspec(dllexport) int32_t vnext_infer_eval_action(
    const void* weights_ptr,
    const float* core,
    int32_t intent,
    int32_t direction,
    const float* buttons,
    int32_t trig,
    int32_t hold,
    int32_t charge_lock_btn,
    float temperature,
    float btn_temp,
    float intent_temp,
    float hold_temp,
    float charge_continue_threshold,
    float* out_log_prob,
    float* out_entropy
) {
    const auto* W = static_cast<const VNextWeights*>(weights_ptr);
    if (!W || W->magic != kMagic) return -1;

    float t_act = temperature > 1e-4f ? temperature : 1e-4f;
    float t_btn = btn_temp    > 1e-4f ? btn_temp    : 1e-4f;
    float t_int = intent_temp > 1e-4f ? intent_temp : 1e-4f;
    float t_hld = hold_temp   > 1e-4f ? hold_temp   : 1e-4f;

    int iy = clamp_i(intent, 0, kNIntent - 1);
    int dy = clamp_i(direction, 0, kNDir - 1);
    int ty = clamp_i(trig, 0, 1);
    int hy = clamp_i(hold, 0, kNHold - 1);

    alignas(32) float il[kNIntent];
    alignas(32) float dl[kNDir];
    matvec_avx2(il, W->h_intent_w, core, W->h_intent_b, kNIntent, kDModel);
    matvec_avx2(dl, W->h_dir_w,    core, W->h_dir_b,    kNDir,    kDModel);
    for (int i = 0; i < kNIntent; ++i) il[i] /= t_int;
    il[kInvalidInt] = -1e9f;
    for (int i = 0; i < kNDir; ++i) dl[i] /= t_act;

    bool lock_active = false;
    int cb_safe = clamp_i(charge_lock_btn, 0, kNBtn - 1);
    if (charge_lock_btn >= 0) {
        float lp_tmp[kNIntent], p_tmp[kNIntent];
        log_softmax_and_probs(il, lp_tmp, p_tmp, kNIntent);
        float p_i0 = p_tmp[0];
        if (p_i0 >= charge_continue_threshold) {
            int d_star = argmax_f(dl, kNDir);
            float bl_star[kNBtn];
            compute_btn_logits(W, core, d_star, bl_star);
            float p_b_star = sigmoid_f(bl_star[cb_safe] / t_btn);
            if ((p_i0 * p_b_star) >= charge_continue_threshold) {
                lock_active = true;
                for (int i = 0; i < kNIntent; ++i) il[i] = -1e9f;
                il[0] = 0.0f;
            }
        }
    }

    float logp_i[kNIntent], p_i[kNIntent];
    float logp_d[kNDir],    p_d[kNDir];
    log_softmax_and_probs(il, logp_i, p_i, kNIntent);
    log_softmax_and_probs(dl, logp_d, p_d, kNDir);

    float bl[kNBtn];
    compute_btn_logits(W, core, dy, bl);
    for (int k = 0; k < kNBtn; ++k) bl[k] /= t_btn;
    if (lock_active) bl[cb_safe] = 30.0f;

    float lp_btn = 0.0f, ent_btn = 0.0f;
    for (int k = 0; k < kNBtn; ++k) {
        float pb = sigmoid_f(bl[k]);
        lp_btn  -= bce_with_logits_f(bl[k], buttons[k]);
        ent_btn += bce_with_logits_f(bl[k], pb);
    }

    float tl[kNTrig], logp_t[kNTrig], p_t[kNTrig];
    compute_trig_logits(W, core, iy, tl);
    tl[0] /= t_btn;
    tl[1] /= t_btn;
    log_softmax_and_probs(tl, logp_t, p_t, kNTrig);

    bool is_direct = (iy == 0);
    bool is_skill  = is_skill_intent(iy);
    int eff_dir = is_direct ? dy : kMotionFinalDir[iy];
    float eff_btn[kNBtn];
    if (is_direct) {
        std::memcpy(eff_btn, buttons, kNBtn * sizeof(float));
    } else if (is_skill) {
        std::memset(eff_btn, 0, kNBtn * sizeof(float));
        eff_btn[1 + ty] = 1.0f;
    } else {
        std::memset(eff_btn, 0, kNBtn * sizeof(float));
    }

    float hl[kNHold], logp_h[kNHold], p_h[kNHold];
    compute_hold_logits(W, core, iy, eff_dir, eff_btn, hl);
    for (int k = 0; k < kNHold; ++k) hl[k] /= t_hld;
    log_softmax_and_probs(hl, logp_h, p_h, kNHold);

    float ent_i = 0.0f;
    for (int i = 0; i < kNIntent; ++i) if (p_i[i] > 0.0f) ent_i -= p_i[i] * logp_i[i];
    float ent_d = 0.0f;
    for (int i = 0; i < kNDir; ++i) ent_d -= p_d[i] * logp_d[i];
    float ent_t = -(p_t[0] * logp_t[0] + p_t[1] * logp_t[1]);
    float ent_h = 0.0f;
    for (int k = 0; k < kNHold; ++k) ent_h -= p_h[k] * logp_h[k];

    *out_log_prob = logp_i[iy] + (is_direct ? (logp_d[dy] + lp_btn) : 0.0f) + (is_skill ? logp_t[ty] : 0.0f) + logp_h[hy];
    *out_entropy  = ent_i + (is_direct ? (ent_d + ent_btn) : 0.0f) + (is_skill ? ent_t : 0.0f) + ent_h;
    return 0;
}

} // extern "C"
