// SokuFastInfer.cpp
// Pure C++ AVX2+FMA3 Zero-Allocation Streaming Inference Engine for KeyframeActorCritic
// Matches PyTorch KeyframeActorCritic.distribution() to ~1e-6 float32 parity!
// Zero PyTorch dependency in worker processes -> instant boot, L2/L3-cache pinned on 9800X3D!
//
// Build (MSVC x64):
//   cl /O2 /Ob2 /Oi /Ot /arch:AVX2 /LD /EHsc SokuFastInfer.cpp /Fe:SokuFastInfer.dll

#include <immintrin.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <limits>

namespace {

constexpr int kStateContDim = 18;
constexpr int kOptContDim = 4;
constexpr int kMaxObjs = 3;
constexpr int kObjNumDim = 8;
constexpr int kTacticalDim = 9;
constexpr int kFeatDim = 228;
constexpr int kHidDim = 256;
constexpr int kObjInDim = 48;
constexpr int kObjHidDim = 64;
constexpr int kObjOutDim = 128;
constexpr int kFusionInDim = 768;
constexpr int kFusionDim = 1024;
constexpr int kNumActions = 93;
constexpr int kNumBlocks = 6;
constexpr int kDilations[kNumBlocks] = {1, 2, 4, 8, 16, 32};
constexpr int kNumCharSlots = 21;    // 0..19 SokuLib chars + 20 = UNKNOWN
constexpr int kUnknownCharId = 20;

constexpr int kActVocab = 2048;      // SafeEmbedding rows = 2050
constexpr int kBlkVocab = 512;       // SafeEmbedding rows = 514
constexpr int kWthVocab = 9;         // SafeEmbedding rows = 11
constexpr int kPrevActRows = 2049;   // Embedding(2049, 32)
constexpr int kSkillRows = 4;        // Embedding(4, 8)
constexpr float kLnEps = 1e-5f;

// Exact 552-byte struct matching SokuFastObs.cpp & Python OBS_DTYPE!
#pragma pack(push, 1)
struct ObsFrame {
    float state_continuous[18];
    float state_optional_continuous[4];
    float self_object_numerical[3][8];
    float opponent_object_numerical[3][8];
    float tactical_state[9];
    float game_action_age[1];
    int64_t state_categorical[5];
    int64_t self_object_categorical[3][2];
    int64_t opponent_object_categorical[3][2];
    int64_t self_skill_categorical[4];
    int64_t opponent_skill_categorical[4];
    int64_t previous_game_action;
    uint8_t state_optional_mask[4];
    uint8_t self_object_mask[3];
    uint8_t opponent_object_mask[3];
    uint8_t self_skill_mask[4];
    uint8_t opponent_skill_mask[4];
    uint8_t opponent_char_id;          // byte 546: control-layer validated 0..19 or 20=UNKNOWN!
    uint8_t _pad[5];
};
#pragma pack(pop)
static_assert(sizeof(ObsFrame) == 552, "ObsFrame must be 552 bytes");

struct ConvWeights {
    // Stored as W0 [256, 256] (kernel index 0 = prev_d) and W1 [256, 256] (kernel index 1 = cur)
    float w0[kHidDim * kHidDim];
    float w1[kHidDim * kHidDim];
    float bias[kHidDim];
};

struct LnWeights {
    float weight[kHidDim];
    float bias[kHidDim];
};

struct BlockWeights {
    ConvWeights conv1;
    LnWeights norm1;
    ConvWeights conv2;
    LnWeights norm2;
};

// Flat POD weight blob (~12.00 MB) — directly mappable in Shared Memory across all workers!
struct ActorWeights {
    uint32_t magic;    // 0x53464931 ("SFI1")
    uint32_t version;  // Monotonic weight version for automatic cache invalidation

    // CurrentStateEncoder embeddings
    float cur_act_emb[2050 * 32];
    float cur_blk_emb[514 * 8];
    float cur_wth_emb[11 * 8];
    float cur_prev_emb[2049 * 32];
    float cur_skill_emb[4][4 * 8];

    // CurrentStateEncoder linear+LN (228 -> 256)
    float cur_lin_w[kHidDim * kFeatDim];
    float cur_lin_b[kHidDim];
    float cur_ln_w[kHidDim];
    float cur_ln_b[kHidDim];

    // ObjectSetEncoder embeddings & 2-layer MLP (48 -> 64 -> 64)
    float obj_self_act_emb[2050 * 32];
    float obj_opp_act_emb[2050 * 32];
    float obj_self_blk_emb[514 * 8];
    float obj_opp_blk_emb[514 * 8];
    float obj_l1_w[kObjHidDim * kObjInDim];
    float obj_l1_b[kObjHidDim];
    float obj_ln1_w[kObjHidDim];
    float obj_ln1_b[kObjHidDim];
    float obj_l2_w[kObjHidDim * kObjHidDim];
    float obj_l2_b[kObjHidDim];
    float obj_ln2_w[kObjHidDim];
    float obj_ln2_b[kObjHidDim];

    // TCN projection (228 -> 256) + stem + 6 residual blocks
    float tcn_proj_w[kHidDim * kFeatDim];
    float tcn_proj_b[kHidDim];
    float tcn_proj_ln_w[kHidDim];
    float tcn_proj_ln_b[kHidDim];

    ConvWeights tcn_stem;
    LnWeights tcn_stem_ln;
    BlockWeights tcn_blocks[kNumBlocks];

    // Fusion (768 -> 1024 + LN + SiLU)
    float fusion_w[kFusionDim * kFusionInDim];
    float fusion_b[kFusionDim];
    float fusion_ln_w[kFusionDim];
    float fusion_ln_b[kFusionDim];

    // Actor head (1024 -> 93)
    float actor_w[kNumActions * kFusionDim];
    float actor_b[kNumActions];

    // Zero-Init Opponent-Character FiLM Conditioning (21 x 1024 gamma & beta)
    float char_gamma[kNumCharSlots * kFusionDim];
    float char_beta[kNumCharSlots * kFusionDim];
};

// Per-worker L2-cache-resident streaming state (~132 KB)
struct InferState {
    uint32_t last_weight_version;
    int has_logits;
    float last_logits[kNumActions];

    // O(1) power-of-2 ring buffers (zero memmove!)
    float stem_buf[1][kHidDim];
    int stem_head;

    float b0_c1[1][kHidDim],  b0_c2[1][kHidDim];   int b0_h1, b0_h2;
    float b1_c1[2][kHidDim],  b1_c2[2][kHidDim];   int b1_h1, b1_h2;
    float b2_c1[4][kHidDim],  b2_c2[4][kHidDim];   int b2_h1, b2_h2;
    float b3_c1[8][kHidDim],  b3_c2[8][kHidDim];   int b3_h1, b3_h2;
    float b4_c1[16][kHidDim], b4_c2[16][kHidDim];  int b4_h1, b4_h2;
    float b5_c1[32][kHidDim], b5_c2[32][kHidDim];  int b5_h1, b5_h2;

    float* c1_ptrs[kNumBlocks];
    float* c2_ptrs[kNumBlocks];
    int* h1_ptrs[kNumBlocks];
    int* h2_ptrs[kNumBlocks];
};

inline void init_state_ptrs(InferState* st) {
    st->c1_ptrs[0] = &st->b0_c1[0][0]; st->c2_ptrs[0] = &st->b0_c2[0][0]; st->h1_ptrs[0] = &st->b0_h1; st->h2_ptrs[0] = &st->b0_h2;
    st->c1_ptrs[1] = &st->b1_c1[0][0]; st->c2_ptrs[1] = &st->b1_c2[0][0]; st->h1_ptrs[1] = &st->b1_h1; st->h2_ptrs[1] = &st->b1_h2;
    st->c1_ptrs[2] = &st->b2_c1[0][0]; st->c2_ptrs[2] = &st->b2_c2[0][0]; st->h1_ptrs[2] = &st->b2_h1; st->h2_ptrs[2] = &st->b2_h2;
    st->c1_ptrs[3] = &st->b3_c1[0][0]; st->c2_ptrs[3] = &st->b3_c2[0][0]; st->h1_ptrs[3] = &st->b3_h1; st->h2_ptrs[3] = &st->b3_h2;
    st->c1_ptrs[4] = &st->b4_c1[0][0]; st->c2_ptrs[4] = &st->b4_c2[0][0]; st->h1_ptrs[4] = &st->b4_h1; st->h2_ptrs[4] = &st->b4_h2;
    st->c1_ptrs[5] = &st->b5_c1[0][0]; st->c2_ptrs[5] = &st->b5_c2[0][0]; st->h1_ptrs[5] = &st->b5_h1; st->h2_ptrs[5] = &st->b5_h2;
}

inline void reset_state_caches(InferState* st) {
    std::memset(st->stem_buf, 0, sizeof(st->stem_buf)); st->stem_head = 0;
    std::memset(st->b0_c1, 0, sizeof(st->b0_c1)); std::memset(st->b0_c2, 0, sizeof(st->b0_c2)); st->b0_h1 = st->b0_h2 = 0;
    std::memset(st->b1_c1, 0, sizeof(st->b1_c1)); std::memset(st->b1_c2, 0, sizeof(st->b1_c2)); st->b1_h1 = st->b1_h2 = 0;
    std::memset(st->b2_c1, 0, sizeof(st->b2_c1)); std::memset(st->b2_c2, 0, sizeof(st->b2_c2)); st->b2_h1 = st->b2_h2 = 0;
    std::memset(st->b3_c1, 0, sizeof(st->b3_c1)); std::memset(st->b3_c2, 0, sizeof(st->b3_c2)); st->b3_h1 = st->b3_h2 = 0;
    std::memset(st->b4_c1, 0, sizeof(st->b4_c1)); std::memset(st->b4_c2, 0, sizeof(st->b4_c2)); st->b4_h1 = st->b4_h2 = 0;
    std::memset(st->b5_c1, 0, sizeof(st->b5_c1)); std::memset(st->b5_c2, 0, sizeof(st->b5_c2)); st->b5_h1 = st->b5_h2 = 0;
    st->has_logits = 0;
}

inline int safe_idx(int64_t id, int vocab) {
    if (id == -1) return vocab + 1;
    if (id < 0 || id >= vocab) return vocab;
    return static_cast<int>(id);
}

inline float hsum256_ps(__m256 v) {
    __m128 vlow = _mm256_castps256_ps128(v);
    __m128 vhigh = _mm256_extractf128_ps(v, 1);
    vlow = _mm_add_ps(vlow, vhigh);
    __m128 shuf = _mm_movehdup_ps(vlow);
    __m128 sums = _mm_add_ps(vlow, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}

// 4-row unrolled AVX2+FMA3 matrix-vector multiply: y[out] = W[out, in] * x[in] + b[out]
// (in must be >= 8; handles arbitrary tail cleanly)
inline void gemv_avx2(const float* __restrict W, const float* __restrict b,
                      const float* __restrict x, float* __restrict y,
                      int out_dim, int in_dim) {
    const int in8 = in_dim & ~7;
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
        for (int c = 0; c < in8; c += 8) {
            __m256 vx = _mm256_loadu_ps(x + c);
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + c), vx, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + c), vx, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + c), vx, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + c), vx, a3);
        }
        float s0 = hsum256_ps(a0) + b[r + 0];
        float s1 = hsum256_ps(a1) + b[r + 1];
        float s2 = hsum256_ps(a2) + b[r + 2];
        float s3 = hsum256_ps(a3) + b[r + 3];
        for (int c = in8; c < in_dim; ++c) {
            float xv = x[c];
            s0 += w0[c] * xv;
            s1 += w1[c] * xv;
            s2 += w2[c] * xv;
            s3 += w3[c] * xv;
        }
        y[r + 0] = s0;
        y[r + 1] = s1;
        y[r + 2] = s2;
        y[r + 3] = s3;
    }
    for (; r < out_dim; ++r) {
        const float* w0 = W + (size_t)r * in_dim;
        __m256 a0 = _mm256_setzero_ps();
        for (int c = 0; c < in8; c += 8) {
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + c), _mm256_loadu_ps(x + c), a0);
        }
        float s0 = hsum256_ps(a0) + b[r];
        for (int c = in8; c < in_dim; ++c) s0 += w0[c] * x[c];
        y[r] = s0;
    }
}

// Specialized fused 2-term causal conv GEMV (ZERO concat buffer!):
// y[256] = W0[256, 256] * x_prev[256] + W1[256, 256] * x_cur[256] + b[256]
inline void conv_gemv_256_avx2(const ConvWeights& cw,
                               const float* __restrict x_prev,
                               const float* __restrict x_cur,
                               float* __restrict y) {
    for (int r = 0; r < kHidDim; r += 4) {
        const float* w0_0 = cw.w0 + (size_t)(r + 0) * kHidDim;
        const float* w0_1 = cw.w0 + (size_t)(r + 1) * kHidDim;
        const float* w0_2 = cw.w0 + (size_t)(r + 2) * kHidDim;
        const float* w0_3 = cw.w0 + (size_t)(r + 3) * kHidDim;
        const float* w1_0 = cw.w1 + (size_t)(r + 0) * kHidDim;
        const float* w1_1 = cw.w1 + (size_t)(r + 1) * kHidDim;
        const float* w1_2 = cw.w1 + (size_t)(r + 2) * kHidDim;
        const float* w1_3 = cw.w1 + (size_t)(r + 3) * kHidDim;

        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();

        for (int c = 0; c < kHidDim; c += 8) {
            __m256 vp = _mm256_loadu_ps(x_prev + c);
            __m256 vc = _mm256_loadu_ps(x_cur + c);
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0_0 + c), vp, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w0_1 + c), vp, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w0_2 + c), vp, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(w0_3 + c), vp, a3);
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w1_0 + c), vc, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1_1 + c), vc, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w1_2 + c), vc, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(w1_3 + c), vc, a3);
        }
        y[r + 0] = hsum256_ps(a0) + cw.bias[r + 0];
        y[r + 1] = hsum256_ps(a1) + cw.bias[r + 1];
        y[r + 2] = hsum256_ps(a2) + cw.bias[r + 2];
        y[r + 3] = hsum256_ps(a3) + cw.bias[r + 3];
    }
}

inline float silu_f(float x) {
    return x / (1.0f + std::exp(-x));
}

inline void layernorm_inplace(float* __restrict x, const float* __restrict w, const float* __restrict b, int dim, bool apply_silu) {
    __m256 vsum = _mm256_setzero_ps();
    for (int i = 0; i < dim; i += 8) {
        vsum = _mm256_add_ps(vsum, _mm256_loadu_ps(x + i));
    }
    const float mean = hsum256_ps(vsum) / static_cast<float>(dim);
    const __m256 vmean = _mm256_set1_ps(mean);
    __m256 vvar = _mm256_setzero_ps();
    for (int i = 0; i < dim; i += 8) {
        __m256 d = _mm256_sub_ps(_mm256_loadu_ps(x + i), vmean);
        vvar = _mm256_fmadd_ps(d, d, vvar);
    }
    const float inv_std = 1.0f / std::sqrt(hsum256_ps(vvar) / static_cast<float>(dim) + kLnEps);
    if (!apply_silu) {
        const __m256 vinv = _mm256_set1_ps(inv_std);
        for (int i = 0; i < dim; i += 8) {
            __m256 d = _mm256_sub_ps(_mm256_loadu_ps(x + i), vmean);
            __m256 n = _mm256_mul_ps(d, vinv);
            __m256 y = _mm256_fmadd_ps(n, _mm256_loadu_ps(w + i), _mm256_loadu_ps(b + i));
            _mm256_storeu_ps(x + i, y);
        }
    } else {
        for (int i = 0; i < dim; ++i) {
            float v = (x[i] - mean) * inv_std * w[i] + b[i];
            x[i] = silu_f(v);
        }
    }
}

inline void layernorm_residual_silu(float* __restrict res, const float* __restrict x,
                                    const float* __restrict w, const float* __restrict b, int dim) {
    __m256 vsum = _mm256_setzero_ps();
    for (int i = 0; i < dim; i += 8) vsum = _mm256_add_ps(vsum, _mm256_loadu_ps(x + i));
    const float mean = hsum256_ps(vsum) / static_cast<float>(dim);
    const __m256 vmean = _mm256_set1_ps(mean);
    __m256 vvar = _mm256_setzero_ps();
    for (int i = 0; i < dim; i += 8) {
        __m256 d = _mm256_sub_ps(_mm256_loadu_ps(x + i), vmean);
        vvar = _mm256_fmadd_ps(d, d, vvar);
    }
    const float inv_std = 1.0f / std::sqrt(hsum256_ps(vvar) / static_cast<float>(dim) + kLnEps);
    for (int i = 0; i < dim; ++i) {
        float n = (x[i] - mean) * inv_std * w[i] + b[i];
        res[i] = silu_f(res[i] + n);
    }
}

inline void build_state_features(const ObsFrame& f, const ActorWeights& W, float out[kFeatDim]) {
    float* p = out;
    // 1. state_continuous [18] + tactical_state [9]
    std::memcpy(p, f.state_continuous, 18 * sizeof(float)); p += 18;
    std::memcpy(p, f.tactical_state, 9 * sizeof(float)); p += 9;

    // 2. action/block/action/block/weather embeddings [32 + 8 + 32 + 8 + 8 = 88]
    std::memcpy(p, W.cur_act_emb + safe_idx(f.state_categorical[0], kActVocab) * 32, 32 * sizeof(float)); p += 32;
    std::memcpy(p, W.cur_blk_emb + safe_idx(f.state_categorical[1], kBlkVocab) * 8, 8 * sizeof(float)); p += 8;
    std::memcpy(p, W.cur_act_emb + safe_idx(f.state_categorical[2], kActVocab) * 32, 32 * sizeof(float)); p += 32;
    std::memcpy(p, W.cur_blk_emb + safe_idx(f.state_categorical[3], kBlkVocab) * 8, 8 * sizeof(float)); p += 8;
    std::memcpy(p, W.cur_wth_emb + safe_idx(f.state_categorical[4], kWthVocab) * 8, 8 * sizeof(float)); p += 8;

    // 3. ResourceEncoder: self 4 slots + opponent 4 slots, each [emb(8), mask(1)] = 72
    for (int slot = 0; slot < 4; ++slot) {
        if (f.self_skill_mask[slot]) {
            int v = static_cast<int>(f.self_skill_categorical[slot]);
            if (v < 0 || v >= kSkillRows) v = 0;
            std::memcpy(p, W.cur_skill_emb[slot] + v * 8, 8 * sizeof(float));
            p[8] = 1.0f;
        } else {
            std::memset(p, 0, 9 * sizeof(float));
        }
        p += 9;
    }
    for (int slot = 0; slot < 4; ++slot) {
        if (f.opponent_skill_mask[slot]) {
            int v = static_cast<int>(f.opponent_skill_categorical[slot]);
            if (v < 0 || v >= kSkillRows) v = 0;
            std::memcpy(p, W.cur_skill_emb[slot] + v * 8, 8 * sizeof(float));
            p[8] = 1.0f;
        } else {
            std::memset(p, 0, 9 * sizeof(float));
        }
        p += 9;
    }

    // 4. previous_game_action [32]
    int prev_id = static_cast<int>(f.previous_game_action);
    if (prev_id < 0 || prev_id >= kPrevActRows) prev_id = kPrevActRows - 1;
    std::memcpy(p, W.cur_prev_emb + prev_id * 32, 32 * sizeof(float)); p += 32;

    // 5. game_action_age [1] + optional_continuous [4] + optional_mask [4]
    *p++ = f.game_action_age[0];
    std::memcpy(p, f.state_optional_continuous, 4 * sizeof(float)); p += 4;
    for (int i = 0; i < 4; ++i) *p++ = f.state_optional_mask[i] ? 1.0f : 0.0f;
}

inline void encode_objects_side(const float num[3][8], const int64_t cat[3][2], const uint8_t mask[3],
                                const float* act_emb, const float* blk_emb, const ActorWeights& W,
                                float out[kObjOutDim]) {
    float sum_v[kObjHidDim];
    float max_v[kObjHidDim];
    std::memset(sum_v, 0, sizeof(sum_v));
    for (int i = 0; i < kObjHidDim; ++i) max_v[i] = -std::numeric_limits<float>::max();

    int cnt = 0;
    float in48[kObjInDim];
    float h1[kObjHidDim];
    float h2[kObjHidDim];

    for (int j = 0; j < kMaxObjs; ++j) {
        if (!mask[j]) continue;
        ++cnt;
        std::memcpy(in48, num[j], 8 * sizeof(float));
        std::memcpy(in48 + 8, act_emb + safe_idx(cat[j][0], kActVocab) * 32, 32 * sizeof(float));
        std::memcpy(in48 + 40, blk_emb + safe_idx(cat[j][1], kBlkVocab) * 8, 8 * sizeof(float));

        gemv_avx2(W.obj_l1_w, W.obj_l1_b, in48, h1, kObjHidDim, kObjInDim);
        layernorm_inplace(h1, W.obj_ln1_w, W.obj_ln1_b, kObjHidDim, true);
        gemv_avx2(W.obj_l2_w, W.obj_l2_b, h1, h2, kObjHidDim, kObjHidDim);
        layernorm_inplace(h2, W.obj_ln2_w, W.obj_ln2_b, kObjHidDim, true);

        for (int i = 0; i < kObjHidDim; ++i) {
            sum_v[i] += h2[i];
            if (h2[i] > max_v[i]) max_v[i] = h2[i];
        }
    }

    if (cnt == 0) {
        std::memset(out, 0, kObjOutDim * sizeof(float));
    } else {
        const float inv = 1.0f / static_cast<float>(cnt);
        for (int i = 0; i < kObjHidDim; ++i) {
            out[i] = sum_v[i] * inv;
            out[kObjHidDim + i] = max_v[i];
        }
    }
}

inline uint64_t xorshift64star(uint64_t& s) {
    if (s == 0) s = 0x9E3779B97F4A7C15ULL;
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    return s * 2685821657736338717ULL;
}

} // namespace

extern "C" {

__declspec(dllexport) int soku_infer_weights_size() {
    return static_cast<int>(sizeof(ActorWeights));
}

__declspec(dllexport) void* soku_infer_create_state() {
    auto* st = new InferState();
    init_state_ptrs(st);
    st->last_weight_version = 0xFFFFFFFFu;
    reset_state_caches(st);
    return st;
}

__declspec(dllexport) void soku_infer_destroy_state(void* ptr) {
    delete reinterpret_cast<InferState*>(ptr);
}

__declspec(dllexport) void soku_infer_reset_state(void* ptr) {
    if (!ptr) return;
    reset_state_caches(reinterpret_cast<InferState*>(ptr));
}

__declspec(dllexport) int soku_infer_step(
    void* state_ptr,
    const void* weights_ptr,
    const void* frames_ptr,
    int num_frames,
    int reset_cache,
    const uint8_t* mask93,
    int greedy,
    float temperature,
    uint64_t* rng_state,
    int* out_action,
    float* out_logp,
    float* out_logits_opt
) {
    if (!state_ptr || !weights_ptr || !mask93 || !out_action || !out_logp) return -1;
    auto* st = reinterpret_cast<InferState*>(state_ptr);
    const auto* W = reinterpret_cast<const ActorWeights*>(weights_ptr);
    if (W->magic != 0x53464931u) return -2;

    if (reset_cache || st->last_weight_version != W->version) {
        reset_state_caches(st);
        st->last_weight_version = W->version;
    }

    if (frames_ptr && num_frames > 0) {
        const auto* frames = reinterpret_cast<const ObsFrame*>(frames_ptr);
        alignas(32) float feat_last[kFeatDim];
        alignas(32) float val[kHidDim];
        alignas(32) float tmp[kHidDim];
        alignas(32) float t1[kHidDim];
        alignas(32) float t2[kHidDim];

        for (int t = 0; t < num_frames; ++t) {
            build_state_features(frames[t], *W, feat_last);

            // TCN projection (228 -> 256 + LN + SiLU)
            gemv_avx2(W->tcn_proj_w, W->tcn_proj_b, feat_last, val, kHidDim, kFeatDim);
            layernorm_inplace(val, W->tcn_proj_ln_w, W->tcn_proj_ln_b, kHidDim, true);

            // TCN stem (delay = 1)
            conv_gemv_256_avx2(W->tcn_stem, st->stem_buf[0], val, tmp);
            std::memcpy(st->stem_buf[0], val, kHidDim * sizeof(float));
            layernorm_residual_silu(val, tmp, W->tcn_stem_ln.weight, W->tcn_stem_ln.bias, kHidDim);

            // 6 CausalResidualBlocks (dilations 1, 2, 4, 8, 16, 32)
            for (int b = 0; b < kNumBlocks; ++b) {
                const int d = kDilations[b];
                const int d_mask = d - 1;
                const BlockWeights& bw = W->tcn_blocks[b];

                int h1 = *st->h1_ptrs[b];
                float* p1 = st->c1_ptrs[b] + (size_t)h1 * kHidDim;
                conv_gemv_256_avx2(bw.conv1, p1, val, t1);
                std::memcpy(p1, val, kHidDim * sizeof(float));
                *st->h1_ptrs[b] = (h1 + 1) & d_mask;
                layernorm_inplace(t1, bw.norm1.weight, bw.norm1.bias, kHidDim, true);

                int h2 = *st->h2_ptrs[b];
                float* p2 = st->c2_ptrs[b] + (size_t)h2 * kHidDim;
                conv_gemv_256_avx2(bw.conv2, p2, t1, t2);
                std::memcpy(p2, t1, kHidDim * sizeof(float));
                *st->h2_ptrs[b] = (h2 + 1) & d_mask;
                layernorm_residual_silu(val, t2, bw.norm2.weight, bw.norm2.bias, kHidDim);
            }
        }

        // Last-frame current_encoder + object_encoder + fusion + actor
        alignas(32) float concat768[kFusionInDim];
        // [0..256): current_encoder(feat_last)
        gemv_avx2(W->cur_lin_w, W->cur_lin_b, feat_last, concat768, kHidDim, kFeatDim);
        layernorm_inplace(concat768, W->cur_ln_w, W->cur_ln_b, kHidDim, true);
        // [256..512): temporal_last
        std::memcpy(concat768 + 256, val, kHidDim * sizeof(float));
        // [512..640): self objects, [640..768): opponent objects
        const ObsFrame& flast = frames[num_frames - 1];
        encode_objects_side(flast.self_object_numerical, flast.self_object_categorical, flast.self_object_mask,
                            W->obj_self_act_emb, W->obj_self_blk_emb, *W, concat768 + 512);
        encode_objects_side(flast.opponent_object_numerical, flast.opponent_object_categorical, flast.opponent_object_mask,
                            W->obj_opp_act_emb, W->obj_opp_blk_emb, *W, concat768 + 640);

        // Fusion (768 -> 1024 + LN + Opponent-Char FiLM + SiLU)
        alignas(32) float enc1024[kFusionDim];
        gemv_avx2(W->fusion_w, W->fusion_b, concat768, enc1024, kFusionDim, kFusionInDim);
        layernorm_inplace(enc1024, W->fusion_ln_w, W->fusion_ln_b, kFusionDim, false);
        int cid = static_cast<int>(flast.opponent_char_id);
        if (cid < 0 || cid >= kNumCharSlots) cid = kUnknownCharId;
        const float* cg = W->char_gamma + static_cast<size_t>(cid) * kFusionDim;
        const float* cb = W->char_beta  + static_cast<size_t>(cid) * kFusionDim;
        for (int i = 0; i < kFusionDim; ++i) {
            enc1024[i] = silu_f(enc1024[i] * (1.0f + cg[i]) + cb[i]);
        }

        // Actor head (1024 -> 93)
        gemv_avx2(W->actor_w, W->actor_b, enc1024, st->last_logits, kNumActions, kFusionDim);
        st->has_logits = 1;
    }

    if (!st->has_logits) return -3;

    if (out_logits_opt) {
        std::memcpy(out_logits_opt, st->last_logits, kNumActions * sizeof(float));
    }

    const float inv_t = 1.0f / (temperature > 1e-4f ? temperature : 1e-4f);
    float scaled[kNumActions];
    float max_v = -1e30f;
    int best_idx = 0;
    for (int i = 0; i < kNumActions; ++i) {
        if (mask93[i]) {
            float v = st->last_logits[i] * inv_t;
            scaled[i] = v;
            if (v > max_v) {
                max_v = v;
                best_idx = i;
            }
        } else {
            scaled[i] = -1e30f;
        }
    }

    double sum_exp = 0.0;
    float probs[kNumActions];
    for (int i = 0; i < kNumActions; ++i) {
        if (mask93[i]) {
            float e = std::exp(scaled[i] - max_v);
            probs[i] = e;
            sum_exp += static_cast<double>(e);
        } else {
            probs[i] = 0.0f;
        }
    }
    const float log_z = max_v + static_cast<float>(std::log(sum_exp > 1e-30 ? sum_exp : 1e-30));

    int chosen = best_idx;
    if (!greedy) {
        uint64_t r = rng_state ? xorshift64star(*rng_state) : 0x123456789ABCDEFULL;
        double u = (static_cast<double>(r >> 11) * (1.0 / 9007199254740992.0)) * sum_exp;
        double acc = 0.0;
        for (int i = 0; i < kNumActions; ++i) {
            if (!mask93[i]) continue;
            acc += static_cast<double>(probs[i]);
            if (acc >= u) {
                chosen = i;
                break;
            }
        }
    }

    *out_action = chosen;
    *out_logp = scaled[chosen] - log_z;
    return 0;
}

} // extern "C"
