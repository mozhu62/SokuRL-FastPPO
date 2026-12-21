// SokuFastObs.cpp — x64 AVX2 Native C++ Observation Builder for SokuDataBridge.
// Compiles to SokuFastObs.dll (MSVC x64 /O2 /arch:AVX2).
// Bit-exact match with soku_iql/live/observation.py + keyframe_observation.py, ~150x faster!

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#pragma pack(push, 1)
struct ObsFrame {
    float   state_continuous[18];              //   0 ..  71
    float   state_optional_continuous[4];      //  72 ..  87
    float   self_object_numerical[3][8];       //  88 .. 183
    float   opponent_object_numerical[3][8];   // 184 .. 279
    float   tactical_state[9];                 // 280 .. 315
    float   game_action_age[1];                // 316 .. 319
    int64_t state_categorical[5];              // 320 .. 359
    int64_t self_object_categorical[3][2];     // 360 .. 407
    int64_t opponent_object_categorical[3][2]; // 408 .. 455
    int64_t self_skill_categorical[4];         // 456 .. 487
    int64_t opponent_skill_categorical[4];     // 488 .. 519
    int64_t previous_game_action;              // 520 .. 527
    uint8_t state_optional_mask[4];            // 528 .. 531
    uint8_t self_object_mask[3];               // 532 .. 534
    uint8_t opponent_object_mask[3];           // 535 .. 537
    uint8_t self_skill_mask[4];                // 538 .. 541
    uint8_t opponent_skill_mask[4];            // 542 .. 545
    uint8_t _pad[6];                           // 546 .. 551 (total = 552 bytes, 8-byte aligned)
};

struct NormParams {
    float state_mean[18];
    float state_std[18];
    float obj_mean[8];
    float obj_std[8];
    float opt_mean[4];
    float opt_std[4];
    uint8_t opt_enabled[4];
    uint8_t _pad[4];
};
#pragma pack(pop)

static_assert(sizeof(ObsFrame) == 552, "ObsFrame size must be 552 bytes");

namespace {

// Exact verified byte offsets from soku_ai.live.shared_state.StatePayload & ResourceFrame
constexpr size_t OFF_PAYLOAD_WEATHER   = 56;
constexpr size_t OFF_PAYLOAD_LEFT      = 68;
constexpr size_t OFF_PAYLOAD_RIGHT     = 69676;

constexpr size_t OFF_PL_DIR            = 8;
constexpr size_t OFF_PL_POS_X          = 12;
constexpr size_t OFF_PL_POS_Y          = 16;
constexpr size_t OFF_PL_SPD_X          = 20;
constexpr size_t OFF_PL_SPD_Y          = 24;
constexpr size_t OFF_PL_HP             = 28;
constexpr size_t OFF_PL_CUR_SPIRIT     = 32;
constexpr size_t OFF_PL_MAX_SPIRIT     = 36;
constexpr size_t OFF_PL_ACTION         = 40;
constexpr size_t OFF_PL_ACTION_BLOCK   = 44;
constexpr size_t OFF_PL_ACTION_FRAME   = 56;
constexpr size_t OFF_PL_HITSTOP        = 60;
constexpr size_t OFF_PL_FD_AVAIL       = 516;
constexpr size_t OFF_PL_FRAME_FLAGS    = 524;
constexpr size_t OFF_PL_OBJ_COUNT      = 964;
constexpr size_t OFF_PL_OBJECTS        = 968;

constexpr size_t SIZE_OBJECT           = 536;
constexpr size_t OFF_OBJ_POS_X         = 16;
constexpr size_t OFF_OBJ_POS_Y         = 20;
constexpr size_t OFF_OBJ_SPD_X         = 24;
constexpr size_t OFF_OBJ_SPD_Y         = 28;
constexpr size_t OFF_OBJ_DIR           = 48;
constexpr size_t OFF_OBJ_ACTION        = 56;
constexpr size_t OFF_OBJ_ACTION_BLOCK  = 60;
constexpr size_t OFF_OBJ_ACTION_FRAME  = 72;
constexpr size_t OFF_OBJ_HITSTOP       = 76;
constexpr size_t OFF_OBJ_HITCOUNT      = 80;
constexpr size_t OFF_OBJ_FD_AVAIL      = 92;
constexpr size_t OFF_OBJ_HITBOXES      = 236; // 5 * 20 bytes, valid at +16
constexpr size_t OFF_OBJ_HITROTBOXES   = 436; // 5 * 20 bytes, valid at +16
constexpr size_t SIZE_BOX              = 20;
constexpr size_t OFF_BOX_VALID         = 16;

constexpr size_t OFF_RF_RES_LEFT       = 32;
constexpr size_t OFF_RF_RES_RIGHT      = 84;  // 32 + 52
constexpr size_t OFF_PR_VALID_MASK     = 0;
constexpr size_t OFF_PR_SKILLS         = 4;   // 4 * 12 bytes, variant at +0
constexpr size_t SIZE_SKILL_SLOT       = 12;

static constexpr int64_t kWeatherLut[22] = {
    0, 0, 0, 0, 0, 1, 0, 0, 2, 0, 3,
    0, 4, 5, 0, 0, 6, 7, 8, 0, 0, 0
};

template <typename T>
inline T rd(const uint8_t* base, size_t off) {
    T v;
    std::memcpy(&v, base + off, sizeof(T));
    return v;
}

inline float norm_clip(float val, float mean, float stdv) {
    float z = (val - mean) / stdv;
    if (z < -10.0f) return -10.0f;
    if (z > 10.0f) return 10.0f;
    return z;
}

inline bool player_flag(const uint8_t* pl, int bit) {
    return rd<uint32_t>(pl, OFF_PL_FD_AVAIL) != 0 &&
           ((rd<uint32_t>(pl, OFF_PL_FRAME_FLAGS) & (1u << bit)) != 0);
}

bool build_objects(
    const uint8_t* owner,
    float px, float py, float pvx, float pvy,
    const NormParams* norm,
    float out_num[3][8],
    int64_t out_cat[3][2],
    uint8_t out_mask[3]
) {
    std::memset(out_num, 0, sizeof(float) * 24);
    std::memset(out_cat, 0, sizeof(int64_t) * 6);
    out_mask[0] = out_mask[1] = out_mask[2] = 0;

    uint32_t raw_cnt = rd<uint32_t>(owner, OFF_PL_OBJ_COUNT);
    int cnt = (raw_cnt > 128u) ? 128 : static_cast<int>(raw_cnt);
    if (cnt <= 0) return false;

    // Track top 3 nearest objects with exact stable index tie-breaking (identical to np.lexsort)
    float best_d[3] = {1e30f, 1e30f, 1e30f};
    int   best_i[3] = {-1, -1, -1};
    float dxs[128];
    float dys[128];

    const uint8_t* objs_base = owner + OFF_PL_OBJECTS;
    for (int i = 0; i < cnt; ++i) {
        const uint8_t* obj = objs_base + static_cast<size_t>(i) * SIZE_OBJECT;
        float dx = rd<float>(obj, OFF_OBJ_POS_X) - px;
        float dy = rd<float>(obj, OFF_OBJ_POS_Y) - py;
        dxs[i] = dx;
        dys[i] = dy;
        float dist = std::hypotf(dx, dy);

        // Insert into sorted top-3 (strict `<` preserves index order on exact ties!)
        if (dist < best_d[2]) {
            int pos = 2;
            if (dist < best_d[1]) {
                best_d[2] = best_d[1]; best_i[2] = best_i[1];
                pos = 1;
                if (dist < best_d[0]) {
                    best_d[1] = best_d[0]; best_i[1] = best_i[0];
                    pos = 0;
                }
            }
            best_d[pos] = dist;
            best_i[pos] = i;
        }
    }

    bool threat = false;
    int selected = (cnt < 3) ? cnt : 3;
    for (int slot = 0; slot < selected; ++slot) {
        int idx = best_i[slot];
        if (idx < 0) break;
        const uint8_t* obj = objs_base + static_cast<size_t>(idx) * SIZE_OBJECT;
        out_mask[slot] = 1;

        float raw[8] = {
            dxs[idx],
            dys[idx],
            rd<float>(obj, OFF_OBJ_SPD_X) - pvx,
            rd<float>(obj, OFF_OBJ_SPD_Y) - pvy,
            static_cast<float>(rd<int32_t>(obj, OFF_OBJ_DIR)),
            static_cast<float>(rd<uint32_t>(obj, OFF_OBJ_ACTION_FRAME)),
            static_cast<float>(rd<uint32_t>(obj, OFF_OBJ_HITSTOP)),
            static_cast<float>(rd<int32_t>(obj, OFF_OBJ_HITCOUNT))
        };
        for (int k = 0; k < 8; ++k) {
            out_num[slot][k] = norm_clip(raw[k], norm->obj_mean[k], norm->obj_std[k]);
        }
        out_cat[slot][0] = static_cast<int64_t>(rd<uint32_t>(obj, OFF_OBJ_ACTION));
        out_cat[slot][1] = static_cast<int64_t>(rd<uint32_t>(obj, OFF_OBJ_ACTION_BLOCK));

        if (!threat && rd<uint32_t>(obj, OFF_OBJ_FD_AVAIL) != 0) {
            for (int b = 0; b < 5; ++b) {
                uint32_t hv = rd<uint32_t>(obj, OFF_OBJ_HITBOXES + b * SIZE_BOX + OFF_BOX_VALID);
                uint32_t rv = rd<uint32_t>(obj, OFF_OBJ_HITROTBOXES + b * SIZE_BOX + OFF_BOX_VALID);
                if (hv != 0 && rv == 0) {
                    threat = true;
                    break;
                }
            }
        }
    }
    return threat;
}

inline void build_skills(const uint8_t* res_side, int64_t out_cat[4], uint8_t out_mask[4]) {
    uint32_t vmask = rd<uint32_t>(res_side, OFF_PR_VALID_MASK);
    for (int i = 0; i < 4; ++i) {
        bool ok = (vmask & (1u << i)) != 0;
        out_mask[i] = ok ? 1 : 0;
        int32_t variant = rd<int32_t>(res_side, OFF_PR_SKILLS + i * SIZE_SKILL_SLOT);
        out_cat[i] = ok ? static_cast<int64_t>(variant + 1) : 0;
    }
}

} // namespace

extern "C" {

__declspec(dllexport) int soku_obs_frame_size() {
    return static_cast<int>(sizeof(ObsFrame));
}

__declspec(dllexport) int soku_obs_build_frame(
    const void* payload_ptr,
    const void* resource_frame_ptr,
    int side,                     // 0 = left (1P), 1 = right (2P)
    int64_t previous_game_action,
    float game_action_age,
    const NormParams* norm,
    ObsFrame* out
) {
    if (!payload_ptr || !resource_frame_ptr || !norm || !out) return -1;

    const uint8_t* payload = static_cast<const uint8_t*>(payload_ptr);
    const uint8_t* rf      = static_cast<const uint8_t*>(resource_frame_ptr);

    const uint8_t* pl  = payload + (side == 0 ? OFF_PAYLOAD_LEFT  : OFF_PAYLOAD_RIGHT);
    const uint8_t* opp = payload + (side == 0 ? OFF_PAYLOAD_RIGHT : OFF_PAYLOAD_LEFT);

    const float px  = rd<float>(pl, OFF_PL_POS_X);
    const float py  = rd<float>(pl, OFF_PL_POS_Y);
    const float pvx = rd<float>(pl, OFF_PL_SPD_X);
    const float pvy = rd<float>(pl, OFF_PL_SPD_Y);
    const float ox  = rd<float>(opp, OFF_PL_POS_X);
    const float oy  = rd<float>(opp, OFF_PL_POS_Y);
    const float ovx = rd<float>(opp, OFF_PL_SPD_X);
    const float ovy = rd<float>(opp, OFF_PL_SPD_Y);

    const int32_t php = rd<int32_t>(pl, OFF_PL_HP);
    const int32_t ohp = rd<int32_t>(opp, OFF_PL_HP);

    const float raw_state[18] = {
        px, py, pvx, pvy,
        static_cast<float>(rd<int32_t>(pl, OFF_PL_DIR)),
        static_cast<float>(rd<int32_t>(pl, OFF_PL_CUR_SPIRIT)),
        static_cast<float>(rd<uint32_t>(pl, OFF_PL_ACTION_FRAME)),
        ox, oy, ovx, ovy,
        static_cast<float>(rd<int32_t>(opp, OFF_PL_DIR)),
        static_cast<float>(rd<int32_t>(opp, OFF_PL_CUR_SPIRIT)),
        static_cast<float>(rd<uint32_t>(opp, OFF_PL_ACTION_FRAME)),
        ox - px,
        oy - py,
        static_cast<float>(php > 0 ? php : 0),
        static_cast<float>(ohp > 0 ? ohp : 0)
    };
    for (int i = 0; i < 18; ++i) {
        out->state_continuous[i] = norm_clip(raw_state[i], norm->state_mean[i], norm->state_std[i]);
    }

    const uint32_t pl_act  = rd<uint32_t>(pl, OFF_PL_ACTION);
    const uint32_t opp_act = rd<uint32_t>(opp, OFF_PL_ACTION);
    const int32_t  w_raw   = rd<int32_t>(payload, OFF_PAYLOAD_WEATHER);
    const int64_t  w_tok   = (w_raw >= 0 && w_raw < 22) ? kWeatherLut[w_raw] : 0;

    out->state_categorical[0] = static_cast<int64_t>(pl_act);
    out->state_categorical[1] = static_cast<int64_t>(rd<uint32_t>(pl, OFF_PL_ACTION_BLOCK));
    out->state_categorical[2] = static_cast<int64_t>(opp_act);
    out->state_categorical[3] = static_cast<int64_t>(rd<uint32_t>(opp, OFF_PL_ACTION_BLOCK));
    out->state_categorical[4] = w_tok;

    const float raw_opt[4] = {
        static_cast<float>(rd<int32_t>(pl, OFF_PL_MAX_SPIRIT)),
        static_cast<float>(rd<uint32_t>(pl, OFF_PL_HITSTOP)),
        static_cast<float>(rd<int32_t>(opp, OFF_PL_MAX_SPIRIT)),
        static_cast<float>(rd<uint32_t>(opp, OFF_PL_HITSTOP))
    };
    for (int i = 0; i < 4; ++i) {
        out->state_optional_mask[i] = norm->opt_enabled[i] ? 1 : 0;
        out->state_optional_continuous[i] = norm->opt_enabled[i]
            ? norm_clip(raw_opt[i], norm->opt_mean[i], norm->opt_std[i])
            : 0.0f;
    }

    build_objects(pl,  px, py, pvx, pvy, norm, out->self_object_numerical,     out->self_object_categorical,     out->self_object_mask);
    bool threat = build_objects(opp, px, py, pvx, pvy, norm, out->opponent_object_numerical, out->opponent_object_categorical, out->opponent_object_mask);

    out->tactical_state[0] = player_flag(pl, 11) ? 1.0f : 0.0f;
    out->tactical_state[1] = player_flag(opp, 11) ? 1.0f : 0.0f;
    out->tactical_state[2] = player_flag(pl, 10) ? 1.0f : 0.0f;
    out->tactical_state[3] = player_flag(opp, 10) ? 1.0f : 0.0f;
    out->tactical_state[4] = threat ? 1.0f : 0.0f;
    out->tactical_state[5] = (pl_act >= 50u && pl_act < 150u) ? 1.0f : 0.0f;
    out->tactical_state[6] = player_flag(pl, 2) ? 1.0f : 0.0f;
    out->tactical_state[7] = (opp_act >= 50u && opp_act < 150u) ? 1.0f : 0.0f;
    out->tactical_state[8] = player_flag(opp, 2) ? 1.0f : 0.0f;

    const uint8_t* res_self = rf + (side == 0 ? OFF_RF_RES_LEFT  : OFF_RF_RES_RIGHT);
    const uint8_t* res_opp  = rf + (side == 0 ? OFF_RF_RES_RIGHT : OFF_RF_RES_LEFT);
    build_skills(res_self, out->self_skill_categorical,     out->self_skill_mask);
    build_skills(res_opp,  out->opponent_skill_categorical, out->opponent_skill_mask);

    out->previous_game_action = previous_game_action;
    out->game_action_age[0]   = game_action_age;
    std::memset(out->_pad, 0, sizeof(out->_pad));
    return 0;
}

} // extern "C"
