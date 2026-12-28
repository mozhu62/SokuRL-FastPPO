"""Configuration dataclasses and domain constants for SuikaPolicyVNext."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field


# Exact character roster (Touhou 12.3 Hisoutensoku)
ID_TO_CHAR: dict[int, str] = {
    0: "reimu",
    1: "marisa",
    2: "sakuya",
    3: "alice",
    4: "patchouli",
    5: "youmu",
    6: "remilia",
    7: "yuyuko",
    8: "yukari",
    9: "suika",
    10: "reisen",
    11: "aya",
    12: "komachi",
    13: "iku",
    14: "tenshi",
    15: "sanae",
    16: "cirno",
    17: "meiling",
    18: "utsuho",
    19: "suwako",
}

SUIKA_CHAR_ID: int = 9
BANNED_CHAR_IDS: tuple[int, ...] = (8, 12, 15, 16, 18, 19)  # yukari, komachi, sanae, cirno, utsuho, suwako
ALLOWED_OPPONENT_IDS: tuple[int, ...] = tuple(i for i in range(20) if i not in BANNED_CHAR_IDS)

# Exact input dimensions for Suika V-Next:
# NOTE 1: Excises Yidhar's 13-dim match-cumulative marginal `habit` counters (cols 168..180 in legacy 182D opp),
#         relying on long-horizon RG-LRU memory instead of confounded marginal rates (`opp`: 182D -> 169D).
# NOTE 2: Excises Yidhar's 32-dim hand-crafted 4-sector `radar` (cols 24..55 in legacy 66D rel), which suffered
#         from hard threshold discontinuities and direction blindness inside 180px, relying instead on the
#         continuous 24-token Enemy Attention Pool + MaxPool + Threat Skip (`rel`: 66D -> 34D = 16D geo_rel +
#         8D true fighter hitbox distances + 10D vertical air aim & gravity extrapolation).
# NOTE 3: Excises Yidhar's 129-dim spatial `s_pend` stem (mostly dead zeros under local play / Giuroll K=0 and a
#         causal-confusion shortcut in BC); control delay (K, L) and recent dispatched actions live exclusively in
#         the temporal core's `extra[32D]` + 64-frame causal `SlidingWindowGQA`.
# NOTE 4: Purifies `obj_b` from a 32-slot VFX-cluttered "background pool" into a 24-slot VFX-free
#         "Own Tactical Entity Pool" (`MAX_OWN_OBJS = 24`): all pure decorative VFX sprites (mist/smoke/dust/sparks/
#         magic circles and spent bullet fade-out remnants) are rejected in preprocessing before top-24 truncation.
DEFAULT_GROUP_DIMS: dict[str, int] = {
    "self": 168,
    "opp": 169,
    "rel": 34,
    "card": 108,
    "weather": 41,
    "obj": 56,
}
LEGACY_OPP_WITH_HABIT_DIM: int = 182
LEGACY_REL_WITH_RADAR_DIM: int = 66

# Tactical object pool capacities & exact OBJ_COLS indices for VFX rejection & Euclidean fallback
MAX_ENEMY_OBJS: int = 24
MAX_OWN_OBJS: int = 24
OBJ_IDX_ENEMY: int = 0
OBJ_IDX_ACTIVE: int = 1
OBJ_IDX_N_ATTACK: int = 3
OBJ_IDX_N_HURT: int = 4
OBJ_IDX_GEO_BOXED: int = 11
OBJ_IDX_GEO_CX_REL: int = 12
OBJ_IDX_GEO_CY_REL: int = 13
OBJ_IDX_GEO_EDGE: int = 16
OBJ_IDX_CT_KNOWN: int = 21
OBJ_IDX_CT_LIMIT: int = 22
OBJ_IDX_CT_NONE: int = 23
OBJ_IDX_KN_ATTACK_AHEAD: int = 43
OBJ_IDX_ACT_DORMANT: int = 46
OBJ_IDX_TRIG_ARMED: int = 48

# Indices of keyhold0..7 inside FIGHTER_COLS (dropped by default to prevent BC causal confusion)
KEYHOLD_INDICES: tuple[int, ...] = (48, 49, 50, 51, 52, 53, 54, 55)

# Unified 3-Branch Universal-Hold Action Space:
#   - Branch 1 (intent == 0, Direct Key):        dir (9) -> btn (6) -> hold (1..4f)
#   - Branch 2 (intent in {1,2,3,4,8}, Skill):   trig (2: B or C)   -> hold (1..4f on final trigger beat -> native charge!)
#   - Branch 3 (intent in {6,7}, 66/44 Dash):                       -> hold (1..4f on final dash beat -> native mist dash!)
N_INTENT: int = 9
N_DIR: int = 9
N_BTN: int = 6
N_TRIG: int = 2  # 0 = B (bit 1, mask 2), 1 = C (bit 2, mask 4)
N_HOLD: int = 4
INVALID_INTENT: int = 5
SKILL_INTENTS: tuple[int, ...] = (1, 2, 3, 4, 8)
DASH_INTENTS: tuple[int, ...] = (6, 7)
HOLD_DURATIONS: tuple[int, ...] = (1, 2, 3, 4)

# Ego direction index -> (dx_ego, dy_screen) (+y is down in th123)
DIR_OFFSETS: tuple[tuple[int, int], ...] = (
    (0, 0),    # 0: neutral (5)
    (-1, 1),   # 1: down-back (1)
    (0, 1),    # 2: down (2)
    (1, 1),    # 3: down-forward (3)
    (-1, 0),   # 4: back (4)
    (1, 0),    # 5: forward (6)
    (-1, -1),  # 6: up-back (7)
    (0, -1),   # 7: up (8)
    (1, -1),   # 8: up-forward (9)
)
EGO_MIRROR_DIR_LUT: tuple[int, ...] = (0, 3, 2, 1, 5, 4, 8, 7, 6)
# Mirror intent across X when facing flips mid-flight between decision frame `g_me` and execution frame `g_me + K`:
# 1 (236) <-> 3 (214), 2 (623) <-> 8 (421), 4 (22) -> 4, 6 (66) <-> 7 (44)
INTENT_CROSSUP_MIRROR_LUT: tuple[int, ...] = (0, 3, 8, 1, 4, 5, 7, 6, 2)
MOTION_SEQS: dict[int, tuple[int, ...]] = {
    1: (2, 3, 5),  # 236
    2: (5, 2, 3),  # 623
    3: (2, 1, 4),  # 214
    4: (2, 0, 2),  # 22
    6: (5, 0, 5),  # 66
    7: (4, 0, 4),  # 44
    8: (4, 2, 1),  # 421
}
# Canonical final-beat ego direction for every intent 0..8
MOTION_FINAL_DIR: tuple[int, ...] = (0, 5, 3, 4, 2, 0, 5, 4, 1)

# Temporal extra vector layout: 32D base (executed key + ext_ok + K one-hot + lag)
# + 4 compact in-flight netplay pending slots x 16D ([valid(1), dir_onehot(9), btn(6)]) = 96D (3x32)
LEGACY_EXTRA_DIM: int = 32
MAX_INFLIGHT_SLOTS: int = 4
INFLIGHT_SLOT_DIM: int = 16
DEFAULT_EXTRA_DIM: int = LEGACY_EXTRA_DIM + MAX_INFLIGHT_SLOTS * INFLIGHT_SLOT_DIM  # 96

# Auxiliary head output sizes & calibrated BC loss weights
AUX_DIMS: dict[str, int] = {
    "opp8": 12,
    "opp15": 12,
    "risk20": 3,
    "hp60": 1,
}
AUX_WEIGHTS: dict[str, float] = {
    "bullet": 0.05,
    "opp8": 0.03,
    "opp15": 0.03,
    "risk20": 0.03,
    "hp60": 0.01,
}
N_BULLET: int = 4
WEATHER_NONE_ID: int = 22

# Exact engine-derived Suika (`char_id = 9`, `suika.pat` / `game_knowledge_v2.npz` + `skill_table.py`) charging states:
# Rejects 100% of non-chargeable combo normals (`300 5A`, `303 2A`, `305 66A`, `306 j.5A`, `307 j.6A`, `308 j.2A`,
# `309 j.8A`, `320 5AA`, `321 5AAA`, `322 5AAAA`, `408 66B`, `412 2C`, `418 66C`) and non-chargeable specials
# (`520..527` 元鬼玉/厌雾, `540..543` 妖鬼疏), as well as post-release attack/recovery sequences (`s1+` or `s2+`).
def is_suika_charging_state(
    action_id: int,
    sequence: int = 0,
    pose: int = 0,
    btn_idx: int = -1,
) -> bool:
    """
    Return True ONLY when Suika is inside an active pre-commit charge check or variable-hold charge loop
    for `btn_idx` (`0=A, 1=B, 2=C, -1=any valid charge button for that move`).
    """
    a = int(action_id)
    s = int(sequence)
    p = int(pose)
    b = int(btn_idx)

    # 1. Chargeable `A` smash normals (`f.5[A]=301`, `6[A]=302` branch at s0 p<=2; `3[A]=304` branches at s0 p<=3)
    if a in (301, 302):
        return (b in (-1, 0)) and s == 0 and p <= 2
    if a == 304:
        return (b in (-1, 0)) and s == 0 and p <= 3

    # 2. Chargeable `B` projectiles (`5[B]=400, 2[B]=401, j.5[B]=404, j.2[B]=405, j.6[B]=406` at s0 p<=3; `6[B]=402` at p<=2)
    if a in (400, 401, 404, 405, 406):
        return (b in (-1, 1)) and s == 0 and p <= 3
    if a == 402:
        return (b in (-1, 1)) and s == 0 and p <= 2

    # 3. Chargeable `C` projectiles (`5[C]=410, 6[C]=411, j.5[C]=414, j.2[C]=415, j.6[C]=416` at s0 p<=3)
    if a in (410, 411, 414, 415, 416):
        return (b in (-1, 2)) and s == 0 and p <= 3

    # 4. Chargeable specials (`500 + 20*slot + 5*variant + {0: ground B, 1: ground C, 2: air B, 3: air C}`)
    if a in (500, 501, 505, 506, 507, 508, 545, 546, 547, 548):
        # 236[B]/[C] 妖鬼-密- (500..501), 火鬼 (505..508), 214[B]/[C] 聚鬼 (545..548): s0 startup + s1 charge loop
        req = 1 if ((a - 500) % 5) in (0, 2) else 2
        return (b in (-1, req)) and s in (0, 1)
    if a in (510, 511, 512, 513):
        # 236[B]/[C] 鬼神燐火术: s0..s1 startup + s2 charge loop (s3..s5 post-release)
        req = 1 if ((a - 500) % 5) in (0, 2) else 2
        return (b in (-1, req)) and s in (0, 1, 2)
    if a in (530, 531, 560, 561, 565, 566):
        # 623[B]/[C] 疏鬼 (530..531), 22[B]/[C] 地灵-密-/疏- (560..561, 565..566): binary charge check in s0 p<=3
        req = 1 if ((a - 500) % 5) in (0, 2) else 2
        return (b in (-1, req)) and s == 0 and p <= 3

    return False


def is_chargeable_action(
    action_id: int,
    sequence: int = 0,
    pose: int = 0,
    btn_idx: int = -1,
) -> bool:
    """Backward-compatible alias for `is_suika_charging_state`."""
    return is_suika_charging_state(action_id, sequence=sequence, pose=pose, btn_idx=btn_idx)


@dataclass
class SuikaVNextConfig:
    """Architecture hyperparameters for SuikaPolicyVNext (Suika-Griffin-v1)."""

    # Vocabulary / table sizes (verified from tables_v13.py locally)
    n_act: int = 4922
    n_obj_act: int = 890
    n_card: int = 483
    n_chars: int = 21  # 0 = unknown/padding, 1..20 = char_id + 1
    n_weather_ids: int = 24  # 1..22 valid, 22 = none/clear

    # Input group dims (assemble_v13 compatible; legacy 32D `extra` auto-padded to 96D when K=0)
    group_dims: dict[str, int] = field(default_factory=lambda: dict(DEFAULT_GROUP_DIMS))
    extra_dim: int = DEFAULT_EXTRA_DIM
    drop_keyhold: bool = True

    # Embeddings & stems
    emb_act: int = 16
    emb_char: int = 16
    emb_obj_act: int = 12
    emb_card: int = 8
    emb_w_active: int = 16
    emb_w_disp: int = 12

    stem_self: int = 128
    stem_opp: int = 128
    stem_rel: int = 64
    stem_card: int = 64
    stem_weather: int = 64

    # Dual tactical object attention pools (0 decorative VFX; symmetric 24 enemy threat + 24 own tactical entities)
    max_enemy_objs: int = MAX_ENEMY_OBJS
    max_own_objs: int = MAX_OWN_OBJS
    filter_vfx_tokens: bool = True
    d_enemy: int = 128
    d_bg: int = 128
    d_obj_attn: int = 128
    enemy_heads: int = 4
    bg_heads: int = 2

    # Core spatial trunk (2-layer Pre-RMSNorm AdaRMSNorm Dense SwiGLU: d_model=256, trunk_ff=512)
    d_model: int = 256
    trunk_ff: int = 512
    use_opp_film: bool = True
    use_weather_film: bool = True
    film_rel_weather: bool = True

    # Hybrid Griffin temporal core (RG-LRU + Sliding-Window GQA + FFN)
    rglru_c: float = 8.0
    rglru_min_ac: float = 0.90    # Griffin a^c lower bound -> ~20 frames (0.33s) fast tactical channels
    rglru_max_ac: float = 0.9995  # Griffin a^c upper bound -> ~4000 frames (66.7s) full-round habit channels
    use_local_attn: bool = True
    local_window: int = 64  # ~1.07s exact tactical attention window at 60fps
    local_q_heads: int = 4  # 4 * 64 = 256 (full 4-head MHA)
    local_kv_heads: int = 4  # 4 KV heads (64 KB ring cache; avoids 70B-LLM MQA 64D rank bottleneck & repeat_interleave)
    local_head_dim: int = 64
    local_rope_base: float = 256.0  # Window-calibrated RoPE base (~4W; 56% monotone channels + 14 fast frame-counting pairs)
    temporal_ff: int = 384
    extra_dropout_mean_span: float = 14.0  # Contiguous Markov span masking length defeating 64f GQA copycat shortcuts

    # Unified 3-Branch Universal-Hold Autoregressive Action Heads
    btn_hidden: int = 128
    trig_hidden: int = 64
    hold_hidden: int = 128

    # Training-only branches (BC future & bullet collision countdown aux heads; zero live inference cost)
    use_bc_aux: bool = True
    aux_hidden: int = 128

    # HL-Gauss Distributional Critic (Stop Regressing, ICML 2024; [-5, +5] x 81 bins prevents clipping under RL shaping, 0 live cost)
    critic_hidden: int = 256
    critic_bins: int = 81
    critic_v_min: float = -5.0
    critic_v_max: float = 5.0
    critic_sigma_ratio: float = 0.75

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "SuikaVNextConfig":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)
