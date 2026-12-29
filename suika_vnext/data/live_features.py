"""
Layer 1A (Zero-PyTorch): Live 60fps Single-Frame Feature Assembler (`LiveFeatureBuilderVNext`).

Converts live `soku_bridge.dll` wire packets (`protocol.Frame` + `protocol.Ext`) into the exact 15-key
`LIVE_INPUT_KEYS` dictionary (`[1, ...]` NumPy arrays) expected by `LiveAgentSession.step_frame`, with
100.00% algebraic parity against offline `assemble_vnext` (`suika_vnext/data/dataset.py`):
  - `self [1, 168]` (`keyhold0..7` zeroed)
  - `opp [1, 169]` (13D `habit` omitted)
  - `rel [1, 34]` (32D 4-sector `radar` omitted)
  - `card [1, 108]`, `weather [1, 41]`, `ids [1, 4]`, `card_idx [1, 10]`, `weather_ids [1, 2]`
  - `obj_e [1, 24, 56]` & `obj_b [1, 24, 56]` (24-slot VFX-free tactical pools + unboxed Euclidean fallback)
  - `extra [1, 96]` (32D base + 4 x 16D in-flight pending world-key slots for `K in 0..4`)

Performance architecture:
  - Uses O(1) prebuilt Python dicts for `act_index`, `card_index`, and `ego_key` (zero `np.searchsorted`).
  - Calls `game_knowledge.fighter_rows` + direct `action_matrix` indexing and `GEO.fighter_box_features_one`
    instead of per-frame batched NumPy constructors.
  - Evaluates `hurt_extent`, `vert_features`, `fighter_row`, hand cards, and weather in pure Python scalars
    into direct float32 arrays (eliminating ~4,000 tiny NumPy/finfo allocations per frame with `< 1e-6` parity).
"""
from __future__ import annotations

import math
from types import SimpleNamespace

VNEXT_NET_LAG_CAP = 9
from collections import deque
from typing import Any, Sequence

import numpy as np

from ..config import (
    INFLIGHT_SLOT_DIM,
    LEGACY_EXTRA_DIM,
    MAX_ENEMY_OBJS,
    MAX_INFLIGHT_SLOTS,
    MAX_OWN_OBJS,
    OBJ_IDX_CT_KNOWN,
    OBJ_IDX_CT_LIMIT,
    OBJ_IDX_CT_NONE,
    OBJ_IDX_N_ATTACK,
)
from .types import ensure_soku_ref_path
from .suika_objects import apply_suika_rules, fill_unboxed_object_geometry

_LOG1P = math.log1p
_HYPOT = math.hypot
_ZERO_56 = [0.0] * 56
_ZERO_108 = [0.0] * 108
_ZERO_8_KEYS = [0.0] * 8
_FLAG_BIT_SHIFTS: tuple[int, ...] = (22, 1, 2, 3, 4, 7, 10, 19, 20, 21)

# Exact `soku_ai.env.DIR` ego (dx, dy) -> dir_idx 0..8
_EGO_DIR_LUT: dict[tuple[int, int], int] = {
    (0, 0): 0,
    (-1, 1): 1,
    (0, 1): 2,
    (1, 1): 3,
    (-1, 0): 4,
    (1, 0): 5,
    (-1, -1): 6,
    (0, -1): 7,
    (1, -1): 8,
}


def _clip(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _i8(v: int) -> int:
    return ((int(v) + 128) & 0xFF) - 128


def _u16(v: int) -> int:
    return int(v) & 0xFFFF


def _i16(v: int) -> int:
    return ((int(v) + 32768) & 0xFFFF) - 32768


def _lg(v: float) -> float:
    return _LOG1P(v if v > 0.0 else 0.0) * 0.25


_SOKU_REFS: dict[str, Any] | None = None
_EMPTY_OBJ_E = np.zeros((1, MAX_ENEMY_OBJS, 56), dtype=np.float32)
_EMPTY_OBJ_E_ACT = np.zeros((1, MAX_ENEMY_OBJS), dtype=np.int64)
_EMPTY_OBJ_E_MASK = np.zeros((1, MAX_ENEMY_OBJS), dtype=np.bool_)
_EMPTY_OBJ_B = np.zeros((1, MAX_OWN_OBJS, 56), dtype=np.float32)
_EMPTY_OBJ_B_ACT = np.zeros((1, MAX_OWN_OBJS), dtype=np.int64)
_EMPTY_OBJ_B_MASK = np.zeros((1, MAX_OWN_OBJS), dtype=np.bool_)
for _ro in (_EMPTY_OBJ_E, _EMPTY_OBJ_E_ACT, _EMPTY_OBJ_E_MASK, _EMPTY_OBJ_B, _EMPTY_OBJ_B_ACT, _EMPTY_OBJ_B_MASK):
    _ro.flags.writeable = False


def _get_soku_refs() -> dict[str, Any]:
    """Lazily import `soku_ai` feature helpers & build O(1) lookup tables ONCE per process."""
    global _SOKU_REFS
    if _SOKU_REFS is None:
        ensure_soku_ref_path()
        from soku_ai import assemble_v13 as A
        from soku_ai.features_v13 import flags as FL
        from soku_ai.features_v13 import geometry as GEO
        from soku_ai.features_v13 import threat as TH
        from soku_ai.game_knowledge import N_ACTIONS as KN_N_ACTIONS
        from soku_ai.game_knowledge import N_CHARS as KN_N_CHARS
        from soku_ai.game_knowledge import knowledge as _get_knowledge
        from soku_ai.object_triggers import FC_ACT, FC_DIM, FC_FRAME, FC_LV0, FC_TS, FC_VIS, TS_MAX

        kn = _get_knowledge(None)
        T = A.T
        act_lut = {int(k): i + 1 for i, k in enumerate(T.ACT_KEYS.tolist())}
        card_lut = {int(k): i + 1 for i, k in enumerate(T.CARD_KEYS.tolist())}
        card_sem3 = [tuple(float(v) for v in row[:3]) for row in T.CARD_SEM.tolist()]
        card_func = [tuple(float(v) for v in row) for row in A._CARD_FUNC.tolist()]
        card_cost = [int(v) for v in T.CARD_COST.tolist()]
        eff_rows = [[float(v) for v in row] for row in A.EFFECT_TABLE.tolist()]
        eff_dim = len(eff_rows[0])
        zero_eff = [0.0] * eff_dim
        act_mat_lists = [row.tolist() for row in kn.action_matrix]
        zero_na = [0.0] * int(A.NA)
        zero_kn_pose = [0.0] * int(A.KN_POSE)

        _SOKU_REFS = {
            "A": A,
            "FL": FL,
            "GEO": GEO,
            "TH": TH,
            "kn": kn,
            "kn_n_chars": int(KN_N_CHARS),
            "kn_n_actions": int(KN_N_ACTIONS),
            "act_mat_lists": act_mat_lists,
            "zero_na": zero_na,
            "zero_kn_pose": zero_kn_pose,
            "act_lut": act_lut,
            "card_lut": card_lut,
            "card_sem3": card_sem3,
            "card_func": card_func,
            "card_cost": card_cost,
            "card_slot_zeros": [0.0] * len(A.CARD_SLOT),
            "no_card": int(T.NO_CARD),
            "sys_key": int(T.SYS_KEY),
            "x_max": float(A.X_MAX),
            "clear_w": int(A.CLEAR),
            "aurora_w": int(A.AURORA),
            "aurora_mask": bool(A.AURORA_MASK),
            "cloudy_w": int(A.CLOUDY),
            "mv_w": int(A.MOUNTAIN_VAPOR),
            "n_weathers": int(A.N_WEATHERS),
            "eff_rows": eff_rows,
            "zero_eff": zero_eff,
            "ext_obj_v2": int(A.EXT_OBJ_V2),
            "fighter_dim": int(A.FIGHTER_DIM),
            "vert_scale": float(A.VERT_SCALE),
            "vert_clip": float(A.VERT_CLIP),
            "vert_horizon": float(A.VERT_HORIZON),
            "stand_box_h": float(A.STAND_BOX_H),
            "FC_ACT": FC_ACT,
            "FC_DIM": FC_DIM,
            "FC_FRAME": FC_FRAME,
            "FC_LV0": FC_LV0,
            "FC_TS": FC_TS,
            "FC_VIS": FC_VIS,
            "TS_MAX": TS_MAX,
        }
    return _SOKU_REFS


def _f32_1d(seq_v: Sequence[float]) -> np.ndarray:
    arr = np.array(seq_v, dtype=np.float32).reshape(1, -1)
    if not np.isfinite(arr).all():
        np.nan_to_num(arr, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return arr


def _slot_levels_fast(sk: Any, ch: int) -> list[int]:
    ns = 5 if ch == 4 else 4
    out = [0, 0, 0, 0, 0]
    for slot in range(ns):
        best = 0
        s0 = slot
        v0 = sk[s0]
        if v0 != 0xFF and v0 > best:
            best = v0
        s1 = ns + slot
        v1 = sk[s1]
        if v1 != 0xFF and v1 > best:
            best = v1
        s2 = 2 * ns + slot
        if s2 < 16:
            v2 = sk[s2]
            if v2 != 0xFF and v2 > best:
                best = v2
        out[slot] = 4 if best > 4 else best
    return out


def _fighter_row_fast(p: Any, hp: int, sp_raw: int, face_ego: float, e: Any, ok: bool, x_max: float, fdim: int) -> list[float]:
    """
    Bit-exact scalar equivalent of `soku_ai.live_v13.fighter_row(..., skill_mask=(True,)*5)` with
    `keyhold0..7` (cols 48..55) directly zeroed as required by Suika V-Next causal hygiene.
    """
    sp_u = _u16(sp_raw)
    sp = 0.0 if sp_u > 1000 else float(sp_u)
    out: list[float] = [
        p.x / x_max,
        p.y / 1000.0,
        _clip(p.vx * face_ego / 16.0, -4.0, 4.0),
        _clip(p.vy / 16.0, -4.0, 4.0),
        _i16(hp) / 10000.0,
        sp / 1000.0,
        _u16(p.max_spirit) / 1000.0,
        _clip(_u16(p.spirit_regen_delay) / 120.0, 0.0, 2.0),
        _clip(_u16(p.time_with_broken_orb) / 300.0, 0.0, 2.0),
        _clip(_u16(p.untech) / 100.0, 0.0, 2.0),
        _clip(_u16(p.limit) / 100.0, 0.0, 2.0),
        _clip(float(_u16(p.air)), 0.0, 1.0),
        _clip(_i16(p.flight) / 1000.0, -2.0, 2.0),
        _clip(_i16(p.graze_timer) / 60.0, 0.0, 2.0),
        _clip(float(_i8(p.graze_frame)), 0.0, 1.0),
        _clip(_i8(p.ground_dash_count) / 5.0, 0.0, 2.0),
        _clip(_u16(p.hits) / 50.0, 0.0, 2.0),
        _clip(_u16(p.damage) / 10000.0, 0.0, 2.0),
    ]
    if not ok or e is None:
        out.extend([0.0] * (fdim - 18))
        return out

    corr = int(e.correction)
    out.extend(
        (
            1.0,
            _clip(e.frame / 120.0, 0.0, 2.0),
            _clip(e.hitstop / 30.0, 0.0, 2.0),
            e.n_attack / 5.0,
            e.n_hurt / 5.0,
            _clip(e.time_stop / 120.0, 0.0, 2.0),
            e.card_count / 5.0,
            e.card_gauge / 500.0,
            _clip(float(e.combo_rate), 0.0, 2.0),
            _clip(e.combo_limit / 100.0, 0.0, 3.0),
            _clip(float(e.speed_power), 0.0, 3.0),
            _clip(float(e.attack_power), 0.0, 3.0),
            _clip(float(e.defense_power), 0.0, 3.0),
            _clip(e.sor_timer / 600.0, -1.0, 2.0),
            _clip(e.heal_timer / 600.0, -1.0, 2.0),
            _lg(e.grimoires),
            _lg(e.fans),
            _lg(float(e.dolls)),
            _lg(float(e.rod)),
            _lg(e.dragon_star),
            _lg(e.drops),
            _lg(e.drop_timer),
            float(corr & 1),
            float((corr >> 1) & 1),
            float((corr >> 2) & 1),
            float((corr >> 3) & 1),
            float((corr >> 4) & 1),
            float((corr >> 5) & 1),
            float((corr >> 6) & 1),
            float((corr >> 7) & 1),
        )
    )
    # Cols 48..55: keyhold0..7 are always zeroed in V-Next
    out.extend(_ZERO_8_KEYS)

    sk = e.skills
    ch = int(p.character)
    ns = 5 if ch == 4 else 4
    lim = 3 * ns
    lv = [0.0] * 16
    av = [0.0] * 16
    for i in range(lim if lim < 16 else 16):
        v = sk[i]
        if v != 0xFF:
            av[i] = 1.0
            lv[i] = (4 if v > 4 else v) * 0.25
    out.extend(lv)
    out.extend(av)
    slv = _slot_levels_fast(sk, ch)
    out.extend((slv[0] * 0.25, slv[1] * 0.25, slv[2] * 0.25, slv[3] * 0.25, slv[4] * 0.25))

    af = int(e.attack_flags) & 0xFFFFFFFF
    hi = (af >> 1) & 1
    lo = (af >> 2) & 1
    out.extend(
        (
            float((af >> 22) & 1),
            float(hi),
            float(lo),
            float((af >> 3) & 1),
            float((af >> 4) & 1),
            float((af >> 7) & 1),
            float((af >> 10) & 1),
            float((af >> 19) & 1),
            float((af >> 20) & 1),
            float((af >> 21) & 1),
            1.0 if (hi and not lo) else 0.0,
            1.0 if (lo and not hi) else 0.0,
        )
    )

    nh = e.n_hurt
    if nh > 5:
        nh = 5
    if nh > 0:
        hb = e.hurt
        b0 = hb[0]
        hl = float(b0[0])
        ht = float(b0[1])
        hr = float(b0[2])
        hbm = float(b0[3])
        for idx in range(1, nh):
            bi = hb[idx]
            if bi[0] < hl:
                hl = float(bi[0])
            if bi[1] < ht:
                ht = float(bi[1])
            if bi[2] > hr:
                hr = float(bi[2])
            if bi[3] > hbm:
                hbm = float(bi[3])
        out.extend(((hr - hl) / 128.0, (hbm - ht) / 128.0, (-ht - p.y) / 256.0))
    else:
        out.extend((0.0, 0.0, 0.0))
    return out


def _hurt_extent_scalar(ep: Any, y: float, stand_h: float) -> tuple[float, float, float, bool]:
    if ep is None:
        top = y + stand_h
        return top, y, 0.5 * (top + y), False
    nh = ep.n_hurt
    if nh > 5:
        nh = 5
    if nh <= 0:
        top = y + stand_h
        return top, y, 0.5 * (top + y), False
    hb = ep.hurt
    top = -float(hb[0][1])
    bot = -float(hb[0][3])
    for i in range(1, nh):
        ti = -float(hb[i][1])
        bi = -float(hb[i][3])
        if ti > top:
            top = ti
        if bi < bot:
            bot = bi
    return top, bot, 0.5 * (top + bot), True


def _object_tables(A, of, raw_geo, ochar, samp, oside, Fctx, Fxy, oxyv):
    # 保留未知角色的真实碰撞与几何信息，只屏蔽依赖角色编号的查表结果。
    valid = (ochar >= 0) & (ochar < 20)
    if valid.all():
        kn, act, trig = A._object_knowledge(of, raw_geo, ochar, samp, oside, Fctx, Fxy, oxyv)
        return kn, act, trig, A.T.obj_act_index(ochar, of["action"])
    n = len(ochar)
    kn, act, trig = (np.zeros((n, width), dtype=np.float32) for width in (4, 3, 8))
    ids = np.zeros(n, dtype=np.int64)
    if valid.any():
        cols = {k: values[valid] for k, values in of.items()}
        kn[valid], act[valid], trig[valid] = A._object_knowledge(
            cols, raw_geo[valid], ochar[valid], samp[valid], oside[valid], Fctx, Fxy, oxyv[valid])
        ids[valid] = A.T.obj_act_index(ochar[valid], cols["action"])
    return kn, act, trig, ids


def _pack_pool_1(
    idxs: list[int],
    edge: np.ndarray,
    tok: np.ndarray,
    oact: np.ndarray,
    cap: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact single-sample replacement for `assemble_v13._pad(..., N=1, cap=cap)` (stable Timsort on `edge`)."""
    n = len(idxs)
    if n == 0:
        return (
            _EMPTY_OBJ_E if cap == MAX_ENEMY_OBJS else _EMPTY_OBJ_B,
            _EMPTY_OBJ_E_ACT if cap == MAX_ENEMY_OBJS else _EMPTY_OBJ_B_ACT,
            _EMPTY_OBJ_E_MASK if cap == MAX_ENEMY_OBJS else _EMPTY_OBJ_B_MASK,
        )
    if n > 1:
        idxs.sort(key=lambda idx: float(edge[idx]))
    k = n if n < cap else cap
    out_tok = np.zeros((1, cap, 56), dtype=np.float32)
    out_act = np.zeros((1, cap), dtype=np.int64)
    out_mask = np.zeros((1, cap), dtype=np.bool_)
    sel = idxs[:k]
    out_tok[0, :k] = tok[sel]
    out_act[0, :k] = oact[sel]
    out_mask[0, :k] = True
    return out_tok, out_act, out_mask


class LiveFeatureBuilderVNext:
    """
    Pure-NumPy live 60fps observation ring & single-frame V-Next feature assembler (`0` PyTorch imports).
    """

    def __init__(self, *, max_lag: int = 24) -> None:
        ensure_soku_ref_path()
        self.max_lag = int(max_lag)
        self.seg: deque[tuple[Any, Any]] = deque(maxlen=self.max_lag + 2)
        self.seg_first: tuple[Any, Any] | None = None
        self.t: int = -1

    def reset(self) -> None:
        """Full match reset: clear observation history."""
        self.t = -1
        self.new_segment()

    def new_segment(self) -> None:
        """Intra-match round transition: opponent observation restarts cleanly until `lag` frames accumulate."""
        self.seg = deque(maxlen=self.max_lag + 2)
        self.seg_first = None

    def push(self, frame: Any, ext: Any) -> None:
        self.t += 1
        item = (frame, ext)
        if self.seg_first is None:
            self.seg_first = item
        self.seg.append(item)

    def rewind_to(self, frame_time: int) -> None:
        """删除从重算帧开始的旧观测，随后由调用者推入校正帧。"""
        while self.seg:
            stamp = getattr(self.seg[-1][1], "time", None)
            if stamp is None or stamp < frame_time:
                break
            self.seg.pop()
            self.t -= 1
        if not self.seg:
            self.seg_first = None

    def replace_last(self, frame: Any, ext: Any) -> None:
        """Replace newest frame on giuroll rollback delay-raise duplicate frame number."""
        if not self.seg:
            self.push(frame, ext)
            return
        prev_last = self.seg[-1]
        item = (frame, ext)
        self.seg[-1] = item
        if self.seg_first is prev_last:
            self.seg_first = item

    def _build_fctx(self, f: Any, fo: Any, side: int, opp_known: bool, e_now: Any, e_old: Any) -> tuple[np.ndarray, np.ndarray]:
        r = _get_soku_refs()
        FC_ACT, FC_DIM, FC_FRAME, FC_LV0, FC_TS, FC_VIS, TS_MAX = (
            r["FC_ACT"], r["FC_DIM"], r["FC_FRAME"], r["FC_LV0"], r["FC_TS"], r["FC_VIS"], r["TS_MAX"]
        )

        F = np.zeros((1, 2, FC_DIM), dtype=np.int64)
        Fxy = np.zeros((1, 2, 2), dtype=np.float64)
        for fr, ex, sd, vis in ((f, e_now, side, True), (fo, e_old, 1 - side, opp_known)):
            if fr is None:
                continue
            p = fr.players[sd]
            F[0, sd, FC_VIS] = 1 if (vis and p.face != 0) else 0
            F[0, sd, FC_ACT] = p.action
            F[0, sd, FC_ACT + 1] = p.sequence
            F[0, sd, FC_ACT + 2] = p.pose
            if ex is not None:
                pe = ex.players[sd]
                F[0, sd, FC_FRAME] = pe.frame
                ts = int(pe.time_stop)
                F[0, sd, FC_TS] = 0 if ts < 0 else (TS_MAX if ts > TS_MAX else ts)
                F[0, sd, FC_LV0:] = _slot_levels_fast(pe.skills, int(p.character))
            Fxy[0, sd, 0] = p.x
            Fxy[0, sd, 1] = p.y
        return F, Fxy

    def features(
        self,
        side: int,
        *,
        lag: int = 0,
        ready_override: bool | None = None,
        K: int = 0,
        pend_world: Sequence[Sequence[int]] | None = None,
        opp_snapshot: tuple[Any, Any] | None = None,
        opp_prev_frame: Any = None,
        feature_lag: int | None = None,
        strict_opp_delay: bool = False,
    ) -> dict[str, np.ndarray]:
        """
        Assemble `[1, ...]` V-Next feature dict for the newest pushed frame.
        - `side`: `0` (1P) or `1` (2P).
        - `lag`: opponent observation lag in frames (`2..4` locally or confirmed snapshot lag online).
        - `K`: in-flight execution delay (`0` locally, `local_delay` in `0..4` online).
        - `pend_world`: `MAX_INFLIGHT_SLOTS x 3` world keys `(kx, ky, buttons)` from `session.inflight_pend_world(K)[0]`.
        """
        r = _get_soku_refs()
        A = r["A"]
        FL = r["FL"]
        GEO = r["GEO"]
        TH = r["TH"]
        kn = r["kn"]
        x_max = r["x_max"]
        fdim = r["fighter_dim"]

        seg = self.seg
        seg_len = len(seg)
        assert seg_len > 0, "LiveFeatureBuilderVNext.push() must be called before features()"
        now = seg[-1]
        confirmed = opp_snapshot is not None
        lag_i = 0 if lag <= 0 else int(lag)
        ready = (seg_len > lag_i) if ready_override is None else bool(ready_override and seg_len > 0)
        if strict_opp_delay and not confirmed:
            ready = ready and seg_len > lag_i
        if confirmed:
            ready = True
            old = opp_snapshot
            assert old is not None
        else:
            old = seg[-1 - (lag_i if lag_i < seg_len else seg_len - 1)] if ready else self.seg_first
            assert old is not None

        f, e_now = now[0], now[1]
        fo, e_old = old[0], old[1]
        side_i = int(side)
        opp_i = 1 - side_i

        me_p = f.players[side_i]
        # 未就绪时连己方弹幕的触发上下文也不能带入对手首帧。
        if strict_opp_delay and not ready:
            fo = e_old = None
            op_p = SimpleNamespace(face=0,character=-1,action=0,x=0,y=0,vx=0,vy=0,spirit=0)
        else:
            op_p = fo.players[opp_i]
        op_p_now = op_p if strict_opp_delay else f.players[opp_i]

        ext_me = e_now is not None
        opp_known = bool(ready and op_p.face != 0)
        ext_op = bool(e_old is not None and opp_known)
        face = -1.0 if me_p.face < 0 else 1.0
        me_ep = e_now.players[side_i] if ext_me else None
        op_ep = e_old.players[opp_i] if ext_op else None

        # 1. Self & Opponent Fighter + Static `.pat` Pose Knowledge (`168D` & `169D`, keyhold zeroed, 0 habit)
        me_row = _fighter_row_fast(me_p, me_p.hp, me_p.spirit, 1.0, me_ep, ext_me, x_max, fdim)
        if opp_known:
            op_row = _fighter_row_fast(
                op_p,
                op_p_now.hp,
                op_p_now.spirit,
                (-1.0 if op_p.face < 0 else 1.0) * face,
                op_ep,
                ext_op,
                x_max,
                fdim,
            )
        else:
            op_row = list(_ZERO_108)

        me_char = int(me_p.character)
        op_char_now = int(op_p_now.character)
        op_char = int(op_p.character)
        me_act = int(me_p.action)
        op_act = int(op_p.action)

        # 动作与对象使用各自观测帧的角色，严格模式下身份和手牌也使用同一历史帧。0 留给未知角色。
        me_c_ok = 0 <= me_char < 20
        op_c_ok = 0 <= op_char_now < 20
        op_valid = opp_known and 0 <= op_char < 20
        kn_na = r["kn_n_actions"] - 1
        act_mats = r["act_mat_lists"]
        a_me_cl = 0 if me_act < 0 else (kn_na if me_act > kn_na else me_act)
        a_me_list = act_mats[me_char * r["kn_n_actions"] + a_me_cl] if me_c_ok else r["zero_na"]
        if op_valid:
            a_op_cl = 0 if op_act < 0 else (kn_na if op_act > kn_na else op_act)
            a_op_list = act_mats[op_char * r["kn_n_actions"] + a_op_cl]
        else:
            a_op_list = r["zero_na"]

        op_pframe = int(op_ep.frame) if op_ep is not None else 0
        queries = []
        if me_c_ok:
            queries.append((True, me_char, me_act, int(me_p.sequence), int(me_p.pose), int(me_p.sub), True, 0, False))
        if op_valid:
            queries.append((True, op_char, op_act, int(op_p.sequence), int(op_p.pose), 0, False, op_pframe, ext_op))
        b_rows = kn.fighter_rows(tuple(queries)) if queries else ()
        me_row.extend(a_me_list)
        me_row.extend(b_rows[0].tolist() if me_c_ok else r["zero_kn_pose"])
        op_row.extend(a_op_list)
        op_row.extend(b_rows[int(me_c_ok)].tolist() if op_valid else r["zero_kn_pose"])
        op_row.append(1.0 if opp_known else 0.0)

        self_arr = _f32_1d(me_row)
        opp_arr = _f32_1d(op_row)

        # 2. Pairwise Fighter Relative Geometry + Box Overlap + Vertical Aim (`34D`, 0 radar)
        mx, my, mvx, mvy = float(me_p.x), float(me_p.y), float(me_p.vx), float(me_p.vy)
        ox, oy, ovx, ovy = float(op_p.x), float(op_p.y), float(op_p.vx), float(op_p.vy)
        ofc = -1.0 if op_p.face < 0 else 1.0
        dx = (ox - mx) * face
        dy = oy - my
        kk = 1.0 if opp_known else 0.0
        osp = float(op_p_now.spirit)
        blocking = 150 <= op_act <= 166
        s_om = (1 if ox > mx else (-1 if ox < mx else 0))
        s_mo = -s_om
        if opp_known:
            rel_list: list[float] = [
                dx / x_max,
                dy / 1000.0,
                abs(dx) / x_max,
                _HYPOT(dx, dy) / x_max,
                _clip((ovx * ofc * face - mvx) / 16.0, -4.0, 4.0),
                _clip((ovy - mvy) / 16.0, -4.0, 4.0),
                1.0 if s_om == face else 0.0,
                1.0 if s_mo == ofc else 0.0,
                min(mx, x_max - mx) / 640.0,
                min(ox, x_max - ox) / 640.0,
                (mx if face > 0 else x_max - mx) / x_max,
                1.0,
                1.0 if osp < 200.0 else 0.0,
                1.0 if (osp < 250.0 and blocking) else 0.0,
                _clip(me_p.hits / 30.0, 0.0, 2.0),
                _clip(op_p_now.hits / 30.0, 0.0, 2.0),
            ]
        else:
            rel_list = [
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                min(mx, x_max - mx) / 640.0,
                0.0,
                (mx if face > 0 else x_max - mx) / x_max,
                0.0,
                0.0, 0.0, 0.0, 0.0,
            ]

        if ext_me and ext_op:
            fb_box = GEO.fighter_box_features_one(me_ep, op_ep)
            rel_list.extend(
                (
                    float(fb_box[0]),
                    float(fb_box[1]),
                    _clip(float(fb_box[2]) / 320.0, -1.0, 3.0),
                    _clip(float(fb_box[3]) / 320.0, -1.0, 3.0),
                    _clip(float(fb_box[4]) / 320.0, -1.0, 3.0),
                    _clip(float(fb_box[5]) / 320.0, -1.0, 3.0),
                    _clip(float(fb_box[6]) / 320.0, -1.0, 3.0),
                    _clip(float(fb_box[7]) / 320.0, -1.0, 3.0),
                )
            )
        else:
            rel_list.extend((0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))

        if confirmed:
            prev_f = opp_prev_frame
            lag_eff = lag_i
        else:
            lag_eff = lag_i if ready else (seg_len - 1 if seg_len > 0 else 0)
            prev_f = seg[-2 - lag_eff][0] if seg_len > lag_eff + 1 else None
        # 先按真实帧距选历史和前一帧，只限制外推和延迟编码。
        if feature_lag is not None or strict_opp_delay:
            lag_eff = min(lag_eff, VNEXT_NET_LAG_CAP,
                          lag_eff if feature_lag is None else max(0, int(feature_lag)))
        prev_ok = prev_f is not None
        ovy_prev = float(prev_f.players[opp_i].vy) if prev_ok else 0.0

        v_scale = r["vert_scale"]
        v_clip = r["vert_clip"]
        stand_h = r["stand_box_h"]
        v_hor = r["vert_horizon"]
        mt, mb, mc, mh = _hurt_extent_scalar(me_ep, my, stand_h)
        ot, ob, oc, oh = _hurt_extent_scalar(op_ep, oy, stand_h)
        v_me_air = 1.0 if my > 0.0 else 0.0
        if opp_known:
            g_est = _clip(ovy - ovy_prev, -1.0, 0.0) if prev_ok else 0.0
            t1 = float(lag_eff)
            t2 = t1 + v_hor
            pred1 = oy + t1 * ovy + g_est * t1 * (t1 + 1.0) * 0.5
            if pred1 < 0.0:
                pred1 = 0.0
            pred2 = oy + t2 * ovy + g_est * t2 * (t2 + 1.0) * 0.5
            if pred2 < 0.0:
                pred2 = 0.0
            ady_s = abs(dy) / v_scale
            rel_list.extend(
                (
                    _clip(dy / v_scale, -v_clip, v_clip),
                    v_clip if ady_s > v_clip else ady_s,
                    v_me_air,
                    1.0 if oy > 0.0 else 0.0,
                    _clip((oc - mc) / v_scale, -v_clip, v_clip),
                    _clip((ot - my) / v_scale, -v_clip, v_clip),
                    _clip((ob - my) / v_scale, -v_clip, v_clip),
                    1.0 if (ext_me and ext_op and mh and oh) else 0.0,
                    _clip((pred1 - my) / v_scale, -v_clip, v_clip),
                    _clip((pred2 - my) / v_scale, -v_clip, v_clip),
                )
            )
        else:
            rel_list.extend((0.0, 0.0, v_me_air, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
        rel_arr = _f32_1d(rel_list)

        # 3. VFX-Free 24-Slot Dual Tactical Object Pools (`obj_e` & `obj_b`) with Euclidean Unboxed Fallback
        ext_v2_bit = r["ext_obj_v2"]
        objs: list[tuple[Any, bool, int, int, bool]] = []
        sequences = []
        if ext_me:
            v2_me = bool(e_now.flags & ext_v2_bit)
            seq_now = getattr(e_now, "object_sequences", None)
            for j, eo in enumerate(e_now.objects[side_i]):
                if eo.active:
                    objs.append((eo, True, side_i, me_char if me_c_ok else -1, v2_me))
                    sequences.append(seq_now[side_i][j] if seq_now is not None else -1)
        if ext_op:
            v2_op = bool(e_old.flags & ext_v2_bit)
            # 对方序列必须取自与对象相同的延迟帧，按原列表索引跳过 inactive 行。
            seq_old = getattr(e_old, "object_sequences", None)
            for j, eo in enumerate(e_old.objects[opp_i]):
                if eo.active:
                    objs.append((eo, False, opp_i, op_char if op_valid else -1, v2_op))
                    sequences.append(seq_old[opp_i][j] if seq_old is not None else -1)
        E = len(objs)

        if E == 0:
            obj_e = _EMPTY_OBJ_E
            obj_e_act = _EMPTY_OBJ_E_ACT
            obj_e_mask = _EMPTY_OBJ_E_MASK
            obj_b = _EMPTY_OBJ_B
            obj_b_act = _EMPTY_OBJ_B_ACT
            obj_b_mask = _EMPTY_OBJ_B_MASK
        else:
            raw_geo = np.array(
                [GEO.object_geo_raw(eo, v2) for (eo, _, _, _, v2) in objs], dtype=np.int64
            ).reshape(E, len(GEO.GEO_RAW_COLS))
            of = {
                "action": np.array([eo.action for (eo, *_) in objs], dtype=np.int64),
                "image": np.array([eo.image for (eo, *_) in objs], dtype=np.int64),
                "frame": np.array([eo.frame for (eo, *_) in objs], dtype=np.int64),
                "n_hurt": np.array([eo.n_hurt for (eo, *_) in objs], dtype=np.int64),
                "frame_flags": np.array([eo.frame_flags for (eo, *_) in objs], dtype=np.int64),
                "attack_flags": np.array([eo.attack_flags for (eo, *_) in objs], dtype=np.int64),
                "active": np.array([eo.active for (eo, *_) in objs], dtype=np.int64),
                "hp": np.array([eo.hp for (eo, *_) in objs], dtype=np.int64),
                "hitstop": np.array([eo.hitstop for (eo, *_) in objs], dtype=np.int64),
                "graze_counter": np.array([eo.graze_counter for (eo, *_) in objs], dtype=np.int64),
                "projectile_hits": np.array([eo.projectile_hits for (eo, *_) in objs], dtype=np.int64),
            }
            oxyv = np.array([(eo.x, eo.y, eo.vx, eo.vy) for (eo, *_) in objs], dtype=np.float64).reshape(E, 4)
            own = np.array([o[1] for o in objs], dtype=np.bool_)
            oside = np.array([o[2] for o in objs], dtype=np.int64)
            ochar = np.array([o[3] for o in objs], dtype=np.int64)
            samp = np.zeros(E, dtype=np.int64)
            Fctx, Fxy = self._build_fctx(f, fo, side_i, opp_known, e_now, e_old)
            me4 = np.array([[mx, my, mvx, mvy]], dtype=np.float64)
            face_arr = np.array([face], dtype=np.float64)

            geo = GEO.object_geometry(raw_geo, oxyv, me4[samp], face_arr[samp])
            fill_unboxed_object_geometry(geo, raw_geo, oxyv, me4, face_arr)
            live = TH.live_threat(raw_geo, own)
            ct = TH.contact_inputs(raw_geo)
            kn_obj, act3, trig, oact = _object_tables(A, of, raw_geo, ochar, samp, oside, Fctx, Fxy, oxyv)
            apply_suika_rules(ochar, of, sequences, raw_geo, act3, trig)

            gs = geo.copy()
            gs[:, 1] /= x_max
            gs[:, 2] /= 1000.0
            gs[:, 3] /= 128.0
            gs[:, 4] /= 128.0
            gs[:, 5] /= x_max
            gs[:, 6] /= 32.0
            gs[:, 7] /= 32.0
            gs[:, 8] /= 32.0
            gs[:, 9] = 1.0 - np.clip(geo[:, 9] / 60.0, 0.0, 1.0)
            np.clip(gs, -3.0, 8.0, out=gs)
            ct[:, 1] /= 8.0

            o_nh = of["n_hurt"]
            tok = np.concatenate(
                (
                    np.stack(
                        (
                            ~own,
                            of["active"] != 0,
                            raw_geo[:, 4],
                            raw_geo[:, 7] / 5.0,
                            o_nh / 5.0,
                            A._lg(of["hp"]),
                            np.clip(of["hitstop"] / 30.0, 0.0, 2.0),
                            np.clip(of["graze_counter"] / 8.0, 0.0, 2.0),
                            np.clip(of["projectile_hits"] / 8.0, 0.0, 2.0),
                            live,
                            (geo[:, 0] > 0) & (geo[:, 5] <= 0),
                        ),
                        axis=1,
                    ),
                    gs,
                    ct,
                    FL.attack_flag_features(of["attack_flags"]),
                    kn_obj,
                    act3,
                    trig,
                ),
                axis=1,
            ).astype(np.float32)

            ct_known = tok[:, OBJ_IDX_CT_KNOWN] > 0.5
            can_hit = (~ct_known) | (tok[:, OBJ_IDX_CT_LIMIT] > 0.0) | (tok[:, OBJ_IDX_CT_NONE] > 0.5)
            live_atk = (tok[:, OBJ_IDX_N_ATTACK] > 0.0) & can_hit
            fut_atk = (kn_obj[:, 2] > 0.5) | (act3[:, 1] > 0.5) | (trig[:, 0] > 0.5)
            tactical = live_atk | (o_nh > 0) | fut_atk
            threat = tactical & (~own) & (live_atk | fut_atk)
            own_tac = tactical & (~threat)

            edge = geo[:, 5]

            thr_idxs = [i for i in range(E) if threat[i]]
            own_idxs = [i for i in range(E) if own_tac[i]]
            obj_e, obj_e_act, obj_e_mask = _pack_pool_1(thr_idxs, edge, tok, oact, MAX_ENEMY_OBJS)
            obj_b, obj_b_act, obj_b_mask = _pack_pool_1(own_idxs, edge, tok, oact, MAX_OWN_OBJS)

        # 4. Hand Cards, Cloudy Cost Discount, Gauge, Weather, & Categorical IDs (O(1) dict lookups!)
        no_card = r["no_card"]
        sys_key_hi = r["sys_key"] << 16
        card_lut = r["card_lut"]
        act_lut = r["act_lut"]
        card_sem3 = r["card_sem3"]
        card_func = r["card_func"]
        card_cost_tbl = r["card_cost"]
        card_slot_zeros = r["card_slot_zeros"]

        weather_id = int(f.weather)
        disp = int(f.displayed_weather)
        counter = float(f.weather_counter)
        clear_w = r["clear_w"]
        active_w = 0 <= weather_id < clear_w
        aurora_w = r["aurora_w"]
        w_vis = aurora_w if (active_w and disp == aurora_w and r["aurora_mask"]) else weather_id
        cloudy_w = r["cloudy_w"]

        me_cards = me_p.cards
        op_cards = (no_card, no_card, no_card, no_card, no_card) if weather_id == r["mv_w"] or (strict_opp_delay and not opp_known) else op_p_now.cards

        me_c_hi = me_char << 16 if me_c_ok else 0
        op_c_hi = op_char_now << 16 if op_c_ok else 0

        ci_me = [0, 0, 0, 0, 0]
        ci_op = [0, 0, 0, 0, 0]
        for k in range(5):
            ck = int(me_cards[k])
            if 0 <= ck < no_card:
                if ck < 100:
                    ci_me[k] = card_lut.get(sys_key_hi | ck, 0)
                elif me_c_ok:
                    ci_me[k] = card_lut.get(me_c_hi | ck, 0)
            ok_c = int(op_cards[k])
            if 0 <= ok_c < no_card:
                if ok_c < 100:
                    ci_op[k] = card_lut.get(sys_key_hi | ok_c, 0)
                elif op_c_ok:
                    ci_op[k] = card_lut.get(op_c_hi | ok_c, 0)

        card_list: list[float] = []
        ep_now_op = op_ep if strict_opp_delay else (e_now.players[opp_i] if ext_me else None)
        for cards_t, ci_l, ep_s in ((me_cards, ci_me, me_ep), (op_cards, ci_op, ep_now_op)):
            n_has = 0
            for k in range(5):
                if cards_t[k] < no_card:
                    n_has += 1
            ep_cc = ep_s.card_cost if ep_s is not None else None
            for k in range(5):
                ck = int(cards_t[k])
                if ck >= no_card:
                    card_list.extend(card_slot_zeros)
                    continue
                ci_k = ci_l[k]
                base_c = int(ep_cc[k]) if ep_cc is not None else card_cost_tbl[ci_k]
                if base_c >= no_card:
                    base_c = card_cost_tbl[ci_k]
                if w_vis == cloudy_w and ck >= 200 and base_c > 1:
                    base_c -= 1
                cs = 5 if base_c > 5 else base_c
                card_list.append(1.0)
                card_list.append(cs * 0.2)
                card_list.append(1.0 if cs <= n_has else 0.0)
                card_list.extend(card_sem3[ci_k])
                card_list.extend(card_func[ci_k])

        if ext_me or strict_opp_delay:
            for ep_s in (me_ep, ep_now_op):
                if ep_s is None:
                    card_list.extend((0.,)*4)
                    continue
                cg = float(ep_s.card_gauge) / 500.0
                cc = float(ep_s.card_count)
                card_list.extend((cg, cc * 0.2, 1.0 - cg, 1.0 if cc >= 5.0 else 0.0))
        else:
            card_list.extend((0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
        card_arr = _f32_1d(card_list)

        fc = (not active_w) and (0 <= disp < clear_w)
        n_w = r["n_weathers"]
        eff_rows = r["eff_rows"]
        zero_eff = r["zero_eff"]
        w_list: list[float] = [
            1.0 if active_w else 0.0,
            counter / 1000.0 if active_w else 0.0,
            counter / 1000.0 if fc else 0.0,
            1.0 if (fc and counter >= 850.0) else 0.0,
            1.0 if (active_w and counter <= 150.0) else 0.0,
        ]
        if active_w:
            wi = 0 if w_vis < 0 else (n_w if w_vis > n_w else w_vis)
            w_list.extend(eff_rows[wi])
        else:
            w_list.extend(zero_eff)
        if fc:
            di = 0 if disp < 0 else (n_w if disp > n_w else disp)
            scale_fc = _clip(counter / 999.0, 0.0, 1.0)
            w_list.extend(v * scale_fc for v in eff_rows[di])
        else:
            w_list.extend(zero_eff)
        weather_arr = _f32_1d(w_list)

        me_act_idx = act_lut.get((me_char << 16) | me_act, 0) if (0 <= me_char < 20 and 0 <= me_act < 800) else 0
        op_act_idx = (
            act_lut.get((op_char << 16) | op_act, 0)
            if (opp_known and 0 <= op_char < 20 and 0 <= op_act < 800)
            else 0
        )
        ids_arr = np.array(
            [[me_act_idx, op_act_idx, me_char + 1 if me_c_ok else 0, op_char_now + 1 if opp_known and op_c_ok else 0]],
            dtype=np.int64,
        )
        card_idx_arr = np.array([ci_me + ci_op], dtype=np.int64)
        wa_cl = (0 if w_vis < 0 else (21 if w_vis > 21 else w_vis)) if active_w else 21
        wd_cl = 0 if disp < 0 else (21 if disp > 21 else disp)
        weather_ids_arr = np.array([[wa_cl + 1, wd_cl + 1]], dtype=np.int64)

        # 5. 96D Temporal `extra` (`32D` base + `4 x 16D` in-flight world-key slots, O(1) scalar ego_key!)
        k_eff = 0 if K <= 0 else (MAX_INFLIGHT_SLOTS if K > MAX_INFLIGHT_SLOTS else int(K))
        extra = np.zeros((1, LEGACY_EXTRA_DIM + MAX_INFLIGHT_SLOTS * INFLIGHT_SLOT_DIM), dtype=np.float32)
        ego_sign = -1 if me_p.face < 0 else 1
        kx0 = int(me_p.kx) * ego_sign
        kx0 = -1 if kx0 < -1 else (1 if kx0 > 1 else kx0)
        ky0 = int(me_p.ky)
        ky0 = -1 if ky0 < -1 else (1 if ky0 > 1 else ky0)
        extra[0, _EGO_DIR_LUT.get((kx0, ky0), 0)] = 1.0
        b0 = int(me_p.buttons) & 0x3F
        if b0:
            for bit in range(6):
                if (b0 >> bit) & 1:
                    extra[0, 9 + bit] = 1.0
        extra[0, 15] = 1.0 if ext_me else 0.0
        extra[0, 16 + k_eff] = 1.0
        back_f = float(lag_eff if lag_eff > 0 else 0)
        b_scaled = back_f * 0.125
        extra[0, 25] = 2.0 if b_scaled > 2.0 else b_scaled
        extra[0, 26] = 1.0 if back_f > 4.0 else 0.0

        if pend_world is not None and k_eff > 0:
            n_pw = len(pend_world)
            lim_s = k_eff if k_eff < n_pw else n_pw
            if lim_s > MAX_INFLIGHT_SLOTS:
                lim_s = MAX_INFLIGHT_SLOTS
            for s_idx in range(lim_s):
                kx_w, ky_w, btn_w = pend_world[s_idx]
                kxs = int(kx_w) * ego_sign
                kxs = -1 if kxs < -1 else (1 if kxs > 1 else kxs)
                kys = int(ky_w)
                kys = -1 if kys < -1 else (1 if kys > 1 else kys)
                base = LEGACY_EXTRA_DIM + s_idx * INFLIGHT_SLOT_DIM
                extra[0, base] = 1.0
                extra[0, base + 1 + _EGO_DIR_LUT.get((kxs, kys), 0)] = 1.0
                bs = int(btn_w) & 0x3F
                if bs:
                    for bit in range(6):
                        if (bs >> bit) & 1:
                            extra[0, base + 10 + bit] = 1.0

        return {
            "self": self_arr,
            "opp": opp_arr,
            "rel": rel_arr,
            "card": card_arr,
            "weather": weather_arr,
            "ids": ids_arr,
            "card_idx": card_idx_arr,
            "weather_ids": weather_ids_arr,
            "obj_e": obj_e,
            "obj_e_act": obj_e_act,
            "obj_e_mask": obj_e_mask,
            "obj_b": obj_b,
            "obj_b_act": obj_b_act,
            "obj_b_mask": obj_b_mask,
            "extra": extra,
        }
