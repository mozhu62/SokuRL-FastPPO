"""
Unified 3-Branch Universal-Hold Labeler (`split_hold_runs_vnext`),
pure-NumPy tactical object features, and fair-view match label extraction (`compute_match_labels_vnext`).
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

import numpy as np
from .suika_objects import object_rules

from ..config import DASH_INTENTS, DIR_OFFSETS, HOLD_DURATIONS, MOTION_SEQS, SKILL_INTENTS
from ..controller import MacroExecutorVNext, ego_dir_from_world
from .types import BULLET_EDGES, InMemoryMatchBlock, ensure_soku_ref_path


def split_hold_runs_vnext(
    kx: Sequence[int],
    ky: Sequence[int],
    btns: Sequence[int],
    face: Sequence[int],
    labels: Any,
    start: int,
    end: int,
    intr: Sequence[bool],
    hold_durations: Sequence[int] = HOLD_DURATIONS,
    *,
    base_off: int = 0,
    return_effective_intents: bool = False,
) -> (
    tuple[list[bool], list[bool], list[int], list[int]]
    | tuple[list[bool], list[bool], list[int], list[int], list[int], list[int]]
):
    """
    Single-Source `MacroExecutorVNext`-Driven 3-Branch Universal-Hold Chunker.

    Eliminates all shadow state-machine desyncs (`pre_skip` blind zones, pre-onset buffered jumps, and
    3-vs-4 beat `[0]` rising-edge prepends) by driving offline chunking directly with `MacroExecutorVNext`:
      - Every executor drain frame (`not ex.is_busy`) is marked `sup[off] = True`, and `sup` is True ONLY
        on executor drain frames -> `drains_on_sup == 100.00%` and `sup_visited == 100.00%` by construction!
      - Delayed-view 6-trigger `intr` calls `ex.maybe_interrupt(True)` identically to online runtime,
        recording right-censored survival targets `censor_min in {2, 3}` (or `h_sup = False` if `l_obs == 1`).
    """
    n = end - start
    sup = [False] * n
    h_sup = [False] * n
    hold_y = [0] * n
    censor_min = [0] * n
    iy_eff = [0] * n
    trig_eff = [0] * n
    if n <= 0:
        if return_effective_intents:
            return sup, h_sup, hold_y, censor_min, iy_eff, trig_eff
        return sup, h_sup, hold_y, censor_min

    dur_to_idx = {int(d): idx for idx, d in enumerate(hold_durations)}
    max_d = int(max(hold_durations))

    # Precompute next macro frame `m > f` within `[start, end)` so holds never overrun a macro start
    next_macro_at = [end] * n
    nxt = end
    for idx_rev in range(n - 1, -1, -1):
        next_macro_at[idx_rev] = nxt
        f_rev = start + idx_rev
        if int(labels[f_rev][0]) != 0:
            nxt = f_rev

    ex = MacroExecutorVNext(hold_durations=tuple(int(d) for d in hold_durations), interruptible=True)
    active_dec_f = -1
    hold_start_f = -1

    for f in range(start, end):
        off = f - start
        fi = f - base_off
        f_cur = int(face[fi])
        f_sign = 1 if f_cur >= 0 else -1

        # 1. Fair-view reflex interrupt (identical to online runtime calling `ex.maybe_interrupt(intr_now)` before `is_busy`)
        if f > start and bool(intr[off]):
            if ex.maybe_interrupt(True) and active_dec_f >= start:
                dec_off = active_dec_f - start
                l_obs = f - hold_start_f
                if l_obs <= 1:
                    h_sup[dec_off] = False
                    hold_y[dec_off] = 0
                    censor_min[dec_off] = 0
                else:
                    h_sup[dec_off] = True
                    hold_y[dec_off] = dur_to_idx.get(l_obs, min(len(hold_durations) - 1, l_obs - 1))
                    censor_min[dec_off] = l_obs

        # 2. If executor still holds locked motion prefix beats or uninterrupted hold beats, step 1 frame
        if ex.is_busy:
            ex.tick(0, 0, 0, 0, 0, face=f_cur)
            continue

        # 3. Executor is empty (`not ex.is_busy`) -> guaranteed supervised decision frame!
        sup[off] = True
        cap_end = next_macro_at[off]
        raw_iy, raw_tr = int(labels[f][0]), int(labels[f][1])

        if raw_iy != 0:
            seq_len = ex.motion_beat_count(raw_iy)
            p_end = f + seq_len
            if p_end <= cap_end:
                u = p_end
                hold_lim = min(p_end + max_d - 1, cap_end)
                if raw_iy in SKILL_INTENTS:
                    t_bit = raw_tr & 6
                    if t_bit not in (2, 4):
                        t_bit = 2
                    while u < hold_lim:
                        ui = u - base_off
                        if (int(btns[ui + 1]) & t_bit) == 0:
                            break
                        u += 1
                    trig01 = 1 if t_bit == 4 else 0
                elif raw_iy in DASH_INTENTS:
                    dash_dx = 1 if raw_iy == 6 else -1
                    while u < hold_lim:
                        ui = u - base_off
                        f_u = 1 if int(face[ui]) >= 0 else -1
                        if (
                            f_u != f_sign
                            or int(kx[ui + 1]) * f_u != dash_dx
                            or int(ky[ui + 1]) != 0
                            or (int(btns[ui + 1]) & 0x3F) != 0
                        ):
                            break
                        u += 1
                    trig01 = 0
                else:
                    trig01 = 0

                d_obs = 1 + (u - p_end)
                h_idx = dur_to_idx.get(d_obs, min(len(hold_durations) - 1, d_obs - 1))
                iy_eff[off] = raw_iy
                trig_eff[off] = trig01
                h_sup[off] = True
                hold_y[off] = h_idx
                censor_min[off] = 0
                active_dec_f = f
                hold_start_f = p_end - 1
                ex.tick(raw_iy, 0, 0, trig01, h_idx, face=f_cur)
                continue

        # Branch 1 (`intent == 0`, or demoted boundary macro that cannot complete before `cap_end`)
        kx0 = int(kx[fi + 1])
        ky0 = int(ky[fi + 1])
        b0 = int(btns[fi + 1]) & 0x3F
        u = f + 1
        hold_lim = min(f + max_d, cap_end)
        while u < hold_lim:
            ui = u - base_off
            if (
                int(kx[ui + 1]) != kx0
                or int(ky[ui + 1]) != ky0
                or (int(btns[ui + 1]) & 0x3F) != b0
                or (int(face[ui]) >= 0) != (f_cur >= 0)
            ):
                break
            u += 1

        d_obs = u - f
        h_idx = dur_to_idx.get(d_obs, min(len(hold_durations) - 1, d_obs - 1))
        d_ego = ego_dir_from_world(kx0, ky0, f_cur)
        iy_eff[off] = 0
        trig_eff[off] = 0
        h_sup[off] = True
        hold_y[off] = h_idx
        censor_min[off] = 0
        active_dec_f = f
        hold_start_f = f
        ex.tick(0, d_ego, b0, 0, h_idx, face=f_cur)

    if return_effective_intents:
        return sup, h_sup, hold_y, censor_min, iy_eff, trig_eff
    return sup, h_sup, hold_y, censor_min


def _bullet_contact_classes(contact: np.ndarray, ext_ok: np.ndarray) -> np.ndarray:
    """First enemy-object contact class in 1..5f (0), 6..12f (1), 13..20f (2), none in 1..20f (3), or -1 invalid."""
    L = len(contact)
    out = np.full(L, -1, dtype=np.int8)
    e0, e1, e2 = BULLET_EDGES
    if L <= e2:
        return out
    from numpy.lib.stride_tricks import sliding_window_view

    ok_win = sliding_window_view(ext_ok, e2 + 1)  # [L - e2, 21], covers i .. i + 20
    valid = ok_win.all(axis=1)
    c_win = sliding_window_view(contact[1:], e2)  # [L - e2, 20], covers i + 1 .. i + 20
    any_hit = c_win.any(axis=1)
    dt = np.argmax(c_win, axis=1) + 1  # 1..20 when any_hit is True
    cls = np.where(~any_hit, 3, np.where(dt <= e0, 0, np.where(dt <= e1, 1, 2))).astype(np.int8)
    out[: L - e2] = np.where(valid, cls, np.int8(-1))
    return out


def _opp_action_class(a: int) -> int:
    """12-way opponent action class (pure Python, avoids importing torch via soku_ai.opp_pred)."""
    if a <= 5 or a == 10:
        return 0
    if 6 <= a <= 9:
        return 1
    if a == 200:
        return 2
    if a == 201:
        return 3
    if 202 <= a <= 215:
        return 4
    if 150 <= a <= 166:
        return 5
    if 50 <= a <= 107:
        return 6
    if a in (180, 181, 197, 198, 199):
        return 7
    if 300 <= a < 400:
        return 8
    if 400 <= a < 500:
        return 9
    if 500 <= a < 600:
        return 10
    return 11


def _pure_numpy_objfeat_arrays(block: InMemoryMatchBlock, *, extra_keep: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy equivalent of `gpu_pipe_v13.objfeat_arrays` (zero PyTorch / ROCm DLL import in workers)."""
    from soku_ai.game_knowledge import knowledge as kn_
    from soku_ai.object_triggers import trigger_rules

    x, c = block.x, block.cache
    E = len(x.o_action)
    if E == 0:
        return np.zeros(0, dtype=np.int16), np.zeros(0, dtype=np.int16)

    st = np.asarray(x.obj_start, dtype=np.int64).reshape(-1)
    cn = np.asarray(x.obj_count, dtype=np.int64).reshape(-1)
    fs = np.repeat(np.arange(len(st)), cn)
    srt = np.repeat(st, cn) + (np.arange(cn.sum()) - np.repeat(np.cumsum(cn) - cn, cn))
    frame = np.zeros(E, dtype=np.int64)
    side = np.zeros(E, dtype=np.int64)
    frame[srt] = fs // 2
    side[srt] = fs % 2

    ch = np.asarray(c.p_i8[frame, side, 1], dtype=np.int64)
    act = np.asarray(x.o_action, dtype=np.int64)
    img = np.asarray(x.o_image, dtype=np.int64) & 0xFFFF
    fr = np.asarray(x.o_frame, dtype=np.int64)
    ff = np.asarray(x.o_frame_flags, dtype=np.int64)
    af = np.asarray(x.o_attack_flags, dtype=np.int64)
    nb = np.asarray(x.o_box_n, dtype=np.int64)
    one = np.ones(E, dtype=np.int64)
    raw = np.stack((one, ch, act, img, fr, np.maximum(nb[:, 1], 0), np.asarray(x.o_n_hurt, dtype=np.int64), ff, af), axis=1)
    ph = trigger_rules().phase_ids(raw)
    # 独立保留掩码，不能将萃香规则号写到外部触发表的 phase 索引中。
    if extra_keep is not None:
        extra_keep[:] = object_rules(ch, act, getattr(x, "o_sequence", None), img, fr, ff, af,
                                     x.o_active, nb[:, 1], x.o_n_hurt) != 0
    kn = kn_().objects(one.astype(bool), ch, act, img, fr, ff, af)
    code = np.where(
        kn[:, 0] > 0.5,
        np.rint(kn[:, 1].astype(np.float64) * 60.0).astype(np.int64) * 4
        + kn[:, 2].astype(np.int64) * 2
        + kn[:, 3].astype(np.int64),
        -1,
    )
    return ph.astype(np.int16), code.astype(np.int16)


class _IntentLabelsVNext(list):
    def __init__(self, items: Sequence[tuple[int, int]]):
        super().__init__(items)
        self.macro_end: dict[int, int] = {}
        self.pre_skip: dict[int, int] = {}


_VNEXT_MACRO_LEAD = 3
_VNEXT_MACRO_MAX_SPAN = 20
_VNEXT_MACRO_MAX_TRIGGER_GAP = 12
_VNEXT_DASH_PATTERNS: dict[int, tuple[int, ...]] = {6: (5, 0, 5), 7: (4, 0, 4)}
_VNEXT_DASH_ACTIONS: dict[int, tuple[int, ...]] = {6: (200, 202, 206), 7: (201, 203, 207)}
_VNEXT_SKILL_PATTERNS: dict[int, tuple[tuple[int, ...], ...]] = {
    1: ((2, 3, 5),),
    2: ((5, 2, 3), (5, 3, 2, 3), (5, 0, 2, 3)),
    3: ((2, 1, 4),),
    4: ((2, 0, 2),),
    8: ((4, 2, 1),),
}
_VNEXT_DIR_MAP: dict[tuple[int, int], int] = {d: idx for idx, d in enumerate(DIR_OFFSETS)}


def _label_intents_vnext(cache: Any, f_start: int, f_end: int, side: int) -> _IntentLabelsVNext:
    """
    100.00% bit-exact equivalent of `wire_cache._label_intents_from_cache(..., retire_spell_intent=True, with_421=True)`
    WITHOUT importing `soku_ai.env` (which otherwise imports PyTorch + ROCm DLLs inside every worker process!).
    """
    from soku_ai.skill_table import skill_intent

    T_len = f_end - f_start
    res = _IntentLabelsVNext([(0, 0)] * max(0, T_len))
    if T_len <= 1:
        return res

    seq = cache.frame_seq[f_start:f_end]
    meta = cache.frame_meta[f_start:f_end]
    hp = cache.p_i16[f_start:f_end, :, 0]
    sc = meta[:, 3]
    ms_col = meta[:, 5]
    active_f = ((sc == 0) & (ms_col == 0)) | (ms_col == 1) | (ms_col == 2)
    ok = (
        (seq[1:] == seq[:-1] + 1)
        & (meta[:-1, 6] == meta[1:, 6])
        & (meta[:-1, 7] == meta[1:, 7])
        & (meta[:-1, 8] == meta[1:, 8])
        & (hp[:-1, 0] > 0)
        & (hp[:-1, 1] > 0)
        & active_f[:-1]
        & active_f[1:]
    ).tolist()

    p8 = np.asarray(cache.p_i8[f_start:f_end, side])
    act = np.asarray(cache.p_u16[f_start:f_end, side, 0]).tolist()
    kx = p8[:, 2].tolist()
    ky = p8[:, 3].tolist()
    face = p8[:, 0].tolist()
    btns = p8[:, 4].astype(np.uint8).tolist()
    char = int(p8[0, 1])

    edges: list[tuple[int, int]] = []
    dash_cand: dict[int, tuple[int, int]] = {}
    seg_lo = 0
    last_end = 0

    def place(intent: int, trig: int, p: int, ms: int | None, onset: int) -> bool:
        nonlocal last_end
        lo = max(seg_lo, last_end)
        t_lab = max(p - _VNEXT_MACRO_LEAD, lo)
        if t_lab >= onset or res[t_lab][0] != 0:
            return False
        res[t_lab] = (intent, trig)
        res.macro_end[t_lab] = onset
        if ms is not None:
            ms = max(ms, lo)
            if ms < t_lab:
                res.pre_skip[ms] = t_lab
        last_end = onset
        return True

    for i in range(1, T_len):
        if not ok[i - 1]:
            edges.clear()
            dash_cand.clear()
            seg_lo = i
            continue
        if face[i] != face[i - 1]:
            edges.clear()
            dash_cand.clear()
        elif kx[i] != kx[i - 1] or ky[i] != ky[i - 1]:
            edges.append((i, _VNEXT_DIR_MAP[(kx[i] * face[i - 1], ky[i])]))
            if len(edges) >= 3:
                last3 = (edges[-3][1], edges[-2][1], edges[-1][1])
                for intent, pat in _VNEXT_DASH_PATTERNS.items():
                    if last3 == pat and i - edges[-3][0] <= _VNEXT_MACRO_MAX_SPAN:
                        dash_cand[intent] = (edges[-3][0] - 1, i)
        a = act[i]
        if a == act[i - 1]:
            continue
        prev = act[i - 1]
        if 500 <= a < 600 and not (500 <= prev < 600 and (a - 500) // 20 == (prev - 500) // 20):
            intent_opt = skill_intent(char, a, True)
            if intent_opt is None:
                continue
            w_lo = max(seg_lo + 1, i - _VNEXT_MACRO_MAX_TRIGGER_GAP)
            p_trig = None
            trig = 0
            for t in range(i, w_lo - 1, -1):
                rising = btns[t] & ~btns[t - 1] & 6
                if rising:
                    p_trig = t
                    trig = rising if rising in (2, 4) else (4 if (a - 500) % 5 in (1, 3) else 2)
                    break
            if p_trig is None:
                continue
            if any(btns[t] & ~btns[t - 1] & 32 for t in range(p_trig, i + 1)):
                continue
            ms = None
            for pat in _VNEXT_SKILL_PATTERNS[intent_opt]:
                n_pat = len(pat)
                for q in range(len(edges) - 1, n_pat - 2, -1):
                    if edges[q][0] > p_trig:
                        continue
                    if p_trig - edges[q][0] > _VNEXT_MACRO_MAX_TRIGGER_GAP:
                        break
                    if (
                        tuple(e[1] for e in edges[q - n_pat + 1 : q + 1]) == pat
                        and edges[q][0] - edges[q - n_pat + 1][0] <= _VNEXT_MACRO_MAX_SPAN
                    ):
                        cand = edges[q - n_pat + 1][0] - 1
                        ms = cand if ms is None else max(ms, cand)
                        break
            if place(intent_opt, trig, p_trig, ms, i):
                edges.clear()
                dash_cand.clear()
            continue
        for intent in (6, 7):
            if intent in dash_cand and a in _VNEXT_DASH_ACTIONS[intent]:
                start_d, end_d = dash_cand[intent]
                if i - end_d <= _VNEXT_MACRO_MAX_TRIGGER_GAP and place(intent, 0, end_d, start_d, i):
                    edges.clear()
                    dash_cand.clear()
                break
    return res


def compute_match_labels_vnext(
    block: InMemoryMatchBlock,
    sides: Sequence[int],
    *,
    seed: int = 13,
    match_key: str = "0",
) -> tuple[list[tuple[int, int]], dict[int, dict[str, np.ndarray]]]:
    """
    Compute full per-frame Unified 3-Branch Universal-Hold & auxiliary labels on `block`
    for each admitted Suika perspective `side in sides` BEFORE pruning decorative VFX.
    """
    ensure_soku_ref_path()
    from soku_ai import assemble_v13 as A
    from soku_ai import tables_v13 as T
    from soku_ai.wire_cache import playable_segments_from_cache, prepare_v8_segment

    c = block.cache
    F = block.n_frames
    segments = playable_segments_from_cache(c, 0, F)
    lut = np.asarray([_opp_action_class(a) for a in range(1024)], dtype=np.int8)
    out_by_side: dict[int, dict[str, np.ndarray]] = {}

    for side in sides:
        side = int(side)
        arr = {
            "seg_start": np.full(F, -1, dtype=np.int32),
            "back": np.zeros(F, dtype=np.int16),
            "ready": np.zeros(F, dtype=np.bool_),
            "intr": np.zeros(F, dtype=np.bool_),
            "sup": np.zeros(F, dtype=np.bool_),
            "h_sup": np.zeros(F, dtype=np.bool_),
            "hold_y": np.zeros(F, dtype=np.int8),
            "cmin": np.zeros(F, dtype=np.int8),
            "iy": np.zeros(F, dtype=np.int8),
            "trig": np.zeros(F, dtype=np.int8),  # 0 = B (mask 2), 1 = C (mask 4)
            "legal_change": np.zeros(F, dtype=np.bool_),
            "legal_spell": np.zeros(F, dtype=np.bool_),
            "opp8": np.full(F, -1, dtype=np.int8),
            "opp15": np.full(F, -1, dtype=np.int8),
            "risk": np.zeros(F, dtype=np.uint8),
            "risk_ok": np.zeros(F, dtype=np.bool_),
            "hp60": np.zeros(F, dtype=np.float16),
            "hp60_ok": np.zeros(F, dtype=np.bool_),
            "bullet": np.full(F, -1, dtype=np.int8),
        }

        lbl = _label_intents_vnext(c, 0, F, side)
        for ss, se in segments:
            L = se - ss
            if L <= 1:
                continue
            seg = prepare_v8_segment(c, ss, se, side, 4, 2, f"{seed}:{match_key}:{side}:{ss}")
            p8 = np.asarray(c.p_i8[ss : se + 1, side])
            face, kx, ky, btns = p8[:, 0], p8[:, 2], p8[:, 3], p8[:, 4].astype(np.int64) & 0xFF
            intr_arr = np.asarray(seg["intr"], dtype=np.bool_)

            # Shift 4-beat rising-edge `[0] + seq` macros (`22/66/44`) back by 1 frame when `t_lab - 1`
            # was already holding `seq[0]`, so beat 4 lands on the exact human trigger/dash frame `p`!
            last_macro_end = ss
            for off_m in range(L):
                gm = ss + off_m
                m_iy, m_tr = int(lbl[gm][0]), int(lbl[gm][1])
                if m_iy == 0:
                    continue
                if m_iy in (4, 6, 7) and off_m >= 2 and (gm - 1) >= last_macro_end and int(lbl[gm - 1][0]) == 0:
                    seq0 = MOTION_SEQS[m_iy][0]
                    prev1_ego = ego_dir_from_world(int(kx[off_m]), int(ky[off_m]), int(face[off_m - 1]))
                    prev2_ego = ego_dir_from_world(int(kx[off_m - 1]), int(ky[off_m - 1]), int(face[off_m - 2]))
                    if prev1_ego == seq0 and prev2_ego == seq0:
                        lbl[gm - 1] = (m_iy, m_tr)
                        lbl[gm] = (0, 0)
                        if gm in lbl.macro_end:
                            lbl.macro_end[gm - 1] = lbl.macro_end.pop(gm)
                last_macro_end = max(last_macro_end, int(lbl.macro_end.get(gm, gm + 3)))

            res_chunk = split_hold_runs_vnext(
                kx.tolist(),
                ky.tolist(),
                btns.tolist(),
                face.tolist(),
                lbl,
                ss,
                se,
                intr_arr.tolist(),
                HOLD_DURATIONS,
                base_off=ss,
                return_effective_intents=True,
            )
            assert len(res_chunk) == 6
            sup, h_sup, hold_y, cmin, iy_eff, trig_eff = res_chunk

            sl = slice(ss, se)
            arr["seg_start"][sl] = ss
            arr["back"][sl] = (seg["g_me"] - seg["g_opp"]).astype(np.int16)
            arr["ready"][sl] = np.asarray(seg["ready"], dtype=np.bool_)
            arr["intr"][sl] = intr_arr
            arr["sup"][sl] = np.asarray(sup, dtype=np.bool_)
            arr["h_sup"][sl] = np.asarray(h_sup, dtype=np.bool_)
            arr["hold_y"][sl] = np.asarray(hold_y, dtype=np.int8)
            arr["cmin"][sl] = np.asarray(cmin, dtype=np.int8)
            arr["iy"][sl] = np.asarray(iy_eff, dtype=np.int8)
            arr["trig"][sl] = np.asarray(trig_eff, dtype=np.int8)

            cards = np.asarray(c.p_cards[sl, side], dtype=np.int64)
            n_hand = (cards < T.NO_CARD).sum(1)
            ci = T.card_index(np.asarray(c.p_i8[sl, side, 1], dtype=np.int64)[:, None], cards)
            cost = T.CARD_COST[ci[:, 0]]
            cloudy = (np.asarray(c.frame_meta[sl, 0], dtype=np.int64) == 2) & (cards[:, 0] >= 200) & (cost > 1)
            cost = np.where(cloudy, cost - 1, cost)
            arr["legal_change"][sl] = n_hand >= 2
            arr["legal_spell"][sl] = (cards[:, 0] < T.NO_CARD) & (cost <= n_hand)

            opp = 1 - side
            act_o = np.asarray(c.p_u16[sl, opp, 0], dtype=np.int64)
            act_m = np.asarray(c.p_u16[sl, side, 0], dtype=np.int64)
            hp = np.asarray(c.p_i16[sl, :, 0], dtype=np.int64)
            idx = np.arange(L)

            def _at(off_h: int):
                j = idx + off_h
                ok = j < L
                return np.minimum(j, L - 1), ok

            j8, ok8 = _at(8)
            j15, ok15 = _at(15)
            arr["opp8"][sl] = np.where(ok8, lut[np.clip(act_o[j8], 0, 1023)], -1)
            arr["opp15"][sl] = np.where(ok15, lut[np.clip(act_o[j15], 0, 1023)], -1)

            r0 = np.zeros(L, dtype=np.uint8)
            r1 = np.zeros(L, dtype=np.uint8)
            r2 = np.zeros(L, dtype=np.uint8)
            for k in range(1, 21):
                jk, okk = _at(k)
                r0 |= ((hp[jk, side] < hp[idx, side]) & okk).astype(np.uint8)
                r1 |= (np.isin(act_m[jk], (143, 145)) & okk).astype(np.uint8)
                r2 |= ((hp[jk, opp] < hp[idx, opp]) & okk).astype(np.uint8)
            arr["risk"][sl] = r0 | (r1 << 1) | (r2 << 2)
            arr["risk_ok"][sl] = _at(20)[1]

            j60, ok60 = _at(60)
            diff = hp[:, side] - hp[:, opp]
            arr["hp60"][sl] = np.where(ok60, (diff[j60] - diff) / 10000.0, 0.0).astype(np.float16)
            arr["hp60_ok"][sl] = ok60

            g = np.arange(ss, se, dtype=np.int64)
            contact = A.enemy_object_contact(block, g, side)
            arr["bullet"][sl] = _bullet_contact_classes(contact, np.asarray(block.x.ok[sl], dtype=np.bool_))

        out_by_side[side] = arr

    block.labels_by_side = out_by_side
    return segments, out_by_side
