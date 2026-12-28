"""
Vectorized Suika V-Next Feature Assembler (`assemble_vnext`),
Stage-1/Stage-2 Random-Clip Sampler, and Full-Match Stream-Ordered TBPTT Generator.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from .suika_objects import apply_suika_rules, fill_unboxed_object_geometry

from ..config import (
    INFLIGHT_SLOT_DIM,
    INTENT_CROSSUP_MIRROR_LUT,
    LEGACY_EXTRA_DIM,
    MAX_ENEMY_OBJS,
    MAX_INFLIGHT_SLOTS,
    MAX_OWN_OBJS,
    OBJ_IDX_CT_KNOWN,
    OBJ_IDX_CT_LIMIT,
    OBJ_IDX_CT_NONE,
    OBJ_IDX_N_ATTACK,
)
from .types import (
    K_CHOICES_VNEXT,
    K_PROBS_VNEXT,
    InMemoryMatchBlock,
    block_perspective_weight,
    ensure_soku_ref_path,
)


def _clean_f32(arr: np.ndarray) -> np.ndarray:
    return np.nan_to_num(np.asarray(arr, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def assemble_vnext(
    block: InMemoryMatchBlock,
    g_me: np.ndarray,
    sides: np.ndarray,
    g_opp: np.ndarray,
    ready: np.ndarray,
    K: np.ndarray,
    pend_world: np.ndarray | None = None,
    opp_prev_ok: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """
    Single-pass vectorized Suika V-Next CPU feature assembler for `N` frames (100% bit-identical to legacy
    two-pass stripping, while completely eliminating redundant `habit_rates`, 32D `threat_radar`, legacy `pend`,
    and duplicate `object_section` / `.pat` frame-table queries):
      - `self [N, 168]` (`keyhold0..7` columns zeroed)
      - `opp [N, 169]` (13D `habit` never computed)
      - `rel [N, 34]` (32D 4-sector `radar` never computed)
      - `card [N, 108]`, `weather [N, 41]`, `ids [N, 4]`, `card_idx [N, 10]`, `weather_ids [N, 2]`
      - `obj_e [N, 24, 56]` + `obj_b [N, 24, 56]` (single-pass VFX-free pools + unboxed Euclidean fallback)
      - `extra [N, 96]` (32D base + 4 x 16D in-flight pending slots for `K in 0..4`)
    """
    ensure_soku_ref_path()
    from soku_ai import assemble_v13 as A
    from soku_ai.features_v13 import flags as FL
    from soku_ai.features_v13 import geometry as GEO
    from soku_ai.features_v13 import threat as TH
    from soku_ai.wire_cache_v12 import knowledge_block_from_cache

    c, x = block.cache, block.x
    g_me = np.asarray(g_me, dtype=np.int64)
    N = len(g_me)
    rows = np.arange(N)
    sides = np.asarray(sides, dtype=np.int64)
    opp = 1 - sides
    g_opp = np.asarray(g_opp, dtype=np.int64)
    ready = np.asarray(ready, dtype=np.bool_)
    K = np.clip(np.asarray(K, dtype=np.int64), 0, MAX_INFLIGHT_SLOTS)

    ext_me = np.asarray(x.ok[g_me], dtype=np.bool_)
    opp_known = ready & (np.asarray(c.p_i8[g_opp, opp, 0]) != 0)
    ext_op = np.asarray(x.ok[g_opp], dtype=np.bool_) & opp_known
    face = np.where(np.asarray(c.p_i8[g_me, sides, 0]) < 0, -1.0, 1.0)

    # 1. Self & Opponent Fighter + Static `.pat` Pose Knowledge (skips legacy `habit_rates` completely)
    allslots = np.ones((N, 5), dtype=np.bool_)
    me = A._fighter(block, g_me, g_me, sides, np.ones(N), ext_me, np.ones(N), allslots)
    rev = allslots if A.OPP_SKILLS == "all" else A.revealed_slots(block, g_opp, opp)
    ofc = np.where(np.asarray(c.p_i8[g_opp, opp, 0]) < 0, -1.0, 1.0)
    op = (
        A._fighter(block, g_opp, g_me, opp, ofc * face, ext_op, np.zeros(N), rev & opp_known[:, None])
        * opp_known[:, None]
    )
    pframe = np.zeros((N, 2), dtype=np.int64)
    pframe[rows, sides] = x.p_frame[g_me, sides]
    pframe[rows, opp] = x.p_frame[g_opp, opp]
    kb = knowledge_block_from_cache(c, g_me, sides, opp_known, ext_op, pframe, version=None, g_opp=g_opp)
    h = (kb.shape[1] - 2 * A.NA) // 2
    kn_me = np.concatenate((kb[:, : A.NA], kb[:, 2 * A.NA : 2 * A.NA + h]), axis=1)
    kn_op = np.concatenate((kb[:, A.NA : 2 * A.NA], kb[:, 2 * A.NA + h :]), axis=1) * opp_known[:, None]

    self_clean = _clean_f32(np.concatenate((me, kn_me), axis=1))
    opp_clean = _clean_f32(np.concatenate((op, kn_op, opp_known[:, None]), axis=1))
    self_clean[:, 48:56] = 0.0
    opp_clean[:, 48:56] = 0.0

    # 2. Pairwise Fighter Relative Geometry + Box Overlap + Vertical Aim (`34D`, skips 32D `threat_radar`)
    mx, my, mvx, mvy = (np.asarray(c.p_f32[g_me, sides, k], np.float64) for k in range(4))
    ox, oy, ovx, ovy = (np.asarray(c.p_f32[g_opp, opp, k], np.float64) for k in range(4))
    dx, dy = (ox - mx) * face, oy - my
    kk = opp_known.astype(np.float64)
    osp = np.asarray(c.p_u16[g_me, opp, 4], np.float64)
    opp_act = np.asarray(c.p_u16[g_opp, opp, 0], np.int64)
    blocking = (opp_act >= 150) & (opp_act <= 166)
    geo_rel = (
        np.stack(
            (
                dx / A.X_MAX,
                dy / 1000.0,
                np.abs(dx) / A.X_MAX,
                np.hypot(dx, dy) / A.X_MAX,
                np.clip((ovx * ofc * face - mvx) / 16.0, -4, 4),
                np.clip((ovy - mvy) / 16.0, -4, 4),
                np.sign(ox - mx) == face,
                np.sign(mx - ox) == ofc,
                np.zeros(N),
                np.minimum(ox, A.X_MAX - ox) / 640.0,
                np.zeros(N),
                np.ones(N),
                osp < 200,
                (osp < 250) & blocking,
                np.clip(np.asarray(c.p_u16[g_me, sides, 8], np.float64) / 30.0, 0, 2),
                np.clip(np.asarray(c.p_u16[g_me, opp, 8], np.float64) / 30.0, 0, 2),
            ),
            axis=1,
        )
        * kk[:, None]
    )
    geo_rel[:, 8] = np.minimum(mx, A.X_MAX - mx) / 640.0
    geo_rel[:, 10] = np.where(face > 0, mx, A.X_MAX - mx) / A.X_MAX
    geo_rel[:, 11] = kk
    both = ext_me & ext_op
    fb = GEO.fighter_box_features(A._fighter_boxes(block, g_me, sides), A._fighter_boxes(block, g_opp, opp))
    fb = np.where(np.isin(np.arange(fb.shape[1]), [0, 1]), fb, np.clip(fb / 320.0, -1.0, 3.0)) * both[:, None]

    if opp_prev_ok is None:
        opp_prev_ok_b = (g_opp - 1) >= block.match_start[block.match_of(g_opp)]
    else:
        opp_prev_ok_b = np.asarray(opp_prev_ok, dtype=np.bool_)
    ovy_prev = np.asarray(c.p_f32[np.maximum(g_opp - 1, 0), opp, 3], np.float64)
    vert = A.vert_features(
        my,
        oy,
        ovy,
        ovy_prev,
        opp_prev_ok_b,
        g_me - g_opp,
        A.hurt_extent(x.p_hurt[g_me, sides], np.where(ext_me, x.p_n_hurt[g_me, sides], 0), my),
        A.hurt_extent(x.p_hurt[g_opp, opp], np.where(ext_op, x.p_n_hurt[g_opp, opp], 0), oy),
        both,
        kk,
    )
    rel_clean = _clean_f32(np.concatenate((geo_rel, fb, vert), axis=1))

    # 3. Hand Cards, Dynamic Cloudy Cost, Gauge, Weather, & Categorical IDs
    me_char = np.asarray(c.p_i8[g_me, sides, 1], dtype=np.int64)
    op_char = np.asarray(c.p_i8[g_me, opp, 1], dtype=np.int64)
    me_cards = np.asarray(c.p_cards[g_me, sides], dtype=np.int64)
    op_cards = np.asarray(c.p_cards[g_me, opp], dtype=np.int64)
    weather_id = np.asarray(c.frame_meta[g_me, 0], dtype=np.int64)
    disp = np.asarray(c.frame_meta[g_me, 1], dtype=np.int64)
    counter = np.asarray(c.frame_meta[g_me, 2], dtype=np.float64)
    op_cards = np.where((weather_id == A.MOUNTAIN_VAPOR)[:, None], A.T.NO_CARD, op_cards)
    ci_me = A.T.card_index(me_char[:, None], me_cards)
    ci_op = A.T.card_index(op_char[:, None], op_cards)
    active = (weather_id >= 0) & (weather_id < A.CLEAR)
    aurora = active & (disp == A.AURORA) & A.AURORA_MASK
    w_vis = np.where(aurora, A.AURORA, weather_id)

    def _dyn_cost(cards_arr: np.ndarray, ci_arr: np.ndarray, side_rows: np.ndarray) -> np.ndarray:
        base_c = np.where(ext_me[:, None], np.asarray(x.p_card_cost[g_me, side_rows], np.int64), A.T.CARD_COST[ci_arr])
        base_c = np.where(base_c >= A.T.NO_CARD, A.T.CARD_COST[ci_arr], base_c)
        cloudy = (w_vis == A.CLOUDY)[:, None] & (cards_arr >= 200) & (base_c > 1)
        return np.where(cloudy, base_c - 1, base_c)

    hand_me, _ = A._hand(me_cards, ci_me, _dyn_cost(me_cards, ci_me, sides), np.ones(N))
    hand_op, _ = A._hand(op_cards, ci_op, _dyn_cost(op_cards, ci_op, opp), np.ones(N))
    gauge = []
    for sd in (sides, opp):
        cg = np.asarray(x.p_card_gauge[g_me, sd], np.float64) / 500.0 * ext_me
        cc = np.asarray(x.p_card_count[g_me, sd], np.float64)
        gauge += [cg, cc / 5.0 * ext_me, (1.0 - cg) * ext_me, (cc >= 5) * ext_me]
    card_clean = _clean_f32(np.concatenate((hand_me, hand_op, np.stack(gauge, axis=1)), axis=1))

    fc = (~active) & (disp >= 0) & (disp < A.CLEAR)
    w_st = np.stack(
        (
            active,
            np.where(active, counter / 1000.0, 0),
            np.where(fc, counter / 1000.0, 0),
            fc & (counter >= 850),
            active & (counter <= 150),
        ),
        axis=1,
    ).astype(np.float64)
    w_eff = np.where(active[:, None], A.EFFECT_TABLE[np.clip(w_vis, 0, A.N_WEATHERS)], 0.0)
    w_prev = (
        np.where(fc[:, None], A.EFFECT_TABLE[np.clip(disp, 0, A.N_WEATHERS)], 0.0)
        * np.clip(counter / 999.0, 0, 1)[:, None]
    )
    weather_clean = _clean_f32(np.concatenate((w_st, w_eff, w_prev), axis=1))

    ids = np.stack(
        (
            A.T.act_index(me_char, c.p_u16[g_me, sides, 0]),
            np.where(opp_known, A.T.act_index(np.asarray(c.p_i8[g_opp, opp, 1], np.int64), opp_act), 0),
            me_char + 1,
            np.where(opp_known, op_char + 1, 0),
        ),
        axis=1,
    ).astype(np.int64)
    card_idx = np.concatenate((ci_me, ci_op), axis=1).astype(np.int64)
    weather_ids = np.stack(
        (np.where(active, np.clip(w_vis, 0, 21), 21) + 1, np.clip(disp, 0, 21) + 1),
        axis=1,
    ).astype(np.int64)

    # 4. Single-Pass VFX-Free Dual Tactical Object Pools (`obj_e` & `obj_b`) with Unboxed Euclidean Fallback
    me4 = np.stack((mx, my, mvx, mvy), axis=1)
    s_own, r_own = A._gather(block, g_me, sides, ext_me)
    s_en, r_en = A._gather(block, g_opp, opp, ext_op)
    samp = np.concatenate((s_own, s_en))
    orow = np.concatenate((r_own, r_en))
    own = np.concatenate((np.ones(len(s_own), dtype=np.bool_), np.zeros(len(s_en), dtype=np.bool_)))

    if len(samp) == 0:
        obj_e = np.zeros((N, MAX_ENEMY_OBJS, A.OBJ_DIM), dtype=np.float32)
        obj_e_act = np.zeros((N, MAX_ENEMY_OBJS), dtype=np.int64)
        obj_e_mask = np.zeros((N, MAX_ENEMY_OBJS), dtype=np.bool_)
        obj_b = np.zeros((N, MAX_OWN_OBJS, A.OBJ_DIM), dtype=np.float32)
        obj_b_act = np.zeros((N, MAX_OWN_OBJS), dtype=np.int64)
        obj_b_mask = np.zeros((N, MAX_OWN_OBJS), dtype=np.bool_)
    else:
        gsrc = np.concatenate((g_me[s_own], g_opp[s_en]))
        oside = np.where(own, sides[samp], opp[samp])
        v2 = (np.asarray(x.flags[gsrc], dtype=np.int64) & A.EXT_OBJ_V2) != 0
        raw_geo = A.object_raw(block, orow, v2)
        ochar = np.asarray(c.p_i8[gsrc, oside, 1], dtype=np.int64)
        oxyv = np.stack([np.asarray(getattr(x, "o_" + n)[orow], np.float64) for n in ("x", "y", "vx", "vy")], axis=1)
        of = {n: np.asarray(getattr(x, "o_" + n)[orow], np.int64) for n in A.OBJ_FIELDS}
        Fctx, Fxy = A._fctx_batch(block, g_me, g_opp, sides, opp_known)

        geo = GEO.object_geometry(raw_geo, oxyv, me4[samp], face[samp])
        fill_unboxed_object_geometry(geo, raw_geo, oxyv, me4[samp], face[samp])
        live = TH.live_threat(raw_geo, own)
        ct = TH.contact_inputs(raw_geo)
        kn, act3, trig = A._object_knowledge(of, raw_geo, ochar, samp, oside, Fctx, Fxy, oxyv)
        sequence = x.o_sequence[orow] if hasattr(x, "o_sequence") else None
        apply_suika_rules(ochar, of, sequence, raw_geo, act3, trig)

        gs = geo.copy()
        gs[:, 1] /= A.X_MAX
        gs[:, 2] /= 1000.0
        gs[:, 3] /= 128.0
        gs[:, 4] /= 128.0
        gs[:, 5] /= A.X_MAX
        gs[:, 6] /= 32.0
        gs[:, 7] /= 32.0
        gs[:, 8] /= 32.0
        gs[:, 9] = 1.0 - np.clip(geo[:, 9] / 60.0, 0, 1)
        gs = np.clip(gs, -3, 8)
        ct[:, 1] /= 8.0

        o = lambda n: of[n]
        tok = np.concatenate(
            (
                np.stack(
                    (
                        ~own,
                        o("active") != 0,
                        raw_geo[:, 4],
                        raw_geo[:, 7] / 5.0,
                        o("n_hurt") / 5.0,
                        A._lg(o("hp")),
                        np.clip(o("hitstop") / 30.0, 0, 2),
                        np.clip(o("graze_counter") / 8.0, 0, 2),
                        np.clip(o("projectile_hits") / 8.0, 0, 2),
                        live,
                        (geo[:, 0] > 0) & (geo[:, 5] <= 0),
                    ),
                    axis=1,
                ),
                gs,
                ct,
                FL.attack_flag_features(o("attack_flags")),
                kn,
                act3,
                trig,
            ),
            axis=1,
        ).astype(np.float32)
        oact = A.T.obj_act_index(ochar, o("action"))

        is_active = o("active") != 0
        ct_known = tok[:, OBJ_IDX_CT_KNOWN] > 0.5
        can_hit = (~ct_known) | (tok[:, OBJ_IDX_CT_LIMIT] > 0.0) | (tok[:, OBJ_IDX_CT_NONE] > 0.5)
        live_atk = (tok[:, OBJ_IDX_N_ATTACK] > 0.0) & can_hit
        tactical = is_active & (
            live_atk
            | (o("n_hurt") > 0)
            | (kn[:, 2] > 0.5)
            | (act3[:, 1] > 0.5)
            | (trig[:, 0] > 0.5)
        )
        threat = tactical & (~own) & (live_atk | (act3[:, 1] > 0.5) | (kn[:, 2] > 0.5) | (trig[:, 0] > 0.5))
        own_tac = tactical & (~threat)

        edge = geo[:, 5]

        obj_e, obj_e_act, obj_e_mask = A._pad(samp[threat], edge[threat], tok[threat], oact[threat], N, MAX_ENEMY_OBJS)
        obj_b, obj_b_act, obj_b_mask = A._pad(samp[own_tac], edge[own_tac], tok[own_tac], oact[own_tac], N, MAX_OWN_OBJS)

    # 5. Build 96D Temporal `extra` (`32D` base + `4 x 16D` in-flight slots)
    extra = np.zeros((N, LEGACY_EXTRA_DIM + MAX_INFLIGHT_SLOTS * INFLIGHT_SLOT_DIM), dtype=np.float32)
    p8_me = np.asarray(c.p_i8[g_me, sides])
    dprev, bprev = A.ego_key(p8_me[:, 2], p8_me[:, 3], p8_me[:, 4].astype(np.int64) & 0xFF, p8_me[:, 0])
    extra[rows, dprev] = 1.0
    extra[:, 9:15] = bprev
    extra[:, 15] = ext_me.astype(np.float32)
    extra[rows, 16 + K] = 1.0
    back = np.maximum(g_me - g_opp, 0).astype(np.float32)
    extra[:, 25] = np.clip(back / 8.0, 0.0, 2.0)
    extra[:, 26] = (back > 4.0).astype(np.float32)

    if pend_world is not None:
        pw = np.asarray(pend_world, dtype=np.int64)
        for s_idx in range(min(MAX_INFLIGHT_SLOTS, pw.shape[1])):
            on = K > s_idx
            if not on.any():
                continue
            ds, bs = A.ego_key(pw[:, s_idx, 0], pw[:, s_idx, 1], pw[:, s_idx, 2], p8_me[:, 0])
            base = LEGACY_EXTRA_DIM + s_idx * INFLIGHT_SLOT_DIM
            extra[on, base] = 1.0
            extra[rows[on], base + 1 + ds[on]] = 1.0
            extra[on, base + 10 : base + 16] = bs[on]

    return {
        "self": self_clean,
        "opp": opp_clean,
        "rel": rel_clean,
        "card": card_clean,
        "weather": weather_clean,
        "ids": ids,
        "card_idx": card_idx,
        "weather_ids": weather_ids,
        "obj_e": obj_e,
        "obj_e_act": obj_e_act,
        "obj_e_mask": obj_e_mask,
        "obj_b": obj_b,
        "obj_b_act": obj_b_act,
        "obj_b_mask": obj_b_mask,
        "extra": extra,
    }


def sample_sequence_batch_from_blocks(
    blocks: Sequence[InMemoryMatchBlock],
    *,
    batch_size: int = 8,
    seq_len: int = 128,
    burnin_steps: int = 0,
    stage: int = 1,
    rng: np.random.Generator | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """
    Sample `(B, T)` training windows from loaded `InMemoryMatchBlock`s for BC training & validation.
    - Note: Full-match stream-ordered TBPTT (`build_match_tbptt_stream` with `burnin_steps=0` and `state_init`
      carry-over) is the primary training pipeline so `RG-LRU` 4,000-frame multi-round channels see real match
      history. When random-clip sampling IS used with `burnin_steps > 0` (e.g. `seq_len=128, burnin_steps=64`),
      the supervised window start `t_sup0` is sampled all the way down to round start `ss` (left-clamping any
      pre-`ss` prefix and setting `reset_mask[ss - t0] = True`) so opening-gambit frames `[ss .. ss + burnin_steps - 1]`
      receive 100% uniform supervision with exact live round-start causal isolation (`h0 = 0, kv_cache = empty`)!
    - Filters perspectives strictly by `stage in {1, 2}` (`stage2_sides` vs `stage1_sides`).
    - Propagates `s1_player_weights / s2_player_weights` into `targets["weight"]` (100% fidelity).
    - Mirrors horizontal motion `intent` across X when facing flips mid-flight (`face[g_me] != face[g_me + K]`).
    """
    ensure_soku_ref_path()
    from soku_ai import assemble_v13 as A

    if rng is None:
        rng = np.random.default_rng(42)

    B, T = int(batch_size), int(seq_len)
    b_steps = max(0, int(burnin_steps))
    if b_steps >= T:
        raise ValueError(f"burnin_steps={b_steps} must be < seq_len={T}")
    T_sup = T - b_steps
    mirror_lut = np.asarray(INTENT_CROSSUP_MIRROR_LUT, dtype=np.int64)

    candidates: list[tuple[int, int, int, int, float]] = []
    seg_weights: list[float] = []
    for bi, blk in enumerate(blocks):
        for side, ldict in blk.labels_by_side.items():
            w_side = block_perspective_weight(blk, int(side), stage=int(stage))
            if w_side is None:
                continue
            seg_st = ldict["seg_start"]
            valid = np.nonzero(seg_st >= 0)[0]
            if len(valid) == 0:
                continue
            for ss in np.unique(seg_st[valid]):
                se = int(np.nonzero(seg_st == ss)[0][-1]) + 1
                n_win = (se - int(ss)) - T_sup - 5
                if n_win > 0:
                    candidates.append((bi, int(side), int(ss), se, float(w_side)))
                    seg_weights.append(float(n_win))

    if not candidates:
        raise ValueError(f"No playable stage={stage} segments >= {T_sup + 6} frames found across {len(blocks)} blocks")

    cand_probs = np.asarray(seg_weights, dtype=np.float64)
    cand_probs /= cand_probs.sum()

    x_seq_list: list[dict[str, np.ndarray]] = []
    t_seq_list: list[dict[str, np.ndarray]] = []

    for _ in range(B):
        ci = int(rng.choice(len(candidates), p=cand_probs))
        bi, side, ss, se, w_side = candidates[ci]
        blk = blocks[bi]
        ldict = blk.labels_by_side[side]
        K_val = int(rng.choice(K_CHOICES_VNEXT, p=K_PROBS_VNEXT))
        max_tsup0 = se - T_sup - K_val - 1
        t_sup0 = int(rng.integers(ss, max_tsup0 + 1))
        t0 = t_sup0 - b_steps

        raw_g = np.arange(t0, t0 + T, dtype=np.int64)
        g_me = np.maximum(raw_g, ss)
        reset_m = np.zeros(T, dtype=np.bool_)
        if t0 <= ss:
            reset_m[ss - t0] = True

        g_opp = g_me - ldict["back"][g_me].astype(np.int64)
        ready = ldict["ready"][g_me]
        opp_prev_ok = (g_opp - 1) >= ss
        K_arr = np.full(T, K_val, dtype=np.int64)

        p8 = np.asarray(blk.cache.p_i8[:, side])
        pw = np.zeros((T, MAX_INFLIGHT_SLOTS, 3), dtype=np.int64)
        for q in range(K_val):
            fq = g_me + 1 + q
            pw[:, q, 0] = p8[fq, 2]
            pw[:, q, 1] = p8[fq, 3]
            pw[:, q, 2] = p8[fq, 4].astype(np.int64) & 0xFF

        xb = assemble_vnext(blk, g_me, np.full(T, side, dtype=np.int64), g_opp, ready, K_arr, pend_world=pw, opp_prev_ok=opp_prev_ok)

        u = g_me + K_val
        d_t, b_t = A.ego_key(p8[u + 1, 2], p8[u + 1, 3], p8[u + 1, 4].astype(np.int64) & 0xFF, p8[g_me, 0])
        d_u, _ = A.ego_key(p8[u, 2], p8[u, 3], p8[u + 1 - 1, 4].astype(np.int64) & 0xFF, p8[g_me, 0])
        iy_target = ldict["iy"][u].astype(np.int64)
        if K_val > 0:
            face_flipped = (p8[g_me, 0] >= 0) != (p8[u, 0] >= 0)
            if face_flipped.any():
                iy_target = np.where(face_flipped, mirror_lut[np.clip(iy_target, 0, len(mirror_lut) - 1)], iy_target)

        risk_u8 = ldict["risk"][g_me]
        risk_f32 = np.stack(((risk_u8 & 1) != 0, (risk_u8 & 2) != 0, (risk_u8 & 4) != 0), axis=1).astype(np.float32)

        tb = {
            "sup": ldict["sup"][u],
            "h_sup": ldict["h_sup"][u] & ldict["sup"][u],
            "weight": np.full(T, w_side, dtype=np.float32),
            "intent": iy_target,
            "dir": d_t.astype(np.int64),
            "btn": b_t.astype(np.float32),
            "trig": ldict["trig"][u].astype(np.int64),
            "hold": ldict["hold_y"][u].astype(np.int64),
            "cmin": ldict["cmin"][u].astype(np.int64),
            "legal_change": ldict["legal_change"][u],
            "legal_spell": ldict["legal_spell"][u],
            "dchange": (d_t != d_u),
            "opp8": ldict["opp8"][g_me].astype(np.int64),
            "opp15": ldict["opp15"][g_me].astype(np.int64),
            "risk20": risk_f32,
            "risk_ok": ldict["risk_ok"][g_me],
            "hp60": ldict["hp60"][g_me].astype(np.float32),
            "hp60_ok": ldict["hp60_ok"][g_me],
            "bullet_y": ldict["bullet"][g_me].astype(np.int64),
            "reset_mask": reset_m,
            "round_reset_mask": np.zeros(T, dtype=np.bool_),
        }
        x_seq_list.append(xb)
        t_seq_list.append(tb)

    x_batch = {k: np.stack([d[k] for d in x_seq_list], axis=0) for k in x_seq_list[0]}
    t_batch = {k: np.stack([d[k] for d in t_seq_list], axis=0) for k in t_seq_list[0]}
    return x_batch, t_batch


@dataclass
class PreparedMatchTBPTTMeta:
    """
    Compact (`~0.8 MB`) precomputed frame-index & target metadata for a full multi-round match trajectory,
    enabling rolling-window (`e.g. 1,024`-frame) `assemble_vnext` expansion so 64 concurrent match slots
    consume `< 1.1 GB` total RAM instead of `15+ GB`!
    """

    block: InMemoryMatchBlock
    side: int
    length: int
    g_me: np.ndarray
    g_opp: np.ndarray
    ready: np.ndarray
    K_arr: np.ndarray
    pw: np.ndarray
    opp_prev_ok: np.ndarray
    targets: dict[str, np.ndarray]


def prepare_match_tbptt_meta(
    block: InMemoryMatchBlock,
    side: int,
    *,
    K_val: int = 0,
    stage: int = 1,
) -> PreparedMatchTBPTTMeta:
    """Precompute full-match chronological frame indices and target arrays without expanding 56D object tensors."""
    ensure_soku_ref_path()
    from soku_ai import assemble_v13 as A

    side_i = int(side)
    w_side = block_perspective_weight(block, side_i, stage=int(stage))
    if w_side is None:
        raise ValueError(f"Perspective side={side_i} is not admitted for stage={stage}")

    K_i = max(0, min(MAX_INFLIGHT_SLOTS, int(K_val)))
    ldict = block.labels_by_side[side_i]
    seg_st = ldict["seg_start"]
    valid = np.nonzero(seg_st >= 0)[0]
    if len(valid) == 0:
        raise ValueError(f"No playable frames found for side={side_i}")

    round_ranges: list[tuple[int, int]] = []
    for ss in sorted(int(s) for s in np.unique(seg_st[valid])):
        se = int(np.nonzero(seg_st == ss)[0][-1]) + 1
        if se - ss > K_i + 2:
            round_ranges.append((ss, se))
    if not round_ranges:
        raise ValueError(f"No playable round segments > {K_i + 2} frames for side={side_i}")

    g_parts: list[np.ndarray] = []
    ss_parts: list[np.ndarray] = []
    round_offsets: list[int] = []
    cur_off = 0
    for ss, se in round_ranges:
        g_r = np.arange(ss, se - K_i - 1, dtype=np.int64)
        round_offsets.append(cur_off)
        g_parts.append(g_r)
        ss_parts.append(np.full(len(g_r), ss, dtype=np.int64))
        cur_off += len(g_r)

    g_me = np.concatenate(g_parts, axis=0)
    ss_of_frame = np.concatenate(ss_parts, axis=0)
    L = len(g_me)

    g_opp = g_me - ldict["back"][g_me].astype(np.int64)
    ready = ldict["ready"][g_me]
    opp_prev_ok = (g_opp - 1) >= ss_of_frame
    K_arr = np.full(L, K_i, dtype=np.int64)

    p8 = np.asarray(block.cache.p_i8[:, side_i])
    pw = np.zeros((L, MAX_INFLIGHT_SLOTS, 3), dtype=np.int64)
    for q in range(K_i):
        fq = g_me + 1 + q
        pw[:, q, 0] = p8[fq, 2]
        pw[:, q, 1] = p8[fq, 3]
        pw[:, q, 2] = p8[fq, 4].astype(np.int64) & 0xFF

    u = g_me + K_i
    d_t, b_t = A.ego_key(p8[u + 1, 2], p8[u + 1, 3], p8[u + 1, 4].astype(np.int64) & 0xFF, p8[g_me, 0])
    d_u, _ = A.ego_key(p8[u, 2], p8[u, 3], p8[u, 4].astype(np.int64) & 0xFF, p8[g_me, 0])
    iy_target = ldict["iy"][u].astype(np.int64)
    if K_i > 0:
        mirror_lut = np.asarray(INTENT_CROSSUP_MIRROR_LUT, dtype=np.int64)
        face_flipped = (p8[g_me, 0] >= 0) != (p8[u, 0] >= 0)
        if face_flipped.any():
            iy_target = np.where(face_flipped, mirror_lut[np.clip(iy_target, 0, len(mirror_lut) - 1)], iy_target)

    risk_u8 = ldict["risk"][g_me]
    risk_f32 = np.stack(((risk_u8 & 1) != 0, (risk_u8 & 2) != 0, (risk_u8 & 4) != 0), axis=1).astype(np.float32)

    reset_mask = np.zeros(L, dtype=np.bool_)
    round_reset_mask = np.zeros(L, dtype=np.bool_)
    reset_mask[round_offsets[0]] = True
    for r_off in round_offsets[1:]:
        round_reset_mask[r_off] = True

    tb = {
        "sup": ldict["sup"][u],
        "h_sup": ldict["h_sup"][u] & ldict["sup"][u],
        "weight": np.full(L, float(w_side), dtype=np.float32),
        "intent": iy_target,
        "dir": d_t.astype(np.int64),
        "btn": b_t.astype(np.float32),
        "trig": ldict["trig"][u].astype(np.int64),
        "hold": ldict["hold_y"][u].astype(np.int64),
        "cmin": ldict["cmin"][u].astype(np.int64),
        "legal_change": ldict["legal_change"][u],
        "legal_spell": ldict["legal_spell"][u],
        "dchange": (d_t != d_u),
        "opp8": ldict["opp8"][g_me].astype(np.int64),
        "opp15": ldict["opp15"][g_me].astype(np.int64),
        "risk20": risk_f32,
        "risk_ok": ldict["risk_ok"][g_me],
        "hp60": ldict["hp60"][g_me].astype(np.float32),
        "hp60_ok": ldict["hp60_ok"][g_me],
        "bullet_y": ldict["bullet"][g_me].astype(np.int64),
        "reset_mask": reset_mask,
        "round_reset_mask": round_reset_mask,
    }
    return PreparedMatchTBPTTMeta(
        block=block,
        side=side_i,
        length=L,
        g_me=g_me,
        g_opp=g_opp,
        ready=ready,
        K_arr=K_arr,
        pw=pw,
        opp_prev_ok=opp_prev_ok,
        targets=tb,
    )


def assemble_match_tbptt_window(
    meta: PreparedMatchTBPTTMeta,
    start_idx: int,
    end_idx: int,
) -> dict[str, np.ndarray]:
    """Expand 56D tactical object & spatial features ONLY for `[start_idx : end_idx]` (`O(W)` bounded RAM)."""
    c0 = int(start_idx)
    c1 = int(end_idx)
    n = c1 - c0
    return assemble_vnext(
        meta.block,
        meta.g_me[c0:c1],
        np.full(n, meta.side, dtype=np.int64),
        meta.g_opp[c0:c1],
        meta.ready[c0:c1],
        meta.K_arr[c0:c1],
        pend_world=meta.pw[c0:c1],
        opp_prev_ok=meta.opp_prev_ok[c0:c1],
    )


def build_match_tbptt_stream(
    block: InMemoryMatchBlock,
    side: int,
    *,
    K_val: int = 0,
    stage: int = 1,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """
    Assemble a full-match chronological multi-round trajectory `(Round 1 -> Round 2 -> Round 3)` for `side`,
    emitting two-level reset masks (`reset_mask` + `round_reset_mask`) and Stage-1/2 `weight` for stream-ordered
    Truncated-BPTT training (slice into e.g. `T=128/256` chunks with `state_init` carry-over!).
    """
    meta = prepare_match_tbptt_meta(block, side, K_val=K_val, stage=stage)
    xb = assemble_match_tbptt_window(meta, 0, meta.length)
    return xb, meta.targets
