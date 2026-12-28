"""
Spatial & Temporal Input Preprocessing Utilities for SuikaPolicyVNext.

Responsibilities:
  - Ego <-> screen-space direction conversion (`ego_to_world_dir`).
  - Netplay `K = 0..4` in-flight action packing (`encode_inflight_extra`).
  - Pure decorative VFX sprite rejection & dual tactical object pool partitioning
    (`is_tactical_object_token`, `partition_tactical_object_pools`).
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from .config import (
    EGO_MIRROR_DIR_LUT,
    INFLIGHT_SLOT_DIM,
    LEGACY_EXTRA_DIM,
    MAX_ENEMY_OBJS,
    MAX_INFLIGHT_SLOTS,
    MAX_OWN_OBJS,
    N_BTN,
    N_DIR,
    OBJ_IDX_ACT_DORMANT,
    OBJ_IDX_ACTIVE,
    OBJ_IDX_CT_KNOWN,
    OBJ_IDX_CT_LIMIT,
    OBJ_IDX_CT_NONE,
    OBJ_IDX_ENEMY,
    OBJ_IDX_GEO_BOXED,
    OBJ_IDX_GEO_CX_REL,
    OBJ_IDX_GEO_CY_REL,
    OBJ_IDX_GEO_EDGE,
    OBJ_IDX_KN_ATTACK_AHEAD,
    OBJ_IDX_N_ATTACK,
    OBJ_IDX_N_HURT,
    OBJ_IDX_TRIG_ARMED,
)


def _onehot(idx: torch.Tensor, n: int, dtype: torch.dtype) -> torch.Tensor:
    return F.one_hot(idx.clamp(0, n - 1).long(), n).to(dtype)


def ego_to_world_dir(ego_dir: int | torch.Tensor, face: int | torch.Tensor) -> int | torch.Tensor:
    """Convert facing-relative ego direction `0..8` to screen-space direction `0..8` (`face < 0` mirrors X)."""
    if isinstance(ego_dir, int):
        d = max(0, min(N_DIR - 1, int(ego_dir)))
        f = int(face) if isinstance(face, int) else int(face.item())
        return d if f >= 0 else EGO_MIRROR_DIR_LUT[d]
    lut = torch.tensor(EGO_MIRROR_DIR_LUT, dtype=torch.long, device=ego_dir.device)
    d_t = ego_dir.clamp(0, N_DIR - 1).long()
    f_pos = (face >= 0) if isinstance(face, torch.Tensor) else bool(face >= 0)
    if isinstance(f_pos, bool):
        return d_t if f_pos else lut[d_t]
    return torch.where(f_pos, d_t, lut[d_t])


def encode_inflight_extra(
    base_extra_32: torch.Tensor,
    inflight_ego_dirs: Optional[torch.Tensor] = None,
    inflight_btns: Optional[torch.Tensor] = None,
    inflight_valid: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Pack base 32D temporal `extra` + up to 4 in-flight netplay pending actions (`K = 0..4`) into `[..., 96]`.
    - `base_extra_32`: `[..., 32]`
    - `inflight_ego_dirs`: `[..., S]` (`S <= 4`, ego dir `0..8`, oldest-to-newest consistently)
    - `inflight_btns`: `[..., S, 6]` float `0/1`
    - `inflight_valid`: `[..., S]` bool (True for active in-flight slots `0 .. K-1`)
    When `K == 0` (`inflight_* is None`), appends 64 zeros cleanly.
    """
    lead = base_extra_32.shape[:-1]
    dt = base_extra_32.dtype
    dev = base_extra_32.device
    slots = torch.zeros((*lead, MAX_INFLIGHT_SLOTS, INFLIGHT_SLOT_DIM), dtype=dt, device=dev)
    if inflight_ego_dirs is not None and inflight_btns is not None:
        s = min(MAX_INFLIGHT_SLOTS, inflight_ego_dirs.shape[-1])
        if s > 0:
            if inflight_valid is None:
                val = torch.ones((*lead, s), dtype=torch.bool, device=dev)
            else:
                val = inflight_valid[..., :s].bool()
            vf = val.unsqueeze(-1).to(dt)
            d_oh = _onehot(inflight_ego_dirs[..., :s], N_DIR, dt) * vf
            b_f = inflight_btns[..., :s, :N_BTN].to(dt) * vf
            slots[..., :s, 0:1] = vf
            slots[..., :s, 1 : 1 + N_DIR] = d_oh
            slots[..., :s, 1 + N_DIR : INFLIGHT_SLOT_DIM] = b_f
    return torch.cat(
        (base_extra_32[..., :LEGACY_EXTRA_DIM], slots.reshape(*lead, MAX_INFLIGHT_SLOTS * INFLIGHT_SLOT_DIM)),
        dim=-1,
    )


def is_tactical_object_token(obj_tokens: torch.Tensor) -> torch.Tensor:
    """
    Exact 4-rule tactical object predicate on raw 56D object tokens `[..., 56]`.
    Returns True ONLY for genuine gameplay-relevant entities:
      1. Active attack hitbox whose multi-hit collision_limit is not exhausted, OR
      2. Hurtbox present (`n_hurt > 0`, e.g. destructible doll/pillar), OR
      3. Static `.pat` frame table says an attack box is coming up (`kn_attack_ahead`), OR
      4. Dormant / trigger-armed trap or delayed projectile (`act_dormant | trig_armed`).
    Rejects 100% of pure decorative VFX sprites (mist, smoke, rock fragments, magic circles, spent explosion remnants).
    """
    active = obj_tokens[..., OBJ_IDX_ACTIVE] > 0.5
    ct_known = obj_tokens[..., OBJ_IDX_CT_KNOWN] > 0.5
    can_hit = (~ct_known) | (obj_tokens[..., OBJ_IDX_CT_LIMIT] > 0.0) | (obj_tokens[..., OBJ_IDX_CT_NONE] > 0.5)
    live_atk = (obj_tokens[..., OBJ_IDX_N_ATTACK] > 0.0) & can_hit
    future_atk = (
        (obj_tokens[..., OBJ_IDX_KN_ATTACK_AHEAD] > 0.5)
        | (obj_tokens[..., OBJ_IDX_ACT_DORMANT] > 0.5)
        | (obj_tokens[..., OBJ_IDX_TRIG_ARMED] > 0.5)
    )
    has_hurt = obj_tokens[..., OBJ_IDX_N_HURT] > 0.0
    return active & (live_atk | future_atk | has_hurt)


def partition_tactical_object_pools(
    raw_tokens: torch.Tensor,
    raw_act_ids: torch.Tensor,
    edges: Optional[torch.Tensor] = None,
    *,
    max_enemy: int = MAX_ENEMY_OBJS,
    max_own: int = MAX_OWN_OBJS,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Single-frame preprocessing filter & pool splitter for raw candidate objects `[E, 56]`.
    - Drops 100% of pure decorative VFX BEFORE distance sorting/truncation so nearby smoke particles
      at Suika's feet NEVER crowd out distant fireballs or traps!
    - When `edges` is omitted, automatically falls back from `geo_edge * 1280` (when `geo_boxed > 0.5`)
      to Euclidean distance `hypot(geo_cx_rel * 1280, geo_cy_rel * 1000)` so unboxed startup projectiles
      and dormant traps never sort falsely as `0px`!
    Returns `(obj_e, obj_e_act, obj_e_mask, obj_b, obj_b_act, obj_b_mask)`.
    """
    dev = raw_tokens.device
    dt = raw_tokens.dtype
    D = raw_tokens.shape[-1]

    if edges is None:
        boxed = raw_tokens[..., OBJ_IDX_GEO_BOXED] > 0.5
        # 无框对象优先用数据层算好的距离。旧数据缺距离时，从脚底坐标换算到身体中心。
        edge = raw_tokens[..., OBJ_IDX_GEO_EDGE] * 1280.0
        euclid = torch.hypot(raw_tokens[..., OBJ_IDX_GEO_CX_REL] * 1280.0,
                             raw_tokens[..., OBJ_IDX_GEO_CY_REL] * 1000.0 - 60.0)
        edges = torch.where(boxed | (edge > 0), edge, euclid)

    tactical = is_tactical_object_token(raw_tokens)
    is_enemy = raw_tokens[..., OBJ_IDX_ENEMY] > 0.5
    ct_known = raw_tokens[..., OBJ_IDX_CT_KNOWN] > 0.5
    can_hit = (~ct_known) | (raw_tokens[..., OBJ_IDX_CT_LIMIT] > 0.0) | (raw_tokens[..., OBJ_IDX_CT_NONE] > 0.5)
    live_or_future_atk = (
        ((raw_tokens[..., OBJ_IDX_N_ATTACK] > 0.0) & can_hit)
        | (raw_tokens[..., OBJ_IDX_KN_ATTACK_AHEAD] > 0.5)
        | (raw_tokens[..., OBJ_IDX_ACT_DORMANT] > 0.5)
        | (raw_tokens[..., OBJ_IDX_TRIG_ARMED] > 0.5)
    )

    en_sel = tactical & is_enemy & live_or_future_atk
    own_sel = tactical & (~en_sel)

    def _pack(mask_1d: torch.Tensor, cap: int):
        out_t = torch.zeros((cap, D), dtype=dt, device=dev)
        out_a = torch.zeros((cap,), dtype=torch.long, device=dev)
        out_m = torch.zeros((cap,), dtype=torch.bool, device=dev)
        idx = torch.nonzero(mask_1d, as_tuple=False).squeeze(-1)
        if idx.numel() > 0:
            order = torch.argsort(edges[idx], stable=True)[:cap]
            chosen = idx[order]
            k = chosen.numel()
            out_t[:k] = raw_tokens[chosen]
            out_a[:k] = raw_act_ids[chosen].long()
            out_m[:k] = True
        return out_t, out_a, out_m

    return _pack(en_sel, max_enemy) + _pack(own_sel, max_own)
