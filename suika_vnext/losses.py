"""
Training Losses for SuikaPolicyVNext (Behavioral Cloning Autoregressive MLE & Right-Censored Hold Survival NLL).

Strictly separated from `model.py` so the policy network definition remains pure and self-contained.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from .config import (
    AUX_DIMS,
    AUX_WEIGHTS,
    HOLD_DURATIONS,
    INVALID_INTENT,
    N_BULLET,
    N_DIR,
    N_HOLD,
    N_INTENT,
    N_TRIG,
)
from .model import LiveStateVNext, SuikaPolicyVNext


def hold_survival_nll(
    hold_logits: torch.Tensor,
    hold_y: torch.Tensor,
    cmin: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Exact hold NLL with right-censored survival likelihood `-log sum_{d >= cmin} P(hold = d)`
    for holds interrupted mid-run by an unexpected emergency threat (`cmin in {2, 3}`).
    """
    log_p = F.log_softmax(hold_logits.float(), dim=-1)
    hy = hold_y.clamp(0, N_HOLD - 1).long()
    nll = -log_p.gather(-1, hy.unsqueeze(-1)).squeeze(-1)
    if cmin is not None:
        cm = cmin.long()
        for c_val in (2, 3):
            ge = [j for j, d in enumerate(HOLD_DURATIONS) if d >= c_val]
            surv_nll = -torch.logsumexp(log_p[..., ge], dim=-1)
            nll = torch.where(cm == c_val, surv_nll, nll)
    return nll


def _masked_mean(loss_elem: torch.Tensor, mask_w: torch.Tensor) -> torch.Tensor:
    return (loss_elem * mask_w).sum() / mask_w.sum().clamp_min(1.0)


def compute_bc_loss(
    net: SuikaPolicyVNext,
    x_seq: Dict[str, torch.Tensor],
    targets: Dict[str, torch.Tensor],
    *,
    burnin_steps: int = 0,
    state_init: Optional[LiveStateVNext] = None,
    aux_weights: Optional[Dict[str, float]] = None,
    extra_dropout_p: float = 0.25,
    card_pos_weight: float = 1.0,
    onset_dir_weight: float = 1.0,
    return_state: bool = False,
    sync_metrics: bool = True,
    return_decisions: bool = False,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """
    Exact Autoregressive Action-Tree Maximum Likelihood BC Loss (`-E[log pi(a_t | s_t)]`),
    100.00% algebraically isomorphic to `sample_action` and `-evaluate_actions`:
      1. Supports both stream-ordered multi-round TBPTT (`state_init` + `burnin_steps=0`, primary training mode)
         and `burnin_steps` random windows (with round-start `reset_mask` causal padding).
      2. Exact per-decision-frame joint action-tree NLL over all 2,352 leaves (`w_sup`):
           `nll_t = ce_intent + is_direct * (ce_dir + sum_{b=1..6} bce_btn_b) + is_skill * ce_trig + h_sup * nll_hold`
         Eliminates the 6x button gradient shrinkage (`bce.mean` vs `sum`), eliminates ~500x rare-skill batch spikes,
         and defaults `card_pos_weight = 1.0` for unbiased Bayes probability calibration before PPO KL anchoring.
      3. Boundary-safe auxiliary heads (`ignore_index=-1` on `bullet_y`, `opp8`, `opp15`; `risk_ok`; `hp60_ok`).
    """
    want_state = bool(return_state or targets.get("_return_state", False))
    feat_all, _, _, st_all = net.forward_sequence(
        x_seq,
        extra_dropout_p=extra_dropout_p,
        reset_mask=targets.get("reset_mask"),
        round_reset_mask=targets.get("round_reset_mask"),
        state_init=state_init,
        return_state=want_state,
    )
    b_cut = max(0, int(burnin_steps))
    assert b_cut < feat_all.shape[1], f"burnin_steps={b_cut} must be < sequence length T={feat_all.shape[1]}"

    feat = feat_all[:, b_cut:]
    st = {k: (v[:, b_cut:] if isinstance(v, torch.Tensor) and v.ndim >= 2 else v) for k, v in st_all.items()}
    tg = {
        k: (v[:, b_cut:] if isinstance(v, torch.Tensor) and v.ndim >= 2 and v.shape[1] == feat_all.shape[1] else v)
        for k, v in targets.items()
    }

    B, T = feat.shape[:2]
    dev = feat.device

    sup = tg["sup"].bool() if "sup" in tg else torch.ones((B, T), dtype=torch.bool, device=dev)
    h_sup = tg["h_sup"].bool() if "h_sup" in tg else sup
    w = tg["weight"].float() if "weight" in tg else torch.ones((B, T), dtype=torch.float32, device=dev)

    iy = tg["intent"].clamp(0, N_INTENT - 1).long()
    dy = tg["dir"].clamp(0, N_DIR - 1).long()
    by = tg["btn"].float()
    hy = tg["hold"].clamp(0, N_HOLD - 1).long()
    cmin = tg.get("cmin")

    # Decode `trig` target: accepts either {0: B, 1: C} class index, legacy bitmask {2: B, 4: C}, or fallback from `by`
    if "trig" in tg:
        raw_tr = tg["trig"].long()
        ty = torch.where(raw_tr > 1, ((raw_tr & 4) != 0).long(), raw_tr.clamp(0, 1))
    else:
        ty = (by[..., 2] > by[..., 1]).long()

    is_direct_b = iy == 0
    is_skill_b = (iy == 1) | (iy == 2) | (iy == 3) | (iy == 4) | (iy == 8)
    is_direct = sup & is_direct_b
    is_skill = sup & is_skill_b
    w_sup = sup.float() * w
    w_direct = is_direct.float() * w
    w_skill = is_skill.float() * w
    w_hold = (sup & h_sup).float() * w

    # 1. Root: Intent NLL
    il = net.intent_logits(feat).float()
    il[..., INVALID_INTENT] = -1e9
    ce_intent = F.cross_entropy(il.reshape(-1, N_INTENT), iy.reshape(-1), reduction="none").view(B, T)

    # 2. Branch 1 (`intent == 0`): Direction NLL + 6-Button Independent Bernoulli Sum NLL
    dl = net.dir_logits(feat).float()
    ce_dir = F.cross_entropy(dl.reshape(-1, N_DIR), dy.reshape(-1), reduction="none").view(B, T)
    if "dchange" in tg and onset_dir_weight != 1.0:
        ce_dir_eff = ce_dir * (1.0 + (float(onset_dir_weight) - 1.0) * tg["dchange"].float())
    else:
        ce_dir_eff = ce_dir

    bl = net.btn_logits(feat, dy).float()
    bce_btn = F.binary_cross_entropy_with_logits(bl, by, reduction="none")
    if card_pos_weight != 1.0 and ("legal_change" in tg or "legal_spell" in tg):
        pw = torch.ones_like(bl)
        if "legal_change" in tg:
            pw[..., 4] = torch.where(tg["legal_change"].bool(), float(card_pos_weight), 1.0)
        if "legal_spell" in tg:
            pw[..., 5] = torch.where(tg["legal_spell"].bool(), float(card_pos_weight), 1.0)
        bce_btn = bce_btn * torch.where(by > 0.5, pw, 1.0)
    nll_btn = bce_btn.sum(dim=-1)

    # 3. Branch 2 (`intent in {1,2,3,4,8}`): Dedicated B-vs-C Trigger Cross-Entropy
    tl = net.trig_logits(feat, iy).float()
    ce_trig = F.cross_entropy(tl.reshape(-1, N_TRIG), ty.reshape(-1), reduction="none").view(B, T)

    # 4. Universal Final Beat: Hold Duration across ALL 3 branches (with right-censored survival NLL)
    eff_dir, eff_btn = net.canonical_final_beat(iy, dy, by, ty, dtype=feat.dtype)
    hl = net.hold_logits(feat, iy, eff_dir, eff_btn)
    nll_hold = hold_survival_nll(hl, hy, cmin=cmin)

    # Exact per-decision-frame joint negative log-likelihood `-log pi(a_t | s_t)` averaged over `w_sup`
    joint_action_nll = (
        ce_intent
        + is_direct_b.float() * (ce_dir_eff + nll_btn)
        + is_skill_b.float() * ce_trig
        + h_sup.float() * nll_hold
    )
    l_action = _masked_mean(joint_action_nll, w_sup)

    l_intent = _masked_mean(ce_intent, w_sup)
    l_dir = _masked_mean(ce_dir_eff, w_direct)
    l_btn = _masked_mean(nll_btn, w_direct)
    l_trig = _masked_mean(ce_trig, w_skill)
    l_hold = _masked_mean(nll_hold, w_hold)

    total = l_action
    raw_metrics: Dict[str, torch.Tensor] = {
        "loss_action": l_action.detach(),
        "loss_intent": l_intent.detach(),
        "loss_dir": l_dir.detach(),
        "loss_btn": l_btn.detach(),
        "loss_trig": l_trig.detach(),
        "loss_hold": l_hold.detach(),
    }

    aw = AUX_WEIGHTS if aux_weights is None else aux_weights

    # 5. Boundary-safe BC Auxiliary Supervision (`ignore_index=-1` + `risk_ok` / `hp60_ok`)
    if "bullet_y" in tg and net.h_bullet is not None and aw.get("bullet", 0.0) > 0.0:
        bul_logits = net.bullet_countdown_logits(st)
        assert bul_logits is not None
        by_bul = tg["bullet_y"].long()
        bm = (by_bul >= 0).float() * w
        ce_bul = F.cross_entropy(
            bul_logits.float().reshape(-1, N_BULLET),
            by_bul.reshape(-1),
            ignore_index=-1,
            reduction="none",
        ).view(B, T)
        l_bul = _masked_mean(ce_bul, bm)
        total = total + float(aw["bullet"]) * l_bul
        raw_metrics["loss_bullet"] = l_bul.detach()

    if net.aux_heads is not None:
        aux_out = net.bc_aux_logits(feat)
        for k in ("opp8", "opp15"):
            if k in tg and k in aux_out and aw.get(k, 0.0) > 0.0:
                tk = tg[k].long()
                mk = (tk >= 0).float() * w
                ce_k = F.cross_entropy(
                    aux_out[k].float().reshape(-1, AUX_DIMS[k]),
                    tk.reshape(-1),
                    ignore_index=-1,
                    reduction="none",
                ).view(B, T)
                lk = _masked_mean(ce_k, mk)
                total = total + float(aw[k]) * lk
                raw_metrics[f"loss_{k}"] = lk.detach()

        if "risk20" in tg and "risk20" in aux_out and aw.get("risk20", 0.0) > 0.0:
            rm = (tg["risk_ok"].float() if "risk_ok" in tg else torch.ones((B, T), dtype=torch.float32, device=dev)) * w
            bce_r = F.binary_cross_entropy_with_logits(aux_out["risk20"].float(), tg["risk20"].float(), reduction="none")
            lrisk = (bce_r * rm.unsqueeze(-1)).sum() / (rm.sum() * AUX_DIMS["risk20"]).clamp_min(1.0)
            total = total + float(aw["risk20"]) * lrisk
            raw_metrics["loss_risk20"] = lrisk.detach()

        if "hp60" in tg and "hp60" in aux_out and aw.get("hp60", 0.0) > 0.0:
            hm = (tg["hp60_ok"].float() if "hp60_ok" in tg else torch.ones((B, T), dtype=torch.float32, device=dev)) * w
            pred_hp = aux_out["hp60"].float().squeeze(-1)
            l1_hp = F.smooth_l1_loss(pred_hp, tg["hp60"].float(), reduction="none")
            lhp = _masked_mean(l1_hp, hm)
            total = total + float(aw["hp60"]) * lhp
            raw_metrics["loss_hp60"] = lhp.detach()

    raw_metrics["loss_total"] = total.detach()
    if return_decisions:
        if sync_metrics:
            raise ValueError("逐帧监督仅支持 sync_metrics=False")
        # 共享同一次时序前向；只在专项微调时保留计算图和逐决策 NLL。
        raw_metrics["decision_features"] = feat
        raw_metrics["decision_nll"] = joint_action_nll.detach()
    if sync_metrics:
        out_m: Dict[str, Any] = {k: float(v.item()) for k, v in raw_metrics.items()}
        if "next_state" in st_all:
            out_m["next_state"] = st_all["next_state"]
        return total, out_m
    if "next_state" in st_all:
        raw_metrics["next_state"] = st_all["next_state"]  # type: ignore[assignment]
    return total, raw_metrics
