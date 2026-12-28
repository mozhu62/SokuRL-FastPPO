"""
Post-Stage Marginal Prior Calibration for SuikaPolicyVNext (`best_calibrated.pt`).

Refactored from `yidhar_v13/.../bc_v13.py` (`solve_intent_shift`, `solve_bias`, `calibrate`):
  - Solves exact FP64 fixed-point shift `s` on `h_intent.bias` so mean predicted intent distribution
    on clean natural decision frames equals empirical human frequencies (`INVALID_INTENT = 5` masked out).
  - Solves exact 60-step FP64 bisection shift `d` on `h_btn[-1].bias[4, 5]` (`change-card` & `spell-card`)
    on legal direct frames so mean Bernoulli press probability equals empirical human press rate
    (eliminating Jensen-inequality first-order log-odds over-shift).
  - By default returns a deep-copied calibrated policy without mutating the raw unbiased MLE `best.pt`
    model needed for Stage-2 continuation and Phase-3 PPO KL anchoring (`ADR-006`).
"""
from __future__ import annotations

import copy
from typing import Any, Dict, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from ..config import INVALID_INTENT, N_INTENT
from ..model import LiveStateVNext, SuikaPolicyVNext
from .metrics import BTN_CHANGE_IDX, BTN_SPELL_IDX


def solve_bernoulli_bias(
    logits_1d: torch.Tensor,
    target_rate: float,
    *,
    lo: float = -20.0,
    hi: float = 20.0,
    iters: int = 60,
) -> float:
    """Find scalar `d` with `mean(sigmoid(z + d)) == target_rate` via 60-step FP64 bisection."""
    if logits_1d.numel() == 0:
        return 0.0
    tgt = min(max(float(target_rate), 1e-6), 1.0 - 1e-6)
    z = logits_1d.detach().double()
    a, b = float(lo), float(hi)
    for _ in range(iters):
        mid = 0.5 * (a + b)
        if float(torch.sigmoid(z + mid).mean().item()) < tgt:
            a = mid
        else:
            b = mid
    return float(0.5 * (a + b))


def solve_intent_shift(
    logits_2d: torch.Tensor,
    target_freq: torch.Tensor,
    *,
    valid: torch.Tensor | None = None,
    iters: int = 200,
) -> torch.Tensor:
    """
    Find per-class logit shift `s [N_INTENT]` such that `mean(softmax(logits + s)) == target_freq`
    over valid classes while keeping retired/unseen classes (`INVALID_INTENT = 5`) at shift `0.0`.
    """
    if logits_2d.numel() == 0:
        return torch.zeros(N_INTENT, dtype=torch.float32)
    lg = logits_2d.detach().double()
    f = target_freq.detach().double().cpu()
    lg = lg.cpu()
    val_m = (f > 0.0) if valid is None else valid.detach().bool().cpu()
    val_m = val_m.clone()
    val_m[INVALID_INTENT] = False
    if not bool(val_m.any()):
        return torch.zeros(lg.shape[-1], dtype=torch.float32)

    s = torch.zeros(lg.shape[-1], dtype=torch.float64)
    neg_inf_mask = torch.where(val_m, 0.0, float("-inf")).to(torch.float64)
    ref_idx = int(torch.nonzero(val_m, as_tuple=False)[0].item())
    f_safe = torch.where(val_m, f, 1.0)

    for _ in range(iters):
        p_mean = F.softmax(lg + s + neg_inf_mask, dim=-1).mean(dim=0)
        s = torch.where(val_m, s + torch.log(f_safe / p_mean.clamp_min(1e-12)), 0.0)
        s = torch.where(val_m, s - s[ref_idx], 0.0)
    return s.float()


@torch.no_grad()
def calibrate_policy_priors(
    net: SuikaPolicyVNext,
    natural_batches: Sequence[tuple[dict[str, np.ndarray], dict[str, np.ndarray]]],
    *,
    device: torch.device,
    use_bf16: bool = True,
    in_place: bool = False,
) -> Tuple[SuikaPolicyVNext, Dict[str, Any]]:
    """
    Calibrate `h_intent.bias` and `h_btn[-1].bias[4, 5]` on natural stateful validation batches.
    Returns `(calibrated_net, shift_report)`.
    """
    target_net = net if in_place else copy.deepcopy(net)
    was_training = target_net.training
    target_net.eval()

    amp_on = bool(use_bf16 and device.type == "cuda")
    state: LiveStateVNext | None = None

    intent_logits_list: list[torch.Tensor] = []
    intent_y_list: list[torch.Tensor] = []
    btn_z: dict[int, list[torch.Tensor]] = {BTN_CHANGE_IDX: [], BTN_SPELL_IDX: []}
    btn_y: dict[int, list[torch.Tensor]] = {BTN_CHANGE_IDX: [], BTN_SPELL_IDX: []}

    for x_np, t_np in natural_batches:
        x_t = {k: torch.from_numpy(np.ascontiguousarray(v)).to(device) for k, v in x_np.items()}
        t_t = {k: torch.from_numpy(np.ascontiguousarray(v)).to(device) for k, v in t_np.items()}
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_on):
            feat, _, _, st = target_net.forward_sequence(
                x_t,
                extra_dropout_p=0.0,
                reset_mask=t_t.get("reset_mask"),
                round_reset_mask=t_t.get("round_reset_mask"),
                state_init=state,
                return_state=True,
            )
            state = st["next_state"]  # type: ignore[assignment]
            sup = t_t["sup"].bool()
            iy = t_t["intent"].clamp(0, N_INTENT - 1).long()
            dy = t_t["dir"].long()
            by = t_t["btn"].float()

            if bool(sup.any()):
                il = target_net.intent_logits(feat[sup]).float().cpu()
                intent_logits_list.append(il)
                intent_y_list.append(iy[sup].cpu())

            m_dir = sup & (iy == 0)
            if bool(m_dir.any()):
                bl_dir = target_net.btn_logits(feat[m_dir], dy[m_dir]).float().cpu()
                by_dir = by[m_dir].cpu()
                leg_c = t_t["legal_change"].bool()[m_dir].cpu()
                leg_s = t_t["legal_spell"].bool()[m_dir].cpu()
                if bool(leg_c.any()):
                    btn_z[BTN_CHANGE_IDX].append(bl_dir[leg_c, BTN_CHANGE_IDX])
                    btn_y[BTN_CHANGE_IDX].append(by_dir[leg_c, BTN_CHANGE_IDX])
                if bool(leg_s.any()):
                    btn_z[BTN_SPELL_IDX].append(bl_dir[leg_s, BTN_SPELL_IDX])
                    btn_y[BTN_SPELL_IDX].append(by_dir[leg_s, BTN_SPELL_IDX])

    report: Dict[str, Any] = {}
    if intent_logits_list:
        all_il = torch.cat(intent_logits_list, dim=0)
        all_iy = torch.cat(intent_y_list, dim=0)
        counts = torch.bincount(all_iy, minlength=N_INTENT).float()
        valid_c = counts > 0.0
        valid_c[INVALID_INTENT] = False
        freq = torch.where(valid_c, counts / counts[valid_c].sum().clamp_min(1.0), 0.0)
        shift_i = solve_intent_shift(all_il, freq, valid=valid_c)
        target_net.h_intent.bias.data[:N_INTENT] += shift_i.to(
            device=target_net.h_intent.bias.device, dtype=target_net.h_intent.bias.dtype
        )
        report["intent_shift"] = [round(float(x), 6) for x in shift_i.tolist()]
        report["intent_human_freq"] = [round(float(x), 5) for x in freq.tolist()]

    for name, bit in (("change_card", BTN_CHANGE_IDX), ("spell_card", BTN_SPELL_IDX)):
        if btn_z[bit]:
            z_cat = torch.cat(btn_z[bit], dim=0)
            y_cat = torch.cat(btn_y[bit], dim=0)
            h_rate = float(y_cat.mean().item())
            m_before = float(torch.sigmoid(z_cat.double()).mean().item())
            d_shift = solve_bernoulli_bias(z_cat, h_rate) if h_rate > 0.0 else 0.0
            target_net.h_btn[-1].bias.data[bit] += float(d_shift)
            m_after = float(torch.sigmoid(z_cat.double() + d_shift).mean().item())
            report[name] = {
                "human_rate": round(h_rate, 6),
                "model_before": round(m_before, 6),
                "bias_shift": round(d_shift, 6),
                "model_after": round(m_after, 6),
            }

    if was_training:
        target_net.train()
    return target_net, report
