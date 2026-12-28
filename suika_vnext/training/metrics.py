"""
Validation & Acceptance Diagnostics for Suika V-Next Behavioral Cloning.

Refactored from `yidhar_v13/.../bc_v13.py` (`evaluate`, `vertical_slice`, `card_bit_metrics`, `extra_metrics`)
and adapted to `SuikaPolicyVNext`'s `[B, T, ...]` batch-major layout, `34D` radar-free `rel` geometry,
14-opponent roster breakdown, and stateful multi-round `LiveStateVNext` carry-over.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from ..config import ID_TO_CHAR, INVALID_INTENT, N_BULLET, N_INTENT
from ..losses import compute_bc_loss, hold_survival_nll
from ..model import LiveStateVNext, SuikaPolicyVNext

# In Suika V-Next's 34D `rel` (`raw_rel[:24]` + `raw_rel[56:66]` after excising 32D radar cols `24..55`),
# `VERT_COLS` start at index 24: `(24:v_dy, 25:v_ady, 26:v_me_air, 27:v_opp_air, ...)`, `VERT_SCALE = 160.0`.
REL_IDX_V_ADY: int = 25
REL_IDX_V_OPP_AIR: int = 27
VERT_SCALE: float = 160.0
BTN_CHANGE_IDX: int = 4
BTN_SPELL_IDX: int = 5


def vertical_slice_mask(rel: torch.Tensor) -> torch.Tensor:
    """Return `bool [B, T]` mask of air-combat / high-vertical-offset frames (`|dy| > 60 px` or opponent airborne)."""
    return (rel[..., REL_IDX_V_ADY] > (60.0 / VERT_SCALE)) | (rel[..., REL_IDX_V_OPP_AIR] > 0.5)


def roc_auc(prob: np.ndarray, target: np.ndarray) -> float | None:
    """Exact Mann-Whitney U ROC-AUC; returns `None` when targets contain only one class (JSON-safe, no NaN)."""
    y = np.asarray(target) > 0.5
    n_pos = int(y.sum())
    n_neg = int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(np.asarray(prob, dtype=np.float64), kind="mergesort")
    ranks = np.empty(len(order), dtype=np.float64)
    ranks[order] = np.arange(1, len(order) + 1, dtype=np.float64)
    u_stat = ranks[y].sum() - n_pos * (n_pos + 1) * 0.5
    return float(u_stat / (n_pos * n_neg))


def average_precision(prob: np.ndarray, target: np.ndarray) -> float | None:
    y = (np.asarray(target) > 0.5).astype(np.float64)
    tot_pos = float(y.sum())
    if tot_pos <= 0.0:
        return None
    order = np.argsort(-np.asarray(prob, dtype=np.float64), kind="mergesort")
    y_sorted = y[order]
    tp = np.cumsum(y_sorted)
    prec = tp / np.arange(1, len(y_sorted) + 1, dtype=np.float64)
    return float((prec * y_sorted).sum() / tot_pos)


def best_f1_threshold(prob: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    p = np.asarray(prob, dtype=np.float64)
    y = (np.asarray(target) > 0.5).astype(np.float64)
    if len(p) == 0 or y.sum() <= 0.0:
        return 0.0, 0.5
    order = np.argsort(-p, kind="mergesort")
    y_sorted = y[order]
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(1.0 - y_sorted)
    denom = np.maximum(2.0 * tp + fp + (y_sorted.sum() - tp), 1.0)
    f1 = 2.0 * tp / denom
    best_i = int(f1.argmax())
    return float(f1[best_i]), float(p[order][best_i])


def event_f1_score(
    prob_bt: np.ndarray,
    target_bt: np.ndarray,
    legal_bt: np.ndarray,
    threshold: float,
    tolerance_frames: int = 3,
) -> float:
    """
    Event-level F1 on `[B, T]` sequences for rare card/spell presses:
    a predicted press (`prob > threshold`) matches at most one human press within `+-tolerance_frames`.
    """
    tp_pred = n_pred = n_hum = tp_hum = 0
    B = prob_bt.shape[0]
    for b in range(B):
        leg = legal_bt[b]
        preds = np.nonzero(leg & (prob_bt[b] > threshold))[0]
        hums = np.nonzero(leg & (target_bt[b] > 0.5))[0]
        n_pred += len(preds)
        n_hum += len(hums)
        matched_h: set[int] = set()
        for t_p in preds:
            candidates = [int(h) for h in hums if abs(int(h) - int(t_p)) <= tolerance_frames and int(h) not in matched_h]
            if candidates:
                matched_h.add(candidates[0])
                tp_pred += 1
        tp_hum += len(matched_h)
    if n_pred == 0 and n_hum == 0:
        return 1.0
    prec = tp_pred / max(n_pred, 1)
    rec = tp_hum / max(n_hum, 1)
    return float(2.0 * prec * rec / max(prec + rec, 1e-9))


@torch.no_grad()
def evaluate_bc_validation(
    net: SuikaPolicyVNext,
    val_batches: Sequence[tuple[dict[str, np.ndarray], dict[str, np.ndarray]]],
    *,
    device: torch.device,
    use_bf16: bool = True,
) -> Dict[str, Any]:
    """
    Deterministic stateful multi-chunk BC validation over held-out `val_batches` (`[B, T, ...]`).

    Carries `LiveStateVNext` (`rglru_h`, `kv_cache`) across sequential chunks of the fixed validation
    set with `extra_dropout_p = 0.0` and unbiased `card_pos_weight = 1.0`, reporting:
      - Exact unweighted joint action-tree NLL (`action_nll == -evaluate_actions`) + per-head losses
      - Vertical air-combat slice (`vslice_action_nll`, `vslice_frac`)
      - Per-opponent 14-character joint action-tree NLL (`per_opponent_nll`)
      - Branch accuracies (`intent_acc`, `dir_acc`, `onset_dir_acc`, `trig_acc`, `hold_acc`)
      - Rare card-press calibration & event F1 (`change_card`, `spell_card`) + `bullet` & `risk20` AUCs.
    """
    was_training = net.training
    net.eval()

    amp_on = bool(use_bf16 and device.type == "cuda")
    val_state: LiveStateVNext | None = None

    loss_accum: dict[str, list[float]] = defaultdict(list)
    vslice_nll_sum = 0.0
    vslice_sup_cnt = 0
    vslice_frame_cnt = 0
    tot_frame_cnt = 0

    opp_nll_sum: dict[int, float] = defaultdict(float)
    opp_sup_cnt: dict[int, int] = defaultdict(int)

    n_sup = 0
    n_direct = 0
    n_onset = 0
    n_skill = 0
    n_hold_exact = 0
    intent_ok = 0
    dir_ok = 0
    onset_dir_ok = 0
    trig_ok = 0
    hold_ok = 0

    bullet_probs_list: list[np.ndarray] = []
    bullet_y_list: list[np.ndarray] = []
    risk_hit_p_list: list[np.ndarray] = []
    risk_hit_y_list: list[np.ndarray] = []

    change_p_bt: list[np.ndarray] = []
    change_y_bt: list[np.ndarray] = []
    change_leg_bt: list[np.ndarray] = []
    spell_p_bt: list[np.ndarray] = []
    spell_y_bt: list[np.ndarray] = []
    spell_leg_bt: list[np.ndarray] = []

    for x_np, t_np in val_batches:
        x_t = {k: torch.from_numpy(np.ascontiguousarray(v)).to(device) for k, v in x_np.items()}
        t_t = {k: torch.from_numpy(np.ascontiguousarray(v)).to(device) for k, v in t_np.items()}
        # Unbiased unweighted natural evaluation
        t_unw = dict(t_t)
        t_unw["weight"] = torch.ones_like(t_t["weight"], dtype=torch.float32)

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_on):
            _, m_step = compute_bc_loss(
                net,
                x_t,
                t_unw,
                state_init=val_state,
                extra_dropout_p=0.0,
                card_pos_weight=1.0,
                onset_dir_weight=1.0,
                return_state=False,
                sync_metrics=True,
            )
            feat, _, _, st = net.forward_sequence(
                x_t,
                extra_dropout_p=0.0,
                reset_mask=t_unw.get("reset_mask"),
                round_reset_mask=t_unw.get("round_reset_mask"),
                state_init=val_state,
                return_state=True,
            )
            val_state = st["next_state"]  # type: ignore[assignment]

            B, T = feat.shape[:2]
            sup = t_unw["sup"].bool()
            h_sup = t_unw["h_sup"].bool()
            iy = t_unw["intent"].clamp(0, N_INTENT - 1).long()
            dy = t_unw["dir"].long()
            by = t_unw["btn"].float()
            raw_tr = t_unw["trig"].long()
            ty = torch.where(raw_tr > 1, ((raw_tr & 4) != 0).long(), raw_tr.clamp(0, 1))
            hy = t_unw["hold"].long()
            cmin = t_unw["cmin"].long()

            il = net.intent_logits(feat).float()
            il[..., INVALID_INTENT] = -1e9
            dl = net.dir_logits(feat).float()
            bl = net.btn_logits(feat, dy).float()
            tl = net.trig_logits(feat, iy).float()
            eff_dir, eff_btn = net.canonical_final_beat(iy, dy, by, ty, dtype=feat.dtype)
            hl = net.hold_logits(feat, iy, eff_dir, eff_btn).float()

            is_direct_b = iy == 0
            is_skill_b = (iy == 1) | (iy == 2) | (iy == 3) | (iy == 4) | (iy == 8)

            ce_i = F.cross_entropy(il.reshape(-1, N_INTENT), iy.reshape(-1), reduction="none").view(B, T)
            ce_d = F.cross_entropy(dl.reshape(-1, dl.shape[-1]), dy.reshape(-1), reduction="none").view(B, T)
            nll_b = F.binary_cross_entropy_with_logits(bl, by, reduction="none").sum(dim=-1)
            ce_t = F.cross_entropy(tl.reshape(-1, tl.shape[-1]), ty.reshape(-1), reduction="none").view(B, T)
            nll_h = hold_survival_nll(hl, hy, cmin=cmin)
            joint_nll = ce_i + is_direct_b.float() * (ce_d + nll_b) + is_skill_b.float() * ce_t + h_sup.float() * nll_h

            bul_logits = net.bullet_countdown_logits(st) if net.h_bullet is not None else None
            aux_logits = net.bc_aux_logits(feat) if net.aux_heads is not None else {}

        for k_m, v_m in m_step.items():
            if isinstance(v_m, (int, float)):
                loss_accum[k_m].append(float(v_m))

        # Vertical air-combat slice
        vm = vertical_slice_mask(x_t["rel"])
        tot_frame_cnt += B * T
        vslice_frame_cnt += int(vm.sum().item())
        vm_sup = sup & vm
        n_vsup = int(vm_sup.sum().item())
        if n_vsup > 0:
            vslice_nll_sum += float(joint_nll[vm_sup].sum().item())
            vslice_sup_cnt += n_vsup

        # Per-opponent 14-character NLL (`ids[..., 3]` is `0` when ~opp_known, else `1 + raw_char_id`)
        opp_cids = x_t["ids"][..., 3].long()
        for cid_enc in torch.unique(opp_cids).tolist():
            c_int = int(cid_enc)
            if c_int <= 0:
                continue
            raw_cid = c_int - 1
            m_opp = sup & (opp_cids == c_int)
            cnt_c = int(m_opp.sum().item())
            if cnt_c > 0:
                opp_nll_sum[raw_cid] += float(joint_nll[m_opp].sum().item())
                opp_sup_cnt[raw_cid] += cnt_c

        # Accuracies
        n_sup += int(sup.sum().item())
        intent_ok += int((il.argmax(dim=-1)[sup] == iy[sup]).sum().item())

        m_dir = sup & is_direct_b
        n_direct += int(m_dir.sum().item())
        dir_pred = dl.argmax(dim=-1)
        dir_ok += int((dir_pred[m_dir] == dy[m_dir]).sum().item())

        m_onset = m_dir & t_unw["dchange"].bool()
        n_onset += int(m_onset.sum().item())
        onset_dir_ok += int((dir_pred[m_onset] == dy[m_onset]).sum().item())

        m_sk = sup & is_skill_b
        n_skill += int(m_sk.sum().item())
        trig_ok += int((tl.argmax(dim=-1)[m_sk] == ty[m_sk]).sum().item())

        m_hex = sup & h_sup & (cmin == 0)
        n_hold_exact += int(m_hex.sum().item())
        hold_ok += int((hl.argmax(dim=-1)[m_hex] == hy[m_hex]).sum().item())

        # Rare card/spell probabilities on legal direct frames
        pb = torch.sigmoid(bl).cpu().numpy()
        by_np = by.cpu().numpy()
        m_dir_np = m_dir.cpu().numpy()
        leg_c_np = m_dir_np & t_unw["legal_change"].bool().cpu().numpy()
        leg_s_np = m_dir_np & t_unw["legal_spell"].bool().cpu().numpy()
        change_p_bt.append(pb[..., BTN_CHANGE_IDX])
        change_y_bt.append(by_np[..., BTN_CHANGE_IDX])
        change_leg_bt.append(leg_c_np)
        spell_p_bt.append(pb[..., BTN_SPELL_IDX])
        spell_y_bt.append(by_np[..., BTN_SPELL_IDX])
        spell_leg_bt.append(leg_s_np)

        # Bullet countdown & risk20 AUCs
        if bul_logits is not None and "bullet_y" in t_unw:
            by_bul = t_unw["bullet_y"].long()
            bm = by_bul >= 0
            if bool(bm.any()):
                bp = F.softmax(bul_logits.float()[bm], dim=-1).cpu().numpy()
                bullet_probs_list.append(bp)
                bullet_y_list.append(by_bul[bm].cpu().numpy())

        if "risk20" in aux_logits and "risk20" in t_unw and "risk_ok" in t_unw:
            rm = t_unw["risk_ok"].bool()
            if bool(rm.any()):
                rp = torch.sigmoid(aux_logits["risk20"].float()[rm, 0]).cpu().numpy()
                ry = t_unw["risk20"].float()[rm, 0].cpu().numpy()
                risk_hit_p_list.append(rp)
                risk_hit_y_list.append(ry)

    if was_training:
        net.train()

    mean_losses = {k: round(float(np.mean(v)), 5) for k, v in loss_accum.items() if v}
    per_opp = {
        ID_TO_CHAR.get(cid, f"id_{cid}"): round(opp_nll_sum[cid] / opp_sup_cnt[cid], 5)
        for cid in sorted(opp_sup_cnt.keys())
        if opp_sup_cnt[cid] > 0
    }

    def _summarize_card_bit(
        p_list: list[np.ndarray], y_list: list[np.ndarray], leg_list: list[np.ndarray]
    ) -> dict[str, Any]:
        P_all = np.concatenate(p_list, axis=0)
        Y_all = np.concatenate(y_list, axis=0)
        L_all = np.concatenate(leg_list, axis=0)
        p_leg = P_all[L_all]
        y_leg = Y_all[L_all]
        if len(y_leg) == 0:
            return {"legal_frames": 0, "positives": 0}
        bf1, bthr = best_f1_threshold(p_leg, y_leg)
        ef1 = event_f1_score(P_all, Y_all, L_all, bthr, tolerance_frames=3)
        auc_v = roc_auc(p_leg, y_leg)
        ap_v = average_precision(p_leg, y_leg)
        return {
            "legal_frames": int(len(y_leg)),
            "positives": int((y_leg > 0.5).sum()),
            "human_rate": round(float((y_leg > 0.5).mean()), 5),
            "model_rate": round(float(p_leg.mean()), 5),
            "auc": round(auc_v, 4) if auc_v is not None else None,
            "ap": round(ap_v, 4) if ap_v is not None else None,
            "best_f1": round(bf1, 4),
            "best_thr": round(bthr, 4),
            "event_f1_pm3f": round(ef1, 4),
        }

    out: Dict[str, Any] = {
        "action_nll": mean_losses.get("loss_action", 0.0),
        "total_loss": mean_losses.get("loss_total", 0.0),
        "losses": mean_losses,
        "sup_decisions": n_sup,
        "intent_acc": round(intent_ok / max(n_sup, 1), 4),
        "dir_acc": round(dir_ok / max(n_direct, 1), 4),
        "onset_dir_acc": round(onset_dir_ok / max(n_onset, 1), 4),
        "trig_acc": round(trig_ok / max(n_skill, 1), 4),
        "hold_acc": round(hold_ok / max(n_hold_exact, 1), 4),
        "vslice_frac": round(vslice_frame_cnt / max(tot_frame_cnt, 1), 4),
        "vslice_action_nll": round(vslice_nll_sum / vslice_sup_cnt, 5) if vslice_sup_cnt > 0 else None,
        "per_opponent_nll": per_opp,
        "change_card": _summarize_card_bit(change_p_bt, change_y_bt, change_leg_bt),
        "spell_card": _summarize_card_bit(spell_p_bt, spell_y_bt, spell_leg_bt),
    }

    if bullet_probs_list:
        bp_cat = np.concatenate(bullet_probs_list, axis=0)
        by_cat = np.concatenate(bullet_y_list, axis=0)
        b_auc = roc_auc(bp_cat[:, :2].sum(axis=-1), (by_cat <= 1).astype(np.float32))
        out["bullet_acc"] = round(float((bp_cat.argmax(axis=-1) == by_cat).mean()), 4)
        out["bullet_le12f_auc"] = round(b_auc, 4) if b_auc is not None else None
        out["bullet_class_rates"] = [round(float((by_cat == c).mean()), 4) for c in range(N_BULLET)]

    if risk_hit_p_list:
        rp_cat = np.concatenate(risk_hit_p_list, axis=0)
        ry_cat = np.concatenate(risk_hit_y_list, axis=0)
        r_auc = roc_auc(rp_cat, ry_cat)
        out["risk20_take_hit_auc"] = round(r_auc, 4) if r_auc is not None else None

    return out
